//! A block-scaled fp8 projection read in place: the released checkpoint's attention and shared
//! expert weights.
//!
//! A `[out, in]` weight is stored as e4m3 bytes row-major with one scale per `block x block`
//! tile (`[ceil(out / block), ceil(in / block)]`): a ue8m0 byte, or an f32 where a release
//! stores `weight_scale_inv`. The last row and column of tiles may be partial. The product with an activation runs a row
//! at a time, one tile-column of `block` inputs at a time - bytes decoded through a 256-entry
//! table, the partial sum scaled once per tile - straight from the mapping. A row range of the
//! weight is a view of the same bytes, so a grouped projection reads its group in place too.

use super::dequant::{e4m3_to_f32, e8m0_to_f32};
use crate::tensor::mapped::MappedBytes;
use crate::tensor::{Device, Error, Result, Tensor};
use rayon::prelude::*;

/// The dot of `len` e4m3 bytes with `len` f32 activations, `len` a multiple of eight: eight
/// bytes at a time, each widened to its f32 bits by integer arithmetic - sign to bit 31, the
/// exponent rebiased from 7 to 127, the mantissa shifted up - and, where the exponent is zero,
/// replaced by the subnormal's value (the mantissa times 2^-9); then fused multiply-adds over
/// eight lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c,bmi2")]
#[inline]
unsafe fn tile_dot_avx2(bytes: *const u8, x: *const f32, len: usize) -> f32 {
    use core::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let sub_scale = _mm256_set1_ps(2f32.powi(-9));
    let mut i = 0;
    while i < len {
        let b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(bytes.add(i) as *const __m128i));
        let sign = _mm256_slli_epi32::<24>(_mm256_and_si256(b, _mm256_set1_epi32(0x80)));
        let exp = _mm256_and_si256(_mm256_srli_epi32::<3>(b), _mm256_set1_epi32(0xF));
        let mant = _mm256_and_si256(b, _mm256_set1_epi32(7));
        let normal = _mm256_or_si256(
            _mm256_or_si256(
                sign,
                _mm256_slli_epi32::<23>(_mm256_add_epi32(exp, _mm256_set1_epi32(120))),
            ),
            _mm256_slli_epi32::<20>(mant),
        );
        let sub = _mm256_or_si256(
            sign,
            _mm256_castps_si256(_mm256_mul_ps(_mm256_cvtepi32_ps(mant), sub_scale)),
        );
        let is_sub = _mm256_cmpeq_epi32(exp, _mm256_setzero_si256());
        let w = _mm256_castsi256_ps(_mm256_blendv_epi8(normal, sub, is_sub));
        acc = _mm256_fmadd_ps(w, _mm256_loadu_ps(x.add(i)), acc);
        i += 8;
    }
    let hi = _mm256_extractf128_ps::<1>(acc);
    let lo = _mm256_castps256_ps128(acc);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps::<0b01>(s2, s2));
    _mm_cvtss_f32(s1)
}

/// The same dot on 512-bit registers: sixteen bytes widened per step, four accumulators, the tail
/// under a mask. Each weight is widened exactly as in [`tile_dot_avx2`]; only the order of the sum
/// differs, so the two agree to the float rounding of the sum.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c,bmi2,avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")]
unsafe fn tile_dot_avx512(bytes: *const u8, x: *const f32, len: usize) -> f32 {
    use core::arch::x86_64::*;
    let sub_scale = _mm512_set1_ps(2f32.powi(-9));
    let widen = |b: __m512i| {
        let sign = _mm512_slli_epi32::<24>(_mm512_and_si512(b, _mm512_set1_epi32(0x80)));
        let exp = _mm512_and_si512(_mm512_srli_epi32::<3>(b), _mm512_set1_epi32(0xF));
        let mant = _mm512_and_si512(b, _mm512_set1_epi32(7));
        let normal = _mm512_or_si512(
            _mm512_or_si512(
                sign,
                _mm512_slli_epi32::<23>(_mm512_add_epi32(exp, _mm512_set1_epi32(120))),
            ),
            _mm512_slli_epi32::<20>(mant),
        );
        let sub = _mm512_or_si512(
            sign,
            _mm512_castps_si512(_mm512_mul_ps(_mm512_cvtepi32_ps(mant), sub_scale)),
        );
        let is_sub = _mm512_cmpeq_epi32_mask(exp, _mm512_setzero_si512());
        _mm512_castsi512_ps(_mm512_mask_blend_epi32(is_sub, normal, sub))
    };
    let load = |p: *const u8| _mm512_cvtepu8_epi32(_mm_loadu_si128(p as *const __m128i));
    let mut acc = [_mm512_setzero_ps(); 4];
    let mut i = 0;
    while i + 64 <= len {
        for (j, a) in acc.iter_mut().enumerate() {
            let at = i + 16 * j;
            *a = _mm512_fmadd_ps(widen(load(bytes.add(at))), _mm512_loadu_ps(x.add(at)), *a);
        }
        i += 64;
    }
    while i + 16 <= len {
        acc[0] = _mm512_fmadd_ps(widen(load(bytes.add(i))), _mm512_loadu_ps(x.add(i)), acc[0]);
        i += 16;
    }
    if i < len {
        let mask = (1u16 << (len - i)) - 1;
        let b = _mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8(mask, bytes.add(i) as *const i8));
        acc[1] = _mm512_fmadd_ps(widen(b), _mm512_maskz_loadu_ps(mask, x.add(i)), acc[1]);
    }
    _mm512_reduce_add_ps(_mm512_add_ps(
        _mm512_add_ps(acc[0], acc[1]),
        _mm512_add_ps(acc[2], acc[3]),
    ))
}

#[inline(always)]
fn tile_dot(bytes: &[u8], x: &[f32], table: &[f32; 256]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::cpu::dispatch_avx512() {
            // Safety: both slices hold `len` elements.
            return unsafe { tile_dot_avx512(bytes.as_ptr(), x.as_ptr(), bytes.len()) };
        }
        if bytes.len().is_multiple_of(8) && crate::cpu::dispatch_avx2() {
            // Safety: both slices hold `len` elements, a multiple of eight.
            return unsafe { tile_dot_avx2(bytes.as_ptr(), x.as_ptr(), bytes.len()) };
        }
    }
    bytes
        .iter()
        .zip(x)
        .map(|(&b, &v)| table[b as usize] * v)
        .sum()
}

/// How a tile's scale is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleFormat {
    /// One byte, a power of two `2^(e - 127)`.
    E8m0,
    /// 4 little-endian bytes, an f32.
    F32,
}

impl ScaleFormat {
    /// Bytes one scale takes.
    pub fn width(self) -> usize {
        match self {
            Self::E8m0 => 1,
            Self::F32 => 4,
        }
    }

    /// The scale at index `i` of `bytes`.
    #[inline]
    fn at(self, bytes: &[u8], i: usize) -> f32 {
        match self {
            Self::E8m0 => e8m0_to_f32(bytes[i]),
            Self::F32 => {
                let b = &bytes[4 * i..4 * i + 4];
                f32::from_le_bytes([b[0], b[1], b[2], b[3]])
            }
        }
    }
}

/// One `[out, in]` fp8 weight in its storage.
#[derive(Clone)]
pub struct Fp8Weight {
    pub bytes: MappedBytes,
    pub scales: MappedBytes,
    pub scale_format: ScaleFormat,
    pub out: usize,
    pub inp: usize,
    pub block: usize,
    /// First row of `bytes` this view covers, in rows of the whole tensor: the scales are
    /// addressed in the whole tensor's tiles.
    row0: usize,
    /// Rows of the whole tensor, for the scale layout.
    rows_total: usize,
}

impl Fp8Weight {
    /// This view's bytes: its rows of the whole weight.
    pub fn view_bytes(&self) -> &[u8] {
        &self.bytes.as_slice()[self.row0 * self.inp..(self.row0 + self.out) * self.inp]
    }

    /// The first row of the whole weight this view covers.
    pub fn row0(&self) -> usize {
        self.row0
    }

    pub fn new(
        bytes: MappedBytes,
        scales: MappedBytes,
        out: usize,
        inp: usize,
        block: usize,
    ) -> Result<Self> {
        Self::with_scales(bytes, scales, ScaleFormat::E8m0, out, inp, block)
    }

    /// The weight with scales stored as `format`.
    pub fn with_scales(
        bytes: MappedBytes,
        scales: MappedBytes,
        format: ScaleFormat,
        out: usize,
        inp: usize,
        block: usize,
    ) -> Result<Self> {
        if bytes.len() != out * inp {
            return Err(Error::msg(format!(
                "fp8 weight: {} bytes for [{out}, {inp}]",
                bytes.len()
            )));
        }
        let tiles = out.div_ceil(block) * inp.div_ceil(block);
        if scales.len() != tiles * format.width() {
            return Err(Error::msg(format!(
                "fp8 weight: {} scale bytes for [{out}, {inp}] in {block}x{block} tiles ({tiles} {format:?} wanted)",
                scales.len()
            )));
        }
        Ok(Self {
            bytes,
            scales,
            scale_format: format,
            out,
            inp,
            block,
            row0: 0,
            rows_total: out,
        })
    }

    /// Rows `[start, start + count)` as a view, on a tile boundary.
    pub fn rows(&self, start: usize, count: usize) -> Result<Self> {
        if !start.is_multiple_of(self.block) || start + count > self.out {
            return Err(Error::msg(format!(
                "fp8 rows: {start}+{count} of {} must start on a {}-row tile",
                self.out, self.block
            )));
        }
        Ok(Self {
            bytes: self.bytes.clone(),
            scales: self.scales.clone(),
            scale_format: self.scale_format,
            out: count,
            inp: self.inp,
            block: self.block,
            row0: self.row0 + start,
            rows_total: self.rows_total,
        })
    }

    /// The weight decoded to `[out, in]` f32, row-major.
    pub fn dense_f32(&self) -> Vec<f32> {
        let table: [f32; 256] = std::array::from_fn(|i| e4m3_to_f32(i as u8));
        let (bytes, sc) = (self.bytes.as_slice(), self.scales.as_slice());
        let (inp, block) = (self.inp, self.block);
        let tiles_per_row = inp.div_ceil(block);
        let mut w = vec![0f32; self.out * inp];
        w.par_chunks_mut(inp.max(1))
            .enumerate()
            .for_each(|(o, row)| {
                let row_abs = self.row0 + o;
                let first_tile = (row_abs / block) * tiles_per_row;
                let src = &bytes[row_abs * inp..(row_abs + 1) * inp];
                for (j, (v, &b)) in row.iter_mut().zip(src).enumerate() {
                    *v = table[b as usize] * self.scale_format.at(sc, first_tile + j / block);
                }
            });
        w
    }

    /// `x` [n, in] f32 -> [n, out] f32.
    pub fn apply(&self, x: &Tensor) -> Result<Tensor> {
        let dims = x.dims().to_vec();
        let k = *dims
            .last()
            .ok_or_else(|| Error::msg("fp8 apply: rank-0 input"))?;
        if k != self.inp {
            return Err(Error::msg(format!(
                "fp8 apply: input {k} != weight in {}",
                self.inp
            )));
        }
        let n = x.elem_count() / k;
        // MEMORY: bounded by its input: a host copy of the rows of `x`.
        let xs = x.flatten_all()?.to_vec1::<f32>()?;
        let table: [f32; 256] = std::array::from_fn(|i| e4m3_to_f32(i as u8));
        let bytes = self.bytes.as_slice();
        let sc = self.scales.as_slice();
        let (inp, block) = (self.inp, self.block);
        let tiles_per_row = inp.div_ceil(block);
        let _ = self.rows_total;
        let mut y = vec![0f32; n * self.out];
        y.par_chunks_mut(n).enumerate().for_each(|(o, col)| {
            let row_abs = self.row0 + o;
            let row = &bytes[row_abs * inp..(row_abs + 1) * inp];
            let first_tile = (row_abs / block) * tiles_per_row;
            for (t, out) in col.iter_mut().enumerate() {
                let xt = &xs[t * inp..(t + 1) * inp];
                let mut acc = 0f32;
                for b in 0..tiles_per_row {
                    let lo = b * block;
                    let hi = (lo + block).min(inp);
                    acc += tile_dot(&row[lo..hi], &xt[lo..hi], &table)
                        * self.scale_format.at(sc, first_tile + b);
                }
                *out = acc;
            }
        });
        let mut yt = vec![0f32; n * self.out];
        for o in 0..self.out {
            for t in 0..n {
                yt[t * self.out + o] = y[o * n + t];
            }
        }
        let mut odims = dims;
        *odims.last_mut().unwrap() = self.out;
        Tensor::from_vec(yt, odims, &Device::Cpu)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::blockscaled::dequant::dequant_fp8_blocked;
    use std::sync::Arc;

    fn mapped(bytes: &[u8]) -> MappedBytes {
        let mut m = memmap2::MmapMut::map_anon(bytes.len().max(1)).unwrap();
        m[..bytes.len()].copy_from_slice(bytes);
        MappedBytes::new(Arc::new(m.make_read_only().unwrap()), 0, bytes.len()).unwrap()
    }

    /// The vector byte-to-f32 widening agrees with the decoder table on every e4m3 byte that
    /// is a number.
    #[cfg(target_arch = "x86_64")]
    /// Every length around the 64-wide body, the 16-wide step and the masked tail, over the
    /// finite byte values, against the f64 sum of the table's weights. Bound: `n * 2^-24 * sum|term|`.
    #[test]
    fn avx512_tile_dot_stays_inside_the_summation_bound() {
        if !crate::cpu::hardware_has_avx512() {
            return;
        }
        for len in [1usize, 7, 8, 15, 16, 17, 31, 63, 64, 65, 127, 256, 1000] {
            // 0x7F and 0xFF are e4m3's NaN; a checkpoint holds none, and neither kernel tests for it.
            let bytes: Vec<u8> = (0..len)
                .map(|i| match (i * 37 + 11) as u8 {
                    0x7F => 0x7E,
                    0xFF => 0xFE,
                    b => b,
                })
                .collect();
            let x: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.21).cos() - 0.3).collect();
            let (mut want, mut mag) = (0f64, 0f64);
            for (&b, &xv) in bytes.iter().zip(&x) {
                let t = e4m3_to_f32(b) as f64 * xv as f64;
                if t.is_finite() {
                    want += t;
                    mag += t.abs();
                }
            }
            if !want.is_finite() {
                continue;
            }
            let got = unsafe { tile_dot_avx512(bytes.as_ptr(), x.as_ptr(), len) } as f64;
            let bound = len as f64 * 2f64.powi(-24) * mag + 1e-30;
            assert!(
                (got - want).abs() <= bound,
                "len {len}: {got} vs {want} (bound {bound})"
            );
        }
    }

    #[test]
    fn vector_widening_matches_the_table() {
        if !crate::cpu::hardware_has_avx2() {
            return;
        }
        let bytes: Vec<u8> = (0..=255u8).filter(|b| b & 0x7F != 0x7F).collect();
        let n = bytes.len() / 8 * 8;
        for (i, &b) in bytes[..n].iter().enumerate() {
            // One-hot activation picks lane i's widened value out of the dot.
            let mut x = vec![0f32; n];
            x[i] = 1.0;
            let got = unsafe { tile_dot_avx2(bytes.as_ptr(), x.as_ptr(), n) };
            // Equal as numbers: the dot's sum turns a widened -0 into +0.
            assert!(
                got == e4m3_to_f32(b),
                "byte {b:#04x}: {got} vs {}",
                e4m3_to_f32(b)
            );
        }
    }

    /// The in-place product equals the dense matmul over the dequantised weight, and a row
    /// range of it equals the same rows of that product.
    #[test]
    fn in_place_product_and_row_range_match_dequantised_matmul() {
        if !crate::cpu::hardware_has_avx2() {
            return;
        }
        let (out, inp, block, n) = (96usize, 160usize, 32usize, 3usize);
        // Bytes that avoid the NaN pattern (S1111.111).
        let bytes: Vec<u8> = (0..out * inp)
            .map(|i| ((i * 29 + 7) % 251) as u8)
            .map(|b| if b & 0x7F == 0x7F { 0x40 } else { b })
            .collect();
        let scales: Vec<u8> = (0..(out / block) * (inp / block))
            .map(|i| (118 + (i % 11)) as u8)
            .collect();
        let scales_f: Vec<f32> = scales.iter().map(|&s| e8m0_to_f32(s)).collect();
        let dense = dequant_fp8_blocked(&bytes, &scales_f, out, inp, block);
        let w = Tensor::from_vec(dense, (out, inp), &Device::Cpu).unwrap();
        let x = Tensor::from_vec(
            (0..n * inp).map(|i| ((i as f32) * 0.31).cos()).collect(),
            (n, inp),
            &Device::Cpu,
        )
        .unwrap();
        let want = x
            .matmul(&w.t().unwrap())
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let fw = Fp8Weight::new(mapped(&bytes), mapped(&scales), out, inp, block).unwrap();
        let got = fw
            .apply(&x)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() <= 1e-4 * w.abs().max(1.0), "{g} vs {w}");
        }
        let sub = fw.rows(32, 32).unwrap();
        let got_sub = sub
            .apply(&x)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        for t in 0..n {
            for o in 0..32 {
                let (g, w) = (got_sub[t * 32 + o], want[t * out + 32 + o]);
                assert!(
                    (g - w).abs() <= 1e-4 * w.abs().max(1.0),
                    "row range: {g} vs {w}"
                );
            }
        }
        assert!(fw.rows(5, 32).is_err());
    }

    /// The decoded weight and the decoded row range are the values the block decoder gives.
    #[test]
    fn the_dense_form_is_the_block_decoders_values() {
        let (out, inp, block) = (96usize, 160usize, 32usize);
        let bytes: Vec<u8> = (0..out * inp)
            .map(|i| ((i * 29 + 7) % 251) as u8)
            .map(|b| if b & 0x7F == 0x7F { 0x40 } else { b })
            .collect();
        let scales: Vec<u8> = (0..(out / block) * (inp / block))
            .map(|i| (118 + (i % 11)) as u8)
            .collect();
        let scales_f: Vec<f32> = scales.iter().map(|&s| e8m0_to_f32(s)).collect();
        let want = dequant_fp8_blocked(&bytes, &scales_f, out, inp, block);
        let fw = Fp8Weight::new(mapped(&bytes), mapped(&scales), out, inp, block).unwrap();
        assert_eq!(fw.dense_f32(), want);
        let sub = fw.rows(32, 32).unwrap();
        assert_eq!(sub.dense_f32(), want[32 * inp..64 * inp]);
    }

    /// The tensors torch wrote: f32 scales per 128 x 128 tile, the last tiles partial.
    fn torch_weight(name: &str) -> (Fp8Weight, Vec<f32>) {
        let v = crate::tensor::blockscaled::test_vectors::block_vectors();
        let w = &v[&format!("{name}.weight")];
        let s = &v[&format!("{name}.weight_scale_inv")];
        let expected = v[&format!("{name}.expected")].f32s();
        let (out, inp) = (w.shape[0], w.shape[1]);
        let fw = Fp8Weight::with_scales(
            mapped(&w.bytes),
            mapped(&s.bytes),
            ScaleFormat::F32,
            out,
            inp,
            128,
        )
        .unwrap();
        (fw, expected)
    }

    /// The dequantised weight is torch's value by value, bit for bit, for a tensor of 4.5 tile
    /// rows and for one partial in both directions.
    #[test]
    fn f32_scales_dequantise_as_torch_does() {
        let v = crate::tensor::blockscaled::test_vectors::block_vectors();
        for name in ["rows", "both"] {
            let w = &v[&format!("{name}.weight")];
            let s = v[&format!("{name}.weight_scale_inv")].f32s();
            let want = v[&format!("{name}.expected")].f32s();
            let got = dequant_fp8_blocked(&w.bytes, &s, w.shape[0], w.shape[1], 128);
            assert_eq!(got.len(), want.len());
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(g.to_bits(), w.to_bits(), "{name}[{i}]: {g} vs {w}");
            }
        }
    }

    /// The in-place product over f32 scales is the product with torch's dequantised weight,
    /// and a row range on a tile boundary is the same rows of it.
    #[test]
    fn f32_scales_in_place_product_matches_torch() {
        if !crate::cpu::hardware_has_avx2() {
            return;
        }
        for name in ["rows", "both"] {
            let (fw, expected) = torch_weight(name);
            let (out, inp) = (fw.out, fw.inp);
            let n = 3;
            let x: Vec<f32> = (0..n * inp).map(|i| ((i as f32) * 0.17).sin()).collect();
            let xt = Tensor::from_vec(x.clone(), (n, inp), &Device::Cpu).unwrap();
            let got = fw
                .apply(&xt)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            for t in 0..n {
                for o in 0..out {
                    let want: f64 = (0..inp)
                        .map(|k| expected[o * inp + k] as f64 * x[t * inp + k] as f64)
                        .sum();
                    let g = got[t * out + o] as f64;
                    assert!(
                        (g - want).abs() <= 1e-4 * want.abs().max(1.0),
                        "{name}[{t},{o}]: {g} vs {want}"
                    );
                }
            }
            let tail = fw.rows(128, out - 128).unwrap();
            let got_tail = tail
                .apply(&xt)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            for t in 0..n {
                for o in 0..out - 128 {
                    assert_eq!(got_tail[t * (out - 128) + o], got[t * out + 128 + o]);
                }
            }
        }
    }

    /// Scales that do not tile the weight, or are stored in the other width, are refused.
    #[test]
    fn scales_that_do_not_tile_the_weight_are_refused() {
        let bytes = vec![0u8; 129 * 130];
        // 129 x 130 in 128 x 128 tiles: 2 x 2 tiles.
        let one_byte_each = vec![0u8; 4];
        let four_bytes_each = vec![0u8; 16];
        let too_many = vec![0u8; 24];
        let f32s = ScaleFormat::F32;
        let args =
            |s: &Vec<u8>, f| Fp8Weight::with_scales(mapped(&bytes), mapped(s), f, 129, 130, 128);
        assert!(args(&four_bytes_each, f32s).is_ok());
        assert!(args(&one_byte_each, ScaleFormat::E8m0).is_ok());
        assert!(args(&one_byte_each, f32s).is_err());
        assert!(args(&four_bytes_each, ScaleFormat::E8m0).is_err());
        assert!(args(&too_many, f32s).is_err());
    }
}
