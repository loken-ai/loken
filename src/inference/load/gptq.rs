//! GPTQ checkpoints: integer codes packed into 32-bit words, with a scale and a zero point per
//! group of inputs.
//!
//! ## Layout, per `Linear(in = k, out = n)` of `bits`-wide codes
//! - `qweight`: `[k * bits / 32, n]` i32.
//!   The codes of one output run down its column as one little-endian stream of bits.
//!   Input `i` starts at bit `i * bits` of that stream.
//! - `qzeros`: `[groups, n * bits / 32]` i32.
//!   The zeros of one group run along its row as one stream: output `o` starts at bit `o * bits`.
//! - `scales`: `[groups, n]`, one scale per group and output.
//! - `g_idx`: `[k]` i32, the group of each input.
//!   Without it, input `i` is in group `i / group_size`.
//!
//! `groups` is `ceil(k / group_size)`, and 1 when `group_size` is -1.
//!
//! ## Value
//! `W[o, i] = scales[g, o] * (q[i, o] - (z[g, o] + offset))` with `g` the group of input `i`.
//! `offset` is 1 in the format `checkpoint_format` calls `gptq` or leaves out: it stores each
//! zero one less than the zero the codes are taken from.
//! `offset` is 0 in `gptq_v2`.
//! The reference unpacks each zero on its own before it adds the offset: no carry reaches the
//! next zero of the word.
//! The product is rounded once to the width of the scales, as the reference's
//! `scales * (q - z)` is.

use crate::tensor::quantized::GgmlDType;
use half::{bf16, f16};

/// Bits in one packed word.
pub const WORD_BITS: usize = 32;

/// The code widths the format packs.
const PACKED_BITS: [usize; 4] = [2, 3, 4, 8];

/// The inputs of a group when the configuration states none: the format's own default.
const DEFAULT_GROUP: usize = 128;

/// The bias of a `Q5_0` code: code `c` holds the value `c - 16`.
const Q5_0_BIAS: i32 = 16;

/// How a GPTQ checkpoint packs its projections, read from its `quantization_config`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GptqPacking {
    /// Width of one code.
    pub bits: usize,
    /// Inputs per group.
    /// `None` puts every input in one group.
    pub group_size: Option<usize>,
    /// What is added to a stored zero to give the zero the codes are taken from.
    pub zero_offset: i32,
    /// The inputs were quantised out of order: their groups are not runs of `group_size`.
    pub act_order: bool,
}

impl GptqPacking {
    /// The packing a `quantization_config` states.
    /// `None` when its method is not GPTQ.
    pub fn of(qc: &serde_json::Value) -> Option<Result<Self, String>> {
        let method = qc.get("quant_method")?.as_str()?;
        method.eq_ignore_ascii_case("gptq").then(|| Self::read(qc))
    }

    fn read(qc: &serde_json::Value) -> Result<Self, String> {
        let bits = qc
            .get("bits")
            .and_then(|b| b.as_u64())
            .ok_or("a GPTQ configuration without bits")? as usize;
        if !PACKED_BITS.contains(&bits) {
            return Err(format!(
                "GPTQ codes of {bits} bits: the format packs {PACKED_BITS:?}"
            ));
        }
        let group_size = match qc.get("group_size").map(|g| g.as_i64()) {
            None => Some(DEFAULT_GROUP),
            Some(Some(-1)) => None,
            Some(Some(g)) if g > 0 => Some(g as usize),
            Some(_) => return Err(format!("a GPTQ group size of {}", qc["group_size"])),
        };
        let zero_offset = match qc.get("checkpoint_format").and_then(|f| f.as_str()) {
            None | Some("gptq") => 1,
            Some("gptq_v2") => 0,
            Some(other) => return Err(format!("the GPTQ checkpoint format {other:?}")),
        };
        let flag = |key: &str| qc.get(key).and_then(|v| v.as_bool()).unwrap_or(false);
        Ok(Self {
            bits,
            group_size,
            zero_offset,
            act_order: flag("desc_act") && !flag("static_groups"),
        })
    }

    /// Groups over `k` inputs.
    pub fn groups(&self, k: usize) -> usize {
        self.group_size.map_or(1, |g| k.div_ceil(g))
    }

    /// The format a projection of `k` inputs, its scales stored in `scales`, is held in.
    ///
    /// `Q5_0` holds every stored value exactly: a block's scale and a code less its zero.
    /// It takes codes of 4 bits or fewer, F16 scales and groups that are runs of whole blocks.
    /// Any other projection is held in the width of its scales, as the reference computes it.
    pub fn held_format(&self, k: usize, scales: GgmlDType) -> GgmlDType {
        let block = GgmlDType::Q5_0.block_size();
        let whole_blocks =
            k.is_multiple_of(block) && self.group_size.is_none_or(|g| g.is_multiple_of(block));
        if self.bits <= 4 && !self.act_order && scales == GgmlDType::F16 && whole_blocks {
            GgmlDType::Q5_0
        } else {
            scales
        }
    }
}

/// One GPTQ projection as its checkpoint stores it, read in place.
pub struct StoredGptq<'a> {
    /// `[k * bits / 32, n]` little-endian i32.
    pub qweight: &'a [u8],
    /// `[groups, n * bits / 32]` little-endian i32.
    pub qzeros: &'a [u8],
    /// `[groups, n]` in `scales_format`.
    pub scales: &'a [u8],
    /// F16, BF16 or F32.
    pub scales_format: GgmlDType,
    /// `[k]` little-endian i32, when stored.
    pub g_idx: Option<&'a [u8]>,
    /// Input features.
    pub k: usize,
    /// Output features.
    pub n: usize,
}

/// Word `at` of little-endian 32-bit words.
fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at * 4..at * 4 + 4].try_into().expect("4 bytes"))
}

/// Value `index` of a stream of `bits`-wide values whose word `w` is word `word_at(w)` of `bytes`.
fn streamed(bytes: &[u8], word_at: impl Fn(usize) -> usize, index: usize, bits: usize) -> u32 {
    let at = index * bits;
    let (w, shift) = (at / WORD_BITS, at % WORD_BITS);
    let low = word(bytes, word_at(w)) >> shift;
    // A value that crosses a word takes its high bits from the next word.
    let value = if shift + bits > WORD_BITS {
        low | word(bytes, word_at(w + 1)) << (WORD_BITS - shift)
    } else {
        low
    };
    value & ((1u32 << bits) - 1)
}

impl StoredGptq<'_> {
    /// Whether every tensor holds the bytes `packing` gives a projection of this shape.
    pub fn check(&self, packing: &GptqPacking) -> Result<(), String> {
        let (k, n, bits) = (self.k, self.n, packing.bits);
        let groups = packing.groups(k);
        let whole = |values: usize| (values * bits).is_multiple_of(WORD_BITS);
        if !whole(k) || !whole(n) {
            return Err(format!(
                "a GPTQ projection of {n} outputs over {k} inputs does not pack whole words of {bits}-bit codes"
            ));
        }
        let width = self.scales_format.type_size();
        let sizes = [
            ("qweight", self.qweight.len(), k * bits / WORD_BITS * n * 4),
            (
                "qzeros",
                self.qzeros.len(),
                groups * (n * bits / WORD_BITS) * 4,
            ),
            ("scales", self.scales.len(), groups * n * width),
            ("g_idx", self.g_idx.map_or(k * 4, <[u8]>::len), k * 4),
        ];
        for (name, got, want) in sizes {
            if got != want {
                return Err(format!(
                    "GPTQ {name} of {got} bytes for {n} outputs over {k} inputs: {want} wanted"
                ));
            }
        }
        if let Some(g_idx) = self.g_idx {
            if let Some(i) = (0..k).find(|&i| word(g_idx, i) as usize >= groups) {
                return Err(format!(
                    "GPTQ g_idx puts input {i} in group {} of {groups}",
                    word(g_idx, i)
                ));
            }
        }
        Ok(())
    }

    /// The group of input `i`.
    fn group(&self, packing: &GptqPacking, i: usize) -> usize {
        match (self.g_idx, packing.group_size) {
            (Some(g_idx), _) => word(g_idx, i) as usize,
            (None, Some(g)) => i / g,
            (None, None) => 0,
        }
    }

    /// The code of input `i` for output `o`.
    fn code(&self, packing: &GptqPacking, i: usize, o: usize) -> i32 {
        streamed(self.qweight, |w| w * self.n + o, i, packing.bits) as i32
    }

    /// The zero the codes of group `g` for output `o` are taken from.
    fn zero(&self, packing: &GptqPacking, g: usize, o: usize) -> i32 {
        let cols = self.n * packing.bits / WORD_BITS;
        streamed(self.qzeros, |c| g * cols + c, o, packing.bits) as i32 + packing.zero_offset
    }

    /// The scale of group `g` for output `o`, as stored.
    fn scale(&self, g: usize, o: usize) -> f32 {
        let at = g * self.n + o;
        match self.scales_format {
            GgmlDType::F32 => f32::from_bits(word(self.scales, at)),
            GgmlDType::BF16 => {
                bf16::from_le_bytes([self.scales[2 * at], self.scales[2 * at + 1]]).to_f32()
            }
            _ => f16::from_le_bytes([self.scales[2 * at], self.scales[2 * at + 1]]).to_f32(),
        }
    }

    /// `W[o, i]`, rounded to the width of the scales.
    pub fn value(&self, packing: &GptqPacking, i: usize, o: usize) -> f32 {
        let g = self.group(packing, i);
        let product =
            self.scale(g, o) * (self.code(packing, i, o) - self.zero(packing, g, o)) as f32;
        match self.scales_format {
            GgmlDType::F32 => product,
            GgmlDType::BF16 => bf16::from_f32(product).to_f32(),
            _ => f16::from_f32(product).to_f32(),
        }
    }

    /// Write the projection into `out` as `n` rows of `k` values in `format`, one row per output.
    ///
    /// `format` is [`GptqPacking::held_format`]'s, or a float width.
    pub fn write_rows(
        &self,
        packing: &GptqPacking,
        format: GgmlDType,
        out: &mut [u8],
    ) -> Result<(), String> {
        use rayon::prelude::*;
        self.check(packing)?;
        if format == GgmlDType::Q5_0 && self.scales_format != GgmlDType::F16 {
            return Err("Q5_0 blocks take F16 scales".to_string());
        }
        let row_bytes = self.k / format.block_size() * format.type_size();
        if !self.k.is_multiple_of(format.block_size()) || out.len() != self.n * row_bytes {
            return Err(format!(
                "{} bytes for {} rows of {} {format:?} values",
                out.len(),
                self.n,
                self.k
            ));
        }
        out.par_chunks_mut(row_bytes)
            .enumerate()
            .try_for_each(|(o, row)| match format {
                GgmlDType::Q5_0 => self.write_q5_0_row(packing, o, row),
                GgmlDType::F16 | GgmlDType::BF16 | GgmlDType::F32 => {
                    let width = format.type_size();
                    for (i, dst) in row.chunks_exact_mut(width).enumerate() {
                        let v = self.value(packing, i, o);
                        match format {
                            GgmlDType::F32 => dst.copy_from_slice(&v.to_le_bytes()),
                            GgmlDType::BF16 => {
                                dst.copy_from_slice(&bf16::from_f32(v).to_le_bytes())
                            }
                            _ => dst.copy_from_slice(&f16::from_f32(v).to_le_bytes()),
                        }
                    }
                    Ok(())
                }
                other => Err(format!("no GPTQ rows in {other:?}")),
            })
    }

    /// Row `o` as `Q5_0` blocks: each block's scale and its codes less their zero, biased by 16.
    fn write_q5_0_row(
        &self,
        packing: &GptqPacking,
        o: usize,
        row: &mut [u8],
    ) -> Result<(), String> {
        let format = GgmlDType::Q5_0;
        let block = format.block_size();
        let half = block / 2;
        let mut codes = vec![0u32; block];
        for (b, dst) in row.chunks_exact_mut(format.type_size()).enumerate() {
            let g = self.group(packing, b * block);
            let zero = self.zero(packing, g, o);
            for (t, c) in codes.iter_mut().enumerate() {
                let i = b * block + t;
                if self.group(packing, i) != g {
                    return Err(format!(
                        "GPTQ input {i} is not in the group of its block: the configuration states no act order"
                    ));
                }
                let biased = self.code(packing, i, o) - zero + Q5_0_BIAS;
                if !(0..2 * Q5_0_BIAS).contains(&biased) {
                    return Err(format!(
                        "a GPTQ code less its zero of {}",
                        biased - Q5_0_BIAS
                    ));
                }
                *c = biased as u32;
            }
            let at = g * self.n + o;
            dst[0..2].copy_from_slice(&self.scales[2 * at..2 * at + 2]);
            let mut high = 0u32;
            for t in 0..half {
                let (lo, hi) = (codes[t], codes[t + half]);
                dst[6 + t] = (lo & 0xF | (hi & 0xF) << 4) as u8;
                high |= (lo >> 4) << t | (hi >> 4) << (t + half);
            }
            dst[2..6].copy_from_slice(&high.to_le_bytes());
        }
        Ok(())
    }
}

/// Packing helpers for the tests that build a GPTQ checkpoint.
#[cfg(test)]
pub(crate) mod testing {
    /// `values`, each `bits` wide, as one little-endian stream of 32-bit words.
    pub(crate) fn pack(values: &[u32], bits: usize) -> Vec<u32> {
        let mut words = vec![0u32; (values.len() * bits).div_ceil(32)];
        for (index, &v) in values.iter().enumerate() {
            for bit in 0..bits {
                let at = index * bits + bit;
                words[at / 32] |= ((v >> bit) & 1) << (at % 32);
            }
        }
        words
    }

    /// The tensors of one projection `[n, k]`: codes `q[i][o]`, stored zeros `z[g][o]`.
    /// Returns `qweight` `[k * bits / 32, n]` and `qzeros` `[groups, n * bits / 32]` as words.
    pub(crate) fn pack_projection(
        q: &[Vec<u32>],
        z: &[Vec<u32>],
        bits: usize,
    ) -> (Vec<u32>, Vec<u32>) {
        let (k, n) = (q.len(), q[0].len());
        let rows = k * bits / 32;
        let mut qweight = vec![0u32; rows * n];
        for o in 0..n {
            let column: Vec<u32> = (0..k).map(|i| q[i][o]).collect();
            for (r, w) in pack(&column, bits).into_iter().enumerate() {
                qweight[r * n + o] = w;
            }
        }
        let qzeros = z.iter().flat_map(|row| pack(row, bits)).collect();
        (qweight, qzeros)
    }
}

#[cfg(test)]
mod tests {
    use super::testing::pack_projection;
    use super::*;

    /// A seeded stream of words.
    fn rng(seed: u32) -> impl FnMut() -> u32 {
        let mut state = seed;
        move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        }
    }

    struct Case {
        bits: usize,
        group: Option<usize>,
        act_order: bool,
        v2: bool,
    }

    /// A projection of `case`, its tensors as bytes, and the reference value of each weight.
    struct Built {
        packing: GptqPacking,
        qweight: Vec<u8>,
        qzeros: Vec<u8>,
        scales: Vec<u8>,
        g_idx: Option<Vec<u8>>,
        /// `want[o][i]`: the scale times the code less the zero, rounded to F16.
        want: Vec<Vec<f32>>,
        /// `exact[o][i]`: the same product before the rounding.
        exact: Vec<Vec<f32>>,
    }

    const K: usize = 128;
    const N: usize = 64;

    fn build(case: &Case, seed: u32) -> Built {
        let mut next = rng(seed);
        let top = 1u32 << case.bits;
        let groups = case.group.map_or(1, |g| K.div_ceil(g));
        // Act order: each input's group is that of its place in a shuffled order.
        let mut order: Vec<usize> = (0..K).collect();
        if case.act_order {
            for i in (1..K).rev() {
                order.swap(i, next() as usize % (i + 1));
            }
        }
        let group_of: Vec<usize> = (0..K)
            .map(|i| case.group.map_or(0, |g| order[i] / g))
            .collect();
        let q: Vec<Vec<u32>> = (0..K)
            .map(|_| (0..N).map(|_| next() % top).collect())
            .collect();
        // Stored zeros below the top code: the offset of the first format keeps them in range.
        let z: Vec<Vec<u32>> = (0..groups)
            .map(|_| (0..N).map(|_| next() % (top - 1)).collect())
            .collect();
        let s: Vec<f16> = (0..groups * N)
            .map(|_| f16::from_f32(1e-3 + (next() % 1000) as f32 * 1e-5))
            .collect();
        let offset = if case.v2 { 0 } else { 1 };
        let exact: Vec<Vec<f32>> = (0..N)
            .map(|o| {
                (0..K)
                    .map(|i| {
                        let g = group_of[i];
                        let diff = q[i][o] as i32 - (z[g][o] as i32 + offset);
                        s[g * N + o].to_f32() * diff as f32
                    })
                    .collect()
            })
            .collect();
        let want = exact
            .iter()
            .map(|r| r.iter().map(|v| f16::from_f32(*v).to_f32()).collect())
            .collect();
        let (qw, qz) = pack_projection(&q, &z, case.bits);
        let bytes = |w: &[u32]| -> Vec<u8> { w.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let g_idx = (case.act_order || case.group.is_none() || seed.is_multiple_of(2)).then(|| {
            group_of
                .iter()
                .flat_map(|g| (*g as u32).to_le_bytes())
                .collect()
        });
        Built {
            packing: GptqPacking {
                bits: case.bits,
                group_size: case.group,
                zero_offset: offset,
                act_order: case.act_order,
            },
            qweight: bytes(&qw),
            qzeros: bytes(&qz),
            scales: s.iter().flat_map(|v| v.to_le_bytes()).collect(),
            g_idx,
            want,
            exact,
        }
    }

    fn stored(b: &Built) -> StoredGptq<'_> {
        StoredGptq {
            qweight: &b.qweight,
            qzeros: &b.qzeros,
            scales: &b.scales,
            scales_format: GgmlDType::F16,
            g_idx: b.g_idx.as_deref(),
            k: K,
            n: N,
        }
    }

    fn cases() -> Vec<Case> {
        let mut out = Vec::new();
        for bits in PACKED_BITS {
            for group in [Some(32), None] {
                for act_order in [false, true] {
                    for v2 in [false, true] {
                        out.push(Case {
                            bits,
                            group,
                            act_order,
                            v2,
                        });
                    }
                }
            }
        }
        out
    }

    /// Every weight unpacked from the stored codes, zeros and scales is the reference's: the
    /// scale times the code less the zero, rounded to F16.
    #[test]
    fn gptq_values_are_the_reference_dequantisation() {
        for (seed, case) in cases().iter().enumerate() {
            let b = build(case, 0x9e37_79b9 ^ seed as u32);
            let t = stored(&b);
            t.check(&b.packing).unwrap();
            for o in 0..N {
                for i in 0..K {
                    assert_eq!(
                        t.value(&b.packing, i, o).to_bits(),
                        b.want[o][i].to_bits(),
                        "{} bits, group {:?}, act order {}: output {o} input {i}",
                        case.bits,
                        case.group,
                        case.act_order
                    );
                }
            }
        }
    }

    /// The rows written in the held format give the reference values back: F16 rows to the bit,
    /// Q5_0 rows as the unrounded products, within the F16 rounding of the reference.
    #[test]
    fn gptq_rows_hold_the_reference_values() {
        use crate::tensor::quant_cpu::to_float_bytes;
        let mut formats = std::collections::BTreeSet::new();
        for (seed, case) in cases().iter().enumerate() {
            let b = build(case, 0x2545_f491 ^ seed as u32);
            let t = stored(&b);
            let format = b.packing.held_format(K, GgmlDType::F16);
            formats.insert(format.gguf_name());
            let exact = format == GgmlDType::Q5_0;
            assert_eq!(exact, case.bits <= 4 && !case.act_order, "{format:?}");
            let mut rows = vec![0u8; N * K / format.block_size() * format.type_size()];
            t.write_rows(&b.packing, format, &mut rows).unwrap();
            let mut got = vec![0f32; N * K];
            to_float_bytes(format, &rows, &mut got).unwrap();
            for o in 0..N {
                for i in 0..K {
                    let (g, w) = (got[o * K + i], b.want[o][i]);
                    if exact {
                        assert_eq!(g, b.exact[o][i], "output {o} input {i}");
                        // Half a unit in the last place of the F16 reference.
                        assert!((g - w).abs() <= w.abs() * 2f32.powi(-11), "{g} against {w}");
                    } else {
                        assert_eq!(g.to_bits(), w.to_bits(), "output {o} input {i}");
                    }
                }
            }
        }
        assert_eq!(formats.len(), 2, "{formats:?}");
    }

    /// The configuration's keys give the packing: -1 is one group, the first format adds one to
    /// each zero, the second adds none, and act order holds unless the groups are static.
    #[test]
    fn gptq_packing_is_read_from_the_configuration() {
        let read = |text: &str| {
            let qc: serde_json::Value = serde_json::from_str(text).unwrap();
            GptqPacking::of(&qc)
        };
        assert!(read(r#"{"quant_method": "awq", "bits": 4}"#).is_none());
        let p = read(r#"{"quant_method": "gptq", "bits": 4, "group_size": -1, "desc_act": true}"#)
            .unwrap()
            .unwrap();
        assert_eq!(
            p,
            GptqPacking {
                bits: 4,
                group_size: None,
                zero_offset: 1,
                act_order: true
            }
        );
        let p = read(
            r#"{"quant_method": "gptq", "bits": 8, "group_size": 32, "desc_act": true,
                "static_groups": true, "checkpoint_format": "gptq_v2"}"#,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            (p.group_size, p.zero_offset, p.act_order),
            (Some(32), 0, false)
        );
        assert!(read(r#"{"quant_method": "gptq", "bits": 5}"#)
            .unwrap()
            .is_err());
        assert!(
            read(r#"{"quant_method": "gptq", "bits": 4, "checkpoint_format": "x"}"#)
                .unwrap()
                .is_err()
        );
    }

    /// A projection whose tensors are not the sizes of its shape, or whose `g_idx` names a group
    /// past the last, is refused.
    #[test]
    fn gptq_tensors_of_another_shape_are_refused() {
        let b = build(
            &Case {
                bits: 4,
                group: Some(32),
                act_order: true,
                v2: false,
            },
            7,
        );
        let mut t = stored(&b);
        t.qzeros = &b.qzeros[4..];
        assert!(t.check(&b.packing).unwrap_err().contains("qzeros"));
        let mut far = b.g_idx.clone().unwrap();
        far[0..4].copy_from_slice(&9u32.to_le_bytes());
        let mut t = stored(&b);
        t.g_idx = Some(&far);
        assert!(t.check(&b.packing).unwrap_err().contains("g_idx"));
        // A block whose inputs are in 2 groups is refused in the exact blocks.
        let t = stored(&b);
        let packing = GptqPacking {
            act_order: false,
            ..b.packing
        };
        let format = GgmlDType::Q5_0;
        let mut rows = vec![0u8; N * K / format.block_size() * format.type_size()];
        let message = t.write_rows(&packing, format, &mut rows).unwrap_err();
        assert!(message.contains("act order"), "{message}");
    }
}
