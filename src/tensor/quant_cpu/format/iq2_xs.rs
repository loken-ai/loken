//! iq2_xs - 256 values in 74 bytes: 16-bit entries of 8 values, each a 9-bit code into a 512-entry
//! grid of eight magnitudes and a 7-bit sign selector, and a four-bit scale per sixteen values.

use super::*;

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockIq2Xs {
    pub(crate) d: f16,
    /// Per group of eight values: the grid code in the low 9 bits, the sign selector above.
    pub(crate) qs: [u16; QK_K / 8],
    /// Two four-bit scales per thirty-two values, the first sixteen in the low nibble.
    pub(crate) scales: [u8; QK_K / 32],
}
const _: () = assert!(std::mem::size_of::<BlockIq2Xs>() == 74);

/// The eight signed magnitudes of entry `q`.
fn entry(q: u16) -> [i8; 8] {
    let grid = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
    let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
    std::array::from_fn(|j| {
        if signs & KMASK_IQ2XS[j] != 0 {
            -(grid[j] as i8)
        } else {
            grid[j] as i8
        }
    })
}

impl BlockFormat for BlockIq2Xs {
    const DTYPE: GgmlDType = GgmlDType::Iq2Xs;
    const BLOCK_LEN: usize = QK_K;
    type ActivationBlock = BlockQ8K32;

    fn zeros() -> Self {
        Self {
            d: f16::ZERO,
            qs: [0; QK_K / 8],
            scales: [0; QK_K / 32],
        }
    }

    fn dequantize(xs: &[Self], ys: &mut [f32]) {
        for (x, out) in xs.iter().zip(ys.chunks_exact_mut(QK_K)) {
            let d = x.d.to_f32();
            for (ib, sub) in out.chunks_exact_mut(32).enumerate() {
                let db = [
                    d * (0.5 + (x.scales[ib] & 0x0F) as f32) * 0.25,
                    d * (0.5 + (x.scales[ib] >> 4) as f32) * 0.25,
                ];
                for l in 0..4 {
                    let w = entry(x.qs[4 * ib + l]);
                    for j in 0..8 {
                        sub[8 * l + j] = db[l / 2] * w[j] as f32;
                    }
                }
            }
        }
    }

    fn quantize(xs: &[f32], ys: &mut [Self]) {
        encode(xs, ys, None, 0);
    }

    fn quantize_guided(xs: &[f32], ys: &mut [Self], imatrix_weights: &[f32], n_per_row: usize) {
        encode(xs, ys, Some(imatrix_weights), n_per_row);
    }

    /// Each half of a run of thirty-two weights is an integer dot under its own scale.
    fn dot(xs: &[Self], ys: &[Self::ActivationBlock]) -> f32 {
        xs.iter()
            .zip(ys)
            .map(|(x, y)| {
                let d = x.d.to_f32();
                let mut block = 0f32;
                for ib in 0..QK_K / 32 {
                    let a = &y.qs[32 * ib..32 * ib + 32];
                    let mut half = [0i32; 2];
                    for l in 0..4 {
                        let w = entry(x.qs[4 * ib + l]);
                        half[l / 2] += (0..8)
                            .map(|j| w[j] as i32 * a[8 * l + j] as i32)
                            .sum::<i32>();
                    }
                    let (lo, hi) = (x.scales[ib] & 0x0F, x.scales[ib] >> 4);
                    block += (d * (0.5 + lo as f32) * 0.25 * half[0] as f32
                        + d * (0.5 + hi as f32) * 0.25 * half[1] as f32)
                        * y.d[ib].to_f32();
                }
                block
            })
            .sum()
    }

    fn dot_scalar(xs: &[Self], ys: &[Self::ActivationBlock]) -> f32 {
        super::iq_read::dot_by_decoding(xs, ys)
    }
}

/// Levels a grid coordinate takes: the value is `2 * level + 1` steps of the run's scale.
const LEVELS: u8 = 3;

fn codebook() -> &'static super::iq_codebook::Codebook<8> {
    static BOOK: std::sync::OnceLock<super::iq_codebook::Codebook<8>> = std::sync::OnceLock::new();
    BOOK.get_or_init(|| {
        let bytes: Vec<[u8; 8]> = IQ2XS_GRID.iter().map(|g| g.to_le_bytes()).collect();
        // The stored magnitudes 8, 25 and 43 are the levels 0, 1 and 2.
        let levels = bytes.iter().map(|b| b.map(|v| (v - 8) / 17)).collect();
        super::iq_codebook::Codebook::new(bytes, levels, 2, LEVELS, 1)
    })
}

/// Quantise whole blocks, optionally against an importance matrix: one weight per column of a row
/// `n_per_row` long.
///
/// The search is ggml's `quantize_row_iq2_xs_impl` (MIT), the one of IQ2_S with an even count of
/// negative signs per group of eight.
/// A group with an odd count flips the sign of its value of least weight.
/// A value weighs its importance times its distance from the block's spread, or its square plus
/// a quarter of that spread without an importance.
fn encode(xs: &[f32], ys: &mut [BlockIq2Xs], imatrix: Option<&[f32]>, n_per_row: usize) {
    use rayon::prelude::*;
    let book = codebook();
    ys.par_iter_mut()
        .zip(xs.par_chunks_exact(QK_K))
        .enumerate()
        .for_each(|(idx, (block, x))| {
            let row = imatrix.map(|m| {
                let base = (idx % (n_per_row / QK_K)) * QK_K;
                &m[base..base + QK_K]
            });
            encode_block(book, x, row, block);
        });
}

/// `(sum w x q, sum w q q)` for levels `l`, `q = 2 l + 1`.
fn fit(w: &[f32], x: &[f32], l: &[u8]) -> (f32, f32) {
    let (mut qx, mut q2) = (0f32, 0f32);
    for i in 0..w.len() {
        let q = (2 * l[i] as i32 + 1) as f32;
        qx += w[i] * x[i] * q;
        q2 += w[i] * q * q;
    }
    (qx, q2)
}

fn encode_block(
    book: &super::iq_codebook::Codebook<8>,
    x: &[f32],
    row: Option<&[f32]>,
    block: &mut BlockIq2Xs,
) {
    /// Scales tried either side of the largest magnitude's own, a tenth of a level apart.
    const STEPS: i32 = 9;
    const STEP: f32 = 0.1;
    /// The largest level's value, in steps of the scale.
    const TOP: f32 = (2 * LEVELS - 1) as f32;
    /// A run below this magnitude is stored as zeros.
    const EMPTY: f32 = 1e-8;
    /// Run scales are four bits; the block scale is the largest over this many steps.
    const SCALE_STEPS: f32 = 31.0;
    const RUN: usize = 16;
    const RUNS: usize = QK_K / RUN;
    /// The bits of a sign selector: the eighth sign follows from the even count.
    const SELECTOR: u8 = 127;

    *block = BlockIq2Xs::zeros();
    let sigma2 = x.iter().map(|v| v * v).sum::<f32>() / QK_K as f32;
    let mut scales = [0f32; RUNS];
    for run in 0..RUNS {
        let xb = &x[RUN * run..RUN * run + RUN];
        let weight: [f32; RUN] = std::array::from_fn(|i| match row {
            Some(r) => r[RUN * run + i] * (sigma2 + xb[i] * xb[i]).sqrt(),
            None => 0.25 * sigma2 + xb[i] * xb[i],
        });
        let root = weight.map(f32::sqrt);
        let mut xval: [f32; RUN] = std::array::from_fn(|i| xb[i].abs());
        let mut signs = [0u8; RUN / 8];
        for (k, s) in signs.iter_mut().enumerate() {
            for i in 0..8 {
                if xb[8 * k + i] < 0.0 {
                    *s |= 1 << i;
                }
            }
            if s.count_ones() % 2 == 1 {
                let cost = |i: usize| weight[8 * k + i] * xb[8 * k + i] * xb[8 * k + i];
                let least = (1..8).fold(0, |m, i| if cost(i) < cost(m) { i } else { m });
                xval[8 * k + least] = -xval[8 * k + least];
                *s ^= 1 << least;
            }
            *s &= SELECTOR;
        }
        let max = xval.iter().copied().fold(xval[0], f32::max);
        if max < EMPTY {
            continue;
        }

        let mut best = 0f32;
        let mut scale = max / TOP;
        let mut l = [0u8; RUN];
        let mut on_grid = [true; RUN / 8];
        for step in -STEPS..=STEPS {
            let inverse = (TOP + step as f32 * STEP) / max;
            let this = 1.0 / inverse;
            let mut trial = [0u8; RUN];
            let mut held = [true; RUN / 8];
            for k in 0..RUN / 8 {
                let at = 8 * k..8 * k + 8;
                let (n, h) = book.place(
                    &xval[at.clone()],
                    &root[at.clone()],
                    (inverse, this),
                    LEVELS - 1,
                );
                held[k] = h;
                trial[at].copy_from_slice(&book.levels[n]);
            }
            let (qx, q2) = fit(&weight, &xval, &trial);
            if q2 > 0.0 && qx * qx > best * q2 {
                scale = qx / q2;
                best = scale * qx;
                l = trial;
                on_grid = held;
            }
        }

        // The groups that left the grid were placed for their trial scale; place them again for
        // the one chosen, and refit.
        if on_grid.contains(&false) && scale > 0.0 {
            let inverse = 1.0 / scale;
            for k in (0..RUN / 8).filter(|&k| !on_grid[k]) {
                let at = 8 * k..8 * k + 8;
                let (n, _) = book.place(
                    &xval[at.clone()],
                    &root[at.clone()],
                    (inverse, scale),
                    LEVELS - 1,
                );
                l[at].copy_from_slice(&book.levels[n]);
            }
            let (qx, q2) = fit(&weight, &xval, &l);
            if q2 > 0.0 {
                scale = qx / q2;
            }
        }
        if scale < 0.0 {
            scale = -scale;
            for s in signs.iter_mut() {
                *s = !*s & SELECTOR;
            }
        }

        for k in 0..RUN / 8 {
            let n = book.index[book.pattern(&l[8 * k..8 * k + 8])] as u16;
            block.qs[2 * run + k] = n | ((signs[k] as u16) << 9);
        }
        scales[run] = scale;
    }

    let max_scale = scales.iter().copied().fold(0f32, f32::max);
    if max_scale == 0.0 {
        block.qs = [0; QK_K / 8];
        return;
    }
    let d = max_scale / SCALE_STEPS;
    block.d = f16::from_f32(d);
    let inverse = 1.0 / d;
    for (pair, out) in block.scales.iter_mut().enumerate() {
        let level = |s: f32| nearest_int(0.5 * (inverse * s - 1.0)).clamp(0, 15) as u8;
        *out = level(scales[2 * pair]) | level(scales[2 * pair + 1]) << 4;
    }
}

/// The 512 grid points of IQ2_XS: 8 magnitudes per entry, 1 byte each, little-endian.
const IQ2XS_GRID: [u64; 512] = [
    0x0808080808080808,
    0x080808080808082b,
    0x0808080808081919,
    0x0808080808082b08,
    0x0808080808082b2b,
    0x0808080808190819,
    0x0808080808191908,
    0x080808080819192b,
    0x0808080808192b19,
    0x08080808082b0808,
    0x08080808082b082b,
    0x08080808082b1919,
    0x08080808082b2b08,
    0x0808080819080819,
    0x0808080819081908,
    0x080808081908192b,
    0x0808080819082b19,
    0x0808080819190808,
    0x080808081919082b,
    0x0808080819191919,
    0x0808080819192b08,
    0x08080808192b0819,
    0x08080808192b1908,
    0x080808082b080808,
    0x080808082b08082b,
    0x080808082b081919,
    0x080808082b082b08,
    0x080808082b190819,
    0x080808082b191908,
    0x080808082b192b19,
    0x080808082b2b0808,
    0x0808081908080819,
    0x0808081908081908,
    0x080808190808192b,
    0x0808081908082b19,
    0x0808081908190808,
    0x080808190819082b,
    0x0808081908191919,
    0x0808081908192b08,
    0x0808081908192b2b,
    0x08080819082b0819,
    0x08080819082b1908,
    0x0808081919080808,
    0x080808191908082b,
    0x0808081919081919,
    0x0808081919082b08,
    0x0808081919190819,
    0x0808081919191908,
    0x08080819192b0808,
    0x08080819192b2b08,
    0x080808192b080819,
    0x080808192b081908,
    0x080808192b190808,
    0x0808082b08080808,
    0x0808082b0808082b,
    0x0808082b08081919,
    0x0808082b08082b08,
    0x0808082b08190819,
    0x0808082b08191908,
    0x0808082b082b0808,
    0x0808082b19080819,
    0x0808082b19081908,
    0x0808082b19190808,
    0x0808082b19191919,
    0x0808082b2b080808,
    0x0808082b2b082b2b,
    0x0808190808080819,
    0x0808190808081908,
    0x080819080808192b,
    0x0808190808082b19,
    0x0808190808190808,
    0x080819080819082b,
    0x0808190808191919,
    0x0808190808192b08,
    0x08081908082b0819,
    0x08081908082b1908,
    0x0808190819080808,
    0x080819081908082b,
    0x0808190819081919,
    0x0808190819082b08,
    0x0808190819190819,
    0x0808190819191908,
    0x080819081919192b,
    0x08081908192b0808,
    0x080819082b080819,
    0x080819082b081908,
    0x080819082b190808,
    0x0808191908080808,
    0x080819190808082b,
    0x0808191908081919,
    0x0808191908082b08,
    0x0808191908190819,
    0x0808191908191908,
    0x08081919082b0808,
    0x0808191919080819,
    0x0808191919081908,
    0x0808191919190808,
    0x08081919192b0819,
    0x080819192b080808,
    0x0808192b08080819,
    0x0808192b08081908,
    0x0808192b08190808,
    0x0808192b082b192b,
    0x0808192b19080808,
    0x0808192b1908082b,
    0x0808192b2b081908,
    0x08082b0808080808,
    0x08082b080808082b,
    0x08082b0808081919,
    0x08082b0808082b08,
    0x08082b0808082b2b,
    0x08082b0808190819,
    0x08082b0808191908,
    0x08082b08082b0808,
    0x08082b08082b1919,
    0x08082b0819080819,
    0x08082b0819081908,
    0x08082b0819190808,
    0x08082b0819192b08,
    0x08082b082b080808,
    0x08082b082b2b0808,
    0x08082b082b2b2b2b,
    0x08082b1908080819,
    0x08082b1908081908,
    0x08082b1908190808,
    0x08082b1919080808,
    0x08082b192b080819,
    0x08082b192b082b19,
    0x08082b2b08080808,
    0x08082b2b082b0808,
    0x08082b2b082b2b08,
    0x08082b2b2b19192b,
    0x08082b2b2b2b0808,
    0x0819080808080819,
    0x0819080808081908,
    0x081908080808192b,
    0x0819080808082b19,
    0x0819080808190808,
    0x081908080819082b,
    0x0819080808191919,
    0x0819080808192b08,
    0x08190808082b0819,
    0x08190808082b1908,
    0x0819080819080808,
    0x081908081908082b,
    0x0819080819081919,
    0x0819080819082b08,
    0x0819080819190819,
    0x0819080819191908,
    0x08190808192b0808,
    0x08190808192b2b2b,
    0x081908082b080819,
    0x081908082b081908,
    0x081908082b190808,
    0x0819081908080808,
    0x081908190808082b,
    0x0819081908081919,
    0x0819081908082b08,
    0x0819081908190819,
    0x0819081908191908,
    0x08190819082b0808,
    0x0819081919080819,
    0x0819081919081908,
    0x0819081919190808,
    0x081908192b080808,
    0x081908192b191908,
    0x081908192b19192b,
    0x0819082b08080819,
    0x0819082b08081908,
    0x0819082b0808192b,
    0x0819082b08190808,
    0x0819082b19080808,
    0x0819082b192b0808,
    0x0819190808080808,
    0x081919080808082b,
    0x0819190808081919,
    0x0819190808082b08,
    0x0819190808190819,
    0x0819190808191908,
    0x08191908082b0808,
    0x0819190819080819,
    0x0819190819081908,
    0x0819190819082b19,
    0x0819190819190808,
    0x08191908192b1908,
    0x081919082b080808,
    0x0819191908080819,
    0x0819191908081908,
    0x0819191908190808,
    0x0819191919080808,
    0x0819192b08080808,
    0x0819192b08191908,
    0x0819192b19082b19,
    0x08192b0808080819,
    0x08192b0808081908,
    0x08192b0808190808,
    0x08192b080819082b,
    0x08192b0819080808,
    0x08192b0819191908,
    0x08192b082b08192b,
    0x08192b1908080808,
    0x08192b1908081919,
    0x08192b19192b192b,
    0x08192b2b19190819,
    0x08192b2b2b2b2b19,
    0x082b080808080808,
    0x082b08080808082b,
    0x082b080808081919,
    0x082b080808082b08,
    0x082b080808082b2b,
    0x082b080808190819,
    0x082b080808191908,
    0x082b0808082b0808,
    0x082b080819080819,
    0x082b080819081908,
    0x082b080819190808,
    0x082b08082b080808,
    0x082b08082b2b0808,
    0x082b081908080819,
    0x082b081908081908,
    0x082b081908190808,
    0x082b081919080808,
    0x082b081919082b08,
    0x082b0819192b1919,
    0x082b082b08080808,
    0x082b082b082b082b,
    0x082b082b2b080808,
    0x082b082b2b2b2b08,
    0x082b190808080819,
    0x082b190808081908,
    0x082b190808190808,
    0x082b1908082b2b19,
    0x082b190819080808,
    0x082b191908080808,
    0x082b191919080819,
    0x082b19191919082b,
    0x082b19192b192b19,
    0x082b192b08080819,
    0x082b192b08192b2b,
    0x082b192b2b2b192b,
    0x082b2b0808080808,
    0x082b2b0808082b08,
    0x082b2b0808082b2b,
    0x082b2b08082b0808,
    0x082b2b0819191919,
    0x082b2b082b082b08,
    0x082b2b082b2b082b,
    0x082b2b19192b2b08,
    0x082b2b192b190808,
    0x082b2b2b08082b08,
    0x082b2b2b082b0808,
    0x082b2b2b2b08082b,
    0x082b2b2b2b082b08,
    0x082b2b2b2b082b2b,
    0x1908080808080819,
    0x1908080808081908,
    0x190808080808192b,
    0x1908080808082b19,
    0x1908080808190808,
    0x190808080819082b,
    0x1908080808191919,
    0x1908080808192b08,
    0x19080808082b0819,
    0x19080808082b1908,
    0x1908080819080808,
    0x190808081908082b,
    0x1908080819081919,
    0x1908080819082b08,
    0x1908080819082b2b,
    0x1908080819190819,
    0x1908080819191908,
    0x19080808192b0808,
    0x19080808192b1919,
    0x190808082b080819,
    0x190808082b081908,
    0x190808082b190808,
    0x1908081908080808,
    0x190808190808082b,
    0x1908081908081919,
    0x1908081908082b08,
    0x1908081908190819,
    0x1908081908191908,
    0x19080819082b0808,
    0x1908081919080819,
    0x1908081919081908,
    0x1908081919190808,
    0x190808192b080808,
    0x190808192b081919,
    0x190808192b2b082b,
    0x1908082b08080819,
    0x1908082b08081908,
    0x1908082b08190808,
    0x1908082b0819082b,
    0x1908082b082b2b19,
    0x1908082b19080808,
    0x1908190808080808,
    0x190819080808082b,
    0x1908190808081919,
    0x1908190808082b08,
    0x1908190808190819,
    0x1908190808191908,
    0x1908190808192b19,
    0x19081908082b0808,
    0x1908190819080819,
    0x1908190819081908,
    0x1908190819190808,
    0x190819082b080808,
    0x190819082b191908,
    0x1908191908080819,
    0x1908191908081908,
    0x1908191908190808,
    0x19081919082b1908,
    0x1908191919080808,
    0x190819192b192b2b,
    0x1908192b08080808,
    0x1908192b08082b2b,
    0x1908192b19081908,
    0x1908192b19190808,
    0x19082b0808080819,
    0x19082b0808081908,
    0x19082b0808190808,
    0x19082b0819080808,
    0x19082b0819081919,
    0x19082b0819191908,
    0x19082b08192b082b,
    0x19082b1908080808,
    0x19082b1908190819,
    0x19082b1919081908,
    0x19082b1919190808,
    0x19082b19192b2b19,
    0x19082b2b08081908,
    0x1919080808080808,
    0x191908080808082b,
    0x1919080808081919,
    0x1919080808082b08,
    0x1919080808190819,
    0x1919080808191908,
    0x19190808082b0808,
    0x19190808082b2b08,
    0x1919080819080819,
    0x1919080819081908,
    0x1919080819190808,
    0x191908082b080808,
    0x1919081908080819,
    0x1919081908081908,
    0x1919081908190808,
    0x1919081908191919,
    0x1919081919080808,
    0x191908191908082b,
    0x1919082b08080808,
    0x1919082b19081908,
    0x1919082b2b2b2b2b,
    0x1919190808080819,
    0x1919190808081908,
    0x1919190808190808,
    0x19191908082b0819,
    0x1919190819080808,
    0x19191908192b0808,
    0x191919082b080819,
    0x191919082b2b0819,
    0x1919191908080808,
    0x1919191908082b08,
    0x191919192b080808,
    0x191919192b082b08,
    0x1919192b082b0819,
    0x1919192b192b2b08,
    0x1919192b2b2b0819,
    0x19192b0808080808,
    0x19192b0808191908,
    0x19192b0819080819,
    0x19192b0819190808,
    0x19192b082b192b19,
    0x19192b1908192b2b,
    0x19192b1919080808,
    0x19192b191908082b,
    0x19192b2b2b081919,
    0x192b080808080819,
    0x192b080808081908,
    0x192b080808190808,
    0x192b080819080808,
    0x192b080819191908,
    0x192b0808192b082b,
    0x192b08082b08192b,
    0x192b08082b2b2b19,
    0x192b081908080808,
    0x192b082b082b1908,
    0x192b082b19082b2b,
    0x192b082b2b19082b,
    0x192b190808080808,
    0x192b19080819192b,
    0x192b191908190808,
    0x192b191919080808,
    0x192b191919081919,
    0x192b19192b2b1908,
    0x192b2b0808080819,
    0x192b2b08192b2b2b,
    0x192b2b19082b1919,
    0x192b2b2b0808192b,
    0x192b2b2b19191908,
    0x192b2b2b192b082b,
    0x2b08080808080808,
    0x2b0808080808082b,
    0x2b08080808081919,
    0x2b08080808082b08,
    0x2b08080808190819,
    0x2b08080808191908,
    0x2b080808082b0808,
    0x2b080808082b2b2b,
    0x2b08080819080819,
    0x2b08080819081908,
    0x2b08080819190808,
    0x2b0808082b080808,
    0x2b0808082b08082b,
    0x2b0808082b2b2b08,
    0x2b0808082b2b2b2b,
    0x2b08081908080819,
    0x2b08081908081908,
    0x2b0808190808192b,
    0x2b08081908190808,
    0x2b08081919080808,
    0x2b08081919190819,
    0x2b08081919192b19,
    0x2b08082b08080808,
    0x2b08082b082b0808,
    0x2b08082b2b080808,
    0x2b08082b2b08082b,
    0x2b08082b2b2b0808,
    0x2b08082b2b2b2b08,
    0x2b08190808080819,
    0x2b08190808081908,
    0x2b08190808190808,
    0x2b0819080819082b,
    0x2b08190808191919,
    0x2b08190819080808,
    0x2b081908192b0808,
    0x2b0819082b082b19,
    0x2b08191908080808,
    0x2b08191919081908,
    0x2b0819192b2b1919,
    0x2b08192b08192b08,
    0x2b08192b192b2b2b,
    0x2b082b0808080808,
    0x2b082b0808082b08,
    0x2b082b08082b1919,
    0x2b082b0819192b2b,
    0x2b082b082b080808,
    0x2b082b082b08082b,
    0x2b082b082b2b2b08,
    0x2b082b190808192b,
    0x2b082b2b082b082b,
    0x2b082b2b2b080808,
    0x2b082b2b2b082b08,
    0x2b082b2b2b19192b,
    0x2b082b2b2b2b2b08,
    0x2b19080808080819,
    0x2b19080808081908,
    0x2b19080808190808,
    0x2b19080819080808,
    0x2b1908081919192b,
    0x2b1908082b081908,
    0x2b19081908080808,
    0x2b190819082b082b,
    0x2b190819192b1908,
    0x2b19082b1919192b,
    0x2b19082b2b082b19,
    0x2b19190808080808,
    0x2b19190808081919,
    0x2b19190819081908,
    0x2b19190819190808,
    0x2b19190819192b08,
    0x2b191919082b2b19,
    0x2b1919192b190808,
    0x2b1919192b19082b,
    0x2b19192b19080819,
    0x2b192b0819190819,
    0x2b192b082b2b192b,
    0x2b192b1919082b19,
    0x2b192b2b08191919,
    0x2b192b2b192b0808,
    0x2b2b080808080808,
    0x2b2b08080808082b,
    0x2b2b080808082b08,
    0x2b2b080808082b2b,
    0x2b2b0808082b0808,
    0x2b2b0808082b2b2b,
    0x2b2b08082b2b0808,
    0x2b2b081919190819,
    0x2b2b081919192b19,
    0x2b2b08192b2b192b,
    0x2b2b082b08080808,
    0x2b2b082b0808082b,
    0x2b2b082b08082b08,
    0x2b2b082b082b2b2b,
    0x2b2b082b2b080808,
    0x2b2b082b2b2b0808,
    0x2b2b190819080808,
    0x2b2b19082b191919,
    0x2b2b192b192b1919,
    0x2b2b192b2b192b08,
    0x2b2b2b0808082b2b,
    0x2b2b2b08082b0808,
    0x2b2b2b08082b082b,
    0x2b2b2b08082b2b08,
    0x2b2b2b082b2b0808,
    0x2b2b2b082b2b2b08,
    0x2b2b2b1908081908,
    0x2b2b2b192b081908,
    0x2b2b2b192b08192b,
    0x2b2b2b2b082b2b08,
    0x2b2b2b2b082b2b2b,
    0x2b2b2b2b2b190819,
    0x2b2b2b2b2b2b2b2b,
];
