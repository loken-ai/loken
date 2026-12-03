//! The Sinkhorn wide residual: the second kind of wide residual, beside the low-rank gate.
//!
//! The residual is `streams` parallel copies of the hidden state.
//! Before a sublayer, a pre mix collapses the copies into one input.
//! After it, a post mix writes the output back to every copy.
//! The write-back also mixes the copies through a `streams x streams` comb matrix.
//!
//! The pre, post and comb coefficients come from one full-rank projection of the whole residual.
//! Sinkhorn iterations make the comb doubly stochastic.
//! Every coefficient is computed in f32 on the host, one token at a time.

use super::super::config::{meta_f32, meta_u32};
use crate::tensor::quantized::gguf_file;
use crate::tensor::{DType, Device, Error, Result, Tensor};

/// The Sinkhorn wide residual's parameters, from the file's `hyper_connection.*` metadata.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SinkhornMeta {
    /// Parallel copies of the hidden state.
    pub streams: usize,
    /// Sinkhorn passes over the comb matrix.
    pub iterations: usize,
    /// The floor added in the pre mix and in every Sinkhorn normalisation.
    pub eps: f32,
}

impl SinkhornMeta {
    /// The metadata of `arch`, `None` when the file declares a low-rank gate, fewer than 2
    /// streams, no Sinkhorn pass or no epsilon.
    ///
    /// The stream count and the passes are read under each spelling a converter has written.
    pub fn from_gguf(content: &gguf_file::Content, arch: &str) -> Option<Self> {
        if meta_u32(content, arch, "hyper_connection.low_rank").is_some() {
            return None;
        }
        let first = |keys: &[&str]| keys.iter().find_map(|k| meta_u32(content, arch, k));
        let streams = first(&["hyper_connection.count", "hyper_connection_mult"])? as usize;
        let iterations = first(&[
            "hyper_connection.sinkhorn_iterations",
            "hyper_connection_sinkhorn_iters",
        ])? as usize;
        let eps = meta_f32(content, arch, "hyper_connection.epsilon")?;
        (streams > 1 && iterations > 0).then_some(Self {
            streams,
            iterations,
            eps,
        })
    }

    /// Rows of the coefficient projection: `streams` pre, `streams` post and `streams^2` comb.
    pub fn mix_rows(&self) -> usize {
        (2 + self.streams) * self.streams
    }
}

/// The pre, post and comb coefficients of one sublayer, per token.
pub struct SinkhornMixes {
    /// `[n][streams]`
    pub pre: Vec<Vec<f32>>,
    /// `[n][streams]`
    pub post: Vec<Vec<f32>>,
    /// `[n][streams][streams]`, row `i` column `j`.
    pub comb: Vec<Vec<Vec<f32>>>,
}

/// The pre, post and comb coefficients of 1 token.
type Coefficients = (Vec<f32>, Vec<f32>, Vec<Vec<f32>>);

impl SinkhornMixes {
    /// The coefficients of every token, in the order given.
    fn of(per_token: Vec<Coefficients>) -> Self {
        let n = per_token.len();
        let mut mixes = Self {
            pre: Vec::with_capacity(n),
            post: Vec::with_capacity(n),
            comb: Vec::with_capacity(n),
        };
        for (p, q, c) in per_token {
            mixes.pre.push(p);
            mixes.post.push(q);
            mixes.comb.push(c);
        }
        mixes
    }
}

/// One mixer of the Sinkhorn wide residual: the coefficient projection, its 3 scales and its
/// biases.
pub struct SinkhornMixer {
    /// `[mix_rows, streams * dim]` F32 on the host.
    func: Tensor,
    /// The scales of the pre, post and comb sets, in that order.
    scale: Vec<f32>,
    /// `[mix_rows]`
    base: Vec<f32>,
    meta: SinkhornMeta,
    dim: usize,
    /// The epsilon of the RMS statistic taken over the whole residual.
    norm_eps: f32,
}

impl SinkhornMixer {
    /// `func` is `[mix_rows, streams * dim]`, `scale` holds 3 values and `base` `mix_rows`.
    pub fn new(
        func: &Tensor,
        scale: &Tensor,
        base: &Tensor,
        meta: SinkhornMeta,
        dim: usize,
        norm_eps: f32,
    ) -> Result<Self> {
        let host = |t: &Tensor| -> Result<Tensor> {
            t.to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .contiguous()
        };
        let func = host(func)?;
        // MEMORY: bounded by 1 weight each: the scale and the base of the mix.
        let scale = host(scale)?.flatten_all()?.to_vec1::<f32>()?;
        let base = host(base)?.flatten_all()?.to_vec1::<f32>()?;
        let rows = meta.mix_rows();
        let shaped = func.dims() == [rows, meta.streams * dim];
        if !shaped || scale.len() != 3 || base.len() != rows {
            return Err(Error::msg(format!(
                "Sinkhorn mixer: projection {:?}, {} scales and {} biases do not match {} streams of {dim}",
                func.dims(),
                scale.len(),
                base.len(),
                meta.streams
            )));
        }
        Ok(Self {
            func,
            scale,
            base,
            meta,
            dim,
            norm_eps,
        })
    }

    /// Streams the mixer mixes.
    pub fn streams(&self) -> usize {
        self.meta.streams
    }

    /// Width of one stream.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// The coefficient projection `[mix_rows, streams * dim]` F32 on the host, its 3 scales and
    /// its biases.
    pub fn weights(&self) -> (&Tensor, &[f32], &[f32]) {
        (&self.func, &self.scale, &self.base)
    }

    /// The Sinkhorn passes, the floor of the pre mix and of every normalisation, and the epsilon
    /// of the RMS statistic.
    pub fn epsilons(&self) -> (usize, f32, f32) {
        (self.meta.iterations, self.meta.eps, self.norm_eps)
    }

    /// The dot products of 1 residual row `[streams * dim]` with each row of the projection, then
    /// of the row with itself, each in the running sum [`Self::mixes`] takes for a single token.
    pub fn single_dots(&self, row: &[f32]) -> Result<Vec<f32>> {
        let flat = self.meta.streams * self.dim;
        if row.len() != flat {
            return Err(Error::msg(format!(
                "Sinkhorn mixer: a row of {} values for {flat}",
                row.len()
            )));
        }
        let w = dense_f32(&self.func)?;
        let mut out: Vec<f32> = (0..self.meta.mix_rows())
            .map(|m| {
                w[m * flat..(m + 1) * flat]
                    .iter()
                    .zip(row.iter())
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
            })
            .collect();
        out.push(row.iter().map(|v| v * v).sum());
        Ok(out)
    }

    /// The coefficients for every row of `r` `[b, seq, streams * dim]`.
    ///
    /// Each token takes one RMS statistic over its whole residual.
    /// The projection of the residual is scaled by that statistic.
    /// A batch of tokens takes the projection in 8 lanes, a single token in one running sum.
    /// The rows of a single token's projection run across the cores, each in its own running sum.
    pub fn mixes(&self, r: &Tensor) -> Result<SinkhornMixes> {
        use rayon::prelude::*;
        let hc = self.meta.streams;
        let flat = hc * self.dim;
        let (b, s, wide) = r.dims3()?;
        if wide != flat {
            return Err(Error::msg(format!(
                "Sinkhorn mixer: a residual of {wide} for {hc} streams of {}",
                self.dim
            )));
        }
        let n = b * s;
        let xf = r.reshape((n, flat))?;
        let rows = dense_f32(&xf)?;
        let w = dense_f32(&self.func)?;
        let mix_hc = self.meta.mix_rows();
        let mixes: Vec<f32> = if n > 1 {
            let mut out = vec![0f32; n * mix_hc];
            out.par_chunks_mut(mix_hc).enumerate().for_each(|(t, o)| {
                let row = &rows[t * flat..(t + 1) * flat];
                for (m, v) in o.iter_mut().enumerate() {
                    *v = dot8(row, &w[m * flat..(m + 1) * flat]);
                }
            });
            out
        } else {
            (0..mix_hc * n)
                .into_par_iter()
                .map(|m| {
                    w[m * flat..(m + 1) * flat]
                        .iter()
                        .zip(rows.iter())
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                })
                .collect()
        };

        // Tokens are independent: each is computed in the order a single token would be.
        let per_token: Vec<Coefficients> = (0..n)
            .into_par_iter()
            .map(|t| {
                let row = &rows[t * flat..(t + 1) * flat];
                let ss: f32 = if n > 1 {
                    dot8(row, row)
                } else {
                    row.iter().map(|v| v * v).sum()
                };
                self.coefficients(&mixes[t * mix_hc..(t + 1) * mix_hc], ss)
            })
            .collect();
        Ok(SinkhornMixes::of(per_token))
    }

    /// The pre, post and comb coefficients of 1 token from its projection `dots` and the sum
    /// of the squares of its residual row `ss`.
    fn coefficients(&self, dots: &[f32], ss: f32) -> Coefficients {
        let hc = self.meta.streams;
        let flat = hc * self.dim;
        let (scale, base) = (&self.scale, &self.base);
        let (iters, hc_eps, norm_eps) = (self.meta.iterations, self.meta.eps, self.norm_eps);
        let rsqrt = 1.0 / (ss / flat as f32 + norm_eps).sqrt();
        let m: Vec<f32> = dots.iter().map(|v| v * rsqrt).collect();
        let pre_t: Vec<f32> = (0..hc)
            .map(|c| sigmoid(m[c] * scale[0] + base[c]) + hc_eps)
            .collect();
        let post_t: Vec<f32> = (0..hc)
            .map(|c| 2.0 * sigmoid(m[hc + c] * scale[1] + base[hc + c]))
            .collect();
        let mut cm = vec![vec![0f32; hc]; hc];
        for i in 0..hc {
            for j in 0..hc {
                cm[i][j] = m[2 * hc + i * hc + j] * scale[2] + base[2 * hc + i * hc + j];
            }
        }
        sinkhorn(&mut cm, iters, hc_eps);
        (pre_t, post_t, cm)
    }

    /// The coefficients of every row of `r` `[b, seq, streams * dim]` and the sublayer input
    /// `[b, seq, dim]`: the streams summed by the pre mix `pre`, then normalised by `norm`
    /// `[dim]` with `eps`.
    ///
    /// The result holds the bits of [`Self::mixes`], then [`Self::pre`], then the host's RMS
    /// norm.
    /// With several tokens, each residual row is read once for all 3.
    /// The tokens run across the cores.
    pub fn mixes_and_input(
        &self,
        r: &Tensor,
        pre: &[Vec<f32>],
        norm: &Tensor,
        eps: f32,
    ) -> Result<(SinkhornMixes, Tensor)> {
        use rayon::prelude::*;
        let (hc, d) = (self.meta.streams, self.dim);
        let flat = hc * d;
        let (b, s, wide) = r.dims3()?;
        let n = b * s;
        let host_norm = matches!(norm.device(), Device::Cpu)
            && norm.dtype() == DType::F32
            && norm.dims() == [d];
        if n < 2 || !host_norm || wide != flat || pre.len() < n {
            let mixes = self.mixes(r)?;
            let input = crate::tensor::ops::rms_norm(&self.pre(r, pre)?, norm, eps)?;
            return Ok((mixes, input));
        }
        let xf = r.reshape((n, flat))?;
        let rows = dense_f32(&xf)?;
        let w = dense_f32(&self.func)?;
        // MEMORY: bounded by 1 vector: the norm's weight.
        let gamma = norm.to_vec1::<f32>()?;
        let mix_hc = self.meta.mix_rows();
        let mut input = vec![0f32; n * d];
        let per_token: Vec<Coefficients> = input
            .par_chunks_mut(d)
            .enumerate()
            .map(|(t, o)| {
                let row = &rows[t * flat..(t + 1) * flat];
                let dots: Vec<f32> = (0..mix_hc)
                    .map(|m| dot8(row, &w[m * flat..(m + 1) * flat]))
                    .collect();
                let coefficients = self.coefficients(&dots, dot8(row, row));
                for c in 0..hc {
                    let wc = pre[t][c];
                    let base = c * d;
                    for k in 0..d {
                        o[k] += wc * row[base + k];
                    }
                }
                let mut ss = 0f32;
                for &v in o.iter() {
                    ss += v * v;
                }
                let denom = (ss / d as f32 + eps).sqrt();
                for (v, &g) in o.iter_mut().zip(gamma.iter()) {
                    *v = (*v / denom) * g;
                }
                coefficients
            })
            .collect();
        let input = Tensor::from_vec(input, (b, s, d), &Device::Cpu)?;
        Ok((SinkhornMixes::of(per_token), input))
    }

    /// The sublayer input `[b, seq, dim]`: the streams of `r` `[b, seq, streams * dim]` summed,
    /// stream `c` of token `t` weighted by `pre[t][c]`.
    pub fn pre(&self, r: &Tensor, pre: &[Vec<f32>]) -> Result<Tensor> {
        use rayon::prelude::*;
        let (b, s, _) = r.dims3()?;
        let (hc, d) = (self.meta.streams, self.dim);
        let xv = dense_f32(r)?;
        let mut out = vec![0f32; b * s * d];
        out.par_chunks_mut(d).enumerate().for_each(|(t, o)| {
            for c in 0..hc {
                let w = pre[t][c];
                let base = (t * hc + c) * d;
                for k in 0..d {
                    o[k] += w * xv[base + k];
                }
            }
        });
        Tensor::from_vec(out, (b, s, d), &Device::Cpu)
    }

    /// The new residual `[b, seq, streams * dim]` from the sublayer output `out` `[b, seq, dim]`
    /// and the residual `residual` the sublayer read.
    ///
    /// Stream `j` is `post[j] * out + sum_i comb[i][j] * residual_i`, per token.
    pub fn post(
        &self,
        out: &Tensor,
        residual: &Tensor,
        post: &[Vec<f32>],
        comb: &[Vec<Vec<f32>>],
    ) -> Result<Tensor> {
        use rayon::prelude::*;
        let (b, s, d) = out.dims3()?;
        let hc = self.meta.streams;
        let xv = dense_f32(out)?;
        let rv = dense_f32(residual)?;
        let mut res = vec![0f32; b * s * hc * d];
        res.par_chunks_mut(hc * d)
            .enumerate()
            .for_each(|(t, token)| {
                for j in 0..hc {
                    let o = j * d;
                    let pj = post[t][j];
                    for k in 0..d {
                        token[o + k] = pj * xv[t * d + k];
                    }
                    for (i, crow) in comb[t].iter().enumerate() {
                        let c = crow[j];
                        let r = (t * hc + i) * d;
                        for k in 0..d {
                            token[o + k] += c * rv[r + k];
                        }
                    }
                }
            });
        Tensor::from_vec(res, (b, s, hc * d), &Device::Cpu)
    }

    /// `r` `[b, seq, streams * dim]` with `delta` `[dim]` added to every stream, stream `j`
    /// scaled by `post[j]`.
    ///
    /// The result is what [`Self::post`] gives when `delta` is part of the sublayer output.
    pub fn add_to_streams(&self, r: &Tensor, post: &[f32], delta: &[f32]) -> Result<Tensor> {
        let (b, s, wide) = r.dims3()?;
        let (hc, d) = (self.meta.streams, self.dim);
        // MEMORY: bounded by 1 forward's rows: the output has the size of `r`.
        let mut out = r.flatten_all()?.to_vec1::<f32>()?;
        for (j, copy) in out.chunks_mut(d).enumerate() {
            let pj = post[j % hc];
            for (o, v) in copy.iter_mut().zip(delta) {
                *o += pj * v;
            }
        }
        Tensor::from_vec(out, (b, s, wide), &Device::Cpu)
    }
}

/// The elements of a host f32 tensor in row-major order: borrowed when the tensor owns exactly
/// them, copied otherwise.
fn dense_f32(t: &Tensor) -> Result<std::borrow::Cow<'_, [f32]>> {
    if t.is_contiguous() {
        if let Ok(v) = t.cpu_f32_data() {
            if v.len() == t.elem_count() {
                return Ok(std::borrow::Cow::Borrowed(v));
            }
        }
    }
    // MEMORY: bounded by its input: a host copy of `t`, 1 forward's rows or 1 weight.
    Ok(std::borrow::Cow::Owned(t.flatten_all()?.to_vec1::<f32>()?))
}

/// The dot product of `a` and `b` in 8 independent lanes, summed lane by lane, then the tail.
fn dot8(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0f32; 8];
    let chunks = a.len() / 8;
    for c in 0..chunks {
        for l in 0..8 {
            lanes[l] += a[c * 8 + l] * b[c * 8 + l];
        }
    }
    let mut sum = lanes.iter().sum::<f32>();
    for i in chunks * 8..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Make `cm` doubly stochastic: a row softmax plus the floor, 1 column normalisation, then
/// `iters - 1` passes of a row and a column normalisation.
fn sinkhorn(cm: &mut [Vec<f32>], iters: usize, eps: f32) {
    let hc = cm.len();
    for row in cm.iter_mut() {
        let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut den = 0f32;
        for v in row.iter_mut() {
            *v = (*v - mx).exp();
            den += *v;
        }
        for v in row.iter_mut() {
            *v = *v / den + eps;
        }
    }
    normalise_cols(cm, hc, eps);
    for _ in 0..iters.saturating_sub(1) {
        normalise_rows(cm, eps);
        normalise_cols(cm, hc, eps);
    }
}

/// Each row divided by its sum plus `eps`.
fn normalise_rows(cm: &mut [Vec<f32>], eps: f32) {
    for row in cm.iter_mut() {
        let sum: f32 = row.iter().sum::<f32>() + eps;
        for v in row.iter_mut() {
            *v /= sum;
        }
    }
}

/// Each column divided by its sum plus `eps`.
fn normalise_cols(cm: &mut [Vec<f32>], hc: usize, eps: f32) {
    for j in 0..hc {
        let sum: f32 = (0..hc).map(|i| cm[i][j]).sum::<f32>() + eps;
        for row in cm.iter_mut() {
            row[j] /= sum;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::generic_transformer::wide_sparse_frozen as frozen;
    use crate::tensor::quantized::gguf_file::{Content, Value, VersionedMagic};
    use std::collections::HashMap;

    const HC: usize = 4;
    const DIM: usize = 20;
    const ITERS: usize = 20;
    const HC_EPS: f32 = 1e-6;
    const NORM_EPS: f32 = 1e-6;

    /// `n` values in `[-1, 1)` drawn from `seed` by a 64-bit linear congruential generator.
    fn noise(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    fn meta() -> SinkhornMeta {
        SinkhornMeta {
            streams: HC,
            iterations: ITERS,
            eps: HC_EPS,
        }
    }

    /// The projection, scales and biases of one sublayer, drawn from `seed`.
    fn weights(seed: u64) -> (Tensor, Tensor, Tensor) {
        let rows = meta().mix_rows();
        let func =
            Tensor::from_vec(noise(rows * HC * DIM, seed), (rows, HC * DIM), &Device::Cpu).unwrap();
        let scale = Tensor::from_vec(vec![0.7f32, 1.3, 2.1], 3, &Device::Cpu).unwrap();
        let base = Tensor::from_vec(noise(rows, seed + 1), rows, &Device::Cpu).unwrap();
        (func, scale, base)
    }

    fn mixer(seed: u64) -> SinkhornMixer {
        let (func, scale, base) = weights(seed);
        SinkhornMixer::new(&func, &scale, &base, meta(), DIM, NORM_EPS).unwrap()
    }

    fn flat(t: &Tensor) -> Vec<f32> {
        t.flatten_all().unwrap().to_vec1::<f32>().unwrap()
    }

    /// The coefficients, the collapsed input and the new residual have the recorded bits of the
    /// V4.1 hyper-connections on the same residual and weights, for a batch and for a single
    /// token.
    #[test]
    fn the_mixes_pre_and_post_give_the_bits_of_the_v41_hyper_connections() {
        for (seq, seed) in [(7usize, 11u64), (1, 23)] {
            let (func, scale, base) = weights(seed);
            let m = SinkhornMixer::new(&func, &scale, &base, meta(), DIM, NORM_EPS).unwrap();
            let values = noise(seq * HC * DIM, seed + 2);
            let r = Tensor::from_vec(values, (1, seq, HC * DIM), &Device::Cpu).unwrap();
            let key = |part: &str| format!("sinkhorn {seq} {part}");

            let got = m.mixes(&r).unwrap();
            frozen::expect_f32("units", &key("pre"), &got.pre.concat());
            frozen::expect_f32("units", &key("post"), &got.post.concat());
            frozen::expect_f32("units", &key("comb"), &got.comb.concat().concat());

            let collapsed = m.pre(&r, &got.pre).unwrap();
            assert_eq!(collapsed.dims(), [1, seq, DIM]);
            frozen::expect_f32("units", &key("collapsed"), &flat(&collapsed));

            let out =
                Tensor::from_vec(noise(seq * DIM, seed + 3), (1, seq, DIM), &Device::Cpu).unwrap();
            let next = m.post(&out, &r, &got.post, &got.comb).unwrap();
            assert_eq!(next.dims(), [1, seq, HC * DIM]);
            frozen::expect_f32("units", &key("next"), &flat(&next));
        }
    }

    /// The coefficients and the normalised input read in 1 pass over the rows have the bits of
    /// the coefficients, the pre mix and the host's RMS norm taken apart, for a batch and for a
    /// single token.
    #[test]
    fn the_mixes_and_input_in_one_pass_keep_the_bits_of_the_3_steps() {
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for (seq, seed) in [(7usize, 31u64), (1, 37)] {
            let m = mixer(seed);
            let r = Tensor::from_vec(
                noise(seq * HC * DIM, seed + 2),
                (1, seq, HC * DIM),
                &Device::Cpu,
            )
            .unwrap();
            let pre: Vec<Vec<f32>> = (0..seq).map(|t| noise(HC, seed + 10 + t as u64)).collect();
            let gamma = Tensor::from_vec(noise(DIM, seed + 4), DIM, &Device::Cpu).unwrap();
            let want_mixes = m.mixes(&r).unwrap();
            let summed = m.pre(&r, &pre).unwrap();
            let want = crate::tensor::ops::rms_norm(&summed, &gamma, NORM_EPS).unwrap();
            let (got_mixes, got) = m.mixes_and_input(&r, &pre, &gamma, NORM_EPS).unwrap();
            assert_eq!(got.dims(), [1, seq, DIM]);
            assert_eq!(bits(&flat(&got)), bits(&flat(&want)), "{seq} rows: input");
            for (a, b) in [
                (got_mixes.pre.concat(), want_mixes.pre.concat()),
                (got_mixes.post.concat(), want_mixes.post.concat()),
                (
                    got_mixes.comb.concat().concat(),
                    want_mixes.comb.concat().concat(),
                ),
            ] {
                assert_eq!(bits(&a), bits(&b), "{seq} rows: coefficients");
            }
        }
    }

    /// After the Sinkhorn passes, which end on a column pass, every column of the comb sums to
    /// 1, the pre weights lie in `(eps, 1 + eps)` and the post weights in `(0, 2)`.
    #[test]
    fn the_comb_columns_sum_to_one_and_the_mixes_are_bounded() {
        let m = mixer(5);
        let seq = 3;
        let r =
            Tensor::from_vec(noise(seq * HC * DIM, 6), (1, seq, HC * DIM), &Device::Cpu).unwrap();
        let mixes = m.mixes(&r).unwrap();
        for t in 0..seq {
            for i in 0..HC {
                let col: f32 = (0..HC).map(|k| mixes.comb[t][k][i]).sum();
                assert!(
                    (col - 1.0).abs() < 1e-3,
                    "token {t} column {i} sums to {col}"
                );
            }
            for c in 0..HC {
                let (p, q) = (mixes.pre[t][c], mixes.post[t][c]);
                assert!(p > HC_EPS && p < 1.0 + HC_EPS, "pre {p}");
                assert!(q > 0.0 && q < 2.0, "post {q}");
            }
        }
    }

    /// Adding a share to the residual after the fact is what `post` gives when the share is in
    /// the sublayer output: `post(x + d) - post(x) = post_j * d` per stream.
    #[test]
    fn adding_to_the_streams_is_what_post_gives_a_larger_output() {
        let m = mixer(9);
        let x = Tensor::from_vec(
            (0..DIM).map(|i| i as f32 * 0.1).collect::<Vec<_>>(),
            (1, 1, DIM),
            &Device::Cpu,
        )
        .unwrap();
        let delta: Vec<f32> = (0..DIM).map(|i| 1.0 - i as f32 * 0.07).collect();
        let residual = Tensor::from_vec(
            (0..HC * DIM).map(|i| (i as f32).sin()).collect::<Vec<_>>(),
            (1, 1, HC * DIM),
            &Device::Cpu,
        )
        .unwrap();
        let post = vec![vec![0.5f32, 1.5, -0.25, 0.75]];
        let comb = vec![vec![vec![0.2f32; HC]; HC]];
        let plain = m.post(&x, &residual, &post, &comb).unwrap();
        let both = Tensor::from_vec(
            flat(&x)
                .iter()
                .zip(&delta)
                .map(|(a, b)| a + b)
                .collect::<Vec<_>>(),
            (1, 1, DIM),
            &Device::Cpu,
        )
        .unwrap();
        let want = flat(&m.post(&both, &residual, &post, &comb).unwrap());
        let got = flat(&m.add_to_streams(&plain, &post[0], &delta).unwrap());
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-5, "{g} vs {w}");
        }
        // The same share added by the V4.1 hyper-connections gave the same bits.
        frozen::expect_f32("units", "sinkhorn added", &got);
    }

    fn content(meta: &[(&str, Value)]) -> Content {
        let mut metadata = HashMap::new();
        for (k, v) in meta {
            metadata.insert(format!("a.{k}"), v.clone());
        }
        Content {
            magic: VersionedMagic::GgufV3,
            metadata,
            tensor_infos: HashMap::new(),
            tensor_data_offset: 0,
            mmap_owner: None,
        }
    }

    /// Both spellings of the stream count and of the passes are read, and a file with a
    /// low-rank gate is not of this kind.
    #[test]
    fn the_metadata_names_the_sinkhorn_kind() {
        let dotted = content(&[
            ("hyper_connection.count", Value::U32(4)),
            ("hyper_connection.sinkhorn_iterations", Value::U32(20)),
            ("hyper_connection.epsilon", Value::F32(1e-6)),
        ]);
        assert_eq!(SinkhornMeta::from_gguf(&dotted, "a"), Some(meta()));
        let underscored = content(&[
            ("hyper_connection_mult", Value::U32(4)),
            ("hyper_connection_sinkhorn_iters", Value::U32(20)),
            ("hyper_connection.epsilon", Value::F32(1e-6)),
        ]);
        assert_eq!(SinkhornMeta::from_gguf(&underscored, "a"), Some(meta()));
        let low_rank = content(&[
            ("hyper_connection.count", Value::U32(4)),
            ("hyper_connection.low_rank", Value::U32(8)),
            ("hyper_connection.sinkhorn_iterations", Value::U32(20)),
            ("hyper_connection.epsilon", Value::F32(1e-6)),
        ]);
        assert_eq!(SinkhornMeta::from_gguf(&low_rank, "a"), None);
        let one = content(&[
            ("hyper_connection.count", Value::U32(1)),
            ("hyper_connection.sinkhorn_iterations", Value::U32(20)),
            ("hyper_connection.epsilon", Value::F32(1e-6)),
        ]);
        assert_eq!(SinkhornMeta::from_gguf(&one, "a"), None);
    }

    /// A projection of the wrong height is refused.
    #[test]
    fn a_projection_of_the_wrong_shape_is_refused() {
        let (func, scale, base) = weights(3);
        let short = func.narrow(0, 0, meta().mix_rows() - 1).unwrap();
        assert!(SinkhornMixer::new(&short, &scale, &base, meta(), DIM, NORM_EPS).is_err());
    }
}
