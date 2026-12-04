//! The Mamba-3 MIMO mixer of the Olala model, and its recurrence token by token.
//!
//! Each head keeps a state of `P x N`.
//! A token's input is the sum over the ranks of its key times its value.
//! The state decays by `exp(adt)`, takes the previous input weighted by `(1 - trap) * dt` and
//! the current one weighted by `trap * dt`.
//! A rank's output is the state read by its query.
//! The math is the reference's `_mamba3_mimo_torch_segment`, which computes it by blocks.

use super::diff_tpa::{f32_tensor, Projection, Weight};
use super::mla::rms_norm_row;
use crate::tensor::{DType, Device, Error, Result, Tensor};

/// The outputs `[S, R, H, P]` of the recurrence over `S` tokens.
/// `q`, `k` are `[S, R, H, N]`, biased and rotated; `v` is `[S, R, H, P]`; `adt`, `dt` and
/// `trap` are `[S, H]`, `trap` already through its sigmoid.
/// `state` `[H, P, N]` is the state before the first token, advanced to after the last.
/// `prev_u` `[H, P, N]` is the input of the token before the first, advanced to the last's.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mimo_scan(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    adt: &[f32],
    dt: &[f32],
    trap: &[f32],
    dims: MimoDims,
    state: &mut [f32],
    prev_u: &mut [f32],
) -> Vec<f32> {
    let s = dims.s;
    let r = dims.r;
    let h = dims.h;
    let n = dims.n;
    let p = dims.p;

    // Output: [S, R, H, P].
    // MEMORY: bounded by the rows of 1 forward.
    let mut o = vec![0.0f32; s * r * h * p];
    // Per-token u: [P, N], recomputed each step.
    let mut u_cur = vec![0.0f32; p * n];

    for t in 0..s {
        for hi in 0..h {
            let a_t = adt[t * h + hi].exp();
            let gam_t = trap[t * h + hi] * dt[t * h + hi];
            let dlt_t = (1.0f32 - trap[t * h + hi]) * dt[t * h + hi];

            // Zero u_cur for this head.
            for i in 0..(p * n) {
                u_cur[i] = 0.0f32;
            }

            // u_cur[p,n] = sum_r k[t,r,h,n] * v[t,r,h,p]
            for ri in 0..r {
                let k_base = ((t * r + ri) * h + hi) * n;
                let v_base = ((t * r + ri) * h + hi) * p;
                for pi in 0..p {
                    let v_val = v[v_base + pi];
                    for ni in 0..n {
                        u_cur[pi * n + ni] += k[k_base + ni] * v_val;
                    }
                }
            }

            // state_t = a_t * (state_{t-1} + dlt_t * prev_u) + gam_t * u_cur
            let st_base = hi * p * n;
            for pi in 0..p {
                for ni in 0..n {
                    let idx = st_base + pi * n + ni;
                    state[idx] =
                        a_t * (state[idx] + dlt_t * prev_u[idx]) + gam_t * u_cur[pi * n + ni];
                }
            }

            // Copy u_cur into prev_u for this head.
            for pi in 0..p {
                for ni in 0..n {
                    prev_u[st_base + pi * n + ni] = u_cur[pi * n + ni];
                }
            }
        }

        // o[t,r,h,p] = sum_n state[h,p,n] * q[t,r,h,n]
        for ri in 0..r {
            let q_base = ((t * r + ri) * h) * n;
            let o_base = (t * r + ri) * h * p;
            for hi in 0..h {
                let st_base = hi * p * n;
                for pi in 0..p {
                    let st_row = st_base + pi * n;
                    let q_row = q_base + hi * n;
                    let mut acc = 0.0f32;
                    for ni in 0..n {
                        acc += state[st_row + ni] * q[q_row + ni];
                    }
                    o[o_base + hi * p + pi] = acc;
                }
            }
        }
    }

    o
}

/// Dimensions of the MIMO mixer: sequence, rank, heads, key dim, value dim.
pub(crate) struct MimoDims {
    pub s: usize,
    pub r: usize,
    pub h: usize,
    pub n: usize,
    pub p: usize,
}

/// The reference's floor under minus each token's decay rate.
const DECAY_FLOOR: f32 = 1e-4;
/// The reference's share of a key's lanes that its rotary turns.
const ROTARY_SHARE: f32 = 0.5;
/// The input above which the reference's softplus is the identity.
const SOFTPLUS_THRESHOLD: f32 = 20.0;

/// The settings of one Mamba-3 MIMO layer that its tensors do not carry.
#[derive(Clone, Debug)]
pub struct Mamba3Settings {
    /// The epsilon of the key, query and output norms.
    pub norm_eps: f32,
    /// The norm gains are stored as offsets from 1.
    pub zero_centered_gamma: bool,
}

/// The sizes of one layer, read from its tensors.
#[derive(Clone, Copy, Debug)]
struct Mamba3Dims {
    heads: usize,
    /// `P`: the lanes of a head's input and output.
    head_dim: usize,
    /// `N`: the lanes of a key and of a query.
    state_dim: usize,
    /// `R`: the ranks each token's input is the sum over.
    rank: usize,
    /// The groups of heads that share one key and one query.
    groups: usize,
    /// `A`: the angles of the rotary, each turning one pair of lanes.
    angles: usize,
}

/// What the layer carries from one token to the next: the reference's 4 decode states.
#[derive(Clone, Debug)]
pub struct Mamba3State {
    /// The rotary angle of each head, reduced to one turn, `[H, A]`.
    pub angle: Vec<f32>,
    /// The recurrence's state, `[H, P, N]`.
    pub ssm: Vec<f32>,
    /// The last token's keys, biased and rotated, `[R, H, N]`.
    pub k: Vec<f32>,
    /// The last token's input before the rank projection, `[H, P]`.
    pub v: Vec<f32>,
}

impl Mamba3State {
    /// The bytes the state holds on the host.
    pub fn bytes(&self) -> u64 {
        let n = self.angle.len() + self.ssm.len() + self.k.len() + self.v.len();
        (n * std::mem::size_of::<f32>()) as u64
    }

    /// The bytes the state of a layer holds, from its tensors' shapes: `[H, R, P]` of its rank
    /// projection of the input and `[H, R, N]` of its key bias.
    /// The size does not depend on the tokens read.
    pub fn bytes_of(mimo: (usize, usize, usize), key_bias: (usize, usize, usize)) -> u64 {
        let (heads, rank, head_dim) = mimo;
        let state_dim = key_bias.2;
        let n = heads * angle_count(state_dim)
            + heads * head_dim * state_dim
            + rank * heads * state_dim
            + heads * head_dim;
        (n * std::mem::size_of::<f32>()) as u64
    }
}

/// The Mamba-3 MIMO mixer of one layer, on the host.
/// Its output is the heads' outputs `[H * P]`, before the layer's output projection.
pub struct Mamba3Mimo {
    dims: Mamba3Dims,
    settings: Mamba3Settings,
    /// Per head: `z`, `x`, `dt`, `A` and `trap`.
    in_proj: Projection,
    /// The keys and queries of each group and rank, then the raw angles.
    in_proj_dyn: Projection,
    /// `[H]`
    dt_bias: Vec<f32>,
    /// The skip weight of each head, `[H]`.
    d: Vec<f32>,
    /// The key and query biases, `[H, R, N]`.
    k_bias: Vec<f32>,
    q_bias: Vec<f32>,
    /// The key and query norm gains, `[N]`, offsets added.
    k_norm: Vec<f32>,
    q_norm: Vec<f32>,
    /// The rank projections of the input, the gate and the output, `[H, R, P]`.
    mimo_x: Vec<f32>,
    mimo_z: Vec<f32>,
    mimo_out: Vec<f32>,
    /// The gain of the norm over the heads' outputs, `[H * P]`, when the layer has one.
    output_norm: Option<Vec<f32>>,
    pub state: Option<Mamba3State>,
    /// Times the state was replaced or dropped.
    pub(super) moves: u64,
}

/// `t` flattened to host values.
fn floats(t: &Tensor) -> Result<Vec<f32>> {
    // MEMORY: bounded by the rows of 1 forward.
    t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()
}

/// The values of the vector `w`, held F32.
fn vector(w: &Weight) -> Result<Vec<f32>> {
    // MEMORY: bounded by 1 vector of 1 layer.
    f32_tensor(w)?.flatten_all()?.to_vec1::<f32>()
}

fn softplus(x: f32) -> f32 {
    if x > SOFTPLUS_THRESHOLD {
        x
    } else {
        x.exp().ln_1p()
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// The angles of a key of `state_dim` lanes.
/// The reference turns a share of the lanes, an even count of them, one angle per pair.
fn angle_count(state_dim: usize) -> usize {
    let turned = (state_dim as f32 * ROTARY_SHARE) as usize;
    (turned - turned % 2) / 2
}

/// `row` `[N]` turned by `cos` and `sin` `[A]`: lane `i` with lane `i + N / 2`, for `i < A`.
fn rotate(row: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = row.len() / 2;
    for (i, (c, s)) in cos.iter().zip(sin).enumerate() {
        let (x0, x1) = (row[i], row[half + i]);
        row[i] = x0 * c - x1 * s;
        row[half + i] = x0 * s + x1 * c;
    }
}

impl Mamba3Mimo {
    /// The layer whose tensors `get` returns by their name in the reference's mixer module.
    /// The sizes follow from the tensors' shapes.
    pub fn load(settings: Mamba3Settings, get: impl Fn(&str) -> Option<Weight>) -> Result<Self> {
        let need =
            |key: &str| get(key).ok_or_else(|| Error(format!("mamba3: missing tensor {key}")));
        let in_proj = Projection::load(&get, "in_proj")?;
        let in_proj_dyn = Projection::load(&get, "in_proj_dyn")?;
        let mimo = need("in_proj_mimo_x")?;
        let (heads, rank, head_dim) = mimo.shape().dims3()?;
        let k_bias = need("B_bias")?;
        let state_dim = k_bias.shape().dims3()?.2;
        let angles = angle_count(state_dim);
        let dyn_rows = in_proj_dyn.out_rows();
        let per_group = 2 * rank * state_dim;
        let groups = dyn_rows.saturating_sub(angles) / per_group.max(1);
        let in_rows = in_proj.out_rows();
        if groups == 0
            || groups * per_group + angles != dyn_rows
            || !heads.is_multiple_of(groups)
            || in_rows != heads * (2 * head_dim + 3)
        {
            return Err(Error(format!(
                "mamba3: {in_rows} input rows and {dyn_rows} key rows do not fit {heads} heads \
                 of {head_dim} lanes, rank {rank} and keys of {state_dim} lanes"
            )));
        }
        let gain = |key: &str| -> Result<Option<Vec<f32>>> {
            let Some(w) = get(key) else {
                return Ok(None);
            };
            let mut w = vector(&w)?;
            if settings.zero_centered_gamma {
                w.iter_mut().for_each(|g| *g += 1.0);
            }
            Ok(Some(w))
        };
        let need_gain =
            |key: &str| gain(key)?.ok_or_else(|| Error(format!("mamba3: missing tensor {key}")));
        Ok(Self {
            dims: Mamba3Dims {
                heads,
                head_dim,
                state_dim,
                rank,
                groups,
                angles,
            },
            in_proj,
            in_proj_dyn,
            dt_bias: vector(&need("dt_bias")?)?,
            d: vector(&need("D")?)?,
            k_bias: vector(&k_bias)?,
            q_bias: vector(&need("C_bias")?)?,
            k_norm: need_gain("B_norm.norm.weight")?,
            q_norm: need_gain("C_norm.norm.weight")?,
            mimo_x: vector(&mimo)?,
            mimo_z: vector(&need("in_proj_mimo_z")?)?,
            mimo_out: vector(&need("out_proj_mimo")?)?,
            output_norm: gain("output_norm.norm.weight")?,
            settings,
            state: None,
            moves: 0,
        })
    }

    /// The width of the mixer's output: every head's lanes.
    pub fn out_width(&self) -> usize {
        self.dims.heads * self.dims.head_dim
    }

    /// The bytes the mixer's weights hold on the host: its projections as stored, its vectors
    /// in F32.
    pub fn weight_bytes(&self) -> u64 {
        let vectors = [
            &self.dt_bias,
            &self.d,
            &self.k_bias,
            &self.q_bias,
            &self.k_norm,
            &self.q_norm,
            &self.mimo_x,
            &self.mimo_z,
            &self.mimo_out,
        ]
        .into_iter()
        .chain(self.output_norm.iter())
        .map(Vec::len)
        .sum::<usize>();
        self.in_proj.bytes()
            + self.in_proj_dyn.bytes()
            + (vectors * std::mem::size_of::<f32>()) as u64
    }

    /// The bytes the mixer's state holds, as [`Mamba3State::bytes_of`] counts them.
    pub fn state_bytes(&self) -> u64 {
        let Mamba3Dims {
            heads,
            head_dim,
            state_dim,
            rank,
            ..
        } = self.dims;
        Mamba3State::bytes_of((heads, rank, head_dim), (heads, rank, state_dim))
    }

    /// The mixed tokens of `x` `[1, seq, hidden]`, `[1, seq, H * P]`.
    /// Starts from a zero state at position 0 and continues from the state otherwise.
    pub fn forward(&mut self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let (b, seq, hidden) = x.dims3()?;
        if b != 1 {
            return Err(Error::msg("the Mamba-3 mixer keeps one sequence's state"));
        }
        if index_pos == 0 && self.state.is_some() {
            self.state = None;
            self.moves += 1;
        }
        let (device, dtype) = (x.device().clone(), x.dtype());
        let host = x
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .reshape((seq, hidden))?;
        let y = self.run(&host)?;
        Tensor::from_vec(y, (1, seq, self.out_width()), &Device::Cpu)?
            .to_device(&device)?
            .to_dtype(dtype)
    }

    /// The outputs `[seq, H * P]` of the rows `x` `[seq, hidden]`, the state advanced over them.
    fn run(&mut self, x: &Tensor) -> Result<Vec<f32>> {
        let Mamba3Dims {
            heads: h,
            head_dim: p,
            state_dim: n,
            rank: r,
            groups: g,
            angles: a,
        } = self.dims;
        let s = x.dims()[0];
        let zx = floats(&self.in_proj.forward(x)?)?;
        let bc = floats(&self.in_proj_dyn.forward(x)?)?;
        let width = 2 * p + 3;
        let dyn_width = 2 * g * r * n + a;
        let heads_per_group = h / g;

        // The gate, the input and the step sizes of each token and head.
        // MEMORY: bounded by the rows of 1 forward.
        let mut z = vec![0f32; s * h * p];
        // MEMORY: bounded by the rows of 1 forward.
        let mut xs = vec![0f32; s * h * p];
        // MEMORY: bounded by the rows of 1 forward.
        let (mut dt, mut adt, mut trap) = (vec![0f32; s * h], vec![0f32; s * h], vec![0f32; s * h]);
        for t in 0..s {
            for hi in 0..h {
                let row = &zx[(t * h + hi) * width..][..width];
                let at = (t * h + hi) * p;
                z[at..at + p].copy_from_slice(&row[..p]);
                xs[at..at + p].copy_from_slice(&row[p..2 * p]);
                let step = softplus(row[2 * p] + self.dt_bias[hi]);
                let rate = (-softplus(row[2 * p + 1])).min(-DECAY_FLOOR);
                dt[t * h + hi] = step;
                adt[t * h + hi] = rate * step;
                trap[t * h + hi] = sigmoid(row[2 * p + 2]);
            }
        }

        // Keys and queries `[S, R, H, N]`: each group's, normed, then each head's bias.
        // MEMORY: bounded by the rows of 1 forward.
        let mut k = vec![0f32; s * r * h * n];
        // MEMORY: bounded by the rows of 1 forward.
        let mut q = vec![0f32; s * r * h * n];
        let eps = self.settings.norm_eps;
        let q_offset = g * r * n;
        for t in 0..s {
            for ri in 0..r {
                for hi in 0..h {
                    let gi = hi / heads_per_group;
                    let src = t * dyn_width + (gi * r + ri) * n;
                    let dst = ((t * r + ri) * h + hi) * n;
                    let bias = (hi * r + ri) * n;
                    let kr = &mut k[dst..dst + n];
                    kr.copy_from_slice(&bc[src..src + n]);
                    rms_norm_row(kr, &self.k_norm, eps);
                    kr.iter_mut()
                        .zip(&self.k_bias[bias..bias + n])
                        .for_each(|(v, b)| *v += b);
                    let qr = &mut q[dst..dst + n];
                    qr.copy_from_slice(&bc[src + q_offset..src + q_offset + n]);
                    rms_norm_row(qr, &self.q_norm, eps);
                    qr.iter_mut()
                        .zip(&self.q_bias[bias..bias + n])
                        .for_each(|(v, b)| *v += b);
                }
            }
        }

        // The rotary: each head's angle accumulates `tanh(raw) * dt * pi` over the tokens.
        let mut angle = match &self.state {
            Some(st) => st.angle.clone(),
            None => vec![0f32; h * a],
        };
        let (mut cos, mut sin) = (vec![0f32; a], vec![0f32; a]);
        for t in 0..s {
            let raw = &bc[t * dyn_width + 2 * q_offset..][..a];
            for hi in 0..h {
                for ai in 0..a {
                    let turn = &mut angle[hi * a + ai];
                    *turn += raw[ai].tanh() * dt[t * h + hi] * std::f32::consts::PI;
                    cos[ai] = turn.cos();
                    sin[ai] = turn.sin();
                }
                for ri in 0..r {
                    let at = ((t * r + ri) * h + hi) * n;
                    rotate(&mut q[at..at + n], &cos, &sin);
                    rotate(&mut k[at..at + n], &cos, &sin);
                }
            }
        }

        // Each rank's input: the token's input times the rank's projection, `[S, R, H, P]`.
        // MEMORY: bounded by the rows of 1 forward.
        let mut v = vec![0f32; s * r * h * p];
        for t in 0..s {
            for ri in 0..r {
                for hi in 0..h {
                    let dst = ((t * r + ri) * h + hi) * p;
                    let src = (t * h + hi) * p;
                    let w = (hi * r + ri) * p;
                    for pi in 0..p {
                        v[dst + pi] = xs[src + pi] * self.mimo_x[w + pi];
                    }
                }
            }
        }

        // The recurrence, from the state and the previous token's input.
        // MEMORY: bounded 1 layer's recurrent state.
        let (mut ssm, mut prev_u) = (vec![0f32; h * p * n], vec![0f32; h * p * n]);
        if let Some(st) = &self.state {
            ssm.copy_from_slice(&st.ssm);
            for ri in 0..r {
                for hi in 0..h {
                    let kr = &st.k[(ri * h + hi) * n..][..n];
                    for pi in 0..p {
                        let vi = st.v[hi * p + pi] * self.mimo_x[(hi * r + ri) * p + pi];
                        let u = &mut prev_u[(hi * p + pi) * n..][..n];
                        u.iter_mut().zip(kr).for_each(|(u, k)| *u += k * vi);
                    }
                }
            }
        }
        let dims = MimoDims { s, r, h, n, p };
        let o = mimo_scan(&q, &k, &v, &adt, &dt, &trap, dims, &mut ssm, &mut prev_u);

        // The skip, the gate, then the sum over the ranks by the output projection.
        // MEMORY: bounded by the rows of 1 forward.
        let mut y = vec![0f32; s * h * p];
        for t in 0..s {
            for ri in 0..r {
                for hi in 0..h {
                    let at = ((t * r + ri) * h + hi) * p;
                    let w = (hi * r + ri) * p;
                    for pi in 0..p {
                        let gate = z[(t * h + hi) * p + pi] * self.mimo_z[w + pi];
                        let out = (o[at + pi] + self.d[hi] * v[at + pi]) * gate * sigmoid(gate);
                        y[(t * h + hi) * p + pi] += self.mimo_out[w + pi] * out;
                    }
                }
            }
        }
        if let Some(gain) = &self.output_norm {
            for row in y.chunks_exact_mut(h * p) {
                rms_norm_row(row, gain, eps);
            }
        }

        let turn = 2.0 * std::f32::consts::PI;
        angle.iter_mut().for_each(|t| *t = t.rem_euclid(turn));
        let last = s - 1;
        self.state = Some(Mamba3State {
            angle,
            ssm,
            k: k[last * r * h * n..].to_vec(),
            v: xs[last * h * p..].to_vec(),
        });
        Ok(y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mimo_scan_matches_block_reference() {
        let s: usize = 5;
        let r: usize = 2;
        let h: usize = 2;
        let n: usize = 4;
        let p: usize = 3;
        let dims = MimoDims { s, r, h, n, p };

        let q: [f32; 80] = [
            -1.1258398294448853,
            -1.152360200881958,
            -0.2505785822868347,
            -0.4338788092136383,
            0.8487103581428528,
            0.6920091509819031,
            -0.31601276993751526,
            -2.1152193546295166,
            0.32227492332458496,
            -1.2633347511291504,
            0.34998318552970886,
            0.30813392996788025,
            0.11984150856733322,
            1.237657904624939,
            1.1167771816253662,
            -0.2472781538963318,
            -1.3526537418365479,
            -1.6959311962127686,
            0.5666506290435791,
            0.7935083508491516,
            0.5988394618034363,
            -1.5550950765609741,
            -0.3413603901863098,
            1.85300612449646,
            0.750189483165741,
            -0.5854975581169128,
            -0.1733967512845993,
            0.18347793817520142,
            1.3893661499023438,
            1.586334228515625,
            0.946298360824585,
            -0.843676745891571,
            -0.6135830879211426,
            0.03159274160861969,
            -0.4926769733428955,
            0.2484147548675537,
            0.4396958351135254,
            0.11241118609905243,
            0.6407923698425293,
            0.441156268119812,
            -0.10230965167284012,
            0.7924439907073975,
            -0.28966769576072693,
            0.05250748619437218,
            0.5228604674339294,
            2.3022053241729736,
            -1.4688938856124878,
            -1.586688756942749,
            -0.6730899214744568,
            0.8728312253952026,
            1.0553574562072754,
            0.17784371972084045,
            -0.23033547401428223,
            -0.3917543888092041,
            0.5432947278022766,
            -0.3951575458049774,
            -0.4462171792984009,
            0.7440207004547119,
            1.5209795236587524,
            3.4105026721954346,
            -1.5311843156814575,
            -1.2341350317001343,
            1.8197252750396729,
            -0.5515286922454834,
            -0.5692480802536011,
            0.9199714064598083,
            1.1108161211013794,
            1.2898740768432617,
            -1.4781739711761475,
            2.567232847213745,
            -0.4731197953224182,
            0.3355507552623749,
            -1.6293259859085083,
            -0.54974365234375,
            -0.47983425855636597,
            -0.4996815323829651,
            -1.0669803619384766,
            1.114939570426941,
            -0.14067143201828003,
            0.8057535886764526,
        ];
        let k: [f32; 80] = [
            -0.09334823489189148,
            0.6870502233505249,
            -0.8383153676986694,
            0.0008918217499740422,
            0.8418940901756287,
            -0.4000341594219208,
            1.0394619703292847,
            0.3581531047821045,
            -0.24600094556808472,
            2.302516460418701,
            -1.881689190864563,
            -0.049727022647857666,
            -1.0449786186218262,
            -0.9565008282661438,
            0.03353185951709747,
            0.7100865840911865,
            1.6458669900894165,
            -1.3601689338684082,
            0.34456542134284973,
            0.5198677182197571,
            -2.6133224964141846,
            -1.6964744329452515,
            -0.22824178636074066,
            0.2799549996852875,
            0.24692639708518982,
            0.07688700407743454,
            0.33800581097602844,
            0.45440176129341125,
            0.4569401443004608,
            -0.8653713464736938,
            0.7813079357147217,
            -0.926789402961731,
            -0.21883368492126465,
            -2.435065269470215,
            -0.07291475683450699,
            -0.0339864082634449,
            0.9625182747840881,
            0.34916824102401733,
            -0.9214619994163513,
            -0.05619478598237038,
            -0.6226984858512878,
            -0.4637221693992615,
            1.921782374382019,
            -0.4025455415248871,
            0.12390247732400894,
            1.1647834777832031,
            0.9233735203742981,
            1.3872952461242676,
            -0.8833757638931274,
            -0.41891348361968994,
            -0.8048264980316162,
            0.5656096339225769,
            0.6103646159172058,
            0.4668835401535034,
            1.9506571292877197,
            -1.0630985498428345,
            -0.07732575386762619,
            0.1163986474275589,
            -0.5939908027648926,
            -1.2439281940460205,
            -0.10209263116121292,
            -1.033548355102539,
            -0.3126388192176819,
            0.24578547477722168,
            -0.2596415579319,
            0.11833705008029938,
            0.2439592480659485,
            1.1646006107330322,
            0.2885761559009552,
            0.38659775257110596,
            -0.20106391608715057,
            -0.11792698502540588,
            0.19219905138015747,
            -0.7721568942070007,
            -1.9003453254699707,
            0.13067744672298431,
            -0.704293966293335,
            0.3147209584712982,
            0.15739288926124573,
            0.3853627145290375,
        ];
        let v: [f32; 60] = [
            0.9671456813812256,
            -0.9910827279090881,
            0.3016054332256317,
            -0.10731692612171173,
            0.998456597328186,
            -0.49871477484703064,
            0.7611109018325806,
            0.6183008551597595,
            0.31404855847358704,
            0.21333299577236176,
            -0.1200508326292038,
            0.36045971512794495,
            -0.31403499841690063,
            -1.0787080526351929,
            0.24081051349639893,
            -1.396227240562439,
            -0.06614404916763306,
            -0.3583550751209259,
            -1.5615617036819458,
            -0.3546432852745056,
            1.0810725688934326,
            0.13147805631160736,
            1.5735383033752441,
            0.7814299464225769,
            -1.0786579847335815,
            -0.720909833908081,
            1.4707926511764526,
            0.2756350040435791,
            0.6667810678482056,
            -0.9943896532058716,
            -1.189363956451416,
            -1.1959494352340698,
            -0.5596300959587097,
            0.5334718227386475,
            0.40688660740852356,
            0.3945865333080292,
            0.1715109646320343,
            0.876044750213623,
            -0.28708741068840027,
            1.0216400623321533,
            -0.07439491897821426,
            -1.0922236442565918,
            0.392026424407959,
            0.5945261120796204,
            -0.551833987236023,
            -2.889061212539673,
            -1.5099812746047974,
            1.0241153240203857,
            -0.3433358073234558,
            1.5712648630142212,
            0.19161488115787506,
            0.37994185090065,
            0.9711247086524963,
            1.4502501487731934,
            -0.0519091822206974,
            -0.6284307837486267,
            -0.14201079308986664,
            -0.5341457724571228,
            -0.5233790278434753,
            0.8615042567253113,
        ];
        let adt: [f32; 10] = [
            -0.38970082998275757,
            -0.15862078964710236,
            -0.21523497998714447,
            -0.35882455110549927,
            -0.36603841185569763,
            -0.4500456154346466,
            -0.23561683297157288,
            -0.30032017827033997,
            -0.40296471118927,
            -0.10658156871795654,
        ];
        let dt: [f32; 10] = [
            0.8753412365913391,
            0.17788490653038025,
            0.5562021136283875,
            0.47349244356155396,
            0.31299716234207153,
            0.6094769239425659,
            0.9221134185791016,
            0.41845619678497314,
            0.2828376591205597,
            0.383572518825531,
        ];
        let trap: [f32; 10] = [
            0.00442582368850708,
            0.7256969809532166,
            0.25986814498901367,
            0.16632986068725586,
            0.21194928884506226,
            0.7874780297279358,
            0.7647868394851685,
            0.883760929107666,
            0.6813615560531616,
            0.3330201506614685,
        ];

        // Reference o from the block algorithm with block=2.
        let ref_o: [f32; 60] = [
            -0.0073401727713644505,
            -0.002679843455553055,
            -0.0028486130759119987,
            -0.07532598078250885,
            -0.0361243300139904,
            -0.10071087628602982,
            -0.015261037275195122,
            -0.004198241047561169,
            -0.005847248248755932,
            -0.04924841597676277,
            0.10982540994882584,
            -0.1109946072101593,
            -1.734391212463379,
            -0.5784127116203308,
            -0.6075107455253601,
            -0.07467680424451828,
            0.37523648142814636,
            -0.04576399177312851,
            -0.5469268560409546,
            -0.47399917244911194,
            -0.06321240216493607,
            0.429190069437027,
            0.7321619987487793,
            -0.4490337371826172,
            0.5385186672210693,
            0.43953800201416016,
            0.020176835358142853,
            0.5511759519577026,
            0.5493966937065125,
            0.2678718566894531,
            0.9354207515716553,
            0.7100238800048828,
            -0.01847320795059204,
            0.9980241656303406,
            -0.0201723575592041,
            -1.3886730670928955,
            -0.2856276035308838,
            -0.3469512462615967,
            -0.5680742263793945,
            -0.05945156514644623,
            -0.2139551043510437,
            -0.1311534345149994,
            -2.2268238067626953,
            -1.9905760288238525,
            1.3563811779022217,
            -0.9724626541137695,
            -1.0941996574401855,
            0.5444898009300232,
            -0.6321951150894165,
            0.39269810914993286,
            0.24947857856750488,
            3.5642030239105225,
            1.4077787399291992,
            -0.019811898469924927,
            0.3164592385292053,
            1.0162676572799683,
            -0.4566633701324463,
            0.7068585753440857,
            0.3001556396484375,
            0.9011760950088501,
        ];
        // Reference final state [H, P, N] = [2, 3, 4].
        let ref_h: [f32; 24] = [
            -0.09865029901266098,
            0.8018167018890381,
            -0.8906793594360352,
            -0.33849743008613586,
            -0.6769036650657654,
            0.6139494180679321,
            -0.7055801749229431,
            0.1754635125398636,
            0.22870393097400665,
            -0.3624078333377838,
            0.14188557863235474,
            0.43063417077064514,
            0.9744892716407776,
            2.3717052936553955,
            1.713269591331482,
            -0.8149891495704651,
            0.6165007948875427,
            0.979119598865509,
            0.3350027799606323,
            -0.10745708644390106,
            -0.7867130637168884,
            -0.7648692727088928,
            -0.9649967551231384,
            0.9665538668632507,
        ];

        let mut state = vec![0.0f32; h * p * n];
        let mut prev_u = vec![0.0f32; h * p * n];
        let o = mimo_scan(
            &q[..],
            &k[..],
            &v[..],
            &adt[..],
            &dt[..],
            &trap[..],
            dims,
            &mut state,
            &mut prev_u,
        );

        for i in 0..60 {
            let diff = (o[i] - ref_o[i]).abs();
            assert!(diff < 1e-4, "o[{i}] off by {diff}");
        }
        for i in 0..24 {
            let diff = (state[i] - ref_h[i]).abs();
            assert!(diff < 1e-4, "state[{i}] off by {diff}");
        }
    }
}
