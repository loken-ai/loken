//! The token mixer of the Dragon model: an attention and a gated delta rule side by side over the
//! same normed row.
//!
//! The attention is of 1 of 3 kinds, read from the block's tensors:
//!
//! - local: rotated queries and keys over a window, its keys and values kept in the block's cache;
//! - shared: rotated queries over the keys and values the block before keeps;
//! - differential: unrotated queries scaled by the log of their position, 2 maps per pair of heads,
//!   the second weighted by 1 learned scalar and subtracted from the first.
//!
//! The delta rule convolves its queries, keys and values, normalises its queries and keys, and
//! reads its state.
//! Its output is gated by `silu` of its gate rows.
//! Each of the 2 outputs is RMS-normalised per head with its gains.
//! The mixer returns their mean: the block's output projection follows.
//!
//! The math is the reference's `DragonBlock.forward`.
//! Each value the reference casts to bfloat16 is rounded to bfloat16 here.
//! A forward reads its rows at the positions after those the mixer has read.

use super::diff_tpa::{f32_tensor, Projection, Weight};
use crate::tensor::{DType, Device, Error, Result, Tensor};
use std::sync::{Arc, Mutex};

/// The input above which the reference's softplus returns its input.
const SOFTPLUS_THRESHOLD: f32 = 20.0;
/// The epsilon of the reference's L2 norm of the delta rule's queries and keys.
const L2_EPS: f32 = 1e-6;

/// `x` rounded to bfloat16.
fn bf16(x: f32) -> f32 {
    half::bf16::from_f32(x).to_f32()
}

fn softplus(x: f32) -> f32 {
    if x > SOFTPLUS_THRESHOLD {
        x
    } else {
        x.exp().ln_1p()
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// The attention a block runs beside its delta rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DragonAttention {
    /// Rotated keys over a window, kept in the block's cache.
    Local,
    /// Rotated queries over the keys and values the block before keeps.
    Shared,
    /// Unrotated differential attention, its queries scaled by the log of their position.
    Differential,
}

/// The settings of one block, read from the model's header.
#[derive(Clone, Debug)]
pub struct DragonSettings {
    /// The block's index: the differential attention's weight of its second map starts from it.
    pub layer: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub rope_theta: f32,
    /// The earlier positions a local query sees besides its own, when bounded.
    pub window: Option<usize>,
    /// The earlier positions a differential query sees besides its own, when bounded.
    /// Past it, the log scale of the queries stops growing.
    pub differential_window: Option<usize>,
    /// The bound of the tanh cap of the local scores, when capped.
    pub local_softcap: Option<f32>,
    /// The bound of the tanh cap of the differential scores, when capped.
    pub differential_softcap: Option<f32>,
}

/// The keys and values a local block keeps, read by the block after it too.
#[derive(Clone, Debug, Default)]
pub struct DragonKv {
    /// The position of the first row kept.
    pub first: usize,
    /// The kept keys, `[rows, kv_heads, head_dim]`, rounded to bfloat16.
    pub keys: Vec<f32>,
    /// The kept values, laid out as the keys.
    pub values: Vec<f32>,
}

impl DragonKv {
    fn bytes(&self) -> u64 {
        ((self.keys.len() + self.values.len()) * std::mem::size_of::<f32>()) as u64
    }

    /// Drops the rows before position `from`.
    fn drop_before(&mut self, from: usize, row: usize) {
        if from > self.first {
            let rows = self.keys.len() / row.max(1);
            let dropped = (from - self.first).min(rows) * row;
            self.keys.drain(..dropped);
            self.values.drain(..dropped);
            self.first = from;
        }
    }
}

/// A cache of keys and values, held by its block and lent to the block after it.
pub type SharedKv = Arc<Mutex<DragonKv>>;

/// The delta rule's state of one sequence and the positions the mixer has read.
#[derive(Clone, Debug, Default)]
pub struct DragonState {
    /// The tokens read so far: the position of the next.
    pub len: usize,
    /// The convolution's window, `[channels, kernel - 1]`, oldest first.
    pub conv: Vec<f32>,
    /// The recurrent state, `[heads, v_dim, k_dim]`.
    pub h: Vec<f32>,
}

impl DragonState {
    fn bytes(&self) -> u64 {
        ((self.conv.len() + self.h.len()) * std::mem::size_of::<f32>()) as u64
    }
}

/// A copy of the mixer's state: the delta rule's, and the cache when the block keeps one.
#[derive(Clone, Debug)]
pub struct DragonSnapshot {
    pub state: Option<DragonState>,
    pub kv: Option<DragonKv>,
}

impl DragonSnapshot {
    /// The bytes the copy holds on the host.
    pub fn bytes(&self) -> u64 {
        self.state.as_ref().map_or(0, DragonState::bytes)
            + self.kv.as_ref().map_or(0, DragonKv::bytes)
    }
}

/// The widths of the delta rule.
#[derive(Clone, Copy, Debug)]
struct DeltaShape {
    heads: usize,
    k_dim: usize,
    v_dim: usize,
    kernel: usize,
}

impl DeltaShape {
    /// The channels of the convolution: the queries, the keys and the values of every head.
    fn channels(&self) -> usize {
        self.heads * (2 * self.k_dim + self.v_dim)
    }

    /// The rows of 1 head in the input projection: query, key, value, step, decay and gate.
    fn per_head(&self) -> usize {
        2 * self.k_dim + 2 * self.v_dim + 2
    }
}

/// The Dragon mixer of one block.
pub struct Dragon {
    settings: DragonSettings,
    kind: DragonAttention,
    /// The fused query, key and value rows, grouped by key-value head: each group's queries, its
    /// key, its value. The queries alone on a shared block.
    qkv: Projection,
    q_norm: Vec<f32>,
    /// `None` on a shared block, whose keys are the block before's.
    k_norm: Option<Vec<f32>>,
    /// The gains of the attention's output norm, `[groups, width]` flattened.
    attn_gains: Vec<f32>,
    /// The per-head scale of the differential queries by the log of their position.
    scaler: Option<Vec<f32>>,
    /// The weight of the differential attention's second map, rounded to bfloat16.
    lambda: f32,
    /// The rotation frequencies of a local or shared block, `[head_dim / 2]`.
    inv_freq: Vec<f32>,
    delta_in: Projection,
    delta: DeltaShape,
    /// The convolution's taps, `[channels, kernel]`: queries, keys, values.
    conv: Vec<f32>,
    /// `-exp(A_log)` per head.
    a: Vec<f32>,
    dt_bias: Vec<f32>,
    /// The gains of the delta rule's output norm, `[heads * v_dim]`.
    delta_gains: Vec<f32>,
    /// The cache this block reads: its own, or the block before's on a shared block.
    kv: SharedKv,
    pub state: Option<DragonState>,
    /// Times the state was replaced or dropped.
    pub(super) moves: u64,
    bytes: u64,
}

/// A tensor of the block as F32 values.
fn vector(w: &Weight) -> Result<Vec<f32>> {
    // MEMORY: bounded by 1 vector of 1 layer.
    f32_tensor(w)?.flatten_all()?.to_vec1::<f32>()
}

/// `x` RMS-normalised in place with `gains`.
fn rms_norm(x: &mut [f32], gains: &[f32], eps: f32) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    for (v, g) in x.iter_mut().zip(gains) {
        *v = *v * inv * g;
    }
}

/// A head's output normed as the reference norms a bfloat16 row: the norm rounded, then its gains
/// applied in float32.
fn rms_norm_bf16(x: &mut [f32], gains: &[f32], eps: f32) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    for (v, g) in x.iter_mut().zip(gains) {
        *v = bf16(*v * inv) * g;
    }
}

/// The softmax of the bfloat16 scores `s` in place, its probabilities rounded to bfloat16.
/// A score of minus infinity is masked.
fn softmax_bf16(s: &mut [f32]) {
    let max = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f32;
    for v in s.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in s.iter_mut() {
        *v = bf16(*v / sum);
    }
}

/// A score as the reference's eager attention computes it in bfloat16: the product rounded, scaled
/// and rounded, then capped through `tanh` with a rounding at each step.
fn score(dot: f32, scale: f32, cap: Option<f32>) -> f32 {
    let s = bf16(bf16(dot) * scale);
    match cap {
        Some(c) => bf16(bf16(bf16(s / c).tanh()) * c),
        None => s,
    }
}

impl Dragon {
    /// The block whose tensors `get` returns by their name in the reference's block, reading the
    /// cache `kv`: a fresh one on a block that keeps its own.
    pub fn load(
        settings: DragonSettings,
        get: impl Fn(&str) -> Option<Weight>,
        kv: SharedKv,
    ) -> Result<Self> {
        let need =
            |key: &str| get(key).ok_or_else(|| Error(format!("dragon: missing tensor {key}")));
        let (h, hk, d) = (settings.heads, settings.kv_heads, settings.head_dim);
        if hk == 0 || !h.is_multiple_of(hk) || !d.is_multiple_of(2) {
            return Err(Error(format!(
                "dragon: {h} heads over {hk} key-value heads of {d} lanes"
            )));
        }
        let qkv = Projection::load(&get, "attn.linear_qkv")?;
        let lambdas = ["lambda_q1", "lambda_k1", "lambda_q2", "lambda_k2"];
        let kind = if get("attn.lambda_q1").is_some() {
            DragonAttention::Differential
        } else if qkv.out_rows() == h * d {
            DragonAttention::Shared
        } else {
            DragonAttention::Local
        };
        let want = match kind {
            DragonAttention::Shared => h * d,
            _ => (h + 2 * hk) * d,
        };
        if qkv.out_rows() != want {
            return Err(Error(format!(
                "dragon: {} query, key and value rows where {want} are wanted",
                qkv.out_rows()
            )));
        }
        if kind == DragonAttention::Differential && (h % 2 != 0 || hk % 2 != 0) {
            return Err(Error(format!(
                "dragon: a differential attention pairs its {h} heads and {hk} key-value heads"
            )));
        }
        let q_norm = vector(&need("attn.q_norm.weight")?)?;
        let k_norm = match kind {
            DragonAttention::Shared => None,
            _ => Some(vector(&need("attn.k_norm.weight")?)?),
        };
        let attn_gains = vector(&need("attn_group_norm.weight")?)?;
        if attn_gains.len() != h * d
            || q_norm.len() != d
            || k_norm.as_ref().is_some_and(|k| k.len() != d)
        {
            return Err(Error(format!(
                "dragon: the attention's norms do not fit {h} heads of {d} lanes"
            )));
        }
        let (scaler, lambda) = match kind {
            DragonAttention::Differential => {
                let scaler = vector(&need("attn.softmax_scaler")?)?;
                let mut l = Vec::with_capacity(4);
                for name in lambdas {
                    l.push(vector(&need(&format!("attn.{name}"))?)?);
                }
                let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
                let init = 0.8 - 0.6 * (-0.3 * (settings.layer as f32 + 1.0)).exp();
                let full = dot(&l[0], &l[1]).exp() - dot(&l[2], &l[3]).exp() + init;
                (Some(scaler), bf16(full))
            }
            _ => (None, 0.0),
        };
        let inv_freq = (0..d / 2)
            .map(|i| 1.0 / settings.rope_theta.powf((2 * i) as f32 / d as f32))
            .collect();

        let delta_in = Projection::load(&get, "lin_attn.in_gate_proj")?;
        let taps = |name: &str| -> Result<(Vec<f32>, usize, usize)> {
            let w = need(&format!("lin_attn.{name}.weight"))?;
            let dims = w.shape().dims().to_vec();
            let (rows, kernel) = match dims[..] {
                [r, k] => (r, k),
                [r, 1, k] => (r, k),
                _ => {
                    return Err(Error(format!(
                        "dragon: the {name} taps are {dims:?}, not 1 filter per channel"
                    )))
                }
            };
            Ok((vector(&w)?, rows, kernel))
        };
        let (cq, q_rows, kernel) = taps("q_conv1d")?;
        let (ck, k_rows, k_kernel) = taps("k_conv1d")?;
        let (cv, v_rows, v_kernel) = taps("v_conv1d")?;
        let delta = DeltaShape {
            heads: h,
            k_dim: q_rows / h,
            v_dim: v_rows / h,
            kernel,
        };
        if q_rows != h * delta.k_dim
            || k_rows != q_rows
            || v_rows != h * delta.v_dim
            || k_kernel != kernel
            || v_kernel != kernel
            || kernel < 2
            || delta_in.out_rows() != h * delta.per_head()
        {
            return Err(Error(format!(
                "dragon: the delta rule's {} input rows and taps {q_rows}, {k_rows}, {v_rows} of \
                 {kernel} do not fit {h} heads",
                delta_in.out_rows()
            )));
        }
        let conv = [cq, ck, cv].concat();
        let a: Vec<f32> = vector(&need("lin_attn.A_log")?)?
            .iter()
            .map(|x| -x.exp())
            .collect();
        let dt_bias = vector(&need("lin_attn.dt_bias")?)?;
        let delta_gains = vector(&need("lin_attn_group_norm.weight")?)?;
        if a.len() != h || dt_bias.len() != h || delta_gains.len() != h * delta.v_dim {
            return Err(Error(format!(
                "dragon: the delta rule's decay, step bias and norm do not fit {h} heads"
            )));
        }
        let floats = |v: &[f32]| std::mem::size_of_val(v) as u64;
        let bytes = qkv.bytes()
            + delta_in.bytes()
            + [&q_norm, &attn_gains, &conv, &a, &dt_bias, &delta_gains]
                .into_iter()
                .map(|v| floats(v))
                .sum::<u64>()
            + k_norm.as_ref().map_or(0, |v| floats(v))
            + scaler.as_ref().map_or(0, |v| floats(v));
        Ok(Self {
            settings,
            kind,
            qkv,
            q_norm,
            k_norm,
            attn_gains,
            scaler,
            lambda,
            inv_freq,
            delta_in,
            delta,
            conv,
            a,
            dt_bias,
            delta_gains,
            kv,
            state: None,
            moves: 0,
            bytes,
        })
    }

    /// The attention the block runs.
    pub fn kind(&self) -> DragonAttention {
        self.kind
    }

    /// The cache the block reads, to lend to the block after it.
    pub fn cache(&self) -> SharedKv {
        self.kv.clone()
    }

    /// Reads the cache of the block before: a shared block's keys and values are its.
    pub fn read_cache_of(&mut self, kv: SharedKv) {
        self.kv = kv;
    }

    /// Whether the block writes the cache it reads.
    fn keeps_cache(&self) -> bool {
        self.kind != DragonAttention::Shared
    }

    /// The width of the mixer's output: the attention's heads, as wide as the delta rule's.
    pub fn out_width(&self) -> usize {
        self.settings.heads * self.settings.head_dim
    }

    /// The bytes the block's tensors take on the host.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// The bytes the block's cache holds on the host, `0` on a block that reads another's.
    pub fn cache_bytes(&self) -> u64 {
        match self.keeps_cache() {
            true => self.kv.lock().map_or(0, |kv| kv.bytes()),
            false => 0,
        }
    }

    /// The state copied: the delta rule's, and the cache on a block that keeps one.
    pub fn snapshot(&self) -> Result<DragonSnapshot> {
        let kv = match self.keeps_cache() {
            true => Some(
                self.kv
                    .lock()
                    .map_err(|_| Error::msg("dragon: the cache's lock is poisoned"))?
                    .clone(),
            ),
            false => None,
        };
        Ok(DragonSnapshot {
            state: self.state.clone(),
            kv,
        })
    }

    /// Makes `snap` the state, its cache written into the cache the block keeps.
    pub fn restore(&mut self, snap: &DragonSnapshot) -> Result<()> {
        self.state = snap.state.clone();
        if self.keeps_cache() {
            let mut kv = self
                .kv
                .lock()
                .map_err(|_| Error::msg("dragon: the cache's lock is poisoned"))?;
            *kv = snap.kv.clone().unwrap_or_default();
        }
        self.moves += 1;
        Ok(())
    }

    /// Starts again from no token read.
    pub fn reset(&mut self) {
        if self.state.take().is_some() {
            self.moves += 1;
        }
        if self.keeps_cache() {
            if let Ok(mut kv) = self.kv.lock() {
                *kv = DragonKv::default();
            }
        }
    }

    /// The bytes the cache of a block of `settings` and `kind` holds between the forwards of a
    /// sequence of `tokens` positions.
    /// A bounded window holds its window and the row being read: `window + 1` rows.
    pub fn cache_bytes_at(settings: &DragonSettings, kind: DragonAttention, tokens: usize) -> u64 {
        let window = match kind {
            DragonAttention::Local => settings.window,
            DragonAttention::Differential => settings.differential_window,
            DragonAttention::Shared => return 0,
        };
        let rows = window.map_or(tokens, |w| tokens.min(w + 1));
        let row = settings.kv_heads * settings.head_dim;
        ((2 * rows * row) * std::mem::size_of::<f32>()) as u64
    }

    /// The bytes the delta rule's state of a block holds, from its tensors' shapes: the taps of
    /// its query, key and value convolutions, `[rows, 1, kernel]`, and its heads.
    pub fn state_bytes_of(
        conv_rows: usize,
        kernel: usize,
        heads: usize,
        k_dim: usize,
        v_dim: usize,
    ) -> u64 {
        ((conv_rows * kernel.saturating_sub(1) + heads * v_dim * k_dim)
            * std::mem::size_of::<f32>()) as u64
    }

    /// The most bytes a forward of `rows` rows takes beyond the cache, at a sequence of `tokens`
    /// positions: the projected rows, the queries, keys and values, the 2 outputs, and the cache's
    /// rows beyond its window while the forward reads them.
    pub fn forward_bytes_at(
        settings: &DragonSettings,
        kind: DragonAttention,
        delta_rows: usize,
        tokens: usize,
        rows: usize,
    ) -> u64 {
        let (h, hk, d) = (settings.heads, settings.kv_heads, settings.head_dim);
        let window = match kind {
            DragonAttention::Local => settings.window,
            DragonAttention::Differential => settings.differential_window,
            DragonAttention::Shared => None,
        };
        let beyond = match (kind, window) {
            (DragonAttention::Shared, _) => 0,
            (_, Some(w)) => tokens.min(w + rows).saturating_sub(tokens.min(w + 1)),
            (_, None) => 0,
        };
        let projected = rows * ((h + 2 * hk) * d + delta_rows);
        let outputs = 3 * rows * h * d;
        ((projected + outputs + 2 * beyond * hk * d) * std::mem::size_of::<f32>()) as u64
    }

    /// The mixed rows of `x` `[1, seq, hidden]`, before the block's output projection.
    pub fn forward(&mut self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let (b, seq, hidden) = x.dims3()?;
        if b != 1 {
            return Err(Error::msg("the Dragon mixer keeps one sequence's state"));
        }
        if index_pos == 0 {
            self.reset();
        }
        let held = self.state.as_ref().map_or(0, |s| s.len);
        if held != index_pos {
            return Err(Error(format!(
                "the Dragon mixer holds {held} tokens and cannot continue from position {index_pos}"
            )));
        }
        let (device, dtype) = (x.device().clone(), x.dtype());
        let host = x
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .reshape((seq, hidden))?;
        let attn = self.attend(&host, index_pos, seq)?;
        let delta = self.delta_rule(&host, seq)?;
        let y: Vec<f32> = attn
            .iter()
            .zip(&delta)
            .map(|(a, d)| 0.5 * (a + d))
            .collect();
        if let Some(s) = self.state.as_mut() {
            s.len += seq;
        }
        Tensor::from_vec(y, (1, seq, self.out_width()), &Device::Cpu)?
            .to_device(&device)?
            .to_dtype(dtype)
    }

    /// `x` rotated in place at position `pos`: its first half and its second half are the 2 lanes
    /// of each pair, turned the way the reference turns them, with its tables in bfloat16.
    fn rotate(&self, x: &mut [f32], pos: usize) {
        let half = x.len() / 2;
        for (i, f) in self.inv_freq.iter().enumerate() {
            let angle = pos as f32 * f;
            let (cos, sin) = (bf16(angle.cos()), bf16(angle.sin()));
            let (x1, x2) = (x[i], x[half + i]);
            x[i] = x1 * cos + x2 * sin;
            x[half + i] = x2 * cos - x1 * sin;
        }
    }

    /// The attention's output over `x` `[seq, hidden]` at positions from `pos`, normed per head:
    /// `[seq, heads * head_dim]`.
    fn attend(&self, x: &Tensor, pos: usize, seq: usize) -> Result<Vec<f32>> {
        let s = &self.settings;
        let (h, hk, d) = (s.heads, s.kv_heads, s.head_dim);
        let group = h / hk;
        let eps = s.eps;
        // MEMORY: bounded by 1 forward's rows, which the prefill sizing plans.
        let projected = self.qkv.forward(x)?.flatten_all()?.to_vec1::<f32>()?;
        let width = self.qkv.out_rows();
        // The queries `[seq, heads, d]`, and the block's own keys and values `[seq, kv_heads, d]`.
        let mut q = vec![0f32; seq * h * d];
        let mut k = vec![0f32; seq * hk * d];
        let mut v = vec![0f32; seq * hk * d];
        let stride = match self.kind {
            DragonAttention::Shared => group * d,
            _ => (group + 2) * d,
        };
        for t in 0..seq {
            let row = &projected[t * width..(t + 1) * width];
            for g in 0..hk {
                let at = g * stride;
                for j in 0..group {
                    let dst = (t * h + g * group + j) * d;
                    q[dst..dst + d].copy_from_slice(&row[at + j * d..at + (j + 1) * d]);
                }
                if self.kind != DragonAttention::Shared {
                    let dst = (t * hk + g) * d;
                    k[dst..dst + d].copy_from_slice(&row[at + group * d..at + (group + 1) * d]);
                    v[dst..dst + d]
                        .copy_from_slice(&row[at + (group + 1) * d..at + (group + 2) * d]);
                }
            }
        }
        for head in q.chunks_mut(d) {
            rms_norm(head, &self.q_norm, eps);
        }
        if let Some(kn) = &self.k_norm {
            for head in k.chunks_mut(d) {
                rms_norm(head, kn, eps);
            }
        }
        match self.kind {
            DragonAttention::Differential => {
                let scaler = self.scaler.as_deref().unwrap_or(&[]);
                for t in 0..seq {
                    let p = (pos + t + 1) as f32;
                    let p = match s.differential_window {
                        Some(w) => p.min(w as f32),
                        None => p,
                    };
                    let log = p.ln();
                    for hh in 0..h {
                        let f = scaler.get(hh).copied().unwrap_or(1.0) * log;
                        for x in &mut q[(t * h + hh) * d..(t * h + hh + 1) * d] {
                            *x *= f;
                        }
                    }
                }
            }
            DragonAttention::Local | DragonAttention::Shared => {
                for t in 0..seq {
                    for head in q[t * h * d..(t + 1) * h * d].chunks_mut(d) {
                        self.rotate(head, pos + t);
                    }
                    if self.kind == DragonAttention::Local {
                        for head in k[t * hk * d..(t + 1) * hk * d].chunks_mut(d) {
                            self.rotate(head, pos + t);
                        }
                    }
                }
            }
        }
        q.iter_mut().for_each(|x| *x = bf16(*x));
        let window = match self.kind {
            DragonAttention::Differential => s.differential_window,
            _ => s.window,
        };
        let row = hk * d;
        let kv = self.kv.clone();
        let mut cache = kv
            .lock()
            .map_err(|_| Error::msg("dragon: the cache's lock is poisoned"))?;
        if self.keeps_cache() {
            if let Some(w) = window {
                cache.drop_before(pos.saturating_sub(w), row);
            }
            let held = cache.keys.len() / row;
            if cache.first + held != pos {
                return Err(Error(format!(
                    "dragon: the cache ends at position {} where the forward starts at {pos}",
                    cache.first + held
                )));
            }
            // MEMORY: bounded by the block's window and the forward's rows, or by the context the
            // sequence is placed with.
            cache.keys.extend(k.iter().map(|x| bf16(*x)));
            // MEMORY: bounded as the keys.
            cache.values.extend(v.iter().map(|x| bf16(*x)));
        }
        let first = cache.first;
        let rows = cache.keys.len() / row;
        if first + rows != pos + seq {
            return Err(Error(format!(
                "dragon: the block before cached up to position {} where this block reads up to {}",
                first + rows,
                pos + seq
            )));
        }
        let scale = 1.0 / (d as f32).sqrt();
        // The rows a query at position `i` sees: from `i - window`, within the cache, up to `i`.
        let seen = |i: usize| {
            let lo = window.map_or(0, |w| i.saturating_sub(w)).max(first);
            (lo - first)..(i + 1 - first)
        };
        let mut out = vec![0f32; seq * h * d];
        match self.kind {
            DragonAttention::Local | DragonAttention::Shared => {
                let cap = s.local_softcap;
                // One task a query head: its rows over every position of the forward.
                let mut heads: Vec<Vec<f32>> = vec![vec![0f32; seq * d]; h];
                let (keys, values) = (&cache.keys, &cache.values);
                let q = &q;
                let run = |hh: usize, o: &mut Vec<f32>| {
                    let g = hh / group;
                    let mut sc = Vec::new();
                    for t in 0..seq {
                        let qi = &q[(t * h + hh) * d..(t * h + hh + 1) * d];
                        let range = seen(pos + t);
                        sc.clear();
                        for r in range.clone() {
                            let kr = &keys[(r * hk + g) * d..(r * hk + g + 1) * d];
                            let dot = qi.iter().zip(kr).map(|(a, b)| a * b).sum::<f32>();
                            sc.push(score(dot, scale, cap));
                        }
                        softmax_bf16(&mut sc);
                        let ot = &mut o[t * d..(t + 1) * d];
                        for (p, r) in sc.iter().zip(range) {
                            let vr = &values[(r * hk + g) * d..(r * hk + g + 1) * d];
                            for (acc, x) in ot.iter_mut().zip(vr) {
                                *acc += p * x;
                            }
                        }
                        ot.iter_mut().for_each(|x| *x = bf16(*x));
                    }
                };
                crate::tensor::quant_cpu::pool_for_each_mut(&mut heads, 1, &run);
                for (hh, o) in heads.iter().enumerate() {
                    for t in 0..seq {
                        let dst = (t * h + hh) * d;
                        out[dst..dst + d].copy_from_slice(&o[t * d..(t + 1) * d]);
                        rms_norm_bf16(
                            &mut out[dst..dst + d],
                            &self.attn_gains[hh * d..(hh + 1) * d],
                            eps,
                        );
                    }
                }
            }
            DragonAttention::Differential => {
                let cap = s.differential_softcap;
                let pairs = h / 2;
                let rep = h / hk;
                let lambda = self.lambda;
                // One task a pair of query heads: its 2 maps over the values of a pair of
                // key-value heads, the second weighted and subtracted.
                let mut pair_out: Vec<Vec<f32>> = vec![vec![0f32; seq * 2 * d]; pairs];
                let (keys, values) = (&cache.keys, &cache.values);
                let q = &q;
                let run = |i: usize, o: &mut Vec<f32>| {
                    let g = i / rep;
                    let mut sc = Vec::new();
                    let mut maps = [vec![0f32; 2 * d], vec![0f32; 2 * d]];
                    for t in 0..seq {
                        let range = seen(pos + t);
                        for (m, map) in maps.iter_mut().enumerate() {
                            let qi = &q[(t * h + 2 * i + m) * d..(t * h + 2 * i + m + 1) * d];
                            let kh = 2 * g + m;
                            sc.clear();
                            for r in range.clone() {
                                let kr = &keys[(r * hk + kh) * d..(r * hk + kh + 1) * d];
                                let dot = qi.iter().zip(kr).map(|(a, b)| a * b).sum::<f32>();
                                sc.push(score(dot, scale, cap));
                            }
                            softmax_bf16(&mut sc);
                            map.iter_mut().for_each(|x| *x = 0.0);
                            for (p, r) in sc.iter().zip(range.clone()) {
                                for half in 0..2 {
                                    let vh = 2 * g + half;
                                    let vr = &values[(r * hk + vh) * d..(r * hk + vh + 1) * d];
                                    for (acc, x) in map[half * d..(half + 1) * d].iter_mut().zip(vr)
                                    {
                                        *acc += p * x;
                                    }
                                }
                            }
                            map.iter_mut().for_each(|x| *x = bf16(*x));
                        }
                        let ot = &mut o[t * 2 * d..(t + 1) * 2 * d];
                        for (j, x) in ot.iter_mut().enumerate() {
                            *x = bf16(maps[0][j] - bf16(lambda * maps[1][j]));
                        }
                    }
                };
                crate::tensor::quant_cpu::pool_for_each_mut(&mut pair_out, 1, &run);
                for (i, o) in pair_out.iter().enumerate() {
                    for t in 0..seq {
                        let dst = (t * pairs + i) * 2 * d;
                        out[dst..dst + 2 * d].copy_from_slice(&o[t * 2 * d..(t + 1) * 2 * d]);
                        rms_norm_bf16(
                            &mut out[dst..dst + 2 * d],
                            &self.attn_gains[i * 2 * d..(i + 1) * 2 * d],
                            eps,
                        );
                    }
                }
            }
        }
        Ok(out)
    }

    /// The delta rule's output over `x` `[seq, hidden]`, gated and normed per head:
    /// `[seq, heads * v_dim]`. Its state advances over the rows.
    fn delta_rule(&mut self, x: &Tensor, seq: usize) -> Result<Vec<f32>> {
        let DeltaShape {
            heads: h,
            k_dim: kd,
            v_dim: vd,
            kernel,
        } = self.delta;
        let per = self.delta.per_head();
        let channels = self.delta.channels();
        let eps = self.settings.eps;
        // MEMORY: bounded by 1 forward's rows, which the prefill sizing plans.
        let projected = self.delta_in.forward(x)?.flatten_all()?.to_vec1::<f32>()?;
        let state = self.state.get_or_insert_with(|| DragonState {
            len: 0,
            conv: vec![0f32; channels * (kernel - 1)],
            h: vec![0f32; h * vd * kd],
        });
        let scale = 1.0 / (kd as f32).sqrt();
        let mut out = vec![0f32; seq * h * vd];
        let mut input = vec![0f32; channels];
        let mut mixed = vec![0f32; channels];
        for t in 0..seq {
            let row = &projected[t * h * per..(t + 1) * h * per];
            // The convolution's channels: every head's query, then key, then value.
            for hh in 0..h {
                let at = hh * per;
                input[hh * kd..(hh + 1) * kd].copy_from_slice(&row[at..at + kd]);
                input[h * kd + hh * kd..h * kd + (hh + 1) * kd]
                    .copy_from_slice(&row[at + kd..at + 2 * kd]);
                input[2 * h * kd + hh * vd..2 * h * kd + (hh + 1) * vd]
                    .copy_from_slice(&row[at + 2 * kd..at + 2 * kd + vd]);
            }
            for c in 0..channels {
                let taps = &self.conv[c * kernel..(c + 1) * kernel];
                let window = &mut state.conv[c * (kernel - 1)..(c + 1) * (kernel - 1)];
                let mut acc = taps[kernel - 1] * input[c];
                for j in 0..kernel - 1 {
                    acc += taps[j] * window[j];
                }
                mixed[c] = bf16(silu(acc));
                // The window moves one step: the oldest value leaves, this row's enters.
                window.copy_within(1.., 0);
                window[kernel - 2] = input[c];
            }
            let yt = &mut out[t * h * vd..(t + 1) * h * vd];
            let mixed = &mixed;
            let a = &self.a;
            let dt_bias = &self.dt_bias;
            let mut heads: Vec<(&mut [f32], &mut [f32])> =
                state.h.chunks_mut(vd * kd).zip(yt.chunks_mut(vd)).collect();
            let step = |hh: usize, (s, o): &mut (&mut [f32], &mut [f32])| {
                let l2 = |x: &[f32]| {
                    let n = (x.iter().map(|v| v * v).sum::<f32>() + L2_EPS).sqrt();
                    x.iter().map(|v| v / n).collect::<Vec<f32>>()
                };
                let q: Vec<f32> = l2(&mixed[hh * kd..(hh + 1) * kd])
                    .iter()
                    .map(|v| v * scale)
                    .collect();
                let k = l2(&mixed[h * kd + hh * kd..h * kd + (hh + 1) * kd]);
                let v = &mixed[2 * h * kd + hh * vd..2 * h * kd + (hh + 1) * vd];
                let at = hh * per + 2 * kd + vd;
                let beta = 1.0 / (1.0 + (-row[at]).exp());
                let decay = (a[hh] * softplus(row[at + 1] + dt_bias[hh])).exp();
                super::mixer::delta_head(s, o, &q, &k, v, decay, beta);
                let gate = &row[at + 2..at + 2 + vd];
                for (x, g) in o.iter_mut().zip(gate) {
                    *x = bf16(*x) * silu(*g);
                }
            };
            crate::tensor::quant_cpu::pool_for_each_mut(&mut heads, 1, &step);
            for (hh, o) in yt.chunks_mut(vd).enumerate() {
                rms_norm(o, &self.delta_gains[hh * vd..(hh + 1) * vd], eps);
            }
        }
        Ok(out)
    }

    /// [`Dragon::forward_bytes_at`] of this block.
    pub fn forward_bytes(&self, tokens: usize, rows: usize) -> u64 {
        Self::forward_bytes_at(
            &self.settings,
            self.kind,
            self.delta_in.out_rows(),
            tokens,
            rows,
        )
    }
}

/// Lends each shared block the cache of the local block before it, `mixers` in the order of
/// their blocks.
pub(super) fn lend_caches<'a>(
    mixers: impl Iterator<Item = &'a mut super::mixer::Mixer>,
) -> Result<()> {
    use super::mixer::Mixer;
    let mut before: Option<SharedKv> = None;
    for (i, mixer) in mixers.enumerate() {
        match mixer {
            Mixer::Dragon(m) if m.kind == DragonAttention::Shared => {
                let kv = before.take().ok_or_else(|| {
                    Error(format!(
                        "block {i} of the loaded range reads the keys of the block before it, \
                         which is not a local Dragon block of the range"
                    ))
                })?;
                m.read_cache_of(kv);
            }
            Mixer::Dragon(m) if m.kind == DragonAttention::Local => before = Some(m.cache()),
            _ => before = None,
        }
    }
    Ok(())
}
