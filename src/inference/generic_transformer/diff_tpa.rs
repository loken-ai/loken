//! The attention mixer of the Olala model: a differential attention over tensor-product keys and
//! values, with its cache.
//!
//! Each key and value head is the product of a per-token head factor and a per-token shared factor.
//! The heads come in groups that share one key and value head.
//! In each group, the last head is noise and the others are signal.
//! Each signal head's output loses the noise head's output, weighted by a per-token gate.
//! The math is the reference's `OlalaDifferentialTensorProductAttentionV2.forward`.
//! A forward reads its rows at the positions after those its cache holds, with a causal mask.

use crate::tensor::quantized::{QMatMul, QTensor};
use crate::tensor::{DType, Device, Error, Result, Tensor, D};
use std::sync::Arc;

/// The reference's dtype for the attention's queries, keys, values and output.
const ATTENTION_DTYPE: DType = DType::BF16;
/// The reference's dtype for its rotary tables.
const ROTARY_DTYPE: DType = DType::BF16;
/// The reference's share of each half of a head that its partial rotary turns.
const PARTIAL_ROTARY_SHARE: f32 = 0.75;
/// The reference's floor under a value's length when the exclusive attention takes its direction.
const EXCLUSIVE_NORM_FLOOR: f32 = 1e-6;

/// How the queries and keys turn with their position.
#[derive(Clone, Copy, Debug)]
pub enum Rotary {
    /// Every pair of a head turns.
    Full { theta: f32 },
    /// The first share of each half of a head turns, the rest stays.
    Partial { theta: f32 },
}

/// The settings of one attention layer, read from the model's config.
#[derive(Clone, Debug)]
pub struct DiffTpaSettings {
    /// All the query heads, signal and noise.
    pub heads: usize,
    /// The query heads that carry signal.
    pub signal_heads: usize,
    pub head_dim: usize,
    /// The number of shared factors each key and value is the product over.
    pub rank: usize,
    /// The epsilon of the query and key norms.
    pub norm_eps: f32,
    /// The norm gains are stored as offsets from 1.
    pub zero_centered_gamma: bool,
    pub rotary: Option<Rotary>,
    /// The number of earlier positions a query sees besides its own, when the window is bounded.
    pub window: Option<usize>,
    /// The bound of the scores' tanh cap, when they are capped.
    pub softcap: Option<f32>,
    /// The scores are scaled by `1 / head_dim` instead of `1 / sqrt(head_dim)`.
    pub completed_p: bool,
    /// Each head's output loses its part along its own token's value.
    pub exclusive: bool,
}

impl DiffTpaSettings {
    /// The heads that carry noise, one per group.
    fn noise_heads(&self) -> usize {
        self.heads - self.signal_heads
    }

    /// The signal heads of one group.
    fn snr(&self) -> usize {
        self.signal_heads / self.noise_heads()
    }
}

/// A cosine branch added to a projection: two cosine layers through a low rank.
struct CosNet {
    down: QMatMul,
    mix: QMatMul,
    up: QMatMul,
    omega1: Tensor,
    phi1: Tensor,
    omega2: Tensor,
    phi2: Tensor,
}

/// A tensor of a host mixer as its source holds it.
pub type Weight = Arc<QTensor>;

/// The bytes `qt` takes in its format.
pub(crate) fn stored_bytes(qt: &QTensor) -> u64 {
    let dtype = qt.dtype();
    (qt.elem_count() / dtype.block_size() * dtype.type_size()) as u64
}

/// The bytes of `t` as held.
pub(crate) fn held_bytes(t: &Tensor) -> u64 {
    (t.elem_count() * t.dtype().size_in_bytes()) as u64
}

/// `qt` as an F32 host tensor.
/// A host mixer holds its vectors F32: norms, biases, scales and angles act on rows element by
/// element.
pub(crate) fn f32_tensor(qt: &QTensor) -> Result<Tensor> {
    // MEMORY: bounded by 1 vector of 1 layer.
    // CONVERSION: a host mixer holds its vectors F32, whatever the file stores.
    qt.dequantize(&Device::Cpu)?.to_dtype(DType::F32)
}

/// A projection without bias, with its cosine branch when the checkpoint holds one.
/// Its matrices are held in their stored formats and read through the quantised products.
pub(crate) struct Projection {
    weight: QMatMul,
    cosnet: Option<CosNet>,
    /// The width of the output.
    rows: usize,
    /// The bytes the projection holds.
    bytes: u64,
}

/// `t` divided by `v`, element by element.
fn div_scalar(t: &Tensor, v: f32) -> Result<Tensor> {
    t / &Tensor::full(v, t.dims(), &t.device())?
}

/// `t` rounded to `dtype` and held in f32.
fn round_to(t: &Tensor, dtype: DType) -> Result<Tensor> {
    t.to_dtype(dtype)?.to_dtype(DType::F32)
}

impl Projection {
    /// The projection `name` of the layer, with its branch when `name.cosnet_branch.*` is held.
    pub(crate) fn load(get: &impl Fn(&str) -> Option<Weight>, name: &str) -> Result<Self> {
        let need =
            |key: &str| get(key).ok_or_else(|| Error(format!("diff_tpa: missing tensor {key}")));
        let weight = need(&format!("{name}.weight"))?;
        let rows = weight.shape().dims()[0];
        let mut bytes = stored_bytes(&weight);
        let branch = format!("{name}.cosnet_branch");
        let cosnet = match get(&format!("{branch}.down.weight")) {
            None => None,
            Some(down) => {
                let mut matrix = |qt: Weight| -> Result<QMatMul> {
                    bytes += stored_bytes(&qt);
                    QMatMul::from_arc(qt)
                };
                let (down, mix, up) = (
                    matrix(down)?,
                    matrix(need(&format!("{branch}.mix.weight"))?)?,
                    matrix(need(&format!("{branch}.up.weight"))?)?,
                );
                let vector = |key: &str| -> Result<Tensor> {
                    let w: Weight = need(&format!("{branch}.{key}"))?;
                    f32_tensor(&w)
                };
                let c = CosNet {
                    down,
                    mix,
                    up,
                    omega1: vector("omega1")?,
                    phi1: vector("phi1")?,
                    omega2: vector("omega2")?,
                    phi2: vector("phi2")?,
                };
                bytes += [&c.omega1, &c.phi1, &c.omega2, &c.phi2]
                    .into_iter()
                    .map(held_bytes)
                    .sum::<u64>();
                Some(c)
            }
        };
        Ok(Self {
            weight: QMatMul::from_arc(weight)?,
            cosnet,
            rows,
            bytes,
        })
    }

    /// The width `out` of the projection's output.
    pub(crate) fn out_rows(&self) -> usize {
        self.rows
    }

    /// The bytes the projection holds: its matrices as stored, its branch's vectors in F32.
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    /// `x [rows, in]` projected to `[rows, out]`, in F32.
    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let product = |w: &QMatMul, x: &Tensor| w.forward(x)?.to_dtype(DType::F32);
        let out = product(&self.weight, x)?;
        let Some(c) = &self.cosnet else {
            return Ok(out);
        };
        let h = product(&c.down, x)?;
        let h = h.broadcast_mul(&c.omega1)?.broadcast_add(&c.phi1)?.cos()?;
        let h = product(&c.mix, &h)?;
        let h = h.broadcast_mul(&c.omega2)?.broadcast_add(&c.phi2)?.cos()?;
        out + product(&c.up, &h)?
    }
}

/// What the attention of one sequence keeps from its earlier tokens.
#[derive(Clone, Debug, Default)]
pub struct DiffKv {
    /// The tokens read so far: the position of the next.
    pub len: usize,
    /// The position of the first row kept.
    pub first: usize,
    /// The kept keys, `[rows, kv_heads, head_dim]`, rounded to the attention dtype.
    pub keys: Vec<f32>,
    /// The kept values, laid out as the keys.
    pub values: Vec<f32>,
    /// The last token's key before its token shift, `[kv_heads, head_dim]`.
    pub last_k: Vec<f32>,
    /// The last token's value before its token shift, `[kv_heads, head_dim]`.
    pub last_v: Vec<f32>,
}

impl DiffKv {
    /// The bytes the cache holds on the host.
    pub fn bytes(&self) -> u64 {
        let n = self.keys.len() + self.values.len() + self.last_k.len() + self.last_v.len();
        (n * std::mem::size_of::<f32>()) as u64
    }

    /// The most bytes the cache of a layer of `settings` holds between the forwards of a
    /// sequence of `tokens` positions, and through a forward of 1 row.
    ///
    /// A bounded window holds its window and the row being read: `window + 1` rows.
    /// An unbounded one holds every position.
    /// A layer with a token shift also keeps the last token's key and value.
    pub fn bytes_at(settings: &DiffTpaSettings, shift: bool, tokens: usize) -> u64 {
        let row = settings.noise_heads() * settings.head_dim;
        let rows = settings.window.map_or(tokens, |w| tokens.min(w + 1));
        let kept = if shift { 2 * row } else { 0 };
        ((2 * rows * row + kept) * std::mem::size_of::<f32>()) as u64
    }

    /// The most bytes a forward of `rows` rows of a layer of `settings` takes beyond what
    /// [`Self::bytes_at`] counts, at a sequence of `tokens` positions, its queries read in tiles
    /// of `tile` rows.
    ///
    /// A bounded window holds 1 tile of rows beyond its window while the tile reads it.
    /// The keys and values of 1 head are gathered from the cache.
    /// The scores of 1 group of heads over them take [`SCORE_BUFFERS`] buffers, beside their
    /// mask.
    /// The tensors of the forward's own rows are the chunk's: they grow with its rows alone.
    pub fn forward_bytes_at(
        settings: &DiffTpaSettings,
        tokens: usize,
        rows: usize,
        tile: usize,
    ) -> u64 {
        let tile = tile.min(rows).max(1);
        let (hd, row) = (
            settings.head_dim,
            settings.noise_heads() * settings.head_dim,
        );
        let held = settings.window.map_or(tokens, |w| tokens.min(w + tile));
        let counted = settings.window.map_or(tokens, |w| tokens.min(w + 1));
        let beyond = 2 * held.saturating_sub(counted) * row;
        let gathered = 2 * held * hd;
        let group = settings.heads / settings.noise_heads();
        let scores = SCORE_BUFFERS * group * tile * held + tile * held;
        ((beyond + gathered + scores) * std::mem::size_of::<f32>()) as u64
    }

    /// Grows the capacity of the keys and values to the most rows a forward of `tokens` rows
    /// in tiles of `tile` rows holds, `row` floats each, and no further.
    ///
    /// A bounded window holds its window and 1 tile, an unbounded one every position.
    fn reserve_for(&mut self, window: Option<usize>, tile: usize, tokens: usize, row: usize) {
        let held = self.keys.len() / row.max(1);
        let most = match window {
            Some(w) => (held + tokens).min(held.max(w) + tile),
            None => held + tokens,
        };
        let more = (most * row).saturating_sub(self.keys.len());
        // MEMORY: bounded by the layer's window and 1 tile of rows, or by the context the
        // sequence is placed with.
        self.keys.reserve_exact(more);
        // MEMORY: bounded by the layer's window and 1 tile of rows, or by the context the
        // sequence is placed with.
        self.values.reserve_exact(more);
    }

    /// Drops the rows no query past the last read sees: those before the last `window`.
    fn keep_last(&mut self, window: usize, row: usize) {
        let keep_from = self.len.saturating_sub(window);
        if keep_from > self.first {
            let dropped = (keep_from - self.first) * row;
            self.keys.drain(..dropped);
            self.values.drain(..dropped);
            self.first = keep_from;
        }
    }

    /// The keys of head `g` of the `kv_heads` the cache holds, `[hd, rows]`, and its values,
    /// `[rows, hd]`.
    fn head(&self, g: usize, kv_heads: usize, hd: usize, dev: &Device) -> Result<(Tensor, Tensor)> {
        let rows = self.keys.len() / (kv_heads * hd);
        // MEMORY: bounded by the rows the cache holds: 1 head of them.
        let mut kt = vec![0f32; hd * rows];
        // MEMORY: bounded by the rows the cache holds: 1 head of them.
        let mut v = Vec::with_capacity(rows * hd);
        for r in 0..rows {
            let at = (r * kv_heads + g) * hd;
            for (d, &x) in self.keys[at..at + hd].iter().enumerate() {
                kt[d * rows + r] = x;
            }
            v.extend_from_slice(&self.values[at..at + hd]);
        }
        Ok((
            Tensor::from_vec(kt, (hd, rows), dev)?,
            Tensor::from_vec(v, (rows, hd), dev)?,
        ))
    }
}

/// `t` flattened to host values.
fn floats(t: &Tensor) -> Result<Vec<f32>> {
    // MEMORY: bounded by the rows of 1 forward.
    t.flatten_all()?.to_vec1::<f32>()
}

/// The weights and settings of one attention layer.
pub(crate) struct DiffTpa {
    settings: DiffTpaSettings,
    q: Projection,
    a_k: Projection,
    a_v: Projection,
    b_k: Projection,
    b_v: Projection,
    /// The gates that mix each key and value with the previous token's.
    shift: Option<(Projection, Projection)>,
    /// The gains of the query and key norms, offsets already added.
    qk_norm: Option<(Tensor, Tensor)>,
    /// The per-head scale of the queries by the log of their position.
    softmax_scaler: Option<Tensor>,
    lambda: Projection,
    /// The rows of queries read against the cache at a time.
    query_tile: usize,
}

impl DiffTpa {
    /// The layer whose tensors `get` returns by their name in the reference's module.
    /// Token shift, query and key norms and the scalable softmax follow from the tensors held.
    pub(crate) fn load(
        settings: DiffTpaSettings,
        get: impl Fn(&str) -> Option<Weight>,
    ) -> Result<Self> {
        let noise = settings.heads.saturating_sub(settings.signal_heads);
        if noise == 0 || !settings.signal_heads.is_multiple_of(noise) {
            return Err(Error(format!(
                "diff_tpa: {} signal heads among {} heads do not form groups",
                settings.signal_heads, settings.heads
            )));
        }
        let shift = match get("shift_proj_k.weight") {
            None => None,
            Some(_) => Some((
                Projection::load(&get, "shift_proj_k")?,
                Projection::load(&get, "shift_proj_v")?,
            )),
        };
        let gain = |key: &str| -> Result<Option<Tensor>> {
            let Some(w) = get(key) else {
                return Ok(None);
            };
            let w = f32_tensor(&w)?;
            if settings.zero_centered_gamma {
                (w + 1.0).map(Some)
            } else {
                Ok(Some(w))
            }
        };
        let qk_norm = match (gain("q_norm.norm.weight")?, gain("k_norm.norm.weight")?) {
            (Some(q), Some(k)) => Some((q, k)),
            _ => None,
        };
        Ok(Self {
            q: Projection::load(&get, "c_q")?,
            a_k: Projection::load(&get, "W_A_k")?,
            a_v: Projection::load(&get, "W_A_v")?,
            b_k: Projection::load(&get, "W_B_k")?,
            b_v: Projection::load(&get, "W_B_v")?,
            shift,
            qk_norm,
            softmax_scaler: get("softmax_scaler").map(|w| f32_tensor(&w)).transpose()?,
            lambda: Projection::load(&get, "lambda_proj")?,
            query_tile: query_tile_rows(),
            settings,
        })
    }

    /// The bytes the layer's weights hold on the host.
    fn weight_bytes(&self) -> u64 {
        let projections = [
            &self.q,
            &self.a_k,
            &self.a_v,
            &self.b_k,
            &self.b_v,
            &self.lambda,
        ]
        .into_iter()
        .chain(self.shift.iter().flat_map(|(k, v)| [k, v]))
        .map(Projection::bytes)
        .sum::<u64>();
        let vectors = self
            .qk_norm
            .iter()
            .flat_map(|(q, k)| [q, k])
            .chain(self.softmax_scaler.iter())
            .map(held_bytes)
            .sum::<u64>();
        projections + vectors
    }

    /// The attention of a prompt `x [tokens, hidden]` at positions `0..tokens`.
    /// Returns `[tokens, signal_heads, head_dim]`.
    #[cfg(test)]
    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_at(x, &mut DiffKv::default())
    }

    /// The attention of the rows `x [tokens, hidden]` at the positions after those `cache` holds.
    /// Their keys and values join `cache`.
    /// Returns `[tokens, signal_heads, head_dim]`.
    pub(crate) fn forward_at(&self, x: &Tensor, cache: &mut DiffKv) -> Result<Tensor> {
        let s = &self.settings;
        let (tokens, hd, rank) = (x.dims()[0], s.head_dim, s.rank);
        let (heads, kv_heads) = (s.heads, s.noise_heads());
        let start = cache.len;
        let dev = x.device();
        let mut q = self.q.forward(x)?.reshape((tokens, heads, hd))?;
        // Each key and value head is the head factor times the shared factors, over the rank.
        let tpa = |a: &Projection, b: &Projection| -> Result<Tensor> {
            let a = a.forward(x)?.reshape((tokens, kv_heads, rank))?;
            let b = b.forward(x)?.reshape((tokens, rank, hd))?;
            div_scalar(&a.matmul(&b)?, rank as f32)
        };
        let mut k = tpa(&self.a_k, &self.b_k)?;
        let mut v = tpa(&self.a_v, &self.b_v)?;
        if let Some((shift_k, shift_v)) = &self.shift {
            // The token before the first, absent at the start of a sequence.
            let before = |last: &[f32]| -> Result<Option<Tensor>> {
                match start == 0 || last.is_empty() {
                    true => Ok(None),
                    false => Tensor::from_slice(last, (1, kv_heads, hd), &dev).map(Some),
                }
            };
            let (k_before, v_before) = (before(&cache.last_k)?, before(&cache.last_v)?);
            cache.last_k = floats(&k.narrow(0, tokens - 1, 1)?)?;
            cache.last_v = floats(&v.narrow(0, tokens - 1, 1)?)?;
            k = token_shift(&k, shift_k, x, k_before.as_ref())?;
            v = token_shift(&v, shift_v, x, v_before.as_ref())?;
        }
        if let Some((q_gain, k_gain)) = &self.qk_norm {
            q = crate::tensor::ops::rms_norm(&q, q_gain, s.norm_eps)?;
            k = crate::tensor::ops::rms_norm(&k, k_gain, s.norm_eps)?;
        }
        if let Some(rotary) = s.rotary {
            let (cos, sin) = rotary_tables(rotary, start, tokens, hd)?;
            q = rotate(&q, &cos, &sin)?;
            k = rotate(&k, &cos, &sin)?;
        }
        if let Some(scaler) = &self.softmax_scaler {
            q = scale_by_position(&q, scaler, s.window, start)?;
        }
        // The rows join the cache rounded to the attention dtype, as the attention reads them.
        let k_rows = floats(&round_to(&k, ATTENTION_DTYPE)?)?;
        let v_rows = floats(&round_to(&v, ATTENTION_DTYPE)?)?;
        let row = kv_heads * hd;
        let tile = self.query_tile.min(tokens).max(1);
        cache.reserve_for(s.window, tile, tokens, row);
        // Each tile of queries joins the cache, reads it, then the cache drops the rows no
        // later query sees.
        // MEMORY: bounded by the tiles of 1 forward: 1 tensor handle each.
        let mut outs = Vec::with_capacity(tokens.div_ceil(tile));
        for from in (0..tokens).step_by(tile) {
            let n = tile.min(tokens - from);
            let span = from * row..(from + n) * row;
            cache.keys.extend_from_slice(&k_rows[span.clone()]);
            cache.values.extend_from_slice(&v_rows[span]);
            cache.len += n;
            #[cfg(test)]
            note_taken(|t| t.cache = t.cache.max(cache.keys.capacity() + cache.values.capacity()));
            outs.push(self.attend(&q.narrow(0, from, n)?, cache, start + from)?);
            if let Some(w) = s.window {
                cache.keep_last(w, row);
            }
        }
        let out = match outs.len() {
            1 => outs.swap_remove(0),
            // MEMORY: bounded by the rows of 1 forward.
            _ => Tensor::cat(&outs.iter().collect::<Vec<_>>(), 0)?,
        };
        let out = if s.exclusive {
            exclude_own_value(&out, &v, heads / kv_heads)?
        } else {
            out
        };
        // Each group: its signal heads less the gated noise head.
        let snr = s.snr();
        let groups = out.reshape((tokens, kv_heads, snr + 1, hd))?;
        let signal = groups.narrow(2, 0, snr)?;
        let noise = groups.narrow(2, snr, 1)?;
        let gate = self
            .lambda
            .forward(x)?
            .sigmoid()?
            .reshape((tokens, kv_heads, 1, 1))?;
        let out = signal.broadcast_sub(&noise.broadcast_mul(&gate)?)?;
        out.reshape((tokens, s.signal_heads, hd))
    }

    /// Causal softmax attention of `q [tokens, heads, hd]` at positions from `q_start` over the
    /// keys and values `cache` holds.
    /// Inputs and output are rounded to the reference's attention dtype.
    fn attend(&self, q: &Tensor, cache: &DiffKv, q_start: usize) -> Result<Tensor> {
        let s = &self.settings;
        let (heads, kv_heads, hd) = (s.heads, s.noise_heads(), s.head_dim);
        let (tokens, rows) = (q.dims()[0], cache.keys.len() / (kv_heads * hd));
        let group = heads / kv_heads;
        let dev = q.device();
        let q = round_to(q, ATTENTION_DTYPE)?
            .transpose(0, 1)?
            .contiguous()?;
        let scale = if s.completed_p {
            1.0 / s.head_dim as f32
        } else {
            (s.head_dim as f64).powf(-0.5) as f32
        };
        // MEMORY: bounded by 1 tile of queries over the rows the cache holds.
        let mask = causal_mask((tokens, q_start), (rows, cache.first), s.window, &dev)?;
        // Each key head's group of query heads in turn: the scores of 1 group are live at a time.
        // MEMORY: bounded by the key heads: 1 tensor handle each.
        let mut outs = Vec::with_capacity(kv_heads);
        for g in 0..kv_heads {
            let qg = q
                .narrow(0, g * group, group)?
                .reshape((group * tokens, hd))?;
            let (kt, vg) = cache.head(g, kv_heads, hd, &dev)?;
            // Each step replaces the scores it reads: at most SCORE_BUFFERS are live.
            // MEMORY: bounded by 1 group of heads, 1 tile of queries and the rows the cache holds.
            let mut scores = qg.matmul(&kt)?;
            #[cfg(test)]
            note_taken(|t| {
                t.gathered = t.gathered.max(kt.elem_count() + vg.elem_count());
                t.scores = t.scores.max(scores.elem_count());
                t.mask = t.mask.max(mask.elem_count());
            });
            scores = (scores * scale as f64)?;
            if let Some(cap) = s.softcap {
                scores = div_scalar(&scores, cap)?;
                scores = scores.tanh()?;
                scores = (scores * cap as f64)?;
            }
            scores = scores
                .reshape((group, tokens, rows))?
                .broadcast_add(&mask)?;
            scores = scores.softmax_last_dim()?.reshape((group * tokens, rows))?;
            outs.push(scores.matmul(&vg)?.reshape((group, tokens, hd))?);
        }
        // MEMORY: bounded by 1 tile of queries.
        let out = Tensor::cat(&outs.iter().collect::<Vec<_>>(), 0)?;
        round_to(&out.transpose(0, 1)?.contiguous()?, ATTENTION_DTYPE)
    }
}

/// The score buffers of 1 group of heads live at once: the scores, the divisor the cap fills
/// and the quotient.
pub(crate) const SCORE_BUFFERS: usize = 3;

/// The rows of queries the attention reads against its cache at a time: the rows the host
/// kernels take in one call.
pub fn query_tile_rows() -> usize {
    crate::inference::engine::model_backend::prefill_tile_rows()
}

/// The largest buffers the attention took on this thread, in floats.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Taken {
    /// The capacity of the cache's keys and values together.
    pub cache: usize,
    /// The keys and values of 1 head gathered from the cache.
    pub gathered: usize,
    /// The scores of 1 group of heads.
    pub scores: usize,
    /// The mask of 1 tile of queries.
    pub mask: usize,
}

#[cfg(test)]
thread_local! {
    static TAKEN: std::cell::Cell<Taken> = const {
        std::cell::Cell::new(Taken { cache: 0, gathered: 0, scores: 0, mask: 0 })
    };
}

/// Updates the largest buffers taken on this thread.
#[cfg(test)]
fn note_taken(update: impl FnOnce(&mut Taken)) {
    TAKEN.with(|cell| {
        let mut t = cell.get();
        update(&mut t);
        cell.set(t);
    });
}

/// The largest buffers taken on this thread since the last call, which starts them again.
#[cfg(test)]
pub(crate) fn take_taken() -> Taken {
    TAKEN.with(|cell| cell.replace(Taken::default()))
}

/// `t [tokens, kv_heads, hd]` mixed with the previous token's by the gate of `proj`.
/// `before` `[1, kv_heads, hd]` is the token before the first, absent at the start of a sequence.
/// The first token of a sequence has no previous one and keeps its own.
fn token_shift(
    t: &Tensor,
    proj: &Projection,
    x: &Tensor,
    before: Option<&Tensor>,
) -> Result<Tensor> {
    let tokens = t.dims()[0];
    let alpha = proj.forward(x)?.sigmoid()?;
    let (prev, alpha) = match before {
        Some(before) => {
            let prev = match tokens {
                1 => before.clone(),
                // MEMORY: bounded by the rows of 1 forward.
                _ => Tensor::cat(&[before, &t.narrow(0, 0, tokens - 1)?], 0)?,
            };
            (prev, alpha.unsqueeze(2)?)
        }
        None if tokens < 2 => return Ok(t.clone()),
        None => {
            let prev = t.narrow(0, 0, tokens - 1)?.pad_with_zeros(0, 1, 0)?;
            let alpha = alpha.narrow(0, 1, tokens - 1)?.pad_with_zeros(0, 1, 0)?;
            (prev, alpha.unsqueeze(2)?)
        }
    };
    let keep = alpha.affine(-1.0, 1.0)?;
    prev.broadcast_mul(&alpha)? + t.broadcast_mul(&keep)?
}

/// The cosine and sine of positions `start..start + tokens` and each pair, `[tokens, 1, hd / 2]`,
/// rounded to the reference's rotary dtype.
/// The pairs a partial rotary leaves have cosine 1 and sine 0.
fn rotary_tables(
    rotary: Rotary,
    start: usize,
    tokens: usize,
    hd: usize,
) -> Result<(Tensor, Tensor)> {
    let half = hd / 2;
    let (theta, turned) = match rotary {
        Rotary::Full { theta } => (theta, half),
        Rotary::Partial { theta } => (theta, (half as f32 * PARTIAL_ROTARY_SHARE) as usize),
    };
    let mut cos = Vec::with_capacity(tokens * half);
    let mut sin = Vec::with_capacity(tokens * half);
    for t in start..start + tokens {
        for i in 0..half {
            let (c, s) = if i < turned {
                let inv_freq = 1.0 / theta.powf((2 * i) as f32 / hd as f32);
                let angle = t as f32 * inv_freq;
                (angle.cos(), angle.sin())
            } else {
                (1.0, 0.0)
            };
            cos.push(c);
            sin.push(s);
        }
    }
    let table = |v: Vec<f32>| -> Result<Tensor> {
        round_to(
            &Tensor::from_vec(v, (tokens, 1, half), &Device::Cpu)?,
            ROTARY_DTYPE,
        )
    };
    Ok((table(cos)?, table(sin)?))
}

/// `x [tokens, heads, hd]` turned by the tables: each first-half value with its second-half pair.
fn rotate(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let half = x.dims()[2] / 2;
    let (cos, sin) = (cos.to_device(&x.device())?, sin.to_device(&x.device())?);
    let x1 = x.narrow(2, 0, half)?;
    let x2 = x.narrow(2, half, half)?;
    let y1 = (x1.broadcast_mul(&cos)? + x2.broadcast_mul(&sin)?)?;
    let y2 = (x2.broadcast_mul(&cos)? - x1.broadcast_mul(&sin)?)?;
    // MEMORY: bounded by the rows of 1 forward, as `x` is.
    Tensor::cat(&[&y1, &y2], 2)
}

/// `q [tokens, heads, hd]` at positions from `start` scaled per head by `scaler` times the log
/// of the position plus 1.
/// A bounded window caps that count at its size.
fn scale_by_position(
    q: &Tensor,
    scaler: &Tensor,
    window: Option<usize>,
    start: usize,
) -> Result<Tensor> {
    let (tokens, heads) = (q.dims()[0], q.dims()[1]);
    // MEMORY: bounded 1 vector: 1 scale per head.
    let scaler = scaler.to_device(&Device::Cpu)?.to_vec1::<f32>()?;
    let mut factor = Vec::with_capacity(tokens * heads);
    for t in start..start + tokens {
        let count = (t + 1) as f32;
        let count = match window {
            Some(w) if w > 0 => count.min(w as f32),
            _ => count,
        };
        factor.extend(scaler.iter().map(|s| s * count.ln()));
    }
    let factor = Tensor::from_vec(factor, (tokens, heads, 1), &q.device())?;
    q.broadcast_mul(&factor)
}

/// `[tokens, rows]`: 0 where a query sees a key, minus infinity elsewhere.
/// The queries stand at positions from `q_start`, the keys at positions from `k_first`.
fn causal_mask(
    (tokens, q_start): (usize, usize),
    (rows, k_first): (usize, usize),
    window: Option<usize>,
    dev: &Device,
) -> Result<Tensor> {
    let mut mask = Vec::with_capacity(tokens * rows);
    for i in q_start..q_start + tokens {
        for j in k_first..k_first + rows {
            let seen = j <= i && window.is_none_or(|w| j + w >= i);
            mask.push(if seen { 0.0f32 } else { f32::NEG_INFINITY });
        }
    }
    Tensor::from_vec(mask, (tokens, rows), dev)
}

/// The activation of a layer's output gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateAct {
    Silu,
    Sigmoid,
}

/// How a layer gates its attention's output before its output projection.
#[derive(Clone, Copy, Debug)]
pub struct GateSettings {
    pub act: GateAct,
    /// The offset added to the gate's input before its activation.
    pub bias: f32,
}

/// A layer's gate: per lane of each signal head, or 1 per signal head.
struct OutputGate {
    proj: Projection,
    settings: GateSettings,
}

impl OutputGate {
    /// `y [tokens, signal_heads, hd]` times the gate of the rows `x [tokens, hidden]`.
    fn apply(&self, y: &Tensor, x: &Tensor) -> Result<Tensor> {
        let (tokens, heads) = (y.dims()[0], y.dims()[1]);
        let g = self.proj.forward(x)?;
        let lanes = g.dims()[1] / heads;
        let g = g.reshape((tokens, heads, lanes))?;
        let g = g.affine(1.0, self.settings.bias)?;
        let g = match self.settings.act {
            GateAct::Silu => g.silu()?,
            GateAct::Sigmoid => g.sigmoid()?,
        };
        y.broadcast_mul(&g)
    }
}

/// The differential attention of one layer as a token mixer, on the host, with its cache.
/// Its output is the signal heads' outputs, gated when the layer gates them, before the layer's
/// output projection.
pub struct DiffAttention {
    attn: DiffTpa,
    gate: Option<OutputGate>,
    pub state: Option<DiffKv>,
    /// Times the cache was replaced or dropped.
    pub(super) moves: u64,
}

impl DiffAttention {
    /// The layer whose tensors `get` returns by their name in the reference's block: the
    /// attention's under `mixer.`, the gate's as `gate_proj.weight`.
    /// The layer gates its output when it holds the gate's tensor.
    pub fn load(
        settings: DiffTpaSettings,
        gate: GateSettings,
        get: impl Fn(&str) -> Option<Weight>,
    ) -> Result<Self> {
        let width = settings.signal_heads * settings.head_dim;
        let heads = settings.signal_heads;
        let attn = DiffTpa::load(settings, |name| get(&format!("mixer.{name}")))?;
        let gate = match get("gate_proj.weight") {
            None => None,
            Some(_) => {
                let proj = Projection::load(&get, "gate_proj")?;
                if proj.out_rows() != width && proj.out_rows() != heads {
                    return Err(Error(format!(
                        "diff_tpa: a gate of {} rows fits neither {heads} heads nor {width} lanes",
                        proj.out_rows()
                    )));
                }
                Some(OutputGate {
                    proj,
                    settings: gate,
                })
            }
        };
        Ok(Self {
            attn,
            gate,
            state: None,
            moves: 0,
        })
    }

    /// The width of the mixer's output: every signal head's lanes.
    pub fn out_width(&self) -> usize {
        self.attn.settings.signal_heads * self.attn.settings.head_dim
    }

    /// The bytes the mixer's weights hold on the host: its projections as stored, its vectors
    /// in F32.
    pub fn weight_bytes(&self) -> u64 {
        self.attn.weight_bytes() + self.gate.as_ref().map_or(0, |g| g.proj.bytes())
    }

    /// The most bytes the mixer's cache holds for a sequence of `tokens` positions, as
    /// [`DiffKv::bytes_at`] counts them.
    pub fn cache_bytes_at(&self, tokens: usize) -> u64 {
        DiffKv::bytes_at(&self.attn.settings, self.attn.shift.is_some(), tokens)
    }

    /// The most bytes a forward of `rows` rows takes beyond its cache, at a sequence of `tokens`
    /// positions, as [`DiffKv::forward_bytes_at`] counts them.
    pub fn forward_bytes_at(&self, tokens: usize, rows: usize) -> u64 {
        DiffKv::forward_bytes_at(&self.attn.settings, tokens, rows, self.attn.query_tile)
    }

    /// Reads the queries in tiles of `rows` rows.
    #[cfg(test)]
    pub(crate) fn set_query_tile(&mut self, rows: usize) {
        self.attn.query_tile = rows.max(1);
    }

    /// The settings of the layer.
    #[cfg(test)]
    pub(crate) fn settings(&self) -> &DiffTpaSettings {
        &self.attn.settings
    }

    /// The mixed tokens of `x` `[1, seq, hidden]` at positions from `index_pos`,
    /// `[1, seq, signal_heads * head_dim]`.
    /// Starts an empty cache at position 0 and continues the cache otherwise.
    pub fn forward(&mut self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let (b, seq, hidden) = x.dims3()?;
        if b != 1 {
            return Err(Error::msg(
                "the differential attention keeps one sequence's cache",
            ));
        }
        if index_pos == 0 && self.state.is_some() {
            self.state = None;
            self.moves += 1;
        }
        let held = self.state.as_ref().map_or(0, |c| c.len);
        if held != index_pos {
            return Err(Error(format!(
                "the differential attention holds {held} tokens and cannot continue from \
                 position {index_pos}"
            )));
        }
        let (device, dtype) = (x.device().clone(), x.dtype());
        let host = x
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .reshape((seq, hidden))?;
        let cache = self.state.get_or_insert_with(DiffKv::default);
        let y = self.attn.forward_at(&host, cache)?;
        let y = match &self.gate {
            Some(gate) => gate.apply(&y, &host)?,
            None => y,
        };
        y.reshape((1, seq, self.out_width()))?
            .to_device(&device)?
            .to_dtype(dtype)
    }
}

/// `out [tokens, heads, hd]` less its part along the direction of its own token's value.
/// Each step rounds to the reference's attention dtype, as the reference computes it there.
fn exclude_own_value(out: &Tensor, v: &Tensor, group: usize) -> Result<Tensor> {
    let kv_heads = v.dims()[1];
    let ids: Vec<u32> = (0..kv_heads * group).map(|h| (h / group) as u32).collect();
    let ids = Tensor::from_vec(ids, (kv_heads * group,), &v.device())?;
    let v = v.index_select(&ids, 1)?;
    let len = v.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?;
    let len = len.maximum(&Tensor::full(
        EXCLUSIVE_NORM_FLOOR,
        len.dims(),
        &len.device(),
    )?)?;
    let dir = round_to(&v.broadcast_div(&len)?, ATTENTION_DTYPE)?;
    let along = round_to(&(out * &dir)?, ATTENTION_DTYPE)?.sum_keepdim(D::Minus1)?;
    let along = round_to(&along, ATTENTION_DTYPE)?;
    let part = round_to(&dir.broadcast_mul(&along)?, ATTENTION_DTYPE)?;
    round_to(&(out - &part)?, ATTENTION_DTYPE)
}

#[cfg(test)]
mod tests {
    use super::{DiffTpa, DiffTpaSettings, Rotary};
    use crate::tensor::quantized::{GgmlDType, QTensor};
    use crate::tensor::{Device, Tensor};
    use serde_json::Value;

    /// The reference's weights, input and output, recorded with torch seeded 0 for 3 configs.
    fn cases() -> Value {
        serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/vectors/diff_tpa.json"
        )))
        .unwrap()
    }

    fn floats(v: &Value) -> Vec<f32> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect()
    }

    fn dims(v: &Value) -> Vec<usize> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as usize)
            .collect()
    }

    /// The settings the reference's config sets from the recorded keys, with its defaults.
    fn settings(c: &Value) -> DiffTpaSettings {
        let get = |k: &str| c.get(k);
        let heads = get("num_attention_heads").unwrap().as_u64().unwrap() as usize;
        let theta = get("rope_theta").and_then(Value::as_f64).unwrap_or(0.0) as f32;
        let rotary = match get("rope_type").and_then(Value::as_str) {
            Some("rope") => Some(Rotary::Full { theta }),
            Some("p-rope") => Some(Rotary::Partial { theta }),
            _ => None,
        };
        let flag = |k: &str| get(k).and_then(Value::as_bool).unwrap_or(false);
        let window = get("slw_wsize").and_then(Value::as_i64).unwrap_or(-1);
        let softcap = get("softcap_attn").and_then(Value::as_f64).unwrap_or(0.0) as f32;
        DiffTpaSettings {
            heads,
            signal_heads: get("num_signal_heads_diff")
                .and_then(Value::as_u64)
                .map_or(heads / 2, |n| n as usize),
            head_dim: get("head_dim").unwrap().as_u64().unwrap() as usize,
            rank: get("tpa_rank").unwrap().as_u64().unwrap() as usize,
            norm_eps: 1e-6,
            zero_centered_gamma: flag("zero_centered_gamma"),
            rotary,
            window: (window >= 0).then_some(window as usize),
            softcap: (softcap > 0.0).then_some(softcap),
            completed_p: flag("use_completed_p"),
            exclusive: flag("xsa"),
        }
    }

    /// The output of the recorded case `name` must match the reference within `1e-4`.
    fn check(name: &str) {
        let all = cases();
        let case = &all[name];
        let weights = case["weights"].as_object().unwrap();
        let get = |key: &str| {
            weights.get(key).map(|w| {
                let t =
                    Tensor::from_vec(floats(&w["data"]), dims(&w["shape"]), &Device::Cpu).unwrap();
                std::sync::Arc::new(QTensor::quantize(&t, GgmlDType::F32).unwrap())
            })
        };
        let s = settings(&case["settings"]);
        let input = floats(&case["input"]);
        let hidden = case["settings"]["hidden_size"].as_u64().unwrap() as usize;
        let x =
            Tensor::from_vec(input.clone(), (input.len() / hidden, hidden), &Device::Cpu).unwrap();
        let attn = DiffTpa::load(s, get).unwrap();
        let out = attn.forward(&x).unwrap();
        assert_eq!(out.dims(), dims(&case["output"]["shape"]).as_slice());
        let got = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let want = floats(&case["output"]["data"]);
        let worst = got
            .iter()
            .zip(&want)
            .map(|(g, w)| (g - w).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 1e-4, "{name}: worst difference {worst}");
    }

    #[test]
    fn the_default_layer_matches_the_reference() {
        check("defaults");
    }

    #[test]
    fn a_layer_with_every_option_matches_the_reference() {
        check("every_option");
    }

    #[test]
    fn a_layer_with_full_rotary_and_no_norms_matches_the_reference() {
        check("full_rope");
    }
}
