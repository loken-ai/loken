//! Latent attention on the host.
//!
//! A layer projects its input to a query, through a low-rank factor or in 1 step, and to 1
//! latent row per token. The latent row is a `kv_lora_rank` vector, normalised, beside a
//! `rope_dim` position key that is rotated. The layer caches that row and nothing else: the keys
//! and values of every head are linear in the latent, `k_nope = W_UK c` and `v = W_UV c`, with
//! both matrices cut from one `kv_b` projection.
//!
//! A query attends in the latent space. Its non-rotated part is carried through `W_UK` once, so a
//! score is `q_abs . c + q_pe . k_pe` against every cached row, and the weighted latents go
//! through `W_UV` once at the end. The result equals attention over the expanded keys and
//! values, and a cached token costs 1 row instead of a key and a value per head.
//!
//! A layer may carry a sparse indexer (`dsa.rs`) that picks, per query, the tokens it attends to,
//! or reuse the pick of an earlier layer; without either it attends to every token it may see.
//!
//! A layer may attend over the latent rows an earlier layer projected instead of its own.
//! It caches a copy of them and keeps its own `kv_b`.
//!
//! A layer with a position scale multiplies each head of its query by
//! `slope * ln(position + 1) + bias`, the head's own slope and bias.
//!
//! A layer without a rope slice rotates nothing: its query and its latent row carry no position
//! key.
//!
//! The mixer returns the heads' values side by side, before the layer's output projection.
//! Rotation pairs adjacent lanes of the rotated slice, for the query and the position key alike.

use super::dsa::{Indexer, Selected, SelectionCell};
use super::mla_config::MlaMeta;
use super::{DType, Device, QMatMul, Result, Tensor};
use rayon::prelude::*;
use std::sync::{Arc, Mutex};

/// What a layer keeps of the tokens it has seen: 1 latent row and 1 rotated position key
/// per token, `kv_lora_rank + rope_dim` values each, and 1 indexer key per token on a layer
/// that runs an indexer.
#[derive(Clone, Debug, Default)]
pub struct MlaState {
    /// Tokens held.
    pub len: usize,
    /// `len` rows of `[latent | position key]`.
    pub rows: Vec<f32>,
    /// `len` indexer keys; empty on a layer without an indexer.
    pub index_keys: Vec<f32>,
}

/// How a layer projects its input to the heads of its query.
pub enum MlaQuery {
    /// A low-rank factor, normalised, then lifted to the heads.
    Factored {
        q_a: QMatMul,
        /// Scale of the norm on the query factor, `[q_lora_rank]`.
        q_a_norm: Vec<f32>,
        q_b: QMatMul,
    },
    /// The heads projected from the input in 1 step, `n_head * qk_dim` outputs.
    Direct(QMatMul),
}

/// Where a layer's latent rows come from.
pub enum LatentRows {
    /// Projected from the layer's input.
    Own {
        /// Projects to the latent row and the position key, `kv_lora_rank + rope_dim` outputs.
        kv_a: QMatMul,
        /// Scale of the norm on the latent row, `[kv_lora_rank]`.
        kv_a_norm: Vec<f32>,
    },
    /// The rows an earlier layer of the forward projected, read from the cell it fills.
    Shared(Arc<RowsCell>),
}

/// A factor per head that grows with the log of the query's position:
/// `slope * ln(position + 1) + bias`.
#[derive(Clone, Debug)]
pub struct PositionScale {
    slope: Vec<f32>,
    bias: Vec<f32>,
}

impl PositionScale {
    /// The scale of `heads` heads, refused when a vector holds another count.
    pub fn new(slope: Vec<f32>, bias: Vec<f32>, heads: usize) -> Result<Self> {
        if slope.len() != heads || bias.len() != heads {
            return Err(crate::tensor::Error::msg(format!(
                "a position scale of {} slopes and {} biases for {heads} heads",
                slope.len(),
                bias.len()
            )));
        }
        Ok(Self { slope, bias })
    }

    /// The factor of head `head` at `position`.
    pub fn at(&self, head: usize, position: usize) -> f32 {
        self.slope[head] * (position as f32 + 1.0).ln() + self.bias[head]
    }

    /// Each `width` wide head of `row` multiplied by its factor at `position`.
    pub fn apply(&self, row: &mut [f32], width: usize, position: usize) {
        for (h, head) in row.chunks_exact_mut(width).enumerate() {
            let f = self.at(h, position);
            head.iter_mut().for_each(|v| *v *= f);
        }
    }
}

/// The latent rows a layer projected in the forward in progress, for the later layers that
/// attend over them.
#[derive(Default)]
pub struct RowsCell(Mutex<Option<(usize, Arc<Vec<f32>>)>>);

impl RowsCell {
    /// Leaves the rows of the positions from `first` on.
    pub fn put(&self, first: usize, rows: Vec<f32>) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = Some((first, Arc::new(rows)));
    }

    /// The `count` rows of `width` values from position `first`, or why a layer cannot use
    /// what is held.
    pub fn get(&self, first: usize, count: usize, width: usize) -> Result<Arc<Vec<f32>>> {
        match self.0.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            Some((at, rows)) if *at == first && rows.len() == count * width => Ok(rows.clone()),
            Some((at, rows)) => Err(crate::tensor::Error::msg(format!(
                "the held latent rows are {} values from position {at}, this forward reads \
                 {count} rows of {width} from {first}",
                rows.len()
            ))),
            None => Err(crate::tensor::Error::msg(
                "a layer that reads another's latent rows ran before that layer",
            )),
        }
    }
}

/// The weights of a latent attention layer, F32 where the mixer reads them on the host.
pub struct MlaWeights {
    pub query: MlaQuery,
    pub latent: LatentRows,
    /// `[n_head * (nope_dim + v_dim), kv_lora_rank]`: per head, `nope_dim` rows of `W_UK`, then
    /// `v_dim` rows of `W_UV`.
    pub kv_b: Vec<f32>,
    /// The position scale of the query's heads, on a layer that has one.
    pub q_scale: Option<PositionScale>,
}

/// A latent attention layer.
pub struct Mla {
    pub(super) meta: MlaMeta,
    pub(super) n_head: usize,
    w: MlaWeights,
    /// Rotation frequency of each lane pair of the rotated slice.
    inv_freq: Vec<f32>,
    /// Multiplies a score before the softmax.
    scale: f32,
    /// Epsilon of the norms on the query factor and the latent row.
    norm_eps: f32,
    /// The indexer, on a layer that runs one.
    indexer: Option<Indexer>,
    /// Where the model's layers leave and find their selection; present when the model has an
    /// indexer, on the layers that run it and on the ones that reuse its selection.
    selection: Option<Arc<SelectionCell>>,
    /// Where the layer leaves the latent rows it projects, when later layers attend over them.
    published: Option<Arc<RowsCell>>,
    pub state: Option<MlaState>,
    /// Times the state was dropped or replaced.
    pub(super) moves: u64,
}

/// `row` scaled to unit root mean square, then by `scale`.
pub fn rms_norm_row(row: &mut [f32], scale: &[f32], eps: f32) {
    let ms = row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32;
    let inv = 1.0 / (ms + eps).sqrt();
    for (v, s) in row.iter_mut().zip(scale) {
        *v = *v * inv * s;
    }
}

/// The rotation frequencies of `dim` lanes at base `base`.
pub fn pair_frequencies(dim: usize, base: f32) -> Vec<f32> {
    super::rope::yarn_frequencies(dim, base, None)
}

/// Lane pair `(2j, 2j + 1)` of `row` rotated by `position * inv_freq[j]`.
pub fn rotate_pairs(row: &mut [f32], position: usize, inv_freq: &[f32]) {
    for (j, f) in inv_freq.iter().enumerate() {
        let (sin, cos) = (position as f32 * f).sin_cos();
        let (a, b) = (row[2 * j], row[2 * j + 1]);
        row[2 * j] = a * cos - b * sin;
        row[2 * j + 1] = b * cos + a * sin;
    }
}

impl Mla {
    /// The layer over `weights`. `scale` multiplies a score; `inv_freq` is the rotation
    /// frequency of each lane pair of the rotated slice.
    pub fn new(
        meta: MlaMeta,
        n_head: usize,
        w: MlaWeights,
        inv_freq: Vec<f32>,
        scale: f32,
        norm_eps: f32,
    ) -> Result<Self> {
        let bad = |what: &str, got: usize, want: usize| {
            crate::tensor::Error::msg(format!(
                "latent attention: {what} holds {got} values, the header says {want}"
            ))
        };
        match (&w.query, meta.q_lora_rank) {
            (MlaQuery::Factored { q_a_norm, .. }, Some(q_rank)) => {
                if q_a_norm.len() != q_rank {
                    return Err(bad("the query norm", q_a_norm.len(), q_rank));
                }
            }
            (MlaQuery::Direct(_), None) => {}
            _ => {
                return Err(crate::tensor::Error::msg(
                    "latent attention: the query's tensors and the header's query rank disagree",
                ))
            }
        }
        if let LatentRows::Own { kv_a_norm, .. } = &w.latent {
            if kv_a_norm.len() != meta.kv_lora_rank {
                return Err(bad("the latent norm", kv_a_norm.len(), meta.kv_lora_rank));
            }
        }
        let want = n_head * (meta.nope_dim + meta.v_dim) * meta.kv_lora_rank;
        if w.kv_b.len() != want {
            return Err(bad("kv_b", w.kv_b.len(), want));
        }
        if inv_freq.len() * 2 != meta.rope_dim {
            return Err(bad(
                "the rotation frequencies",
                inv_freq.len() * 2,
                meta.rope_dim,
            ));
        }
        Ok(Self {
            inv_freq,
            meta,
            n_head,
            w,
            scale,
            norm_eps,
            indexer: None,
            selection: None,
            published: None,
            state: None,
            moves: 0,
        })
    }

    /// The layer leaving the latent rows it projects in `cell`, for the later layers that
    /// attend over them.
    pub fn with_published_rows(mut self, cell: Arc<RowsCell>) -> Self {
        self.published = Some(cell);
        self
    }

    /// The layer in a model with a sparse indexer: it runs `indexer` when it has one, else it
    /// attends to what an earlier layer left in `cell`.
    pub fn with_selection(mut self, indexer: Option<Indexer>, cell: Arc<SelectionCell>) -> Self {
        self.indexer = indexer;
        self.selection = Some(cell);
        self
    }

    /// Values of a cached token's row.
    pub(super) fn row_width(&self) -> usize {
        self.meta.kv_lora_rank + self.meta.rope_dim
    }

    /// Values of a cached token's indexer key, `0` on a layer that runs no indexer.
    pub(super) fn index_width(&self) -> usize {
        self.indexer.as_ref().map_or(0, |ix| ix.head_dim)
    }

    /// Whether this layer attends over the latent rows `source` projects and leaves for the
    /// later layers.
    pub(super) fn reads_rows_of(&self, source: &Mla) -> bool {
        match (&self.w.latent, &source.published) {
            (LatentRows::Shared(cell), Some(left)) => Arc::ptr_eq(cell, left),
            _ => false,
        }
    }

    /// Width of the heads' values side by side.
    pub fn out_width(&self) -> usize {
        self.n_head * self.meta.v_dim
    }

    /// The cell the layer leaves its selection in and finds an earlier layer's, when the model
    /// has an indexer.
    #[cfg(test)]
    pub(super) fn selection_cell(&self) -> Option<&Arc<SelectionCell>> {
        self.selection.as_ref()
    }

    /// The format the projection to the query's heads runs in, by its GGUF name.
    pub fn query_format(&self) -> &'static str {
        match &self.w.query {
            MlaQuery::Factored { q_b, .. } => q_b.format_name(),
            MlaQuery::Direct(q) => q.format_name(),
        }
    }

    /// Tokens held.
    pub fn len(&self) -> usize {
        self.state.as_ref().map_or(0, |s| s.len)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Drop the tokens from position `len` on: the cache then holds the first `len` tokens.
    pub fn truncate(&mut self, len: usize) {
        let width = self.row_width();
        let index_width = self.index_width();
        if let Some(state) = self.state.as_mut().filter(|s| s.len > len) {
            state.len = len;
            state.rows.truncate(len * width);
            state.index_keys.truncate(len * index_width);
        }
    }

    /// The heads' values for the rows of `x` `[1, seq, hidden]`, which stand at positions
    /// `index_pos..index_pos + seq`. A forward at position 0 starts the cache again; any other
    /// must continue it. The result has the shape `[1, seq, n_head * v_dim]` and `x`'s device
    /// and type.
    pub fn forward(&mut self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        let (b, seq, _) = x.dims3()?;
        if b != 1 {
            return Err(crate::tensor::Error::msg(
                "latent attention keeps one sequence's cache",
            ));
        }
        if index_pos == 0 && self.state.is_some() {
            self.state = None;
            self.moves += 1;
        }
        if self.len() != index_pos {
            return Err(crate::tensor::Error::msg(format!(
                "latent attention holds {} tokens and cannot continue from position {index_pos}",
                self.len()
            )));
        }
        let (device, dtype) = (x.device().clone(), x.dtype());
        let host = x
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .contiguous()?;
        let width = self.row_width();
        let qk = self.meta.qk_dim();
        let floats = |t: Tensor| -> Result<Vec<f32>> {
            t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()
        };

        // The query: per-head projection, through a normalised factor when the layer has one,
        // rotation of each head's rotated slice, then the position scale.
        let (factor, mut q) = match &self.w.query {
            MlaQuery::Factored { q_a, q_a_norm, q_b } => {
                let q_rank = q_a_norm.len();
                let mut factor = floats(q_a.forward(&host)?)?;
                for row in factor.chunks_exact_mut(q_rank) {
                    rms_norm_row(row, q_a_norm, self.norm_eps);
                }
                let factor_tensor =
                    Tensor::from_vec(factor.clone(), (1, seq, q_rank), &Device::Cpu)?;
                let q = floats(q_b.forward(&factor_tensor)?)?;
                (factor, q)
            }
            MlaQuery::Direct(q) => (Vec::new(), floats(q.forward(&host)?)?),
        };
        if q.len() != seq * self.n_head * qk {
            return Err(crate::tensor::Error::msg(format!(
                "latent attention: the query projection gives {} values for {seq} rows of {} \
                 heads of {qk}",
                q.len(),
                self.n_head
            )));
        }
        for (t, token) in q.chunks_exact_mut(self.n_head * qk).enumerate() {
            for head in token.chunks_exact_mut(qk) {
                rotate_pairs(
                    &mut head[self.meta.nope_dim..],
                    index_pos + t,
                    &self.inv_freq,
                );
            }
            if let Some(s) = &self.w.q_scale {
                s.apply(token, qk, index_pos + t);
            }
        }

        // The cache rows: normalised latent, rotated position key, or the rows an earlier
        // layer projected. A layer that reads them reads before it changes its cache.
        let rows = match &self.w.latent {
            LatentRows::Own { kv_a, kv_a_norm } => {
                let mut rows = floats(kv_a.forward(&host)?)?;
                for (t, row) in rows.chunks_exact_mut(width).enumerate() {
                    let (latent, key) = row.split_at_mut(self.meta.kv_lora_rank);
                    rms_norm_row(latent, kv_a_norm, self.norm_eps);
                    rotate_pairs(key, index_pos + t, &self.inv_freq);
                }
                rows
            }
            LatentRows::Shared(cell) => cell.get(index_pos, seq, width)?.to_vec(),
        };
        // A layer that reuses a selection reads it before it changes its cache.
        let reused = match (&self.indexer, &self.selection) {
            (None, Some(cell)) => Some(cell.get(index_pos, seq)?),
            _ => None,
        };
        if let Some(cell) = &self.published {
            cell.put(index_pos, rows.clone());
        }
        let mut state = self.state.take().unwrap_or_default();
        state.rows.extend_from_slice(&rows);
        state.len += seq;

        // The tokens each row attends to: this layer's pick, the one an earlier layer left, or
        // every token the row may see.
        let picked = match (&self.indexer, &self.selection) {
            (Some(ix), Some(cell)) => {
                let input = host.flatten_all()?.to_vec1::<f32>()?;
                state
                    .index_keys
                    .extend(ix.keys(&input, index_pos, &self.inv_freq));
                let rows = ix.select(
                    &input,
                    &factor,
                    &state.index_keys,
                    index_pos,
                    &self.inv_freq,
                );
                Some(cell.put(Selected {
                    first: index_pos,
                    rows,
                }))
            }
            _ => reused,
        };

        let mut out = Vec::with_capacity(seq * self.out_width());
        let keys: Vec<u32> = (0..state.len as u32).collect();
        for (t, query) in q.chunks_exact(self.n_head * qk).enumerate() {
            let visible = picked
                .as_ref()
                .and_then(|p| p.rows[t].as_deref())
                .unwrap_or(&keys[..=index_pos + t]);
            out.extend(self.attend(query, &state.rows, visible));
        }
        self.state = Some(state);
        Tensor::from_vec(out, (1, seq, self.out_width()), &Device::Cpu)?
            .to_device(&device)?
            .to_dtype(dtype)
    }

    /// A query's heads against the cached rows named by `keys`: the rotated query `[n_head *
    /// qk_dim]`, the cache `rows`, the positions attended. Returns `[n_head * v_dim]`.
    pub(super) fn attend(&self, query: &[f32], rows: &[f32], keys: &[u32]) -> Vec<f32> {
        let m = &self.meta;
        let (kv, rope, nope, v) = (m.kv_lora_rank, m.rope_dim, m.nope_dim, m.v_dim);
        let (qk, width) = (m.qk_dim(), self.row_width());
        let per_head = nope + v;
        let mut out = vec![0f32; self.n_head * v];
        out.par_chunks_mut(v).enumerate().for_each(|(h, out)| {
            let q = &query[h * qk..(h + 1) * qk];
            let (q_nope, q_pe) = q.split_at(nope);
            let b = &self.w.kv_b[h * per_head * kv..(h + 1) * per_head * kv];
            // The query carried into the latent space: `q_nope . W_UK`.
            let mut q_abs = vec![0f32; kv];
            for (d, qd) in q_nope.iter().enumerate() {
                let w = &b[d * kv..(d + 1) * kv];
                for (a, wc) in q_abs.iter_mut().zip(w) {
                    *a += qd * wc;
                }
            }
            let mut scores: Vec<f32> = keys
                .iter()
                .map(|&j| {
                    let row = &rows[j as usize * width..(j as usize + 1) * width];
                    let dot =
                        |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
                    self.scale * (dot(&q_abs, &row[..kv]) + dot(q_pe, &row[kv..kv + rope]))
                })
                .collect();
            let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0f32;
            for s in scores.iter_mut() {
                *s = (*s - top).exp();
                sum += *s;
            }
            // The weighted latents, then through `W_UV`.
            let mut ctx = vec![0f32; kv];
            for (p, &j) in scores.iter().zip(keys) {
                let row = &rows[j as usize * width..j as usize * width + kv];
                let p = p / sum;
                for (c, r) in ctx.iter_mut().zip(row) {
                    *c += p * r;
                }
            }
            for (d, o) in out.iter_mut().enumerate() {
                let w = &b[(nope + d) * kv..(nope + d + 1) * kv];
                *o = w.iter().zip(&ctx).map(|(a, c)| a * c).sum();
            }
        });
        out
    }
}

/// The joined `kv_b` of a head set whose key and value halves a file stores apart.
///
/// `k_b` is `[n_head, kv_lora_rank, nope_dim]`: per head, `W_UK` transposed.
/// `v_b` is `[n_head, v_dim, kv_lora_rank]`: per head, `W_UV`.
/// The result is `[n_head * (nope_dim + v_dim), kv_lora_rank]`: per head, `nope_dim` rows of
/// `W_UK`, then `v_dim` rows of `W_UV`.
pub fn joined_kv_b(
    k_b: &[f32],
    v_b: &[f32],
    meta: &MlaMeta,
    n_head: usize,
) -> crate::tensor::Result<Vec<f32>> {
    let (kv, nope, v_dim) = (meta.kv_lora_rank, meta.nope_dim, meta.v_dim);
    if k_b.len() != n_head * kv * nope || v_b.len() != n_head * v_dim * kv {
        return Err(crate::tensor::Error::msg(format!(
            "latent attention: {} key and {} value weights of the split kv_b for {n_head} heads \
             of {nope} and {v_dim} lanes over a latent of {kv}",
            k_b.len(),
            v_b.len()
        )));
    }
    let mut out = Vec::with_capacity(n_head * (nope + v_dim) * kv);
    for h in 0..n_head {
        let k = &k_b[h * kv * nope..(h + 1) * kv * nope];
        for d in 0..nope {
            out.extend((0..kv).map(|c| k[c * nope + d]));
        }
        out.extend_from_slice(&v_b[h * v_dim * kv..(h + 1) * v_dim * kv]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::generic_transformer::dsa::IndexerWeights;
    use crate::tensor::quantized::{GgmlDType, QTensor};

    fn values(n: usize, seed: u64, amp: f32) -> Vec<f32> {
        let mut s = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 2.0 * amp
            })
            .collect()
    }

    fn projection(out: usize, inp: usize, seed: u64) -> QMatMul {
        let w = Tensor::from_vec(values(out * inp, seed, 0.4), (out, inp), &Device::Cpu).unwrap();
        QMatMul::from_qtensor(QTensor::quantize_onto(&w, GgmlDType::F32, &Device::Cpu).unwrap())
            .unwrap()
    }

    const HIDDEN: usize = 24;
    const HEADS: usize = 3;

    fn meta() -> MlaMeta {
        MlaMeta {
            q_lora_rank: Some(10),
            kv_lora_rank: 12,
            nope_dim: 6,
            rope_dim: 4,
            v_dim: 5,
            index: None,
            rope_layers: None,
            kv_source: None,
        }
    }

    /// A `kv_b` split as a converter stores it, key half transposed per head, joins back whole.
    #[test]
    fn a_split_kv_b_joins_back_to_the_whole_projection() {
        let m = meta();
        let (kv, nope, v_dim) = (m.kv_lora_rank, m.nope_dim, m.v_dim);
        let whole = values(HEADS * (nope + v_dim) * kv, 7, 1.0);
        let (mut k_b, mut v_b) = (Vec::new(), Vec::new());
        for h in 0..HEADS {
            let head = &whole[h * (nope + v_dim) * kv..(h + 1) * (nope + v_dim) * kv];
            for c in 0..kv {
                k_b.extend((0..nope).map(|d| head[d * kv + c]));
            }
            v_b.extend_from_slice(&head[nope * kv..]);
        }
        assert_eq!(super::joined_kv_b(&k_b, &v_b, &m, HEADS).unwrap(), whole);
        assert!(super::joined_kv_b(&k_b[1..], &v_b, &m, HEADS).is_err());
    }

    fn layer(seed: u64) -> Mla {
        let m = meta();
        let w = MlaWeights {
            query: MlaQuery::Factored {
                q_a: projection(10, HIDDEN, seed),
                q_a_norm: values(10, seed + 1, 0.5).iter().map(|v| 1.0 + v).collect(),
                q_b: projection(HEADS * m.qk_dim(), 10, seed + 2),
            },
            latent: LatentRows::Own {
                kv_a: projection(m.kv_lora_rank + m.rope_dim, HIDDEN, seed + 3),
                kv_a_norm: values(12, seed + 4, 0.5).iter().map(|v| 1.0 + v).collect(),
            },
            kv_b: values(
                HEADS * (m.nope_dim + m.v_dim) * m.kv_lora_rank,
                seed + 5,
                0.4,
            ),
            q_scale: None,
        };
        Mla::new(
            m.clone(),
            HEADS,
            w,
            pair_frequencies(m.rope_dim, 8_000_000.0),
            1.0 / (m.qk_dim() as f32).sqrt(),
            1e-6,
        )
        .unwrap()
    }

    fn input(seq: usize, seed: u64) -> Tensor {
        Tensor::from_vec(
            values(seq * HIDDEN, seed, 1.0),
            (1, seq, HIDDEN),
            &Device::Cpu,
        )
        .unwrap()
    }

    fn flat(t: &Tensor) -> Vec<f32> {
        t.flatten_all().unwrap().to_vec1::<f32>().unwrap()
    }

    /// Attention over the expanded keys and values, as the library writes it: every cached
    /// latent through `kv_b` to a key and a value per head, the rotated slice joined to the
    /// key, a softmax over the causal prefix.
    fn expanded_reference(
        mla: &Mla,
        x: &Tensor,
        pick: &dyn Fn(usize) -> Option<Vec<u32>>,
    ) -> Vec<f32> {
        expanded_reference_over(mla, mla, x, pick)
    }

    /// [`expanded_reference`] of `mla` over the latent rows `rows_of` projects.
    fn expanded_reference_over(
        mla: &Mla,
        rows_of: &Mla,
        x: &Tensor,
        pick: &dyn Fn(usize) -> Option<Vec<u32>>,
    ) -> Vec<f32> {
        let m = &mla.meta;
        let (kv, rope, nope, v) = (m.kv_lora_rank, m.rope_dim, m.nope_dim, m.v_dim);
        let seq = x.dims()[1];
        let host = flat(x);
        let proj = |p: &QMatMul, rows: &[f32], width: usize| {
            let t = Tensor::from_vec(rows.to_vec(), (1, rows.len() / width, width), &Device::Cpu)
                .unwrap();
            flat(&p.forward(&t).unwrap())
        };
        let mut q = match &mla.w.query {
            MlaQuery::Factored { q_a, q_a_norm, q_b } => {
                let mut factor = proj(q_a, &host, HIDDEN);
                for r in factor.chunks_exact_mut(q_a_norm.len()) {
                    rms_norm_row(r, q_a_norm, mla.norm_eps);
                }
                proj(q_b, &factor, q_a_norm.len())
            }
            MlaQuery::Direct(p) => proj(p, &host, HIDDEN),
        };
        let LatentRows::Own { kv_a, kv_a_norm } = &rows_of.w.latent else {
            panic!("the rows come from a layer that projects its own");
        };
        let mut kvr = proj(kv_a, &host, HIDDEN);
        let qk = m.qk_dim();
        for (t, token) in q.chunks_exact_mut(HEADS * qk).enumerate() {
            for (h, head) in token.chunks_exact_mut(qk).enumerate() {
                rotate_pairs(&mut head[nope..], t, &mla.inv_freq);
                if let Some(s) = &mla.w.q_scale {
                    let f = s.slope[h] * ((t + 1) as f32).ln() + s.bias[h];
                    head.iter_mut().for_each(|v| *v *= f);
                }
            }
        }
        let width = kv + rope;
        for (t, row) in kvr.chunks_exact_mut(width).enumerate() {
            let (latent, key) = row.split_at_mut(kv);
            rms_norm_row(latent, kv_a_norm, rows_of.norm_eps);
            rotate_pairs(key, t, &rows_of.inv_freq);
        }
        let per_head = nope + v;
        // key[j][h] = [W_UK c_j | k_pe_j], value[j][h] = W_UV c_j
        let expand = |j: usize, h: usize| {
            let c = &kvr[j * width..j * width + kv];
            let row = |d: usize| {
                let w = &mla.w.kv_b[(h * per_head + d) * kv..(h * per_head + d + 1) * kv];
                w.iter().zip(c).map(|(a, b)| a * b).sum::<f32>()
            };
            let mut key: Vec<f32> = (0..nope).map(row).collect();
            key.extend_from_slice(&kvr[j * width + kv..(j + 1) * width]);
            let value: Vec<f32> = (0..v).map(|d| row(nope + d)).collect();
            (key, value)
        };
        let mut out = Vec::new();
        for t in 0..seq {
            for h in 0..HEADS {
                let qh = &q[(t * HEADS + h) * qk..(t * HEADS + h + 1) * qk];
                let seen: Vec<usize> = match pick(t) {
                    Some(kept) => kept.iter().map(|&j| j as usize).collect(),
                    None => (0..=t).collect(),
                };
                let kvs: Vec<_> = seen.iter().map(|&j| expand(j, h)).collect();
                let s: Vec<f32> = kvs
                    .iter()
                    .map(|(k, _)| mla.scale * k.iter().zip(qh).map(|(a, b)| a * b).sum::<f32>())
                    .collect();
                let top = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = s.iter().map(|x| (x - top).exp()).collect();
                let sum: f32 = e.iter().sum();
                for d in 0..v {
                    out.push(
                        e.iter()
                            .zip(&kvs)
                            .map(|(p, (_, val))| p / sum * val[d])
                            .sum(),
                    );
                }
            }
        }
        out
    }

    #[test]
    fn attention_in_the_latent_space_equals_attention_over_the_expanded_keys() {
        let mut mla = layer(1);
        let x = input(7, 9);
        let got = flat(&mla.forward(&x, 0).unwrap());
        let want = expanded_reference(&mla, &x, &|_| None);
        assert_eq!(got.len(), want.len());
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let top = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(worst <= 1e-5 * top.max(1.0), "worst {worst} of {top}");
    }

    #[test]
    fn decoding_token_by_token_equals_the_prompt_at_once() {
        let mut mla = layer(2);
        let x = input(6, 3);
        let whole = flat(&mla.forward(&x, 0).unwrap());
        let mut parts = Vec::new();
        for t in 0..6 {
            let row = x.narrow(1, t, 1).unwrap().contiguous().unwrap();
            parts.extend(flat(&mla.forward(&row, t).unwrap()));
        }
        assert_eq!(whole, parts);
        // A split prompt continues the cache.
        let mut split = flat(
            &mla.forward(&x.narrow(1, 0, 4).unwrap().contiguous().unwrap(), 0)
                .unwrap(),
        );
        split.extend(flat(
            &mla.forward(&x.narrow(1, 4, 2).unwrap().contiguous().unwrap(), 4)
                .unwrap(),
        ));
        assert_eq!(whole, split);
    }

    #[test]
    fn the_cache_is_one_latent_row_per_token_and_restarts_at_position_zero() {
        let mut mla = layer(3);
        let x = input(5, 4);
        mla.forward(&x, 0).unwrap();
        let state = mla.state.clone().unwrap();
        assert_eq!(state.len, 5);
        assert_eq!(state.rows.len(), 5 * (12 + 4));
        let again = flat(&mla.forward(&x, 0).unwrap());
        assert_eq!(mla.len(), 5);
        let mut fresh = layer(3);
        assert_eq!(again, flat(&fresh.forward(&x, 0).unwrap()));
        // A forward that skips ahead or goes back is refused: the cache cannot be rewound.
        assert!(mla.forward(&input(1, 5), 7).is_err());
        assert!(mla.forward(&input(1, 5), 2).is_err());
    }

    #[test]
    fn a_wrongly_sized_weight_is_refused() {
        let m = meta();
        let mut w = layer(4).w;
        w.kv_b.pop();
        assert!(Mla::new(m, HEADS, w, pair_frequencies(4, 1e4), 1.0, 1e-6).is_err());
    }

    const INDEX_HEADS: usize = 2;
    const INDEX_DIM: usize = 8;

    fn indexer(top_k: usize, seed: u64) -> Indexer {
        let w = IndexerWeights {
            wq_b: crate::inference::generic_transformer::dsa::tests::projection_of(
                values(INDEX_HEADS * INDEX_DIM * 10, seed, 0.6),
                INDEX_HEADS * INDEX_DIM,
                10,
            ),
            wk: values(INDEX_DIM * HIDDEN, seed + 1, 0.6),
            k_norm_w: values(INDEX_DIM, seed + 2, 0.4)
                .iter()
                .map(|v| 1.0 + v)
                .collect(),
            k_norm_b: values(INDEX_DIM, seed + 3, 0.4),
            proj: values(INDEX_HEADS * HIDDEN, seed + 4, 0.6),
            q_norm: None,
            q_scale: None,
        };
        Indexer::new(w, INDEX_HEADS, INDEX_DIM, top_k, HIDDEN, 10, 1e-6).unwrap()
    }

    /// A layer with an indexer of budget `top_k` over the cell.
    fn sparse_layer(top_k: usize, seed: u64, cell: &Arc<SelectionCell>) -> Mla {
        layer(seed).with_selection(Some(indexer(top_k, seed + 20)), cell.clone())
    }

    /// A budget that covers the context keeps every token: the layer attends as one without an
    /// indexer, whatever the indexer scores.
    #[test]
    fn a_budget_above_the_context_attends_densely() {
        let cell = Arc::new(SelectionCell::default());
        let mut sparse = sparse_layer(64, 5, &cell);
        let mut dense = layer(5);
        let x = input(9, 6);
        assert_eq!(
            flat(&sparse.forward(&x, 0).unwrap()),
            flat(&dense.forward(&x, 0).unwrap())
        );
        assert!(cell.get(0, 9).unwrap().rows.iter().all(Option::is_none));
        let keys = sparse.state.as_ref().unwrap().index_keys.len();
        assert_eq!(keys, 9 * INDEX_DIM, "the keys are cached all the same");
    }

    /// Under a budget below the context, a row attends to the tokens the indexer kept and to
    /// no others: the layer equals attention over exactly those expanded keys.
    #[test]
    fn a_row_attends_to_the_tokens_the_indexer_kept() {
        let cell = Arc::new(SelectionCell::default());
        let mut mla = sparse_layer(3, 7, &cell);
        let x = input(9, 8);
        let got = flat(&mla.forward(&x, 0).unwrap());
        let picked = cell.get(0, 9).unwrap();
        assert!(picked.rows[..3].iter().all(Option::is_none));
        assert!(picked.rows[3..]
            .iter()
            .all(|r| r.as_ref().unwrap().len() == 3));
        let want = expanded_reference(&mla, &x, &|t| picked.rows[t].clone());
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(worst <= 1e-5, "worst {worst}");
        let dense = expanded_reference(&mla, &x, &|_| None);
        let apart = got
            .iter()
            .zip(&dense)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(apart > 1e-3, "the selection changed nothing ({apart})");
    }

    /// The prompt in 1 pass and token by token give the same rows and the same selection:
    /// the indexer's keys continue across forwards.
    #[test]
    fn the_selection_continues_across_forwards() {
        let x = input(9, 9);
        let cell = Arc::new(SelectionCell::default());
        let mut whole = sparse_layer(3, 11, &cell);
        let all = flat(&whole.forward(&x, 0).unwrap());
        let kept = cell.get(0, 9).unwrap();
        let cell = Arc::new(SelectionCell::default());
        let mut steps = sparse_layer(3, 11, &cell);
        let mut parts = Vec::new();
        for t in 0..9 {
            let row = x.narrow(1, t, 1).unwrap().contiguous().unwrap();
            parts.extend(flat(&steps.forward(&row, t).unwrap()));
            assert_eq!(cell.get(t, 1).unwrap().rows[0], kept.rows[t], "row {t}");
        }
        assert_eq!(all, parts);
    }

    /// A layer without an indexer attends to the tokens the layer before it kept, and refuses
    /// rows that layer did not run.
    #[test]
    fn a_shared_layer_reuses_the_selection_of_the_layer_before() {
        let cell = Arc::new(SelectionCell::default());
        let mut full = sparse_layer(3, 13, &cell);
        let mut shared = layer(14).with_selection(None, cell.clone());
        let x = input(9, 15);
        assert!(
            shared.forward(&x, 0).is_err(),
            "no layer chose a selection yet"
        );
        assert_eq!(shared.len(), 0, "a refused forward changes nothing");
        full.forward(&x, 0).unwrap();
        let picked = cell.get(0, 9).unwrap();
        let got = flat(&shared.forward(&x, 0).unwrap());
        let want = expanded_reference(&shared, &x, &|t| picked.rows[t].clone());
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(worst <= 1e-5, "worst {worst}");
        assert!(shared.state.as_ref().unwrap().index_keys.is_empty());
        // Rows the first layer did not run are refused.
        assert!(shared.forward(&input(1, 16), 9).is_err());
    }

    /// A layer whose heads are projected in 1 step, with no rope slice and a position scale.
    fn direct_layer(seed: u64, nope: bool) -> Mla {
        let mut m = meta();
        m.q_lora_rank = None;
        if nope {
            m.rope_layers = Some(vec![false]);
            m = m.of_layer(0);
        }
        let w = MlaWeights {
            query: MlaQuery::Direct(projection(HEADS * m.qk_dim(), HIDDEN, seed)),
            latent: LatentRows::Own {
                kv_a: projection(m.kv_lora_rank + m.rope_dim, HIDDEN, seed + 3),
                kv_a_norm: values(12, seed + 4, 0.5).iter().map(|v| 1.0 + v).collect(),
            },
            kv_b: values(
                HEADS * (m.nope_dim + m.v_dim) * m.kv_lora_rank,
                seed + 5,
                0.4,
            ),
            q_scale: Some(
                PositionScale::new(
                    values(HEADS, seed + 6, 0.5),
                    values(HEADS, seed + 7, 0.3)
                        .iter()
                        .map(|v| 1.0 + v)
                        .collect(),
                    HEADS,
                )
                .unwrap(),
            ),
        };
        let inv_freq = pair_frequencies(m.rope_dim, 1e4);
        Mla::new(
            m.clone(),
            HEADS,
            w,
            inv_freq,
            1.0 / (m.qk_dim() as f32).sqrt(),
            1e-6,
        )
        .unwrap()
    }

    fn worst_of(got: &[f32], want: &[f32]) -> f32 {
        assert_eq!(got.len(), want.len());
        got.iter()
            .zip(want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max)
    }

    /// A query projected in 1 step and scaled by position, with or without a rope slice, attends
    /// as over the expanded keys and values.
    #[test]
    fn a_direct_query_with_a_position_scale_equals_the_expanded_attention() {
        for nope in [false, true] {
            let mut mla = direct_layer(21, nope);
            assert_eq!(mla.meta.rope_dim, if nope { 0 } else { 4 });
            assert_eq!(mla.meta.qk_dim(), 10);
            let x = input(7, 22);
            let got = flat(&mla.forward(&x, 0).unwrap());
            let want = expanded_reference(&mla, &x, &|_| None);
            let worst = worst_of(&got, &want);
            assert!(worst <= 1e-5, "nope {nope}: worst {worst}");
            assert_eq!(mla.state.as_ref().unwrap().rows.len(), 7 * mla.row_width());
            // Token by token gives the same rows.
            let mut steps = direct_layer(21, nope);
            let mut parts = Vec::new();
            for t in 0..7 {
                let row = x.narrow(1, t, 1).unwrap().contiguous().unwrap();
                parts.extend(flat(&steps.forward(&row, t).unwrap()));
            }
            assert_eq!(got, parts, "nope {nope}");
        }
    }

    /// A layer that reads the latent rows of an earlier layer attends over them with its own
    /// `kv_b`, keeps a copy of them, and refuses to run before that layer.
    #[test]
    fn a_layer_attends_over_the_latent_rows_an_earlier_layer_projected() {
        let cell = Arc::new(RowsCell::default());
        let mut source = direct_layer(31, true).with_published_rows(cell.clone());
        let mut reader = direct_layer(41, true);
        reader.w.latent = LatentRows::Shared(cell.clone());
        let x = input(6, 32);
        assert!(reader.forward(&x, 0).is_err(), "no rows held yet");
        assert_eq!(reader.len(), 0, "a refused forward changes nothing");
        let first = flat(&source.forward(&x, 0).unwrap());
        let got = flat(&reader.forward(&x, 0).unwrap());
        let want = expanded_reference_over(&reader, &source, &x, &|_| None);
        let worst = worst_of(&got, &want);
        assert!(worst <= 1e-5, "worst {worst}");
        assert_ne!(first, got, "the reader's own kv_b and query");
        assert_eq!(
            reader.state.as_ref().unwrap().rows,
            source.state.as_ref().unwrap().rows
        );
        // The next token continues both caches; a reader that skips a forward is refused.
        let row = input(1, 33);
        source.forward(&row, 6).unwrap();
        reader.forward(&row, 6).unwrap();
        assert_eq!(reader.len(), 7);
        assert!(reader.forward(&row, 7).is_err());
    }

    #[test]
    fn a_position_scale_grows_with_the_log_of_the_position() {
        let s = PositionScale::new(vec![0.5, -1.0], vec![1.0, 2.0], 2).unwrap();
        assert_eq!(s.at(0, 0), 1.0);
        assert!((s.at(1, 4) - (2.0 - 5f32.ln())).abs() < 1e-6);
        let mut row = vec![1.0, 1.0, 2.0, 2.0];
        s.apply(&mut row, 2, 0);
        assert_eq!(row, vec![1.0, 1.0, 4.0, 4.0]);
        assert!(PositionScale::new(vec![1.0], vec![1.0, 2.0], 2).is_err());
    }
}
