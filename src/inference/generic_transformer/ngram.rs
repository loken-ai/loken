//! A hashed n-gram embedding: each token gathers one row per head from one large table, the
//! row of a head chosen by hashing the token with its predecessors, and the gathered rows are
//! gated into the residual of one layer.
//!
//! The table is only ever read by row, so it stays in the mapping and a token touches
//! `heads * row_bytes` of it.

use super::config::{meta_u32, meta_u32_array, meta_u64_array};
use super::hyper::grouped_rms;
use super::{gguf_file, QMatMul, Result, Tensor};
use crate::tensor::quantized::QTensor;
use crate::tensor::{DType, Device, D};

/// The n-gram embedding's parameters, from the file's `ple.*` metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgramMeta {
    /// The layer the embedding joins the residual before.
    pub layer: usize,
    /// Longest n-gram hashed; the hashes cover lengths 2 up to this.
    pub ngram_size: usize,
    /// Hash heads of each n-gram length.
    pub heads_per_ngram: usize,
    /// Taps of the dilated convolution; its dilation is `ngram_size`.
    pub conv_kernel: usize,
    /// Token that cuts the n-gram window.
    pub eos_token: u32,
    /// Width of the row one head gathers.
    pub row_dim: usize,
    /// One odd multiplier per position of the window.
    pub multipliers: Vec<u64>,
    /// First table row of each head.
    pub head_offsets: Vec<u64>,
    /// Rows of each head's range.
    pub head_vocab: Vec<u64>,
}

impl NgramMeta {
    /// Heads in all: `ngram_size - 1` lengths of `heads_per_ngram` each.
    pub fn heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    /// The metadata of `arch`; `None` when the file declares no n-gram layer or the arrays are
    /// shorter than the heads and window need.
    pub fn from_gguf(content: &gguf_file::Content, arch: &str) -> Option<Self> {
        let layers = meta_u32_array(content, arch, "ple.layers")?;
        let &[layer] = layers.as_slice() else {
            return None;
        };
        let m = Self {
            layer: layer as usize,
            ngram_size: meta_u32(content, arch, "ple.ngram_size")? as usize,
            heads_per_ngram: meta_u32(content, arch, "ple.heads_per_ngram")? as usize,
            conv_kernel: meta_u32(content, arch, "ple.conv_kernel")? as usize,
            eos_token: meta_u32(content, arch, "ple.eos_token_id")?,
            row_dim: meta_u32(content, arch, "embedding_length_per_layer_input")? as usize,
            multipliers: meta_u64_array(content, arch, "ple.layer_multipliers")?,
            head_offsets: meta_u64_array(content, arch, "ple.head_offsets")?,
            head_vocab: meta_u64_array(content, arch, "ple.head_vocab_sizes")?,
        };
        let ok = m.ngram_size >= 2
            && m.heads_per_ngram > 0
            && m.conv_kernel > 0
            && m.row_dim > 0
            && m.multipliers.len() >= m.ngram_size
            && m.head_offsets.len() >= m.heads()
            && m.head_vocab.len() >= m.heads()
            && m.head_vocab[..m.heads()].iter().all(|&v| v > 0);
        ok.then_some(m)
    }

    /// Rows the heads' ranges cover: the least the table must hold.
    pub fn rows(&self) -> u64 {
        (0..self.heads())
            .map(|h| self.head_offsets[h] + self.head_vocab[h])
            .max()
            .unwrap_or(0)
    }
}

pub mod engram;
pub mod engram_hash;
pub mod token_map;

/// The kind of n-gram layer a file declares.
#[derive(Debug, Clone, PartialEq)]
pub enum NgramKind {
    /// 1 layer of hashed rows with a dilated convolution, the window cut at end of sequence.
    Ple(NgramMeta),
    /// Several layers of hashed rows over compressed ids, the start padded, no convolution.
    Engram(engram::EngramMeta),
}

impl NgramKind {
    /// The kind of `arch`, `None` when the file declares no n-gram layer of either kind.
    pub fn from_gguf(content: &gguf_file::Content, arch: &str) -> Option<Self> {
        NgramMeta::from_gguf(content, arch)
            .map(Self::Ple)
            .or_else(|| engram::EngramMeta::from_gguf(content, arch).map(Self::Engram))
    }
}

/// The per-layer table of a file that declares one, which is read by row from the mapping.
fn paged_name(content: &gguf_file::Content, arch: &str) -> Option<&'static str> {
    NgramMeta::from_gguf(content, arch).map(|_| "per_layer_token_embd.weight")
}

/// Whether tensor `name` is read by row from the mapping whatever the placement: the per-layer
/// table `paged`, or the table of an engram layer with its scales.
fn is_demand_paged(name: &str, paged: Option<&str>) -> bool {
    if Some(name) == paged {
        return true;
    }
    let tail = name
        .strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
        .map_or("", |(_, tail)| tail);
    tail == "engram_embd" || tail.starts_with("engram_embd.")
}

/// Bytes of the file the load does not place: the n-gram and engram tables, read by row from the
/// mapping whatever the placement, so only the pages their tokens touch ever count. Zero for a
/// file without one.
pub fn demand_paged_bytes(content: &gguf_file::Content, arch: &str) -> u64 {
    let paged = paged_name(content, arch);
    content
        .tensor_infos
        .iter()
        .filter(|(name, _)| is_demand_paged(name, paged))
        .map(|(_, t)| t.size_in_bytes() as u64)
        .sum()
}

/// Size of the largest tensor the load places on a card: the tensors that are placed, so not
/// the n-gram and engram tables, which stay in the mapping. This is what a load stages one
/// tensor at a time.
pub fn largest_placed_tensor(content: &gguf_file::Content, arch: &str) -> u64 {
    let paged = paged_name(content, arch);
    content
        .tensor_infos
        .iter()
        .filter(|(name, _)| !is_demand_paged(name, paged))
        .map(|(_, t)| t.size_in_bytes() as u64)
        .max()
        .unwrap_or(0)
}

/// The last tokens of the sequence, which the hash of the next token reaches back to.
#[derive(Debug, Clone)]
pub struct NgramHistory {
    /// Oldest first; `ngram_size - 1` tokens, the end-of-sequence token where the sequence
    /// has not reached.
    prev: Vec<u32>,
    /// Tokens the history has seen: the position the next forward must start at.
    pub seen: usize,
}

impl NgramHistory {
    pub fn new(meta: &NgramMeta) -> Self {
        Self {
            prev: vec![meta.eos_token; meta.ngram_size - 1],
            seen: 0,
        }
    }

    /// The table rows of `tokens`, `heads` per token, advancing the history past them.
    ///
    /// A token hashes with its predecessors; an end-of-sequence token among them cuts the
    /// window, everything at or before it reading as the end-of-sequence token, but the
    /// token's own end-of-sequence does not cut its own context.
    pub fn rows(&mut self, meta: &NgramMeta, tokens: &[u32]) -> Vec<u32> {
        let heads = meta.heads();
        let back = meta.ngram_size - 1;
        let mut out = Vec::with_capacity(tokens.len() * heads);
        let mut window: Vec<u32> = self.prev.clone();
        window.extend_from_slice(tokens);
        for i in 0..tokens.len() {
            let at = back + i;
            let mut ctx = vec![window[at]];
            let mut cut = false;
            for s in 1..=back {
                let t = window[at - s];
                cut = cut || t == meta.eos_token;
                ctx.push(if cut { meta.eos_token } else { t });
            }
            for n in 2..=meta.ngram_size {
                let mut mixed = u64::from(ctx[0]).wrapping_mul(meta.multipliers[0]);
                for (j, t) in ctx.iter().enumerate().take(n).skip(1) {
                    mixed ^= u64::from(*t).wrapping_mul(meta.multipliers[j]);
                }
                for g in 0..meta.heads_per_ngram {
                    let h = (n - 2) * meta.heads_per_ngram + g;
                    out.push((mixed % meta.head_vocab[h] + meta.head_offsets[h]) as u32);
                }
            }
        }
        let keep = window.len() - back;
        self.prev = window[keep..].to_vec();
        self.seen += tokens.len();
        out
    }

    pub fn reset(&mut self, meta: &NgramMeta) {
        *self = Self::new(meta);
    }
}

/// The table of rows, read in place from the file's mapping.
pub struct NgramTable {
    table: QTensor,
    row_dim: usize,
    row_bytes: usize,
    dtype: crate::tensor::quantized::GgmlDType,
}

impl NgramTable {
    /// `table` has shape `[rows, row_dim]` (the file's `[row_dim, rows]` reversed) and holds
    /// at least `meta.rows()` rows.
    pub fn new(table: QTensor, meta: &NgramMeta) -> Result<Self> {
        let dims = table.shape().dims().to_vec();
        if dims.len() != 2 || dims[1] != meta.row_dim || (dims[0] as u64) < meta.rows() {
            return Err(crate::tensor::Error::msg(format!(
                "n-gram table {dims:?} does not hold {} rows of {}",
                meta.rows(),
                meta.row_dim
            )));
        }
        let dtype = table.dtype();
        let row_bytes = meta.row_dim / dtype.block_size() * dtype.type_size();
        if !meta.row_dim.is_multiple_of(dtype.block_size()) {
            return Err(crate::tensor::Error::msg(
                "n-gram row is not a whole number of blocks",
            ));
        }
        Ok(Self {
            table,
            row_dim: meta.row_dim,
            row_bytes,
            dtype,
        })
    }

    /// Bytes of one row as stored.
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// The rows `rows`, dequantised and concatenated: `[rows.len() * row_dim]`.
    pub fn gather(&self, rows: &[u32]) -> Result<Vec<f32>> {
        let data = self.table.data()?;
        // Every row is asked for before the first is read, so the reads of a token's rows, which
        // lie far apart in the file, are in flight together.
        #[cfg(unix)]
        for r in rows {
            let at = *r as usize * self.row_bytes;
            if let Some(bytes) = data.get(at..at + self.row_bytes) {
                crate::tensor::mapped::advise_bytes(bytes, libc::MADV_WILLNEED, false);
            }
        }
        let mut out = vec![0f32; rows.len() * self.row_dim];
        for (r, y) in rows.iter().zip(out.chunks_exact_mut(self.row_dim)) {
            let at = *r as usize * self.row_bytes;
            let bytes = data.get(at..at + self.row_bytes).ok_or_else(|| {
                crate::tensor::Error::msg(format!("n-gram row {r} is outside the table"))
            })?;
            crate::tensor::quant_cpu::to_float_bytes(self.dtype, bytes, y)?;
        }
        Ok(out)
    }
}

/// The layer that adds the gated n-gram features to every stream of the residual.
pub struct PleBlock {
    key: QMatMul,
    value: QMatMul,
    norm_key: Tensor,
    norm_query: Tensor,
    norm_conv: Tensor,
    /// `[channels, taps]` F32.
    conv_w: Tensor,
    taps: usize,
    dilation: usize,
    streams: usize,
    dim: usize,
    eps: f64,
    /// The last `(taps - 1) * dilation` normalised rows, `[history, channels]` F32.
    state: Option<Tensor>,
    /// Times the rows' buffer was made anew or dropped: a step recorded against it is stale
    /// once this moves.
    moves: u64,
    /// The tokens the hashes of the next forward reach back to.
    pub history: NgramHistory,
    meta: NgramMeta,
}

/// A block's carried state: the convolution's rows and the token history.
#[derive(Clone)]
pub struct PleState {
    conv: Option<Tensor>,
    history: NgramHistory,
}

impl PleState {
    /// Device memory the rows hold.
    pub fn device_bytes(&self) -> u64 {
        self.conv
            .as_ref()
            .filter(|t| t.device().is_cuda())
            .map_or(0, |t| (t.elem_count() * t.dtype().size_in_bytes()) as u64)
    }

    /// The state with its rows on `device`.
    pub fn on_device(&self, device: &Device) -> Result<PleState> {
        Ok(PleState {
            conv: self
                .conv
                .as_ref()
                .map(|t| super::mixer::tensor_on(t, device))
                .transpose()?,
            history: self.history.clone(),
        })
    }

    /// The carried rows and the token history, copied.
    pub(crate) fn parts(&self) -> (Option<Tensor>, Vec<u32>, usize) {
        (
            self.conv.clone(),
            self.history.prev.clone(),
            self.history.seen,
        )
    }

    /// The state built from its parts.
    pub(crate) fn from_parts(conv: Option<Tensor>, prev: Vec<u32>, seen: usize) -> Self {
        Self {
            conv,
            history: NgramHistory { prev, seen },
        }
    }
}

impl PleBlock {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        key: QMatMul,
        value: QMatMul,
        norm_key: Tensor,
        norm_query: Tensor,
        norm_conv: Tensor,
        conv_w: Tensor,
        meta: &NgramMeta,
        streams: usize,
        dim: usize,
        eps: f64,
        device: &Device,
    ) -> Result<Self> {
        let flat = |t: Tensor| -> Result<Tensor> {
            t.to_dtype(DType::F32)?.flatten_all()?.to_device(device)
        };
        let conv_w = conv_w
            .to_dtype(DType::F32)?
            .contiguous()?
            .to_device(device)?;
        if conv_w.dims() != [streams * dim, meta.conv_kernel] {
            return Err(crate::tensor::Error::msg(format!(
                "n-gram convolution {:?} does not match {streams} x {dim} channels of {} taps",
                conv_w.dims(),
                meta.conv_kernel
            )));
        }
        Ok(Self {
            key,
            value,
            norm_key: flat(norm_key)?,
            norm_query: flat(norm_query)?,
            norm_conv: flat(norm_conv)?,
            conv_w,
            taps: meta.conv_kernel,
            dilation: meta.ngram_size,
            streams,
            dim,
            eps,
            state: None,
            moves: 0,
            history: NgramHistory::new(meta),
            meta: meta.clone(),
        })
    }

    /// Forget the sequence: the convolution's rows are zeroed where they lie, so a recorded
    /// step keeps reading them, and the token history starts again.
    pub fn reset(&mut self) {
        let zeroed = self
            .state
            .as_ref()
            .is_none_or(|t| t.zeros_like().and_then(|z| t.slice_set(&z, 0, 0)).is_ok());
        if !zeroed {
            self.state = None;
            self.moves += 1;
        }
        self.history.reset(&self.meta);
    }

    /// Times the rows' buffer was made anew or dropped.
    pub fn buffer_moves(&self) -> u64 {
        self.moves
    }

    /// The carried state, copied.
    pub fn snapshot(&self) -> Result<PleState> {
        Ok(PleState {
            conv: self
                .state
                .as_ref()
                .map(|t| t.affine(1.0, 0.0))
                .transpose()?,
            history: self.history.clone(),
        })
    }

    /// Make `state` the carried state; the copy stays reusable. The rows are written where the
    /// carried ones lie when they have the shape, so a recorded step keeps reading them.
    pub fn restore(&mut self, state: &PleState) -> Result<()> {
        self.state = match (self.state.take(), state.conv.as_ref()) {
            (Some(held), Some(saved)) if held.dims() == saved.dims() => {
                held.slice_set(saved, 0, 0)?;
                Some(held)
            }
            (_, Some(saved)) => {
                self.moves += 1;
                Some(saved.force_contiguous()?)
            }
            (held, None) => {
                if held.is_some() {
                    self.moves += 1;
                }
                None
            }
        };
        self.history = state.history.clone();
        Ok(())
    }

    /// The convolution's rows as they stand.
    #[cfg(test)]
    pub(super) fn carried(&self) -> Option<&Tensor> {
        self.state.as_ref()
    }

    /// A buffer of the shape of the carried rows on `device`, zeroed, for
    /// [`Self::save_rows_into`] to fill.
    pub fn rows_buffer(&self, device: &Device) -> Result<Tensor> {
        // MEMORY: bounded by the convolution's history: `(taps - 1) * dilation` rows.
        let hist = (self.taps - 1) * self.dilation;
        Tensor::zeros_on((hist, self.streams * self.dim), DType::F32, device)
    }

    /// Copy the carried rows into `dst`, where they lie: a recorded step takes them.
    pub fn save_rows_into(&self, dst: &Tensor) -> Result<()> {
        match self.state.as_ref() {
            Some(held) => dst.slice_set(held, 0, 0),
            None => dst.slice_set(&dst.zeros_like()?, 0, 0),
        }
    }

    /// The carried rows as they stand, when the sequence has made them.
    pub fn state_rows(&self) -> Option<&Tensor> {
        self.state.as_ref()
    }

    /// Make the rows in `src` the carried rows, written where the carried ones lie.
    pub fn restore_rows_from(&mut self, src: &Tensor) -> Result<()> {
        match self.state.as_ref() {
            Some(held) if held.dims() == src.dims() => held.slice_set(src, 0, 0),
            _ => {
                self.state = Some(src.force_contiguous()?);
                self.moves += 1;
                Ok(())
            }
        }
    }

    /// The convolution's rows exist on `device`, empty if the sequence has not made them: a
    /// recorded step reads and writes them where they lie.
    pub fn ensure_state(&mut self, device: &Device) -> Result<()> {
        if self.state.is_none() {
            let wide = self.streams * self.dim;
            // MEMORY: bounded by the convolution's history: `(taps - 1) * dilation` rows.
            let hist = (self.taps - 1) * self.dilation;
            self.state = Some(Tensor::zeros_on((hist, wide), DType::F32, device)?);
            self.moves += 1;
        }
        Ok(())
    }

    /// The features for the rows of `r` `[1, seq, streams * dim]`, from the gathered
    /// embeddings `emb` `[1, seq, heads * row_dim]`; the caller adds them to `r`. The
    /// convolution carries its history across calls and starts empty at position 0.
    pub fn forward(&mut self, r: &Tensor, emb: &Tensor, index_pos: usize) -> Result<Tensor> {
        let (b, seq, wide) = r.dims3()?;
        let (s, d) = (self.streams, self.dim);
        // The gathered rows, the key and the query live until the gate's dot product only.
        let (value, dot) = {
            let emb = emb.to_device(&r.device())?.to_dtype(DType::F32)?;
            let key = grouped_rms(&self.key.forward(&emb)?, &self.norm_key, s, d, self.eps)?;
            let value = self.value.forward(&emb)?.reshape((b, seq, 1, d))?;
            let query = grouped_rms(r, &self.norm_query, s, d, self.eps)?;
            let dot =
                (key.reshape((b, seq, s, d))? * query.reshape((b, seq, s, d))?)?.sum(D::Minus1)?;
            (value, dot)
        };
        let dot = (dot / (d as f64).sqrt())?.unsqueeze(3)?;
        // sign(x) * sqrt(max(|x|, tiny)), then the sigmoid
        let abs = dot.abs()?;
        // max(|x|, tiny) as relu(|x| - tiny) + tiny, and sign(x) as x / |x| (zero at zero)
        let mag = ((abs.clone() - 1e-6)?.relu()? + 1e-6)?.sqrt()?;
        let sign = dot.broadcast_div(&(abs + 1e-30)?)?;
        let gate = crate::tensor::ops::sigmoid(&(sign * mag)?)?;
        // The gate times the value in two places: the convolution reads the normalised product,
        // the caller adds the raw one. Each product is a temporary at the point it is read, so
        // no gated tensor is alive while the convolution runs.
        let normed = grouped_rms(
            &(gate.broadcast_mul(&value)?.reshape((b, seq, wide))?),
            &self.norm_conv,
            s,
            d,
            self.eps,
        )?
        .reshape((seq, wide))?;
        let hist = (self.taps - 1) * self.dilation;
        // MEMORY: bounded by the convolution's history and 1 forward's rows.
        let past = match (index_pos, self.state.as_ref()) {
            (p, Some(st)) if p > 0 => st.clone(),
            _ => Tensor::zeros_on((hist, wide), DType::F32, &r.device())?,
        };
        // The carried rows and the new ones in one buffer; every tap reads a window of it.
        let padded = Tensor::cat(&[&past, &normed], 0)?;
        drop((past, normed));
        // One accumulator, seeded by the first tap's window and added into by each later tap:
        // the taps keep one running sum, in tap order, so each position's sum is the same
        // additions in the same order as before.
        let first = self.conv_w.narrow(1, 0, 1)?.reshape((1, wide))?;
        let mut acc = padded.narrow(0, 0, seq)?.broadcast_mul(&first)?;
        // A later tap's window starts k * dilation into the buffer; its product is read once,
        // at the row, and the accumulator is the only sum that stays alive.
        for k in 1..self.taps {
            let w = self.conv_w.narrow(1, k, 1)?.reshape((1, wide))?;
            let term = padded
                .narrow(0, k * self.dilation, seq)?
                .broadcast_mul(&w)?;
            acc = (acc + term)?;
        }
        // The convolution's own rows are the accumulator's, passed through the activation.
        let conv = crate::tensor::ops::silu(&acc)?.reshape((b, seq, wide))?;
        // The rows the next call carries are the window's last `hist`, written where the old
        // ones lie so a recorded step still reads them; the copy is made only when the buffer
        // has to be owned anew.
        let fresh = padded.narrow(0, seq, hist)?;
        match self.state.as_ref() {
            Some(held)
                if held.dims() == fresh.dims() && held.device().same_device(&fresh.device()) =>
            {
                held.slice_set(&fresh, 0, 0)?
            }
            _ => {
                self.state = Some(fresh.force_contiguous()?);
                self.moves += 1;
            }
        }
        // The features the caller adds: the gate times the value, made here so it is not
        // alive while the convolution runs.
        (gate.broadcast_mul(&value)?.reshape((b, seq, wide))?) + conv
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::quantized::gguf_file::{Content, Value, VersionedMagic};
    use std::collections::HashMap;

    fn content(heads: usize) -> Content {
        let mut md = HashMap::new();
        let mut put = |k: &str, v: Value| {
            md.insert(format!("a.{k}"), v);
        };
        put("ple.layers", Value::Array(vec![Value::U32(1)]));
        put("ple.ngram_size", Value::U32(3));
        put("ple.heads_per_ngram", Value::U32(2));
        put("ple.conv_kernel", Value::U32(4));
        put("ple.eos_token_id", Value::U32(7));
        put("embedding_length_per_layer_input", Value::U32(8));
        let arr = |v: Vec<u64>| Value::Array(v.into_iter().map(Value::U64).collect());
        put("ple.layer_multipliers", arr(vec![3, 5, 7]));
        put(
            "ple.head_offsets",
            arr((0..heads as u64).map(|h| h * 100).collect()),
        );
        put("ple.head_vocab_sizes", arr(vec![101; heads]));
        Content {
            magic: VersionedMagic::GgufV3,
            metadata: md,
            tensor_infos: HashMap::new(),
            tensor_data_offset: 0,
            mmap_owner: None,
        }
    }

    fn small_meta() -> NgramMeta {
        let mut m = NgramMeta::from_gguf(&content(4), "a").unwrap();
        m.head_vocab = vec![101, 103, 107, 109];
        m.head_offsets = vec![0, 200, 400, 600];
        m
    }

    /// The table is read by row from the mapping, so a load stages the largest tensor that is
    /// placed, however large the table.
    #[test]
    fn the_table_is_not_the_tensor_a_load_stages() {
        use crate::tensor::quantized::GgmlDType;
        use crate::tensor::Shape;
        let mut c = content(4);
        let info = |rows: usize| gguf_file::TensorInfo {
            ggml_dtype: GgmlDType::F32,
            shape: Shape::from((rows, 64)),
            offset: 0,
        };
        c.tensor_infos
            .insert("blk.0.ffn_down.weight".into(), info(10));
        c.tensor_infos
            .insert("per_layer_token_embd.weight".into(), info(100_000));
        assert_eq!(largest_placed_tensor(&c, "a"), 10 * 64 * 4);
        assert_eq!(demand_paged_bytes(&c, "a"), 100_000 * 64 * 4);
        // Without the table's metadata the tensor is an ordinary one.
        let mut plain = content(4);
        plain.metadata.retain(|k, _| !k.contains(".ple."));
        plain.tensor_infos = c.tensor_infos.clone();
        assert_eq!(largest_placed_tensor(&plain, "a"), 100_000 * 64 * 4);
    }

    /// An engram layer's table and its scales are read by row from the mapping, so a load stages
    /// neither of them and the plan does not place them.
    #[test]
    fn an_engram_table_is_not_the_tensor_a_load_stages() {
        use crate::tensor::quantized::GgmlDType;
        use crate::tensor::Shape;
        let mut c = content(4);
        c.metadata.retain(|k, _| !k.contains(".ple."));
        let info = |dtype: GgmlDType, rows: usize| gguf_file::TensorInfo {
            ggml_dtype: dtype,
            shape: Shape::from((rows, 256)),
            offset: 0,
        };
        c.tensor_infos
            .insert("blk.0.attn_q_a".into(), info(GgmlDType::F32, 10));
        c.tensor_infos
            .insert("blk.1.engram_embd".into(), info(GgmlDType::F32, 1_000_000));
        c.tensor_infos.insert(
            "blk.1.engram_embd.scale".into(),
            info(GgmlDType::F32, 2_000_000),
        );
        c.tensor_infos.insert(
            "blk.14.engram_embd.weight".into(),
            info(GgmlDType::F32, 3_000_000),
        );
        assert_eq!(largest_placed_tensor(&c, "a"), 10 * 256 * 4);
        assert_eq!(demand_paged_bytes(&c, "a"), 6_000_000 * 256 * 4);
    }

    #[test]
    fn a_row_is_the_hash_of_the_token_and_its_predecessors() {
        let m = small_meta();
        let mut h = NgramHistory::new(&m);
        let rows = h.rows(&m, &[10, 20]);
        // second token: bigram (20*3 ^ 10*5), trigram (20*3 ^ 10*5 ^ eos*7)
        let bi = (20u64 * 3) ^ (10 * 5);
        let tri = bi ^ (7u64 * 7);
        assert_eq!(rows[4], (bi % 101) as u32);
        assert_eq!(rows[5], (bi % 103 + 200) as u32);
        assert_eq!(rows[6], (tri % 107 + 400) as u32);
        assert_eq!(rows[7], (tri % 109 + 600) as u32);
        assert_eq!(h.seen, 2);
    }

    #[test]
    fn the_history_carries_across_calls_and_an_eos_cuts_the_window() {
        let m = small_meta();
        let mut whole = NgramHistory::new(&m);
        let all = whole.rows(&m, &[5, 6, 7, 7, 9]);
        let mut split = NgramHistory::new(&m);
        let mut parts = split.rows(&m, &[5, 6]);
        parts.extend(split.rows(&m, &[7, 7, 9]));
        assert_eq!(all, parts);
        // after an end-of-sequence token the next one hashes as if the sequence began there
        let mut cut = NgramHistory::new(&m);
        let rows = cut.rows(&m, &[1, 2, 7, 4]);
        let mut fresh = NgramHistory::new(&m);
        let fresh_rows = fresh.rows(&m, &[7, 4]);
        assert_eq!(&rows[3 * 4..], &fresh_rows[4..]);
    }

    #[test]
    fn the_heads_and_rows_follow_the_arrays() {
        let m = NgramMeta::from_gguf(&content(4), "a").unwrap();
        assert_eq!((m.layer, m.heads(), m.rows()), (1, 4, 401));
    }

    #[test]
    fn arrays_shorter_than_the_heads_are_refused() {
        assert_eq!(NgramMeta::from_gguf(&content(3), "a"), None);
    }

    /// A file with the convolution's keys is of the single-layer kind.
    /// The same hash keys with a token map and a pad, and no convolution, are of the engram kind.
    #[test]
    fn the_kind_follows_the_metadata() {
        assert!(matches!(
            NgramKind::from_gguf(&content(4), "a"),
            Some(NgramKind::Ple(_))
        ));
        let mut c = content(4);
        c.metadata.remove("a.ple.conv_kernel");
        c.metadata.remove("a.ple.eos_token_id");
        assert_eq!(NgramKind::from_gguf(&c, "a"), None);
        c.metadata.insert(
            "a.engram.token_map".into(),
            Value::Array((0..10u64).map(Value::U64).collect()),
        );
        c.metadata
            .insert("a.engram.pad_token_id".into(), Value::U32(7));
        let Some(NgramKind::Engram(m)) = NgramKind::from_gguf(&c, "a") else {
            panic!("an engram layout");
        };
        assert_eq!(m.layer_ids, vec![1usize]);
        assert_eq!((m.n_cols(), m.pad_id), (4usize, 7u32));
    }

    /// `n` values of one seed: the same run every time, so two blocks read the same weights.
    fn row_of(n: usize, salt: usize) -> Vec<f32> {
        let mut s = salt as u64;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 2.0
            })
            .collect()
    }

    /// A block of `meta`'s shape, its weights from one seeded run.
    fn block(meta: &NgramMeta, streams: usize, dim: usize) -> PleBlock {
        use crate::tensor::quantized::GgmlDType;
        let (wide, inp) = (streams * dim, meta.heads() * meta.row_dim);
        let projection = |out: usize, salt: usize| -> QMatMul {
            let w = Tensor::from_vec(row_of(out * inp, salt), (out, inp), &Device::Cpu).unwrap();
            QMatMul::from_qtensor(QTensor::quantize_onto(&w, GgmlDType::F32, &Device::Cpu).unwrap())
                .unwrap()
        };
        // The norms are flattened by the block, so any layout of the channel weights reads.
        let norm = |salt: usize| -> Tensor {
            Tensor::from_vec(row_of(wide, salt), (1, wide), &Device::Cpu).unwrap()
        };
        let conv_w = Tensor::from_vec(
            row_of(wide * meta.conv_kernel, 23),
            (wide, meta.conv_kernel),
            &Device::Cpu,
        )
        .unwrap();
        // The key reads every channel of a stream, the value one value per stream slot.
        PleBlock::new(
            projection(wide, 1),
            projection(dim, 2),
            norm(3),
            norm(4),
            norm(5),
            conv_w,
            meta,
            streams,
            dim,
            1e-6,
            &Device::Cpu,
        )
        .unwrap()
    }

    /// The body of `PleBlock::forward` as it stood before the temporaries were reworked,
    /// kept so the two bodies can be read against each other.
    fn forward_before(
        block: &mut PleBlock,
        r: &Tensor,
        emb: &Tensor,
        index_pos: usize,
    ) -> Result<Tensor> {
        let (b, seq, wide) = r.dims3()?;
        let (s, d) = (block.streams, block.dim);
        let emb = emb.to_device(&r.device())?.to_dtype(DType::F32)?;
        let key = grouped_rms(&block.key.forward(&emb)?, &block.norm_key, s, d, block.eps)?;
        let value = block.value.forward(&emb)?.reshape((b, seq, 1, d))?;
        let query = grouped_rms(r, &block.norm_query, s, d, block.eps)?;
        let dot =
            (key.reshape((b, seq, s, d))? * query.reshape((b, seq, s, d))?)?.sum(D::Minus1)?;
        let dot = (dot / (d as f64).sqrt())?.unsqueeze(3)?;
        // sign(x) * sqrt(max(|x|, tiny)), then the sigmoid
        let abs = dot.abs()?;
        // max(|x|, tiny) as relu(|x| - tiny) + tiny, and sign(x) as x / |x| (zero at zero)
        let mag = ((abs.clone() - 1e-6)?.relu()? + 1e-6)?.sqrt()?;
        let sign = dot.broadcast_div(&(abs + 1e-30)?)?;
        let gate = crate::tensor::ops::sigmoid(&(sign * mag)?)?;
        let gated = gate.broadcast_mul(&value)?.reshape((b, seq, wide))?;
        let normed =
            grouped_rms(&gated, &block.norm_conv, s, d, block.eps)?.reshape((seq, wide))?;
        let hist = (block.taps - 1) * block.dilation;
        let past = match (index_pos, block.state.as_ref()) {
            (p, Some(st)) if p > 0 => st.clone(),
            _ => Tensor::zeros_on((hist, wide), DType::F32, &r.device())?,
        };
        let padded = Tensor::cat(&[&past, &normed], 0)?;
        let mut acc: Option<Tensor> = None;
        for k in 0..block.taps {
            let rows = padded.narrow(0, k * block.dilation, seq)?;
            let w = block.conv_w.narrow(1, k, 1)?.reshape((1, wide))?;
            let term = rows.broadcast_mul(&w)?;
            acc = Some(match acc {
                Some(a) => (a + term)?,
                None => term,
            });
        }
        // The new rows go where the old ones lie: a recorded step keeps reading that address.
        let fresh = padded.narrow(0, seq, hist)?.force_contiguous()?;
        match block.state.as_ref() {
            Some(held)
                if held.dims() == fresh.dims() && held.device().same_device(&fresh.device()) =>
            {
                held.slice_set(&fresh, 0, 0)?
            }
            _ => {
                block.state = Some(fresh);
                block.moves += 1;
            }
        }
        let conv = crate::tensor::ops::silu(&acc.expect("a convolution has taps"))?
            .reshape((b, seq, wide))?;
        gated + conv
    }

    /// The values of a tensor as their bits: two tensors that agree bit for bit agree, and a
    /// NaN or a signed zero does not pass as equal to another.
    fn bits(t: &Tensor) -> Vec<u32> {
        t.to_vec_f32().iter().map(|v| v.to_bits()).collect()
    }

    /// The reworked body and the one before give the same bits, and leave the same rows
    /// behind, for several sequence lengths and positions and a carried state.
    #[test]
    fn the_reworked_forward_keeps_the_bits_and_the_rows() {
        let meta = small_meta();
        let (s, d) = (2, 3);
        let (wide, inp) = (s * d, meta.heads() * meta.row_dim);
        let hist = (meta.conv_kernel - 1) * meta.ngram_size;
        for seq in [hist + 1, hist + 3] {
            for pos in [0, 2] {
                let r =
                    Tensor::from_vec(row_of(seq * wide, 11), (1, seq, wide), &Device::Cpu).unwrap();
                let emb =
                    Tensor::from_vec(row_of(seq * inp, 13), (1, seq, inp), &Device::Cpu).unwrap();
                // Both bodies start from the same carried rows.
                let rows =
                    Tensor::from_vec(row_of(hist * wide, 17), (hist, wide), &Device::Cpu).unwrap();
                let mut after = block(&meta, s, d);
                let mut before = block(&meta, s, d);
                after.restore_rows_from(&rows).unwrap();
                before.restore_rows_from(&rows).unwrap();
                let got = after.forward(&r, &emb, pos).unwrap();
                let want = forward_before(&mut before, &r, &emb, pos).unwrap();
                // The bits, so a NaN or a signed zero cannot pass as equal to another.
                assert_eq!(bits(&got), bits(&want));
                // The rows the next call reads.
                let (held, kept) = (after.carried(), before.carried());
                assert_eq!(held.is_none(), kept.is_none());
                assert_eq!(held.map(bits), kept.map(bits));
            }
        }
    }
}
