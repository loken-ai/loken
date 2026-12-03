//! A draft verify of a few rows run as the kernels of the recorded decode step, so that a graph
//! can record it: one graph per window size, replayed with the rows' embeddings, positions and
//! tables refreshed before each replay, and the layers returned to the rows that were kept once
//! the engine has read the logits.
//!
//! What a replay reads lives in buffers of its own: the rows' embeddings, each card's row
//! positions, each layer's rotation tables, the n-gram rows, and what a layer keeps of its state
//! before the rows (its recurrent state, the inputs of its recurrence, its convolution's rows,
//! its token mixer's input), so that it can take in the kept rows again from there. The logits
//! of each window size land in a buffer of their own.
//!
//! A wide residual's layers carry the rows through their own recorded forward; a plain
//! residual's layers run the recorded step's forward over the rows, their attention taking the
//! rows' positions from the Q8 cache's device position and their rotation from the verify's
//! tables, so that a window runs the recorded step's kernels over its rows.

use super::*;
use crate::inference::engine::decode_step::VERIFY_ROWS;
use std::collections::HashMap;

/// What a verify says when its rows outgrow the cache the recorded step reads.
pub const VERIFY_OUTGREW: &str = "the rows outgrow the cache a recorded step reads";

/// What a layer keeps of its state before the rows of a verify, in buffers a replay writes
/// again.
pub(super) struct VerifyKeep {
    /// The recurrent mixer's state, in buffers of the state's shape.
    mixer: Option<mixer::MixerState>,
    /// The n-gram convolution's rows.
    ngram: Option<Tensor>,
    /// The residual the layer took, `[1, rows, wide]`, for the n-gram block to read again.
    input: Option<Tensor>,
    /// The token mixer's input, `[1, rows, hidden]`, for a recurrent mixer that keeps no
    /// inputs of its recurrence, to run again over the kept rows.
    mixed: Option<Tensor>,
    /// Whether the mixer keeps the inputs its recurrence takes from the window's rows, and
    /// returns to the kept rows by running the recurrence again over them.
    replays: bool,
    /// Whether the buffers hold the state before the verify in flight: a layer the verify
    /// never reached keeps nothing to return to.
    saved: bool,
}

/// The rows a verify carries, from where, and the n-gram history before them.
pub(crate) struct VerifyWindow {
    pub(super) base: usize,
    pub(super) rows: usize,
    ids: Vec<u32>,
    ngram: Option<ngram::NgramHistory>,
}

use crate::inference::engine::decode_step::RECURRENT_WINDOW_ROWS;

/// The buffers of a recorded verify that belong to the model.
#[derive(Default)]
pub(crate) struct VerifyBuffers {
    /// The rows' embeddings, `[1, VERIFY_ROWS, wide]`.
    hidden: Option<Tensor>,
    /// The last layer's rows, `[1, VERIFY_ROWS, wide]`: what the draft head reads.
    out: Option<Tensor>,
    /// The logits of each window size, `[1, rows, vocab]`.
    logits: HashMap<usize, Tensor>,
    /// The rows' positions on each card, `[VERIFY_ROWS]` i32.
    pos_by_card: HashMap<usize, Tensor>,
    /// The rows' hops between consecutive cards, one per boundary.
    #[cfg(feature = "gpu")]
    hops: Vec<super::graph::GraphHop>,
    /// The verify in flight, from its preparation to its settlement.
    pub(super) window: Option<VerifyWindow>,
    /// Microseconds the preparation's phases took (the layers' positions and rope, the
    /// n-gram rows, the embeddings, the hops), and the windows they count.
    prep_us: [u64; 4],
    prep_n: u32,
}

/// Windows between two reports of the preparation's phases.
const PREPARE_REPORT_EVERY: u32 = 64;

/// One op of a recorded verify: the layers of a card's segment, or the rows' hop from a
/// card to the next.
#[derive(Clone, Copy)]
enum VerifyOp {
    Run(usize),
    Hop(usize),
}

#[cfg(feature = "gpu")]
impl GenericTransformerLayer {
    /// The buffers this layer keeps its state in before the rows of a verify, made once.
    pub(super) fn verify_keep_ready(&mut self, dev: &Device) -> Result<()> {
        if self.verify_keep.is_some() {
            return Ok(());
        }
        let hc = self
            .hyper
            .as_ref()
            .ok_or_else(|| crate::tensor::Error::msg("a recorded verify runs a wide layer"))?;
        let (s, d) = (hc.attn.streams(), hc.attn.dim());
        let mixed_dtype = super::wide::sublayer_dtype_of(dev);
        let mixer = self.mixer.checkpoint()?;
        let ngram = self
            .ngram
            .as_ref()
            .map(|ple| ple.rows_buffer(dev))
            .transpose()?;
        // MEMORY: bounded by the verify window: `VERIFY_ROWS` rows.
        let input = match self.ngram.is_some() {
            true => Some(Tensor::zeros_on((1, VERIFY_ROWS, s * d), DType::F32, dev)?),
            false => None,
        };
        let replays = self.mixer.window_rows_ready(VERIFY_ROWS, dev)?;
        // MEMORY: bounded by the verify window: `VERIFY_ROWS` rows.
        let mixed = match self.mixer.is_recurrent() && !replays {
            true => Some(Tensor::zeros_on((1, VERIFY_ROWS, d), mixed_dtype, dev)?),
            false => None,
        };
        self.verify_keep = Some(VerifyKeep {
            mixer,
            ngram,
            input,
            mixed,
            replays,
            saved: false,
        });
        Ok(())
    }

    /// The rows of a recorded verify through this layer, standing at `row0` among the verify's:
    /// the stages of the recorded decode step over `rows` rows, with the positions, rotation rows
    /// and n-gram rows of the rows from there, the state before them kept only for the verify's
    /// first rows.
    pub(super) fn forward_wide_graph_rows_at(
        &mut self,
        x: &Tensor,
        row0: usize,
        rows: usize,
    ) -> Result<Tensor> {
        self.forward_wide_graph_rows_pending(
            super::wide::WideRows::settled(x.to_dtype(DType::F32)?),
            row0,
            rows,
            0,
        )?
        .settle()
    }

    /// [`Self::forward_wide_graph_rows_at`] from the first row where only the last row's output
    /// is read: every row
    /// takes its turn in the token mixer, its keys and values in the cache, and the feed-forward
    /// runs on the last row alone, the rows returned being that one.
    pub(super) fn forward_wide_graph_rows_last(
        &mut self,
        x: &Tensor,
        rows: usize,
    ) -> Result<Tensor> {
        self.forward_wide_graph_rows_pending(
            super::wide::WideRows::settled(x.to_dtype(DType::F32)?),
            0,
            rows,
            rows.saturating_sub(1),
        )?
        .settle()
    }

    /// [`Self::forward_wide_graph_rows_at`] from rows whose last write-back may be pending, which
    /// this layer's first mixer adds; the rows come back with this layer's last write-back
    /// pending. The feed-forward runs on the rows from `ffn_from` on, and those are the rows
    /// returned.
    pub(super) fn forward_wide_graph_rows_pending(
        &mut self,
        x: super::wide::WideRows,
        row0: usize,
        rows: usize,
        ffn_from: usize,
    ) -> Result<super::wide::WideRows> {
        use super::wide::{staged, WideRows};
        let dev = x.r.device().clone();
        // The rows the layer took are kept, and the n-gram block reads them, with nothing pending.
        let keeps_input = self.verify_keep.as_ref().is_some_and(|k| k.input.is_some());
        let x = if keeps_input || self.ngram.is_some() {
            WideRows::settled(x.settle()?)
        } else {
            x
        };
        {
            let keep = self
                .verify_keep
                .as_mut()
                .ok_or_else(|| crate::tensor::Error::msg("the verify's rows were not prepared"))?;
            if row0 == 0 {
                if let (Some(ple), Some(conv)) = (self.ngram.as_ref(), keep.ngram.as_ref()) {
                    ple.save_rows_into(conv)?;
                }
                if let Some(state) = keep.mixer.as_ref() {
                    self.mixer.save_in_place(state)?;
                }
                keep.saved = true;
            }
            if let Some(input) = keep.input.as_ref() {
                input.slice_set(&x.r, 1, row0)?;
            }
        }
        let x = match (self.ngram.as_mut(), self.verify_ngram_rows.as_ref()) {
            (Some(ple), Some(table_rows)) => {
                let add = ple.forward(&x.r, &table_rows.narrow(1, row0, rows)?, 1)?;
                WideRows::settled((&x.r + add)?)
            }
            (Some(_), None) => {
                crate::tensor::bail!("the n-gram rows of the verify are not in place")
            }
            _ => x,
        };
        let (mixed, inj, r) = staged("mix_token", &dev, false, || {
            let hc = self.hyper.as_ref().expect("a wide layer has its mixers");
            hc.attn.mix_pending_on_card(&x.r, x.pending_write(), true)
        })?;
        #[cfg(test)]
        super::trace_stage("mix_token", &mixed);
        if let Some(buffer) = self.verify_keep.as_ref().and_then(|k| k.mixed.as_ref()) {
            buffer.slice_set(&mixed.to_dtype(buffer.dtype())?, 1, row0)?;
        }
        let out = staged("token mixer", &dev, false, || match self.mixer {
            mixer::Mixer::Attention => {
                let pos = self.verify_pos_i32.clone().ok_or_else(|| {
                    crate::tensor::Error::msg("the verify's positions are not on the card")
                })?;
                let pos = pos.narrow(0, row0, rows)?;
                let mut o = match self.attend_rows_recorded(&mixed, &pos, row0, rows)? {
                    Some(o) => o,
                    None => {
                        let mut parts = Vec::with_capacity(rows);
                        for r in 0..rows {
                            let row = mixed.narrow(1, r, 1)?.contiguous()?;
                            parts.push(self.attend_row_recorded(
                                &row,
                                &pos.narrow(0, r, 1)?,
                                row0 + r,
                            )?);
                        }
                        // MEMORY: bounded by the verify window: the rows of 1 verify.
                        Tensor::cat(&parts.iter().collect::<Vec<_>>(), 1)?
                    }
                };
                if let Some(b) = &self.attn_output_bias {
                    o = o.broadcast_add(b)?;
                }
                Ok(o)
            }
            _ => {
                self.mixer.set_window_at(Some(row0));
                let m = self.mixer.forward(&mixed, 1);
                self.mixer.set_window_at(None);
                self.attn_output.forward(&m?)
            }
        })?;
        #[cfg(test)]
        super::trace_stage("token mixer", &out);
        let x = WideRows::pending(r, out, inj.expect("the token mixer's mixer writes back"));
        let x = match ffn_from {
            0 => x,
            from => x.narrow(from, rows - from)?,
        };
        let (mixed, inj, r) = staged("mix_ffn", &dev, false, || {
            let hc = self.hyper.as_ref().expect("a wide layer has its mixers");
            hc.ffn.mix_pending_on_card(&x.r, x.pending_write(), false)
        })?;
        #[cfg(test)]
        super::trace_stage("mix_ffn", &mixed);
        let out = self.feed_forward(&mixed, &dev)?;
        #[cfg(test)]
        super::trace_stage("experts", &out);
        Ok(WideRows::pending(
            r,
            out,
            inj.expect("the feed-forward's mixer writes back"),
        ))
    }

    /// Return to the state before the verify's `rows` rows at `base`, and take in the first
    /// `kept` of them again.
    fn verify_return(&mut self, base: usize, rows: usize, kept: usize) -> Result<()> {
        let Some(keep) = self.verify_keep.as_mut() else {
            return Ok(());
        };
        let saved = std::mem::replace(&mut keep.saved, false);
        if kept >= rows || !saved {
            if let Some(sparse) = self.sparse.as_mut() {
                sparse.card_cut(base + kept.min(rows));
            }
            return Ok(());
        }
        let keep = self.verify_keep.as_ref().expect("checked above");
        // The state put back from the keep, then advanced over the kept rows: from the
        // inputs of the recurrence the window kept, or from the token mixer's input.
        if let Some(state) = keep.mixer.as_ref() {
            self.mixer.restore_in_place(state)?;
        }
        let replayed = keep.replays && self.mixer.replay_window(kept)?;
        if let (Some(ple), Some(conv)) = (self.ngram.as_mut(), keep.ngram.as_ref()) {
            ple.restore_rows_from(conv)?;
            if let (Some(input), Some(table_rows), true) = (
                keep.input.as_ref(),
                self.verify_ngram_rows.as_ref(),
                kept > 0,
            ) {
                ple.forward(
                    &input.narrow(1, 0, kept)?,
                    &table_rows.narrow(1, 0, kept)?,
                    base,
                )?;
            }
        }
        if let (Some(mixed), true, true, false) = (
            keep.mixed.as_ref(),
            self.mixer.is_recurrent(),
            kept > 0,
            replayed,
        ) {
            self.mixer.forward(&mixed.narrow(1, 0, kept)?, base)?;
        }
        if let Some(sparse) = self.sparse.as_mut() {
            sparse.card_cut(base + kept);
        }
        Ok(())
    }

    /// The rotation tables of a verify's `rows` rows at `pos`, in this layer's buffers of
    /// `VERIFY_ROWS` rows on `dev`, made at the first verify and written again after.
    fn verify_rope_rows_ready(&mut self, pos: usize, rows: usize, dev: &Device) -> Result<()> {
        let (cos, sin) = self.rope_table().rows(pos, rows, dev)?;
        match (&self.verify_rope_cos, &self.verify_rope_sin) {
            (Some(c), Some(s)) => {
                c.slice_set(&cos, 0, 0)?;
                s.slice_set(&sin, 0, 0)?;
            }
            _ => {
                let (c, s) = self.rope_table().rows(0, VERIFY_ROWS, dev)?;
                let (c, s) = (c.force_contiguous()?, s.force_contiguous()?);
                c.slice_set(&cos, 0, 0)?;
                s.slice_set(&sin, 0, 0)?;
                self.verify_rope_cos = Some(c);
                self.verify_rope_sin = Some(s);
            }
        }
        Ok(())
    }

    /// Why the rows of a recorded verify cannot go through this plain-residual layer as the
    /// kernels of the recorded step, `None` when they can: plain attention over a Q8 cache
    /// ([`Self::recorded_rows_block`]) followed by a dense or routed feed-forward.
    fn plain_window_block(&self) -> Option<&'static str> {
        if self.is_hybrid() {
            return Some("its block is not attention then a feed-forward");
        }
        if self.ngram.is_some() {
            return Some("an n-gram table joins its rows");
        }
        if self.sparse.is_some() {
            return Some("indexed attention");
        }
        if self.flags.parallel_attn {
            return Some("its attention and feed-forward run side by side");
        }
        if self.ple_inp_gate.is_some() {
            return Some("per-layer embeddings join its rows");
        }
        self.recorded_rows_block()
    }

    /// Forget the buffers of a recorded verify.
    pub(super) fn clear_verify_state(&mut self) {
        self.verify_pos_i32 = None;
        self.verify_rope_cos = None;
        self.verify_rope_sin = None;
        self.verify_ngram_rows = None;
        self.verify_keep = None;
        self.mixer.drop_window_rows();
    }
}

#[cfg(feature = "gpu")]
impl GenericHeteroTransformer {
    /// Why this model records no verify, `None` when it does: every layer has to be recorded,
    /// on cards, with the head on the card; a wide residual's layers on any number of cards,
    /// a plain residual's layers all plain attention then a feed-forward, on one card.
    pub fn verify_window_block(&self) -> Option<String> {
        let segments = self.graph_segments().len();
        if segments == 0 {
            return Some("the layers are not all on cards".into());
        }
        if self.output_proj_cuda_qmm.is_none() && self.output_proj_cuda.is_none() {
            return Some("the head is not on the card".into());
        }
        if self.config.hyper.is_none() {
            if segments > 1 {
                return Some("the layers are not all on one card".into());
            }
            if self.output_norm_cuda_weight.is_none() {
                return Some("the head's norm is not on the card".into());
            }
            return (0..self.layers.len()).find_map(|i| {
                self.layer_eager_reason(i)
                    .or_else(|| self.layers[i].plain_window_block())
                    .map(|why| format!("layer {i}: {why}"))
            });
        }
        if self.output_hyper.is_none() {
            return Some("the head is not on the card".into());
        }
        (0..self.layers.len()).find_map(|i| {
            self.layer_eager_reason(i)
                .map(|why| format!("layer {i}: {why}"))
        })
    }

    /// The first layer whose cache the rows `pos..pos + rows` outgrow: past the cache a recorded
    /// step reads, or a cache that grew since that step was recorded.
    fn verify_outgrows(&mut self, pos: usize, rows: usize) -> Option<usize> {
        let wide = self.config.hyper.is_some();
        (0..self.layers.len()).find(|&i| {
            let layer = &mut self.layers[i];
            if wide {
                if layer.sparse.is_none() {
                    return false;
                }
                let cap = layer.kv_cache.max_seq_len_padded();
                return layer
                    .graph_kv_cap
                    .is_some_and(|recorded| recorded != cap || pos + rows > recorded);
            }
            layer
                .q8_kv_mut()
                .and_then(|cache| cache.graph_seq_limit())
                .is_some_and(|limit| pos + rows > limit)
        })
    }

    /// Rows a recorded verify can carry through this model, `0` when it cannot run one (see
    /// [`Self::verify_window_block`]); every cache of experts has to serve the rows too.
    pub fn verify_window_rows(&self) -> usize {
        if self.verify_window_block().is_some() {
            return 0;
        }
        // Each window size costs a recording: through delta-rule layers the rows stay few.
        let mut rows = VERIFY_ROWS;
        for l in &self.layers {
            if let Some(m) = l.moe.as_ref() {
                if let Some(t) = m.tier.as_ref().filter(|t| !t.is_resident()) {
                    rows = rows.min(t.graph_rows());
                }
            }
            if matches!(l.mixer, mixer::Mixer::DeltaNet(_)) {
                rows = rows.min(RECURRENT_WINDOW_ROWS);
            }
        }
        rows
    }

    /// Ready the buffers of a verify of `ids` at `pos`: the rows' embeddings, positions and
    /// tables, the n-gram rows, and each layer's room to keep its state. The n-gram history
    /// moves past the rows; [`Self::verify_window_settle`] brings it back to the rows kept.
    pub fn verify_window_prepare(&mut self, pos: usize, ids: &[u32]) -> Result<()> {
        let rows = ids.len();
        if self.kv_tier_takes(pos, rows) {
            crate::tensor::bail!(
                "graph_state: rows {pos}..{} reach the host tier of the KV cache, whose steps run eagerly",
                pos + rows
            );
        }
        let most = self.verify_window_rows();
        if rows == 0 || rows > most {
            crate::tensor::bail!("a recorded verify of {rows} rows, of at most {most}");
        }
        // A cache the rows outgrow ends the recordings before anything moves: the model stays
        // where the verify found it.
        if let Some(i) = self.verify_outgrows(pos, rows) {
            crate::tensor::bail!("{VERIFY_OUTGREW}: rows {pos}..{} (layer {i})", pos + rows);
        }
        self.spec_clear();
        self.graph_pos = pos;
        self.ensure_graph_workspaces();
        let ngram_before = self
            .ngram
            .as_ref()
            .and_then(|ng| self.layers[ng.meta.layer].ngram.as_ref())
            .map(|ple| ple.history.clone());
        self.verify.window = Some(VerifyWindow {
            base: pos,
            rows,
            ids: ids.to_vec(),
            ngram: ngram_before,
        });
        if self.config.hyper.is_none() {
            return self.verify_window_prepare_plain(pos, ids);
        }
        let card = self
            .layers
            .first()
            .map(|l| l.cos.device().clone())
            .filter(|d| d.is_cuda())
            .ok_or_else(|| crate::tensor::Error::msg("a recorded verify runs on a card"))?;
        // The rows' positions, once per card.
        let positions: Vec<i32> = (0..VERIFY_ROWS).map(|r| (pos + r) as i32).collect();
        if self.graph_state_groups.is_none() {
            self.graph_state_groups = Some(self.compute_graph_state_groups());
        }
        let rope_group = self
            .graph_state_groups
            .as_ref()
            .expect("made above")
            .rope
            .clone();
        let mut prep = [0u64; 4];
        let mut since = std::time::Instant::now();
        let mut mark = |phase: usize, since: &mut std::time::Instant| {
            prep[phase] += since.elapsed().as_micros() as u64;
            *since = std::time::Instant::now();
        };
        let mut filled: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut positioned: std::collections::HashSet<usize> = std::collections::HashSet::new();
        for i in 0..self.layers.len() {
            let dev = self.layers[i].cos.device().clone();
            self.layers[i].verify_keep_ready(&dev)?;
            let crate::tensor::DeviceLocation::Cuda { gpu_id } = dev.location() else {
                crate::tensor::bail!("a recorded verify runs on a card");
            };
            if self.layers[i].sparse.is_some() {
                // The positions go up once a card; every layer of the card shares them.
                let shared = match self.verify.pos_by_card.get(&gpu_id) {
                    Some(t) => {
                        if positioned.insert(gpu_id) {
                            t.slice_set(&Tensor::new(&positions[..], &dev)?, 0, 0)?;
                        }
                        t.clone()
                    }
                    None => {
                        let t = Tensor::new(&positions[..], &dev)?.force_contiguous()?;
                        self.verify.pos_by_card.insert(gpu_id, t.clone());
                        t
                    }
                };
                self.layers[i].verify_pos_i32 = Some(shared);
                // The tables of the rows, written once by the rope leader of the layer's group,
                // which may be a layer that does not attend.
                let leader = rope_group[i];
                if filled.insert(leader) {
                    self.layers[leader].verify_rope_rows_ready(pos, rows, &dev)?;
                }
                // The cache has room for the rows and keeps the buffers a recorded window
                // reads; a cache that outgrew them ends the recorded windows.
                let layer = &mut self.layers[i];
                let cap = layer.kv_cache.max_seq_len_padded();
                match layer.graph_kv_cap {
                    Some(recorded) if recorded != cap || pos + rows > recorded => {
                        crate::tensor::bail!(
                            "graph_state: rows {pos}..{} outgrew the cache a recorded step reads, {recorded} tokens (layer {i})",
                            pos + rows
                        );
                    }
                    Some(_) => {}
                    None => layer.kv_cache.reserve(pos + rows)?,
                }
                let room = layer.kv_cache.max_seq_len_padded();
                if let Some(sparse) = layer.sparse.as_mut() {
                    sparse.card_room_for(room)?;
                    sparse.card_hold_rows(pos, rows)?;
                }
            }
        }
        for i in 0..self.layers.len() {
            if self.layers[i].sparse.is_some() {
                let leader = rope_group[i];
                let (c, s) = (
                    self.layers[leader].verify_rope_cos.clone(),
                    self.layers[leader].verify_rope_sin.clone(),
                );
                self.layers[i].verify_rope_cos = c;
                self.layers[i].verify_rope_sin = s;
            }
        }
        // The n-gram rows of the tokens, and the rows' embeddings.
        mark(0, &mut since);
        let ids_t = Tensor::from_vec(ids.to_vec(), (1, rows), &Device::Cpu)?;
        if let Some(layer) = self.ngram.as_ref().map(|n| n.meta.layer) {
            self.gather_ngram_rows(&ids_t, pos)?;
            let pending = self
                .ngram
                .as_ref()
                .and_then(|n| n.pending.clone())
                .ok_or_else(|| crate::tensor::Error::msg("the n-gram rows were not gathered"))?;
            let held = &mut self.layers[layer];
            let dev = held.cos.device().clone();
            let pending = pending.to_device(&dev)?;
            match held.verify_ngram_rows.as_ref() {
                Some(buffer) => buffer.slice_set(&pending, 1, 0)?,
                None => {
                    let width = pending.dim(2)?;
                    // MEMORY: bounded by the verify window: `VERIFY_ROWS` rows.
                    let buffer = Tensor::zeros_on((1, VERIFY_ROWS, width), DType::F32, &dev)?;
                    buffer.slice_set(&pending, 1, 0)?;
                    held.verify_ngram_rows = Some(buffer);
                }
            }
        }
        mark(1, &mut since);
        let emb_device = self.embeddings.embeddings().device().clone();
        // The rows' embeddings gathered on the card when it holds the table.
        let mut hidden = match self.embed_table_on(&card) {
            Some(table) => self.embed_rows_on_card(table, &ids_t)?,
            None => self.embeddings.forward(&ids_t.to_device(&emb_device)?)?,
        };
        if let Some(scale) = self.config.embed_scale {
            hidden = (hidden * scale)?;
        }
        let streams = self.config.hyper.expect("checked above").streams;
        let hidden = super::wide::widen_embedding(&hidden, streams)?.to_device(&card)?;
        let wide = hidden.dim(2)?;
        mark(2, &mut since);
        let segs = self.graph_segments();
        match self.verify.hidden.as_ref() {
            Some(buffer) => buffer.slice_set(&hidden, 1, 0)?,
            None => {
                // MEMORY: bounded by the verify window: `VERIFY_ROWS` rows.
                let buffer = Tensor::zeros_on((1, VERIFY_ROWS, wide), DType::F32, &card)?;
                buffer.slice_set(&hidden, 1, 0)?;
                self.verify.hidden = Some(buffer);
                // The last layer's rows lie on the last card, where the head reads them.
                let last = segs.last().map_or(card.clone(), |(_, d)| d.clone());
                self.verify.out =
                    Some(Tensor::zeros_on((1, VERIFY_ROWS, wide), DType::F32, &last)?);
            }
        }
        if self.verify.hops.len() + 1 != segs.len() {
            self.verify.hops = segs
                .iter()
                .skip(1)
                .map(|(_, d)| super::graph::GraphHop::with_rows(wide, VERIFY_ROWS, d))
                .collect::<Result<_>>()?;
        }
        mark(3, &mut since);
        for (sum, us) in self.verify.prep_us.iter_mut().zip(prep) {
            *sum += us;
        }
        self.verify.prep_n += 1;
        if self.verify.prep_n == PREPARE_REPORT_EVERY {
            let n = u64::from(self.verify.prep_n);
            let p = self.verify.prep_us;
            tracing::info!(
                "a window's preparation, {n} windows: positions and rope {} us, n-gram rows {}, embeddings {}, hops {}",
                p[0] / n,
                p[1] / n,
                p[2] / n,
                p[3] / n
            );
            self.verify.prep_us = [0; 4];
            self.verify.prep_n = 0;
        }
        Ok(())
    }

    /// [`Self::verify_window_prepare`] for a plain residual: the caches cut to `pos` and primed
    /// there, the step's buffers refreshed as for a step at `pos`, each rope group's tables of
    /// the rows, room in every cache for the rows, and the rows' embeddings in their buffer.
    fn verify_window_prepare_plain(&mut self, pos: usize, ids: &[u32]) -> Result<()> {
        let rows = ids.len();
        let card = self
            .layers
            .first()
            .map(|l| l.cos.device().clone())
            .filter(|d| d.is_cuda())
            .ok_or_else(|| crate::tensor::Error::msg("a recorded verify runs on a card"))?;
        // A plain step held against the window left its row past the window's base.
        for layer in &mut self.layers {
            if layer.cached_len() > pos {
                layer.trim_kv_to(pos);
            }
        }
        self.update_graph_state(pos)?;
        let rope_group = self
            .graph_state_groups
            .as_ref()
            .expect("made by the step's state")
            .rope
            .clone();
        let mut filled: std::collections::HashSet<usize> = std::collections::HashSet::new();
        for i in 0..self.layers.len() {
            let dev = self.layers[i].cos.device().clone();
            let leader = rope_group[i];
            if filled.insert(leader) {
                self.layers[leader].verify_rope_rows_ready(pos, rows, &dev)?;
            }
            // The cache has room for the rows and keeps the buffers a recorded window reads; a
            // cache that outgrew them ends the recorded windows.
            if let Some(cache) = self.layers[i].q8_kv_mut() {
                if let Some(limit) = cache.graph_seq_limit().filter(|&l| pos + rows > l) {
                    crate::tensor::bail!(
                        "graph_state: rows {pos}..{} outgrew the cache a recorded step reads, {limit} tokens (layer {i})",
                        pos + rows
                    );
                }
                cache
                    .reserve_rows(rows)
                    .map_err(|e| crate::tensor::Error::msg(format!("layer {i}: {e}")))?;
            }
        }
        for i in 0..self.layers.len() {
            let leader = rope_group[i];
            if leader != i {
                let (c, s) = (
                    self.layers[leader].verify_rope_cos.clone(),
                    self.layers[leader].verify_rope_sin.clone(),
                );
                self.layers[i].verify_rope_cos = c;
                self.layers[i].verify_rope_sin = s;
            }
        }
        // The rows' embeddings, gathered on the card when it holds the table.
        let ids_t = Tensor::from_vec(ids.to_vec(), (1, rows), &Device::Cpu)?;
        let emb_device = self.embeddings.embeddings().device().clone();
        let mut hidden = match self.embed_table_on(&card) {
            Some(table) => self.embed_rows_on_card(table, &ids_t)?,
            None => self.embeddings.forward(&ids_t.to_device(&emb_device)?)?,
        };
        hidden = self.add_positions(hidden, pos)?;
        if let Some(scale) = self.config.embed_scale {
            hidden = (hidden * scale)?;
        }
        let hidden = hidden.to_device(&card)?;
        match self.verify.hidden.as_ref() {
            Some(buffer) => buffer.slice_set(&hidden, 1, 0)?,
            None => {
                let width = hidden.dim(2)?;
                // MEMORY: bounded by the verify window: `VERIFY_ROWS` rows.
                let buffer = Tensor::zeros_on((1, VERIFY_ROWS, width), hidden.dtype(), &card)?;
                buffer.slice_set(&hidden, 1, 0)?;
                self.verify.hidden = Some(buffer);
                // The last layer's rows: what the draft head reads.
                self.verify.out = Some(Tensor::zeros_on(
                    (1, VERIFY_ROWS, width),
                    DType::F32,
                    &card,
                )?);
            }
        }
        Ok(())
    }

    /// The ops of a recorded verify, in order: each card's segment of layers, with the rows'
    /// hop before every segment but the first; the head ends the last segment.
    fn verify_plan(&self) -> Vec<VerifyOp> {
        let segs = self.graph_segments().len();
        (0..segs)
            .flat_map(|seg| {
                (seg > 0)
                    .then(|| VerifyOp::Hop(seg - 1))
                    .into_iter()
                    .chain(std::iter::once(VerifyOp::Run(seg)))
            })
            .collect()
    }

    /// For each op of a recorded verify: whether it is recorded in a graph, and the stream
    /// of the card it runs on.
    pub fn verify_step_ops(
        &self,
    ) -> Vec<(bool, std::sync::Arc<crate::tensor::cuda_ext::CudaStream>)> {
        let streams = self.graph_segment_streams();
        self.verify_plan()
            .iter()
            .filter_map(|op| match *op {
                VerifyOp::Run(seg) => streams.get(seg).map(|s| (true, s.clone())),
                VerifyOp::Hop(at) => streams.get(at + 1).map(|s| (false, s.clone())),
            })
            .collect()
    }

    /// Op `op` of the prepared verify over its `rows` rows: a segment runs its layers as the
    /// kernels of the recorded decode step and the last one the head, whose op returns the
    /// logits `[1, rows, vocab]` in the buffer of this window size; a hop carries the rows to
    /// the next card.
    pub fn run_verify_op(&mut self, op: usize, rows: usize) -> Result<Option<Tensor>> {
        let Some(this) = self.verify_plan().into_iter().nth(op) else {
            crate::tensor::bail!("run_verify_op: no op {op}");
        };
        let segs = self.graph_segments();
        match this {
            VerifyOp::Hop(at) => {
                // The next card's stream waits for the copy to the host, then fills its own
                // buffer from it.
                let streams = self.graph_segment_streams();
                if let (Some(a), Some(b)) = (streams.get(at), streams.get(at + 1)) {
                    let ev = crate::tensor::cuda_ext::record_event(a)?;
                    crate::tensor::cuda_ext::wait_event(b, &ev)?;
                }
                self.verify
                    .hops
                    .get(at)
                    .ok_or_else(|| crate::tensor::Error::msg("the verify's hop is not prepared"))?
                    .receive()?;
                Ok(None)
            }
            VerifyOp::Run(seg) => {
                let input = match seg {
                    0 => self
                        .verify
                        .hidden
                        .as_ref()
                        .ok_or_else(|| {
                            crate::tensor::Error::msg("the verify's rows were not prepared")
                        })?
                        .narrow(1, 0, rows)?,
                    _ => self
                        .verify
                        .hops
                        .get(seg - 1)
                        .ok_or_else(|| {
                            crate::tensor::Error::msg("the verify's hop is not prepared")
                        })?
                        .landing(rows)?,
                };
                // The rows are the decode steps they stand for: the mat-vecs take them one by
                // one and the recurrent states advance where they lie.
                let _order = crate::tensor::quantized::DecodeOrder::enter();
                let _in_place = crate::inference::moe_cuda::in_place_state(true);
                let mut h = input;
                // A wide layer hands the next its rows with their last write-back pending, which
                // the next layer's first mixer adds.
                let mut pending: Option<super::wide::WideRows> = None;
                let run = segs[seg].0.clone();
                for li in run {
                    // A plain layer runs the recorded step's forward over the rows, its
                    // attention taking the rows' positions and tables from the verify's
                    // buffers.
                    if !self.layers[li].is_wide() {
                        if let Some(x) = pending.take() {
                            h = x.settle()?;
                        }
                        let _step = super::graph::GraphStep::enter();
                        h = self.layers[li].forward_graph(&h)?;
                        continue;
                    }
                    let x = match pending.take() {
                        Some(x) => x,
                        None => super::wide::WideRows::settled(h.to_dtype(DType::F32)?),
                    };
                    pending = Some(self.layers[li].forward_wide_graph_rows_pending(x, 0, rows, 0)?);
                }
                if let Some(x) = pending.take() {
                    h = x.settle()?;
                }
                if seg + 1 == segs.len() {
                    return self.verify_head(h, rows).map(Some);
                }
                self.verify
                    .hops
                    .get(seg)
                    .ok_or_else(|| crate::tensor::Error::msg("the verify's hop is not prepared"))?
                    .send(&h)?;
                Ok(None)
            }
        }
    }

    /// The verify's `rows` rows through every layer and the head, as the kernels of the recorded
    /// decode step: what a capture records and a replay runs. The logits, `[1, rows, vocab]`,
    /// are in the buffer of this window size.
    pub fn forward_verify_window(&mut self, rows: usize) -> Result<Tensor> {
        let mut logits = None;
        for op in 0..self.verify_plan().len() {
            if let Some(l) = self.run_verify_op(op, rows)? {
                logits = Some(l);
            }
        }
        logits.ok_or_else(|| crate::tensor::Error::msg("the verify's head did not run"))
    }

    /// The head over the last layer's rows `h`: the logits `[1, rows, vocab]` in the buffer
    /// of this window size.
    fn verify_head(&mut self, h: Tensor, rows: usize) -> Result<Tensor> {
        if let Some(out) = self.verify.out.as_ref() {
            out.slice_set(&h.to_dtype(DType::F32)?, 1, 0)?;
        }
        let width = self.config.embedding_length;
        // The norm and the head apart, as the eager decode and the recorded step run them.
        // The final mixer takes each row alone through the step's own tensor ops, so a row
        // gives the bits of its step.
        let normed = match self.output_hyper.as_ref() {
            Some(oh) => {
                let h = h.to_device(&oh.device())?;
                let mut parts = Vec::with_capacity(rows);
                for r in 0..rows {
                    let (mixed, _) = oh.mix(&h.narrow(1, r, 1)?.contiguous()?)?;
                    parts.push(mixed.reshape((1, width))?);
                }
                // MEMORY: bounded by the verify window: the rows of 1 verify.
                Tensor::cat(&parts.iter().collect::<Vec<_>>(), 0)?
            }
            None => {
                let w = self.output_norm_cuda_weight.as_ref().ok_or_else(|| {
                    crate::tensor::Error::msg("a recorded verify needs the head's norm on the card")
                })?;
                let last = h.to_dtype(DType::F32)?.reshape((rows, width))?;
                crate::tensor::ops::rms_norm(&last, w, self.config.rms_norm_eps as f32)?
            }
        };
        // The quantised head where the card has one, else the float head read in place.
        let mut logits = match (&self.output_proj_cuda_qmm, &self.output_proj_cuda) {
            (Some(qmm), _) => qmm.forward(&normed)?,
            (None, Some(proj)) => crate::tensor::quantized::half_head(&normed, proj)?,
            (None, None) => crate::tensor::bail!("a recorded verify needs the card's head"),
        };
        logits = self.apply_output_bias(logits)?;
        logits = logits.to_dtype(DType::F32)?;
        if let Some(scale) = self.config.logit_scale {
            logits = (logits / scale)?;
        }
        let logits = match self.config.final_logit_softcapping {
            Some(cap) => (logits / cap)?.tanh()? * cap,
            None => Ok(logits),
        }?;
        let vocab = logits.dim(1)?;
        let logits = logits.reshape((1, rows, vocab))?;
        match self.verify.logits.get(&rows) {
            Some(buffer) => buffer.slice_set(&logits, 0, 0)?,
            None => {
                self.verify.logits.insert(rows, logits.force_contiguous()?);
            }
        }
        Ok(self.verify.logits[&rows].clone())
    }

    /// The verify prepared last has run: the caches hold its rows, of which the first `kept`
    /// stay. Every layer returns to the rows kept, and the draft head is handed the rows.
    /// A recorded window replayed: the kernels it holds copied every layer's state into its
    /// keep as the eager run does, so the return after it restores from there.
    pub fn verify_window_replayed(&mut self) {
        for l in &mut self.layers {
            if let Some(keep) = l.verify_keep.as_mut() {
                keep.saved = true;
            }
        }
    }

    /// The verify's hops: values not finite in what each card sent and in what the next
    /// received, over the first `rows` rows.
    pub fn verify_hops_report(&self, rows: usize) -> String {
        let parts: Vec<String> = self
            .verify
            .hops
            .iter()
            .enumerate()
            .map(|(i, h)| {
                let (sent, landed) = h.finite_report(rows);
                format!("hop {i}: sent {sent} landed {landed}")
            })
            .collect();
        if parts.is_empty() {
            "no hop".to_string()
        } else {
            parts.join(", ")
        }
    }

    /// The layers whose recurrent or n-gram state is not finite, for a report.
    pub fn verify_states_report(&self) -> String {
        let mut bad = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            let mut tensors: Vec<Tensor> = Vec::new();
            if let Ok(Some(state)) = layer.mixer.checkpoint() {
                match state {
                    super::mixer::MixerState::ShortConv(Some(super::mixer::ConvState::Card(t))) => {
                        tensors.push(t)
                    }
                    super::mixer::MixerState::Ssm(Some(super::mixer::SsmState::Card {
                        conv,
                        h,
                    }))
                    | super::mixer::MixerState::DeltaNet(Some(super::mixer::SsmState::Card {
                        conv,
                        h,
                    })) => {
                        tensors.push(conv);
                        tensors.push(h);
                    }
                    _ => {}
                }
            }
            if let Some(rows) = layer.ngram.as_ref().and_then(|p| p.state_rows()) {
                tensors.push(rows.clone());
            }
            // MEMORY: bounded by 1 value a tensor.
            let finite = tensors.iter().all(|t| {
                t.to_dtype(DType::F32)
                    .and_then(|t| t.flatten_all())
                    .and_then(|t| t.sum_keepdim(0))
                    .and_then(|t| t.to_vec1::<f32>())
                    .is_ok_and(|v| v[0].is_finite())
            });
            if !finite {
                bad.push(i.to_string());
            }
        }
        if bad.is_empty() {
            "every state finite".to_string()
        } else {
            format!("states not finite at layers {}", bad.join(" "))
        }
    }

    pub fn verify_window_settle(&mut self, kept: usize) -> Result<()> {
        let Some(w) = self.verify.window.take() else {
            return Ok(());
        };
        let (base, rows) = (w.base, w.rows);
        self.sync_kv_len_for_graph(base + rows);
        if self.capture_feature {
            self.last_feature = self
                .verify
                .out
                .as_ref()
                .map(|o| o.narrow(1, 0, rows))
                .transpose()?;
        }
        if kept < rows {
            let _order = crate::tensor::quantized::DecodeOrder::enter();
            let _in_place = crate::inference::moe_cuda::in_place_state(true);
            for l in &mut self.layers {
                l.verify_return(base, rows, kept)?;
                l.trim_kv_to(base + kept);
            }
            if let (Some(pre), Some(ng)) = (w.ngram, self.ngram.as_ref()) {
                if let Some(ple) = self.layers[ng.meta.layer].ngram.as_mut() {
                    ple.history = pre;
                    ple.history.rows(&ng.meta, &w.ids[..kept]);
                }
            }
        }
        Ok(())
    }

    /// The logits of the plain step of `token` at `pos`, run eagerly, the model returned to the
    /// state before it: the recurrent states from a checkpoint, the n-gram history as it was;
    /// the cache row the step wrote is written again by what runs at `pos` next.
    pub fn plain_step_held(&mut self, token: u32, pos: usize) -> Result<Vec<f32>> {
        let history = self
            .ngram
            .as_ref()
            .and_then(|ng| self.layers[ng.meta.layer].ngram.as_ref())
            .map(|ple| ple.history.clone());
        self.update_graph_state(pos)?;
        let x = Tensor::new(&[token], &Device::Cpu)?.unsqueeze(0)?;
        self.embed_for_graph(&x)?;
        let checkpoint = self.recurrent_checkpoint()?;
        let logits = self.forward_from_hidden();
        self.recurrent_restore(&checkpoint)?;
        if let (Some(history), Some(ng)) = (history, self.ngram.as_ref()) {
            if let Some(ple) = self.layers[ng.meta.layer].ngram.as_mut() {
                ple.history = history;
            }
        }
        // MEMORY: bounded by 1 row of logits.
        logits?.flatten_all()?.to_vec1::<f32>()
    }

    /// Forget the buffers of the recorded verifies: the graphs that read them are gone.
    pub(super) fn clear_verify_state(&mut self) {
        self.verify = VerifyBuffers::default();
        for l in &mut self.layers {
            l.clear_verify_state();
        }
    }
}
