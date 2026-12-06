//! A generic transformer as one segment of a stack that several nodes run in turn.
//!
//! The first segment embeds the tokens and runs its layers, an interior segment runs its
//! layers over the boundary it receives, and the last runs its layers and the output head.
//! Each segment keeps the KV cache of its own layers, so a boundary is the only thing that
//! crosses between nodes. The boundary of a prefill chunk and of a decode step is the same
//! tensor, `[1, tokens, hidden]`: of a wide residual, all its streams at once, `[1, tokens,
//! streams * hidden]`.

#[allow(unused_imports)]
use super::*;

/// What the layers of a model cost to run one token, measured on this node.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayerRates {
    /// Milliseconds one layer takes on a card, `None` when no layer runs on one.
    pub card_ms: Option<f64>,
    /// Milliseconds one layer takes on the host, `None` when no layer runs there.
    pub host_ms: Option<f64>,
}

/// The middle value of `v`, which is sorted by the call.
fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

impl GenericHeteroTransformer {
    /// Why this model cannot be cut into segments, or `None` when it can. A segment holds only
    /// what its own layers need, so a model whose layers read state kept outside them stays
    /// whole.
    pub fn segment_unsupported_reason(&self) -> Option<&'static str> {
        // A model with per-layer inputs (PLE) is cut through the PLE boundary frame: the head
        // builds every layer's inputs and hands on those of the layers after it; each later
        // segment reads the inputs of its own layers and hands on the rest.
        // A hyper wide residual keeps every state its layers need inside them: the boundary
        // carries all its streams, and the last segment's final mixer is the output norm.
        // The n-gram rows of the tokens are gathered for the layers before any of them runs.
        // A layer that reads another layer's cache sits in the segment of that layer.
        let (first, _, _) = self.segment_range();
        if first != 0 && !self.cut_allowed(first) {
            return Some("its first layer needs n-gram rows or a cache held before the cut");
        }
        // A selection of adapters crosses the cut as a frame: every segment applies it to its
        // own layers, and a segment holding none of them applies it to nothing.
        // A share gives up the block draft, which reads the layers of every range of the stack.
        // A recurrent layer keeps its state inside the segment that runs it.
        // A cut back inside the verify just recorded returns each layer to the state it had
        // and takes in only the rows that stay, so the segment resumes as the whole model does.
        // A segment holds and runs the experts of its own layers, so a mixture whose routed
        // experts sit in host memory cuts the same way a dense model does.
        None
    }

    /// Whether a cut before layer `at` is allowed.
    /// The n-gram block hashes the token ids, which only the first segment has.
    /// A cut at or before the n-gram layer would leave it without them.
    /// A layer that reads the KV cache of an earlier layer stays in that layer's segment.
    pub fn cut_allowed(&self, at: usize) -> bool {
        // The deepest layer that holds the n-gram block, in the full stack.
        let deepest = self
            .layers
            .iter()
            .rposition(|l| l.ngram.is_some())
            .map(|i| self.first_layer + i);
        // A model without n-gram features allows every cut.
        if !deepest.is_none_or(|d| at > d) {
            return false;
        }
        // A cut that puts a reader and its donor in different segments is refused.
        let n = self.config.n_layers;
        let shared = self.config.shared_kv_layers;
        if shared == 0 {
            return true;
        }
        let first_shared = n - shared;
        // Readers are the last `shared` layers of the whole stack.
        // For each reader at or after the cut, check whether its donor is before the cut.
        for (i, layer) in self.layers.iter().enumerate() {
            let r = self.first_layer + i;
            if r < first_shared || r < at {
                continue;
            }
            // The donor is the nearest earlier non-shared layer with the same head_dim.
            let donor_local = (0..i).rev().find(|&j| {
                let whole = self.first_layer + j;
                whole < first_shared && self.layers[j].head_dim == layer.head_dim
            });
            match donor_local {
                Some(j) if self.first_layer + j >= at => {}
                _ => return false,
            }
        }
        true
    }

    /// Whether a cut at each position in the stack is allowed, indexed by cut position.
    pub fn placement_cut_allowed(&self) -> Vec<bool> {
        let n = self.config.n_layers;
        (0..n).map(|at| self.cut_allowed(at)).collect()
    }

    /// Elements one layer's cache holds per token: K and V of every KV head.
    pub fn kv_elems_per_token(&self) -> u64 {
        let c = &self.config;
        (2 * c.n_kv_head * c.head_dim) as u64
    }

    /// How the layers' caches are stored.
    pub fn kv_quant(&self) -> crate::inference::engine::llm_engine::KvQuant {
        self.config.kv_quant
    }

    /// Layers this model runs.
    pub fn segment_layers(&self) -> usize {
        self.layers.len()
    }

    /// The per-layer input width, 0 for a model without per-layer inputs.
    pub fn segment_ple_dim(&self) -> usize {
        self.ple_dim
    }

    /// The count of token ids the model embeds.
    pub fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    /// The layers `[from, to)` of the stack this model holds, and the stack's length.
    pub fn segment_range(&self) -> (usize, usize, usize) {
        (
            self.first_layer,
            self.first_layer + self.layers.len(),
            self.config.n_layers,
        )
    }

    /// The boundary the first segment hands on: the embeddings of `ids` through every layer
    /// this model holds, `[1, tokens, hidden]` on the host, and the per-layer inputs of the
    /// layers after this segment, `[1, tokens, ple_dim]` each, when the model has them.
    pub fn segment_head_forward(
        &mut self,
        ids: &Tensor,
        index_pos: usize,
    ) -> Result<(Tensor, Option<Vec<Tensor>>)> {
        let (_, seq_len) = ids.dims2()?;
        let (hidden, ple) = self.embed_stage(ids, index_pos)?;
        let (own, rest) = match ple {
            Some((own, rest)) => (Some(own), rest),
            None => (None, Vec::new()),
        };
        let (hidden, _) = self.run_layers(hidden, own, index_pos, seq_len)?;
        let hidden = hidden.to_device(&Device::Cpu)?;
        let rest = match rest.is_empty() {
            true => None,
            false => Some(
                rest.into_iter()
                    .map(|t| t.to_device(&Device::Cpu))
                    .collect::<Result<Vec<_>>>()?,
            ),
        };
        Ok((hidden, rest))
    }

    /// [`Self::segment_head_forward`] for the rows of a verify: each row computes as the decode
    /// step it stands for, as [`Self::forward_all`] computes it on the whole model.
    pub fn segment_head_forward_all(
        &mut self,
        ids: &Tensor,
        index_pos: usize,
    ) -> Result<(Tensor, Option<Vec<Tensor>>)> {
        // A verify over a recurrent head records its layers' states before the rows, so a cut
        // back over the rows rejected restores them, as the whole model's verify does.
        let rows = ids.dim(1)?;
        let recording = super::hetero::is_verify(rows, index_pos) && self.is_recurrent();
        if recording {
            self.spec_open(ids, index_pos)?;
        }
        let _order = super::hetero::verify_order(rows, index_pos);
        let out = self.segment_head_forward(ids, index_pos);
        if recording {
            self.spec_close(out.is_ok());
        }
        out
    }

    /// [`Self::segment_interior_forward`] for the rows of a verify, each row as its decode step.
    pub fn segment_interior_forward_all(
        &mut self,
        hidden: Tensor,
        ple_inputs: Option<Vec<Tensor>>,
        index_pos: usize,
    ) -> Result<Tensor> {
        // A verify over a recurrent interior segment records its layers' states before the rows.
        let rows = hidden.dim(1)?;
        let recording = super::hetero::is_verify(rows, index_pos) && self.is_recurrent();
        if recording {
            self.spec_open_rows(rows, index_pos)?;
        }
        let _order = super::hetero::verify_order(rows, index_pos);
        let out = self.segment_interior_forward(hidden, ple_inputs, index_pos);
        if recording {
            self.spec_close(out.is_ok());
        }
        out
    }

    /// The boundary an interior segment hands on: the boundary it received through every
    /// layer this model holds, on the host. It takes the per-layer inputs of its own layers.
    pub fn segment_interior_forward(
        &mut self,
        hidden: Tensor,
        ple_inputs: Option<Vec<Tensor>>,
        index_pos: usize,
    ) -> Result<Tensor> {
        let seq_len = hidden.dim(1)?;
        self.mark_prefill(seq_len);
        let (hidden, _) = self.run_layers(hidden, ple_inputs, index_pos, seq_len)?;
        hidden.to_device(&Device::Cpu)
    }

    /// The logits the last segment answers with: the boundary it received through every layer
    /// this model holds, the final norm and the output head, `[1, vocab]` for the last token.
    /// It takes the per-layer inputs of its own layers when the frame carries them.
    pub fn segment_tail_forward(
        &mut self,
        hidden: Tensor,
        ple_inputs: Option<Vec<Tensor>>,
        index_pos: usize,
    ) -> Result<Tensor> {
        let seq_len = hidden.dim(1)?;
        self.mark_prefill(seq_len);
        let (hidden, on_cuda) = self.run_layers(hidden, ple_inputs, index_pos, seq_len)?;
        self.output_stage(hidden, on_cuda, seq_len, false)
    }

    /// [`Self::segment_tail_forward`] for a verify: the logits of every token of the boundary,
    /// `[1, tokens, vocab]`, each row computed as its decode step.
    pub fn segment_tail_forward_all(
        &mut self,
        hidden: Tensor,
        ple_inputs: Option<Vec<Tensor>>,
        index_pos: usize,
    ) -> Result<Tensor> {
        // A verify over a recurrent tail records its layers' states before the rows, so a cut
        // back over the rows rejected restores them, as the whole model's verify does.
        let seq_len = hidden.dim(1)?;
        let recording = super::hetero::is_verify(seq_len, index_pos) && self.is_recurrent();
        if recording {
            self.spec_open_rows(seq_len, index_pos)?;
        }
        let _order = super::hetero::verify_order(seq_len, index_pos);
        self.mark_prefill(seq_len);
        let (hidden, on_cuda) = self.run_layers(hidden, ple_inputs, index_pos, seq_len)?;
        let out = self.output_stage(hidden, on_cuda, seq_len, true);
        if recording {
            self.spec_close(out.is_ok());
        }
        out
    }

    fn mark_prefill(&self, seq_len: usize) {
        crate::tensor::quant_cpu::set_small_model_prefill(
            seq_len > 1 && self.config.embedding_length <= 1024,
        );
    }

    /// Keep the layers `[from, to)` of a model loaded whole and release the rest. A segment
    /// that does not end the stack gives up the output head with them.
    pub fn narrow_to_layers(&mut self, from: usize, to: usize) -> Result<()> {
        let n = self.layers.len();
        if self.first_layer != 0 || n != self.config.n_layers {
            crate::tensor::bail!("only a model holding the whole stack narrows to a share");
        }
        if from >= to || to > n {
            crate::tensor::bail!("layers [{from}, {to}) are not within the {n} this model holds");
        }
        self.drop_block_draft();
        self.layers.truncate(to);
        self.layers.drain(..from);
        self.layer_devs.truncate(to);
        self.layer_devs.drain(..from);
        if to < n {
            self.output_proj_cuda = None;
            self.output_proj_cuda_qmm = None;
            self.output_norm_cuda_weight = None;
            self.output_proj_dev = None;
            self.graph_logits_buffer = None;
        }
        self.mask_cache.clear();
        Ok(())
    }

    /// What one layer costs on a card and on the host, measured by running decode steps
    /// through each run of layers that shares a device and reading the result back. The cache
    /// is left empty.
    pub fn measure_layer_ms(&mut self) -> Result<LayerRates> {
        // Steps the kernels compile and the caches grow in, then the steps that are timed.
        const WARM: usize = 2;
        const TIMED: usize = 7;
        let mut runs: Vec<(LayerDevice, usize, usize)> = Vec::new();
        for (i, dev) in self.layer_devs.iter().enumerate() {
            match runs.last_mut() {
                Some((d, _, end)) if d == dev => *end = i + 1,
                _ => runs.push((dev.clone(), i, i + 1)),
            }
        }
        let ids = Tensor::from_vec(vec![0u32], (1usize, 1usize), &Device::Cpu)?;
        let mut samples: Vec<Vec<f64>> = vec![Vec::new(); runs.len()];
        for step in 0..WARM + TIMED {
            let (hidden, _) = self.embed_stage(&ids, step)?;
            for (k, (_, from, upto)) in runs.iter().enumerate() {
                let started = std::time::Instant::now();
                let (out, _) = self.run_layers_in(hidden.clone(), None, step, 1, *from, *upto)?;
                out.to_device(&Device::Cpu)?;
                if step >= WARM {
                    samples[k].push(started.elapsed().as_secs_f64() * 1e3);
                }
            }
        }
        self.trim_kv(0);
        let mut rate = |card: bool| -> Option<f64> {
            let (ms, layers) = runs
                .iter()
                .zip(samples.iter_mut())
                .filter(|((dev, _, _), _)| matches!(dev, LayerDevice::Cuda(_)) == card)
                .fold((0.0, 0usize), |(ms, n), ((_, from, upto), s)| {
                    (ms + median(s), n + upto - from)
                });
            (layers > 0).then(|| ms / layers as f64)
        };
        Ok(LayerRates {
            card_ms: rate(true),
            host_ms: rate(false),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::generic_transformer::tiny_model;
    use crate::inference::place::layer_executor::HeteroPlan;

    const LAYERS: usize = 3;

    /// The model at `path` holding only the layers `[from, to)`, each read once and placed by
    /// a plan over its own share.
    fn share(path: &std::path::Path, from: usize, to: usize) -> GenericHeteroTransformer {
        let plan = HeteroPlan::calculate_with_kv(to - from, 1 << 20, &[], &[], 1.0, 0)
            .shifted(from, LAYERS);
        let g = crate::tensor::quantized::gguf_file::open_mapped(path).unwrap();
        let bytes = g.mmap.clone();
        GenericHeteroTransformer::from_gguf(
            g.content,
            &bytes[..],
            &std::collections::HashMap::new(),
            &plan,
        )
        .unwrap()
    }

    fn ids(v: &[u32]) -> Tensor {
        Tensor::from_vec(v.to_vec(), (1usize, v.len()), &Device::Cpu).unwrap()
    }

    fn row(t: &Tensor) -> Vec<f32> {
        t.flatten_all().unwrap().to_vec1::<f32>().unwrap()
    }

    /// The prompt as a prefill chunk, then single decode steps.
    fn steps() -> Vec<(Vec<u32>, usize)> {
        vec![
            (vec![1, 4, 2, 9], 0),
            (vec![3], 4),
            (vec![7], 5),
            (vec![5], 6),
        ]
    }

    /// Three parts loaded from their own layers answer as the whole model does, bit for bit,
    /// for a prefill chunk and the decode steps after it.
    #[test]
    fn shares_loaded_alone_run_as_the_whole_model_does() {
        let path = tiny_model::write("segment-share", LAYERS);
        let mut whole = tiny_model::load(&path, LAYERS);
        let mut first = share(&path, 0, 1);
        let mut middle = share(&path, 1, 2);
        let mut last = share(&path, 2, 3);
        assert_eq!(first.segment_layers(), 1);
        for (toks, pos) in steps() {
            let want = row(&whole.forward(&ids(&toks), pos).unwrap());
            let (h, _) = first.segment_head_forward(&ids(&toks), pos).unwrap();
            let h = middle.segment_interior_forward(h, None, pos).unwrap();
            let got = row(&last.segment_tail_forward(h, None, pos).unwrap());
            assert_eq!(got, want, "step at position {pos}");
        }
        tiny_model::remove(&path);
    }

    /// A model loaded whole and narrowed to a share is the share loaded alone.
    #[test]
    fn a_narrowed_model_runs_as_the_whole_model_does() {
        let path = tiny_model::write("segment-narrow", LAYERS);
        let mut whole = tiny_model::load(&path, LAYERS);
        let mut head = tiny_model::load(&path, LAYERS);
        head.narrow_to_layers(0, 2).unwrap();
        let mut tail = tiny_model::load(&path, LAYERS);
        tail.narrow_to_layers(2, 3).unwrap();
        assert_eq!((head.segment_layers(), tail.segment_layers()), (2, 1));
        for (toks, pos) in steps() {
            let want = row(&whole.forward(&ids(&toks), pos).unwrap());
            let (h, _) = head.segment_head_forward(&ids(&toks), pos).unwrap();
            let got = row(&tail.segment_tail_forward(h, None, pos).unwrap());
            assert_eq!(got, want, "step at position {pos}");
        }
        assert!(head.narrow_to_layers(1, 1).is_err());
        assert!(head.narrow_to_layers(0, 3).is_err());
        tiny_model::remove(&path);
    }

    /// A share cut back and run again from an earlier position answers as the whole model
    /// does after the same cut.
    #[test]
    fn a_trimmed_cache_resumes_as_the_whole_model_does() {
        let path = tiny_model::write("trim", LAYERS);
        let mut whole = tiny_model::load(&path, LAYERS);
        let mut head = share(&path, 0, 2);
        let mut tail = share(&path, 2, 3);
        let run = |whole: &mut GenericHeteroTransformer,
                   head: &mut GenericHeteroTransformer,
                   tail: &mut GenericHeteroTransformer,
                   toks: &[u32],
                   pos: usize| {
            let want = row(&whole.forward(&ids(toks), pos).unwrap());
            let (h, _) = head.segment_head_forward(&ids(toks), pos).unwrap();
            assert_eq!(row(&tail.segment_tail_forward(h, None, pos).unwrap()), want);
        };
        run(&mut whole, &mut head, &mut tail, &[1, 4, 2, 9, 3], 0);
        for m in [&mut whole, &mut head, &mut tail] {
            m.trim_kv(2);
        }
        run(&mut whole, &mut head, &mut tail, &[6, 8], 2);
        tiny_model::remove(&path);
    }

    /// A model of plain attention layers can be cut; the reasons it cannot are named.
    #[test]
    fn a_plain_model_can_be_cut() {
        let path = tiny_model::write("plain", LAYERS);
        let m = tiny_model::load(&path, LAYERS);
        assert_eq!(m.segment_unsupported_reason(), None);
        tiny_model::remove(&path);
    }

    /// What a layer costs is measured on the host and the cache is left empty.
    #[test]
    fn layer_cost_is_measured_and_leaves_the_cache_empty() {
        let path = tiny_model::write("rates", LAYERS);
        let mut m = tiny_model::load(&path, LAYERS);
        let rates = m.measure_layer_ms().unwrap();
        assert_eq!(rates.card_ms, None);
        assert!(rates.host_ms.is_some_and(|ms| ms > 0.0));
        assert_eq!(m.kv_len().unwrap_or(0), 0);
        tiny_model::remove(&path);
    }

    /// A model without n-gram features allows every cut.
    #[test]
    fn cut_allowed_allows_every_position_without_ngram() {
        let path = tiny_model::write("cuts-ngram", LAYERS);
        let m = tiny_model::load(&path, LAYERS);
        for at in 0..LAYERS {
            assert!(m.cut_allowed(at), "cut at {at} allowed");
        }
        tiny_model::remove(&path);
    }

    /// A model without shared KV allows every cut.
    #[test]
    fn cut_allowed_allows_every_cut_without_shared_kv() {
        let path = tiny_model::write("cuts-shared-kv", LAYERS);
        let m = tiny_model::load(&path, LAYERS);
        assert_eq!(m.config.shared_kv_layers, 0);
        for at in 0..LAYERS {
            assert!(m.cut_allowed(at), "cut at {at} allowed");
        }
        tiny_model::remove(&path);
    }
}

#[cfg(test)]
mod layer_major_tests {
    use crate::inference::generic_transformer::tiny_model;
    use crate::tensor::{Device, Tensor};

    fn ids(v: &[u32]) -> Tensor {
        Tensor::from_vec(v.to_vec(), (1usize, v.len()), &Device::Cpu).unwrap()
    }

    fn row(t: &Tensor) -> Vec<f32> {
        t.flatten_all().unwrap().to_vec1::<f32>().unwrap()
    }

    /// Every chunk through a layer before the next layer, or each chunk through every layer:
    /// the last token's logits are the same, and so is the state the decode steps that follow
    /// read.
    #[test]
    fn a_prompt_goes_through_the_layers_layer_by_layer_as_chunk_by_chunk() {
        let path = tiny_model::write("layer-major", 4);
        let prompt: Vec<u32> = (0..13u32).map(|i| (i * 7 + 3) % 11).collect();
        for chunk in [2usize, 5, 13] {
            let mut by_chunk = tiny_model::load(&path, 4);
            let mut by_layer = tiny_model::load(&path, 4);
            let mut want = None;
            let mut off = 0;
            while off < prompt.len() {
                let n = chunk.min(prompt.len() - off);
                want = Some(row(&by_chunk
                    .forward(&ids(&prompt[off..off + n]), off)
                    .unwrap()));
                off += n;
            }
            let got = row(&by_layer
                .forward_prefill_layer_major(&ids(&prompt), 0, chunk)
                .unwrap());
            assert_eq!(got, want.unwrap(), "chunk {chunk}");
            for (i, t) in [4u32, 9, 1].into_iter().enumerate() {
                let a = row(&by_chunk.forward(&ids(&[t]), 13 + i).unwrap());
                let b = row(&by_layer.forward(&ids(&[t]), 13 + i).unwrap());
                assert_eq!(a, b, "chunk {chunk}, decode step {i}");
            }
        }
        tiny_model::remove(&path);
    }

    /// A mixture whose experts the host reads goes layer by layer once the rows of a chunk
    /// route to nearly every expert, and not before; the logits and the state it leaves are
    /// those of the chunk-by-chunk pass.
    #[test]
    fn a_prompt_routed_to_host_experts_goes_layer_by_layer() {
        let path = tiny_model::write_moe("layer-major-moe", 3);
        let prompt: Vec<u32> = (0..13u32).map(|i| (i * 7 + 3) % 11).collect();
        let m = tiny_model::load(&path, 3);
        // The tiny mixture has 8 experts and routes each row to 2 of them.
        assert!(
            !m.layer_major_pays(3, 2),
            "3 rows route to 6 pairs of 8 experts"
        );
        assert!(
            m.layer_major_pays(13, 5),
            "13 rows route to 26 pairs of 8 experts"
        );
        assert!(
            !m.layer_major_pays(5, 5),
            "a prompt of 1 chunk has nothing to share"
        );
        for chunk in [2usize, 5] {
            let mut by_chunk = tiny_model::load(&path, 3);
            let mut by_layer = tiny_model::load(&path, 3);
            let mut want = None;
            let mut off = 0;
            while off < prompt.len() {
                let n = chunk.min(prompt.len() - off);
                want = Some(row(&by_chunk
                    .forward(&ids(&prompt[off..off + n]), off)
                    .unwrap()));
                off += n;
            }
            let got = row(&by_layer
                .forward_prefill_layer_major(&ids(&prompt), 0, chunk)
                .unwrap());
            assert_eq!(got, want.unwrap(), "chunk {chunk}");
            let a = row(&by_chunk.forward(&ids(&[4]), 13).unwrap());
            let b = row(&by_layer.forward(&ids(&[4]), 13).unwrap());
            assert_eq!(a, b, "chunk {chunk}, decode step");
        }
        tiny_model::remove(&path);
    }

    /// A prefill that keeps states on the way reads a prompt routed to host experts layer by
    /// layer, as a prefill without states does.
    /// It keeps no state short of the prompt's end, and its logits and the state it leaves are
    /// those of the layer-major pass.
    #[test]
    fn a_prefill_with_states_reads_host_experts_layer_by_layer() {
        let path = tiny_model::write_moe("layer-major-grid", 3);
        let prompt: Vec<u32> = (0..13u32).map(|i| (i * 7 + 3) % 11).collect();
        let (chunk, stride) = (5usize, 5usize);
        let mut by_layer = tiny_model::load(&path, 3);
        let mut with_states = tiny_model::load(&path, 3);
        assert!(with_states.layer_major_pays(prompt.len(), chunk));
        let want = row(&by_layer
            .forward_prefill_layer_major(&ids(&prompt), 0, chunk)
            .unwrap());
        let layout = with_states.state_layout(stride);
        let (got, grid) = with_states
            .prefill_with_grid(&prompt, 0, chunk, stride, &layout)
            .unwrap();
        assert_eq!(row(&got), want);
        let kept: Vec<usize> = grid.iter().map(|p| p.pos).collect();
        assert!(kept.is_empty(), "states kept at {kept:?}");
        let a = row(&by_layer.forward(&ids(&[4]), 13).unwrap());
        let b = row(&with_states.forward(&ids(&[4]), 13).unwrap());
        assert_eq!(a, b, "decode step");
        tiny_model::remove(&path);
    }

    /// Sets the rows of residual the cards hold between layers until dropped.
    struct ResidualRoom;

    impl ResidualRoom {
        fn rows(rows: usize) -> Self {
            Self::sized(rows, rows)
        }

        /// Spans sized for `sized` rows on cards that hold `held`.
        fn sized(sized: usize, held: usize) -> Self {
            crate::inference::generic_transformer::hetero::LAYER_MAJOR_ROOM_ROWS
                .with(|r| r.set(Some((sized, held, false))));
            Self
        }

        /// [`Self::sized`] on cards where a pass that holds more than `held` fails as a KV cache
        /// that could not grow.
        fn growth(sized: usize, held: usize) -> Self {
            crate::inference::generic_transformer::hetero::LAYER_MAJOR_ROOM_ROWS
                .with(|r| r.set(Some((sized, held, true))));
            Self
        }
    }

    impl Drop for ResidualRoom {
        fn drop(&mut self) {
            crate::inference::generic_transformer::hetero::LAYER_MAJOR_ROOM_ROWS
                .with(|r| r.set(None));
        }
    }

    /// A prompt whose residuals the cards cannot hold between layers all at once goes through
    /// the layers in spans they hold: it runs out of no memory, and its logits and the state it
    /// leaves are those of the chunk-by-chunk pass.
    #[test]
    fn a_prompt_the_cards_cannot_hold_whole_goes_layer_by_layer_in_spans() {
        let path = tiny_model::write_moe("layer-major-spans", 3);
        let prompt: Vec<u32> = (0..13u32).map(|i| (i * 7 + 3) % 11).collect();
        for (chunk, room) in [(2usize, 5usize), (2, 2), (5, 6)] {
            let mut by_chunk = tiny_model::load(&path, 3);
            let mut by_layer = tiny_model::load(&path, 3);
            let mut want = None;
            let mut off = 0;
            while off < prompt.len() {
                let n = chunk.min(prompt.len() - off);
                want = Some(row(&by_chunk
                    .forward(&ids(&prompt[off..off + n]), off)
                    .unwrap()));
                off += n;
            }
            let got = {
                let _room = ResidualRoom::rows(room);
                by_layer.forward_prefill_layer_major(&ids(&prompt), 0, chunk)
            };
            let got = row(&got.unwrap_or_else(|e| panic!("chunk {chunk}, room {room}: {e}")));
            assert_eq!(got, want.unwrap(), "chunk {chunk}, room {room}");
            let a = row(&by_chunk.forward(&ids(&[4]), 13).unwrap());
            let b = row(&by_layer.forward(&ids(&[4]), 13).unwrap());
            assert_eq!(a, b, "chunk {chunk}, room {room}, decode step");
        }
        tiny_model::remove(&path);
    }

    /// A span past the first whose card holds the work of half a chunk goes on in chunks of half
    /// the rows, in the same pass: the spans read before it are not read again.
    /// Its logits and the state it leaves are those of the chunk-by-chunk pass that reads the
    /// first spans in whole chunks and the rest in halves.
    #[test]
    fn a_later_span_short_of_a_chunk_halves_its_chunks_in_the_pass() {
        use crate::inference::generic_transformer::hetero::LAYER_MAJOR_SHORT_FROM;
        struct Short;
        impl Drop for Short {
            fn drop(&mut self) {
                LAYER_MAJOR_SHORT_FROM.with(|s| s.set(None));
            }
        }
        let path = tiny_model::write_moe("layer-major-halves", 3);
        let prompt: Vec<u32> = (0..23u32).map(|i| (i * 7 + 3) % 11).collect();
        // Spans of 2 chunks of 4 rows; from position 8 on a card holds the work of 2 rows.
        let (chunk, room, at) = (4usize, 8usize, 8usize);
        let mut by_chunk = tiny_model::load(&path, 3);
        let mut by_layer = tiny_model::load(&path, 3);
        let mut want = None;
        let mut off = 0;
        while off < prompt.len() {
            let width = if off < at { chunk } else { chunk / 2 };
            let n = width.min(prompt.len() - off);
            want = Some(row(&by_chunk
                .forward(&ids(&prompt[off..off + n]), off)
                .unwrap()));
            off += n;
        }
        let got = {
            let _room = ResidualRoom::rows(room);
            let _short = Short;
            LAYER_MAJOR_SHORT_FROM.with(|s| s.set(Some((at, chunk / 2))));
            by_layer.forward_prefill_layer_major(&ids(&prompt), 0, chunk)
        };
        let got = row(&got.unwrap_or_else(|e| panic!("the pass stopped: {e}")));
        assert_eq!(got, want.unwrap());
        let a = row(&by_chunk.forward(&ids(&[4]), prompt.len()).unwrap());
        let b = row(&by_layer.forward(&ids(&[4]), prompt.len()).unwrap());
        assert_eq!(a, b, "decode step");
        tiny_model::remove(&path);
    }

    /// The second load of the replay: card 1 had 2762 MB once its pools were handed back, a
    /// chunk of 1024 rows took 1046 MB of work, a row kept 40960 B between layers, and 6
    /// attention layers there kept their history in F16 caches made at 4096 positions, 2048 B a
    /// position.
    /// The span of 44032 rows that ran out does not fit beside what its rows grow the caches by.
    /// The span taken fits, and one more chunk does not.
    #[test]
    fn a_span_holds_what_the_card_has_beside_a_chunk_and_its_caches() {
        use crate::inference::generic_transformer::hetero::{card_holds_span, most_chunks};
        use crate::inference::serve::spec_kv_cache::SpecKvCache;
        const MB: u64 = 1 << 20;
        let chunk = 1024usize;
        let left = 66_651usize.div_ceil(chunk);
        let growth = |end: usize| {
            let (held, peak) = SpecKvCache::new(4096).growth_bytes(end, 2048);
            6 * held + (peak - held)
        };
        let fits = |k: usize| {
            card_holds_span(
                2762 * MB,
                1046 * MB,
                growth(k * chunk),
                ((k - 1) * chunk) as u64,
                40960,
            )
        };
        let k = most_chunks(left, fits);
        assert!(!fits(44_032 / chunk), "the span that ran out");
        assert!(k * chunk < 44_032);
        assert!(fits(k) && !fits(k + 1), "{k} chunks");
        assert_eq!(k, 32, "the caches double past 32768 positions");
        assert_eq!(most_chunks(left, |_| false), 1);
        assert_eq!(most_chunks(left, |_| true), left);
    }

    /// A pass whose spans the cards cannot hold runs out of memory, and the passes after it hold
    /// half the rows the failed one held, then half again, until a span fits.
    /// A smaller chunk never makes the span longer.
    #[test]
    fn a_pass_that_ran_out_of_memory_takes_shorter_spans_after_it() {
        let path = tiny_model::write_moe("layer-major-retry", 3);
        let prompt: Vec<u32> = (0..13u32).map(|i| (i * 7 + 3) % 11).collect();
        let mut by_chunk = tiny_model::load(&path, 3);
        let mut want = None;
        for off in 0..prompt.len() {
            want = Some(row(&by_chunk
                .forward(&ids(&prompt[off..off + 1]), off)
                .unwrap()));
        }
        let mut m = tiny_model::load(&path, 3);
        // The spans are sized for the whole prompt, the cards hold 5 rows.
        let _room = ResidualRoom::sized(13, 5);
        let mut bounds = Vec::new();
        let mut got = None;
        for chunk in [2usize, 1, 1, 1] {
            m.trim_kv(0);
            match m.forward_prefill_layer_major(&ids(&prompt), 0, chunk) {
                Ok(logits) => {
                    got = Some((chunk, row(&logits)));
                    break;
                }
                Err(e) => {
                    assert!(crate::inference::place::ladder::is_out_of_memory(&e), "{e}");
                    bounds.push(m.layer_major_span_bound());
                }
            }
        }
        assert_eq!(
            bounds,
            vec![6, 3],
            "each failure halves the rows a span holds"
        );
        let (chunk, got) = got.expect("a pass fits once its spans are short enough");
        assert_eq!(chunk, 1);
        assert_eq!(got, want.unwrap());
        tiny_model::remove(&path);
    }

    /// A KV cache that cannot grow beside a span of several chunks is answered by a shorter
    /// span, not a new placement: the passes go on until a span fits.
    /// A span of one chunk that still leaves the cache no room asks for the new placement.
    #[test]
    fn a_cache_that_cannot_grow_beside_a_span_takes_a_shorter_span() {
        use crate::inference::place::recover::needs_placement;
        let path = tiny_model::write_moe("layer-major-growth", 3);
        let prompt: Vec<u32> = (0..13u32).map(|i| (i * 7 + 3) % 11).collect();
        let mut want = None;
        let mut by_chunk = tiny_model::load(&path, 3);
        for off in 0..prompt.len() {
            want = Some(row(&by_chunk
                .forward(&ids(&prompt[off..off + 1]), off)
                .unwrap()));
        }
        let mut m = tiny_model::load(&path, 3);
        let room = ResidualRoom::growth(13, 5);
        let mut got = None;
        for chunk in [2usize, 1, 1, 1] {
            m.trim_kv(0);
            match m.forward_prefill_layer_major(&ids(&prompt), 0, chunk) {
                Ok(logits) => {
                    got = Some(row(&logits));
                    break;
                }
                Err(e) => assert!(
                    crate::inference::place::ladder::is_out_of_memory(&e) && !needs_placement(&e),
                    "{e}"
                ),
            }
        }
        assert_eq!(got.expect("a shorter span fits"), want.unwrap());
        drop(room);

        let mut tight = tiny_model::load(&path, 3);
        let _room = ResidualRoom::growth(13, 1);
        for chunk in [2usize, 2, 2, 2] {
            tight.trim_kv(0);
            let e = tight
                .forward_prefill_layer_major(&ids(&prompt), 0, chunk)
                .unwrap_err();
            if needs_placement(&e) {
                assert_eq!(tight.layer_major_span_bound(), 1, "{e}");
                tiny_model::remove(&path);
                return;
            }
        }
        panic!("a span of one chunk that leaves no room asks for a new placement");
    }
}
