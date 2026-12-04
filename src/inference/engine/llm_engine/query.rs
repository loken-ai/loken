//! Part of `impl LlmEngine`, split out of the parent module.
//!
//! Rust lets one inherent impl live in several modules of a crate, so this is the
//! same impl - only the file changed. Methods that were private are `pub(super)`
//! here, which is the reach they had when they sat beside their callers.

use super::*;

/// A model's layers as the cluster's planner sees them; see `LlmEngine::segment_inputs`.
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentInputs {
    pub layer_bytes: Vec<u64>,
    pub head_bytes: u64,
    pub card_ms: f64,
    pub host_ms: f64,
    /// The bytes of those layers, and of the head with them, that this node's cards carry.
    pub card_bytes: u64,
}

impl LlmEngine {
    /// Cross-encoder relevance score in [0,1] for one (query, document) pair,
    /// using this engine's causal LLM as a Qwen3-Reranker (P(yes) at the final
    /// position). `instruction` empty -> the default retrieval instruction.
    pub async fn rerank_score(
        &self,
        query: String,
        document: String,
        instruction: String,
    ) -> Result<f32, Box<dyn std::error::Error>> {
        use crate::inference::model::reranker::{build_prompt, relevance_from_logits};
        // A model a batch worker serves waits for its requests, then leaves for the serial path.
        self.serve_serially_for_read().await;
        let model_state = self.model_state.clone();
        let prompt = build_prompt(&instruction, &query, &document);
        let inner = tokio::task::spawn_blocking(move || -> AnyResult<f32> {
            let mut guard = model_state.blocking_lock();
            let state = guard
                .as_mut()
                .ok_or_else(|| anyhow!("Reranker model not loaded"))?;
            // "yes"/"no" token ids (try the bare token, then a leading-space variant
            // that BPE tokenizers commonly use for a word after whitespace).
            let tok_id = |w: &str, ws: &str| -> AnyResult<u32> {
                state
                    .tokenizer
                    .token_to_id(w)
                    .or_else(|| state.tokenizer.token_to_id(ws))
                    .ok_or_else(|| anyhow!("reranker: token '{w}' not in vocab"))
            };
            let yes_id = tok_id("yes", "Ġyes")?;
            let no_id = tok_id("no", "Ġno")?;
            let encoding = super::encode_prompt(&state.tokenizer, prompt.as_str())
                .map_err(|e| anyhow!("reranker encode: {e}"))?;
            let ids: Vec<u32> = encoding.get_ids().to_vec();
            let device = state.device.clone();
            let x = Tensor::new(ids.as_slice(), &device)?.unsqueeze(0)?;
            let logits = state.model.forward_all(&x, 0)?;
            let row = last_row_on_host(&logits)?;
            let ly = row[yes_id as usize];
            let ln = row[no_id as usize];
            Ok(relevance_from_logits(ly, ln))
        })
        .await;
        match inner {
            Ok(Ok(s)) => Ok(s),
            Ok(Err(e)) => Err(e.into()),
            Err(e) => Err(e.into()),
        }
    }

    /// Get model metadata
    pub async fn get_metadata(&self) -> Option<ModelGeometry> {
        let state = self.model_state.lock().await;
        state.as_ref().map(|model| ModelGeometry {
            name: model.name.clone(),
            size: 0,                   // Would read from file
            parameters: 4_000_000_000, // 7B parameters (in millions, fits u32)
            num_layers: model.num_layers,
            hidden_size: model.hidden_size,
            num_heads: model.num_heads,
            vocab_size: model.vocab_size,
            context_length: model.context_length,
        })
    }

    /// The shape a node measures its miss cost against, when the loaded model has streamed experts:
    /// `(dim, inter, gate_up_dtype, down_dtype)`. `None` for a model with nothing to miss, or when
    /// none is loaded. The engine forwards what the model declares; the cluster turns it into a cost.
    pub async fn expert_cost_shape(
        &self,
    ) -> Option<(
        usize,
        usize,
        crate::tensor::quantized::GgmlDType,
        crate::tensor::quantized::GgmlDType,
    )> {
        let state = self.model_state.lock().await;
        state.as_ref().and_then(|s| s.model.expert_cost_shape())
    }

    /// The model-side inputs the cluster's cut planner needs, when a streamed-expert model is
    /// loaded: `(attn_bytes_per_layer, expert_bytes, working_set, activated)`. `None` otherwise.
    pub async fn placement_model_inputs(&self) -> Option<(Vec<u64>, u64, u64, u64)> {
        let state = self.model_state.lock().await;
        state
            .as_ref()
            .and_then(|s| s.model.placement_model_inputs())
    }

    /// Whether a cut at each position in the stack is allowed, indexed by cut position.
    pub async fn placement_cut_allowed(&self) -> Vec<bool> {
        let state = self.model_state.lock().await;
        state
            .as_ref()
            .map_or(Vec::new(), |s| s.model.placement_cut_allowed())
    }

    /// Where the loaded model's weights are read from: whether some are on the host (a layer,
    /// or experts streamed from there), and whether some are on a card (a layer, or weights a
    /// card holds for layers that run on the host). `None` when no model is loaded.
    pub async fn layers_on_host_and_cards(&self) -> Option<(bool, bool)> {
        let guard = self.model_state.lock().await;
        let s = guard.as_ref()?;
        let streams = s.model.placement_model_inputs().is_some();
        let resident = s.model.card_residency().is_some_and(|c| !c.is_empty());
        let segs = s.model.device_layer_distribution();
        if segs.is_empty() {
            return Some((
                streams || !s.device.is_cuda(),
                resident || s.device.is_cuda(),
            ));
        }
        Some((
            streams || segs.iter().any(|(dev, ..)| dev == "CPU"),
            resident || segs.iter().any(|(dev, ..)| dev != "CPU"),
        ))
    }

    /// What the cluster's planner needs to place this model's layers on nodes: each layer's
    /// bytes with its cache, the output head's bytes, and what a layer costs on this node's
    /// cards and host, zero for a device no layer ran on. `None` when the model cannot be cut
    /// or its file cannot be read. Runs decode steps, so it is called when the node is idle.
    pub async fn segment_inputs(&self) -> Option<SegmentInputs> {
        let file = self.resolve_model_file(&self.config.model_id)?;
        let model_state = self.model_state.clone();
        let share = self.config.layer_share;
        tokio::task::spawn_blocking(move || {
            let content = crate::tensor::quantized::gguf_source::SplitGguf::open(&file)
                .ok()?
                .merged_content();
            let mut guard = model_state.blocking_lock();
            let state = guard.as_mut()?;
            let profile = state.model.segment_profile()?;
            let placed = state.model.device_layer_distribution();
            let mut layer_bytes = block_bytes(&content);
            // A quantised cache starts at the working window and grows on demand, and is
            // placed at that size; an unquantised one is allocated at the whole window.
            let planned_window = match profile.kv_quant {
                KvQuant::Off => profile.window,
                _ => profile
                    .window
                    .min(crate::inference::cache::KV_WORKING_WINDOW_TOKENS),
            };
            let kv_bytes = super::loading::kv_cache_bytes(
                profile.kv_quant,
                std::mem::size_of::<f32>() as u64,
                profile.kv_elems_per_token * planned_window as u64,
            );
            for bytes in &mut layer_bytes {
                *bytes += kv_bytes;
            }
            let tensor_bytes = |n: &str| {
                content
                    .tensor_infos
                    .get(n)
                    .map_or(0, |t| t.size_in_bytes() as u64)
            };
            // An untied model uploads `output.weight`; a tied one its embedding table.
            let head_bytes = match tensor_bytes("output.weight") {
                0 => tensor_bytes("token_embd.weight"),
                b => b,
            };
            // The layers a card carries are the ranges the placement reports for a device that is
            // not the host; the head rides on the cards when any layer does and the loaded layers
            // end the stack.
            let on_card: Vec<usize> = placed
                .iter()
                .filter(|(device, ..)| device != "CPU")
                .flat_map(|&(_, _, first, last)| first as usize..=last as usize)
                .collect();
            let ends_stack = share.is_none_or(|(_, to)| to >= layer_bytes.len());
            let card_bytes = on_card
                .iter()
                .filter_map(|&l| layer_bytes.get(l))
                .sum::<u64>()
                + if on_card.is_empty() || !ends_stack {
                    0
                } else {
                    head_bytes
                };
            Some(SegmentInputs {
                layer_bytes,
                head_bytes,
                card_bytes,
                card_ms: profile.rates.card_ms.unwrap_or(0.0),
                host_ms: profile.rates.host_ms.unwrap_or(0.0),
            })
        })
        .await
        .ok()
        .flatten()
    }

    /// The layers `[0, k)` this node measures the model on without loading the whole: as many as
    /// `card_room` bytes of its cards hold and one more, so that its placement runs layers on the
    /// cards and on the host and both costs come out of one load. `None` when the file is not
    /// found or has no layers.
    pub async fn sample_share(&self, card_room: u64) -> Option<(usize, usize)> {
        let file = self.resolve_model_file(&self.config.model_id)?;
        tokio::task::spawn_blocking(move || {
            let content = crate::tensor::quantized::gguf_source::SplitGguf::open(&file)
                .ok()?
                .merged_content();
            let layers = block_bytes(&content);
            let mut used = 0u64;
            let on_cards = layers
                .iter()
                .take_while(|&&b| {
                    used += b;
                    used <= card_room
                })
                .count();
            (!layers.is_empty()).then(|| (0, (on_cards + 1).min(layers.len())))
        })
        .await
        .ok()
        .flatten()
    }

    /// Load the layers `config.layer_share` names, measure what a layer costs on the cards and on
    /// the host, and unload them: the inputs a cut planner weighs this node by.
    pub async fn measure_share(&self) -> Result<SegmentInputs, String> {
        if self.config.layer_share.is_none() {
            return Err("no layer share is configured".to_string());
        }
        self.load_model_only(Warmup::Ahead)
            .await
            .map_err(|e| e.to_string())?;
        let inputs = self.segment_inputs().await;
        let unloaded = self.unload().await.map_err(|e| e.to_string());
        let inputs = inputs.ok_or_else(|| "this model cannot be cut into layers".to_string())?;
        unloaded?;
        Ok(inputs)
    }

    /// Load the layers `config.layer_share` names and hand the model out of the engine, which
    /// then holds nothing: the model belongs to whoever serves the segment. `window` is the
    /// context the head serves; a segment that cannot hold it is refused, as is a model that
    /// cannot be cut.
    pub async fn load_segment(
        &self,
        window: Option<usize>,
    ) -> Result<GenericHeteroTransformer, String> {
        if self.config.layer_share.is_none() {
            return Err("no layer share is configured".to_string());
        }
        self.load_model_only(Warmup::Ahead)
            .await
            .map_err(|e| e.to_string())?;
        let state = self.model_state.lock().await.take();
        let state = state.ok_or_else(|| "no model loaded".to_string())?;
        let model = state
            .model
            .take_generic()
            .map_err(|_| "this model is not a generic transformer".to_string())?;
        if let Some(why) = model.segment_unsupported_reason() {
            return Err(format!("this model cannot be cut: {why}"));
        }
        if let Some(window) = window.filter(|&w| w > model.kv_capacity()) {
            return Err(format!(
                "the segment holds {} positions and the head serves {window}",
                model.kv_capacity()
            ));
        }
        Ok(model)
    }

    /// Load the layers `[0, cut)` named by `config.layer_share` and make them the head of the
    /// pipeline whose next segment listens at `addr`.
    /// `chain` names the nodes and layer ranges of the cut, see
    /// [`Self::connect_pipeline_tail`].
    pub async fn load_head(
        &self,
        addr: std::net::SocketAddr,
        cut: usize,
        chain: &str,
    ) -> Result<(), String> {
        if self.config.layer_share != Some((0, cut)) {
            return Err(format!("the share is not layers [0, {cut})"));
        }
        self.load_model_only(Warmup::Ahead)
            .await
            .map_err(|e| e.to_string())?;
        self.connect_pipeline_tail(addr, cut, chain).await
    }

    /// Make the loaded model the head of a cross-node pipeline, running `[0, cut)` here and handing
    /// `[cut, n)` to the tail at `addr`. Called when the cluster's auto-tune decides a split pays.
    ///
    /// The pipeline serves at once.
    /// `chain` names the nodes and layer ranges of the cut.
    /// With the model and the level, it keys the calibration of the boundaries.
    /// That calibration runs between requests, unless this process already finished it.
    pub async fn connect_pipeline_tail(
        &self,
        addr: std::net::SocketAddr,
        cut: usize,
        chain: &str,
    ) -> Result<(), String> {
        let mut state = self.model_state.lock().await;
        let s = state
            .as_mut()
            .ok_or_else(|| "no model loaded".to_string())?;
        // A generic transformer keeps layers `[0, cut)` and the rest leaves with the link.
        // Any other backend declines.
        // The graphs kept between requests are for the serial decode of this model as it stands.
        #[cfg(feature = "gpu")]
        if !s.kept_graphs.is_empty() {
            s.kept_graphs.clear();
            s.model.note_graphs_kept(None);
            s.model.invalidate_graph_state();
        }
        let taken: BoxedModelBackend = std::mem::replace(&mut s.model, Box::new(TakenBackend));
        match taken.take_generic() {
            Ok(model) => {
                match crate::inference::engine::pipeline_head::PipelineHeadBackend::connect(
                    model, addr, cut,
                ) {
                    Ok(mut head) => {
                        // The boundaries narrow as the measured link needs, within the level.
                        // A lossy form is calibrated on the text of the quality harness.
                        use crate::inference::engine::pipeline_head::calibration_key;
                        use crate::inference::generic_transformer::routing_calibration as harness;
                        let ids = harness::calibration_prompt(&s.tokenizer);
                        let model = format!("{}:{}", s.name, s.file_size);
                        let fidelity = self.config.fidelity;
                        let key = calibration_key(&model, chain, fidelity);
                        head.size_boundaries(fidelity, ids, key);
                        let pending = head.calibration_pending();
                        s.model = Box::new(head);
                        if let Some(id) = pending {
                            self.calibrate_boundaries_between_requests(id);
                        }
                        Ok(())
                    }
                    Err((model, e)) => {
                        s.model = Box::new(GenericBackend(*model));
                        Err(e.to_string())
                    }
                }
            }
            Err(other) => {
                s.model = other;
                Err("this model cannot be a pipeline head".to_string())
            }
        }
    }

    /// The name of the loaded model's base device: "cuda" or "cpu".
    pub async fn get_device_name(&self) -> String {
        if self.listing().on_cuda {
            "cuda".to_string()
        } else {
            "cpu".to_string()
        }
    }

    /// The portion of the model size whose layers run on a card, for the PROCESSOR field.
    pub async fn get_gpu_portion_size(&self) -> u64 {
        self.listing().gpu_portion
    }

    /// Get model size in bytes (actual GGUF file size)
    pub async fn get_model_size(&self) -> u64 {
        self.listing().file_size
    }

    /// What the listings report of the loaded model.
    ///
    /// The figures are read from the model when no request holds it, and kept.
    /// While a request holds it, the figures kept from the last reading are returned.
    /// A listing never waits for a request.
    pub(crate) fn listing(&self) -> ModelListing {
        match self.model_state.try_lock() {
            Ok(guard) => {
                let listing = ModelListing::of(guard.as_ref(), self.config.context_length);
                drop(guard);
                *self.listing.lock().unwrap_or_else(|e| e.into_inner()) = listing.clone();
                listing
            }
            Err(_) => self
                .listing
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone(),
        }
    }

    /// Get model size in bytes without blocking (for sync contexts like stats monitoring)
    pub fn model_size_nonblocking(&self) -> u64 {
        // Use cached size to avoid lock contention during stats monitoring
        match self.cached_model_size.try_lock() {
            Ok(size) => *size,
            Err(_) => {
                // Fallback: try to get from model_state if cache lock fails
                match self.model_state.try_lock() {
                    Ok(state) => state.as_ref().map(|s| s.file_size).unwrap_or(0),
                    Err(_) => 0,
                }
            }
        }
    }

    /// Get actual GPU/CPU layer split info for the loaded model.
    /// Returns `(total_layers, Vec<LayerDistribution>)` or None if not loaded.
    pub async fn get_layer_distribution(
        &self,
    ) -> Option<(usize, Vec<crate::api::LayerDistribution>)> {
        self.listing().layers
    }
}

/// What the listings report of a loaded model, read from it while no request holds it.
#[derive(Clone, Debug, Default)]
pub(crate) struct ModelListing {
    pub(crate) file_size: u64,
    /// The context the model is served with, `None` with no model loaded.
    pub(crate) context_window: Option<usize>,
    /// Whether the base device is a card.
    pub(crate) on_cuda: bool,
    /// The bytes of the layers that run on a card.
    pub(crate) gpu_portion: u64,
    /// The formats the per-layer projections run in.
    pub(crate) running_format: Option<String>,
    /// The layer count and where the layers run.
    pub(crate) layers: Option<(usize, Vec<crate::api::LayerDistribution>)>,
}

impl ModelListing {
    /// The listing of `state`, served with the window `configured` asks for.
    pub(super) fn of(state: Option<&LoadedModelState>, configured: usize) -> Self {
        let Some(s) = state else {
            return Self::default();
        };
        Self {
            file_size: s.file_size,
            context_window: Some(params::effective_kv_window(
                s.context_length,
                configured,
                None,
            )),
            on_cuda: s.device.is_cuda(),
            gpu_portion: gpu_portion(s),
            running_format: s.model.running_format(),
            layers: Some(layer_distribution(s)),
        }
    }
}

/// The portion of the model size whose layers run on a card.
///
/// A model that reports the bytes each card holds gives their sum, at most the model size.
/// Its layer map keeps on the host the layers whose parts run on cards.
fn gpu_portion(s: &LoadedModelState) -> u64 {
    if let Some(cards) = s.model.card_residency().filter(|c| !c.is_empty()) {
        let held: u64 = cards.iter().map(|&(_, bytes)| bytes).sum();
        return held.min(s.file_size);
    }
    // What a client reads as the split between card and host, so it has to come from
    // where the LAYERS are and not from the base device. A model spread over several
    // cards keeps a CPU base device - that is how the hetero placement addresses the
    // host side - so asking the base device answers "entirely on the host" for a model
    // that is entirely on two cards, and every reader of `size_vram` is told the
    // opposite of the truth.
    let segs = s.model.device_layer_distribution();
    if segs.is_empty() {
        // A variant that publishes no map: the base device is all there is to go on.
        return if s.device.is_cuda() { s.file_size } else { 0 };
    }
    // Counted over the layers that reached a card, NOT summed over segments: a
    // tensor-parallel model publishes every card across the WHOLE layer range, because
    // each one holds a slice of every layer. Adding those segments up would report a
    // model twice its own size. A layer is on the GPU or it is not, so the question is
    // how many distinct layers are, and each is counted once.
    let mut on_gpu = vec![false; s.num_layers];
    for (dtype, _, start, end) in &segs {
        if dtype == "CPU" {
            continue;
        }
        for layer in (*start as usize)..=(*end as usize).min(s.num_layers.saturating_sub(1)) {
            on_gpu[layer] = true;
        }
    }
    let n = on_gpu.iter().filter(|held| **held).count() as u64;
    // Apportioned by layer count, the same way the topology view apportions it - the
    // two must not answer differently about one model.
    s.file_size.saturating_mul(n) / (s.num_layers.max(1)) as u64
}

/// The layer count of `s` and where its layers run.
fn layer_distribution(s: &LoadedModelState) -> (usize, Vec<crate::api::LayerDistribution>) {
    use crate::api::LayerDistribution;
    let total = s.num_layers;
    // A streamed placement keeps the weights every token reads, and as many routed
    // experts as fit, resident on the cards, and streams the rest from the host. Its
    // layers have no fixed device, so the honest report is the bytes resident on each
    // card - not a layer map that reads as the whole model living on the CPU. The host
    // remainder is left off: naming it as a device holding layers is what produced the
    // "everything on the CPU" misread in the first place.
    if let Some(cards) = s.model.card_residency() {
        if !cards.is_empty() {
            let last = (total.saturating_sub(1)) as u32;
            let distributions: Vec<LayerDistribution> = cards
                .into_iter()
                .map(|(ordinal, bytes)| {
                    LayerDistribution::new("CUDA".to_string(), ordinal, 0, last, bytes)
                })
                .collect();
            return (total, distributions);
        }
    }
    // Prefer the model's REAL per-layer device map (the multi-GPU /
    // CPU hetero split). Previously this reported EVERY layer on the
    // primary device (`s.device`), so the GUI topology showed a
    // 2-GPU model entirely on GPU0 - the long-standing bug.
    // Placement comes from the plan, not from the model type: GenericHetero,
    // the tensor-parallel path and DeepSeek each read back the device their
    // layers were loaded onto. A variant with no map at all falls through to the single-entry
    // heuristic below.
    let segs: Vec<(String, usize, u32, u32)> = s.model.device_layer_distribution();
    let distributions: Vec<LayerDistribution> = if segs.is_empty() {
        // Fallback (non-GenericHetero variants): single entry on the
        // primary device, as before.
        let dtype = if s.device.is_cuda() { "CUDA" } else { "CPU" };
        vec![LayerDistribution::new(
            dtype.to_string(),
            0,
            0,
            (total.saturating_sub(1)) as u32,
            s.file_size,
        )]
    } else {
        // Apportion the model's on-disk size across segments by layer
        // count (approximate - ignores embed/lm-head weight - but a
        // faithful device MAP, which is what the topology view needs).
        let total_layers = (total.max(1)) as u64;
        segs.into_iter()
            .map(|(dtype, did, start, end)| {
                let n = (end - start + 1) as u64;
                let mem = s.file_size.saturating_mul(n) / total_layers;
                LayerDistribution::new(dtype, did, start, end, mem)
            })
            .collect()
    };
    (total, distributions)
}

/// The bytes of each layer `blk.i` of a file, its tensors summed.
/// The draft blocks stored after the layers are left out.
fn block_bytes(content: &crate::tensor::quantized::gguf_file::Content) -> Vec<u64> {
    let mut layer_bytes = Vec::new();
    for (name, info) in &content.tensor_infos {
        let Some(idx) = name
            .strip_prefix("blk.")
            .and_then(|r| r.split_once('.'))
            .and_then(|(i, _)| i.parse::<usize>().ok())
        else {
            continue;
        };
        if layer_bytes.len() <= idx {
            layer_bytes.resize(idx + 1, 0);
        }
        layer_bytes[idx] += info.size_in_bytes() as u64;
    }
    let layers = content
        .metadata
        .get("general.architecture")
        .and_then(|a| a.to_string().ok())
        .and_then(|a| crate::inference::generic_transformer::model_layer_count(content, a));
    if let Some(n) = layers {
        layer_bytes.truncate(n);
    }
    layer_bytes
}

/// The last position's row of `logits` `[1, seq, vocab]`, on the host in f32.
fn last_row_on_host(logits: &Tensor) -> crate::tensor::Result<Vec<f32>> {
    let seq = logits.dim(1)?;
    // MEMORY: bounded by 1 row of logits: the row is cut on its device before the copy.
    logits
        .narrow(1, seq.saturating_sub(1), 1)?
        .to_device(&Device::Cpu)?
        .to_dtype(crate::tensor::DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()
}

#[cfg(test)]
mod last_row_tests {
    use super::*;

    #[test]
    fn the_last_row_equals_that_row_of_the_whole_copy() {
        let (seq, vocab) = (5usize, 7usize);
        let values: Vec<f32> = (0..seq * vocab).map(|i| i as f32 * 0.25 - 3.0).collect();
        let logits = Tensor::from_vec_f32(values.clone(), (1, seq, vocab)).unwrap();
        let whole = logits.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(
            last_row_on_host(&logits).unwrap(),
            whole[(seq - 1) * vocab..]
        );
    }
}
