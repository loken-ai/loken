use crate::inference::engine::decode_step::{
    pld_verify_commit, resolve_gen_params, sample_row_sync, spec_draft_lockstep, ResolvedGenParams,
    StopTracker, StreamDetokenizer,
};
use crate::inference::engine::model_backend::{
    BoxedModelBackend, ContinuousBackend, GenericBackend, GenericVisionBackend, MoondreamBackend,
    TakenBackend,
};
use crate::inference::engine::InferenceEngine;
use crate::inference::generic_transformer::GenericHeteroTransformer;
use crate::inference::model::moondream::quantized as moondream;
use crate::inference::sample::token_sampling::{LogitsProcessor, Sampling};
use crate::tensor::quantized::gguf_file;
use crate::tensor::{Device, Tensor};
use anyhow::{anyhow, Result as AnyResult};
use memmap2::Mmap;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Once};
use tokenizers::Tokenizer;
use tokio::sync::Mutex;
use tracing::{debug, error, info, trace, warn};

/// Rows a chunk takes on the paths that do not size their chunks from the cards' memory: the
/// batched lanes, the sequence worker, the spliced and codec prompts, and the reserves of the
/// placements outside the LLM load.
/// The LLM prefill sizes its chunk from the measured free memory and bytes per row (see
/// `model_backend::adaptive_prefill_chunk`).
pub(crate) const PREFILL_CHUNK_TOKENS: usize = 512;

/// Reserved sessions-table key for the single in-memory "resident KV" snapshot
/// (the token sequence currently in the model's KV cache). Used by the ollama-style
/// GLOBAL prompt cache: a request WITHOUT a session_id reuses the common prefix of
/// this resident sequence (in-memory only - never persisted to disk; see
/// project_prompt_cache_privacy). Updated after every request so it always mirrors
/// what is actually resident. Disable for multi-tenant privacy with
/// a vision request (the cross-tenant timing side-channel that
/// session-gating otherwise prevents).
pub(crate) const GLOBAL_PROMPT_CACHE_KEY: &str = "__loken_global_resident_kv__";

/// Adaptive prefill compute-batch memory. After the OOM-adaptive prefill finds
/// a chunk size that fits the loaded model on this hardware, it is remembered
/// here so subsequent requests start at the known-good size instead of paying
/// the full 512->256->...->fit shrink ladder every time (each rung replays the whole
/// prefill - a real per-request cost on a near-full 2-GPU / co-resident model).
/// 0 = "no adaptation yet, start at the default". The engine serves one model
/// and serializes forwards through the model lock, so a single global is correct;
/// it is reset on model load so a freshly loaded (possibly larger-headroom) model
/// starts fresh. Worst case if stale: one extra successful prefill at a slightly
/// smaller-than-necessary chunk, never an OOM.
pub(crate) static ADAPTIVE_PREFILL_CHUNK: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Free card bytes when the request that shrank [`ADAPTIVE_PREFILL_CHUNK`] began: the remembered
/// chunk stands only until the cards hold more than that by what the larger chunk needs.
pub(crate) static ADAPTIVE_PREFILL_FREE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Reset the adaptive prefill chunk memory (called on model load/unload).
pub(crate) fn reset_adaptive_prefill_chunk() {
    ADAPTIVE_PREFILL_CHUNK.store(0, std::sync::atomic::Ordering::Relaxed);
    ADAPTIVE_PREFILL_FREE.store(0, std::sync::atomic::Ordering::Relaxed);
}
mod params;
pub use params::*;
mod image_cache;
pub(crate) use image_cache::ImageEmbedCache;
mod load;
pub(crate) use load::*;

impl LoadedModelState {
    /// QuantizedMoondream-aware forward: uses captured CUDA graph for
    /// single-token decode when available, falls back to plain forward
    /// otherwise. For all other variants delegates to
    /// ModelBackend::forward unchanged.
    ///
    /// step/N: graph capture dispatch. Capture happens after
    /// `MOONDREAM_GRAPH_WARMUP` decode tokens to let stable buffers
    /// get exercised + warmed.
    pub fn forward(&mut self, x: &Tensor, pos: usize) -> crate::tensor::Result<Tensor> {
        // Plain forward for non-moondream variants OR for prefill (seq>1).
        let is_moondream = self.model.is_moondream();
        let seq = x.dim(1).unwrap_or(1);
        if !is_moondream || seq > 1 {
            return self.model.forward(x, pos);
        }
        #[cfg(feature = "gpu")]
        return self.forward_moondream_graph(x, pos);
        #[cfg(not(feature = "gpu"))]
        return self.model.forward(x, pos);
    }

    /// Moondream CUDA-graph capture/replay decode path (CUDA-only). On
    /// non-CUDA builds the caller falls back to the plain forward.
    #[cfg(feature = "gpu")]
    fn forward_moondream_graph(&mut self, x: &Tensor, pos: usize) -> crate::tensor::Result<Tensor> {
        // Only CUDA gets graph capture.
        let cuda_dev = match self.device.as_cuda_device() {
            Ok(d) => d,
            _ => return self.model.forward(x, pos),
        };
        const MOONDREAM_GRAPH_WARMUP: u32 = 3;
        // MEMORY: bounded by 1 token id.
        let token: u32 = x.flatten_all()?.to_vec1::<u32>()?[0];

        // Step 1: ensure input_buf + set token
        {
            let m = self.model.moondream_mut().expect("moondream backend");
            m.text_model().ensure_input_buf(&self.device)?;
            m.text_model().set_input_id(token)?;
        }

        // Step 2: if captured graph exists, launch + read logits
        if self.moondream_graph.is_some() {
            let stream = cuda_dev.cuda_stream();
            let launch_res = self.moondream_graph.as_ref().unwrap().graph.launch();
            match launch_res {
                Ok(()) => {
                    let _ = stream.synchronize();
                    let m = self.model.moondream_mut().expect("moondream backend");
                    if let Some(logits) = m.text_model().logits_buf() {
                        return Ok(logits.clone());
                    }
                    warn!("moondream graph replay: logits_buf missing; clearing graph");
                    self.moondream_graph = None;
                }
                Err(e) => {
                    warn!("moondream graph replay failed: {e:?}; clearing graph");
                    self.moondream_graph = None;
                }
            }
        }

        // Step 3: pre-warmup forwards (use input_buf so all subsequent
        // ops bind to its device pointer).
        self.moondream_decode_count = self.moondream_decode_count.saturating_add(1);
        let input_buf = {
            let m = self.model.moondream_mut().expect("moondream backend");
            m.text_model().input_buf().unwrap().clone()
        };
        if self.moondream_decode_count < MOONDREAM_GRAPH_WARMUP {
            return self.model.forward(&input_buf, pos);
        }

        // Step 4: capture attempt.
        let stream = cuda_dev.cuda_stream();
        if let Err(e) = crate::tensor::cuda_ext::begin_capture(&stream) {
            warn!("moondream begin_capture failed: {e:?}");
            return self.model.forward(&input_buf, pos);
        }
        let fwd_res = self.model.forward(&input_buf, pos);
        let cap_res = crate::tensor::cuda_ext::end_capture(&stream);
        match (fwd_res, cap_res) {
            (Ok(logits), Ok(Some(graph))) => {
                let nc = graph.num_nodes().unwrap_or(0);
                // DEFENSE IN DEPTH: never store (and thus never replay) an
                // empty graph - a 0-node capture means the forward recorded no
                // work, so replaying it would freeze the logits buffer ->
                // constant-token output. Re-run the forward EAGERLY (capture
                // mode only records; the returned `logits` were never
                // computed) and stay on the plain decode path.
                if nc == 0 {
                    warn!("moondream CUDA graph captured 0 nodes; discarding and falling back to eager decode");
                    drop(graph);
                    return self.model.forward(&input_buf, pos);
                }
                tracing::info!("🟦 moondream CUDA graph captured ({} nodes)", nc);
                let _ = graph.upload();
                self.moondream_graph = Some(MoondreamGraphState { graph });
                Ok(logits)
            }
            (Ok(_), _) => {
                // A capture only records: the logits it returned were never computed.
                warn!("moondream capture produced no graph; running the forward eagerly");
                self.model.forward(&input_buf, pos)
            }
            (Err(e), _) => Err(e),
        }
    }
}

/// The language inference engine
/// Engine-pure timing of the most recent completed stream. Used by
/// `/api/generate` stream handler to emit accurate `eval_duration` in
/// the final NDJSON chunk so lokprof can compute decode tok/s
/// symmetrically with Ollama.
///
/// `eval_duration_ns` measures only the compute work (forward + sample)
/// inside the decode loop; it EXCLUDES time inside `stream_token` (which
/// covers tokenizer decode + `blocking_send` back-pressure). Without this
/// exclusion, eval_duration would be wall-clock-from-engine-thread,
/// which is asymmetric with Ollama's kernel-only reporting.
#[derive(Debug, Clone)]
pub struct StreamStats {
    pub eval_count: u64,
    pub eval_duration_ns: u64,
    /// Prompt positions the model read for the request.
    /// The positions the cache served are in `cached_prompt_tokens`.
    pub prompt_eval_count: u64,
    pub prompt_eval_duration_ns: u64,
    pub total_duration_ns: u64,
    /// Prompt tokens served from the resident KV rather than prefilled.
    pub cached_prompt_tokens: u64,
    pub finish_reason: FinishReason,
    /// The whole sequence, prompt and completion, for Ollama's `context`; empty on
    /// the paths that do not keep it.
    pub context_tokens: Vec<u32>,
}

/// The figures of the streams that ended, each kept for the request that streamed it.
/// A request is known by its probe, and a request without a probe by its absence.
/// The figures of a request nobody reads leave once its probe is gone.
#[derive(Default)]
pub struct StatsSlot(std::sync::Mutex<Vec<KeptStats>>);

/// The figures of a stream, with the request that streamed it.
type KeptStats = (
    Option<std::sync::Weak<crate::request_metrics::RequestProbe>>,
    StreamStats,
);

impl StatsSlot {
    /// Whether `key` names the request `probe`.
    fn names(
        key: &Option<std::sync::Weak<crate::request_metrics::RequestProbe>>,
        probe: Option<&Arc<crate::request_metrics::RequestProbe>>,
    ) -> bool {
        match (key, probe) {
            (None, None) => true,
            (Some(w), Some(p)) => std::ptr::eq(w.as_ptr(), Arc::as_ptr(p)),
            _ => false,
        }
    }

    /// Keeps `stats` for the request `probe`, in place of what it kept for it before.
    pub fn publish(
        &self,
        probe: Option<&Arc<crate::request_metrics::RequestProbe>>,
        stats: StreamStats,
    ) {
        let mut kept = self.0.lock().unwrap_or_else(|e| e.into_inner());
        kept.retain(|(key, _)| {
            !Self::names(key, probe) && key.as_ref().is_none_or(|w| w.strong_count() > 0)
        });
        kept.push((probe.map(Arc::downgrade), stats));
    }

    /// Takes the figures kept for the request `probe`, once.
    pub fn take(
        &self,
        probe: Option<&Arc<crate::request_metrics::RequestProbe>>,
    ) -> Option<StreamStats> {
        let mut kept = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let i = kept.iter().position(|(key, _)| Self::names(key, probe))?;
        Some(kept.swap_remove(i).1)
    }
}

#[cfg(test)]
mod stats_slot_tests {
    use super::*;
    use crate::request_metrics::RequestProbe;

    fn ended(eval_count: u64, finish_reason: FinishReason) -> StreamStats {
        StreamStats {
            eval_count,
            eval_duration_ns: 0,
            prompt_eval_count: 0,
            prompt_eval_duration_ns: 0,
            total_duration_ns: 0,
            cached_prompt_tokens: 0,
            finish_reason,
            context_tokens: Vec::new(),
        }
    }

    /// A stream its client left keeps its figures for itself: the next stream to end reads
    /// its own, or none, never the other request's.
    #[test]
    fn a_stream_reads_its_own_figures_and_never_another_requests() {
        let slot = StatsSlot::default();
        let (left, next) = (
            Arc::new(RequestProbe::default()),
            Arc::new(RequestProbe::default()),
        );
        slot.publish(Some(&left), ended(3, FinishReason::Disconnect));
        assert!(
            slot.take(Some(&next)).is_none(),
            "the figures of the request that left"
        );
        slot.publish(Some(&next), ended(7, FinishReason::MaxTokens));
        let own = slot.take(Some(&next)).expect("its own figures");
        assert_eq!(
            (own.eval_count, own.finish_reason),
            (7, FinishReason::MaxTokens)
        );
        assert!(slot.take(Some(&next)).is_none(), "taken once");
    }

    /// The figures of a request whose probe is gone leave at the next publish.
    #[test]
    fn the_figures_of_a_request_nobody_reads_leave_with_its_probe() {
        let slot = StatsSlot::default();
        let gone = Arc::new(RequestProbe::default());
        slot.publish(Some(&gone), ended(3, FinishReason::Disconnect));
        drop(gone);
        slot.publish(None, ended(1, FinishReason::Eos));
        assert_eq!(slot.0.lock().unwrap().len(), 1);
    }
}

/// How an image is cut into patches for a model that splices images into its text stream.
pub(crate) const QWEN35_IMAGE_PREPROC:
    crate::inference::media::image_processor::Qwen35VisionPreproc =
    crate::inference::media::image_processor::Qwen35VisionPreproc {
        patch_size: 16,
        merge_size: 2,
        temporal: 2,
        channels: 3,
        shortest_edge: 65536,
        longest_edge: 1_000_000,
    };

pub struct LlmEngine {
    config: InferenceConfig,
    model_state: Arc<Mutex<Option<LoadedModelState>>>,
    /// Draft-model speculative decoding: an optional nested engine holding
    /// a small same-vocab drafter (e.g. qwen3:0.6b for qwen3:8b). Lazily loaded
    /// when a drafter is configured for the target. The
    /// drafter forwards K cheap tokens per cycle which the target batch-verifies
    /// in one forward (reads target weights ONCE) - amortizes the weight-GEMV
    /// DRAM wall (perf-confirmed 83% of CPU decode). Boxed to break the recursive
    /// type; `Arc<Mutex>` so the lazy load is interior-mutable behind `&self`.
    draft_engine: Arc<Mutex<Option<Arc<LlmEngine>>>>,
    /// The disk tier under the KV snapshots, when the configuration names a directory.
    kv_disk: Option<Arc<crate::inference::cache::kv_disk::KvDiskStore>>,
    /// The on-disk cache of decode states for a model that keeps one, when the configuration
    /// names a directory.
    state_cache: Option<Arc<crate::inference::cache::state_disk::StateStore>>,
    last_error: Arc<Mutex<Option<String>>>,
    cached_model_size: Arc<Mutex<u64>>,
    /// What the listings report of the loaded model, kept from its last reading.
    listing: Arc<std::sync::Mutex<query::ModelListing>>,
    /// Session-persistent KV cache tracking. A single model has a single live
    /// KV cache, so only one session can be "resident" at a time - the map
    /// acts as a lookup (is the current cache yours?). When session_id
    /// changes the cache is effectively reset by the next `forward(_, 0)`.
    sessions: Arc<Mutex<HashMap<String, SessionState>>>,
    /// Slot for the most recent completed stream's pure-compute timing.
    /// Engine writes when the streaming task finishes; HTTP handler reads
    /// and includes in the stream final chunk.
    last_stream_stats: Arc<StatsSlot>,
    /// Lazily-built text-embedding model for `/v1/embeddings` & `/api/embed`,
    /// loaded from this engine's own GGUF on first request (cached behind `&self`).
    embedding_model: Arc<Mutex<Option<Arc<crate::inference::model::embedding::EmbeddingModel>>>>,
    /// The text-image pair this engine serves in place of a language model, when its
    /// checkpoint is one.
    dual_encoder:
        Arc<std::sync::Mutex<Option<Arc<crate::inference::model::clip::pair::DualEncoder>>>>,
    /// The encoder-decoder this engine serves in place of a language model, when its
    /// checkpoint is one.
    text_to_text: Arc<std::sync::Mutex<Option<Arc<text_to_text::Served>>>>,
    /// Requests admitted and not yet finished.
    active: Arc<std::sync::atomic::AtomicUsize>,
    /// What the requests so far say about serial or batched serving.
    batching: Arc<batching::Batching>,
    /// What this engine measured of its own prompt reads and of hand-overs from peers.
    handover_rates: Arc<handover_rate::HandoverRates>,
    /// The drafter chosen for the loaded target (`None` = not decided yet).
    drafter_choice: Arc<std::sync::Mutex<Option<Option<String>>>>,
    /// What the cycles with the current drafter taught about the best draft length.
    draft_length: Arc<std::sync::Mutex<crate::inference::engine::decode_step::DraftLength>>,
    /// What the prompt-lookup verifies of earlier requests cost against plain steps.
    pld_cost: Arc<std::sync::Mutex<crate::inference::engine::decode_step::PldCost>>,
    /// The answers this model wrote, which draft the requests that repeat them.
    suffix_index: crate::inference::serve::suffix_index::SharedSuffixIndex,
    /// Where a load reports what it has read, when the caller wants to see it.
    load_report: Arc<std::sync::Mutex<Option<crate::inference::serve::progress::SharedProgressFn>>>,
    /// The loaded model as `place::reclaim` lists it, while it is loaded.
    kept_memory: Arc<std::sync::Mutex<Option<Arc<kept_memory::ModelHolder>>>>,
    /// The context the last load planned the quantised caches at, in positions; 0 for none.
    planned_kv: Arc<std::sync::atomic::AtomicUsize>,
    /// The most card bytes a prefill forward of the model was measured to keep live per row,
    /// over its loads; 0 before one was measured.
    prefill_row_bytes: Arc<std::sync::atomic::AtomicU64>,
    /// Pace tracking: decode rate, expected end times for running requests.
    pace: std::sync::Arc<pace::Pace>,
    /// What a routing ask reads of the caches without waiting for the model.
    held_view: stream::HeldSlot,
}

impl InferenceEngine for LlmEngine {
    fn new() -> Self {
        Self {
            config: InferenceConfig::default(),
            model_state: Arc::new(Mutex::new(None)),
            draft_engine: Arc::new(Mutex::new(None)),
            kv_disk: None,
            state_cache: None,
            last_error: Arc::new(Mutex::new(None)),
            cached_model_size: Arc::new(Mutex::new(0)),
            listing: Default::default(),
            sessions: Arc::new(Mutex::new(HashMap::new())),
            last_stream_stats: Arc::default(),
            embedding_model: Arc::new(Mutex::new(None)),
            dual_encoder: Arc::default(),
            text_to_text: Arc::default(),
            active: Arc::default(),
            batching: Arc::default(),
            handover_rates: Arc::default(),
            drafter_choice: Arc::default(),
            load_report: Arc::default(),
            kept_memory: Arc::default(),
            planned_kv: Arc::default(),
            prefill_row_bytes: Arc::default(),
            draft_length: Arc::default(),
            pld_cost: Arc::default(),
            suffix_index: crate::inference::serve::suffix_index::shared(),
            pace: Default::default(),
            held_view: Arc::default(),
        }
    }

    fn execute(&self, inputs: Vec<Tensor>) -> Result<Vec<Tensor>, Box<dyn std::error::Error>> {
        // Basic pass-through implementation (to be expanded)
        Ok(inputs)
    }
}

/// Streaming-detok char-boundary guard: returns the suffix of `s` from byte `from`,
/// backed off to the nearest char boundary <= `from`. A multi-token commit (PLD /
/// spec-decode) can COMPLETE a multi-byte char (e.g. an emoji) whose bytes differ
/// from the previous step's partial decode, landing `from` INSIDE a char in the new
/// cumulative string - a raw `s[from..]` slice then panics. Used by every incremental
/// stream-decode site.
/// The tokens of a prompt, special tokens added as the tokenizer adds them. A prompt that
/// already opens with the special token the tokenizer leads with, as one rendered by a chat
/// template that writes its BOS, keeps a single one.
pub(crate) fn encode_prompt(
    tokenizer: &tokenizers::Tokenizer,
    prompt: &str,
) -> tokenizers::Result<tokenizers::Encoding> {
    let encoding = tokenizer.encode(prompt, true)?;
    let ids = encoding.get_ids();
    let doubled = ids.len() >= 2
        && ids[0] == ids[1]
        && tokenizer
            .get_added_tokens_decoder()
            .get(&ids[0])
            .is_some_and(|t| t.special);
    if doubled {
        return tokenizer.encode(prompt, false);
    }
    Ok(encoding)
}

impl LlmEngine {
    /// Create new engine with config
    pub fn with_config(config: InferenceConfig) -> Self {
        Self {
            kv_disk: open_kv_disk(&config),
            state_cache: open_state_cache(&config),
            config,
            model_state: Arc::new(Mutex::new(None)),
            draft_engine: Arc::new(Mutex::new(None)),
            last_error: Arc::new(Mutex::new(None)),
            cached_model_size: Arc::new(Mutex::new(0)),
            listing: Default::default(),
            sessions: Arc::new(Mutex::new(HashMap::new())),
            last_stream_stats: Arc::default(),
            embedding_model: Arc::new(Mutex::new(None)),
            dual_encoder: Arc::default(),
            text_to_text: Arc::default(),
            active: Arc::default(),
            batching: Arc::default(),
            handover_rates: Arc::default(),
            drafter_choice: Arc::default(),
            load_report: Arc::default(),
            kept_memory: Arc::default(),
            planned_kv: Arc::default(),
            prefill_row_bytes: Arc::default(),
            draft_length: Arc::default(),
            pld_cost: Arc::default(),
            suffix_index: crate::inference::serve::suffix_index::shared(),
            pace: Default::default(),
            held_view: Arc::default(),
        }
    }

    /// Takes the compute-only figures of the stream of the request `probe`, once it ended.
    /// The stream handlers read the answer's `eval_duration` and finish reason from them.
    pub fn take_stream_stats(
        &self,
        probe: Option<&Arc<crate::request_metrics::RequestProbe>>,
    ) -> Option<StreamStats> {
        self.last_stream_stats.take(probe)
    }

    fn stream_stats_slot(&self) -> Arc<StatsSlot> {
        self.last_stream_stats.clone()
    }

    /// Pace tracking: decode rate and expected end times for running requests.
    pub fn pace(&self) -> &pace::Pace {
        &self.pace
    }

    /// The tokens a request with the limit `max_tokens` is expected to write, as the model
    /// manager counts them: the limit, the mean of the model's answers under it, else what the
    /// rate meter expects. Its caches take them beside the prompt before the prefill.
    pub(crate) fn answer_tokens(&self, max_tokens: Option<usize>) -> usize {
        crate::api::handlers::request_tokens(
            max_tokens.map(|n| n as u64),
            self.pace.kept().mean_answer_tokens(),
            crate::distributed::rate_meter::expected_output_tokens(&self.config.model_id),
        )
        .map_or(0, |tokens| tokens.ceil() as usize)
    }

    /// The models in the store whose ordinary vocabulary is the target's and whose file is
    /// smaller, smallest first, each with what it asks of one card.
    /// Every piece sits at the same id on both sides, so each can draft for the target.
    fn drafter_candidates(
        &self,
        target: &std::path::Path,
        target_size: u64,
    ) -> Vec<(String, crate::inference::place::room::DrafterNeed)> {
        let Some(want) = discover::gguf_vocabulary_hash(target) else {
            return Vec::new();
        };
        let mut found: Vec<(u64, String, std::path::PathBuf)> = self
            .store_models()
            .into_iter()
            .filter(|(_, path)| path.as_path() != target)
            .filter_map(|(tag, path)| {
                let size = std::fs::metadata(&path).ok()?.len();
                (size < target_size && discover::gguf_vocabulary_hash(&path) == Some(want))
                    .then_some((size, tag, path))
            })
            .collect();
        found.sort();
        found
            .into_iter()
            .filter_map(|(_, tag, path)| {
                let needs = loading::card_needs(&path)?;
                let need = crate::inference::place::room::DrafterNeed {
                    whole: needs.whole,
                    layers: needs.layers,
                };
                Some((tag, need))
            })
            .collect()
    }

    /// Decides, before the target is placed, whether it may get a drafter, and holds room
    /// for the one it takes.
    ///
    /// Drafting pays where verification is far dearer than drafting, which is a target
    /// spilling layers to the host, where each token reads gigabytes over the bus; on the cards
    /// verify costs about what drafting saves.
    ///
    /// A target whose layers the cards cannot hold, each card keeping its reserve, spills.
    /// A hold moves more of its layers to the host, and every plain step then reads more host
    /// bytes.
    /// A hold pays only when a verify commits more tokens than those host bytes grow.
    /// The tokens a verify commits are the draft length's own expectation, its prior while the
    /// pair has drafted nothing.
    /// The candidate whose hold grows the host bytes least is held when it pays, by
    /// `room::choose_hold`.
    /// Otherwise the candidates wait for the room the placed target leaves.
    /// Nothing is loaded here.
    fn plan_drafter(&self, target: &std::path::Path, target_size: u64) -> Option<PlannedDrafter> {
        use crate::inference::place::room::{self, DrafterHold};
        *self
            .drafter_choice
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(None);
        let model = &self.config.model_id;
        let gb = |b: u64| b as f64 / 1e9;
        let need = loading::card_needs(target)?.layers;
        let cards = room::card_rooms_for(&self.config.model_id);
        let alone = need.spill(&cards);
        if alone == 0 {
            info!(
                "spec-decode: {model} sits on the cards ({:.2} GB, {:.2} GB kept a card); no drafter",
                gb(need.bytes),
                gb(need.per_card)
            );
            return None;
        }
        let candidates = self.drafter_candidates(target, target_size);
        if candidates.is_empty() {
            info!(
                "spec-decode: {model} spills {:.2} GB to the host; no smaller model in the store shares its vocabulary",
                gb(alone)
            );
            return None;
        }
        let expected = self
            .draft_length
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .expected_per_verify();
        let needs: Vec<_> = candidates.iter().map(|(_, n)| *n).collect();
        let (chosen, verdicts) = room::choose_hold(need, &needs, &cards, expected);
        let verdict = |((id, _), hold): (&(String, room::DrafterNeed), &DrafterHold)| {
            match *hold {
            DrafterHold::TargetFits => format!("{id}: the target sits on the cards"),
            DrafterHold::NotWhole { room } => format!(
                "{id}: its layers need more than the {:.2} GB the fastest card offers",
                gb(room)
            ),
            DrafterHold::Held {
                card,
                bytes,
                pushed,
                ..
            } => format!(
                "{id} would hold {:.2} GB on card {} and push {:.2} GB more to the host, the host bytes of a step times {:.2}",
                gb(bytes),
                card.map_or_else(|| "none".to_string(), |c| c.to_string()),
                gb(pushed),
                hold.host_ratio().unwrap_or(1.0)
            ),
        }
        };
        let said: Vec<String> = candidates.iter().zip(&verdicts).map(verdict).collect();
        let held = chosen.and_then(|n| match verdicts[n] {
            DrafterHold::Held { bytes, .. } => Some((n, room::hold(DRAFTER_DEMAND, bytes))),
            _ => None,
        });
        info!(
            "spec-decode: {model} spills {:.2} GB to the host; a verify is expected to commit {expected:.2} tokens; {}; {}",
            gb(alone),
            said.join("; "),
            match &held {
                Some((n, _)) => format!("{} is held", candidates[*n].0),
                None => "no hold, a drafter takes only the room the placed target leaves"
                    .to_string(),
            }
        );
        Some(PlannedDrafter {
            candidates,
            reserve: need.per_card,
            held,
        })
    }

    /// Once the target is placed: the first planned drafter the cards take beside it loads
    /// when the target spilled to the host, its backend verifies a draft in one forward, and
    /// the drafter shares its vocabulary; otherwise nothing is loaded.
    ///
    /// A drafter is taken only in room the placed target leaves, by `room::choose_drafter`.
    async fn load_planned_drafter(&self, planned: Option<PlannedDrafter>) {
        use crate::inference::place::room::{self, DrafterFit};
        let Some(PlannedDrafter {
            candidates,
            reserve,
            held,
        }) = planned
        else {
            return;
        };
        // The drafter's own placement must see the held room, not the demand holding it.
        let held = held.map(|(n, lease)| {
            drop(lease);
            n
        });
        let (spills, verifies) =
            self.model_state
                .lock()
                .await
                .as_ref()
                .map_or((false, false), |s| {
                    let spills = s
                        .model
                        .device_layer_distribution()
                        .iter()
                        .any(|(dev, ..)| dev == "CPU");
                    (spills, s.model.capabilities().pld)
                });
        if !spills {
            return;
        }
        if !verifies {
            info!(
                "spec-decode: {} cannot verify a draft in one forward; no drafter",
                self.config.model_id
            );
            return;
        }
        let model = &self.config.model_id;
        let gb = |b: u64| b as f64 / 1e9;
        let cards = room::card_rooms_for(&self.config.model_id);
        let needs: Vec<_> = candidates.iter().map(|(_, n)| n.whole).collect();
        let (chosen, verdicts) = match held {
            Some(n) => (Some(n), Vec::new()),
            None => room::choose_drafter(reserve, &needs, &cards),
        };
        let verdict = |((id, need), fit): (&(String, room::DrafterNeed), &DrafterFit)| match *fit {
            DrafterFit::NoRoom { room } => format!(
                "{id} needs {:.2} GB, more than the {:.2} GB a card leaves beside the target",
                gb(need.whole.whole()),
                gb(room)
            ),
            DrafterFit::Fits { card } => format!(
                "{id} takes {:.2} GB on card {} that the target leaves",
                gb(need.whole.whole()),
                card.map_or_else(|| "none".to_string(), |c| c.to_string())
            ),
        };
        if held.is_none() {
            let said: Vec<String> = candidates.iter().zip(&verdicts).map(verdict).collect();
            info!(
                "spec-decode: {model} spills to the host; {}{}",
                said.join("; "),
                if chosen.is_some() { "" } else { "; no drafter" }
            );
        }
        let Some((id, _)) = chosen.and_then(|n| candidates.into_iter().nth(n)) else {
            return;
        };
        // The drafter is placed like any model: the ladder puts it on the fastest card that
        // holds it, where its room was held or the card the choice above judged.
        let mut dcfg = self.config.clone();
        dcfg.model_id = id.clone();
        dcfg.disable_arc_layers = true;
        let nested = LlmEngine::with_config(dcfg);
        if let Err(e) = nested.load_model_only(Warmup::Ahead).await {
            warn!("spec-decode: drafter '{id}' failed to load: {e}; spec-decode OFF");
            return;
        }
        let same = match (
            self.tokenizer_fingerprint().await,
            self.vocab_size().await,
            nested.tokenizer_fingerprint().await,
            nested.vocab_size().await,
        ) {
            (Some(tf), Some(tv), Some(df), Some(dv)) => can_draft(tf, tv, df, dv),
            _ => false,
        };
        if !same {
            warn!("spec-decode: the drafter does not share the target's vocabulary; OFF");
            let _ = nested.unload().await;
            return;
        }
        info!(
            "{} spills to the host: {id} drafts for it",
            self.config.model_id
        );
        *self.draft_engine.lock().await = Some(Arc::new(nested));
        *self.draft_length.lock().unwrap_or_else(|e| e.into_inner()) = Default::default();
        *self
            .drafter_choice
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(Some(id));
    }

    /// Makes `drafter` draft for this engine until it is detached or the target reloads,
    /// in place of any drafter it had. The caller has checked that the two share a
    /// vocabulary. The draft length is learned afresh for the new pair.
    /// Why the loaded model can serve nothing more, if it cannot: a pipeline whose later
    /// segments are gone. `None` while a request holds the model.
    pub fn unusable(&self) -> Option<String> {
        let state = self.model_state.try_lock().ok()?;
        state.as_ref()?.model.unusable()
    }

    pub async fn attach_drafter(&self, id: String, drafter: Arc<LlmEngine>) {
        let previous = self.draft_engine.lock().await.replace(drafter);
        if let Some(previous) = previous {
            let _ = previous.unload().await;
        }
        *self
            .drafter_choice
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(Some(id));
        *self.draft_length.lock().unwrap_or_else(|e| e.into_inner()) = Default::default();
    }

    /// Stops speculative decoding for this engine and releases its drafter; returns which
    /// model it was.
    pub async fn detach_drafter(&self) -> Option<String> {
        let id = self.drafter_id();
        if let Some(drafter) = self.draft_engine.lock().await.take() {
            let _ = drafter.unload().await;
        }
        *self
            .drafter_choice
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(None);
        id
    }

    /// The draft length the cycles so far point to.
    pub fn draft_length(&self) -> usize {
        self.draft_length
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .next()
    }

    /// Hands the draft length the cost of the experts a draft adds that no card holds, as the
    /// model's routing and pace stand now. A model whose experts do not stream hands it nothing.
    pub(crate) fn learn_expert_cost(&self, model: &BoxedModelBackend) {
        let rows = crate::inference::engine::decode_step::VERIFY_ROWS;
        if let Some(secs) = model.expert_miss_secs(rows) {
            self.draft_length
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .set_expert_secs(secs);
        }
    }

    /// The most rows the head is asked to draft, `rows` being what the window carries: fewer
    /// where the experts a longer draft adds cost more than the tokens it commits.
    pub(crate) fn head_draft_rows(&self, rows: usize) -> usize {
        let length = self.draft_length.lock().unwrap_or_else(|e| e.into_inner());
        if length.knows_expert_cost() {
            rows.min(length.next().max(1))
        } else {
            rows
        }
    }

    /// Requests admitted and not yet finished.
    pub fn in_flight(&self) -> usize {
        self.active.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Returns once no request runs on this engine.
    pub async fn until_no_request(&self) {
        let active = self.active.clone();
        let _ = tokio::task::spawn_blocking(move || batching::wait_no_request(&active)).await;
    }

    /// Which model drafts for this one: chosen when the target loaded, or attached.
    pub fn drafter_id(&self) -> Option<String> {
        self.drafter_choice
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .flatten()
    }

    /// Whether a drafter is loaded and ready. It is loaded with the target, never here.
    pub async fn ensure_draft_loaded(&self) -> bool {
        self.draft_engine.lock().await.is_some()
    }

    /// Spec-decode: roll the drafter's KV cache back to `len` tokens (after a
    /// partial-accept reject), keeping it in lockstep with the verified target.
    pub fn draft_trim_kv(&self, len: usize) {
        if let Some(d) = self.draft_engine.blocking_lock().as_ref() {
            if let Some(s) = d.model_state.blocking_lock().as_mut() {
                match s.draft_mark.take() {
                    Some(mark) => {
                        if let Err(e) = mark.rewind(&mut *s.model, &s.device, len) {
                            warn!("drafter: state not cut back to {len} tokens: {e}");
                        }
                    }
                    None => s.model.trim_kv(len),
                }
            }
        }
    }

    /// Spec-decode: prefill the drafter with the prompt tokens, in the chunks its free memory
    /// affords, as a target prefills (a forward at pos 0 resets and fills its KV -> length =
    /// tokens.len()). Returns false on error. The drafter's recorded step is kept for this
    /// request while the prefill moved none of the buffers it reads, and dropped otherwise.
    pub fn draft_prefill(&self, tokens: &[u32]) -> bool {
        let g = self.draft_engine.blocking_lock();
        let d = match g.as_ref() {
            Some(d) => d,
            None => return false,
        };
        let mut sg = d.model_state.blocking_lock();
        let st = match sg.as_mut() {
            Some(s) => s,
            None => return false,
        };
        let x = match Tensor::new(tokens, &st.device).and_then(|t| t.unsqueeze(0)) {
            Ok(x) => x,
            Err(_) => return false,
        };
        #[cfg(feature = "gpu")]
        let kept = st.draft_graph.current(st.model.graph_generation());
        #[cfg(feature = "gpu")]
        {
            if kept {
                st.model.suspend_graph_captured();
            } else {
                drop_draft_graph(st);
            }
            st.draft_step = DraftStep::Undecided;
        }
        st.draft_primed = false;
        let prefilled = st.model.forward_prefill_chunked(&x, 0).is_ok();
        #[cfg(feature = "gpu")]
        if kept {
            if st.draft_graph.current(st.model.graph_generation()) {
                st.model.resume_graph_captured();
            } else {
                drop_draft_graph(st);
            }
        }
        prefilled
    }

    /// Whether a drafter step since the last call primed or recorded the drafter's step: the
    /// cycle it ran in paid that once, and its time is not what a cycle costs.
    pub fn draft_primed_take(&self) -> bool {
        let g = self.draft_engine.blocking_lock();
        let Some(d) = g.as_ref() else {
            return false;
        };
        let mut sg = d.model_state.blocking_lock();
        sg.as_mut()
            .is_some_and(|st| std::mem::take(&mut st.draft_primed))
    }

    /// Spec-decode: greedily draft `k` tokens. Feeds `first_token` at
    /// `start_pos` (drafter's own KV position), then each greedy argmax back in.
    /// Drafter KV advances by exactly `k`. Returns the k drafted tokens (or fewer
    /// on error). Greedy is correct for verify: the target re-samples every
    /// position, so the drafter only needs to PROPOSE the likely continuation.
    ///
    /// Acceptance-rate alignment: the target verify samples each position AFTER a
    /// repeat-penalty over its recent-token window. A drafter that argmaxes the RAW
    /// logits proposes tokens the penalised target will reject whenever a recent
    /// token is the raw winner - depressing the accept rate (measured 22% without
    /// this). So mirror the EXACT same penalty here: drafter step i penalises over
    /// `recent_tokens` extended with the tokens drafted so far (draft[0..i]), which
    /// is precisely the window the target sees at verify position i (the spec cycle
    /// does not touch recent_tokens between draft and verify). penalty<=1.0 -> no-op.
    pub fn draft_k(
        &self,
        first_token: u32,
        k: usize,
        start_pos: usize,
        recent_tokens: &[u32],
        repeat_penalty: f32,
        repeat_last_n: usize,
    ) -> Vec<u32> {
        let g = self.draft_engine.blocking_lock();
        let d = match g.as_ref() {
            Some(d) => d,
            None => return Vec::new(),
        };
        let mut sg = d.model_state.blocking_lock();
        let st = match sg.as_mut() {
            Some(s) => s,
            None => return Vec::new(),
        };
        st.draft_mark = draft_mark::DraftMark::take(&*st.model, start_pos);
        let penalise = repeat_penalty > 1.0 && repeat_last_n > 0;
        // Growing penalty window: target's recent tokens + drafts committed so far.
        let mut window: Vec<u32> = if penalise {
            recent_tokens.to_vec()
        } else {
            Vec::new()
        };
        let mut out = Vec::with_capacity(k);
        let mut tok = first_token;
        let mut pos = start_pos;
        for _ in 0..k {
            let logits = match drafter_step(st, tok, pos) {
                Ok(l) => l,
                Err(_) => break,
            };
            if let Some(mark) = st.draft_mark.as_mut() {
                mark.fed(tok);
            }
            // MEMORY: bounded by 1 row of logits.
            let mut v: Vec<f32> = match logits
                .flatten_all()
                .and_then(|t| t.to_dtype(crate::tensor::DType::F32))
                .and_then(|t| t.to_vec1())
            {
                Ok(v) => v,
                Err(_) => break,
            };
            if penalise {
                let s = window.len().saturating_sub(repeat_last_n);
                for &t in &window[s..] {
                    let i = t as usize;
                    if i < v.len() {
                        if v[i] > 0.0 {
                            v[i] /= repeat_penalty;
                        } else {
                            v[i] *= repeat_penalty;
                        }
                    }
                }
            }
            let am = v
                .iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &x)| {
                    if x > bv {
                        (i, x)
                    } else {
                        (bi, bv)
                    }
                })
                .0 as u32;
            out.push(am);
            if penalise {
                window.push(am);
            }
            tok = am;
            pos += 1;
        }
        out
    }

    /// Spec-decode: feed the drafter `token` at `pos` without drafting from it, so a drafter
    /// that fed all its tokens ends at the target's length. Nothing is cut back from this
    /// step, so its state is not marked.
    pub fn draft_advance(&self, token: u32, pos: usize) {
        let g = self.draft_engine.blocking_lock();
        let Some(d) = g.as_ref() else {
            return;
        };
        let mut sg = d.model_state.blocking_lock();
        let Some(st) = sg.as_mut() else {
            return;
        };
        st.draft_mark = None;
        let _ = drafter_step(st, token, pos);
    }

    /// Get the last error message from model loading
    /// Adapters attached to the loaded model, or nothing when none is loaded.
    pub async fn adapters(&self) -> Vec<String> {
        let guard = self.model_state.lock().await;
        guard
            .as_ref()
            .map(|s| s.model.adapters())
            .unwrap_or_default()
    }

    /// Replace the attached adapter set on the loaded model. Empty detaches everything.
    ///
    /// Runs on a blocking thread and holds the model lock, which is the same lock a generate
    /// takes: a swap therefore waits for the token in flight instead of rewriting weights
    /// under it. Sessions are dropped, because a KV cache holds the answers of the weights
    /// that produced it and keeping it would mix two models in one conversation.
    pub async fn set_adapters(
        &self,
        wanted: &[(String, f32)],
    ) -> Result<crate::inference::load::lora::AdapterReport, String> {
        let model_state = self.model_state.clone();
        let wanted: Vec<(String, f32)> = wanted.to_vec();
        let report = tokio::task::spawn_blocking(move || {
            let mut guard = model_state.blocking_lock();
            let state = guard
                .as_mut()
                .ok_or_else(|| "no model loaded".to_string())?;
            state.model.set_adapters(&wanted).map_err(|e| e.to_string())
        })
        .await
        .map_err(|e| e.to_string())??;
        self.sessions.lock().await.clear();
        Ok(report)
    }

    /// How many conversations have their prefix resident in the KV cache right now.
    /// One KV is resident, so the count is 0 or 1.
    /// It is the state a router would lose by sending the next turn elsewhere.
    pub async fn session_count(&self) -> usize {
        usize::from(self.holds_a_conversation().await)
    }

    /// Whether a conversation's prefix is resident in the key-value cache right now.
    ///
    /// One cache per model, so whichever request runs next owns it. A request that has
    /// declared it yields to interactive work is asking not to be the one that takes it,
    /// and this is what there is to take.
    pub async fn holds_a_conversation(&self) -> bool {
        self.sessions
            .lock()
            .await
            .get(GLOBAL_PROMPT_CACHE_KEY)
            .is_some_and(|s| !s.tokens.is_empty())
    }

    /// The rows of the sequence the resident key-value cache holds, 0 when it holds none, and
    /// how many of them a kept copy brings back to the conversation that wrote them.
    /// A request that shares fewer tokens with that sequence writes over the rest of its rows.
    pub fn resident_tokens(&self) -> (usize, usize) {
        self.routing_view()
            .map_or((0, 0), |v| v.resident_rows(std::time::Instant::now()))
    }

    /// What a routing ask reads of the caches: the view the last request left.
    /// A model loaded since no request ended has its view made here, when the model is free.
    /// `None` when no model is loaded.
    /// It never waits for the model.
    pub(crate) fn routing_view(&self) -> Option<Arc<stream::HeldView>> {
        let left = self
            .held_view
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let Ok(guard) = self.model_state.try_lock() else {
            return left;
        };
        let Some(state) = guard.as_ref() else {
            *self.held_view.lock().unwrap_or_else(|e| e.into_inner()) = None;
            return None;
        };
        if left.is_some() {
            return left;
        }
        if let Ok(sessions) = self.sessions.try_lock() {
            stream::refresh_held_view(
                &self.held_view,
                state,
                sessions.get(GLOBAL_PROMPT_CACHE_KEY),
            );
        }
        self.held_view
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub async fn get_last_error(&self) -> Option<String> {
        let err = self.last_error.lock().await;
        err.clone()
    }

    /// Clear the last error message
    pub async fn clear_last_error(&self) {
        let mut err = self.last_error.lock().await;
        *err = None;
    }

    /// Check if the loaded model is a vision model
    pub async fn is_vision_model(&self) -> bool {
        let guard = self.model_state.lock().await;
        guard.as_ref().is_some_and(|s| s.model.is_vision_model())
    }

    /// True iff the loaded model is qwen35moe WITH a vision ViT - the handler
    /// uses this to inject the `<|vision_start|><|image_pad|><|vision_end|>`
    /// marker into the prompt (qwen35 splices the ViT output at that token).
    pub async fn is_qwen35_vision(&self) -> bool {
        let guard = self.model_state.lock().await;
        guard.as_ref().is_some_and(|s| s.model.is_qwen35_vision())
    }

    /// Encode images and store embeddings for the next generation call.
    /// images: list of base64-encoded image strings
    pub async fn set_images(&self, images: &[String]) -> Result<(), Box<dyn std::error::Error>> {
        let model_state = self.model_state.clone();
        let images_owned: Vec<String> = images.to_vec();

        let result = tokio::task::spawn_blocking(move || -> AnyResult<()> {
            let mut guard = model_state.blocking_lock();
            let state = guard.as_mut().ok_or_else(|| anyhow!("Model not loaded"))?;

            if !state.model.is_vision_model() {
                return Err(anyhow!("Model does not support vision"));
            }

            // qwen35moe (Qwen3-VL): store the raw preprocessed patches + grid;
            // the ViT + splice run inside `forward_with_image` at prefill (NOT a
            // moondream-style prepend). The prompt carries one `image_token`
            // sentinel (handler-injected) that the generate path expands.
            if state.model.is_qwen35_vision() {
                if let Some(b64) = images_owned.first() {
                    let img = crate::inference::media::image_processor::decode_base64_image(b64)?;
                    let (px, grid) = crate::inference::media::image_processor::preprocess_qwen35vl(
                        &img,
                        QWEN35_IMAGE_PREPROC,
                        &state.device,
                    )?;
                    state.qwen35_vision = vec![(px, grid)];
                }
                return Ok(());
            }

            // Process the first image (Moondream supports single image).
            // Same-image cache hits skip the CLIP forward + the JPEG
            // preprocess - a ~100 ms saving per request on a 16-block
            // ViT, often the dominant TTFT cost in vision benches.
            if let Some(base64_str) = images_owned.first() {
                use std::hash::{Hash, Hasher};
                let mut hasher = std::collections::hash_map::DefaultHasher::new();
                base64_str.hash(&mut hasher);
                let image_hash = hasher.finish();
                if let Some(cached_embeds) = state
                    .image_embed_cache
                    .get(image_hash, &state.device)
                    .map_err(crate::tensor::Error::msg)?
                {
                    debug!("Vision: cache HIT for image hash {:x}", image_hash);
                    state.image_embeds = Some(cached_embeds);
                    return Ok(());
                }
                let image_embeds = if state.model.is_pixtral_vision() {
                    // Pixtral: variable-resolution - encode from the RAW image
                    // (HF-exact preprocess inside), NOT a fixed-size tensor.
                    let img =
                        crate::inference::media::image_processor::decode_base64_image(base64_str)?
                            .to_rgb8();
                    state.model.encode_raw_image(&img)?
                } else {
                    let image_tensor =
                        crate::inference::media::image_processor::prepare_moondream_image(
                            base64_str,
                            &state.device,
                        )?;
                    state.model.encode_image(&image_tensor)?
                };
                debug!(
                    "Vision: encoded image hash {:x} -> embeddings {:?}",
                    image_hash,
                    image_embeds.shape()
                );
                state
                    .image_embed_cache
                    .put(image_hash, &image_embeds)
                    .map_err(crate::tensor::Error::msg)?;
                state.image_embeds = Some(image_embeds);
            }

            Ok(())
        })
        .await?;
        result.map_err(std::convert::Into::into)
    }

    /// Where the loaded model's layers run, `None` with no model loaded or when its backend
    /// cannot say.
    pub async fn placement(&self) -> Option<crate::inference::place::Placement> {
        let guard = self.model_state.lock().await;
        guard.as_ref()?.model.placement()
    }

    /// The context the loaded model is served with, `None` with no model loaded.
    /// It never waits for a request: see [`Self::listing`].
    pub async fn context_window(&self) -> Option<usize> {
        self.listing().context_window
    }

    /// The formats the loaded model's per-layer projections run in, `None` with no model loaded
    /// or a model that does not say.
    /// It never waits for a request: see [`Self::listing`].
    pub async fn running_format(&self) -> Option<String> {
        self.listing().running_format
    }

    /// The loaded model's tokens for `text` and each token's text: the special tokens added
    /// as a prompt is read when `special`, none otherwise. `None` with no model loaded.
    pub async fn tokenize(
        &self,
        text: &str,
        special: bool,
    ) -> Option<Result<(Vec<u32>, Vec<String>), String>> {
        let guard = self.model_state.lock().await;
        let tokenizer = &guard.as_ref()?.tokenizer;
        let encoded = if special {
            encode_prompt(tokenizer, text)
        } else {
            tokenizer.encode(text, false)
        };
        Some(encoded.map_err(|e| e.to_string()).map(|e| {
            let ids = e.get_ids().to_vec();
            let pieces = ids
                .iter()
                .map(|&id| tokenizer.id_to_token(id).unwrap_or_default())
                .collect();
            (ids, pieces)
        }))
    }

    /// The text of `ids` in the loaded model's vocabulary, special tokens kept. `None` with no
    /// model loaded.
    pub async fn detokenize(&self, ids: &[u32]) -> Option<Result<String, String>> {
        let guard = self.model_state.lock().await;
        let tokenizer = &guard.as_ref()?.tokenizer;
        Some(tokenizer.decode(ids, false).map_err(|e| e.to_string()))
    }

    /// Drops what the loaded model keeps of earlier prompts for reuse: the records of the
    /// resident KV, the KV itself and the logits of the last prefill. `false` with no model
    /// loaded.
    pub async fn reset_prefix_cache(&self) -> bool {
        let mut guard = self.model_state.lock().await;
        let Some(state) = guard.as_mut() else {
            return false;
        };
        self.sessions.lock().await.clear();
        state.exact_prefill = None;
        state.model.reset_kv_from(0);
        true
    }

    /// A guard for one request: dropping it, as the handler does when the client goes away or the
    /// request ends, raises the flag the request's generation loops read. The flag is the
    /// request's own, set in `params`, so ending one request never stops another.
    pub fn cancel_guard(&self, params: &mut GenerationParams) -> CancelGuard {
        let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        params.cancel = Some(flag.clone());
        CancelGuard(flag)
    }

    /// Tokens the loaded model's tokenizer makes of `text`, `None` with no model loaded.
    pub async fn count_tokens(&self, text: &str) -> Option<usize> {
        let guard = self.model_state.lock().await;
        let state = guard.as_ref()?;
        encode_prompt(&state.tokenizer, text)
            .ok()
            .map(|e| e.get_ids().len())
    }

    /// The times the prompt states for the temporal patches of the clip in `b64`, base64 of
    /// any container ffmpeg reads, as the loaded model samples it; the clip is probed, not
    /// decoded. `None` when the model reads no clip.
    pub async fn clip_patch_times(&self, b64: &str) -> Result<Option<Vec<f64>>, String> {
        if !self.is_qwen35_vision().await {
            return Ok(None);
        }
        let bytes = decode_clip(b64)?;
        let facts = &crate::inference::model::qwen35::vision::VIDEO;
        tokio::task::spawn_blocking(move || {
            let (indices, fps) =
                crate::inference::media::video_io::probe_clip(&bytes, &facts.sampling)?;
            Ok(Some(crate::inference::media::video_io::patch_times(
                &indices,
                fps,
                facts.sampling.temporal,
            )))
        })
        .await
        .map_err(|e| format!("clip task: {e}"))?
    }

    /// Decodes the clip in `b64` and appends its temporal patches to the vision items of the
    /// next generation, after its images: the prompt states them in that order.
    pub async fn set_video(&self, b64: &str) -> Result<(), String> {
        let bytes = decode_clip(b64)?;
        let model_state = self.model_state.clone();
        tokio::task::spawn_blocking(move || {
            let facts = &crate::inference::model::qwen35::vision::VIDEO;
            let clip = crate::inference::media::video_io::read_clip(&bytes, &facts.sampling)?;
            let mut guard = model_state.blocking_lock();
            let state = guard.as_mut().ok_or("Model not loaded")?;
            if !state.model.is_qwen35_vision() {
                return Err("this model reads no video".to_string());
            }
            let items = crate::inference::media::image_processor::preprocess_qwen35vl_video(
                &clip.frames,
                crate::inference::media::image_processor::Qwen35VisionPreproc {
                    temporal: facts.sampling.temporal,
                    ..Default::default()
                },
                facts.min_pixels,
                facts.max_pixels,
                &state.device,
            )
            .map_err(|e| e.to_string())?;
            state.qwen35_vision.extend(items);
            Ok(())
        })
        .await
        .map_err(|e| format!("clip task: {e}"))?
    }

    /// Clear any stored image embeddings, the Qwen3-VL patches awaiting prefill and the
    /// clip of the last audio request.
    pub async fn clear_images(&self) {
        let mut guard = self.model_state.lock().await;
        if let Some(state) = guard.as_mut() {
            state.image_embeds = None;
            state.qwen35_vision.clear();
            state.audio = None;
        }
    }

    /// Hold `embeds`, rows of the model's embedding width, as the prompt of the next generation
    /// call in place of its text: they go through the layers as the embeddings of prompt tokens
    /// would. Refused when no model is loaded, while the model batches requests, whose worker
    /// reads token ids, when the rows are not the model's width or fill the served context
    /// window, checked before a value is converted, and when a value is not finite.
    /// Returns the number of rows.
    pub async fn set_prompt_embeds(
        &self,
        embeds: crate::inference::prompt_embeds::PromptEmbeds,
    ) -> Result<usize, String> {
        use std::hash::{Hash, Hasher};
        self.serve_serially().await;
        let mut guard = self.model_state.lock().await;
        let state = guard.as_mut().ok_or("Model not loaded")?;
        if state.model.batched_server().is_some() {
            return Err(
                "prompt embeddings are not served while the model batches concurrent requests"
                    .into(),
            );
        }
        let width = state.hidden_size;
        let window =
            params::effective_kv_window(state.context_length, self.config.context_length, None);
        let values = embeds.into_values(width, window)?;
        let rows = values.len() / width;
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        for v in &values {
            v.to_bits().hash(&mut hasher);
        }
        let embeds =
            Tensor::from_vec(values, (1, rows, width), &Device::Cpu).map_err(|e| e.to_string())?;
        state.audio = Some(load::AudioClip {
            embeds,
            hash: hasher.finish(),
            whole_prompt: true,
        });
        Ok(rows)
    }

    /// How the loaded model takes audio, `None` when it carries no speech tower or no model
    /// is loaded.
    pub async fn audio_input(&self) -> Option<crate::inference::engine::model_backend::AudioInput> {
        let guard = self.model_state.lock().await;
        guard.as_ref()?.model.audio_input()
    }

    /// Embeddings a clip of `samples` yields, `0` when the model takes no audio.
    pub async fn audio_embeds_for(&self, samples: usize) -> usize {
        let guard = self.model_state.lock().await;
        guard
            .as_ref()
            .map_or(0, |s| s.model.audio_embeds_for(samples))
    }

    /// Encode a clip, mono PCM at the rate [`Self::audio_input`] names, and hold its
    /// embeddings for the next generation call.
    pub async fn set_audio(&self, pcm: Vec<f32>) -> Result<(), Box<dyn std::error::Error>> {
        let model_state = self.model_state.clone();
        let result = tokio::task::spawn_blocking(move || -> AnyResult<()> {
            use std::hash::{Hash, Hasher};
            let mut guard = model_state.blocking_lock();
            let state = guard.as_mut().ok_or_else(|| anyhow!("Model not loaded"))?;
            if state.model.audio_input().is_none() {
                return Err(anyhow!("Model does not take audio"));
            }
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            pcm.len().hash(&mut hasher);
            for s in &pcm {
                s.to_bits().hash(&mut hasher);
            }
            let embeds = state.model.encode_audio(&pcm)?;
            debug!(
                "Audio: {} samples -> embeddings {:?}",
                pcm.len(),
                embeds.shape()
            );
            state.audio = Some(load::AudioClip {
                embeds,
                hash: hasher.finish(),
                whole_prompt: false,
            });
            Ok(())
        })
        .await?;
        result.map_err(std::convert::Into::into)
    }
}
mod gguf;
pub use gguf::*;
mod decode;
mod tekken;
pub(crate) use decode::*;
/// The shape of the model currently loaded: what the checkpoint declares about its
/// own geometry, which the planner and the API both ask for.
#[derive(Debug, Clone)]
pub struct ModelGeometry {
    pub name: String,
    pub size: u64,
    pub parameters: u32,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub vocab_size: usize,
    pub context_length: usize,
}

/// Force-release every CUDA device's stream-ordered memory pool. Called
/// after a model unload so the freed blocks return to the OS instead of
/// remaining held by the cudarc allocator's per-device pool. Without
/// this, nvidia-smi continues to report the pool as used and our planner
/// over-pessimistically pushes layers to CPU on the next load.
///
/// Wrapped in a per-process call so we don't pay it per dropped tensor.
#[cfg(not(feature = "gpu"))]
pub fn trim_cuda_pools() {}

/// How a drafter's next draft token runs in a request: its recorded step replays from the
/// third token on, once a token in graph mode has primed the step's buffers and the second has
/// been recorded, and from the first token on when the step was kept from an earlier request.
#[cfg(feature = "gpu")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum DraftStep {
    /// The request's first draft token decides.
    #[default]
    Undecided,
    /// Eagerly: the model records no step, or its recording failed in this request.
    Eager,
    /// The next token runs in graph mode, uncaptured, to prime the step's buffers.
    Cold,
    /// The next token is recorded.
    Warm,
}

/// Drops the drafter's recorded step with the graph state it reads, when one is held.
#[cfg(feature = "gpu")]
fn drop_draft_graph(st: &mut LoadedModelState) {
    if !st.draft_graph.is_empty() {
        st.draft_graph.clear();
        st.model.note_graphs_kept(None);
        st.model.invalidate_graph_state();
    }
}

/// One draft token through the drafter at `pos`: its recorded step where the model records one,
/// an eager forward otherwise. The drafter only proposes and the target verifies every token,
/// so a replay is not held against an eager step: a wrong proposal costs acceptance, never the
/// answer.
fn drafter_step(st: &mut LoadedModelState, tok: u32, pos: usize) -> crate::tensor::Result<Tensor> {
    #[cfg(feature = "gpu")]
    {
        if st.draft_step == DraftStep::Undecided {
            // A step is kept between requests by the generation of the buffers it reads: a
            // model that does not count their moves records none.
            let m = &st.model;
            let records = m.capabilities().graph_mode
                && m.graph_capture_auto_on()
                && m.kv_state_graph_safe()
                && !m.needs_split_graph_path()
                && !m.recapture_each_token()
                && !m.is_recurrent()
                && m.graph_generation().is_some()
                && m.model_cuda_stream().is_some();
            st.draft_step = match records {
                true => DraftStep::Cold,
                false => DraftStep::Eager,
            };
        }
        if st.draft_step != DraftStep::Eager {
            match drafter_step_recorded(st, tok, pos) {
                Ok(logits) => return Ok(logits),
                Err(e) => {
                    warn!("drafter: recorded step given up at pos={pos}: {e}; eager drafts for the rest of the request");
                    st.draft_primed = true;
                    st.draft_graph.clear();
                    st.model.note_graphs_kept(None);
                    st.model.invalidate_graph_state();
                    st.draft_step = DraftStep::Eager;
                }
            }
        }
    }
    let x = Tensor::new(&[tok], &st.device)?.unsqueeze(0)?;
    st.model.forward(&x, pos)
}

/// [`drafter_step`] in graph mode: the step's buffers are set for `tok` at `pos`, then the
/// recorded step replays, or the step runs uncaptured to prime them, or it is recorded and kept
/// with the generation the model is at.
#[cfg(feature = "gpu")]
fn drafter_step_recorded(
    st: &mut LoadedModelState,
    tok: u32,
    pos: usize,
) -> crate::tensor::Result<Tensor> {
    let stream = st
        .model
        .model_cuda_stream()
        .ok_or_else(|| crate::tensor::Error::msg("the drafter has no card stream"))?;
    let sync = |s: &std::sync::Arc<crate::tensor::cuda_ext::CudaStream>| {
        s.synchronize()
            .map_err(|e| crate::tensor::Error::msg(format!("drafter stream: {e:?}")))
    };
    let x = Tensor::new(&[tok], &Device::Cpu)?.unsqueeze(0)?;
    st.model.update_graph_state(pos)?;
    st.model.embed_for_graph(&x)?;
    let logits = match (st.draft_graph.held(), st.draft_step) {
        (Some(recorded), _) => {
            sync(&stream)?;
            recorded.graph.launch(&mut st.model)?;
            recorded.logits.clone()
        }
        (None, DraftStep::Cold) => {
            st.draft_primed = true;
            let logits = st.model.forward_from_hidden()?;
            st.draft_step = DraftStep::Warm;
            logits
        }
        (None, _) => {
            st.draft_primed = true;
            sync(&stream)?;
            let (graph, logits) = decode::capture_decode_graph(&mut st.model, &stream, pos, false)
                .ok_or_else(|| crate::tensor::Error::msg("the step was not recorded"))?;
            graph.launch(&mut st.model)?;
            st.model.mark_graph_captured();
            let at = st.model.graph_generation();
            st.draft_graph.keep(
                decode::DraftGraph {
                    graph,
                    logits: logits.clone(),
                },
                at,
            );
            st.model
                .note_graphs_kept(at.map(|(_, generation)| generation));
            logits
        }
    };
    st.model.sync_kv_len_for_graph(pos + 1);
    Ok(logits)
}

/// The owner name the room held for a planned drafter is declared under.
const DRAFTER_DEMAND: &str = "drafter";

/// The drafters a target may take, chosen before the target is placed.
struct PlannedDrafter {
    /// The candidates, smallest first, each with what it asks of one card.
    candidates: Vec<(String, crate::inference::place::room::DrafterNeed)>,
    /// Bytes the target keeps free on each card it uses.
    reserve: u64,
    /// The candidate held for, by its place among the candidates, and the card memory held for
    /// it until the target is placed.
    held: Option<(usize, crate::inference::place::vram_manager::DemandLease)>,
}

/// Whether a model whose ordinary vocabulary hashes to `drafter_fp`, with `drafter_vocab`
/// logits, can draft for a target with `target_fp` and `target_vocab`: the ordinary pieces sit
/// at the same ids on both sides, and every id the drafter answers is a row of the target's
/// logits. A drafter whose vocabulary is padded to fewer rows than the target's proposes only
/// ids the target has.
pub(crate) fn can_draft(
    target_fp: u64,
    target_vocab: usize,
    drafter_fp: u64,
    drafter_vocab: usize,
) -> bool {
    target_fp == drafter_fp && (1..=target_vocab).contains(&drafter_vocab)
}

/// Whether a drafter placed as it is can make its target faster: a target held on the cards
/// verifies a draft at about the cost of a plain step, so a drafter with no layer on a card
/// costs it more per token than the drafts save.
pub(crate) fn placement_can_pay(target_on_host: bool, drafter_on_card: bool) -> bool {
    target_on_host || drafter_on_card
}

/// Warm one card, once per opening of its context: the cuBLAS handle and workspace are made and
/// measured, and a tiny matmul latches the primary context until the card is released - the
/// deliberate cost that makes every later budget probe of this card read the same world.
#[cfg(feature = "gpu")]
pub(crate) fn warm_card(ordinal: usize) {
    use std::sync::{Mutex, OnceLock};
    static WARMED: OnceLock<Mutex<std::collections::HashMap<usize, u64>>> = OnceLock::new();
    let opening = crate::tensor::cuda::card_releases(ordinal);
    if WARMED
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(ordinal, opening)
        == Some(opening)
        && crate::tensor::cuda::card_context_active(ordinal)
    {
        return;
    }
    let Ok(dev) = crate::tensor::Device::new_cuda(ordinal) else {
        return;
    };
    // The card's cuBLAS workspace has the size cuBLAS recommends for the card: every pin asks
    // for no more.
    let _ = dev.synchronize();
    let before = crate::inference::place::vram_manager::free_now(&dev);
    if crate::tensor::cuda_ext::pin_cublas_workspace(&dev, 0).is_ok() {
        let _ = dev.synchronize();
        if let (Some(before), Some(after)) = (
            before,
            crate::inference::place::vram_manager::free_now(&dev),
        ) {
            tracing::info!(
                "derived: cuBLAS handle and workspace on card {ordinal} = {} MB (from free memory before and after it was made)",
                before.saturating_sub(after) >> 20
            );
        }
    }
    // MEMORY: bounded by a `16 x 16` probe.
    let a = crate::tensor::Tensor::zeros_on((16usize, 16usize), crate::tensor::DType::F32, &dev);
    if let Ok(a) = a {
        let _ = a.matmul(&a);
    }
    let _ = dev.synchronize();
}

#[cfg(not(feature = "gpu"))]
pub fn release_cuda_pools() {}

/// Releases every card no model holds any more: its context, its caches and the power state
/// the context keeps it in. A model loaded later opens its cards afresh.
pub fn release_idle_cards() {
    #[cfg(feature = "gpu")]
    let _ = crate::tensor::cuda::release_idle_cards();
}

#[cfg(feature = "gpu")]
/// MINIMAL pool trim, safe to call at ANY time - including while other models are actively
/// generating on other threads. Returns freed-but-pooled blocks to the driver so NVML probes
/// read TRUE free VRAM. Unlike [`release_cuda_pools`], it does NOT drop the MMVQ/MMQ
/// workspaces, per-model caches or the device-context cache (dropping live workspaces while a
/// decode kernel is in flight produced CUDA_ILLEGAL_ADDRESS at the next sync), does NOT
/// synchronize streams, and SKIPS devices whose pool release-threshold is raised (u64::MAX =
/// CUDA-graph capture mode; zeroing it mid-capture would let the pool return memory a captured
/// graph still addresses).
pub fn trim_cuda_pools() {
    #[cfg(feature = "gpu")]
    {
        use crate::tensor::gpu_runtime::driver::sys::{
            cuDeviceGetDefaultMemPool, cuMemPoolGetAttribute, cuMemPoolTrimTo, cudaError_enum,
            CUmemPool_attribute, CUmemoryPool,
        };
        let device_count = crate::inference::place::device_probe::card_count() as i32;
        for ordinal in 0..device_count {
            unsafe {
                let mut pool: CUmemoryPool = std::ptr::null_mut();
                if cuDeviceGetDefaultMemPool(&mut pool, ordinal) != cudaError_enum::CUDA_SUCCESS
                    || pool.is_null()
                {
                    continue;
                }
                let mut threshold: u64 = 0;
                let _ = cuMemPoolGetAttribute(
                    pool,
                    CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
                    &mut threshold as *mut u64 as *mut std::ffi::c_void,
                );
                if threshold == u64::MAX {
                    continue; // graph-capture mode: leave this device's pool alone
                }
                let _ = cuMemPoolTrimTo(pool, 0);
            }
        }
    }
}

#[cfg(feature = "gpu")]
pub fn release_cuda_pools() {
    crate::inference::place::vram_manager::residency_changed();
    // Drop big static workspaces from the upstream fast MMVQ/MMQ paths
    // BEFORE trimming the mempool - otherwise the held CudaSlices keep
    // their backing memory pinned in the pool and trim does nothing
    // visible at the nvidia-smi level. Each quantized-kernel module
    // exposes a `release_workspaces()` for exactly this teardown step.
    // A graph keeps the scratch it recorded: the release drops the maps' entries only.
    crate::tensor::quantized::fast_mmvq::release_workspaces();
    crate::tensor::quantized::release_mmq_workspaces();
    crate::tensor::cuda::release_dequant_scratch();
    // Forget the devices nobody holds. The registry holds them weakly, so a card in use keeps
    // its one shared device and stream; a card nobody uses is released by
    // `release_idle_cards`.
    crate::tensor::cuda_ext::clear_device_cache();
    // Iterate over physical CUDA devices. cuDeviceGetCount is safer than
    // querying via crate::tensor::gpu_runtime::driver::CudaContext (which would create a new
    // context just to count). We use the raw FFI directly.
    let device_count = crate::inference::place::device_probe::card_count() as i32;
    let mut released = 0u64;
    for ordinal in 0..device_count {
        // The synchronize and the trim wait for a graph another thread records on the card:
        // either would invalidate its capture.
        released += crate::tensor::cuda::outside_recordings_on(ordinal as usize, || {
            release_card_pool(ordinal)
        });
    }
    if released > 0 {
        tracing::info!("🧹 Trimmed CUDA memory pools on {} device(s)", released);
    }
}

/// Drains card `ordinal`'s context and gives its default pool's free blocks back to the
/// driver. Returns 1 when the pool was trimmed, 0 otherwise.
#[cfg(feature = "gpu")]
fn release_card_pool(ordinal: i32) -> u64 {
    use crate::tensor::gpu_runtime::driver::sys::{
        cuCtxPopCurrent_v2, cuCtxPushCurrent_v2, cuCtxSynchronize, cuDeviceGetDefaultMemPool,
        cuDevicePrimaryCtxRelease_v2, cuDevicePrimaryCtxRetain, cuMemPoolGetAttribute,
        cuMemPoolSetAttribute, cuMemPoolTrimTo, cudaError_enum, CUcontext, CUmemPool_attribute,
        CUmemoryPool,
    };
    let mut released = 0u64;
    unsafe {
        // Drain THIS device's streams before trimming its pool. A single
        // current-context cuCtxSynchronize only drains GPU0 - GPU1's
        // stream-ordered frees stayed queued and its pool showed
        // "used 3 MB, reserved 15456 MB, trim CUDA_SUCCESS, nothing
        // released" (a campaign: every gemma4:31b retry then
        // OOM'd against the phantom-full GPU1 -> all-CPU at 1.2 tok/s).
        // A card with no context has nothing queued, and retaining one would open it.
        let mut ctx: CUcontext = std::ptr::null_mut();
        if crate::tensor::cuda::card_context_active(ordinal as usize)
            && cuDevicePrimaryCtxRetain(&mut ctx, ordinal) == cudaError_enum::CUDA_SUCCESS
            && !ctx.is_null()
        {
            let _ = cuCtxPushCurrent_v2(ctx);
            let _ = cuCtxSynchronize();
            // What the recorded graphs reserved beyond what the live ones use goes back too.
            let _ = crate::tensor::gpu_runtime::driver::sys::cuDeviceGraphMemTrim(ordinal);
            let mut popped: CUcontext = std::ptr::null_mut();
            let _ = cuCtxPopCurrent_v2(&mut popped);
            let _ = cuDevicePrimaryCtxRelease_v2(ordinal);
        }
        let mut pool: CUmemoryPool = std::ptr::null_mut();
        let r = cuDeviceGetDefaultMemPool(&mut pool, ordinal);
        if r != cudaError_enum::CUDA_SUCCESS || pool.is_null() {
            return 0;
        }
        // Read current release threshold for diagnostic.
        let mut threshold_before: u64 = 999;
        let _ = cuMemPoolGetAttribute(
            pool,
            CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
            &mut threshold_before as *mut u64 as *mut std::ffi::c_void,
        );
        // Reset the release threshold to 0. `enable_graph_capture_mode`
        // (called when CUDA graphs are in use) sets this to u64::MAX so
        // the pool never returns memory to the OS - that's correct
        // during capture, but on unload we want VRAM back. Without this
        // reset, cuMemPoolTrimTo(0) is a no-op.
        let zero: u64 = 0;
        let r_set = cuMemPoolSetAttribute(
            pool,
            CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
            &zero as *const u64 as *mut std::ffi::c_void,
        );
        tracing::info!(
            "  GPU{}: threshold was {} (set->0 returned {:?})",
            ordinal,
            threshold_before,
            r_set,
        );
        // Diagnostic: dump pool stats so we can tell whether the
        // memory is still in use (live CudaSlice somewhere) vs cached
        // and the trim is failing to release.
        let mut used_before: u64 = 0;
        let mut reserved_before: u64 = 0;
        let _ = cuMemPoolGetAttribute(
            pool,
            CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
            &mut used_before as *mut u64 as *mut std::ffi::c_void,
        );
        let _ = cuMemPoolGetAttribute(
            pool,
            CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT,
            &mut reserved_before as *mut u64 as *mut std::ffi::c_void,
        );
        // Trim the pool to keep at most 0 bytes - return everything to
        // the OS. CUDA may still retain a small accounting overhead.
        let r = cuMemPoolTrimTo(pool, 0);
        let mut used_after: u64 = 0;
        let mut reserved_after: u64 = 0;
        let _ = cuMemPoolGetAttribute(
            pool,
            CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
            &mut used_after as *mut u64 as *mut std::ffi::c_void,
        );
        let _ = cuMemPoolGetAttribute(
            pool,
            CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT,
            &mut reserved_after as *mut u64 as *mut std::ffi::c_void,
        );
        tracing::info!(
            "  GPU{}: pool used {}->{} MB, reserved {}->{} MB (trim {:?})",
            ordinal,
            used_before / (1024 * 1024),
            used_after / (1024 * 1024),
            reserved_before / (1024 * 1024),
            reserved_after / (1024 * 1024),
            r
        );
        if r == cudaError_enum::CUDA_SUCCESS {
            released += 1;
        }
    }
    released
}

/// Lazily get or build the llguidance ParserFactory for the loaded model.
/// Cached on `state.grammar_factory` (OnceLock). Builds by serializing the
/// engine's HF tokenizer to JSON and feeding the bytes to
/// `ByteTokenizer::from_json_bytes`, so it works regardless of whether the
/// tokenizer originally came from a tokenizer.json file or was synthesized
/// from GGUF metadata.
fn grammar_factory_for(
    state: &LoadedModelState,
) -> AnyResult<std::sync::Arc<llguidance::ParserFactory>> {
    if let Some(f) = state.grammar_factory.get() {
        return Ok(f.clone());
    }
    let json = state
        .tokenizer
        .to_string(false)
        .map_err(|e| anyhow!("tokenizer.to_string: {e}"))?;
    let bt = toktrie_hf_tokenizers::ByteTokenizer::from_json_bytes(json.as_bytes())
        .map_err(|e| anyhow!("ByteTokenizer::from_json_bytes: {e}"))?;
    let tok_env = bt
        .into_tok_env(Some(state.vocab_size))
        .map_err(|e| anyhow!("into_tok_env: {e}"))?;
    let factory = llguidance::ParserFactory::new(
        &tok_env,
        llguidance::toktrie::InferenceCapabilities::default(),
        &[],
    )
    .map_err(|e| anyhow!("ParserFactory::new: {e}"))?;
    let arc = std::sync::Arc::new(factory);
    let _ = state.grammar_factory.set(arc.clone());
    Ok(arc)
}

/// Parse a grammar spec string into a `TopLevelGrammar`. Accepted shapes:
///   - `"json_object"`              -> bare JSON object
///   - `"json_schema:{<schema>}"`   -> user-supplied JSON schema
///   - `"lark:<grammar text>"`      -> Lark grammar
///   - `"regex:<pattern>"`          -> text the pattern matches whole
fn parse_grammar_spec(spec: &str) -> AnyResult<llguidance::api::TopLevelGrammar> {
    let trimmed = spec.trim();
    if trimmed.eq_ignore_ascii_case("json_object") {
        return Ok(llguidance::api::TopLevelGrammar::from_json_schema(
            serde_json::json!({"type": "object"}),
        ));
    }
    if let Some(rest) = trimmed.strip_prefix("json_schema:") {
        let schema: serde_json::Value = serde_json::from_str(rest)
            .map_err(|e| anyhow!("invalid JSON schema in grammar spec: {e}"))?;
        return Ok(llguidance::api::TopLevelGrammar::from_json_schema(schema));
    }
    if let Some(rest) = trimmed.strip_prefix("lark:") {
        return Ok(llguidance::api::TopLevelGrammar::from_lark(
            rest.to_string(),
        ));
    }
    if let Some(rest) = spec.trim_start().strip_prefix("regex:") {
        return Ok(llguidance::api::TopLevelGrammar::from_regex(rest));
    }
    Err(anyhow!(
        "unrecognized grammar spec '{}': expected 'json_object', 'json_schema:...', 'lark:...' or 'regex:...'",
        spec
    ))
}

#[cfg(test)]
mod grammar_spec_tests {
    use super::*;

    #[test]
    fn parse_grammar_spec_recognises_json_object_case_insensitively() {
        // Bare "json_object" -> unconstrained JSON-object grammar.
        // Case-insensitive so SDK clients sending "JSON_OBJECT" or
        // "Json_Object" resolve correctly.
        assert!(parse_grammar_spec("json_object").is_ok());
        assert!(parse_grammar_spec("JSON_OBJECT").is_ok());
        assert!(
            parse_grammar_spec("  Json_Object  ").is_ok(),
            "trim before discriminator match"
        );
    }

    #[test]
    fn parse_grammar_spec_accepts_well_formed_json_schema_prefix() {
        // "json_schema:<schema-json>" -> strict schema grammar.
        // The schema itself must be valid JSON.
        let spec = r#"json_schema:{"type":"string"}"#;
        assert!(parse_grammar_spec(spec).is_ok());

        let spec = r#"json_schema:{"type":"object","required":["x"]}"#;
        assert!(parse_grammar_spec(spec).is_ok());
    }

    #[test]
    fn parse_grammar_spec_rejects_malformed_json_schema_payload() {
        // Valid prefix, invalid JSON after the colon - must error
        // with a typed message naming "JSON schema", not silently
        // fall back to json_object (which would relax constraints
        // the caller explicitly asked for).
        let err = parse_grammar_spec("json_schema:not-valid-json").unwrap_err();
        assert!(
            err.to_string().to_lowercase().contains("schema"),
            "error should mention 'schema'; got: {err}"
        );
    }

    #[test]
    fn parse_grammar_spec_accepts_lark_grammar_text() {
        // "lark:<grammar>" -> user-supplied Lark grammar. The body
        // can be any string; llguidance validates the grammar shape
        // downstream. parse_grammar_spec just unwraps the prefix.
        let spec = "lark:start: \"hello\"";
        assert!(parse_grammar_spec(spec).is_ok());
        // Even empty body - Lark validates later; the prefix parse
        // must accept any text after the colon.
        assert!(parse_grammar_spec("lark:").is_ok());
    }

    #[test]
    fn parse_grammar_spec_rejects_unknown_discriminator_with_guidance() {
        // Unknown form -> error must name the supported
        // discriminators so the caller can fix their request
        // without consulting the source.
        let err = parse_grammar_spec("ebnf:root ::= x").unwrap_err();
        let msg = err.to_string().to_lowercase();
        assert!(
            msg.contains("json_object"),
            "must mention json_object: {msg}"
        );
        assert!(
            msg.contains("json_schema"),
            "must mention json_schema: {msg}"
        );
        assert!(msg.contains("lark"), "must mention lark: {msg}");
        assert!(msg.contains("regex"), "must mention regex: {msg}");
    }

    #[test]
    fn parse_grammar_spec_accepts_a_regex() {
        assert!(parse_grammar_spec("regex:[0-9]{3}").is_ok());
    }
}

/// The request parameters must stay `Send`: a retry around `generate` has to
/// hold them across an await, and the axum handlers that call it are rejected
/// the moment anything in that future is not. Checked here because the property
/// is invisible today - the parameters are consumed immediately, so a field
/// that broke it would only surface as a routing error in an unrelated file.
fn _assert_generation_params_send(p: GenerationParams) {
    fn assert_send<T: Send>(_: T) {}
    assert_send(p);
}
fn _assert_generate_future_send(e: &LlmEngine, prompt: &str, params: GenerationParams) {
    fn assert_send<T: Send>(_: T) {}
    assert_send(e.generate(prompt, params));
}

#[cfg(test)]
mod block_draft_tests;
#[cfg(test)]
mod cache_scope_tests;
#[cfg(test)]
mod hyper_pipeline_tests;
#[cfg(all(test, feature = "gpu"))]
mod kept_pool_tests;
#[cfg(test)]
mod moe_pipeline_tests;
#[cfg(all(test, feature = "gpu"))]
mod multi_model_card_tests;
#[cfg(test)]
mod multi_vector_tests;
#[cfg(all(test, feature = "opencl"))]
mod opencl_pipeline_tests;
#[cfg(test)]
mod ple_pipeline_tests;
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) mod quality;
#[cfg(test)]
mod recurrent_pipeline_tests;
#[cfg(test)]
mod rerun_tests;
#[cfg(test)]
mod sampling_tests;
#[cfg(test)]
mod shared_kv_pipeline_tests;
#[cfg(test)]
mod suffix_draft_tests;
#[cfg(test)]
mod vision_count_tests;
#[cfg(all(test, feature = "vulkan"))]
mod vulkan_pipeline_tests;
#[cfg(test)]
mod wide_load_tests;
#[cfg(test)]
mod wide_pipeline_tests;
#[cfg(test)]
mod wide_real_tests;
#[cfg(test)]
mod wide_routing_tests;
#[cfg(test)]
mod wide_variant_tests;
use std::io::Cursor;
use std::time::Instant;

mod batching;
pub(crate) use batching::requests_on;
pub use batching::ActiveRequest;
pub use batching::Arrived;
mod beam;
pub use beam::{BeamAnswer, BeamOutcome, BeamSearch, EarlyStopping};
mod classify;
mod decide;
pub use decide::{DecisionAnswer, DecisionKind, DecisionOutcome, DecisionQuestion};
mod decide_head;
pub(crate) mod discover;
mod embed;
mod end_tokens;
mod generate;
pub(crate) mod generation_defaults;
mod handover;
mod handover_rate;
mod kept_memory;
mod loading;
mod pace;
pub(crate) use pace::{Kept, Pace};
mod placement;
#[cfg(test)]
pub(crate) use placement::planned_now;
pub use placement::DryPlan;
#[cfg(test)]
pub(crate) mod placement_tests;
pub(crate) use loading::{per_card_reserve, Warmup};
// The pool must be sized from `main`, before anything can build rayon's global one.
pub use loading::configure_thread_pool;
mod boundary_steps;
mod lazy_grammar;
mod query;
mod routing_steps;
pub(crate) use lazy_grammar::LazyToolSpec;
mod sequential;
mod step_graph;
pub use query::SegmentInputs;
pub(crate) mod draft_mark;
mod encoder_classifier;
mod spec;
mod stream;
mod text_to_text;

/// Blocks of the disk tier: long enough that a block file is a sequential read, short
/// enough that a prompt loses little to alignment.
const KV_DISK_BLOCK_TOKENS: usize = 256;

fn open_kv_disk(
    config: &InferenceConfig,
) -> Option<Arc<crate::inference::cache::kv_disk::KvDiskStore>> {
    let dir = config.kv_disk_dir.as_ref()?;
    let budget = (config.kv_disk_budget_gb.max(0.0) * (1u64 << 30) as f64) as u64;
    match crate::inference::cache::kv_disk::KvDiskStore::open(
        std::path::PathBuf::from(dir),
        budget,
        KV_DISK_BLOCK_TOKENS,
    ) {
        Ok(store) => {
            let (n, bytes) = store.stats();
            tracing::info!(
                "kv disk tier open at {dir}: {n} sequences, {} MiB",
                bytes >> 20
            );
            Some(Arc::new(store))
        }
        Err(e) => {
            tracing::warn!("kv disk tier at {dir} unavailable: {e}");
            None
        }
    }
}

/// The decode-state cache the configuration names, `None` when it names none or the directory
/// cannot be used.
fn open_state_cache(
    config: &InferenceConfig,
) -> Option<Arc<crate::inference::cache::state_disk::StateStore>> {
    let budget = (config.state_cache_budget_gb.max(0.0) * (1u64 << 30) as f64) as u64;
    // Without a directory the states are kept in host memory, as the KV snapshots are: a prompt
    // that begins with one seen in this process's life skips prefilling it, and nothing is
    // written.
    let Some(dir) = config.state_cache_dir.as_ref() else {
        let store = Arc::new(crate::inference::cache::state_disk::StateStore::in_memory(
            budget, 0,
        ));
        // A state is recomputable, so it is the first thing a consumer short of host memory
        // takes back: the estimate puts it ahead of every other registered cache.
        // The store gives back its least recently used states, as many as the consumer needs.
        let weak = Arc::downgrade(&store);
        crate::inference::place::vram_manager::register_host_cache(
            "state-cache",
            u64::MAX,
            Box::new(move |needed| weak.upgrade().map_or(0, |s| s.free(needed))),
        );
        return Some(store);
    };
    match crate::inference::cache::state_disk::StateStore::open(
        std::path::PathBuf::from(dir),
        budget,
        0,
    ) {
        Ok(store) => {
            let (n, bytes) = store.stats();
            tracing::info!(
                "state cache open at {dir}: {n} states, {} MiB; it stores state derived from prompts",
                bytes >> 20
            );
            Some(Arc::new(store))
        }
        Err(e) => {
            tracing::warn!("state cache at {dir} unavailable: {e}");
            None
        }
    }
}

/// See `LlmEngine::cancel_guard`.
pub struct CancelGuard(Arc<std::sync::atomic::AtomicBool>);

/// The bytes of a clip sent as base64, bare or as a `data:` URL.
fn decode_clip(b64: &str) -> Result<Vec<u8>, String> {
    use base64::Engine as _;
    let payload = b64.split_once(";base64,").map_or(b64, |(_, p)| p);
    base64::engine::general_purpose::STANDARD
        .decode(payload.trim())
        .map_err(|e| format!("video: not base64 ({e})"))
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        self.0.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

#[cfg(test)]
mod cancel_tests {
    use super::*;
    use std::sync::atomic::Ordering::Relaxed;

    /// A request that ends raises its own flag and leaves the flag of a request beside it down.
    #[test]
    fn ending_one_request_never_stops_another() {
        let engine = <LlmEngine as InferenceEngine>::new();
        let (mut first, mut second) = (GenerationParams::default(), GenerationParams::default());
        let first_guard = engine.cancel_guard(&mut first);
        let second_guard = engine.cancel_guard(&mut second);
        let raised = |p: &GenerationParams| p.cancel.as_ref().is_some_and(|f| f.load(Relaxed));
        drop(first_guard);
        assert!(raised(&first));
        assert!(!raised(&second));
        drop(second_guard);
        assert!(raised(&second));
    }
}

#[cfg(test)]
mod alibi_placement_tests {
    use super::*;
    use crate::tensor::DType;

    /// A checkpoint whose attention adds an ALiBi bias loads, with the cards visible, on the
    /// host alone, and gives the reference library's logits over its prompt.
    #[tokio::test(flavor = "multi_thread")]
    #[cfg_attr(
        not(feature = "card-tests"),
        ignore = "needs a card the placement would otherwise use"
    )]
    async fn an_alibi_model_stays_off_the_cards() {
        use tokenizers::models::wordlevel::WordLevel;
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/vectors/hf/mpt");
        let dir = crate::test_dir("loken-alibi-placement");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for f in ["config.json", "model.safetensors"] {
            std::fs::copy(src.join(f), dir.join(f)).unwrap();
        }
        let reference: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(src.join("reference.json")).unwrap())
                .unwrap();
        let want: Vec<f32> = reference["logits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect();
        let vocab: ahash::AHashMap<String, u32> = (0..want.len() as u32)
            .map(|i| (format!("t{i}"), i))
            .collect();
        let model = WordLevel::builder()
            .vocab(vocab)
            .unk_token("t0".into())
            .build()
            .unwrap();
        Tokenizer::new(model)
            .save(dir.join("tokenizer.json"), false)
            .unwrap();

        let engine = LlmEngine::with_config(InferenceConfig {
            model_id: dir.to_string_lossy().to_string(),
            context_length: 64,
            ..InferenceConfig::default()
        });
        let loaded = engine.load_model().await;
        let got = async {
            loaded.map_err(|e| e.to_string())?;
            let mut guard = engine.model_state.lock().await;
            let state = guard.as_mut().ok_or("a loaded model")?;
            assert!(
                matches!(state.device, Device::Cpu),
                "the model is placed on {:?}",
                state.device
            );
            let prompt: Vec<u32> = reference["prompt"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .collect();
            let input = Tensor::from_vec(prompt.clone(), (1, prompt.len()), &Device::Cpu)
                .map_err(|e| e.to_string())?;
            let all = state
                .model
                .forward(&input, 0)
                .and_then(|t| t.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>())
                .map_err(|e| e.to_string())?;
            Ok::<Vec<f32>, String>(all[all.len() - want.len()..].to_vec())
        }
        .await;
        let _ = std::fs::remove_dir_all(&dir);
        let got = got.unwrap_or_else(|e| panic!("the ALiBi model runs: {e}"));
        let dot: f64 = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (*a as f64) * (*b as f64))
            .sum();
        let norm = |v: &[f32]| v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
        let cos = dot / (norm(&got) * norm(&want));
        assert!(cos >= 0.998, "cosine {cos} with the reference's logits");
    }
}

#[cfg(all(test, unix))]
mod sleep_tests {
    use super::*;
    use crate::inference::place::sleep::Sleepers;
    use crate::tensor::DType;

    /// The logits of one prefill of `prompt` on the loaded model, as bits.
    async fn logit_bits(engine: &LlmEngine, prompt: &[u32]) -> Vec<u32> {
        let mut guard = engine.model_state.lock().await;
        let state = guard.as_mut().expect("a loaded model");
        let input = Tensor::from_vec(prompt.to_vec(), (1, prompt.len()), &Device::Cpu).unwrap();
        state
            .model
            .forward(&input.to_device(&state.device).unwrap(), 0)
            .and_then(|t| t.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>())
            .expect("a forward")
            .into_iter()
            .map(f32::to_bits)
            .collect()
    }

    /// Where the layers of the loaded model run, as `device:layers` spans.
    async fn placed(engine: &LlmEngine) -> String {
        engine
            .get_layer_distribution()
            .await
            .map(|(_, spans)| {
                spans
                    .iter()
                    .map(|s| {
                        format!(
                            "{}{}:{}-{}",
                            s.device_type, s.device_id, s.layer_start, s.layer_end
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .unwrap_or_default()
    }

    /// A word-level tokenizer of the tiny quantised model's vocabulary, saved as `path`.
    fn save_tokenizer(path: &std::path::Path) {
        use crate::inference::generic_transformer::tiny_model;
        use tokenizers::models::wordlevel::WordLevel;
        let vocab: ahash::AHashMap<String, u32> = (0..tiny_model::QUANT_VOCAB as u32)
            .map(|i| (format!("t{i}"), i))
            .collect();
        let model = WordLevel::builder()
            .vocab(vocab)
            .unk_token("t0".into())
            .build()
            .unwrap();
        Tokenizer::new(model).save(path, false).unwrap();
    }

    /// Loads the model `models_dir` names, puts it to sleep and wakes it.
    ///
    /// Requires `files` files in the image and no weights held while the model sleeps.
    /// Requires every page of every file in memory at the wake, after the system was asked to
    /// drop them.
    /// Requires the logits of before the sleep, bit for bit.
    async fn sleeps_and_wakes(model_id: &str, models_dir: PathBuf, files: usize) {
        use crate::inference::place::sleep::{forget, resident_bytes};
        let engine = LlmEngine::with_config(InferenceConfig {
            model_id: model_id.into(),
            models_dir: Some(models_dir),
            context_length: 64,
            ..InferenceConfig::default()
        });
        let prompt = [1u32, 5, 9, 3, 12, 7];
        engine.load_model().await.expect("the model loads");
        let before = logit_bits(&engine, &prompt).await;

        let image = engine.sleep_files().expect("the files of the model");
        assert_eq!(image.len(), files, "{model_id}: {image:?}");
        let size = |f: &PathBuf| std::fs::metadata(f).unwrap().len();
        let total: u64 = image.iter().map(size).sum();
        let sleepers = Sleepers::default();
        let (bytes, unpinned) = sleepers
            .sleep(model_id, &image)
            .expect("the files fit the host");
        assert_eq!(bytes, total);
        assert_eq!(unpinned, None, "{model_id}: the image is locked in memory");
        engine.unload().await.unwrap();
        assert!(engine.model_state.lock().await.is_none());
        assert!(sleepers.sleeping(model_id));

        // The wake finds every byte it reads in memory: none comes from the disk.
        for file in &image {
            forget(file);
            assert_eq!(
                resident_bytes(file),
                size(file),
                "{} is in memory while the model sleeps",
                file.display()
            );
        }
        engine.load_model().await.expect("the model wakes");
        assert!(sleepers.release(model_id));
        eprintln!("{model_id}: placed {}", placed(&engine).await);
        let after = logit_bits(&engine, &prompt).await;
        engine.unload().await.unwrap();

        // Without the image the same advice drops pages, where the file system lets it.
        let left: u64 = image
            .iter()
            .map(|f| {
                forget(f);
                resident_bytes(f)
            })
            .sum();
        eprintln!(
            "{model_id}: {} of {total} bytes stay in memory without the image",
            left
        );
        assert_eq!(before, after);
    }

    /// A model held in 1 GGUF file sleeps and wakes with its tokenizer file.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_woken_model_gives_the_same_logits() {
        use crate::inference::generic_transformer::tiny_model;
        let path = tiny_model::write_quant("sleep", 2);
        save_tokenizer(&path.with_file_name("tokenizer.json"));
        sleeps_and_wakes("sleep", path.clone(), 2).await;
        tiny_model::remove(&path);
    }

    /// A model held in a split GGUF set sleeps and wakes with every part.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_woken_split_model_gives_the_same_logits() {
        use crate::inference::generic_transformer::tiny_model;
        let first = tiny_model::write_quant_split("sleep-split", 2, 3);
        save_tokenizer(&first.with_file_name("tokenizer.json"));
        sleeps_and_wakes("sleep-split", first.clone(), 4).await;
        tiny_model::remove(&first);
    }

    /// A model held in a safetensors checkpoint directory sleeps and wakes with every shard.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_woken_checkpoint_directory_gives_the_same_logits() {
        use crate::inference::generic_transformer::tiny_model;
        let dir = tiny_model::write_quant_checkpoint("sleep-dir", 2, 2);
        save_tokenizer(&dir.join("tokenizer.json"));
        sleeps_and_wakes("sleep-dir", dir.clone(), 5).await;
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The smallest model of the store, slept and woken against a cold read from disk: prints
    /// both times and requires the same logits.
    #[tokio::test(flavor = "multi_thread")]
    #[cfg_attr(
        not(all(feature = "card-tests", feature = "model-tests")),
        ignore = "needs a model in the configured Ollama store, and a card to show the gain"
    )]
    async fn waking_beats_a_cold_load() {
        let config = crate::config::Config::load_test();
        let root = config
            .ollama_models_dir
            .as_ref()
            .and_then(|d| d.paths().into_iter().next())
            .expect("a configured store");
        let library = root.join("manifests/registry.ollama.ai/library");
        let mut best: Option<(u64, String)> = None;
        for name in std::fs::read_dir(&library).unwrap().flatten() {
            for tag in std::fs::read_dir(name.path()).unwrap().flatten() {
                let id = format!(
                    "{}:{}",
                    name.file_name().to_string_lossy(),
                    tag.file_name().to_string_lossy()
                );
                let probe = LlmEngine::with_config(InferenceConfig {
                    model_id: id.clone(),
                    models_dir: Some(root.clone()),
                    ..InferenceConfig::default()
                });
                let Some(size) = probe.sleep_files().map(|files| image_bytes(&files)) else {
                    continue;
                };
                if best.as_ref().is_none_or(|(s, _)| size < *s) {
                    best = Some((size, id));
                }
            }
        }
        let (_, model_id) = best.expect("a model in the store");
        wake_against_cold_load(&model_id, Some(root)).await;
    }

    /// The smallest text checkpoint directory of the configured hub store, measured as
    /// `waking_beats_a_cold_load` measures a GGUF.
    #[tokio::test(flavor = "multi_thread")]
    #[cfg_attr(
        not(all(feature = "card-tests", feature = "model-tests")),
        ignore = "needs a checkpoint directory in the configured hub store, and a card to show the gain"
    )]
    async fn waking_a_checkpoint_directory_beats_a_cold_load() {
        let mut best: Option<(u64, String, PathBuf)> = None;
        for root in LlmEngine::with_config(InferenceConfig::default()).hub_roots() {
            let Ok(repos) = std::fs::read_dir(&root) else {
                continue;
            };
            for repo in repos.flatten() {
                let name = repo.file_name().to_string_lossy().to_string();
                let Some((org, model)) = name
                    .strip_prefix("models--")
                    .and_then(|n| n.split_once("--"))
                else {
                    continue;
                };
                let Some(snap) = super::load::resolve_awq_dir(&repo.path().to_string_lossy())
                else {
                    continue;
                };
                let id = format!("{org}/{model}");
                let probe = LlmEngine::with_config(InferenceConfig {
                    model_id: id.clone(),
                    models_dir: Some(PathBuf::from(&snap)),
                    ..InferenceConfig::default()
                });
                let Some(size) = probe.sleep_files().map(|files| image_bytes(&files)) else {
                    continue;
                };
                if best.as_ref().is_none_or(|(s, ..)| size < *s) {
                    best = Some((size, id, PathBuf::from(snap)));
                }
            }
        }
        let (_, model_id, dir) = best.expect("a checkpoint directory in the store");
        wake_against_cold_load(&model_id, Some(dir)).await;
    }

    /// Bytes of `files`.
    fn image_bytes(files: &[PathBuf]) -> u64 {
        files
            .iter()
            .filter_map(|f| std::fs::metadata(f).ok())
            .map(|m| m.len())
            .sum()
    }

    /// Bytes this process has read from the storage layer, page cache hits excluded.
    fn disk_read_bytes() -> u64 {
        std::fs::read_to_string("/proc/self/io")
            .ok()
            .and_then(|io| {
                io.lines()
                    .find_map(|l| l.strip_prefix("read_bytes: "))
                    .and_then(|v| v.trim().parse().ok())
            })
            .unwrap_or(0)
    }

    /// Bytes in use on the first card, `None` without one.
    fn card_used_bytes() -> Option<u64> {
        #[cfg(feature = "gpu")]
        {
            let card = Device::new_cuda(0).ok()?;
            let (free, total) = crate::tensor::cuda_ext::mem_get_info(&card).ok()?;
            Some((total - free) as u64)
        }
        #[cfg(not(feature = "gpu"))]
        None
    }

    /// Loads the model 3 times from the disk and 3 times from its sleep image.
    ///
    /// Prints each time, the bytes read from the disk and the card memory before the sleep,
    /// asleep and after the wake.
    /// Requires the logits of the cold load after each wake, and no byte read from the disk by
    /// a wake.
    async fn wake_against_cold_load(model_id: &str, models_dir: Option<PathBuf>) {
        use crate::inference::place::sleep::{forget, resident_bytes};
        // The load log names the plan and the phases of each load.
        let _ = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::INFO)
            .with_test_writer()
            .try_init();
        let engine = LlmEngine::with_config(InferenceConfig {
            model_id: model_id.to_string(),
            models_dir,
            context_length: 512,
            ..InferenceConfig::default()
        });
        let files = engine.sleep_files().unwrap();
        let size = image_bytes(&files);
        let prompt: Vec<u32> = (1..40).collect();
        let mb = |b: Option<u64>| b.map_or("none".to_string(), |b| format!("{} MB", b / 1_000_000));
        // The first load of a process also starts the card runtime.
        engine.load_model().await.unwrap();
        engine.unload().await.unwrap();
        let sleepers = Sleepers::default();
        let mut rows = Vec::new();
        for round in 0..3 {
            files.iter().for_each(|f| forget(f));
            let cached: u64 = files.iter().map(|f| resident_bytes(f)).sum();
            let read = disk_read_bytes();
            let t = std::time::Instant::now();
            engine.load_model().await.unwrap();
            let cold = t.elapsed().as_secs_f64();
            let cold_read = disk_read_bytes() - read;
            let reference = logit_bits(&engine, &prompt).await;
            let loaded = card_used_bytes();
            let t = std::time::Instant::now();
            let (_, unpinned) = sleepers.sleep(model_id, &files).expect("the files fit");
            let pinned = unpinned.is_none();
            let image = t.elapsed().as_secs_f64();
            engine.unload().await.unwrap();
            let asleep = card_used_bytes();
            files.iter().for_each(|f| forget(f));
            let read = disk_read_bytes();
            let t = std::time::Instant::now();
            engine.load_model().await.unwrap();
            let wake = t.elapsed().as_secs_f64();
            let wake_read = disk_read_bytes() - read;
            sleepers.release(model_id);
            assert_eq!(reference, logit_bits(&engine, &prompt).await);
            let woken = card_used_bytes();
            let layers = placed(&engine).await;
            engine.unload().await.unwrap();
            rows.push((cold, wake, wake_read));
            eprintln!(
                "sleep round {round}: {model_id} {} files {} MB placed {layers}, cold load {cold:.2}s \
                 reading {} MB with {} MB cached, sleep {image:.2}s pinned {pinned}, wake {wake:.2}s \
                 reading {} MB, card loaded {}, asleep {}, woken {}",
                files.len(),
                size / 1_000_000,
                cold_read / 1_000_000,
                cached / 1_000_000,
                wake_read / 1_000_000,
                mb(loaded),
                mb(asleep),
                mb(woken),
            );
        }
        let best_cold = rows.iter().map(|r| r.0).fold(f64::MAX, f64::min);
        let worst_wake = rows.iter().map(|r| r.1).fold(0.0, f64::max);
        eprintln!("{model_id}: best cold load {best_cold:.2}s, worst wake {worst_wake:.2}s");
        assert!(
            rows.iter().all(|r| r.2 == 0),
            "a wake read the disk: {rows:?}"
        );
    }
}

#[cfg(test)]
mod drafter_choice_tests {
    use super::can_draft;

    /// A drafter on the host alone pays only for a target that is on the host too.
    #[test]
    fn a_drafter_on_the_host_pays_only_for_a_target_on_the_host() {
        use super::placement_can_pay;
        assert!(placement_can_pay(true, false));
        assert!(placement_can_pay(false, true));
        assert!(placement_can_pay(true, true));
        assert!(!placement_can_pay(false, false));
    }

    /// A drafter padded to fewer logit rows than its target drafts for it; one with more rows,
    /// or another ordinary vocabulary, does not.
    #[test]
    fn a_drafter_padded_to_fewer_rows_drafts() {
        assert!(can_draft(7, 152_064, 7, 151_936));
        assert!(can_draft(7, 151_936, 7, 151_936));
        assert!(!can_draft(7, 151_936, 7, 152_064));
        assert!(!can_draft(7, 151_936, 8, 151_936));
        assert!(!can_draft(7, 151_936, 7, 0));
    }
}
