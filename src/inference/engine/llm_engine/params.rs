//! Split out of the parent module; see its header for what this file is part of.
//!
//! `use super::*` keeps the names its items referred to before the split in reach.

use super::*;

/// How much exactness a streamed model may give up for speed, as a policy the engine turns into
/// a measured divergence budget (see `routing_calibration`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum QualityLevel {
    /// The output of the full model, bit for bit.
    #[default]
    Exact,
    /// Differences no larger than the model's own run-to-run numerical noise.
    Balanced,
    /// More speed for small, measured differences: a fixed multiple of that noise.
    Fast,
}

/// Every trade between fidelity to the published model and speed or memory, chosen by one
/// level. A knob the configuration sets explicitly wins over the level's value for it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Fidelity {
    /// What the published model computes in float, within float rounding: weights as stored,
    /// a full-width cache, no shifted context.
    Reference,
    /// Eight-bit weights where the model fits, four where it spills, a Q8 cache and a shifted
    /// context.
    #[default]
    Balanced,
    /// Four-bit weights, recorded drafts, and the streamed experts' measured shortcuts.
    Fast,
}

/// The format float projections are held in at load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FloatWeights {
    /// As the file stores them: F16 on a card for a BF16 checkpoint, F32 on the host.
    AsStored,
    /// Eight bits where the plan keeps the stack on one kind of memory, four where it spills.
    ByPlan,
    /// Four bits everywhere.
    FourBit,
}

impl Fidelity {
    pub fn name(self) -> &'static str {
        match self {
            Fidelity::Reference => "reference",
            Fidelity::Balanced => "balanced",
            Fidelity::Fast => "fast",
        }
    }

    /// The choices the level makes on its own, for the start-up log.
    pub fn summary(self) -> &'static str {
        match self {
            Fidelity::Reference => {
                "float weights as stored, full-width cache, IEEE F32 GEMM, no context shift"
            }
            Fidelity::Balanced => {
                "float weights as stored when they fit, else in 8 or 4 bits, Q8 cache where \
                 served, TF32 GEMM, context shift"
            }
            Fidelity::Fast => {
                "float weights in 4 bits, Q8 cache where served, TF32 GEMM, context shift"
            }
        }
    }

    pub fn float_weights(self) -> FloatWeights {
        match self {
            Fidelity::Reference => FloatWeights::AsStored,
            Fidelity::Balanced => FloatWeights::ByPlan,
            Fidelity::Fast => FloatWeights::FourBit,
        }
    }

    /// Whether a model whose head shape the quantised kernels serve takes a Q8 cache.
    pub fn quantizes_cache(self) -> bool {
        self != Fidelity::Reference
    }

    /// Whether a load may hold values narrower than the model computes them.
    /// At `reference` a card keeps its cache at the model's width.
    /// At `reference` the host keeps the cache of a sink or gemma4 layer at the model's width.
    /// At `reference` a half matrix over several rows on a card reads the rows in F32.
    /// At `reference` a card keeps a float output head in its stored format.
    /// At `reference` an F16 weight on the host reads the rows in F32.
    /// At `reference` the host keeps the block projections of a float video checkpoint as stored.
    /// At `reference` a 4-bit BitsAndBytes projection is held in the width its state names.
    /// At `reference` Stable Audio, EzAudio and ACE-Step hold their projections and kernels in F32.
    pub fn narrows(self) -> bool {
        self != Fidelity::Reference
    }

    /// Whether float GEMMs on a card reduce in TF32 and fast BF16 rather than in IEEE F32.
    pub fn reduces_gemm(self) -> bool {
        self != Fidelity::Reference
    }

    /// Whether a conversation past the window keeps its resident tail, re-phased.
    pub fn shifts_context(self) -> bool {
        self != Fidelity::Reference
    }

    /// Whether the drafts are recorded at this level.
    pub fn recorded_drafts(self) -> bool {
        self == Fidelity::Fast
    }

    /// The quality of the weights and of the cache at this level.
    pub fn quality(self) -> QualityLevel {
        match self {
            Fidelity::Fast => QualityLevel::Fast,
            _ => QualityLevel::Exact,
        }
    }

    /// The expert variants the placement takes at this level.
    pub fn expert_variants(self) -> crate::inference::place::expert_variants::VariantChoice {
        use crate::inference::place::expert_variants::VariantChoice;
        match self {
            Fidelity::Reference => VariantChoice::Largest,
            Fidelity::Balanced => VariantChoice::Plan,
            Fidelity::Fast => VariantChoice::Smallest,
        }
    }
}

/// The prompt as the window admits it, at every fidelity level. A prompt longer than the
/// window is refused: cut, it could lose its system prompt or its tool instructions and still
/// read as a plausible answer. A prompt that fits but leaves too little room for the answer
/// keeps its first token and its tail, through the image sentinel when there is one. A window
/// of 0 is unbounded.
pub(super) fn prompt_in_window(
    tokens: Vec<u32>,
    kv_window: usize,
    want_gen: usize,
    sentinel: Option<u32>,
) -> Result<Vec<u32>, String> {
    if kv_window > 0 && tokens.len() > kv_window {
        return Err(format!(
            "the prompt is {} tokens and the context window is {kv_window}; shorten the \
             conversation or load the model with a larger num_ctx",
            tokens.len()
        ));
    }
    Ok(match sentinel {
        Some(s) => clamp_qwen35_prompt_to_window(tokens, kv_window, want_gen, s),
        None => clamp_prompt_to_window(tokens, kv_window, want_gen),
    })
}

/// Check whether an error indicates a CUDA out-of-memory condition. Used to
/// distinguish recoverable load failures (retry via split) from real errors,
/// and recoverable runtime allocation failures (retry with a smaller prefill
/// chunk) from genuine compute errors.
/// Truncate a tokenized prompt so it fits the model's KV window, reserving room
/// for `want_gen` generation tokens. A prompt longer than the window would overflow
/// the KV cache and break the prefill attention mask (scores [chunk, kv>ctx] vs
/// mask [chunk, ctx]) -> a crash. Keeps the first token (BOS/template start) and the
/// most-recent tail (the actual query), matching ollama's num_ctx behaviour.
/// `kv_window` = the effective KV capacity (config context ∧ model context ∧ request).
/// The effective KV window = min(model context, config/user cap, per-request num_ctx).
/// The KV cache is allocated with the config cap (`user_context_length`), NOT the model's
/// advertised GGUF context (e.g. mistral-nemo advertises 1024000 but is capped far lower),
/// so bound by both. `config_ctx == 0` means "no user cap" -> fall back to the model context.
pub(super) fn effective_kv_window(
    model_ctx: usize,
    config_ctx: usize,
    req_ctx: Option<usize>,
) -> usize {
    let base = if config_ctx > 0 {
        model_ctx.min(config_ctx)
    } else {
        model_ctx
    };
    req_ctx.map(|c| c.min(base)).unwrap_or(base)
}

/// Splice control tokens a pixtral vision prefill adds around the image
/// region: `[BOS][INST] <imgxN> [IMG_END] ...text... [/INST]`. Moondream only
/// prepends BOS (1); using the larger pixtral bound for both merely
/// over-reserves 3 tokens.
pub(super) const VISION_SPLICE_CONTROL_TOKENS: usize = 4;

/// KV positions a vision request occupies IN ADDITION to the tokenized text
/// prompt. Image embeddings are spliced into the prefill AFTER tokenization
/// (`forward_pixtral_spliced` / `forward_with_img`), so `clamp_prompt_to_window`
/// alone cannot bound the real prefill length - the text clamp must reserve
/// room for the embeds + splice control tokens. Without this reservation a
/// large image + long question overflows the allocated KV (`kv_ctx`): every
/// layer's Q8 KV append fails past `max_seq_len`, silently falls back to
/// F-dtype, and the subsequent CUDA-graph decode captures an empty graph ->
/// degenerate repeated-token output (historically: a mask-broadcast panic).
pub(super) fn vision_extra_kv(image_embeds: Option<&Tensor>) -> usize {
    image_embeds
        .and_then(|t| t.dim(1).ok())
        .map(|n| n + VISION_SPLICE_CONTROL_TOKENS)
        .unwrap_or(0)
}

/// Same accounting for the qwen35moe (Qwen3-VL) vision path: the prompt carries one
/// `image_token` sentinel per vision item that `forward_qwen35_vision` expands in place to
/// `n_merged = (gh/2).(gw/2)` copies (spatial_merge_size=2) BEFORE the ViT splice, so the real
/// prefill length exceeds the tokenized prompt by `n_merged - 1` per item. Without reserving
/// these, a large image + long question overflows the context window as a single monolithic
/// prefill (`heads x seq² x f32` attention scores -> VRAM OOM at long context).
pub(super) fn qwen35_vision_extra_kv(items: &[(Tensor, (usize, usize))]) -> usize {
    items
        .iter()
        .map(|&(_, (gh, gw))| ((gh / 2) * (gw / 2)).saturating_sub(1))
        .sum()
}

/// Prompt clamp for qwen35-VL: the image lives IN the token stream as a single
/// front-positioned sentinel, and the generic `clamp_prompt_to_window`
/// (BOS + tail) would drop it - turning an over-long request into a hard
/// "sentinel missing" error. Preserve the head THROUGH the sentinel (chat
/// preamble + vision markers), then fill the remaining budget with the prompt
/// tail (same keep-the-recent-text semantics as the generic clamp).
pub(super) fn clamp_qwen35_prompt_to_window(
    tokens: Vec<u32>,
    kv_window: usize,
    want_gen: usize,
    sentinel: u32,
) -> Vec<u32> {
    // The head is kept through the last sentinel: every vision item stays in the prompt.
    let Some(si) = tokens.iter().rposition(|&t| t == sentinel) else {
        return clamp_prompt_to_window(tokens, kv_window, want_gen);
    };
    if kv_window == 0 || tokens.len() <= 1 {
        return tokens;
    }
    let reserve = want_gen.max(1).min(kv_window / 8).max(16);
    let budget = kv_window.saturating_sub(reserve).max(1);
    if tokens.len() <= budget {
        return tokens;
    }
    let head_len = si + 1;
    if head_len >= budget {
        // Even the pre-image region overflows the budget; nothing sensible to
        // preserve - generic clamp (the request then fails with the clean
        // "sentinel missing" prefill error rather than a KV overflow).
        return clamp_prompt_to_window(tokens, kv_window, want_gen);
    }
    let orig = tokens.len();
    let tail_len = budget - head_len; // orig > budget ⇒ tail starts after the sentinel
    let mut out = Vec::with_capacity(budget);
    out.extend_from_slice(&tokens[..head_len]);
    out.extend_from_slice(&tokens[orig - tail_len..]);
    warn!("prompt {orig} tok > context window {kv_window}; truncated to {} (head incl. image sentinel + last {tail_len} tokens)",
        out.len());
    out
}

/// The request's `context` prefix ahead of the freshly tokenized prompt. Applied to the
/// raw ids, BEFORE the window clamp and any sentinel logic, so the replayed history is
/// exactly what the window trims and what the prompt cache can match.
pub(super) fn with_prefix_tokens(params: &GenerationParams, ids: &[u32]) -> Vec<u32> {
    match &params.prefix_tokens {
        Some(pre) if !pre.is_empty() => pre.iter().copied().chain(ids.iter().copied()).collect(),
        _ => ids.to_vec(),
    }
}

pub(super) fn clamp_prompt_to_window(
    tokens: Vec<u32>,
    kv_window: usize,
    want_gen: usize,
) -> Vec<u32> {
    if kv_window == 0 || tokens.len() <= 1 {
        return tokens;
    }
    // Reserve for generation, but never sacrifice more than an eighth of the window to it: a
    // client that allows a huge reply (an agent asks for 32000) does not need that room, and the
    // reply is cut at the window anyway.
    let reserve = want_gen.max(1).min(kv_window / 8).max(16);
    let budget = kv_window.saturating_sub(reserve).max(1);
    if tokens.len() <= budget {
        return tokens;
    }
    let orig = tokens.len();
    let tail_len = budget.saturating_sub(1);
    let mut out = Vec::with_capacity(budget);
    out.push(tokens[0]); // preserve BOS / template start
    out.extend_from_slice(&tokens[orig - tail_len..]);
    warn!("prompt {orig} tok > context window {kv_window}; truncated to {} (BOS + last {tail_len} tokens)",
        out.len());
    out
}

pub(super) static RAYON_INIT: Once = Once::new();

/// Inference configuration for the language engine
#[derive(Clone)]
pub struct InferenceConfig {
    /// Model ID
    pub model_id: String,
    /// The window to load with; 0 is the model's own. A request's `num_ctx` sets it.
    pub context_length: usize,
    /// Data type for model weights
    pub dtype: crate::tensor::DType,
    /// The card a single-card load is pinned to, set by code that places a companion model
    /// (a drafter) on purpose. `None` loads on the fastest card, as placement decides.
    pub device_index: Option<usize>,
    /// Copies of the model to serve side by side, each whole on a card of its own: requests
    /// spread over them. One copy is the model once.
    pub replicas: usize,
    /// Directory of the disk tier under the snapshots: token blocks of KV at the cache's
    /// own dtype, shared between sequences by prefix, one manifest per sequence. `None`
    /// keeps snapshots in memory only.
    pub kv_disk_dir: Option<String>,
    /// The instance that reads long prompts for this one and hands back their KV cache.
    pub prefill_peer: Option<String>,
    /// Whether attention layers' caches are cut over every card.
    pub context_parallel: bool,
    /// Whether drafts are verified in recorded windows, the model's draft head guessing where
    /// they are.
    pub recorded_drafts: bool,
    /// Where the model's probes write the tensors they dump; none unless configured.
    pub probe_dump_dir: Option<String>,
    /// A routing profile that fills the expert caches at the load, before any prompt; a
    /// missing file is skipped.
    pub expert_profile: Option<String>,
    /// Where the routing counts, the loaded profile's included, are written after each
    /// request.
    pub expert_profile_save: Option<String>,
    /// Bytes the disk tier may hold, in GiB; 0 for no limit. Least recently used
    /// sequences go first.
    pub kv_disk_budget_gb: f64,
    /// Seconds a conversation's kept state stays after its last turn; 0 keeps it until the
    /// memory is needed.
    pub kv_lease_secs: u64,
    /// Directory of the on-disk cache of DeepSeek V4.1 decode states (prompt-derived KV
    /// tensors, no text). `None` keeps the cache off.
    pub state_cache_dir: Option<String>,
    /// Bytes the decode-state cache may hold, in GiB; 0 derives it from the free space.
    pub state_cache_budget_gb: f64,
    /// Where `/v1/files` keeps uploads and batch outputs; `None` uses `files/` beside
    /// the model store.
    pub files_dir: Option<String>,
    /// The model `/v1/moderations` asks to judge; `None` answers 501.
    pub moderation_model: Option<String>,
    /// The origin clients reach this server at, for the URLs it hands out; `None` uses
    /// the request\'s `Host`.
    pub public_url: Option<String>,
    /// Per-request caps on images, pixels and audio seconds, and the hosts an image given
    /// by URL is fetched from.
    pub media_limits: crate::api::media_limits::MediaLimits,
    /// How much exactness a streamed model may give up for speed.
    pub quality: QualityLevel,
    /// Which of a model's files each routed expert is read from, when its manifest names more
    /// than one.
    pub expert_variants: crate::inference::place::expert_variants::VariantChoice,
    /// The level that chooses the weight format, the cache format and the shifted context.
    /// `recorded_drafts`, `quality` and `expert_variants` above are already resolved against
    /// it.
    pub fidelity: Fidelity,
    /// Progress callback
    pub progress_callback: Option<std::sync::Arc<dyn Fn(u64, u64) + Send + Sync>>,
    /// Models directory (for finding model files)
    pub models_dir: Option<PathBuf>,
    /// Disable Arc/OpenCL layers (test mode - filters devices before HeteroPlan)
    pub disable_arc_layers: bool,
    /// Disable CUDA (test mode - filters devices before HeteroPlan)
    pub disable_cuda: bool,
    /// Force all layers to CUDA, disabling heterogeneous distribution
    /// Eliminates device transfers, confirms bottleneck location
    pub force_cuda_only_layers: bool,
    /// KV-cache storage quantization. `Off` keeps K/V as the model dtype;
    /// `Q8` stores both as Q8_0 blocks (half VRAM, slight quality drift).
    /// Model-load-time only - changing this after load has no effect.
    pub kv_quant: KvQuant,
    /// The layers `[from, to)` this load holds when it is one segment of a stack that other
    /// nodes run the rest of; `None` loads the whole stack. Set by the cluster when it places a
    /// segment here, never read from the configuration.
    pub layer_share: Option<(usize, usize)>,
}

/// KV-cache storage mode for per-layer caches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvQuant {
    /// Store K and V at the model's native dtype (existing behavior).
    #[default]
    Off,
    /// Store K and V as Q8_0 blocks. Halves KV memory footprint;
    /// introduces a small quant error (~0.55-0.78% vs F32 reference)
    /// that in practice is below the noise floor of coding outputs.
    Q8,
    /// Store K and V as Q4_0 blocks (1 fp16 scale + 16 bytes per 32
    /// elements). Quarters the native-dtype footprint - enables 128K
    /// contexts on 16 GB GPUs. Decode goes through a dequant-to-F16 path
    /// until fused Q4 attention kernels land, so
    /// expect slower single-token decode than `Q8` until then.
    Q4,
}

impl std::fmt::Debug for InferenceConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InferenceConfig")
            .field("model_id", &self.model_id)
            .field("context_length", &self.context_length)
            .field("dtype", &self.dtype)
            .field("models_dir", &self.models_dir)
            .field("progress_callback", &"<closure>")
            .finish()
    }
}

impl Default for InferenceConfig {
    fn default() -> Self {
        Self {
            model_id: "default".to_string(),
            context_length: 0,
            dtype: crate::tensor::DType::F16,
            device_index: None,
            replicas: 1,
            kv_disk_dir: None,
            prefill_peer: None,
            context_parallel: false,
            recorded_drafts: false,
            probe_dump_dir: None,
            expert_profile: None,
            expert_profile_save: None,
            kv_disk_budget_gb: 0.0,
            kv_lease_secs: 1800,
            state_cache_dir: None,
            state_cache_budget_gb: 0.0,
            files_dir: None,
            moderation_model: None,
            public_url: None,
            media_limits: crate::api::media_limits::MediaLimits::default(),
            quality: QualityLevel::Exact,
            expert_variants: Default::default(),
            fidelity: Fidelity::Balanced,
            progress_callback: None,
            models_dir: None,
            disable_arc_layers: false,
            disable_cuda: false,
            force_cuda_only_layers: false,
            kv_quant: KvQuant::Off,
            layer_share: None,
        }
    }
}

/// Why a generation ended, as the engine saw it end.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FinishReason {
    /// The model emitted an end-of-sequence token.
    Eos,
    /// The token cap was reached.
    MaxTokens,
    /// One of the request's stop sequences was matched: this one.
    StopSequence(String),
    /// The grammar admitted no further token.
    Grammar,
    /// The client went away before the end.
    Disconnect,
}

impl FinishReason {
    /// Ollama's `done_reason`.
    pub fn ollama(&self) -> &'static str {
        match self {
            FinishReason::MaxTokens => "length",
            _ => "stop",
        }
    }
    /// OpenAI's `finish_reason`.
    pub fn openai(&self) -> &'static str {
        match self {
            FinishReason::MaxTokens => "length",
            _ => "stop",
        }
    }
    /// Anthropic's `stop_reason` and, for a stop sequence, the sequence.
    pub fn anthropic(&self) -> (&'static str, Option<&str>) {
        match self {
            FinishReason::MaxTokens => ("max_tokens", None),
            FinishReason::StopSequence(s) => ("stop_sequence", Some(s.as_str())),
            _ => ("end_turn", None),
        }
    }
}

/// One generated token's log-probability, with the alternatives asked for, each
/// decoded so a surface can print it.
#[derive(Debug, Clone)]
pub struct TokenLogprob {
    pub token: u32,
    pub text: String,
    pub logprob: f32,
    pub top: Vec<(u32, String, f32)>,
}

/// The log-probabilities a streamed request has drawn and its handler has not sent yet.
///
/// Each request carries its own queue.
/// The entries of one request never reach another.
#[derive(Debug, Clone, Default)]
pub struct DrawnLogprobs(std::sync::Arc<std::sync::Mutex<Vec<TokenLogprob>>>);

impl DrawnLogprobs {
    /// Moves `drawn` to the end of the queue, leaving it empty.
    pub fn append(&self, drawn: &mut Vec<TokenLogprob>) {
        if let Ok(mut q) = self.0.lock() {
            q.append(drawn);
        }
    }

    /// The entries drawn since the last call, oldest first.
    pub fn take(&self) -> Vec<TokenLogprob> {
        self.0
            .lock()
            .map(|mut q| std::mem::take(&mut *q))
            .unwrap_or_default()
    }
}

/// Result of a generation call, including timing and token count metrics.
#[derive(Debug, Clone)]
pub struct GenerationResult {
    /// The FULL token sequence: replayed context + prompt + completion.
    ///
    /// The ollama API returns this as `context` so a client can continue a
    /// conversation without resending its history. It carried the completion
    /// alone for a while, which is a valid-looking value that silently loses
    /// the client's history each turn - the ollama semantics is the whole
    /// conversation, and the next request replays it as the prefix.
    pub tokens: Vec<u32>,
    /// The generated text
    pub text: String,
    /// Prompt positions the model read for the request.
    /// The positions the cache served are in `cached_prompt_tokens`.
    pub prompt_eval_count: u64,
    /// Time spent evaluating the prompt (nanoseconds)
    pub prompt_eval_duration: u64,
    /// Number of tokens actually generated
    pub eval_count: u64,
    /// Time spent generating tokens (nanoseconds), excludes prompt eval
    pub eval_duration: u64,
    /// Prompt tokens served from the resident KV rather than prefilled.
    pub cached_prompt_tokens: u64,
    pub finish_reason: FinishReason,
    /// Per generated token, when `top_logprobs` asked for them.
    pub logprobs: Vec<TokenLogprob>,
}

/// Per-request generation parameters that override InferenceConfig defaults
#[derive(Debug, Clone, Default)]
pub struct GenerationParams {
    /// Max tokens to generate (overrides config.max_tokens if set)
    pub max_tokens: Option<usize>,
    /// The cap of the whole request when this pass is the first of several over one prompt.
    /// The passes after it go on from where it stops, so the answer's room is sized on it.
    /// `Some(None)` is a request without a cap.
    pub request_max_tokens: Option<Option<usize>>,
    /// Conversation-so-far token prefix (ollama `context`), prepended before the
    /// window clamp so the history is what the window trims.
    pub prefix_tokens: Option<Vec<u32>>,
    /// Temperature for sampling (0.0 = argmax, 1.0+ = flat)
    pub temperature: Option<f32>,
    /// Top-P nucleus sampling threshold (0.0-1.0)
    pub top_p: Option<f32>,
    /// Top-K sampling (keep only top K tokens)
    pub top_k: Option<usize>,
    /// Random seed for reproducibility
    pub seed: Option<u64>,
    /// Stop sequences (generate until one is encountered)
    pub stop_sequences: Vec<String>,
    /// Early exit threshold: if Some(threshold), exit after CUDA if confidence > threshold
    pub early_exit_threshold: Option<f32>,
    /// Repetition penalty (1.0 = no penalty, >1.0 = penalize repeated tokens)
    /// Default: 1.1 (matches Ollama default)
    pub repeat_penalty: Option<f32>,
    /// How many recent tokens to consider for repetition penalty
    /// Default: 64 (matches Ollama default)
    pub repeat_last_n: Option<usize>,
    /// Per-request context window override (Ollama's `num_ctx`).
    /// If set, caps the effective context length for this request.
    /// Falls back to the model's loaded context_length when None.
    pub context_length: Option<usize>,
    /// Opaque session identifier. When two consecutive requests with the same
    /// session id share a token prefix, the KV cache is reused and only the
    /// new suffix gets prefilled. Set via Ollama option `session_id` or the
    /// OpenAI `user` field.
    pub session_id: Option<String>,
    /// The caller whose cached prefixes this request may reuse and extend.
    /// Set from the request being served, never by the caller.
    pub cache_scope: crate::inference::engine::cache_scope::CacheScope,
    /// Bytes of the prompt that the next turn of its conversation renders the same: the
    /// prompt up to where the assistant's turn opens. A model that cannot rewind its state
    /// keeps the state at that point.
    pub stable_prefix: Option<usize>,
    /// Grammar-constrained decoding. Accepted shapes:
    ///   - `"json_object"`              -> bare JSON object output
    ///   - `"json_schema:<schema>"`     -> `<schema>` is a JSON-encoded JSON Schema
    ///   - `"lark:<grammar>"`           -> `<grammar>` is a Lark grammar
    ///
    /// When set, `generate()` dispatches to a dedicated sequential-decode
    /// path that masks logits with the parser's allowed-token bitset before
    /// every sample. Speculative/PLD paths are bypassed.
    pub grammar: Option<String>,
    /// Added to the named tokens' logits before every draw; `-inf` bans a token.
    pub logit_bias: Option<std::collections::HashMap<u32, f32>>,
    /// Report each drawn token's log-probability with this many alternatives; `Some(0)`
    /// reports the drawn token alone. Costs a host copy of the logits per token.
    pub top_logprobs: Option<usize>,
    /// Where a stream puts the log-probabilities of its tokens for its handler.
    pub drawn_logprobs: DrawnLogprobs,
    /// Raised when the request's client goes away.
    /// The generation loops read it between tokens, the prompt reading after each chunk.
    /// Each request carries its own, so a request that ends never stops another.
    pub cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// The token rules, stop tokens and prompt cut a request adds to the knobs above.
    pub rules: RequestRules,
    /// Hears the prompt's reading and the request's own figures, when the handler reports them.
    pub probe: Option<std::sync::Arc<crate::request_metrics::RequestProbe>>,
    /// The prompt is read for the prefill peer that asked for it: it is never handed over.
    pub for_peer: bool,
}

/// Which end of a prompt a cut to `truncate_prompt_tokens` keeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TruncationSide {
    /// Drops the start: the last tokens stay.
    #[default]
    Left,
    /// Drops the end: the first tokens stay.
    Right,
}

/// A prompt cut to a number of tokens, from one side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptTruncation {
    pub keep: usize,
    pub side: TruncationSide,
}

/// What a request asks of the draw and of the end of its generation beyond the shared knobs:
/// tokens it bans or allows, a floor under the probabilities, a length before which it may not
/// end, the tokens that end it, how its text is decoded and how much of its prompt is read.
#[derive(Debug, Clone, Default)]
pub struct RequestRules {
    /// Tokens whose probability is below this share of the most probable token's are dropped.
    pub min_p: Option<f32>,
    /// The only tokens that may be drawn.
    pub allowed_token_ids: Option<Vec<u32>>,
    /// Words the generation never writes: their last token is banned wherever the tokens
    /// before it were just written.
    pub bad_words: Vec<String>,
    /// Tokens generated before an end token or a stop sequence may end the generation.
    pub min_tokens: usize,
    /// The model's end tokens and its default stop sequences end nothing.
    pub ignore_eos: bool,
    /// Tokens that end the generation besides the model's own.
    pub stop_token_ids: Vec<u32>,
    /// The text keeps the special tokens the generation drew.
    pub keep_special_tokens: bool,
    /// The prompt is cut to this many tokens before it is read.
    pub truncate_prompt: Option<PromptTruncation>,
    /// A prefix cached for this request is shared only with requests naming the same salt.
    pub cache_salt: Option<String>,
    /// The adapters the request adds to the base model, by name, each at its strength.
    pub adapters: Vec<(String, f32)>,
}

impl RequestRules {
    /// Whether the request decodes one token per step on the sequential path: its rules read
    /// the tokens already generated, or mask the whole row, or keep its prefix to itself, or
    /// it selects adapters.
    pub fn decodes_sequentially(&self) -> bool {
        self.sequential_cause().is_some()
    }

    /// The first rule that sends the request to the sequential path, `None` for none.
    pub fn sequential_cause(&self) -> Option<&'static str> {
        [
            (self.min_p.is_some(), "a probability floor"),
            (self.allowed_token_ids.is_some(), "a list of allowed tokens"),
            (!self.bad_words.is_empty(), "banned words"),
            (self.min_tokens > 0, "a minimum length"),
            (self.keep_special_tokens, "special tokens kept in the text"),
            (self.cache_salt.is_some(), "a prefix kept to itself"),
            (!self.adapters.is_empty(), "adapters"),
        ]
        .into_iter()
        .find_map(|(holds, cause)| holds.then_some(cause))
    }

    /// The tokens that end this request: the model's end tokens, unless the request ignores
    /// them, and the request's stop tokens.
    pub fn end_tokens(&self, eos: u32, eos_extra: &[u32]) -> Vec<u32> {
        let mut ends = if self.ignore_eos {
            Vec::new()
        } else {
            std::iter::once(eos)
                .chain(eos_extra.iter().copied())
                .collect()
        };
        for &t in &self.stop_token_ids {
            if !ends.contains(&t) {
                ends.push(t);
            }
        }
        ends
    }
}

impl GenerationParams {
    /// Whether only the serial path serves the request: it reads log-probabilities, follows a
    /// grammar, or carries token rules the sequential decode applies.
    pub fn reads_serially(&self) -> bool {
        self.top_logprobs.is_some() || self.grammar.is_some() || self.rules.decodes_sequentially()
    }

    /// The tokens the request's answer may write over all its passes.
    pub fn answer_cap(&self) -> Option<usize> {
        self.request_max_tokens.unwrap_or(self.max_tokens)
    }

    /// Whether the request was abandoned.
    pub fn cancelled(&self) -> bool {
        self.cancel
            .as_ref()
            .is_some_and(|f| f.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// The model's stop sequences when the request names none of its own. A request that
    /// ignores the model's end keeps none of them: they are that end written as text.
    pub fn with_default_stops(mut self, stops: &[String]) -> Self {
        if self.stop_sequences.is_empty() && !self.rules.ignore_eos {
            self.stop_sequences = stops.to_vec();
        }
        self
    }
}

/// The prompt's tokens as the request reads them: the `context` prefix ahead of the freshly
/// tokenized prompt, then cut to the request's `truncate_prompt_tokens`. Applied before the
/// window clamp, so the window trims what the request kept.
pub(super) fn request_prompt_tokens(params: &GenerationParams, ids: &[u32]) -> Vec<u32> {
    let tokens = with_prefix_tokens(params, ids);
    match params.rules.truncate_prompt {
        Some(cut) if cut.keep < tokens.len() => match cut.side {
            TruncationSide::Left => tokens[tokens.len() - cut.keep..].to_vec(),
            TruncationSide::Right => tokens[..cut.keep].to_vec(),
        },
        _ => tokens,
    }
}

// The per-architecture dispatch enum (`ModelVariant`) was replaced by the
// `ModelBackend` trait - see `crate::inference::engine::model_backend`. Each arch wraps its
// concrete model in a backend struct; the engine stores a
// `Box<dyn ModelBackend>` and adding a model no longer touches ~27 match
// statements here.

/// The vision tower paired with a GenericHetero text model. `Clip` = the
/// moondream/phi2 Ollama dual-blob CLIP; `Pixtral` = the Pixtral-ViT +
/// projector (llama-arch decoder, mmproj with clip.projector_type=pixtral).
/// Pixtral is variable-resolution: it encodes from the RAW image (HF-exact
/// preprocessing + [IMG_BREAK] row interleave) rather than a fixed tensor.
pub enum VisionTower {
    Clip(crate::inference::model::moondream::vision::MoondreamVisionEncoder),
    Pixtral(crate::inference::model::pixtral::PixtralVision),
}

/// A prompt whose audio placeholder is one stand-in token: where it is, and the tokens.
pub(super) struct AudioPrompt {
    pub tokens: Vec<u32>,
    pub at: usize,
}

/// The prompt as tokens with its audio placeholder replaced by the single token `stand_in`
/// (its embedding is never read: the clip's embeddings take its place at prefill).
///
/// The text is split around the placeholder and each side tokenized alone, the leading side
/// with the model's special tokens: the placeholder need not be a vocabulary entry. Refused
/// when the prompt and the embeddings do not fit the KV window.
pub(super) fn tokenize_around_audio(
    tokenizer: &Tokenizer,
    prompt: &str,
    placeholder: &str,
    stand_in: u32,
    params: &GenerationParams,
    embeds: usize,
    kv_window: usize,
) -> Result<AudioPrompt, String> {
    let (before, after) = prompt
        .split_once(placeholder)
        .ok_or_else(|| format!("the prompt holds no audio placeholder {placeholder:?}"))?;
    let head =
        super::encode_prompt(tokenizer, before).map_err(|e| format!("Tokenization error: {e}"))?;
    let tail = tokenizer
        .encode(after, false)
        .map_err(|e| format!("Tokenization error: {e}"))?;
    let mut tokens = with_prefix_tokens(params, head.get_ids());
    let at = tokens.len();
    tokens.push(stand_in);
    tokens.extend_from_slice(tail.get_ids());
    let positions = tokens.len() - 1 + embeds;
    if positions >= kv_window {
        return Err(format!(
            "the prompt and the audio occupy {positions} KV positions but the context window is \
             only {kv_window}; increase context_length / num_ctx or send a shorter clip"
        ));
    }
    Ok(AudioPrompt { tokens, at })
}

/// The split of `prompt` around the audio the loaded model holds for this request, `None`
/// when there is none.
pub(super) fn audio_split_for(
    state: &LoadedModelState,
    prompt: &str,
    params: &GenerationParams,
    kv_window: usize,
) -> Result<Option<AudioPrompt>, String> {
    let Some(clip) = state.audio.as_ref() else {
        return Ok(None);
    };
    let embeds = clip.embeds.dim(1).map_err(|e| e.to_string())?;
    if clip.whole_prompt {
        return whole_prompt_embeds(state.eos_token_id, embeds, kv_window).map(Some);
    }
    let Some(input) = state.model.audio_input() else {
        return Ok(None);
    };
    tokenize_around_audio(
        &state.tokenizer,
        prompt,
        &input.placeholder,
        state.eos_token_id,
        params,
        embeds,
        kv_window,
    )
    .map(Some)
}

/// A prompt sent as `embeds` rows: one stand-in token that the rows replace at prefill. Refused
/// when the rows do not fit the KV window.
fn whole_prompt_embeds(
    stand_in: u32,
    embeds: usize,
    kv_window: usize,
) -> Result<AudioPrompt, String> {
    if embeds >= kv_window {
        return Err(format!(
            "the prompt embeddings occupy {embeds} KV positions but the context window is only \
             {kv_window}; increase context_length / num_ctx or send a shorter prompt"
        ));
    }
    Ok(AudioPrompt {
        tokens: vec![stand_in],
        at: 0,
    })
}

/// The positions a prefill evaluated: the rows the prompt holds in the cache less those the
/// cache held before.
///
/// `media_extra` is the rows an image, a clip or a video takes beyond the tokens of the
/// prompt, audio and vision summed.
/// `reused` counts the rows the cache held, media rows included.
pub(super) fn prompt_eval_positions(tokens: usize, reused: usize, media_extra: usize) -> u64 {
    (tokens + media_extra).saturating_sub(reused) as u64
}

/// The counts of a whole answer collected from a streamed generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct WorkerCounts {
    /// Prompt positions the model read for the request.
    pub prompt_eval_count: u64,
    /// Prompt positions served from the cache instead of read.
    pub cached_prompt_tokens: u64,
    /// Tokens of the answer.
    pub eval_count: u64,
}

impl WorkerCounts {
    /// The counts the serving path recorded in the request's own outcome.
    ///
    /// Without an outcome the answer counts its `chunks` and no prompt.
    pub(super) fn of(
        outcome: Option<&crate::request_metrics::RequestOutcome>,
        chunks: u64,
    ) -> Self {
        match outcome {
            Some(o) => Self {
                prompt_eval_count: o.figures.prompt_read(),
                cached_prompt_tokens: o.figures.cached_prompt_tokens,
                eval_count: o.figures.generated_tokens,
            },
            None => Self {
                prompt_eval_count: 0,
                cached_prompt_tokens: 0,
                eval_count: chunks,
            },
        }
    }
}

#[cfg(test)]
mod rule_tests {
    use super::*;

    /// A whole answer collected from a stream counts the prompt its outcome recorded, and its
    /// chunks without one.
    #[test]
    fn a_collected_answer_counts_what_its_outcome_recorded() {
        let outcome = crate::request_metrics::RequestOutcome {
            figures: crate::request_metrics::RequestFigures {
                prompt_tokens: 24,
                cached_prompt_tokens: 16,
                generated_tokens: 7,
                ..Default::default()
            },
            ..Default::default()
        };
        assert_eq!(
            WorkerCounts::of(Some(&outcome), 9),
            WorkerCounts {
                prompt_eval_count: 8,
                cached_prompt_tokens: 16,
                eval_count: 7,
            }
        );
        assert_eq!(
            WorkerCounts::of(None, 9),
            WorkerCounts {
                prompt_eval_count: 0,
                cached_prompt_tokens: 0,
                eval_count: 9,
            }
        );
    }

    /// The model's end tokens end a request unless it ignores them; its stop tokens always do.
    #[test]
    fn the_end_tokens_follow_the_request() {
        let mut rules = RequestRules::default();
        assert_eq!(rules.end_tokens(2, &[3]), vec![2, 3]);
        rules.stop_token_ids = vec![3, 9];
        assert_eq!(rules.end_tokens(2, &[3]), vec![2, 3, 9]);
        rules.ignore_eos = true;
        assert_eq!(rules.end_tokens(2, &[3]), vec![3, 9]);
    }

    /// The prompt is cut after the replayed context is put in front of it, from the side asked.
    #[test]
    fn the_prompt_is_cut_to_the_tokens_asked() {
        let mut params = GenerationParams {
            prefix_tokens: Some(vec![1, 2]),
            ..Default::default()
        };
        assert_eq!(
            request_prompt_tokens(&params, &[3, 4, 5]),
            vec![1, 2, 3, 4, 5]
        );
        params.rules.truncate_prompt = Some(PromptTruncation {
            keep: 2,
            side: TruncationSide::Left,
        });
        assert_eq!(request_prompt_tokens(&params, &[3, 4, 5]), vec![4, 5]);
        params.rules.truncate_prompt = Some(PromptTruncation {
            keep: 2,
            side: TruncationSide::Right,
        });
        assert_eq!(request_prompt_tokens(&params, &[3, 4, 5]), vec![1, 2]);
    }

    /// A request ignoring the model's end keeps none of its default stop sequences.
    #[test]
    fn ignoring_the_end_drops_the_default_stops() {
        let stops = ["<end>".to_string()];
        let p = GenerationParams::default().with_default_stops(&stops);
        assert_eq!(p.stop_sequences, stops);
        let mut p = GenerationParams::default();
        p.rules.ignore_eos = true;
        assert!(p.with_default_stops(&stops).stop_sequences.is_empty());
    }
}

#[cfg(test)]
mod fidelity_tests {
    use super::*;

    /// `reference` keeps every choice at the published model's computation, `fast` takes the
    /// four-bit weights, and `balanced` is the behaviour with no level set.
    #[test]
    fn each_level_maps_its_choices() {
        let r = Fidelity::Reference;
        assert_eq!(r.float_weights(), FloatWeights::AsStored);
        assert!(!r.quantizes_cache());
        assert!(!r.reduces_gemm());
        assert!(!r.shifts_context());
        for level in [Fidelity::Balanced, Fidelity::Fast] {
            assert!(level.quantizes_cache());
            assert!(level.reduces_gemm());
            assert!(level.shifts_context());
        }
        assert_eq!(Fidelity::Balanced.float_weights(), FloatWeights::ByPlan);
        assert_eq!(Fidelity::Fast.float_weights(), FloatWeights::FourBit);
        assert_eq!(Fidelity::default(), Fidelity::Balanced);
        assert_eq!(
            InferenceConfig::default().fidelity,
            Fidelity::default(),
            "the engine's default level is the configuration's"
        );
    }

    /// A prompt that fits with room for the answer is kept whole.
    #[test]
    fn a_prompt_in_the_window_is_kept_whole() {
        let tokens: Vec<u32> = (0..10).collect();
        assert_eq!(
            prompt_in_window(tokens.clone(), 64, 4, None).unwrap(),
            tokens
        );
    }

    /// A prompt longer than the window is refused, with the sentinel and without, whatever
    /// the level: the window rule does not read `fidelity`.
    #[test]
    fn a_prompt_past_the_window_is_refused() {
        let window = 64;
        let tokens: Vec<u32> = (0..window as u32 * 2).collect();
        let err = prompt_in_window(tokens.clone(), window, 4, None).unwrap_err();
        assert!(err.contains(&tokens.len().to_string()), "{err}");
        assert!(err.contains(&window.to_string()), "{err}");
        let one_over: Vec<u32> = (0..window as u32 + 1).collect();
        assert!(prompt_in_window(one_over, window, 4, None).is_err());
        let mut with_sentinel = vec![1, 2, 9_999];
        with_sentinel.extend(tokens.iter().copied());
        assert!(prompt_in_window(with_sentinel, window, 4, Some(9_999)).is_err());
    }

    /// A prompt that fits but leaves too little room for the answer keeps its first token
    /// and its tail, through the image sentinel when it carries one.
    #[test]
    fn a_tight_prompt_keeps_its_first_token_and_its_tail() {
        let window = 64;
        let tokens: Vec<u32> = (0..window as u32).collect();
        let kept = prompt_in_window(tokens.clone(), window, 4, None).unwrap();
        assert_eq!(kept, clamp_prompt_to_window(tokens.clone(), window, 4));
        assert!(kept.len() < window);
        assert_eq!(kept[0], tokens[0]);
        assert_eq!(kept.last(), tokens.last());

        let sentinel = 9_999;
        let mut tokens: Vec<u32> = vec![1, 2, sentinel];
        tokens.extend(100..100 + window as u32 - 3);
        let kept = prompt_in_window(tokens.clone(), window, 4, Some(sentinel)).unwrap();
        assert!(kept.len() < window);
        assert_eq!(&kept[..3], &[1, 2, sentinel]);
        assert_eq!(kept.last(), tokens.last());
    }

    /// A window of 0 is unbounded: nothing is refused.
    #[test]
    fn an_unbounded_window_refuses_nothing() {
        let tokens: Vec<u32> = (0..1000).collect();
        assert_eq!(
            prompt_in_window(tokens.clone(), 0, 4, None).unwrap(),
            tokens
        );
    }
}

#[cfg(test)]
mod audio_position_tests {
    use super::*;

    /// A prompt of embeddings is one stand-in token at the start, and is refused when its rows
    /// fill the window.
    #[test]
    fn a_prompt_of_embeddings_is_one_stand_in_replaced_at_the_start() {
        let p = whole_prompt_embeds(7, 10, 64).unwrap();
        assert_eq!((p.tokens, p.at), (vec![7], 0));
        assert!(whole_prompt_embeds(7, 64, 64).is_err());
    }

    /// A clip of 375 embeddings in a prompt of 20 tokens (the placeholder one of them) is 394
    /// positions; a prompt with no clip is its tokens less the reused ones.
    #[test]
    fn a_clip_counts_as_its_embeddings_less_the_placeholder() {
        assert_eq!(prompt_eval_positions(20, 0, 375 - 1), 394);
        assert_eq!(prompt_eval_positions(20, 5, 0), 15);
    }

    /// An image counts the rows it takes: a cold prompt counts its tokens and the image rows,
    /// a prompt whose image rows were reused counts only the rows read now.
    #[test]
    fn an_image_counts_its_rows_in_the_prompt() {
        // 12 tokens, 1 of them a sentinel the image's 768 rows replace.
        assert_eq!(prompt_eval_positions(12, 0, 768 - 1), 779);
        // 10 text tokens behind an image of 1 BOS row and 729 patch rows.
        assert_eq!(prompt_eval_positions(10, 0, 730), 740);
        // The cache held the image rows and 4 text tokens.
        assert_eq!(prompt_eval_positions(10, 734, 730), 6);
    }

    /// Splitting around the placeholder keeps every other token and one stand-in.
    #[test]
    fn the_prompt_splits_around_its_placeholder() {
        use tokenizers::models::wordlevel::WordLevel;
        use tokenizers::pre_tokenizers::whitespace::Whitespace;
        let vocab: ahash::AHashMap<String, u32> = ["[UNK]", "a", "b", "c", "PH"]
            .iter()
            .enumerate()
            .map(|(i, w)| (w.to_string(), i as u32))
            .collect();
        let model = WordLevel::builder()
            .vocab(vocab)
            .unk_token("[UNK]".into())
            .build()
            .unwrap();
        let mut tok = Tokenizer::new(model);
        tok.with_pre_tokenizer(Some(Whitespace {}));
        let params = GenerationParams::default();
        let split = tokenize_around_audio(&tok, "a b PH c", "PH", 99, &params, 10, 100).unwrap();
        assert_eq!(split.tokens, vec![1, 2, 99, 3]);
        assert_eq!(split.at, 2);
        // 4 tokens, one replaced by 10 embeddings.
        assert_eq!(prompt_eval_positions(split.tokens.len(), 0, 10 - 1), 13);
        // A prompt that does not fit the window is refused, one with no placeholder too.
        assert!(tokenize_around_audio(&tok, "a b PH c", "PH", 99, &params, 10, 13).is_err());
        assert!(tokenize_around_audio(&tok, "a b c", "PH", 99, &params, 10, 100).is_err());
    }
}
