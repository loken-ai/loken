//! HTTP request handlers for the API server
//!
//! This module contains the implementation of HTTP handlers for model
//! management and chat completion endpoints.
//! Supports Ollama-compatible API format.

use axum::{
    extract::{FromRequest, Path, Query, Request, State},
    http::StatusCode,
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    Json,
};
use std::path::PathBuf;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::RwLock;
use tokio::task::JoinHandle;
use tower_http::catch_panic::CatchPanicLayer;
use tower_http::compression::CompressionLayer;
use tower_http::cors::{Any, CorsLayer};
use tower_http::request_id::{MakeRequestUuid, PropagateRequestIdLayer, SetRequestIdLayer};
use tower_http::trace::TraceLayer;
use tracing::{debug, error, info, warn};

use crate::api::types::*;
use crate::gpu::{GPUManagerImpl, GPUManagerInterface};
#[cfg(feature = "audio")]
use crate::inference::engine::audio_engine::{
    AudioEngine, AudioTranscribeParams, TranscribeResult, WhisperTask,
};
#[cfg(feature = "image")]
use crate::inference::engine::image_engine::{
    ImageEngine, ImageGenParams, ImageStreamEvent, LoadingProgress as ImageEngineLoadingProgress,
};
use crate::inference::engine::llm_engine::{GenerationParams, InferenceConfig, LlmEngine};
#[cfg(feature = "audio")]
use crate::inference::engine::tts_engine::{LoadWatch, TtsResult, TtsSynthParams};
use crate::inference::generic_transformer::wide_sparse_sibling;
use crate::inference::load::model_manager::ModelManager;
use crate::stats::StatsMonitor;
use serde::{Deserialize, Serialize};

/// Safely serialize to JSON with error logging instead of panic
macro_rules! to_json_string {
    ($obj:expr) => {
        match serde_json::to_string(&$obj) {
            Ok(json) => json,
            Err(e) => {
                error!("JSON serialization error: {}", e);
                r#"{"error":"internal error"}"#.to_string()
            }
        }
    };
}

mod admission;
mod anthropic_api;
#[cfg(feature = "audio")]
pub(crate) mod audio;
mod catalogue;
mod chat_prompt;
mod chat_resume;
pub(crate) use chat_prompt::path_chat_format;
mod media_catalogue;
pub(crate) use media_catalogue::*;
mod cluster_catalogue;
mod convert;
mod decide;
#[cfg(feature = "image")]
pub(crate) mod media;
#[cfg(feature = "metrics")]
mod metrics;
mod model_manager;
mod ollama;
mod openai;
mod plan;
mod prompt_format;
mod sampling;
#[cfg(feature = "audio")]
mod separate;
mod system;

pub(crate) use anthropic_api::*;
#[cfg(feature = "audio")]
pub(crate) use audio::*;
#[cfg(feature = "image")]
pub(crate) use media::*;
pub(crate) use sampling::MAX_COMPLETION_TOKENS;
// Re-exported at crate-visibility above; these also need to reach the render CLI, which
// classifies, resolves and LOADS a checkpoint exactly as the handlers do rather than
// keeping a dispatch of its own.
#[cfg(feature = "image")]
pub use media::{
    image_family, image_loader, image_model_defaults, load_image_family, requested_checkpoint,
    ImageModelDefaults,
};
pub(crate) use model_manager::*;
pub(crate) use ollama::*;
pub(crate) use openai::*;
pub(crate) use prompt_format::*;
pub(crate) use system::*;
// `parse_keep_alive` is re-exported `pub` from api/mod.rs.
pub use model_manager::parse_keep_alive;

/// Keeps the first `dims` coordinates of an embedding.
/// Scales them back to unit length.
pub(crate) fn shorten_embedding(embedding: &mut Vec<f32>, dims: usize) {
    if dims == 0 || dims >= embedding.len() {
        return;
    }
    embedding.truncate(dims);
    let norm = embedding
        .iter()
        .map(|v| (*v as f64).powi(2))
        .sum::<f64>()
        .sqrt();
    if norm > 0.0 {
        for v in embedding.iter_mut() {
            *v = (*v as f64 / norm) as f32;
        }
    }
}

/// Normalize model ID for Ollama models (append :latest if no tag)
/// - "llama3" -> "llama3:latest"
/// - "llama3:8b" -> "llama3:8b" (already has tag)
/// - "TinyLlama/TinyLlama-1.1B-Chat-v1.0" -> unchanged (HuggingFace)
fn normalize_model_id(model_id: &str) -> String {
    // Skip if it has a path separator (HuggingFace) or already has a tag
    if model_id.contains('/') || model_id.contains(':') {
        return model_id.to_string();
    }
    // Ollama model without tag - append :latest
    format!("{}:latest", model_id)
}

/// Clamp a finite f64 into `[lo, hi]`. NaN / ±Infinity collapse to
/// `default` rather than propagating into the engine - `f64::clamp`
/// returns NaN for NaN inputs (per IEEE 754 + Rust spec), which would
/// then poison guidance / strength / temperature values downstream.
/// Used by the image + tts endpoints where the field is optional and
/// a sensible fallback already exists.
fn clamp_finite_f64(v: f64, lo: f64, hi: f64, default: f64) -> f64 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        default.clamp(lo, hi)
    }
}

/// f32 sibling of `clamp_finite_f64` - same semantics, same rationale.
/// Used by whisper temperature parsing.
fn clamp_finite_f32(v: f32, lo: f32, hi: f32, default: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        default.clamp(lo, hi)
    }
}

/// Cap for a session key: OpenAI's `user` field, the Ollama `options.session_id`
/// extension. The value keys the engine's KV-cache map, so it is bounded, and it reaches
/// log lines, so it holds no control character. 256 bytes matches OpenAI's documented
/// user-id ceiling. Empty or absent is fine: no session is reused for that turn.
const SESSION_KEY_MAX_BYTES: usize = 256;

#[cfg(test)]
fn validate_user_id(user: Option<&str>) -> Result<(), ApiError> {
    validate_session_key("user", user)
}

/// The session-key bounds, for a field of any name.
pub(crate) fn validate_session_key(field: &str, key: Option<&str>) -> Result<(), ApiError> {
    let Some(u) = key.filter(|u| !u.is_empty()) else {
        return Ok(());
    };
    if u.len() > SESSION_KEY_MAX_BYTES {
        return Err(ApiError::Validation(format!(
            "`{field}` is {} chars; cap at {SESSION_KEY_MAX_BYTES}",
            u.len()
        )));
    }
    if u.chars().any(char::is_control) {
        return Err(ApiError::Validation(format!(
            "`{field}` contains control characters (NUL/newline/etc.); printable text only"
        )));
    }
    Ok(())
}

/// Called at the entry of every handler that takes a model name from
/// request body / URL path before it reaches the model_manager. Keep
/// it strict but tolerant of normal Ollama / HF naming
/// (`<publisher>/<model>:<tag>`).
fn validate_model_id(model_id: &str) -> Result<(), ApiError> {
    // `trim().is_empty()` already covers the bare `is_empty()` case.
    if model_id.trim().is_empty() {
        return Err(ApiError::Validation("`model` must not be empty".into()));
    }
    if model_id.len() > 256 {
        return Err(ApiError::Validation(format!(
            "`model` is {} chars; cap at 256",
            model_id.len()
        )));
    }
    // Reject path-traversal patterns. We accept normal slashes
    // (`publisher/model`) but not `..`, backslash, NUL, control
    // characters, leading whitespace, or leading dots in any segment.
    if model_id.contains('\0')
        || model_id.contains('\\')
        || model_id
            .chars()
            .any(|c| c.is_control() || c == ' ' || c == '\t')
        || model_id.contains("..")
        || model_id.starts_with('/')
        || model_id.starts_with('.')
    {
        return Err(ApiError::Validation(format!(
            "`model` '{model_id}' contains invalid characters"
        )));
    }
    // Every `/` segment is a plain name, and only the last one carries the `:tag`.
    // A tag therefore never holds a separator, and no segment reads as a drive prefix.
    let segments: Vec<&str> = model_id.split('/').collect();
    let last = segments.len() - 1;
    for (i, segment) in segments.iter().enumerate() {
        let (name, tag) = match segment.rsplit_once(':') {
            Some((name, tag)) if i == last => (name, Some(tag)),
            Some(_) => {
                return Err(ApiError::Validation(format!(
                    "`model` '{model_id}': a `:` may only precede the tag"
                )))
            }
            None => (*segment, None),
        };
        if name.is_empty() || tag.is_some_and(str::is_empty) {
            return Err(ApiError::Validation(format!(
                "`model` '{model_id}' has an empty name, path segment or tag"
            )));
        }
        if tag.is_some_and(|t| t.starts_with('.')) || name.starts_with('.') {
            return Err(ApiError::Validation(format!(
                "`model` '{model_id}' contains invalid characters"
            )));
        }
    }
    Ok(())
}

/// Estimate token count from text
/// Uses a reasonable approximation: 1 token ≈ 1.3 words on average
/// This is a common heuristic used when exact tokenization isn't available
/// For more accurate counts, use a proper tokenizer based on model architecture
fn estimate_token_count(text: &str) -> u64 {
    // Count words (tokens separated by whitespace)
    let word_count = text.split_whitespace().count();

    // Apply heuristic: average word is about 1.3 tokens
    // This is a reasonable approximation for most models
    // More sophisticated tokenizers can be used for better accuracy
    ((word_count as f64 * 1.3).ceil()) as u64
}

/// Server state containing model manager and inference engine
/// One origin for every elapsed-time reading the detector sees, fixed at first use.
///
/// The detector compares silences; taking each reading from a fresh `Instant` would make
/// every peer look as though it had just spoken.
static CLUSTER_EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

/// One media job: a render, a voice or a transcription, named by the model it runs, with
/// the phase it is in and how far along.
#[derive(Debug, Clone)]
pub(crate) struct MediaJob {
    pub model: String,
    pub kind: &'static str,
    pub phase: String,
    pub step: usize,
    pub total: usize,
    /// The parts of the render that are loaded now, each with its layers by device.
    pub parts: Vec<(
        String,
        Vec<crate::inference::serve::progress::placement::Placed>,
    )>,
}

impl MediaJob {
    /// What a listing says of the job.
    pub fn status(&self) -> String {
        if self.total > 0 {
            format!(
                "rendering {}: {} {}/{}",
                self.kind, self.phase, self.step, self.total
            )
        } else {
            format!("rendering {}", self.kind)
        }
    }
}

/// The media jobs running now, each under an id its guard removes.
#[derive(Default)]
pub(crate) struct MediaJobs {
    next: u64,
    jobs: Vec<(u64, MediaJob)>,
    /// The work each job counted in its model's pace: the phase and step it last reported.
    counted: Vec<(u64, Counted)>,
}

/// A job's work as its model's pace counts it: each step a phase advances is one step.
struct Counted {
    phase: String,
    step: usize,
    job: crate::inference::engine::llm_engine::Stepped,
}

impl MediaJobs {
    fn start(&mut self, model: &str, kind: &'static str) -> u64 {
        self.next += 1;
        self.jobs.push((
            self.next,
            MediaJob {
                model: model.to_string(),
                kind,
                phase: String::new(),
                step: 0,
                total: 0,
                parts: Vec::new(),
            },
        ));
        self.next
    }

    fn place(
        &mut self,
        id: u64,
        part: &str,
        runs: &[crate::inference::serve::progress::placement::Placed],
    ) {
        if let Some((_, job)) = self.jobs.iter_mut().find(|(job, _)| *job == id) {
            job.parts.retain(|(name, _)| name != part);
            if !runs.is_empty() {
                job.parts.push((part.to_string(), runs.to_vec()));
            }
        }
    }

    fn progress(&mut self, id: u64, phase: &str, step: usize, total: usize) {
        if let Some((_, job)) = self.jobs.iter_mut().find(|(job, _)| *job == id) {
            job.phase = phase.to_string();
            job.step = step;
            job.total = total;
        }
    }

    /// Counts the steps job `id` made in `phase` up to `step` in its model's pace.
    fn count(&mut self, id: u64, phase: &str, step: usize) {
        let Some(model) = self
            .jobs
            .iter()
            .find(|(job, _)| *job == id)
            .map(|(_, j)| &j.model)
        else {
            return;
        };
        let at = match self.counted.iter().position(|(job, _)| *job == id) {
            Some(at) => at,
            None => {
                // The job runs beside another model when a language request runs.
                let (_, running) = crate::inference::engine::llm_engine::requests_on(None);
                let job = crate::inference::engine::llm_engine::Pace::of_model(model)
                    .steps(None, running > 0);
                self.counted.push((
                    id,
                    Counted {
                        phase: phase.to_string(),
                        step: 0,
                        job,
                    },
                ));
                self.counted.len() - 1
            }
        };
        let counted = &mut self.counted[at].1;
        if counted.phase != phase {
            counted.phase = phase.to_string();
            counted.step = 0;
        }
        for _ in counted.step..step {
            counted.job.step();
        }
        counted.step = counted.step.max(step);
    }

    fn end(&mut self, id: u64) {
        self.jobs.retain(|(job, _)| *job != id);
        self.counted.retain(|(job, _)| *job != id);
    }

    fn running(&self) -> Vec<MediaJob> {
        self.jobs.iter().map(|(_, job)| job.clone()).collect()
    }
}

/// A recorded media job; dropping it ends the record.
pub(crate) struct MediaNote {
    jobs: Arc<std::sync::Mutex<MediaJobs>>,
    id: u64,
}

impl MediaNote {
    /// A handle that reports the job's progress and outlives nothing: the record ends
    /// with the note, whatever a reporter still held does nothing.
    pub(crate) fn reporter(&self) -> MediaProgress {
        MediaProgress {
            jobs: self.jobs.clone(),
            id: self.id,
        }
    }
}

impl Drop for MediaNote {
    fn drop(&mut self) {
        self.jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .end(self.id);
        // What the job freed goes back to the driver now, so the free figures this node
        // publishes between jobs are what a card really has, on its own probe as on a
        // peer's listing. Left in the pool, a finished render read as a full card.
        crate::inference::engine::llm_engine::trim_cuda_pools();
    }
}

/// Reports where a media job is; cloned into the thread that renders.
#[derive(Clone)]
pub(crate) struct MediaProgress {
    jobs: Arc<std::sync::Mutex<MediaJobs>>,
    id: u64,
}

impl MediaProgress {
    /// [`Self::note`] for the work of the job, which its model's pace counts.
    pub(crate) fn step(&self, phase: &str, step: usize, total: usize) {
        let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        jobs.progress(self.id, phase, step, total);
        jobs.count(self.id, phase, step);
    }

    pub(crate) fn note(&self, phase: &str, step: usize, total: usize) {
        self.jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .progress(self.id, phase, step, total);
    }

    pub(crate) fn place(
        &self,
        part: &str,
        runs: &[crate::inference::serve::progress::placement::Placed],
    ) {
        self.jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .place(self.id, part, runs);
    }

    /// The reporter as the render thread publishes it, for the parts to find.
    pub(crate) fn placement_fn(
        &self,
    ) -> crate::inference::serve::progress::placement::SharedPlacementFn {
        let me = self.clone();
        Arc::new(move |part: &str, runs: &[_]| me.place(part, runs))
    }
}

/// The media gate held for one render, with the render recorded while it is held. It
/// owns the gate rather than borrowing it, so a render that runs on past the handler,
/// as a streamed one does, carries it along and gives it back when the render ends.
pub(crate) struct MediaGuard {
    _gate: tokio::sync::OwnedMutexGuard<()>,
    job: MediaNote,
}

impl MediaGuard {
    pub(crate) fn reporter(&self) -> MediaProgress {
        self.job.reporter()
    }
}

#[derive(Clone)]
pub struct APIServer {
    ollama_models_dir: String,
    huggingface_models_dir: String,
    model_manager: Arc<ModelManager>,
    /// The catalogue published to peers, with the moment it was read. Listing walks the model
    /// directories, and gossip asks every round while the answer changes when someone pulls a
    /// model - so it is remembered rather than recomputed.
    servable: Arc<RwLock<Option<(std::time::Instant, Vec<String>)>>>,
    /// Each loaded model's self-measured placement cost on this node: `(layer_ms, miss_ms)`,
    /// measured once when the model loads and published in gossip so the cluster can plan a cut
    /// from measured facts rather than an operator's flag. Keyed by model id.
    model_costs: Arc<std::sync::Mutex<std::collections::HashMap<String, (f64, f64)>>>,
    /// Bytes of weights and cache this node's cards carry of each loaded dense model, as the
    /// placement put them: the room it can give the model's layers. Published in gossip.
    model_card_bytes: Arc<std::sync::Mutex<std::collections::HashMap<String, u64>>>,
    engines: Arc<RwLock<Vec<LoadedModelEntry>>>,
    /// The models that sleep in host memory after their keep-alive ran out.
    sleepers: Arc<crate::inference::place::sleep::Sleepers>,
    gpu_manager: Option<Arc<GPUManagerImpl>>,
    stats_monitor: Arc<StatsMonitor>,
    default_keep_alive: i64,
    default_inference_config: InferenceConfig,
    #[cfg(feature = "image")]
    image_engine: Arc<ImageEngine>,
    #[cfg(feature = "audio")]
    audio_engine: Arc<AudioEngine>,
    #[cfg(feature = "audio")]
    tts_engine: Arc<crate::inference::engine::TtsEngine>,
    /// The resident time series forecaster.
    forecast_engine: Arc<crate::inference::engine::forecast_engine::ForecastEngine>,
    /// Priority-aware gate in front of `engine.generate*()` calls. Only one
    /// generate runs at a time (matches the model lock); waiters are
    /// ordered by priority so FIM editor completions skip ahead of queued
    /// chats. Does not preempt mid-decode.
    request_gate: Arc<crate::api::gate::RequestGate>,
    /// Per-model load locks. Prevents two concurrent /api/generate (or
    /// /api/chat) empty-prompt LOAD requests for the same model from
    /// both calling engine.load_model() in parallel - without this, both
    /// requests pass the "is loaded?" check, both spawn their own engine,
    /// and the engines vec ends up with two entries for the same model
    /// (each holding its own ~20 GB of weight tensors).
    loading_locks: Arc<RwLock<std::collections::HashMap<String, Arc<tokio::sync::Mutex<()>>>>>,
    /// Models whose load is in flight right now: inserted before `load_model` and cleared when
    /// it returns, so a client listing loaded models sees the load happening rather than a gap
    /// where the model is neither absent nor present. Each record also holds the last count
    /// the load reported.
    loading: Arc<model_manager::LoadsInFlight>,
    /// The context length each checkpoint's header declares, read once per file.
    declared_contexts: Arc<model_manager::DeclaredContexts>,
    /// ONE media job at a time (image / video / audio generation, including its
    /// model load). Media engines each want most of a card; running two at once
    /// cannot fit by construction, and doing it anyway produced the OOM storm that
    /// took the image path down (a Flux load racing a Qwen-Image VAE decode: both
    /// cards squeezed, every fallback exhausted, a view materialization panicking
    /// inside a worker). LLM generations are NOT gated here - they compete for VRAM
    /// through the reclaim protocol instead, so chat stays responsive during a render.
    media_gate: Arc<tokio::sync::Mutex<()>>,
    /// Image renders that share an
    /// [`ImageBatchKey`](crate::inference::engine::image_engine::ImageBatchKey), queued behind
    /// the one running: the group takes the media gate once and renders as one batch through
    /// the denoiser.
    #[cfg(feature = "image")]
    image_gather: media::ImageGather,
    /// The media jobs running now, by name and kind: what a listing shows as rendering
    /// and what the cluster counts as busy, since none of them crosses the request gate.
    media_jobs: Arc<std::sync::Mutex<MediaJobs>>,
    /// API keys accepted when authentication is required. Empty + required = every
    /// request is refused, which is the safe direction for a misconfiguration.
    auth: Arc<AuthGate>,
    /// The cluster this node belongs to, or `None` when it runs alone.
    ///
    /// An Option rather than an always-present object with an empty peer list: a node that is
    /// not clustered must take exactly the code path it took before any of this existed, and
    /// `None` makes that structural instead of a condition somebody can forget to write.
    cluster: Option<Arc<crate::distributed::cluster::Cluster>>,
    /// The base URL this node's API answers on, from the address it listens on.
    /// `None` until the binary sets it.
    own_url: Option<String>,
    /// The host the API listens on, as configured.
    /// `None` until the binary sets it.
    listen_host: Option<String>,
    /// URLs this node is published under, such as the one it advertises to peers.
    published_urls: Vec<String>,
}

/// Relay a request to a peer and stream its answer back as it arrives.
///
/// Streamed, not buffered, and that is the whole point: a generation takes seconds to minutes,
/// and `bytes().await` would hold every token until the last one was produced. A client asking
/// for a stream would see nothing, then everything - which is not a slow cluster, it is a
/// broken one, and only a forwarded STREAMING request shows it.
///
/// Status and content type are passed through as received. A proxy that reinterprets turns a
/// peer's clean error into a local one and hides which node actually failed - on a cluster the
/// first question after a bad response is always which machine produced it.
/// The bytes that mark a finished generation on the wire. Matched literally: text the model
/// produces cannot contain it, because a quote inside a JSON string arrives escaped.
const TERMINAL_MARKER: &[u8] = b"\"done\":true";

/// The frames that end an NDJSON stream: the done line, or the error line that replaces it.
const OLLAMA_TERMINATORS: &[&[u8]] = &[TERMINAL_MARKER, b"{\"error\":"];
/// The frame that ends an OpenAI event stream. The newlines are the SSE framing, which a
/// JSON payload cannot carry unescaped, so generated text cannot forge it.
const OPENAI_TERMINATORS: &[&[u8]] = &[b"data: [DONE]\n\n"];
/// The events that end a Messages stream: its closing event, or the error that replaces it.
const MESSAGES_TERMINATORS: &[&[u8]] = &[b"event: message_stop\n", b"event: error\n"];

/// Whether a relayed stream carried one of its terminators, watched across chunk
/// boundaries: a frame the network split in two is still a frame.
struct TerminatorWatch {
    markers: &'static [&'static [u8]],
    tail: Vec<u8>,
    seen: bool,
}

impl TerminatorWatch {
    fn new(markers: &'static [&'static [u8]]) -> Self {
        Self {
            markers,
            tail: Vec::new(),
            seen: false,
        }
    }

    fn push(&mut self, chunk: &[u8]) -> bool {
        if self.seen {
            return true;
        }
        let keep = self
            .markers
            .iter()
            .map(|m| m.len())
            .max()
            .unwrap_or(1)
            .saturating_sub(1);
        self.tail.extend_from_slice(chunk);
        self.seen = self
            .markers
            .iter()
            .any(|m| !m.is_empty() && self.tail.windows(m.len()).any(|w| w == *m));
        let excess = self.tail.len().saturating_sub(keep);
        self.tail.drain(..excess);
        self.seen
    }
}

/// How one surface's request travels to a peer: the route it is posted to, the frames that
/// mark a finished answer on that surface, and the chunk that ends a stream the peer
/// never finished.
pub(crate) struct Relay {
    pub path: &'static str,
    pub markers: &'static [&'static [u8]],
    pub closing: &'static str,
    /// Whether a request that does not say streams, which the Ollama routes do and the
    /// OpenAI and Messages routes do not.
    pub streams_by_default: bool,
    /// Whether a stream the peer stopped mid-answer is continued by this node.
    pub resumes: bool,
}

impl Relay {
    /// Whether this request's answer arrives as a stream, which is the only shape that can end
    /// without its terminal chunk and needs one added.
    fn streams(&self, body: &serde_json::Value) -> bool {
        body.get("stream")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(self.streams_by_default)
    }
}

pub(crate) const OLLAMA_GENERATE: Relay = Relay {
    path: "/api/generate",
    markers: OLLAMA_TERMINATORS,
    closing: "{\"response\":\"\",\"done\":true,\"done_reason\":\"peer_failed\",\"error\":\"the node serving this request stopped before finishing it\"}\n",
    streams_by_default: true,
    resumes: false,
};
pub(crate) const OLLAMA_CHAT: Relay = Relay {
    path: "/api/chat",
    markers: OLLAMA_TERMINATORS,
    closing: "{\"message\":{\"role\":\"assistant\",\"content\":\"\"},\"done\":true,\"done_reason\":\"peer_failed\",\"error\":\"the node serving this request stopped before finishing it\"}\n",
    streams_by_default: true,
    resumes: false,
};
pub(crate) const OPENAI_CHAT: Relay = Relay {
    path: "/v1/chat/completions",
    markers: OPENAI_TERMINATORS,
    closing: "data: {\"error\":{\"message\":\"the node serving this request stopped before finishing it\",\"type\":\"peer_failed\"}}\n\ndata: [DONE]\n\n",
    streams_by_default: false,
    resumes: true,
};
pub(crate) const OPENAI_COMPLETIONS: Relay = Relay {
    path: "/v1/completions",
    markers: OPENAI_TERMINATORS,
    closing: "data: {\"error\":{\"message\":\"the node serving this request stopped before finishing it\",\"type\":\"peer_failed\"}}\n\ndata: [DONE]\n\n",
    streams_by_default: false,
    resumes: false,
};
pub(crate) const MESSAGES: Relay = Relay {
    path: "/v1/messages",
    markers: MESSAGES_TERMINATORS,
    closing: "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"peer_failed\",\"message\":\"the node serving this request stopped before finishing it\"}}\n\n",
    streams_by_default: false,
    resumes: false,
};

/// Media answers are whole bodies or event streams with no terminal chunk to restore, so
/// these relays pass what the peer sends and nothing more.
pub(crate) const IMAGES: Relay = Relay {
    path: "/v1/images/generations",
    markers: &[],
    closing: "",
    streams_by_default: false,
    resumes: false,
};
pub(crate) const VIDEO: Relay = Relay {
    path: "/v1/video/generations",
    markers: &[],
    closing: "",
    streams_by_default: false,
    resumes: false,
};
pub(crate) const AUDIO_GENERATIONS: Relay = Relay {
    path: "/v1/audio/generations",
    markers: &[],
    closing: "",
    streams_by_default: false,
    resumes: false,
};
pub(crate) const AUDIO_SPEECH: Relay = Relay {
    path: "/v1/audio/speech",
    markers: &[],
    closing: "",
    streams_by_default: false,
    resumes: false,
};
pub(crate) const EMBEDDINGS: Relay = Relay {
    path: "/v1/embeddings",
    markers: &[],
    closing: "",
    streams_by_default: false,
    resumes: false,
};
pub(crate) const OLLAMA_EMBED: Relay = Relay {
    path: "/api/embed",
    markers: &[],
    closing: "",
    streams_by_default: false,
    resumes: false,
};
pub(crate) const OLLAMA_EMBEDDINGS: Relay = Relay {
    path: "/api/embeddings",
    markers: &[],
    closing: "",
    streams_by_default: false,
    resumes: false,
};
pub(crate) const RERANK: Relay = Relay {
    path: "/v1/rerank",
    markers: &[],
    closing: "",
    streams_by_default: false,
    resumes: false,
};
pub(crate) const CONVERSATION: Relay = Relay {
    path: "/conversation",
    markers: &[],
    closing: "",
    streams_by_default: false,
    resumes: false,
};

/// The peer a media request goes to when this node cannot run it: it lacks the weights, or
/// no card of its own holds the model whole. The least loaded live peer that holds the
/// model takes it; a node with no such peer keeps the request and is bound by its own
/// host-memory admission. `None` when the request stays here.
fn media_holder(
    state: &APIServer,
    headers: &axum::http::HeaderMap,
    model: &str,
    served_here: bool,
    fits_here: bool,
    demand: u64,
    holds: impl Fn(&crate::distributed::membership::NodeState) -> bool,
) -> Option<(
    std::sync::Arc<crate::distributed::cluster::Cluster>,
    String,
    String,
    u64,
)> {
    let cluster = state.relaying_cluster()?.clone();
    if headers.contains_key(crate::distributed::cluster::FORWARDED_HEADER)
        || (served_here && fits_here)
    {
        return None;
    }
    let now = crate::distributed::cluster_runtime::now_ms(state.cluster_started());
    // A peer that holds the model in its catalogue but on no card of its size would take
    // the render to its host: that is the render this node was trying not to run.
    let mut peers: Vec<_> = cluster
        .peer_view(now)
        .into_iter()
        .filter(|p| {
            !p.is_self
                && p.alive
                && p.endpoint.is_some()
                && holds(&p.state)
                && p.state.card_may_hold(demand)
        })
        .collect();
    peers.sort_by(|a, b| {
        a.state
            .load
            .partial_cmp(&b.state.load)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let peer = peers.into_iter().next()?;
    let url = peer.endpoint.clone()?;
    let reason = if served_here {
        "no card of this node holds it whole"
    } else {
        "it is not in this node's catalogue"
    };
    tracing::info!("forwarding to {}: {model}, {reason}", peer.node_id);
    Some((cluster, peer.node_id.to_string(), url, now))
}

/// Send a JSON media request to the node that can run it. See [`media_holder`].
#[allow(clippy::too_many_arguments)]
pub(crate) async fn route_media_to_holder(
    state: &APIServer,
    headers: &axum::http::HeaderMap,
    model: &str,
    served_here: bool,
    fits_here: bool,
    demand: u64,
    holds: impl Fn(&crate::distributed::membership::NodeState) -> bool,
    relay: &Relay,
    body: &serde_json::Value,
) -> Option<axum::response::Response> {
    cluster_handle_publish(state).await;
    let (cluster, peer, url, now) =
        media_holder(state, headers, model, served_here, fits_here, demand, holds)?;
    match forward_to_peer(
        &url,
        relay,
        headers,
        body,
        crate::api::gate::Priority::Interactive,
        None,
    )
    .await
    {
        Ok(relayed) => Some(relayed),
        Err(e) => {
            tracing::warn!("cluster: hand-over to {peer} failed ({e}) - serving here instead");
            cluster.note_handover_failed(&peer, now);
            None
        }
    }
}

/// Send an upload to the node that can run it, as it arrived. See [`media_holder`].
#[allow(clippy::too_many_arguments)]
pub(crate) async fn route_upload_to_holder(
    state: &APIServer,
    headers: &axum::http::HeaderMap,
    model: &str,
    served_here: bool,
    fits_here: bool,
    demand: u64,
    holds: impl Fn(&crate::distributed::membership::NodeState) -> bool,
    path: &str,
    body: &axum::body::Bytes,
) -> Option<axum::response::Response> {
    use axum::response::IntoResponse;
    cluster_handle_publish(state).await;
    let (cluster, peer, url, now) =
        media_holder(state, headers, model, served_here, fits_here, demand, holds)?;
    let content_type = headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/octet-stream")
        .to_string();
    match crate::distributed::cluster_runtime::forward_request_bytes(
        &url,
        path,
        &relayed_headers(headers),
        &content_type,
        body.clone(),
    )
    .await
    {
        Ok((status, peer_headers, resp)) => {
            let code = axum::http::StatusCode::from_u16(status.as_u16())
                .unwrap_or(axum::http::StatusCode::BAD_GATEWAY);
            let answer_type = peer_headers
                .get(axum::http::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("application/json")
                .to_string();
            Some(
                (
                    code,
                    [(axum::http::header::CONTENT_TYPE, answer_type)],
                    axum::body::Body::from_stream(resp.bytes_stream()),
                )
                    .into_response(),
            )
        }
        Err(e) => {
            tracing::warn!("cluster: hand-over to {peer} failed ({e}) - serving here instead");
            cluster.note_handover_failed(&peer, now);
            None
        }
    }
}

/// This node sits in its own routing table, described as its peers describe it.
async fn cluster_handle_publish(state: &APIServer) {
    if let Some(cluster) = state.cluster_handle() {
        cluster.publish_local(state.local_node_state().await);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn route_to_holder(
    state: &APIServer,
    headers: &axum::http::HeaderMap,
    model: &str,
    prompt: &str,
    max_tokens: u32,
    relay: &Relay,
    body: &serde_json::Value,
    priority: crate::api::gate::Priority,
) -> Option<axum::response::Response> {
    let cluster = state.relaying_cluster()?;
    let already_forwarded = headers.contains_key(crate::distributed::cluster::FORWARDED_HEADER);
    let shape = crate::distributed::routing::RequestShape {
        model: model.to_string(),
        // Bytes over four is a rough token count, and rough is enough: every candidate is
        // priced on the same prompt, so an estimate biases them identically.
        prompt_tokens: (prompt.len() / 4).max(1) as u32,
        max_tokens,
        yields: priority == crate::api::gate::Priority::Batch,
    };
    let now = crate::distributed::cluster_runtime::now_ms(state.cluster_started());
    // This node sits in its own routing table, described as its peers describe it.
    cluster.publish_local(state.local_node_state().await);
    // Only the node owning a model can tokenise for it and look in its own cache, so the
    // question travels; a peer that does not answer is priced as holding none of the prompt.
    let mut cached = cluster.ask_peers_what_they_hold(model, prompt, now).await;
    // This node answers for itself under the same deadline as its peers.
    // A model not resident here gives no answer.
    let own = tokio::time::timeout(
        crate::distributed::cluster::PREFIX_ASK_DEADLINE,
        state.cached_prompt_tokens(model, prompt),
    )
    .await;
    if let Ok(Some(held)) = own {
        cached.insert(cluster.config.node_id.clone(), held);
    }
    let decision = cluster.decide(&shape, now, already_forwarded, &cached);
    let crate::distributed::cluster::Decision::Forward { peer, url, reason } = decision else {
        // Nowhere to send it, and it said it yields. A model holds one key-value cache, so
        // running this here would hand it the cache a conversation is sitting on and make
        // that conversation's next turn re-read a prompt it had already paid for. Yielding
        // means not being the request that does that, so it is declined rather than served
        // at somebody else's expense - and a client that fills idle time with optional
        // work is expected to abandon it.
        if shape.yields && state.holds_a_conversation(model).await {
            tracing::info!(
                "cluster: declining work that yields: nowhere to place it and a conversation is resident"
            );
            // A conflict with what this node is holding, not a node in trouble: the
            // difference decides whether a client retries, and retrying changes nothing
            // until the conversation ends.
            return Some(
                (
                    axum::http::StatusCode::CONFLICT,
                    "this node is holding a conversation and has nowhere to place work that \
                     yields; ask without the batch priority to take the cache anyway",
                )
                    .into_response(),
            );
        }
        return None;
    };
    tracing::info!("forwarding to {peer}: {reason}");
    match forward_to_peer(
        &url,
        relay,
        headers,
        body,
        priority,
        state.own_url.as_deref(),
    )
    .await
    {
        Ok(relayed) => Some(relayed),
        // The peer never got as far as answering; nothing has reached the client, so the
        // request is served here rather than failed with someone else's outage.
        Err(e) => {
            tracing::warn!("cluster: hand-over to {peer} failed ({e}) - serving here instead");
            cluster.note_handover_failed(&peer, now);
            None
        }
    }
}

/// The request headers a peer serves the request by: the credential its own
/// authentication checks and the API version it reads.
/// The credential travels only when the cluster secret signs and encrypts the call.
pub(crate) fn relayed_headers(headers: &axum::http::HeaderMap) -> Vec<(String, String)> {
    relayed_headers_with(
        headers,
        crate::distributed::cluster_auth::current().is_some(),
    )
}

/// The headers [`relayed_headers`] keeps, the credential among them only when `sealed`.
fn relayed_headers_with(headers: &axum::http::HeaderMap, sealed: bool) -> Vec<(String, String)> {
    let credentials = [axum::http::header::AUTHORIZATION.as_str(), "x-api-key"];
    credentials
        .into_iter()
        .filter(|_| sealed)
        .chain(["anthropic-version"])
        .filter_map(|name| {
            let v = headers.get(name)?.to_str().ok()?;
            Some((name.to_string(), v.to_string()))
        })
        .collect()
}

/// `own_url` is this node's base URL, where a resumable answer the peer stopped is continued.
/// `None` closes such an answer with the relay's closing chunk.
pub(crate) async fn forward_to_peer(
    url: &str,
    relay: &Relay,
    request_headers: &axum::http::HeaderMap,
    body: &serde_json::Value,
    priority: crate::api::gate::Priority,
    own_url: Option<&str>,
) -> Result<axum::response::Response, ApiError> {
    use axum::response::IntoResponse;
    let mut relayed = relayed_headers(request_headers);
    // The peer runs relayed batch work at the batch priority, as this node would have.
    if priority == crate::api::gate::Priority::Batch {
        relayed.push((
            crate::distributed::cluster::FORWARDED_HEADER.to_string(),
            crate::distributed::cluster::FORWARDED_BATCH.to_string(),
        ));
    }
    let (status, headers, resp) =
        crate::distributed::cluster_runtime::forward_request(url, relay.path, &relayed, body)
            .await
            .map_err(ApiError::Internal)?;
    let code = axum::http::StatusCode::from_u16(status.as_u16())
        .unwrap_or(axum::http::StatusCode::BAD_GATEWAY);
    let content_type = headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_string();
    // A whole text answer is read to its end before it is passed on.
    // A peer that stops before that end fails the hand-over, and this node serves the request.
    if !relay.markers.is_empty() && !relay.streams(body) && status.is_success() {
        let whole = resp
            .bytes()
            .await
            .map_err(|e| ApiError::Internal(format!("the peer stopped before its answer: {e}")))?;
        return Ok((
            code,
            [(axum::http::header::CONTENT_TYPE, content_type)],
            whole,
        )
            .into_response());
    }
    if relay.markers.is_empty() || !relay.streams(body) || !status.is_success() {
        // A relay without a marker passes its body on as it comes.
        // Cut short, that body fails to parse, which is the error the client sees.
        // A refusal from the peer is one JSON body, not a stream that could stop early.
        return Ok((
            code,
            [(axum::http::header::CONTENT_TYPE, content_type)],
            axum::body::Body::from_stream(resp.bytes_stream()),
        )
            .into_response());
    }
    if let Some(own_url) = own_url.filter(|_| relay.resumes) {
        let upstream = futures::StreamExt::filter_map(
            futures::StreamExt::take_while(resp.bytes_stream(), |item| {
                futures::future::ready(item.is_ok())
            }),
            |item| futures::future::ready(item.ok()),
        );
        let own_url = own_url.to_string();
        let path = relay.path;
        let original = body.clone();
        let resume = move |text: String, pieces: u64| async move {
            continue_here(&own_url, path, &relayed, &original, &text, pieces).await
        };
        let stream = chat_resume::resuming_stream(upstream, resume, relay.closing);
        let mut response = axum::body::Body::from_stream(stream).into_response();
        *response.status_mut() = code;
        if let Ok(v) = axum::http::HeaderValue::from_str(&content_type) {
            response
                .headers_mut()
                .insert(axum::http::header::CONTENT_TYPE, v);
        }
        return Ok(response);
    }
    // Each chunk is handed on the moment it arrives. What the relay must add is an ending:
    // when the serving node dies mid-generation the body simply stops, with no error and no
    // terminal chunk, and a client reading to end-of-stream cannot tell that from a finished
    // answer. Measured on two machines - a killed peer cost 1118 chunks and no complaint.
    //
    // So the stream is watched for its own terminator and given one if it never arrives. The
    // check is a byte match on the terminal marker rather than a parse: generated text cannot
    // forge it, since any such text is escaped on its way into the JSON string.
    let saw_end = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let watching = saw_end.clone();
    let closing = relay.closing;
    // A transport error has to END this stream, not travel down it. Forwarded, it aborts the
    // body where it stands and nothing chained after is ever polled - which is exactly how the
    // first version of this closing chunk came to be silently dropped.
    let upstream = futures::StreamExt::take_while(resp.bytes_stream(), |item| {
        futures::future::ready(item.is_ok())
    });
    let mut watch = TerminatorWatch::new(relay.markers);
    let stream = futures::StreamExt::map(upstream, move |chunk| {
        if let Ok(bytes) = &chunk {
            if watch.push(bytes) {
                watching.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
        chunk
    });
    // Runs only after the body above has ended, which is what lets it read the flag.
    let closing = futures::StreamExt::filter_map(
        futures::stream::once(async move { saw_end.load(std::sync::atomic::Ordering::Relaxed) }),
        move |ended| async move {
            if ended {
                return None;
            }
            tracing::warn!("cluster: the peer serving this request stopped before finishing it");
            Some(Ok::<_, reqwest::Error>(axum::body::Bytes::from(closing)))
        },
    );
    let mut response =
        axum::body::Body::from_stream(futures::StreamExt::chain(stream, closing)).into_response();
    *response.status_mut() = code;
    if let Ok(v) = axum::http::HeaderValue::from_str(&content_type) {
        response
            .headers_mut()
            .insert(axum::http::header::CONTENT_TYPE, v);
    }
    Ok(response)
}

/// The stream of this node's own continuation of an answer a peer stopped.
///
/// The request is signed and marked forwarded, so this node serves it and does not route it.
/// `None` when the continuation is refused or this node does not answer.
async fn continue_here(
    own_url: &str,
    path: &str,
    headers: &[(String, String)],
    original: &serde_json::Value,
    text: &str,
    pieces: u64,
) -> Option<futures::stream::BoxStream<'static, axum::body::Bytes>> {
    let body = chat_resume::continuation_body(original, text, pieces)?;
    let (status, _, resp) =
        match crate::distributed::cluster_runtime::forward_request(own_url, path, headers, &body)
            .await
        {
            Ok(answer) => answer,
            Err(e) => {
                tracing::warn!("cluster: continuing a stopped answer here failed: {e}");
                return None;
            }
        };
    if !status.is_success() {
        tracing::warn!("cluster: continuing a stopped answer here was refused: {status}");
        return None;
    }
    let stream = futures::StreamExt::filter_map(
        futures::StreamExt::take_while(resp.bytes_stream(), |item| {
            futures::future::ready(item.is_ok())
        }),
        |item| futures::future::ready(item.ok()),
    );
    Some(futures::StreamExt::boxed(stream))
}

/// The base URL a process reaches its own API by, listening on `host` and `port`.
///
/// An address that listens on every interface is reached on loopback.
/// An IPv6 address is written in brackets.
fn own_base_url(host: &str, port: u16) -> String {
    let bare = host.trim_start_matches('[').trim_end_matches(']');
    match bare.parse::<std::net::IpAddr>() {
        Ok(std::net::IpAddr::V4(ip)) if ip.is_unspecified() => {
            format!("http://{}:{port}", std::net::Ipv4Addr::LOCALHOST)
        }
        Ok(std::net::IpAddr::V6(ip)) if ip.is_unspecified() => {
            format!("http://[{}]:{port}", std::net::Ipv6Addr::LOCALHOST)
        }
        Ok(ip) => format!("http://{}", std::net::SocketAddr::new(ip, port)),
        Err(_) => format!("http://{host}:{port}"),
    }
}

/// What the auth middleware needs, resolved once at startup.
///
/// Kept as plain accepted-key hashes rather than the full AuthManager because that is
/// all a bearer check needs, and a smaller surface is easier to be sure about. Keys are
/// compared by SHA-256 digest in constant time, so neither the config value nor a
/// timing difference leaks through.
pub(crate) struct AuthGate {
    required: bool,
    key_hashes: Vec<[u8; 32]>,
    /// Origins a browser may call from once the API is credentialed.
    allowed_origins: Vec<String>,
    /// Per-client throttle. `None` = unlimited, which stays the default: a local
    /// install is one user, and a limit there only gets in the way.
    limiter: Option<Arc<crate::api::rate_limiter::RateLimiter>>,
}

impl AuthGate {
    fn new(
        required: bool,
        keys: &[String],
        allowed_origins: &[String],
        per_minute: usize,
        burst: usize,
    ) -> Self {
        use sha2::{Digest, Sha256};
        let key_hashes = keys
            .iter()
            .map(|k| {
                let mut h = Sha256::new();
                h.update(k.trim().as_bytes());
                let d = h.finalize();
                let mut out = [0u8; 32];
                out.copy_from_slice(&d);
                out
            })
            .collect();
        // A token bucket, not a fixed window: the refill rate is the sustained
        // allowance and the capacity is how much of it may be spent at once, so a UI
        // opening several calls together is not punished while a loop still converges
        // to the configured rate.
        let limiter = (per_minute > 0).then(|| {
            Arc::new(crate::api::rate_limiter::RateLimiter::new(
                crate::api::rate_limiter::RateLimitConfig {
                    burst_capacity: burst.max(1),
                    refill_rate: per_minute as f64 / 60.0,
                },
            ))
        });
        Self {
            required,
            key_hashes,
            allowed_origins: allowed_origins.to_vec(),
            limiter,
        }
    }

    /// Whether `presented` is one of the accepted keys.
    ///
    /// Constant time in the number of keys AND in the comparison: a short-circuiting
    /// `==` on a secret is a timing oracle, and the fact that this server is usually
    /// local is not a reason to write one.
    fn accepts(&self, presented: &str) -> bool {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(presented.trim().as_bytes());
        let d = h.finalize();
        let mut ok = false;
        for k in &self.key_hashes {
            let mut diff = 0u8;
            for (a, b) in k.iter().zip(d.iter()) {
                diff |= a ^ b;
            }
            ok |= diff == 0;
        }
        ok
    }
}

/// Which origins CORS admits.
///
/// Without a key: the origins `BrowserGuard` admits, never a wildcard.
/// With a key: the configured list, or every origin when the list is empty.
fn cors_origin(auth: &AuthGate, guard: &Arc<BrowserGuard>) -> tower_http::cors::AllowOrigin {
    if !auth.required {
        let guard = guard.clone();
        return tower_http::cors::AllowOrigin::predicate(move |origin, _| {
            origin.to_str().is_ok_and(|o| guard.admits_origin(o))
        });
    }
    if auth.allowed_origins.is_empty() {
        return tower_http::cors::AllowOrigin::any();
    }
    let list: Vec<axum::http::HeaderValue> = auth
        .allowed_origins
        .iter()
        .filter_map(|o| o.parse().ok())
        .collect();
    tower_http::cors::AllowOrigin::list(list)
}

/// The hosts and the browser origins a request may name when the API takes no key.
///
/// A page in the user's browser reaches a loopback API.
/// The `Origin` header names that page, so only a loopback origin is served.
/// A page whose name resolves to this machine sends its own name as `Host`, so only the
/// names of this server are served.
/// With a key, the key protects the API and the guard admits everything.
#[derive(Debug, Default)]
pub(crate) struct BrowserGuard {
    /// Whether every request carries a key.
    keyed: bool,
    /// The host names this server listens and is published on, lower case, without port.
    own_hosts: Vec<String>,
    /// Whether the server listens on every address, so that any address literal names it.
    any_address: bool,
}

impl BrowserGuard {
    /// The guard of a server whose key requirement is `keyed`, listening on `listen` and
    /// published under each of `published` (URLs or hosts).
    fn new(keyed: bool, listen: Option<&str>, published: &[String]) -> Self {
        let mut own_hosts = Vec::new();
        let mut any_address = false;
        if let Some(listen) = listen.and_then(host_of_authority) {
            any_address = listen
                .parse::<std::net::IpAddr>()
                .is_ok_and(|ip| ip.is_unspecified());
            own_hosts.push(listen);
        }
        for url in published {
            let authority = url.split_once("://").map_or(url.as_str(), |(_, rest)| rest);
            let authority = authority.split('/').next().unwrap_or_default();
            if let Some(host) = host_of_authority(authority) {
                own_hosts.push(host);
            }
        }
        Self {
            keyed,
            own_hosts,
            any_address,
        }
    }

    /// Whether a request from the page of `origin` is served.
    fn admits_origin(&self, origin: &str) -> bool {
        if self.keyed {
            return true;
        }
        origin
            .split_once("://")
            .and_then(|(_, authority)| host_of_authority(authority))
            .is_some_and(|host| is_loopback_host(&host))
    }

    /// Whether a request whose `Host` is `authority` is addressed to this server.
    fn admits_host(&self, authority: &str) -> bool {
        if self.keyed {
            return true;
        }
        let Some(host) = host_of_authority(authority) else {
            return false;
        };
        is_loopback_host(&host)
            || self.own_hosts.contains(&host)
            || (self.any_address && host.parse::<std::net::IpAddr>().is_ok())
    }
}

/// The host of `authority` (`host`, `host:port`, `[v6]:port`), lower case, brackets removed.
/// `None` when it names no host.
fn host_of_authority(authority: &str) -> Option<String> {
    let authority = authority.trim();
    let host = match authority.strip_prefix('[') {
        Some(v6) => v6.split_once(']')?.0,
        None if authority.matches(':').count() > 1 => authority,
        None => authority.split(':').next()?,
    };
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    (!host.is_empty()).then_some(host)
}

/// Whether `host` names this machine whatever the network: `localhost` or a loopback address.
fn is_loopback_host(host: &str) -> bool {
    host == "localhost"
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// The address a connection to the API comes from, recorded on each of its requests.
#[derive(Debug, Clone, Copy)]
pub struct RemoteAddr(pub std::net::SocketAddr);

/// The HTTP port of a node without a cluster secret.
/// Each connection it accepts sends without Nagle's delay, so a streamed token leaves at once.
pub struct PlainListener(pub tokio::net::TcpListener);

impl axum::serve::Listener for PlainListener {
    type Io = tokio::net::TcpStream;
    type Addr = std::net::SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        let (stream, from) = axum::serve::Listener::accept(&mut self.0).await;
        if let Err(e) = stream.set_nodelay(true) {
            tracing::debug!("set_nodelay on incoming connection failed: {e:#}");
        }
        (stream, from)
    }

    fn local_addr(&self) -> std::io::Result<Self::Addr> {
        axum::serve::Listener::local_addr(&self.0)
    }
}

impl axum::extract::connect_info::Connected<axum::serve::IncomingStream<'_, PlainListener>>
    for RemoteAddr
{
    fn connect_info(stream: axum::serve::IncomingStream<'_, PlainListener>) -> Self {
        Self(*stream.remote_addr())
    }
}

impl
    axum::extract::connect_info::Connected<
        axum::serve::IncomingStream<'_, crate::distributed::cluster_link::ClusterListener>,
    > for RemoteAddr
{
    fn connect_info(
        stream: axum::serve::IncomingStream<'_, crate::distributed::cluster_link::ClusterListener>,
    ) -> Self {
        Self(*stream.remote_addr())
    }
}

/// Whether `req` came from another machine: on a connection from an address other than
/// loopback, or on an encrypted cluster link.
/// A request with neither mark was made inside this process.
fn from_another_machine(req: &axum::extract::Request) -> bool {
    req.extensions()
        .get::<crate::distributed::cluster_link::SealedPeer>()
        .is_some()
        || req
            .extensions()
            .get::<axum::extract::ConnectInfo<RemoteAddr>>()
            .is_some_and(|&axum::extract::ConnectInfo(RemoteAddr(addr))| {
                !addr.ip().to_canonical().is_loopback()
            })
}

/// Refuses, when the API takes no key:
/// - a request from another machine, but on a cluster route or a health probe,
/// - a request from a page that is not on this machine,
/// - a request addressed to a host name that is not this server's.
///
/// A cluster route from another machine passes on to the check of its signature.
async fn guard_browser(
    axum::extract::State(guard): axum::extract::State<Arc<BrowserGuard>>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    if guard.keyed {
        return next.run(req).await;
    }
    let path = req.uri().path();
    let remote_client = from_another_machine(&req)
        && !is_health_path(path)
        && !crate::distributed::cluster_auth::is_peer_call(path, req.headers());
    let host = req
        .headers()
        .get(axum::http::header::HOST)
        .map(|h| h.to_str().ok())
        .or_else(|| req.uri().authority().map(|a| Some(a.as_str())));
    let refusal = match host {
        _ if remote_client => Some(
            "this server takes no API key and serves the clients of this machine alone; \
             other machines reach its cluster routes only",
        ),
        Some(host) if !host.is_some_and(|h| guard.admits_host(h)) => {
            Some("this server does not answer to that host name")
        }
        _ => None,
    }
    .or_else(|| {
        let origin = req.headers().get(axum::http::header::ORIGIN)?;
        (!origin.to_str().is_ok_and(|o| guard.admits_origin(o)))
            .then_some("a page from another origin may not call this server without an API key")
    });
    let Some(message) = refusal else {
        return next.run(req).await;
    };
    let dialect = Dialect::of(&req);
    (
        axum::http::StatusCode::FORBIDDEN,
        axum::Json(dialect.error_body("permission_error", "forbidden", message)),
    )
        .into_response()
}

/// Endpoints an orchestrator must reach without a credential and without a quota.
fn is_health_path(path: &str) -> bool {
    matches!(path, "/health" | "/healthz" | "/api/health" | "/ping")
}

tokio::task_local! {
    /// The client a request is counted against by the rate limit.
    static RATE_CLIENT: String;
}

/// The client the request being served is counted against, `None` outside a request or
/// without a rate limit.
pub(crate) fn rate_client() -> Option<String> {
    RATE_CLIENT.try_with(Clone::clone).ok()
}

/// The client an anonymous request is counted against: the address of its connection.
/// A request made inside this process has none and counts as `anonymous`.
fn anonymous_client(req: &axum::extract::Request) -> String {
    req.extensions()
        .get::<axum::extract::ConnectInfo<RemoteAddr>>()
        .map_or_else(
            || "anonymous".to_string(),
            |&axum::extract::ConnectInfo(RemoteAddr(addr))| addr.ip().to_canonical().to_string(),
        )
}

/// Apply the per-client rate limit, if one is configured.
///
/// The client is the API key when there is one, else the address of the connection.
/// The request runs with its client recorded, so work it hands on is counted against it.
async fn throttled(
    auth: &AuthGate,
    client: &str,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    let Some(limiter) = auth.limiter.as_ref() else {
        return next.run(req).await;
    };
    // Health probes are exempt, as they are from authentication. An orchestrator polls
    // liveness on a fixed schedule it does not coordinate with anyone; throttling that
    // turns a busy server into an apparently DEAD one, and restarting a loaded server
    // because it was briefly popular is worse than the load that caused it. Observed
    // while testing this: /health answered 429.
    if is_health_path(req.uri().path()) {
        return next.run(req).await;
    }
    let wait = match limiter.admit(client).await {
        Ok(()) => return RATE_CLIENT.scope(client.to_string(), next.run(req)).await,
        Err(wait) => wait,
    };
    // The refusal carries Retry-After.
    // The wait is the time until the bucket has a token, in whole seconds, at least 1.
    // A bucket that never refills names none.
    let dialect = Dialect::of(&req);
    let mut response = (
        axum::http::StatusCode::TOO_MANY_REQUESTS,
        axum::Json(dialect.error_body(
            "rate_limit_error",
            "too_many_requests",
            "rate limit exceeded",
        )),
    )
        .into_response();
    if let Some(wait) = wait {
        if let Ok(value) = axum::http::HeaderValue::from_str(&wait.as_secs().max(1).to_string()) {
            response
                .headers_mut()
                .insert(axum::http::header::RETRY_AFTER, value);
        }
    }
    response
}

/// Reject requests without a valid API key when authentication is required.
///
/// Health endpoints stay open: an orchestrator has to be able to probe liveness without
/// holding a credential, and they expose nothing.
async fn require_api_key(
    axum::extract::State(auth): axum::extract::State<Arc<AuthGate>>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    use axum::response::IntoResponse;
    if !auth.required {
        // Still throttled when a rate is configured: an open API is exactly the one
        // that needs a ceiling, and tying the limit to authentication would leave the
        // more exposed case unprotected.
        let client = anonymous_client(&req);
        return throttled(&auth, &client, req, next).await;
    }
    if is_health_path(req.uri().path()) {
        return next.run(req).await;
    }
    // `Authorization: Bearer <key>` is what the OpenAI clients already send; `X-API-Key`
    // is accepted so a plain curl does not need the ceremony.
    // Owned, so the request can be moved into the next layer afterwards.
    let presented: Option<String> = req
        .headers()
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| {
            v.strip_prefix("Bearer ")
                .or_else(|| v.strip_prefix("bearer "))
        })
        .or_else(|| req.headers().get("x-api-key").and_then(|v| v.to_str().ok()))
        .map(str::to_string);
    let dialect = Dialect::of(&req);
    match presented {
        Some(key) if auth.accepts(&key) => {
            crate::inference::engine::cache_scope::CacheScope::of_key(&key)
                .serve(throttled(&auth, &key, req, next))
                .await
        }
        _ => (
            axum::http::StatusCode::UNAUTHORIZED,
            axum::Json(dialect.error_body(
                "authentication_error",
                "unauthorized",
                "missing or invalid API key",
            )),
        )
            .into_response(),
    }
}

/// Bytes a JSON request may carry: images and audio travel base64 inside it.
const JSON_BODY_LIMIT: usize = 256 * 1024 * 1024;
/// Bytes an upload may carry: a model blob, a file, or a multipart request whose parts
/// each have their own cap. It stays clear of the sum of those caps, because one request
/// can carry several: an edit sends a source image, a mask and a reference face.
const UPLOAD_BODY_LIMIT: usize = 4 * 1024 * 1024 * 1024;

fn upload_body_limit() -> axum::extract::DefaultBodyLimit {
    axum::extract::DefaultBodyLimit::max(UPLOAD_BODY_LIMIT)
}

/// The extensions a checkpoint's weights come in.
const WEIGHT_EXTENSIONS: [&str; 6] = [".gguf", ".safetensors", ".bin", ".pt", ".pth", ".ckpt"];

/// Whether a listed model names weights at all. A Hugging Face repository whose snapshot holds
/// only its configuration is not one: it answered every request with not found. This is the
/// cheap, path-free half of the test; whether those weights are actually present and loadable
/// is `APIServer::serves_weights`, which reads the filesystem.
pub(crate) fn holds_weights(model: &crate::inference::load::model_manager::ModelMetadata) -> bool {
    model.source != "huggingface"
        || model.files.iter().any(|f| {
            let lower = f.to_ascii_lowercase();
            WEIGHT_EXTENSIONS.iter().any(|e| lower.ends_with(e))
        })
}

/// Whether the text loader could open a listed Hugging Face model. It reads GGUF and AWQ
/// checkpoints and nothing else, while the cache holds every repository ever fetched: a
/// plain safetensors checkpoint of a causal language model was advertised in the catalogue
/// and failed at load with "model file not found". The judgement is the loader's own - a
/// GGUF among the files, or the same AWQ test it makes - so the two cannot drift apart.
/// Anything that is not a causal language model is left to the engine that loads it.
pub(crate) fn text_loader_can_open(
    hf_dir: &str,
    model: &crate::inference::load::model_manager::ModelMetadata,
) -> bool {
    if model.source != "huggingface" {
        return true;
    }
    let manager =
        crate::inference::load::huggingface_manager::HuggingFaceManager::new(PathBuf::from(hf_dir));
    let Some(path) = manager.get_model_path(&model.id) else {
        return true;
    };
    if path.is_file() {
        return true;
    }
    // A checkpoint a model's own source reads in place, as the loader routes it.
    use crate::inference::generic_transformer::wide_sparse_config::WideSparseMeta;
    if WideSparseMeta::claims_checkpoint(&path) {
        return true;
    }
    let Ok(config) = std::fs::read_to_string(path.join("config.json")) else {
        return true;
    };
    let Ok(config) = serde_json::from_str::<serde_json::Value>(&config) else {
        return true;
    };
    let causal = config
        .get("architectures")
        .and_then(|a| a.as_array())
        .is_some_and(|a| {
            a.iter()
                .any(|v| v.as_str().is_some_and(|s| s.ends_with("ForCausalLM")))
        });
    if !causal {
        return true;
    }
    model
        .files
        .iter()
        .any(|f| f.to_ascii_lowercase().ends_with(".gguf"))
        || crate::inference::load::awq_loader::find_awq_model_dir(&path.to_string_lossy()).is_some()
}

impl APIServer {
    /// The cluster handle, if this node joined one.
    /// Read the catalogue once, before the node answers: every listing after this finds the
    /// header facts in memory.
    pub async fn warm_catalogue(&self) -> (usize, std::time::Duration) {
        let started = std::time::Instant::now();
        let models = self.model_manager.list_models().await.unwrap_or_default();
        let mut seen = std::collections::HashSet::new();
        for m in &models {
            if let Some(weights) = self.manifest_layer_path(&m.id, "model") {
                let _ = ollama::header_facts(&weights);
                seen.insert(weights);
            }
        }
        ollama::retain_facts(&seen);
        (seen.len(), started.elapsed())
    }

    pub(crate) fn cluster_handle(&self) -> Option<&Arc<crate::distributed::cluster::Cluster>> {
        self.cluster.as_ref()
    }

    /// The cluster this node hands requests to and copies models from.
    /// `None` outside a cluster and in a cluster without a secret.
    pub(crate) fn relaying_cluster(&self) -> Option<&Arc<crate::distributed::cluster::Cluster>> {
        self.cluster.as_ref().filter(|c| c.config.authenticated)
    }

    /// The monotonic origin the failure detector measures from.
    pub fn cluster_started(&self) -> std::time::Instant {
        *CLUSTER_EPOCH.get_or_init(std::time::Instant::now)
    }

    /// Takes a token of the rate limit of `client` for one line of its batch, waiting for it.
    /// `false` when its bucket never refills, so the line is not run.
    /// Without a rate limit or a client, `true` at once.
    pub(crate) async fn admit_batch_line(&self, client: Option<&str>) -> bool {
        let (Some(limiter), Some(client)) = (self.auth.limiter.as_ref(), client) else {
            return true;
        };
        loop {
            match limiter.admit(client).await {
                Ok(()) => return true,
                Err(Some(wait)) => tokio::time::sleep(wait).await,
                Err(None) => return false,
            }
        }
    }

    /// Record the address the API listens on, which this node reaches itself by.
    pub fn set_listen_address(&mut self, host: &str, port: u16) {
        self.own_url = Some(own_base_url(host, port));
        self.listen_host = Some(host.to_string());
    }

    /// Record a URL this node is published under, such as the one it advertises to peers.
    /// A request addressed to its host is addressed to this server.
    pub fn add_published_url(&mut self, url: &str) {
        self.published_urls.push(url.to_string());
    }

    /// The guard of the hosts and origins a request may name, from the key requirement, the
    /// listen address and the published URLs.
    fn browser_guard(&self) -> Arc<BrowserGuard> {
        let mut published = self.published_urls.clone();
        published.extend(self.default_inference_config.public_url.clone());
        Arc::new(BrowserGuard::new(
            self.auth.required,
            self.listen_host.as_deref(),
            &published,
        ))
    }

    /// Join a cluster. Called once at startup when peers are configured or discovered.
    pub fn attach_cluster(&mut self, cluster: Arc<crate::distributed::cluster::Cluster>) {
        self.cluster = Some(cluster);
    }

    /// How much of `prompt` this node holds for `model`, in tokens, and how many tokens it
    /// shares with the sequence the resident cache holds.
    ///
    /// Only the engine holding the model can answer: the tokeniser is its own, and so is the
    /// cache. `None` from the engine means not resident, which the caller reads as none.
    pub(crate) async fn cached_prompt_tokens(
        &self,
        model: &str,
        prompt: &str,
    ) -> Option<crate::distributed::routing::PrefixAnswer> {
        // The template first: the session holds the tokens the generation path prefilled, and
        // that path templates the prompt unless the caller asked for raw. Comparing against the
        // bare text diverges at token zero and answers zero forever.
        let templated =
            super::handlers::ollama::templated_prompt(self, model, prompt, None, None, false).await;
        let engines = self.engines.read().await;
        let entry = engines.iter().find(|e| e.model_id == model)?;
        let held = entry.engine.cached_prompt_tokens(model, &templated).await?;
        let count = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
        Some(crate::distributed::routing::PrefixAnswer {
            cached_tokens: count(held.tokens),
            resident_shared_tokens: Some(count(held.resident_shared)),
        })
    }

    /// The endpoints of the peers that list `model_id`, the nearest first: where a pull of an
    /// Ollama model copies it from before it asks the registry. Empty outside a cluster
    /// and in a cluster without a secret.
    pub(crate) fn model_holders(&self, model_id: &str) -> Vec<String> {
        let Some(cluster) = self.relaying_cluster() else {
            return Vec::new();
        };
        let now = crate::distributed::cluster_runtime::now_ms(self.cluster_started());
        crate::distributed::model_copy::holders(&cluster.peer_view(now), model_id)
    }

    /// Pull `model_id` from `source`, from a peer that lists it first.
    pub(crate) async fn pull_model(
        &self,
        model_id: &str,
        source: &str,
        progress: Option<crate::inference::load::model_manager::ProgressCallback>,
    ) -> anyhow::Result<crate::inference::load::model_manager::ModelMetadata> {
        let peers = self.model_holders(model_id);
        self.model_manager
            .pull_model_from(model_id, source, &peers, progress)
            .await
    }

    /// What this node publishes to its peers.
    ///
    /// `prefix_blocks` is empty for now and that is deliberate rather than forgotten: the
    /// hashes routing needs are the ones `paged_kv` computes over TOKEN blocks, and inventing
    /// them here from the prompt text would publish a cache that does not exist - routing
    /// would then send requests to a node for a prefix it never held. Until that is wired,
    /// selection weighs load, residency and measured rates, which is already the larger part.
    /// The catalogue this node could load from, as opposed to what it currently holds.
    ///
    /// Cached, because gossip asks for it every round while the answer changes when someone
    /// pulls a model - minutes apart at best. Listing walks the model directories, and doing
    /// that once a second on every node would be a filesystem load the cluster imposes on
    /// itself for nothing.
    /// `None` means the catalogue could not be read - published as "did not say" rather than
    /// as "nothing", so a transient directory error cannot quietly remove this node from every
    /// routing decision in the cluster.
    pub async fn servable_models(&self) -> Option<Vec<String>> {
        const REFRESH: std::time::Duration = std::time::Duration::from_secs(60);
        {
            let seen = self.servable.read().await;
            if let Some((at, ref list)) = *seen {
                if at.elapsed() < REFRESH {
                    return Some(list.clone());
                }
            }
        }
        let list: Vec<String> = match self.model_manager.list_models().await {
            // `id`, not `name`: a request names a model the way the API names it, tag
            // included. `name` is a display label with the tag dropped, so every quantisation
            // of one model collapses to the same string and matches no request at all - a
            // catalogue that looks full and answers nothing.
            Ok(mut models) => {
                // The media families found on disk are part of what this node serves,
                // exactly as the tags route lists them; a catalogue without them sent
                // every sound turn to a node that had no sound model either.
                #[cfg(feature = "media")]
                ollama::inject_local_media(self, &mut models);
                let listed = models.len();
                // A peer sent a request for a model this node lists and cannot load
                // would fail it; what is advertised is what can be served.
                let list: Vec<String> = models
                    .into_iter()
                    .filter(|m| self.serves_weights(m))
                    .map(|m| m.id)
                    .collect();
                if list.len() < listed {
                    tracing::debug!(
                        "cluster: {} listed models have no weight file and are not advertised",
                        listed - list.len()
                    );
                }
                list
            }
            Err(e) => {
                tracing::warn!("cluster: cannot list local models ({e}); publishing no catalogue");
                return None;
            }
        };
        *self.servable.write().await = Some((std::time::Instant::now(), list.clone()));
        Some(list)
    }

    /// What this node publishes about itself, for gossip and for its own place in the table.
    ///
    /// One function, because the node has to appear in its own routing table exactly as peers
    /// see it. Two builders would let the local view and the published view drift, and the
    /// symptom - a node judging itself by different facts than its peers use - is invisible
    /// until a request lands somewhere absurd.
    pub async fn local_node_state(&self) -> crate::distributed::membership::NodeState {
        let r = self.cluster_report().await;
        r.split().1
    }

    pub async fn cluster_report(&self) -> crate::distributed::cluster_runtime::PeerReport {
        let models: Vec<String> = self
            .engines
            .read()
            .await
            .iter()
            .map(|e| e.model_id.clone())
            .collect();
        let serves = self.servable_models().await;
        let node_id = self
            .cluster
            .as_ref()
            .map(|c| c.config.node_id.clone())
            .unwrap_or_default();
        // Published per model: this node's speed on one model predicts nothing about
        // another. The flat fields below stay as a fallback for a peer that has no entry.
        let by_model = crate::distributed::rate_meter::all();
        let rates = by_model.values().copied().fold(
            crate::distributed::rate_meter::Rates::default(),
            |acc, r| if r.samples > acc.samples { r } else { acc },
        );
        // The placement cost this node measured for each model, for the cluster's cut planner:
        // what a layer costs here depends on the hardware, not on the model being loaded, and a
        // node given a share loads it.
        let cost_by_model: std::collections::HashMap<String, (f64, f64)> = self
            .model_costs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let card_bytes_by_model: std::collections::HashMap<String, u64> = self
            .model_card_bytes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        // What the resident caches hold, and what a kept copy of it brings back.
        let (resident, copied) = self.resident_tokens_by_model().await;
        crate::distributed::cluster_runtime::PeerReport {
            node_id,
            models,
            serves,
            // Load as the gate sees it: what is running plus what is waiting, against the
            // gate's own capacity. Measured rather than guessed, and it is the same figure
            // that decides admission here, so a peer reading it sees what this node feels.
            // Load as the gate sees it: running plus waiting, against what this node can
            // actually take. It is the same figure that decides admission here, so a peer
            // reading it sees what this node feels rather than a count it cannot interpret.
            load: {
                let g = crate::api::gate::snapshot_of(&self.gates().await).await;
                let busy = (g.in_flight + g.queue_depth + self.media_jobs().len()) as f32;
                (busy / self.lanes().await.max(1) as f32).min(1.0)
            },
            // The raw queue alongside the fraction: routing prices the WAIT as rounds of
            // service, and only a count over a width can say how many rounds there are.
            // The generate path never crosses the admission gate, so the gate alone reads
            // idle under any load; the meter's own counter is where generations actually run.
            // A media job never crosses the gate either; it counts as one busy unit.
            busy: {
                let g = crate::api::gate::snapshot_of(&self.gates().await).await;
                (g.in_flight + g.queue_depth) as u32
                    + crate::distributed::rate_meter::in_flight()
                    + self.media_jobs().len() as u32
            },
            lanes: self.lanes().await as u32,
            // Probed once at startup and held by the manager, so publishing costs a lock
            // rather than an NVML pass per gossip round.
            devices: self
                .gpu_manager
                .as_ref()
                .map(|g| {
                    use crate::gpu::GPUManagerInterface;
                    g.get_devices().iter().map(|d| d.name()).collect()
                })
                .unwrap_or_default(),
            prefix_blocks: Vec::new(),
            cards: self.usable_cards(),
            // Measured on this node's own work. Zero until something has run here, which a
            // peer reads as unknown and prices pessimistically - a node has to earn its
            // reputation rather than be granted one from a nameplate.
            rates_by_model: by_model
                .into_iter()
                .map(|(m, r)| {
                    (
                        m,
                        (
                            r.prefill_tok_per_s,
                            r.decode_tok_per_s,
                            r.model_load_s,
                            r.agg_tok_per_s,
                        ),
                    )
                })
                .collect(),
            cost_by_model,
            card_bytes_by_model,
            peer_rtt_ms: self
                .cluster
                .as_ref()
                .map(|c| c.measured_rtts())
                .unwrap_or_default(),
            resident_tokens_by_model: resident,
            resident_copied_by_model: copied,
            prefill_tok_per_s: rates.prefill_tok_per_s,
            decode_tok_per_s: rates.decode_tok_per_s,
            model_load_s: rates.model_load_s,
        }
    }

    /// Apply the configured authentication policy.
    ///
    /// Separate from construction because the server is built before the config is
    /// resolved; calling it is what turns the setting into behaviour, and forgetting to
    /// call it leaves auth OFF - which is why the binary logs what it applied.
    pub fn configure_auth(
        &mut self,
        required: bool,
        keys: &[String],
        origins: &[String],
        rate_per_minute: usize,
        rate_burst: usize,
    ) {
        self.auth = Arc::new(AuthGate::new(
            required,
            keys,
            origins,
            rate_per_minute,
            rate_burst,
        ));
    }

    /// Create a new API server with explicit Ollama and HuggingFace directories
    pub fn new(ollama_models_dir: String, huggingface_models_dir: String) -> Self {
        Self::with_config(
            ollama_models_dir,
            huggingface_models_dir,
            InferenceConfig::default(),
        )
    }

    /// Create server with custom inference config
    pub fn with_config(
        ollama_models_dir: String,
        huggingface_models_dir: String,
        inference_config: InferenceConfig,
    ) -> Self {
        Self::with_config_and_keep_alive(
            ollama_models_dir,
            huggingface_models_dir,
            inference_config,
            get_default_keep_alive(),
        )
    }

    /// Create server with custom inference config and keep_alive
    pub fn with_config_and_keep_alive(
        ollama_models_dir: String,
        huggingface_models_dir: String,
        inference_config: InferenceConfig,
        keep_alive_minutes: i64,
    ) -> Self {
        let model_manager = Arc::new(ModelManager::new(
            &ollama_models_dir,
            &huggingface_models_dir,
        ));

        // Initialize GPU manager and detect GPUs
        let gpu_manager = Arc::new(GPUManagerImpl::new());
        info!("GPU manager initialized");

        // Initialize stats monitor
        let stats_monitor = Arc::new(StatsMonitor::new(Some(gpu_manager.clone())));

        // Get default keep_alive from env or use default
        let default_keep_alive = get_default_keep_alive();
        info!("Default keep_alive: {} minutes", default_keep_alive);

        #[cfg(any(feature = "audio", feature = "image"))]
        let fidelity = inference_config.fidelity;
        let request_gate = crate::api::gate::RequestGate::new(1);
        let engines = Arc::new(RwLock::new(Vec::new()));
        #[cfg(feature = "image")]
        let image_engine = Arc::new(ImageEngine::new(fidelity));
        #[cfg(feature = "audio")]
        let audio_engine = Arc::new(AudioEngine::new(fidelity));
        #[cfg(feature = "audio")]
        let tts_engine = Arc::new(crate::inference::engine::TtsEngine::new(fidelity));
        // The handles the reclaim hooks hold: weak, so a server that every other copy has
        // let go of frees nothing when a hook fires.
        let residents = ReclaimHandles {
            engines: Arc::downgrade(&engines),
            #[cfg(feature = "image")]
            image_engine: Arc::downgrade(&image_engine),
            #[cfg(feature = "audio")]
            audio_engine: Arc::downgrade(&audio_engine),
            #[cfg(feature = "audio")]
            tts_engine: Arc::downgrade(&tts_engine),
        };
        let server = Self {
            ollama_models_dir,
            huggingface_models_dir,
            model_manager,
            servable: Arc::new(RwLock::new(None)),
            model_costs: Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
            model_card_bytes: Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
            engines,
            sleepers: Arc::default(),
            gpu_manager: Some(gpu_manager),
            stats_monitor,
            default_keep_alive: keep_alive_minutes,
            default_inference_config: inference_config,
            #[cfg(feature = "image")]
            image_engine,
            #[cfg(feature = "audio")]
            audio_engine,
            #[cfg(feature = "audio")]
            tts_engine,
            forecast_engine: Arc::new(
                crate::inference::engine::forecast_engine::ForecastEngine::new(),
            ),
            request_gate,
            loading_locks: Arc::new(RwLock::new(std::collections::HashMap::new())),
            loading: Arc::default(),
            declared_contexts: Arc::default(),
            media_gate: Arc::new(tokio::sync::Mutex::new(())),
            #[cfg(feature = "image")]
            image_gather: Default::default(),
            media_jobs: Arc::new(std::sync::Mutex::new(MediaJobs::default())),
            // Defaults to off; `configure_auth` applies the config at startup.
            auth: Arc::new(AuthGate::new(false, &[], &[], 0, 10)),
            // Off until the binary joins one; `attach_cluster` is what turns it on.
            cluster: None,
            own_url: None,
            listen_host: None,
            published_urls: Vec::new(),
        };
        // Register every engine's idle resident with the central VRAM authority. The
        // hooks fire ONLY under the pressure protocol (a hot component that would otherwise
        // land on CPU), LRU-ordered; a request touching an engine bumps it to MRU.
        //
        // Driven by `ResidentEngine::ALL` - the same walk `unload_model` performs. Two
        // hand-written lists let an engine be reclaimable under pressure and unreachable on
        // request at the same time: `keep_alive:0` against a resident voice model would
        // answer "unload" and free nothing, while a video render evicted it without trouble.
        //
        // The LLM hook reclaims the LEAST-recently-used entry, one per call, so the
        // pressure loop re-probes between evictions and stops as soon as a card fits.
        // Before it existed, an image generation could never evict a chat model left
        // resident by its keep_alive - the "edit -> enhance -> edit" failure, where the
        // second edit OOM'd on the MMQ workspace with an idle LLM squatting the card.
        // The face networks are likewise not an engine but a cache, and were once
        // unreclaimable statics: five of them accumulated on one card and the server
        // retried OOMs in matmul with no way to free them short of a restart.
        for kind in ResidentEngine::ALL {
            let kind = *kind;
            let releaser = residents.clone();
            let holder = residents.clone();
            crate::inference::place::vram_manager::register_reclaimer(
                kind.reclaimer_name(),
                Box::new(move || {
                    let s = releaser.clone();
                    Box::pin(async move { s.release_resident(kind).await })
                }),
                Box::new(move || {
                    let s = holder.clone();
                    Box::pin(async move { s.resident_bytes(kind).await })
                }),
            );
        }
        server
    }

    /// Serialize one media job (load + generate) against every other media job.
    /// Held for the whole request; LLM generations are deliberately not gated.
    /// Take the media gate for a render of `model`, recorded as a running job for as long
    /// as the guard lives.
    pub(crate) async fn media_lock_for(&self, model: &str, kind: &'static str) -> MediaGuard {
        let gate = self.media_gate.clone().lock_owned().await;
        MediaGuard {
            _gate: gate,
            job: self.media_note(model, kind),
        }
    }

    /// Record a media job that runs outside the gate - a voice, a transcription - for as
    /// long as the note lives.
    pub(crate) fn media_note(&self, model: &str, kind: &'static str) -> MediaNote {
        let id = self
            .media_jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .start(model, kind);
        MediaNote {
            jobs: self.media_jobs.clone(),
            id,
        }
    }

    /// What each card admits as a whole load, probed once: a card's size does not change,
    /// and the gossip round must not pay an NVML pass.
    pub(crate) fn usable_cards(&self) -> Vec<u64> {
        crate::inference::place::room::card_sizes()
    }

    /// Whether one card of this node has `bytes` of room. A model that only fits split
    /// against the host is one a peer with a larger card should take, so every family's
    /// hand-over asks this with its own demand.
    pub(crate) fn card_holds(&self, bytes: u64) -> bool {
        crate::inference::place::room::a_card_holds(bytes)
    }

    /// How this node is named to its peers; none when it runs alone. Stamped on every
    /// event a render streams, so a client behind a hand-over knows where the work is.
    pub(crate) fn node_name(&self) -> Option<String> {
        self.cluster
            .as_ref()
            .map(|c| c.config.node_id.clone())
            .filter(|n| !n.is_empty())
    }

    /// The media jobs running now.
    pub(crate) fn media_jobs(&self) -> Vec<MediaJob> {
        self.media_jobs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .running()
    }

    /// Acquire the per-model load lock. Held for the duration of a single
    /// load attempt so two concurrent requests for the same model don't
    /// each spawn their own engine.
    async fn loading_lock(&self, model_id: &str) -> Arc<tokio::sync::Mutex<()>> {
        let mut locks = self.loading_locks.write().await;
        locks
            .entry(model_id.to_string())
            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(())))
            .clone()
    }

    /// Idempotent load. If the model is already in `engines`, returns Ok
    /// without doing work. Otherwise serialises with any in-flight load
    /// of the same model via `loading_lock`, double-checks after acquiring
    /// the lock, and only then calls engine.load_model() + pushes to
    /// engines. Caller-supplied `keep_alive_minutes` controls the
    /// expiration timer.
    /// Whether `model_id` is loaded and able to serve. A model that cannot, such as a pipeline
    /// head whose tail is gone, is unloaded here so the caller loads it afresh, planned over the
    /// nodes that remain.
    async fn engine_serves(&self, model_id: &str) -> bool {
        let Ok(engine) = self.get_engine(model_id).await else {
            return false;
        };
        let Some(why) = engine.unusable() else {
            return true;
        };
        tracing::warn!("{model_id} cannot serve ({why}): unloading it to load it again");
        drop(engine);
        let _ = self.unload_model(model_id).await;
        false
    }

    async fn ensure_loaded(&self, model_id: &str, keep_alive_minutes: i64) -> Result<(), String> {
        self.ensure_loaded_with_window(model_id, keep_alive_minutes, None, None)
            .await
    }

    /// Load `model_id` if it is not loaded, opening the context a request asked for.
    ///
    /// The window only reaches the engine that widens an already-loaded model, so a
    /// request that arrived first loaded at the configured context and then paid a second
    /// load to widen it - two passes over the weights of a large model before it answered
    /// anything. Given here, the first load is the only load.
    ///
    /// Bounded by what the checkpoint declares, as the widening path is: a model cannot
    /// open a window past its own.
    ///
    /// `max_tokens` is what the request that asks for the model may write, `None` for a load
    /// no request asks for.
    /// A loaded model that a load in full serves faster loads again, as [`Self::replace_in_full`]
    /// prices it.
    pub(crate) async fn ensure_loaded_with_window(
        &self,
        model_id: &str,
        keep_alive_minutes: i64,
        window: Option<usize>,
        max_tokens: Option<u64>,
    ) -> Result<(), String> {
        // Fast path: already loaded, and still able to serve.
        // A model unloaded for a load in full opens the window it held again.
        let mut window = window;
        if self.engine_serves(model_id).await {
            match self.replace_in_full(model_id, Some(max_tokens)).await {
                None => {
                    // A model that serves a request is priced in full once its requests end.
                    self.replace_when_idle().await;
                    return Ok(());
                }
                Some(held) => window = window.or((held > 0).then_some(held)),
            }
        }
        let lock = self.loading_lock(model_id).await;
        let _g = lock.lock().await;
        // Re-check under the lock - another concurrent request may have
        // already loaded it.
        if self.engine_serves(model_id).await {
            return Ok(());
        }
        if let Some(refusal) = self.companion_refusal(model_id).await {
            return Err(refusal);
        }
        // Announce the load so a client listing models sees it in flight rather than a gap; the
        // guard clears it whichever way this function returns, error included.
        let load_guard = self.loading.begin(model_id);
        let load_report = load_guard.reporter();
        let mut config = self.config_for_model(model_id);
        if let Some(want) = window {
            let want = match self.declared_context(model_id) {
                Some(declared) => want.min(declared),
                None => want,
            };
            if want > config.context_length {
                config.context_length = want;
            }
        }
        // Pressure protocol: idle MEDIA residents (image/video/TTS engines) hold
        // VRAM this LLM may need. Same rule as the media loads in reverse -
        // hetero placement first, reclaim only when the model would not fit a
        // GPU otherwise. Sized from the checkpoint file (resident ~ file size
        // for GGUF).
        let hot = self.model_blob_size(model_id, &config);
        // Resident language models stay while the cards hold the incoming one too; the
        // least recently used go first when they would push it off the cards.
        let per_card = self.model_load_reserve(model_id, &config);
        self.evict_to_make_room(
            model_id,
            hot,
            per_card,
            model_manager::Incoming::Language {
                config: &config,
                max_tokens,
            },
        )
        .await;
        self.evict_for_host_room(model_id).await;
        if hot > 0 {
            crate::inference::place::vram_manager::ensure_gpu_headroom("llm", hot, 0).await;
        }
        // A LOAD THAT RUNS OUT OF MEMORY IS NOT A MISSING MODEL.
        //
        // There was no retry here: a chat request that arrived while a render held the
        // cards failed outright, and the handler turned that into a 404 - "could not be
        // loaded" - for a model sitting on disk. Observed under exactly the load this
        // server is for: `cuda OOM in QCudaStorage upload on GPU0` during the load, 404
        // to the caller 91 seconds later.
        //
        // So it escalates instead, the same way the image path does: each notch shrinks
        // every card's usable budget, which moves layers off the GPU rather than
        // re-packing the starved one, and the last notch places on the host, which
        // always fits. Slower is a result; a 404 is not.
        // The load starts from no pressure of its own.
        // The pressure another model or the media engines raised moves their placements only.
        crate::inference::place::vram_manager::degrade_reset_for(model_id);
        let woke_at = self
            .sleepers
            .sleeping(model_id)
            .then(std::time::Instant::now);
        // Each attempt loads a fresh engine: the pools come back first, then what other models
        // keep for later requests, then idle residents give way, then every re-plan loads one
        // pressure rung further off the cards.
        let loaded = crate::inference::place::recover::retry_on_oom_for(
            model_id,
            model_id,
            || {
                let config = config.clone();
                let load_report = load_report.clone();
                async move {
                    let engine = Arc::new(LlmEngine::with_config(config));
                    engine.report_loads_to(load_report);
                    engine.load_model().await.map_err(|e| e.to_string())?;
                    Ok::<_, String>(engine)
                }
            },
            crate::inference::place::recover::oom_message,
            crate::inference::place::ladder::release_pools,
            || self.evict_idle_llm(model_id),
            |_, _| std::future::ready(None),
        )
        .await;
        let engine = match loaded {
            Ok(engine) => engine,
            Err(e) => {
                tracing::warn!("llm: {model_id} failed to load: {e}");
                return Err(e);
            }
        };
        if let Some(at) = woke_at {
            self.sleepers.release(model_id);
            info!(
                "Model {model_id} woke from sleep in {:.2}s",
                at.elapsed().as_secs_f64()
            );
        }
        // Measure this node's placement cost for the model, once, while it is loaded: the on-card
        // layer time and the cost of a routed expert missed to the cores. Published in gossip so the
        // cluster plans a cut from measured facts. A model with no streamed experts declares no
        // shape and is not priced; a node that cannot run the bench simply publishes nothing.
        //
        // Only a clustered node needs any of this - a lone node reads no cost, plans no split, and
        // gossips to no one - so a lone node skips the bench entirely and its load path is exactly
        // what it was before.
        let clustered = self
            .cluster
            .as_ref()
            .is_some_and(|c| c.config.is_clustered());
        if let Some((dim, inter, gate_dt, down_dt)) = if clustered {
            engine.expert_cost_shape().await
        } else {
            None
        } {
            // The miss bench is a few hundred CPU iterations; run it off the async worker so a
            // model load never stalls the runtime.
            let profile = tokio::task::spawn_blocking(move || {
                crate::distributed::auto_tune::local_profile(dim, inter, gate_dt, down_dt)
            })
            .await
            .ok()
            .flatten();
            if let Some(p) = profile {
                self.model_costs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(model_id.to_string(), (p.layer_ms, p.miss_ms));
                // With peers, decide the placement from the measured profiles and, when a split
                // pays, form the pipeline it names. Otherwise serving stays on one node.
                if let Some(cluster) = self.cluster.as_ref() {
                    if cluster.config.is_clustered() {
                        if let Some((attn, ebytes, ws, act)) = engine.placement_model_inputs().await
                        {
                            let cuts = engine.placement_cut_allowed().await;
                            let local_cards: u64 = self.usable_cards().iter().sum();
                            let local = crate::distributed::cut_plan::NodeProfile {
                                vram: local_cards,
                                layer_ms: p.layer_ms,
                                miss_ms: p.miss_ms,
                            };
                            let now =
                                crate::distributed::cluster_runtime::now_ms(self.cluster_started());
                            let (nodes, rtt_pairs) = cluster.placement_inputs(model_id, now, local);
                            let rtt_refs: Vec<(&str, &str, f64)> = rtt_pairs
                                .iter()
                                .map(|(a, b, r)| (a.as_str(), b.as_str(), *r))
                                .collect();
                            match crate::distributed::auto_tune::auto_distribution(
                                &attn, ebytes, ws, act, &nodes, &rtt_refs,
                                |at| cuts.get(at).copied().unwrap_or(true),
                            ) {
                                Some(plan) if plan.segments.len() > 1 => {
                                    match self
                                        .form_pipeline_head(&engine, cluster, model_id, &plan)
                                        .await
                                    {
                                        Ok(msg) => info!("{msg}"),
                                        Err(e) => tracing::warn!(
                                            "cluster auto-tune {model_id}: pipeline not formed ({e}); one node"
                                        ),
                                    }
                                }
                                Some(_) => info!(
                                    "cluster auto-tune {model_id}: single node is fastest; not splitting"
                                ),
                                None => info!(
                                    "cluster auto-tune {model_id}: not enough measured nodes to plan a split"
                                ),
                            }
                        }
                    }
                }
            }
        }
        // A model with no streamed experts is a dense stack: its layers are priced by what a
        // layer costs on each node's cards and host, and cut across nodes when that pays.
        let engine = if clustered && engine.expert_cost_shape().await.is_none() {
            self.split_dense_model(engine, model_id, &config).await?
        } else {
            engine
        };
        let replicas = self.load_replicas(model_id, &config, &engine).await;
        let expire_handle = if keep_alive_minutes > 0 {
            Some(self.schedule_expiration(model_id.to_string(), keep_alive_minutes))
        } else {
            None
        };
        // The chat format is read with the load, so the first request does not parse the
        // file's vocabulary on its way to the first token.
        let chat_format = self.read_chat_format(model_id);
        let mut engines = self.engines.write().await;
        // Final dedup: in case the lock was bypassed (e.g. an admin path),
        // refuse to push if an entry already exists.
        if engines.iter().any(|e| e.model_id == model_id) {
            // Drop our extra engine before returning to free its resources.
            // Engine's Drop impl handles teardown.
            return Ok(());
        }
        let mut entry =
            LoadedModelEntry::new(model_id.to_string(), engine, Some(keep_alive_minutes))
                .with_replicas(replicas);
        // The plan of the load is priced again once the other models change.
        entry.priced = std::sync::Mutex::new(Some(model_manager::neighbours(&engines, model_id)));
        entry.expire_handle = expire_handle;
        entry.chat_format = Some(chat_format);
        engines.push(entry);
        Ok(())
    }

    /// The copies of `primary` the configuration asks for, each whole on a card the others do not
    /// use. A model that is not whole on one card is served once, and a copy that cannot be
    /// placed whole on its card is dropped.
    async fn load_replicas(
        &self,
        model_id: &str,
        config: &InferenceConfig,
        primary: &Arc<LlmEngine>,
    ) -> Vec<Arc<LlmEngine>> {
        let wanted = config.replicas.saturating_sub(1);
        if wanted == 0 {
            return Vec::new();
        }
        let whole_on = |p: &crate::inference::place::Placement| {
            (p.cards.len() == 1 && p.host_layers == 0).then(|| p.cards.clone())
        };
        let Some(used) = primary.placement().await.as_ref().and_then(whole_on) else {
            tracing::warn!("{model_id}: not whole on one card, so served once");
            return Vec::new();
        };
        let mut taken = used;
        let mut copies = Vec::new();
        let others: Vec<usize> = crate::inference::place::room::card_rooms()
            .into_iter()
            .map(|c| c.index)
            .filter(|i| !taken.contains(i))
            .collect();
        for card in others.into_iter().take(wanted) {
            let mut copy_config = config.clone();
            copy_config.device_index = Some(card);
            copy_config.replicas = 1;
            let engine = Arc::new(LlmEngine::with_config(copy_config));
            if let Err(e) = engine.load_model().await.map_err(|e| e.to_string()) {
                tracing::warn!("{model_id}: no copy on card {card}: {e}");
                continue;
            }
            let on_card = std::collections::BTreeSet::from([card]);
            if engine.placement().await.as_ref().and_then(whole_on) == Some(on_card.clone()) {
                info!("{model_id}: a copy is serving from card {card}");
                taken.insert(card);
                copies.push(engine);
            } else {
                tracing::warn!("{model_id}: no room whole on card {card}; no copy there");
                let _ = engine.unload().await;
            }
        }
        copies
    }

    /// Read the chat template blob from an Ollama manifest for a given model.
    /// The description a distributor packaged with the model: format, family, size and
    /// quantisation, as it publishes them.
    fn read_manifest_config(&self, model_id: &str) -> Option<serde_json::Value> {
        let (name, tag) = match model_id.split_once(':') {
            Some((n, t)) => (n.to_lowercase(), t),
            None => (model_id.to_lowercase(), "latest"),
        };
        let ollama = crate::inference::load::ollama_manager::OllamaManager::new(PathBuf::from(
            &self.ollama_models_dir,
        ));
        let manifest_path = ollama.get_model_path(&name, tag)?;
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&manifest_path).ok()?).ok()?;
        let digest = manifest.get("config")?.get("digest")?.as_str()?;
        let blob = crate::inference::load::ollama_manager::OllamaManager::blob_for(
            &manifest_path,
            digest,
        )?;
        serde_json::from_str(&std::fs::read_to_string(blob).ok()?).ok()
    }

    /// A blob from the model's manifest, by layer kind (`model`, `params`, `license`, `template`).
    /// Whether this node can actually load a listed model, not merely that a manifest names its
    /// weights. Extends `holds_weights` with the two cases a listing otherwise promised and could
    /// not keep: a Hugging Face causal LM the text loader does not read (see
    /// `text_loader_can_open`), and an Ollama manifest whose model blob was deleted to free space
    /// while the manifest stayed behind - `deepseek-r1:70b-ffnq3` did exactly that. An Ollama
    /// layout that does not resolve to a model blob is left alone rather than guessed wrong.
    pub(crate) fn serves_weights(
        &self,
        model: &crate::inference::load::model_manager::ModelMetadata,
    ) -> bool {
        if !holds_weights(model) {
            return false;
        }
        if model.source == "huggingface" {
            return text_loader_can_open(&self.huggingface_models_dir, model);
        }
        match self.manifest_layer_path(&model.id, "model") {
            Some(blob) => blob.exists() && !wide_sparse_sibling::is_companion(&blob),
            None => true,
        }
    }

    /// The model that takes `model_id` as its companion, when `model_id` names a companion
    /// file and not a model.
    ///
    /// `Some(None)` for a companion no listed model takes.
    /// `None` for anything else.
    ///
    /// Several models read one companion when their blobs, or their drafts, are the same.
    /// The owner is the reader whose blob a further model layer of the companion's manifest names.
    /// Among several such readers, or without one, it is the reader whose companion tag is
    /// `model_id`.
    /// Without either it is the first reader in catalogue order, and the log names it.
    pub(crate) async fn companion_owner(&self, model_id: &str) -> Option<Option<String>> {
        let layers = self.manifest_layer_paths(model_id, "model");
        let companion = layers.first()?.clone();
        if !wide_sparse_sibling::is_companion(&companion) {
            return None;
        }
        let models = self.model_manager.list_models().await.unwrap_or_default();
        let mut readers: Vec<&str> = models
            .iter()
            .filter(|m| m.source != "huggingface" && m.id != model_id)
            .filter(|m| {
                self.manifest_layer_path(&m.id, "model")
                    .is_some_and(|blob| wide_sparse_sibling::takes_companion(&blob, &companion))
            })
            .map(|m| m.id.as_str())
            .collect();
        readers.sort_unstable();
        readers.dedup();
        // The further model layers of the companion's manifest name the model it was written for.
        let declared: Vec<PathBuf> = layers[1..]
            .iter()
            .filter_map(|p| std::fs::canonicalize(p).ok())
            .collect();
        let holds_declared = |reader: &str| {
            self.manifest_layer_path(reader, "model")
                .and_then(|p| std::fs::canonicalize(p).ok())
                .is_some_and(|blob| declared.contains(&blob))
        };
        let requested = self
            .manifest_path(model_id)
            .and_then(|p| std::fs::canonicalize(p).ok());
        let tagged = |reader: &str| {
            let tag = self
                .manifest_path(reader)
                .and_then(|m| wide_sparse_sibling::companion_manifest(&m))
                .and_then(|p| std::fs::canonicalize(p).ok());
            tag.is_some() && tag == requested
        };
        let pick = |rule: &dyn Fn(&str) -> bool| readers.iter().copied().find(|r| rule(r));
        let named = pick(&|r| holds_declared(r) && tagged(r))
            .or_else(|| pick(&holds_declared))
            .or_else(|| pick(&tagged));
        let owner = named.or_else(|| readers.first().copied());
        if let (None, Some(first), true) = (named, owner, readers.len() > 1) {
            info!(
                "'{model_id}' is read by {}: '{first}' serves it, the first in the catalogue",
                readers.join(", ")
            );
        }
        Some(owner.map(str::to_string))
    }

    /// Why `model_id` cannot be served, when it names a companion file and not a model.
    pub(crate) async fn companion_refusal(&self, model_id: &str) -> Option<String> {
        let owner = self.companion_owner(model_id).await?;
        Some(match owner {
            Some(owner) => format!(
                "'{model_id}' is a companion file of '{owner}', not a model: \
                 request '{owner}', which reads it"
            ),
            None => format!(
                "'{model_id}' is a companion file, not a model, and no model in the store reads it"
            ),
        })
    }

    /// The model a request that names `requested` is served by, under its own name.
    ///
    /// The name takes its tag, `latest` when it has none.
    /// A companion file stands for the model that reads it.
    /// A companion no listed model reads keeps its name, and its load is refused.
    pub(crate) async fn served_model_id(&self, requested: &str) -> String {
        let id = normalize_model_id(requested);
        match self.companion_owner(&id).await {
            Some(Some(owner)) => owner,
            _ => id,
        }
    }

    /// The manifest of `model_id` in the Ollama store, its tag `latest` when it has none.
    fn manifest_path(&self, model_id: &str) -> Option<PathBuf> {
        let (name, tag) = match model_id.split_once(':') {
            Some((n, t)) => (n.to_lowercase(), t),
            None => (model_id.to_lowercase(), "latest"),
        };
        let ollama = crate::inference::load::ollama_manager::OllamaManager::new(PathBuf::from(
            &self.ollama_models_dir,
        ));
        ollama.get_model_path(&name, tag)
    }

    /// The blob of the first layer of kind `kind` (`model`, `params`, `license`, `template`) in
    /// the manifest of `model_id`.
    fn manifest_layer_path(&self, model_id: &str, kind: &str) -> Option<PathBuf> {
        self.manifest_layer_paths(model_id, kind).into_iter().next()
    }

    /// The blobs of every layer of kind `kind` in the manifest of `model_id`, in manifest order.
    fn manifest_layer_paths(&self, model_id: &str, kind: &str) -> Vec<PathBuf> {
        let Some(manifest_path) = self.manifest_path(model_id) else {
            return Vec::new();
        };
        let Some(manifest) = std::fs::read_to_string(&manifest_path)
            .ok()
            .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        else {
            return Vec::new();
        };
        let layers = manifest.get("layers").and_then(|l| l.as_array());
        layers
            .into_iter()
            .flatten()
            .filter(|layer| {
                let media = layer.get("mediaType").and_then(|v| v.as_str());
                media.and_then(|m| m.rsplit('.').next()) == Some(kind)
            })
            .filter_map(|layer| {
                let digest = layer.get("digest").and_then(|v| v.as_str())?;
                crate::inference::load::ollama_manager::OllamaManager::blob_for(
                    &manifest_path,
                    digest,
                )
            })
            .collect()
    }

    fn read_manifest_layer(&self, model_id: &str, kind: &str) -> Option<String> {
        std::fs::read_to_string(self.manifest_layer_path(model_id, kind)?).ok()
    }

    /// The generation defaults a model ships with, as the `PARAMETER` lines of a Modelfile.
    fn read_model_parameters(&self, model_id: &str) -> Option<String> {
        let params: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(&self.read_manifest_layer(model_id, "params")?).ok()?;
        let mut lines = Vec::new();
        // A repeated key is one line each, which is how `stop` carries several sequences.
        let mut push = |k: &str, v: &serde_json::Value| {
            let rendered = match v {
                serde_json::Value::String(s) => format!("{s:?}"),
                other => other.to_string(),
            };
            lines.push(format!("{k:<31}{rendered}"));
        };
        for (k, v) in &params {
            match v {
                serde_json::Value::Array(xs) => xs.iter().for_each(|x| push(k, x)),
                other => push(k, other),
            }
        }
        (!lines.is_empty()).then(|| lines.join("\n"))
    }

    /// What a model's files say about how it is prompted: its Ollama manifest and weights,
    /// else its HuggingFace file or checkpoint directory. Empty when none is found.
    fn read_chat_format(&self, model_id: &str) -> chat_prompt::ChatFormat {
        self.read_ollama_chat_format(model_id)
            .or_else(|| {
                // A hub repository read with a selector answers from the GGUF the load reads.
                self.hub_gguf(model_id, &self.config_for_model(model_id))
                    .map(|p| chat_prompt::path_chat_format(&p))
            })
            .or_else(|| {
                let hf = crate::inference::load::huggingface_manager::HuggingFaceManager::new(
                    PathBuf::from(&self.huggingface_models_dir),
                );
                hf.get_model_path(model_id)
                    .map(|p| chat_prompt::path_chat_format(&p))
            })
            .unwrap_or_default()
    }

    /// An Ollama model's chat format: the weights' Jinja template, else the packaged
    /// template layer, else the weights' own template string; the vocabulary markers are
    /// the weights'. `None` when the model has no manifest.
    fn read_ollama_chat_format(&self, model_id: &str) -> Option<chat_prompt::ChatFormat> {
        let (model_name, tag) = if model_id.contains(':') {
            let parts: Vec<&str> = model_id.split(':').collect();
            (
                parts[0].to_lowercase(),
                parts.get(1).copied().unwrap_or("latest"),
            )
        } else {
            (model_id.to_lowercase(), "latest")
        };
        let ollama = crate::inference::load::ollama_manager::OllamaManager::new(PathBuf::from(
            &self.ollama_models_dir,
        ));
        let manifest_path = ollama.get_model_path(&model_name, tag)?;
        let content = std::fs::read_to_string(&manifest_path).ok()?;
        let manifest: serde_json::Value = serde_json::from_str(&content).ok()?;
        let layers = manifest.get("layers")?.as_array()?;
        let mut model_blob: Option<PathBuf> = None;
        let mut packaged: Option<String> = None;
        for layer in layers {
            let media_type = layer
                .get("mediaType")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let blob = || {
                layer.get("digest").and_then(|v| v.as_str()).and_then(|d| {
                    crate::inference::load::ollama_manager::OllamaManager::blob_for(
                        &manifest_path,
                        d,
                    )
                })
            };
            if media_type.contains("template") {
                if let Some(blob_path) = blob() {
                    packaged = std::fs::read_to_string(&blob_path).ok();
                }
            }
            if media_type.contains("model") {
                model_blob = blob();
            }
        }
        // The weights' Jinja template is evaluated exactly; the packaged Go template is only
        // approximated by pattern-matching, so the Jinja one wins when both exist.
        let weights = model_blob
            .map(|b| chat_prompt::path_chat_format(&b))
            .unwrap_or_default();
        let bare_package = packaged.is_none();
        let template = match weights.template {
            Some(j) if j.contains("{%") => Some(j),
            other => packaged.or(other),
        };
        Some(chat_prompt::ChatFormat {
            template,
            vocabulary: weights.vocabulary,
            bare_package,
            text_to_text: false,
        })
    }

    /// True when the model accepts image input (has a vision projector)  -
    /// Stage C capability probe, done WITHOUT loading the model. Ollama
    /// packages the vision tower as a separate manifest layer
    /// (`application/vnd.ollama.image.projector`), so a manifest scan is an
    /// exact, load-free signal for all Ollama vision models. A HuggingFace
    /// model is read from its files: a sibling `mmproj*.gguf` or a checkpoint
    /// `config.json` declaring a `vision_config`.
    fn model_has_vision(&self, model_id: &str) -> bool {
        let (model_name, tag) = if model_id.contains(':') {
            let parts: Vec<&str> = model_id.split(':').collect();
            (
                parts[0].to_lowercase(),
                parts.get(1).copied().unwrap_or("latest"),
            )
        } else {
            (model_id.to_lowercase(), "latest")
        };
        let ollama = crate::inference::load::ollama_manager::OllamaManager::new(PathBuf::from(
            &self.ollama_models_dir,
        ));
        if let Some(manifest_path) = ollama.get_model_path(&model_name, tag) {
            if let Ok(content) = std::fs::read_to_string(&manifest_path) {
                if let Ok(manifest) = serde_json::from_str::<serde_json::Value>(&content) {
                    if let Some(layers) = manifest.get("layers").and_then(|l| l.as_array()) {
                        if layers.iter().any(|layer| {
                            layer
                                .get("mediaType")
                                .and_then(|v| v.as_str())
                                .is_some_and(|mt| mt.contains("projector"))
                        }) {
                            return true;
                        }
                    }
                }
            }
        }
        let hf = crate::inference::load::huggingface_manager::HuggingFaceManager::new(
            PathBuf::from(&self.huggingface_models_dir),
        );
        hf.get_model_path(model_id)
            .is_some_and(|p| files_carry_vision(&p))
    }

    /// True when the model takes audio input: its files carry a speech tower this build
    /// reads. Read from the files without loading the model, as the vision probe is.
    pub(crate) fn model_has_audio(&self, model_id: &str) -> bool {
        let hf = crate::inference::load::huggingface_manager::HuggingFaceManager::new(
            PathBuf::from(&self.huggingface_models_dir),
        );
        hf.get_model_path(model_id)
            .is_some_and(|p| files_carry_audio(&p))
    }

    /// Create an InferenceConfig for a model, resolving the correct models_dir.
    /// Checks HuggingFace dir first (for flat GGUF downloads), then Ollama dir.
    /// Run this node as one segment of a cross-node pipeline for `model_id`, serving layers
    /// `[from, to)`: bind an ephemeral port, load the range on its own thread, and serve the boundary
    /// frames until the upstream hangs up. `next` is the node running the layers after `to`, `None`
    /// for the final segment. Returns the port the upstream connects its link to. The model is loaded
    /// inside the thread, so it never crosses a thread boundary.
    pub(crate) async fn become_pipeline_tail(
        &self,
        model_id: &str,
        from: usize,
        to: usize,
        next: Option<std::net::SocketAddr>,
        window: Option<usize>,
    ) -> Result<u16, String> {
        let engine = LlmEngine::with_config(self.config_for_model(model_id));
        engine
            .resolve_model_file(model_id)
            .ok_or_else(|| format!("pipeline tail: model {model_id} not found on this node"))?;
        let listener = self
            .tail_listener()
            .map_err(|e| format!("pipeline tail: bind: {e}"))?;
        // A head that does not connect within one handshake window leaves the share to end.
        let wait = crate::distributed::cluster_auth::current()
            .map(|auth| auth.window())
            .or_else(|| {
                self.cluster_handle()
                    .map(|c| std::time::Duration::from_millis(c.config.gossip_interval_ms))
            });
        let port = listener
            .local_addr()
            .map_err(|e| format!("pipeline tail: addr: {e}"))?
            .port();
        // The share is placed by the engine's own ladder and served from there.
        {
            // Held while the share loads, so no request loads the whole model beside it.
            let lock = self.loading_lock(model_id).await;
            let _loading = lock.lock().await;
            // This node's own copy of the model gives way: the share is placed on the room it
            // frees, by the same ladder that placed the whole.
            if let Err(e) = self.unload_model(model_id).await {
                tracing::warn!("pipeline tail: {model_id} not unloaded: {e:?}");
            }
            let mut config = self.config_for_model(model_id);
            config.layer_share = Some((from, to));
            let share = LlmEngine::with_config(config);
            let model = share.load_segment(window).await.map_err(|e| {
                format!("pipeline tail: load layers [{from}, {to}) of {model_id}: {e}")
            })?;
            let name = model_id.to_string();
            std::thread::Builder::new()
                .name(format!("pipeline-tail-{model_id}"))
                .spawn(move || {
                    let ended = crate::inference::serve::pipeline_segment::serve_segment_within(
                        model, next, listener, wait,
                    );
                    if let Err(e) = ended {
                        tracing::warn!("pipeline tail of {name} exited: {e}");
                    }
                    crate::inference::place::ladder::release_pools();
                })
                .map_err(|e| format!("pipeline tail: spawn: {e}"))?;
        }
        info!("pipeline tail: serving {model_id} layers [{from}, {to}) on port {port}");
        Ok(port)
    }

    /// The wire port of a pipeline share: an ephemeral port on the address the API listens on,
    /// loopback when none was set.
    pub(crate) fn tail_listener(&self) -> std::io::Result<std::net::TcpListener> {
        let host = self.listen_host.as_deref().unwrap_or("127.0.0.1");
        let bare = host.trim_start_matches('[').trim_end_matches(']');
        std::net::TcpListener::bind((bare, 0))
    }

    /// Whether `ip` is the address of a peer this node knows, from the endpoint it announced.
    pub(crate) async fn is_peer_address(&self, ip: std::net::IpAddr) -> bool {
        let Some(cluster) = self.cluster_handle() else {
            return false;
        };
        let now = crate::distributed::cluster_runtime::now_ms(self.cluster_started());
        for peer in cluster.peer_view(now).into_iter().filter(|p| !p.is_self) {
            let Some(endpoint) = peer.endpoint else {
                continue;
            };
            let authority = endpoint
                .split_once("://")
                .map_or(endpoint.as_str(), |(_, rest)| rest)
                .split('/')
                .next()
                .unwrap_or_default()
                .to_string();
            let Ok(found) = tokio::net::lookup_host(authority).await else {
                continue;
            };
            if found
                .into_iter()
                .any(|a| a.ip().to_canonical() == ip.to_canonical())
            {
                return true;
            }
        }
        false
    }

    /// Ask every live peer that has published no cost for `model_id` to measure it, together, and
    /// wait for the gossip rounds that carry their answers here. A peer that cannot measure (the
    /// model is not on it, or it fails) is left out of the plan, as an unmeasured one was.
    async fn measure_peers(&self, cluster: &crate::distributed::cluster::Cluster, model_id: &str) {
        let now = crate::distributed::cluster_runtime::now_ms(self.cluster_started());
        let peers = cluster.unmeasured_peers(model_id, now);
        if peers.is_empty() {
            return;
        }
        let client = reqwest::Client::new();
        let asks = peers.iter().map(|(node, url)| {
            let client = client.clone();
            async move {
                let reply = crate::distributed::cluster_auth::send(
                    client
                        .post(format!("{}/api/cluster/measure", url.trim_end_matches('/')))
                        .json(&serde_json::json!({ "model": model_id })),
                )
                .await
                .and_then(|r| r.error_for_status().map_err(Into::into));
                match reply {
                    Ok(_) => info!("cluster auto-tune {model_id}: {node} measured its layers"),
                    Err(e) => {
                        tracing::warn!("cluster auto-tune {model_id}: {node} not measured: {e}")
                    }
                }
            }
        });
        futures::future::join_all(asks).await;
        // A peer publishes its cost on its next report; two rounds cover the one in flight.
        tokio::time::sleep(std::time::Duration::from_millis(
            2 * cluster.config.gossip_interval_ms,
        ))
        .await;
    }

    /// `prompt` read by `model_id`, loaded if it is not, and the KV cache it leaves as the bytes
    /// of a handover for the instance that asked.
    /// `probe` hears the reading as it goes.
    pub(crate) async fn read_prompt_for_peer(
        &self,
        model_id: &str,
        prompt: &str,
        probe: Option<Arc<crate::request_metrics::RequestProbe>>,
    ) -> Result<Vec<u8>, String> {
        self.ensure_loaded(model_id, DEFAULT_KEEP_ALIVE_MINUTES)
            .await?;
        let engine = self
            .get_engine(model_id)
            .await
            .map_err(|e| format!("{e:?}"))?;
        let _gate = self.serial_path_for_peer(&engine, model_id).await?;
        engine
            .read_prompt_for_peer(prompt, probe)
            .await
            .map_err(|e| e.to_string())
    }

    /// The serial gate of `model_id`, held with its model out of the batch worker.
    ///
    /// A peer's prompt is read on the serial path, which keeps the snapshot handed over.
    /// The read waits for the requests the worker serves to end.
    /// New arrivals for the worker wait behind it meanwhile.
    /// A serial generation holds the gate to its end: none runs beside the read.
    async fn serial_path_for_peer(
        &self,
        engine: &LlmEngine,
        model_id: &str,
    ) -> Result<crate::api::gate::RequestGuard, String> {
        let _waiting = engine.wait_serially();
        loop {
            engine.until_worker_idle().await;
            // The asking instance's request waits on this read.
            let gate = acquire_gate(
                self,
                crate::api::gate::Priority::Interactive,
                model_id.to_string(),
                "/api/cluster/prefill",
            )
            .await
            .map_err(|e| format!("{e:?}"))?;
            if engine.leave_idle_worker().await {
                return Ok(gate);
            }
            // A worker that keeps the model with no request admitted is not waited for.
            if engine.in_flight() == 0 {
                return Err("the batch worker keeps the model".to_string());
            }
        }
    }

    /// What a layer of `model_id` costs on this node, measured once and kept: `(card ms, host ms,
    /// card bytes)`. A model not loaded here is measured on a sample of its first layers, as many as
    /// the cards hold and one on the host, loaded by the ladder and released, so a node that could
    /// never hold the whole model still says what its share would cost.
    pub(crate) async fn measure_model(&self, model_id: &str) -> Result<(f64, f64, u64), String> {
        let known = |s: &Self| {
            let cost = s
                .model_costs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(model_id)
                .copied();
            let bytes = s
                .model_card_bytes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(model_id)
                .copied();
            cost.zip(bytes)
                .map(|((card, host), bytes)| (card, host, bytes))
        };
        if let Some(k) = known(self) {
            return Ok(k);
        }
        let lock = self.loading_lock(model_id).await;
        let _loading = lock.lock().await;
        if let Some(k) = known(self) {
            return Ok(k);
        }
        let mut config = self.config_for_model(model_id);
        let room: u64 = crate::inference::place::room::card_rooms()
            .iter()
            .map(|c| c.available)
            .sum();
        let share = LlmEngine::with_config(config.clone())
            .sample_share(room)
            .await
            .ok_or_else(|| format!("{model_id} is not on this node"))?;
        config.layer_share = Some(share);
        let measured = LlmEngine::with_config(config).measure_share().await;
        crate::inference::place::ladder::release_pools();
        // What the measured share held goes back past the burst headroom, and is no burst.
        crate::inference::place::heap::release_unloaded();
        let inputs = measured
            .map_err(|e| format!("layers [{}, {}) of {model_id}: {e}", share.0, share.1))?;
        info!(
            "cluster measure {model_id}: layers [{}, {}) loaded, {:.3} ms a layer on cards, {:.3} ms on host, {} card bytes",
            share.0, share.1, inputs.card_ms, inputs.host_ms, inputs.card_bytes
        );
        self.model_costs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(model_id.to_string(), (inputs.card_ms, inputs.host_ms));
        self.model_card_bytes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(model_id.to_string(), inputs.card_bytes);
        Ok((inputs.card_ms, inputs.host_ms, inputs.card_bytes))
    }

    /// Measure what a layer of the loaded dense model costs on this node, publish it, and with
    /// peers that have published theirs decide from those rates and the round-trips between the
    /// nodes whether to cut the stack across them. When a cut pays, this node becomes the head and
    /// the engine that serves the model from here on is returned; otherwise, or when the pipeline
    /// cannot be formed, the model stays whole here.
    async fn split_dense_model(
        &self,
        engine: Arc<LlmEngine>,
        model_id: &str,
        config: &crate::inference::engine::llm_engine::InferenceConfig,
    ) -> Result<Arc<LlmEngine>, String> {
        let Some(cluster) = self.cluster.as_ref() else {
            return Ok(engine);
        };
        let Some(inputs) = engine.segment_inputs().await else {
            return Ok(engine);
        };
        self.model_costs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(model_id.to_string(), (inputs.card_ms, inputs.host_ms));
        self.model_card_bytes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(model_id.to_string(), inputs.card_bytes);
        let local = crate::distributed::cut_plan::NodeProfile {
            vram: inputs.card_bytes,
            layer_ms: inputs.card_ms,
            miss_ms: inputs.host_ms,
        };
        self.measure_peers(cluster, model_id).await;
        let now = crate::distributed::cluster_runtime::now_ms(self.cluster_started());
        let (nodes, rtt_pairs) = cluster.placement_inputs(model_id, now, local);
        let rtt_refs: Vec<(&str, &str, f64)> = rtt_pairs
            .iter()
            .map(|(a, b, r)| (a.as_str(), b.as_str(), *r))
            .collect();
        info!(
            "cluster auto-tune {model_id}: layer {:.3} ms on cards, {:.3} ms on host; {} node(s) measured",
            inputs.card_ms,
            inputs.host_ms,
            nodes.len()
        );
        // This node is first in the nodes: it holds the request and starts the stack.
        let cuts = engine.placement_cut_allowed().await;
        let plan_from = |first: Option<usize>| {
            crate::distributed::auto_tune::auto_dense_distribution(
                &inputs.layer_bytes,
                inputs.head_bytes,
                &nodes,
                first,
                &rtt_refs,
                |at| cuts.get(at).copied().unwrap_or(true),
            )
        };
        let plan = plan_from(Some(0));
        let Some(plan) = plan else {
            info!("cluster auto-tune {model_id}: no arrangement of the measured nodes holds the model");
            return Ok(engine);
        };
        if plan.segments.len() < 2 {
            info!("cluster auto-tune {model_id}: single node is fastest; not splitting");
            return Ok(engine);
        }
        // A plan that starts on another node and runs faster leaves the model whole here: the
        // routing sends the requests to that node.
        if let Some(elsewhere) = plan_from(None).filter(|p| p.total_ms < plan.total_ms) {
            info!(
                "cluster auto-tune {model_id}: {:.2} ms per token over {:?} against {:.2} ms from \
                 here; not splitting",
                elsewhere.total_ms, elsewhere.segments, plan.total_ms
            );
            return Ok(engine);
        }
        info!(
            "cluster auto-tune {model_id}: {:.2} ms per token over {:?}",
            plan.total_ms, plan.segments
        );
        let window = engine.context_window().await;
        let first = match self.start_tails(cluster, model_id, &plan, window).await {
            Ok(addr) => addr,
            Err(e) => {
                tracing::warn!("cluster auto-tune {model_id}: pipeline not formed ({e}); one node");
                return Ok(engine);
            }
        };
        // The whole copy gives way to this node's share, placed by the same ladder that
        // placed the whole.
        let cut = plan.segments[0].end;
        if let Err(e) = engine.unload().await {
            tracing::warn!("cluster auto-tune {model_id}: whole copy not unloaded: {e}");
        }
        drop(engine);
        let mut share = config.clone();
        share.layer_share = Some((0, cut));
        let head = Arc::new(LlmEngine::with_config(share));
        let chain = crate::distributed::cut_plan::chain_of(&plan.segments);
        match head.load_head(first, cut, &chain).await {
            Ok(()) => {
                info!(
                    "auto-tune {model_id}: pipeline formed across {} nodes, head [0,{cut}) here",
                    plan.segments.len()
                );
                Ok(head)
            }
            Err(e) => {
                tracing::warn!(
                    "cluster auto-tune {model_id}: head not formed ({e}); loading the whole model"
                );
                crate::inference::serve::pipeline_segment::release_segment(first);
                drop(head);
                let whole = Arc::new(LlmEngine::with_config(config.clone()));
                whole.load_model().await.map_err(|e| e.to_string())?;
                Ok(whole)
            }
        }
    }

    /// Ask every node after the first of `plan` to serve its layers, the last segment first so
    /// each one's downstream already listens when it is told where it is. Returns the address of
    /// the segment after the head, where the head connects. `window` is the context the head
    /// serves, which a segment must be able to hold.
    async fn start_tails(
        &self,
        cluster: &crate::distributed::cluster::Cluster,
        model_id: &str,
        plan: &crate::distributed::cut_plan::TimePlan,
        window: Option<usize>,
    ) -> Result<std::net::SocketAddr, String> {
        use std::net::ToSocketAddrs;
        let segs = &plan.segments;
        let client = reqwest::Client::new();
        let mut next_addr: Option<std::net::SocketAddr> = None;
        for seg in segs[1..].iter().rev() {
            let tail_url = cluster
                .peer_url(&seg.node)
                .ok_or_else(|| format!("no endpoint known for {}", seg.node))?;
            let resp = crate::distributed::cluster_auth::send(
                client
                    .post(format!(
                        "{}/api/pipeline/tail",
                        tail_url.trim_end_matches('/')
                    ))
                    .json(&serde_json::json!({
                        "model": model_id,
                        "from": seg.start,
                        "to": seg.end,
                        "next": next_addr.map(|a: std::net::SocketAddr| a.to_string()),
                        "context": window,
                    })),
            )
            .await
            .map_err(|e| format!("tail {}: {e}", seg.node))?;
            if !resp.status().is_success() {
                return Err(format!("tail {} refused: {}", seg.node, resp.status()));
            }
            let port = resp
                .json::<serde_json::Value>()
                .await
                .ok()
                .and_then(|v| v.get("port").and_then(|p| p.as_u64()))
                .ok_or_else(|| format!("tail {} gave no port", seg.node))?
                as u16;
            let host = reqwest::Url::parse(&tail_url)
                .ok()
                .and_then(|u| u.host_str().map(|h| h.to_string()))
                .ok_or_else(|| format!("bad tail url {tail_url}"))?;
            let addr = (host.as_str(), port)
                .to_socket_addrs()
                .map_err(|e| format!("resolve {host}:{port}: {e}"))?
                .next()
                .ok_or_else(|| format!("no address for {host}:{port}"))?;
            next_addr = Some(addr);
        }
        next_addr.ok_or_else(|| "no tail in plan".to_string())
    }

    /// Form the cross-node pipeline the auto-tune decided, with this node as the head: every later
    /// segment is asked to serve its range, the last first, each relaying to the next, then this
    /// node's model connects to the first of them. Returns a line describing what happened, whether
    /// it formed the pipeline or kept to one node.
    async fn form_pipeline_head(
        &self,
        engine: &Arc<LlmEngine>,
        cluster: &crate::distributed::cluster::Cluster,
        model_id: &str,
        plan: &crate::distributed::cut_plan::TimePlan,
    ) -> Result<String, String> {
        let segs = &plan.segments;
        if segs.len() < 2 {
            return Ok(format!(
                "auto-tune {model_id}: single node is fastest; one node"
            ));
        }
        if segs[0].node != cluster.config.node_id {
            return Ok(format!(
                "auto-tune {model_id}: this node is not the pipeline head ({}); one node",
                segs[0].node
            ));
        }
        let window = engine.context_window().await;
        let first = self.start_tails(cluster, model_id, plan, window).await?;
        let cut = segs[0].end;
        engine
            .connect_pipeline_tail(first, cut, &crate::distributed::cut_plan::chain_of(segs))
            .await
            .map_err(|e| format!("connect tail: {e}"))?;
        Ok(format!(
            "auto-tune {model_id}: pipeline formed across {} nodes, head [0,{cut}) here",
            segs.len()
        ))
    }

    fn config_for_model(&self, model_id: &str) -> InferenceConfig {
        let mut config = self.default_inference_config.clone();
        config.model_id = model_id.to_string();

        // Check if this model exists in the HuggingFace directory
        let hf_manager = crate::inference::load::huggingface_manager::HuggingFaceManager::new(
            PathBuf::from(&self.huggingface_models_dir),
        );
        if let Some(path) = hf_manager.get_model_path(model_id) {
            if path.is_file() {
                // Flat GGUF file - point models_dir directly at the file
                config.models_dir = Some(path);
            } else {
                // Cache-format directory
                config.models_dir = Some(path);
            }
        } else {
            // The Ollama directory holding the model, else the first one.
            let (name, tag) = match model_id.split_once(':') {
                Some((n, t)) => (n.to_lowercase(), t),
                None => (model_id.to_lowercase(), "latest"),
            };
            let ollama = crate::inference::load::ollama_manager::OllamaManager::new(PathBuf::from(
                &self.ollama_models_dir,
            ));
            config.models_dir = Some(
                ollama
                    .model_root(&name, tag)
                    .unwrap_or_else(|| PathBuf::from(&self.ollama_models_dir)),
            );
        }

        // Without a configured profile, the model reads and writes its own in loken's directory.
        if config.expert_profile.is_none() && config.expert_profile_save.is_none() {
            let path = crate::inference::generic_transformer::expert_profile::default_path(
                &loken_base::stores::own_dir("profiles"),
                model_id,
            )
            .to_string_lossy()
            .into_owned();
            config.expert_profile = Some(path.clone());
            config.expert_profile_save = Some(path);
        }

        config
    }

    /// The GGUF a load of the hub repository `model_id` with `config` reads, looked up in the
    /// hub caches the loader reads and in the server's Hugging Face models directory.
    /// `None` for a model of another layout.
    fn hub_gguf(&self, model_id: &str, config: &InferenceConfig) -> Option<PathBuf> {
        use crate::inference::engine::llm_engine::discover;
        let mut roots = discover::hub_roots_of(config.models_dir.as_deref());
        roots.push(discover::hub_root(PathBuf::from(
            &self.huggingface_models_dir,
        )));
        roots.dedup();
        discover::resolve_hub_gguf(model_id, &roots)
    }

    fn model_blob_size(
        &self,
        model_id: &str,
        config: &crate::inference::engine::llm_engine::InferenceConfig,
    ) -> u64 {
        if let Some(dir) = &config.models_dir {
            if dir.is_file() {
                return std::fs::metadata(dir).map(|m| m.len()).unwrap_or(0);
            }
            // A hub checkpoint: its shards.
            if let Ok(bytes) = crate::inference::engine::llm_engine::checkpoint_bytes(dir) {
                if bytes > 0 {
                    return bytes;
                }
            }
        }
        // A GGUF of a hub repository: every part of its set, the draft head beside it when the
        // engine drafts with it.
        if let Some(file) = self.hub_gguf(model_id, config) {
            let parts =
                crate::tensor::quantized::gguf_source::set_files(&file, config.recorded_drafts)
                    .unwrap_or_else(|_| vec![file.clone()]);
            let bytes: u64 = parts
                .iter()
                .filter_map(|p| std::fs::metadata(p).ok().map(|m| m.len()))
                .sum();
            if bytes > 0 {
                return bytes;
            }
        }
        let (name, tag) = match model_id.split_once(':') {
            Some((n, t)) => (n.to_string(), t.to_string()),
            None => (model_id.to_string(), "latest".to_string()),
        };
        let ollama = crate::inference::load::ollama_manager::OllamaManager::new(PathBuf::from(
            &self.ollama_models_dir,
        ));
        ollama.weights_size(&name, &tag).unwrap_or(0)
    }

    /// What loading `model_id` keeps free on each card beyond its weights, 0 when its
    /// header cannot be read.
    fn model_load_reserve(
        &self,
        model_id: &str,
        config: &crate::inference::engine::llm_engine::InferenceConfig,
    ) -> u64 {
        let path = match &config.models_dir {
            Some(dir) if dir.is_file() => Some(dir.clone()),
            _ => self.hub_gguf(model_id, config).or_else(|| {
                let (name, tag) = model_id.split_once(':').unwrap_or((model_id, "latest"));
                crate::inference::load::ollama_manager::OllamaManager::new(PathBuf::from(
                    &self.ollama_models_dir,
                ))
                .weights_blob(name, tag)
            }),
        };
        path.and_then(|p| crate::inference::engine::llm_engine::per_card_reserve(&p))
            .unwrap_or(0)
    }

    /// Start periodic stats logging
    pub fn start_stats_monitoring(&self) {
        let engines = self.engines.clone();
        let get_model_info: Arc<dyn Fn() -> (usize, u64) + Send + Sync> = Arc::new(move || {
            // Use try_read to avoid blocking, default to 0 if lock not available
            match engines.try_read() {
                Ok(engines) => {
                    let count = engines.len();
                    let size: u64 = engines
                        .iter()
                        .map(|e| e.engine.model_size_nonblocking())
                        .sum();
                    (count, size)
                }
                Err(_) => (0, 0),
            }
        });

        self.stats_monitor
            .start_periodic_logging(Duration::from_secs(10), get_model_info);
    }

    /// Create router with state
    /// Is any request actually being SERVED right now?
    ///
    /// A shutdown has to wait for work, not for sockets. `with_graceful_shutdown` waits
    /// for connections to close, and a client holding one open - an idle keep-alive, a
    /// stream nobody ended - holds it forever: the signal arrives, the drain begins, and
    /// the process never exits. Seen directly - SIGTERM logged, the heartbeat still
    /// running minutes later, and SIGKILL the only way out, which throws away the clean
    /// unload the graceful path exists to give.
    ///
    /// Both gates count: a generation holds the request gate, a render holds the media
    /// one, and either is work a stop should let finish.
    pub async fn work_in_flight(&self) -> bool {
        if self.media_gate.try_lock().is_err() {
            return true;
        }
        crate::api::gate::snapshot_of(&self.gates().await)
            .await
            .in_flight
            > 0
    }

    /// The server's gate, then the gate of each loaded language model.
    pub(crate) async fn gates(&self) -> Vec<Arc<crate::api::gate::RequestGate>> {
        let engines = self.engines.read().await;
        std::iter::once(self.request_gate.clone())
            .chain(engines.iter().map(|e| e.gate.clone()))
            .collect()
    }

    /// The requests the server runs at once: those the gates of the loaded language models
    /// admit, the server's own gate's while no model is loaded.
    pub(crate) async fn lanes(&self) -> usize {
        let engines = self.engines.read().await;
        match engines.is_empty() {
            true => self.request_gate.capacity(),
            false => engines.iter().map(|e| e.gate.capacity()).sum(),
        }
    }

    pub fn create_router(&self) -> axum::Router {
        // Capture process start the first time the router is built so
        // /health can report uptime. Lock-free after this set.
        let _ = SERVER_START.set(std::time::Instant::now());
        let guard = self.browser_guard();
        let router = axum::Router::new()
            // Root endpoints
            .route("/", axum::routing::get(ollama_root).head(ollama_head_root))
            // Ollama-compatible endpoints
            .route("/api/tags", axum::routing::get(ollama_list_models))
            // Stopping a render, by identifier rather than by hoping the connection is
            // noticed. See `inference::serve::cancel::registry` for why the transport is not a
            // dependable signal.
            // What a render will be, and what it will cost, BEFORE it starts.
            // (video planner route folded into the video group below)
            .route("/v1/renders", axum::routing::get(list_renders))
            .route(
                "/v1/renders/{id}/cancel",
                axum::routing::post(cancel_render),
            )
            .route("/api/pull", axum::routing::post(ollama_pull_model))
            .route("/api/delete", axum::routing::delete(ollama_delete_model))
            .route("/api/show", axum::routing::post(ollama_show_model))
            .route("/api/chat", axum::routing::post(ollama_chat))
            .route("/api/generate", axum::routing::post(ollama_generate))
            // (voice route folded into the audio group below)
            // .route("/api/unload", axum::routing::post(ollama_unload_model))
            .route("/api/ps", axum::routing::get(ollama_ps))
            .route("/api/inflight", axum::routing::get(inflight_status))
            .route(
                "/api/pipeline/tail",
                axum::routing::post(pipeline_tail_start),
            )
            .route("/api/cluster/measure", axum::routing::post(cluster_measure))
            .route("/api/cluster/prefill", axum::routing::post(cluster_prefill))
            .route("/api/draft/attach", axum::routing::post(draft_attach))
            .route("/api/draft/detach", axum::routing::post(draft_detach))
            .route("/api/draft/status", axum::routing::get(draft_status))
            .route("/api/copy", axum::routing::post(ollama_copy_model))
            .route("/api/embed", axum::routing::post(ollama_embed_routed))
            .route(
                "/api/embeddings",
                axum::routing::post(ollama_embeddings_legacy_routed),
            )
            // OpenAI-shaped embeddings - same engine plumbing as
            // /api/embed, response reshaped to the `{object:"list",
            // data:[{embedding,index,object:"embedding"}],usage:{...}}`
            // envelope SDKs expect.
            .route("/v1/embeddings", axum::routing::post(openai_embeddings))
            .route("/v1/rerank", axum::routing::post(openai_rerank))
            .route("/rerank", axum::routing::post(openai_rerank))
            .route(
                "/v2/rerank",
                axum::routing::post(openai::pooling::cohere_rerank),
            )
            .route(
                "/v2/embed",
                axum::routing::post(openai::pooling::cohere_embed),
            )
            .route("/score", axum::routing::post(openai::pooling::score))
            .route(
                "/v1/forecast",
                axum::routing::post(openai::forecast::forecast),
            )
            .route("/v1/score", axum::routing::post(openai::pooling::score))
            .route("/classify", axum::routing::post(openai::pooling::classify))
            .route(
                "/v1/classify",
                axum::routing::post(openai::pooling::classify),
            )
            .route("/api/decide", axum::routing::post(decide::decide))
            .route("/api/create", axum::routing::post(ollama_create_model))
            .route(
                "/api/calibrate",
                axum::routing::post(convert::calibrate_model),
            )
            .route("/api/convert", axum::routing::post(convert::convert_model))
            .route("/api/push", axum::routing::post(ollama_push_model))
            .route(
                "/api/blobs/{digest}",
                axum::routing::head(ollama_head_blob)
                    .post(ollama_create_blob)
                    .layer(upload_body_limit()),
            )
            // Custom endpoints
            .route("/api/models/loaded", axum::routing::get(list_loaded_models))
            .route("/api/models/validate", axum::routing::post(validate_model))
            .route("/api/models/plan", axum::routing::post(plan::plan_model))
            .route("/api/models/repair", axum::routing::post(repair_model))
            .route("/api/swap", axum::routing::post(swap_model_handler))
            .route("/api/layers/swap", axum::routing::post(swap_layers_handler))
            // OpenAI-compatible endpoints (for compatibility)
            .route("/api/models", axum::routing::get(list_models))
            // OpenAI-compatible model index. Lists locally available
            // LLM checkpoints plus the multimodal models the server
            // can spin up (whisper ASR, parler-tts, flux/z-image).
            .route("/v1/models", axum::routing::get(list_models_by_dialect))
            // OpenAI's "retrieve model" - single-entry lookup by id.
            // SDKs call this to confirm a model is available before
            // sending a generation.
            .route(
                "/v1/models/{*model_id}",
                axum::routing::get(openai_retrieve_model).delete(openai_delete_model),
            )
            .route(
                "/api/chat/completions",
                axum::routing::post(chat_completion),
            )
            .route("/v1/chat/completions", axum::routing::post(chat_completion))
            .route(
                "/v1/chat/completions/batch",
                axum::routing::post(openai::vllm::chat_batch),
            )
            .route("/v1/responses", axum::routing::post(openai_responses))
            .route(
                "/v1/files",
                axum::routing::post(files_upload)
                    .get(files_list)
                    .layer(upload_body_limit()),
            )
            .route(
                "/v1/files/{id}",
                axum::routing::get(files_get).delete(files_delete),
            )
            .route("/v1/files/{id}/content", axum::routing::get(files_content))
            .route(
                "/v1/batches",
                axum::routing::post(batches_create).get(batches_list),
            )
            .route("/v1/batches/{id}", axum::routing::get(batches_get))
            .route(
                "/v1/batches/{id}/cancel",
                axum::routing::post(batches_cancel),
            )
            .route("/v1/moderations", axum::routing::post(moderations))
            .route(
                "/v1/responses/{id}",
                axum::routing::get(openai_get_response).delete(openai_delete_response),
            )
            // Anthropic Messages API shim - lets Claude Code and other
            // Anthropic-protocol clients use loken natively. Same
            // engine + tool-calling plumbing as the OpenAI path, request/
            // response translated to/from Anthropic content blocks.
            .route("/v1/messages", axum::routing::post(anthropic_messages))
            .route(
                "/v1/messages/count_tokens",
                axum::routing::post(anthropic_count_tokens),
            )
            .route(
                "/v1/messages/batches",
                axum::routing::post(anthropic_batches_create).get(anthropic_batches_list),
            )
            .route(
                "/v1/messages/batches/{id}",
                axum::routing::get(anthropic_batches_get),
            )
            .route(
                "/v1/messages/batches/{id}/cancel",
                axum::routing::post(anthropic_batches_cancel),
            )
            .route(
                "/v1/messages/batches/{id}/results",
                axum::routing::get(anthropic_batches_results),
            )
            // Legacy text-completion endpoint (OpenAI 0.27-era). Many
            // older SDKs (LangChain default, llamaindex) still call it.
            // Internally just a thin shim: prompt passes through raw
            // (no chat-template wrapping), response is reshaped to the
            // `text_completion` object form with `choices[*].text`
            // instead of `choices[*].message.content`.
            .route("/v1/completions", axum::routing::post(text_completions))
            // vLLM's own routes, beside its OpenAI ones: the tokenizer, the health and version
            // probes, the load, the prefix cache reset, pooling and SageMaker's invocations.
            .route("/tokenize", axum::routing::post(openai::vllm::tokenize))
            .route("/detokenize", axum::routing::post(openai::vllm::detokenize))
            .route(
                "/ping",
                axum::routing::get(openai::vllm::ping).post(openai::vllm::ping),
            )
            .route("/version", axum::routing::get(openai::vllm::version))
            .route("/load", axum::routing::get(openai::vllm::load))
            .route(
                "/reset_prefix_cache",
                axum::routing::post(openai::vllm::reset_prefix_cache),
            )
            .route("/pooling", axum::routing::post(openai::vllm::pooling))
            .route(
                "/v1/multi-vector",
                axum::routing::post(openai::vllm::multi_vector),
            )
            .route(
                "/invocations",
                axum::routing::post(openai::vllm::invocations),
            )
            // (Removed: /v1/images/cache/{filename}. Generated images no
            // longer touch the filesystem - privacy fix. Callers using
            // response_format=url now get the same b64_json payload as
            // response_format=b64_json; the OpenAI SDK accepts both.)
            .route("/health", axum::routing::get(health_check))
            .route("/api/version", axum::routing::get(ollama_version))
            // Distributed inference endpoints
            .route("/api/distributed/devices", axum::routing::get(list_devices))
            .route("/api/cluster/state", axum::routing::get(cluster_state))
            .route("/api/cluster/prefix", axum::routing::post(cluster_prefix))
            .route("/api/cluster/reach", axum::routing::post(cluster_reach))
            .route("/api/cluster/peers", axum::routing::get(cluster_peers))
            .route(
                crate::distributed::model_copy::MANIFEST_ROUTE,
                axum::routing::post(cluster_manifest),
            )
            .route(
                &format!("{}/{{digest}}", crate::distributed::model_copy::BLOB_ROUTE),
                axum::routing::get(cluster_blob),
            )
            .route(
                "/api/distributed/stats",
                axum::routing::get(distributed_stats),
            )
            .route(
                "/api/distributed/recommend",
                axum::routing::get(recommended_model),
            )
            .route(
                "/api/layer_perf",
                axum::routing::get(layer_performance_endpoint),
            )
            .route(
                "/api/stage_perf",
                axum::routing::get(stage_performance_endpoint),
            )
            // Multi-device endpoints
            .route(
                "/api/multi-device/status",
                axum::routing::get(get_multi_device_status),
            )
            // Fallback 404 handler with logging
            .fallback(handle_404);

        // The scrape endpoint, when the feature asks for it. Folded in as a rebinding for the
        // same reason as the media families below: a chained builder cannot carry a cfg on one
        // link, and a build without it answers 404 rather than existing and refusing.
        #[cfg(feature = "metrics")]
        let router = router.route("/metrics", axum::routing::get(metrics::metrics));

        // Audio routes. A chained builder cannot carry a cfg on one link,
        // so the family folds in as a rebinding: absent from a build without it,
        // and the endpoint then answers 404 rather than existing and failing.
        #[cfg(feature = "audio")]
        let router = router
            .route("/voice", axum::routing::post(voice_handler))
            // Unified multimodal conversation: auto-routes a turn to chat / vision /
            // image-gen / TTS and returns the assistant turn to append (Stage A).
            .route("/conversation", axum::routing::post(conversation_handler))
            // OpenAI-compatible whisper ASR. Multipart form: `file` (WAV
            // bytes, 16 kHz mono required), `model` (defaults to
            // openai/whisper-small), `language`, `temperature`.
            .route(
                "/v1/audio/transcriptions",
                axum::routing::post(audio_transcriptions).layer(upload_body_limit()),
            )
            .route(
                "/v1/audio/translations",
                axum::routing::post(audio_translations).layer(upload_body_limit()),
            )
            // OpenAI-compatible TTS. JSON body: { "model": "...",
            //   "input": "text to speak", "voice": "alloy|echo|...",
            //   "response_format": "wav"|"pcm", "speed": 1.0 }
            // Returns mono audio bytes at the loaded checkpoint's native
            // rate (mini-v1: 44.1 kHz, large-v1: 24 kHz).
            .route("/v1/audio/speech", axum::routing::post(audio_speech))
            // Music source separation (Mel-Band RoFormer). Multipart: `file` = the
            // mix in any supported container, `stems` = vocals|instrumental|both.
            // Returns base64 WAVs at 44.1 kHz stereo; the two stems sum back to the
            // input exactly, because the accompaniment IS the mix minus the vocal.
            .route(
                "/v1/audio/separate",
                axum::routing::post(separate::audio_separate).layer(upload_body_limit()),
            )
            // List the supported TTS voice presets and the description
            // each one maps to. Helps clients discover voices without
            // reading source.
            // A POST creates a custom voice from a description or from a clip.
            .route(
                "/v1/audio/voices",
                axum::routing::get(audio_voices)
                    .post(audio_voices_create)
                    .layer(upload_body_limit()),
            )
            .route(
                "/v1/audio/voices/{id}",
                axum::routing::get(audio_voice_get).delete(audio_voice_delete),
            )
            // Consent recordings a voice from a clip rests on.
            .route(
                "/v1/audio/voice_consents",
                axum::routing::get(audio_consent_list)
                    .post(audio_consent_create)
                    .layer(upload_body_limit()),
            )
            .route(
                "/v1/audio/voice_consents/{id}",
                axum::routing::get(audio_consent_get)
                    .post(audio_consent_update)
                    .delete(audio_consent_delete),
            )
            // Generative audio (text->sound). JSON body:
            //   { "model": "ezaudio", "prompt": "...", "seconds": 5,
            //     "steps": 50, "cfg": 3.0, "seed": 0 }
            // Returns data[0].b64_json = WAV base64. `ezaudio` -> text->SFX
            // (OpenSound EzAudio, MIT). Closes the CLI-only gap for media gen.
            .route(
                "/v1/audio/generations",
                axum::routing::post(audio_generations),
            );

        // Image routes. A chained builder cannot carry a cfg on one link,
        // so the family folds in as a rebinding: absent from a build without it,
        // and the endpoint then answers 404 rather than existing and failing.
        #[cfg(feature = "image")]
        let router = router
            // OpenAI-compatible image generation. JSON body:
            //   { "model": "...", "prompt": "...", "n": 1,
            //     "size": "1024x1024", "response_format": "b64_json" }
            // Default model resolves to Flux schnell GGUF (Z-Image when the
            // requested name contains "z-image").
            .route("/v1/loras", axum::routing::get(list_loras))
            .route(
                "/v1/images/generations",
                axum::routing::post(images_generations),
            )
            // OpenAI-compatible image edit (img2img). Multipart form:
            //   `image` (PNG/JPEG bytes), `prompt`, `model`, `n`, `size`,
            //   `response_format`, plus extension fields `strength`/`seed`.
            .route(
                "/v1/images/edits",
                axum::routing::post(images_edits).layer(upload_body_limit()),
            )
            // OpenAI-compatible image variations. Multipart form:
            //   `image` (PNG/JPEG), optional `model`, `n`, `size`,
            //   `response_format`, plus extension fields `strength`/`seed`.
            // Internally a no-prompt img2img run.
            .route(
                "/v1/images/variations",
                axum::routing::post(images_variations).layer(upload_body_limit()),
            );

        // Video routes. A chained builder cannot carry a cfg on one link,
        // so the family folds in as a rebinding: absent from a build without it,
        // and the endpoint then answers 404 rather than existing and failing.
        #[cfg(feature = "video")]
        let router = router
            .route("/api/video/plan", axum::routing::post(plan_video))
            // Generative video (text->video, Wan) returned as an animated GIF. JSON body:
            //   { "model": "wan", "prompt": "...", "frames": 17, "size": "256x256",
            //     "steps": 20, "cfg": 6.0, "seed": 0 }. Heavy (minutes/clip).
            .route(
                "/v1/video/generations",
                axum::routing::post(video_generations),
            );

        // A layer wraps only the routes added before it.
        // The layers therefore come after the last route, the media families included.
        let router = router
            // Defense-in-depth: convert ANY handler panic into a clean 500 instead
            // of dropping the connection (client sees a reset, no response). Innermost
            // layer so it wraps the handlers directly; the outer layers then format
            // the 500 normally, so a single malformed request costs its own caller a
            // 500 and no one else anything.
            //
            // This layer catches by UNWINDING, so it is worth exactly nothing if the
            // profile aborts on panic - which the release profile did, for months,
            // while this comment claimed the opposite. The gate below keeps the two
            // in agreement.
            .layer(CatchPanicLayer::new())
            // An error on an Ollama route in Ollama's envelope, whichever handler or
            // extractor raised it.
            .layer(axum::middleware::from_fn(dialect_error_envelope))
            // Work an engine runs between requests waits while a handler runs.
            .layer(axum::middleware::from_fn(count_arrival))
            // Global request timeout. It bounds every non-streaming handler and the
            // time-to-first-byte of streaming ones - streaming BODIES are produced after
            // the response is returned, so a long SSE generation is not cut off by it.
            //
            // This exists to release a WEDGED connection, not to decide how long
            // legitimate work may take, and at 600 s it was doing the second: a video is
            // minutes of denoise and a long one is many segments of it, so the ceiling sat
            // below the honest cost of what was being asked for. Set far above any real
            // render; a request still hanging after this has stopped being a render.
            .layer(tower_http::timeout::TimeoutLayer::with_status_code(
                axum::http::StatusCode::REQUEST_TIMEOUT,
                std::time::Duration::from_secs(6 * 3600),
            ))
            // Every other route reads a JSON body into memory before it answers, so the
            // ceiling is what a request carrying several base64 images or a clip's
            // conditioning frame needs. Weights, file uploads and multipart media take
            // `upload_body_limit` on their own routes.
            .layer(axum::extract::DefaultBodyLimit::max(JSON_BODY_LIMIT))
            // AUTHENTICATION. Applied to everything the router serves except the
            // health endpoints, which a load balancer has to reach unauthenticated.
            // Off unless the config turns it on, so an existing local install is
            // untouched; on, it is the difference between "anyone who can route a
            // packet here can delete my models" and not.
            .layer(axum::middleware::from_fn_with_state(
                self.auth.clone(),
                require_api_key,
            ))
            // Without a key, only a loopback page and this server's own host names pass.
            .layer(axum::middleware::from_fn_with_state(
                guard.clone(),
                guard_browser,
            ))
            // CORS. Wide open ONLY while the API is unauthenticated, where it protects
            // nothing anyway - the browser is not the attacker's only option and
            // same-origin would not stop a script that can simply use fetch from a
            // server. Once auth is on the API is CREDENTIALED, and a wildcard origin
            // there invites any page the user visits to spend their key, so origins
            // must be named.
            .layer(
                CorsLayer::new()
                    .allow_origin(cors_origin(&self.auth, &guard))
                    .allow_methods(Any)
                    .allow_headers(Any)
                    // Without explicit expose_headers, browsers can't
                    // read response headers like `x-request-id` or
                    // `server-timing` from JS - only the safelisted
                    // CORS-default ones. We expose everything since the
                    // server has no auth and no sensitive header data.
                    .expose_headers(Any)
                    // Cache preflight for 1 hour. Browsers re-send
                    // OPTIONS on every request without this, which
                    // doubles the request count from JS clients. 1h
                    // is the Chromium ceiling - Firefox caps at 24h
                    // but ignores larger values gracefully.
                    .max_age(std::time::Duration::from_secs(3600)),
            )
            // Gzip / brotli / zstd response compression when the
            // client supports it (Accept-Encoding header). High-value
            // for /v1/models (3KB+ JSON), /v1/embeddings (4KB+ b64
            // string), large chat responses, and SRT/VTT subtitle
            // dumps. Streaming SSE responses are skipped automatically
            // (CompressionLayer detects text/event-stream).
            .layer(CompressionLayer::new())
            // Mint an `x-request-id` per request and propagate it to
            // the response. OpenAI returns `X-Request-Id: req_xyz`;
            // SDKs surface it for retry / log correlation. If the
            // client supplied one, SetRequestId leaves it intact.
            //
            // Tower layers compose inside-out: the LAST `.layer()` is
            // the innermost wrapper. To get Set-then-Propagate on the
            // request side, declare them in *reverse* - Propagate
            // outer, Set inner - so on request flow Set runs first
            // (mints the ID), then Propagate snapshots it for the
            // response.
            .layer(axum::middleware::from_fn(
                crate::api::request_id::scope_request_id,
            ))
            .layer(axum::middleware::from_fn(mirror_request_id))
            .layer(PropagateRequestIdLayer::x_request_id())
            .layer(SetRequestIdLayer::x_request_id(MakeRequestUuid))
            .layer(TraceLayer::new_for_http());
        // Peer calls are checked on every route, so the guard comes after the last one.
        let router = crate::distributed::cluster_auth::guard(
            router,
            crate::distributed::cluster_auth::current(),
            UPLOAD_BODY_LIMIT,
        );
        // The state binds LAST: every family group above is added to a Router that still
        // carries it, and binding turns the type into the one the caller expects.
        router.with_state(self.clone())
    }
}

/// Whether a HuggingFace model's files carry a vision tower: a `mmproj*.gguf` beside its
/// GGUF file, or a `vision_config` in its checkpoint directory's `config.json`.
fn files_carry_vision(path: &std::path::Path) -> bool {
    if path.is_dir() {
        return crate::inference::model::pixtral::checkpoint_has_tower(path)
            || std::fs::read_to_string(path.join("config.json"))
                .ok()
                .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
                .is_some_and(|c| c.get("vision_config").is_some());
    }
    let Some(dir) = path.parent() else {
        return false;
    };
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .any(|p| {
            let name = p
                .file_name()
                .map(|n| n.to_string_lossy().to_lowercase())
                .unwrap_or_default();
            p != path && name.starts_with("mmproj") && name.ends_with(".gguf")
        })
}

/// Whether a HuggingFace model's files carry a speech tower: a `mmproj*.gguf` beside its
/// GGUF file whose header declares an audio encoder, or a checkpoint directory whose
/// configuration declares an `audio_config`.
#[cfg(feature = "audio")]
fn files_carry_audio(path: &std::path::Path) -> bool {
    use crate::inference::model::audio_in::{checkpoint_has_tower, mmproj_has_tower};
    // The mmproj files of `dir` and of the directories below it: a repository keeps each
    // quantisation in a directory of its own.
    fn projector_with_tower(
        dir: &std::path::Path,
        skip: Option<&std::path::Path>,
        depth: usize,
    ) -> bool {
        std::fs::read_dir(dir)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .any(|p| {
                if p.is_dir() {
                    return depth > 0 && projector_with_tower(&p, skip, depth - 1);
                }
                let name = p
                    .file_name()
                    .map(|n| n.to_string_lossy().to_lowercase())
                    .unwrap_or_default();
                Some(p.as_path()) != skip
                    && name.starts_with("mmproj")
                    && name.ends_with(".gguf")
                    && mmproj_has_tower(&p)
            })
    }
    if path.is_dir() {
        return checkpoint_has_tower(path) || projector_with_tower(path, None, 2);
    }
    path.parent()
        .is_some_and(|dir| projector_with_tower(dir, Some(path), 0))
}

#[cfg(not(feature = "audio"))]
fn files_carry_audio(_path: &std::path::Path) -> bool {
    false
}

/// Why `model_name` cannot serve a chat or generation request, when its files say it is
/// part of another pipeline: a text or image encoder, an autoencoder, or a repository that
/// holds no weights at all. Routing one of these to the text decoder has nothing to load.
///
/// Speech and transcription checkpoints are not refused here: the chat routes send them to
/// their own handlers.
impl APIServer {
    /// Whether `model_name` is loaded in a language engine, which only a text model reaches.
    pub(crate) async fn serves_text(&self, model_name: &str) -> bool {
        self.get_engine(model_name).await.is_ok()
    }
}

pub(crate) fn non_chat_pipeline_component(hf_models_dir: &str, model_name: &str) -> Option<String> {
    use crate::inference::media_facts::{MediaKind, SpeechModel, TranscriptionModel};
    let kind = media_facts(hf_models_dir, model_name).map(|f| f.kind);
    if let Some(
        MediaKind::Speech(SpeechModel::Unserved)
        | MediaKind::Transcription(TranscriptionModel::Converted),
    ) = kind
    {
        return Some("its files declare a speech model this build runs no engine for.".to_string());
    }
    if kind == Some(MediaKind::Forecast) {
        return Some(
            "its files declare a time series forecaster, not a model that generates text. \
             Send its series to POST /v1/forecast."
                .to_string(),
        );
    }
    if kind == Some(MediaKind::Component) {
        return Some(
            "its files declare a component of another pipeline - an encoder or an \
             autoencoder that pipeline loads - not a model that generates text. Select the \
             pipeline that uses it instead."
                .to_string(),
        );
    }
    if holds_no_weights(hf_models_dir, model_name) {
        return Some(
            "this repository holds no weights, only a tokenizer or a configuration. It can't \
             serve requests on its own."
                .to_string(),
        );
    }
    None
}

// ============================================================================
// Error Types
// ============================================================================

/// Acquires the request gate: the request waits for its turn as long as its client stays.
/// `Err(ApiError::Busy)` (-> 503) only when the gate lost the request's place.
async fn acquire_gate(
    state: &APIServer,
    priority: crate::api::gate::Priority,
    model: String,
    endpoint: &'static str,
) -> Result<crate::api::gate::RequestGuard, ApiError> {
    // A loaded language model admits its requests on its own gate.
    // What has no model entry takes the server's gate.
    let own = {
        let engines = state.engines.read().await;
        engines
            .iter()
            .find(|e| e.model_id == model)
            .map(|e| (e.gate.clone(), e.copies()))
    };
    let (gate, copies) = own.unwrap_or_else(|| (state.request_gate.clone(), Vec::new()));
    match gate
        .acquire_with_info_timeout(priority, model, endpoint, None)
        .await
    {
        Some(guard) => Ok(guard),
        None => Err(ApiError::Busy(
            format!("the request lost its place in the queue ({endpoint}); retry later"),
            retry_after(
                model_manager::expected_end_of(&copies),
                gate.retry_after_secs().await,
            ),
        )),
    }
}

/// The `Retry-After` of a request refused at its gate: the seconds until the model's running
/// requests are expected to end, and at least what the gate measured, when the end is known.
/// The gate's figure otherwise.
fn retry_after(expected_end: Option<f64>, gate: Option<u64>) -> Option<u64> {
    match expected_end.filter(|s| s.is_finite() && *s > 0.0) {
        Some(end) => Some((end.ceil() as u64).max(gate.unwrap_or(1))),
        None => gate,
    }
}

/// API error types
#[derive(thiserror::Error, Debug)]
pub enum ApiError {
    #[error("Validation error: {0}")]
    Validation(String),
    #[error("Internal error: {0}")]
    Internal(String),
    #[error("Not found: {0}")]
    NotFound(String),
    #[error("Server busy: {0}")]
    /// The server cannot take the request now. The seconds after which it can, when known,
    /// go out as `Retry-After`.
    Busy(String, Option<u64>),
}

/// Fallback 404 handler with logging
/// The discoverability list surfaced inside 404 error envelopes. Kept
/// as a pure helper so a unit test can assert against the same source
/// of truth without spinning up axum.
fn available_endpoints_list() -> serde_json::Value {
    serde_json::json!([
        // Ollama-style
        "GET /api/tags",
        "POST /api/pull",
        "DELETE /api/delete",
        "POST /api/show",
        "POST /api/chat",
        "POST /api/generate",
        "GET /api/ps",
        "POST /api/copy",
        "POST /api/embed",
        "POST /api/embeddings",
        "POST /api/create",
        "POST /api/push",
        "HEAD,POST /api/blobs/{digest}",
        "GET /api/models",
        "GET /api/models/loaded",
        "POST /api/models/validate",
        "POST /api/models/plan",
        "POST /api/models/repair",
        "POST /api/swap",
        "POST /api/layers/swap",
        "POST /api/chat/completions",
        "GET /api/inflight",
        "GET /api/layer_perf",
        "POST /api/draft/attach",
        "POST /api/draft/detach",
        "GET /api/draft/status",
        // Distributed / multi-device
        "GET /api/distributed/devices",
        "GET /api/distributed/stats",
        "GET /api/distributed/recommend",
        "GET /api/multi-device/status",
        // OpenAI-style
        "GET /v1/models",
        "GET /v1/models/{model_id}",
        "POST /v1/chat/completions",
        "POST /v1/completions",
        "POST /v1/embeddings",
        "POST /v1/forecast",
        "POST /v1/audio/transcriptions",
        "POST /v1/audio/translations",
        "POST /v1/audio/speech",
        "GET /v1/audio/voices",
        "POST /v1/images/generations",
        "POST /v1/images/edits",
        "POST /v1/images/variations",
        // Misc
        "GET /health",
        "GET /api/version"
    ])
}

async fn handle_404(uri: axum::http::Uri) -> impl IntoResponse {
    warn!("⚠️  404 Not Found: {} - endpoint does not exist", uri);
    if uri.path().starts_with("/v1/messages") {
        return (
            StatusCode::NOT_FOUND,
            Json(crate::api::anthropic::AnthropicError::new(
                "not_found_error",
                format!("Endpoint not found: {uri}"),
            )),
        );
    }

    let mut body = openai_error_body(StatusCode::NOT_FOUND, format!("Endpoint not found: {uri}"));
    // Augment the OpenAI error envelope with a discoverability hint
    // listing both the Ollama-shaped /api/* surface and the OpenAI-
    // shaped /v1/* surface this server exposes.
    if let Some(err) = body.get_mut("error").and_then(|v| v.as_object_mut()) {
        err.insert(
            "available_endpoints".to_string(),
            available_endpoints_list(),
        );
    }

    (StatusCode::NOT_FOUND, Json(body))
}

/// Drop-in replacement for `axum::Json` that rewrites deserialize
/// rejections into the OpenAI error envelope. The default `Json<T>`
/// extractor responds with 422 + a plain-text body - SDKs that match
/// on `error.message` can't see the failure.
pub struct OpenAIJson<T>(pub T);

impl<S, T> FromRequest<S> for OpenAIJson<T>
where
    S: Send + Sync,
    T: serde::de::DeserializeOwned,
{
    type Rejection = ApiError;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        lenient_json(req, state)
            .await
            .map(Self)
            .map_err(ApiError::Validation)
    }
}

/// The body as JSON whatever `Content-Type` says: a `curl -d` sends a form type, and
/// the servers these surfaces stand in for read the body all the same.
pub(crate) async fn lenient_json<S: Send + Sync, T: serde::de::DeserializeOwned>(
    req: Request,
    state: &S,
) -> Result<T, String> {
    let bytes = axum::body::Bytes::from_request(req, state)
        .await
        .map_err(|e| e.body_text())?;
    serde_json::from_slice(&bytes).map_err(|e| format!("invalid JSON body: {e}"))
}

/// `axum::Json` for the Messages API: any content type, and a rejection in the Anthropic
/// error envelope with status 400.
pub struct AnthropicJson<T>(pub T);

impl<S, T> FromRequest<S> for AnthropicJson<T>
where
    S: Send + Sync,
    T: serde::de::DeserializeOwned,
{
    type Rejection = Response;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        lenient_json(req, state).await.map(Self).map_err(|msg| {
            anthropic_api::anthropic_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                msg,
            )
        })
    }
}

/// `axum::Json` for the Ollama surface: any content type, and a rejection in Ollama's
/// `{"error": ...}` shape with status 400.
pub struct OllamaJson<T>(pub T);

impl<S, T> FromRequest<S> for OllamaJson<T>
where
    S: Send + Sync,
    T: serde::de::DeserializeOwned,
{
    type Rejection = Response;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        lenient_json(req, state).await.map(Self).map_err(|msg| {
            tracing::warn!("answered 400: {msg}");
            (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({"error": msg})),
            )
                .into_response()
        })
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let mut retry_after = None;
        let (status, error_message) = match self {
            ApiError::Validation(msg) => (StatusCode::BAD_REQUEST, msg),
            ApiError::Internal(msg) => (StatusCode::INTERNAL_SERVER_ERROR, msg),
            ApiError::NotFound(msg) => (StatusCode::NOT_FOUND, msg),
            ApiError::Busy(msg, wait) => {
                retry_after = wait;
                (StatusCode::SERVICE_UNAVAILABLE, msg)
            }
        };
        // Every refusal and failure is in the server's log with its reason, not only in the
        // body the client may discard.
        tracing::warn!("answered {}: {error_message}", status.as_u16());

        // Use the OpenAI error envelope shape so SDKs that match on
        // `error.message` / `error.type` (most of them) can parse our
        // failures consistently with their primary backend's.
        let body = Json(openai_error_body(status, error_message));

        with_retry_after((status, body).into_response(), retry_after)
    }
}

/// `response` with the `Retry-After` header set to `seconds`, when there are some.
pub(crate) fn with_retry_after(mut response: Response, seconds: Option<u64>) -> Response {
    if let Some(value) =
        seconds.and_then(|s| axum::http::HeaderValue::from_str(&s.to_string()).ok())
    {
        response
            .headers_mut()
            .insert(axum::http::header::RETRY_AFTER, value);
    }
    response
}

/// Validation helper. Strips the validator crate's verbose serialized
/// `{value, min, max}` JSON form and surfaces a human-readable
/// `"<field> must be in <range>"` instead, so clients see a useful
/// `error.message` rather than the raw debug repr.
pub fn validate_request<T: validator::Validate>(request: &T) -> Result<(), ApiError> {
    request
        .validate()
        .map_err(|e| ApiError::Validation(humanize_validation_error(&e)))
}

fn humanize_validation_error(errs: &validator::ValidationErrors) -> String {
    let mut parts: Vec<String> = Vec::new();
    collect_humanized(errs, "", &mut parts);
    if parts.is_empty() {
        "request validation failed".to_string()
    } else {
        parts.join("; ")
    }
}

/// Walks the validator's `ValidationErrors` tree, including nested
/// struct + list (`#[validate(nested)]`) errors, producing one
/// human-readable message per failure. `prefix` carries the
/// dotted path to the current scope (e.g. `messages[0].role`).
fn collect_humanized(errs: &validator::ValidationErrors, prefix: &str, parts: &mut Vec<String>) {
    use validator::ValidationErrorsKind;
    for (field, kind) in errs.errors() {
        let path = if prefix.is_empty() {
            field.to_string()
        } else {
            format!("{prefix}.{field}")
        };
        match kind {
            ValidationErrorsKind::Field(field_errs) => {
                for err in field_errs {
                    parts.push(humanize_one(&path, err));
                }
            }
            ValidationErrorsKind::Struct(nested) => {
                collect_humanized(nested, &path, parts);
            }
            ValidationErrorsKind::List(map) => {
                for (idx, nested) in map.iter() {
                    let indexed = format!("{path}[{idx}]");
                    collect_humanized(nested, &indexed, parts);
                }
            }
        }
    }
}

/// Map one validator error onto a human-readable string. Pulled out
/// of the walker so both flat and nested errors share the same
/// formatting logic.
fn humanize_one(field: &str, err: &validator::ValidationError) -> String {
    let code = err.code.as_ref();
    match code {
        "range" => {
            let min = err.params.get("min").map(std::string::ToString::to_string);
            let max = err.params.get("max").map(std::string::ToString::to_string);
            let val = err
                .params
                .get("value")
                .map(std::string::ToString::to_string);
            match (min, max, val) {
                (Some(lo), Some(hi), Some(v)) => {
                    format!("{field} must be in [{lo}, {hi}]; got {v}")
                }
                (Some(lo), None, Some(v)) => format!("{field} must be >= {lo}; got {v}"),
                (None, Some(hi), Some(v)) => format!("{field} must be <= {hi}; got {v}"),
                _ => format!("{field} out of range"),
            }
        }
        "length" => {
            let min = err.params.get("min").map(std::string::ToString::to_string);
            let max = err.params.get("max").map(std::string::ToString::to_string);
            let val = err
                .params
                .get("value")
                .and_then(|v| {
                    v.as_str()
                        .map(|s| s.chars().count())
                        .or_else(|| v.as_array().map(std::vec::Vec::len))
                })
                .map(|n| n.to_string());
            match (min.as_deref(), max.as_deref(), val.as_deref()) {
                (Some("1"), None, Some("0")) => format!("{field} must not be empty"),
                (Some(lo), Some(hi), Some(v)) => {
                    format!("{field} length must be in [{lo}, {hi}]; got {v}")
                }
                (Some(lo), None, Some(v)) => format!("{field} length must be >= {lo}; got {v}"),
                (None, Some(hi), Some(v)) => format!("{field} length must be <= {hi}; got {v}"),
                _ => format!("{field} length out of range"),
            }
        }
        other => format!("{field}: {other}"),
    }
}

#[cfg(test)]
mod panic_isolation_gate {
    /// The router's panic net only works if panics UNWIND.
    ///
    /// `panic = "abort"` in the release profile made `CatchPanicLayer` dead code: abort
    /// terminates the process without unwinding, so a panic in any handler - one bad
    /// index, one `unwrap` on a malformed request - killed the server and every other
    /// client's in-flight generation with it. Nothing pointed at it, because the layer
    /// was right there in the router and the comment beside it said it was covered.
    ///
    /// Read the config rather than test the behaviour: a test cannot observe its own
    /// profile's panic strategy, and the setting is the thing that regresses.
    #[test]
    fn the_release_profile_must_unwind_so_a_panic_stays_in_its_request() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .ancestors()
            .find(|p| p.join(".cargo/config.toml").exists())
            .expect("the workspace .cargo/config.toml must be findable from the crate");
        let cfg = std::fs::read_to_string(root.join(".cargo/config.toml")).unwrap();
        // Only look inside the release profile: a `panic` setting elsewhere is not this.
        let release = cfg
            .split("[profile.")
            .find(|s| s.starts_with("release]"))
            .expect("a [profile.release] section");
        let offending = release
            .lines()
            .map(|l| l.split('#').next().unwrap_or("").trim())
            .find(|l| l.starts_with("panic") && l.contains("abort"));
        assert!(
            offending.is_none(),
            "the release profile sets `{}`, which disables the router's CatchPanicLayer \
             entirely - one panicking request would take the whole server down",
            offending.unwrap_or_default()
        );
    }
}

#[cfg(test)]
mod cluster_dropout_tests;
#[cfg(test)]
mod handover_route_tests;
#[cfg(all(test, feature = "gpu"))]
mod level_tests;
#[cfg(test)]
mod logprob_route_tests;
#[cfg(test)]
mod multi_model_tests;
#[cfg(test)]
mod multi_vector_route_tests;
#[cfg(test)]
mod pooling_route_tests;
#[cfg(test)]
mod request_figures_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod thinking_route_tests;

/// Renders in flight, by identifier.
async fn list_renders() -> impl IntoResponse {
    let ids = crate::inference::serve::cancel::registry::in_flight();
    Json(serde_json::json!({ "renders": ids }))
}

/// Stop the render under `id`.
///
/// `cancelled` is false when nothing is registered under it - already finished, or never
/// there. The caller cannot tell those apart and does not need to: either way there is
/// nothing left to stop, so this is a 200 rather than a 404.
async fn cancel_render(axum::extract::Path(id): axum::extract::Path<String>) -> impl IntoResponse {
    let hit = crate::inference::serve::cancel::registry::cancel(&id);
    Json(serde_json::json!({ "id": id, "cancelled": hit }))
}

/// What a clip of this length at this quality will be, and roughly how long it will take.
///
/// Exists so nobody has to answer for resolution, frame count, step count and checkpoint in
/// order to get a sensible render - and so the wait is stated before it is spent rather than
/// discovered. The estimate covers the DENOISE only, and says so in `basis`: loading and
/// decoding are real time too, and quietly folding a guess for them into one number would
/// make the whole thing less trustworthy, not more.
#[cfg(feature = "video")]
async fn plan_video(Json(req): Json<serde_json::Value>) -> impl IntoResponse {
    use crate::inference::place::video_plan::{plan, Quality};
    let seconds = req.get("seconds").and_then(|x| x.as_f64()).unwrap_or(5.0) as f32;
    let quality = match req
        .get("quality")
        .and_then(|x| x.as_str())
        .unwrap_or("standard")
    {
        "draft" => Quality::Draft,
        "fine" => Quality::Fine,
        _ => Quality::Standard,
    };
    // Which checkpoint runs changes the cost by more than two to one, so it is asked for
    // rather than assumed.
    let model = req.get("model").and_then(|x| x.as_str()).unwrap_or("");
    let wide = model.contains("14b");
    let chosen = plan(seconds, quality, wide);
    // An interface that shows its OWN controls is not asking to be planned for, it is
    // asking what its settings cost. Same arithmetic either way, so what a caller is shown
    // cannot drift from what the planner used.
    let num = |k: &str| req.get(k).and_then(|x| x.as_u64()).map(|v| v as usize);
    let (w, h) = (
        num("width").unwrap_or(chosen.width),
        num("height").unwrap_or(chosen.height),
    );
    let (frames, steps) = (
        num("frames").unwrap_or(chosen.frames),
        num("steps").unwrap_or(chosen.steps),
    );
    let (passes, est) = crate::inference::place::video_plan::estimate(w, h, frames, steps, wide);
    Json(serde_json::json!({
        "width": w, "height": h, "frames": frames, "steps": steps,
        "seconds": frames as f32 / 16.0,
        "passes": passes,
        "estimated_seconds": est,
        "basis": chosen.basis,
    }))
}

/// Whether this build carries a family, asked where a request is classified.
///
/// A request naming an image model on a text-only build must be told the model is unknown,
/// which is the truth, rather than dispatched to a handler that is not there. These shims
/// keep that decision at the classification site instead of scattering `cfg` through every
/// branch that follows it.
pub(crate) mod family {
    #[cfg(feature = "image")]
    pub(crate) fn is_image(hf_models_dir: &str, model: &str) -> bool {
        super::media::is_image_gen_model(hf_models_dir, model)
    }
    #[cfg(not(feature = "image"))]
    pub(crate) fn is_image(_hf_models_dir: &str, _model: &str) -> bool {
        false
    }

    #[cfg(feature = "audio")]
    pub(crate) fn is_tts(hf_models_dir: &str, model: &str) -> bool {
        super::is_served_speech(hf_models_dir, model)
    }
    #[cfg(not(feature = "audio"))]
    pub(crate) fn is_tts(_hf_models_dir: &str, _model: &str) -> bool {
        false
    }

    #[cfg(feature = "audio")]
    pub(crate) fn is_asr(hf_models_dir: &str, model: &str) -> bool {
        super::is_served_transcription(hf_models_dir, model)
    }
    #[cfg(not(feature = "audio"))]
    pub(crate) fn is_asr(_hf_models_dir: &str, _model: &str) -> bool {
        false
    }
}

#[cfg(test)]
mod relay_terminator_tests {
    /// The relay decides a forwarded stream ended by matching bytes, not by parsing every
    /// chunk. That is only sound if generated text cannot produce those bytes - and it cannot,
    /// because a quote inside a JSON string is escaped on the way in. If this ever fails, a
    /// model could end its own stream early by talking about the protocol.
    #[test]
    fn generated_text_cannot_forge_the_terminal_marker() {
        let hostile = serde_json::json!({
            "response": r#"the field is "done":true when finished"#,
            "done": false,
        })
        .to_string();
        assert!(
            !hostile
                .as_bytes()
                .windows(super::TERMINAL_MARKER.len())
                .any(|w| w == super::TERMINAL_MARKER),
            "text describing the marker was taken for the marker: {hostile}"
        );
        // And the real thing still matches, or the relay would append a second ending to
        // every finished answer.
        let genuine = serde_json::json!({ "response": "", "done": true }).to_string();
        assert!(genuine
            .as_bytes()
            .windows(super::TERMINAL_MARKER.len())
            .any(|w| w == super::TERMINAL_MARKER));
    }

    /// A peer on a sealed call is handed the credential and the API version, nothing else.
    #[test]
    fn a_relay_carries_the_credential_only() {
        let mut h = axum::http::HeaderMap::new();
        h.insert("authorization", "Bearer k".parse().unwrap());
        h.insert("anthropic-version", "2023-06-01".parse().unwrap());
        h.insert("cookie", "session=1".parse().unwrap());
        let relayed = super::relayed_headers_with(&h, true);
        let names: Vec<&str> = relayed.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["authorization", "anthropic-version"]);
    }

    /// A node reaches its own API on loopback when it listens on every interface.
    #[test]
    fn a_node_reaches_itself_where_it_listens() {
        assert_eq!(super::own_base_url("0.0.0.0", 80), "http://127.0.0.1:80");
        assert_eq!(super::own_base_url("::", 80), "http://[::1]:80");
        assert_eq!(super::own_base_url("[fe80::2]", 80), "http://[fe80::2]:80");
        assert_eq!(super::own_base_url("10.0.0.2", 8), "http://10.0.0.2:8");
        assert_eq!(super::own_base_url("localhost", 8), "http://localhost:8");
    }

    /// Only the OpenAI chat relay continues an answer its peer stopped.
    #[test]
    fn only_the_openai_chat_relay_resumes() {
        let all = [
            &super::OLLAMA_GENERATE,
            &super::OLLAMA_CHAT,
            &super::OPENAI_CHAT,
            &super::OPENAI_COMPLETIONS,
            &super::MESSAGES,
            &super::IMAGES,
            &super::VIDEO,
            &super::AUDIO_GENERATIONS,
            &super::AUDIO_SPEECH,
            &super::EMBEDDINGS,
            &super::OLLAMA_EMBED,
            &super::OLLAMA_EMBEDDINGS,
            &super::RERANK,
            &super::CONVERSATION,
        ];
        let resuming: Vec<&str> = all.iter().filter(|r| r.resumes).map(|r| r.path).collect();
        assert_eq!(resuming, ["/v1/chat/completions"]);
    }

    /// The SSE relays match the framed terminator: a model writing the bare word in its
    /// answer does not end the relay, the real frame does, split across chunks or not.
    #[test]
    fn sse_relays_match_the_frame_not_the_word() {
        use axum::response::sse::Event;
        use futures::StreamExt;
        let frames = |events: Vec<Event>| -> Vec<u8> {
            let body = axum::response::IntoResponse::into_response(axum::response::Sse::new(
                futures::stream::iter(events.into_iter().map(Ok::<_, std::convert::Infallible>)),
            ))
            .into_body();
            futures::executor::block_on(async {
                body.into_data_stream()
                    .fold(Vec::new(), |mut acc, c| async move {
                        acc.extend_from_slice(&c.unwrap());
                        acc
                    })
                    .await
            })
        };
        let content =
            |t: &str| Event::default().data(serde_json::json!({"content": t}).to_string());
        let openai = super::OPENAI_CHAT.markers;
        let forged = frames(vec![content("[DONE]"), content("data: [DONE]")]);
        assert!(!super::TerminatorWatch::new(openai).push(&forged));
        let real = frames(vec![content("hi"), Event::default().data("[DONE]")]);
        let mut w = super::TerminatorWatch::new(openai);
        let (a, b) = real.split_at(real.len() - 3);
        assert!(!w.push(a));
        assert!(w.push(b), "a frame split across chunks is still a frame");

        let messages = super::MESSAGES.markers;
        let forged = frames(vec![Event::default()
            .event("content_block_delta")
            .data(serde_json::json!({"text": "event: message_stop"}).to_string())]);
        assert!(!super::TerminatorWatch::new(messages).push(&forged));
        for end in ["message_stop", "error"] {
            let real = frames(vec![Event::default().event(end).data("{}")]);
            assert!(super::TerminatorWatch::new(messages).push(&real), "{end}");
        }

        let ollama = super::OLLAMA_CHAT.markers;
        let err = format!("{}\n", serde_json::json!({"error": "boom"}));
        assert!(super::TerminatorWatch::new(ollama).push(err.as_bytes()));
        let text = format!(
            "{}\n",
            serde_json::json!({"response": "{\"error\": 1}", "done": false})
        );
        assert!(!super::TerminatorWatch::new(ollama).push(text.as_bytes()));
    }
}

/// The routes Ollama defines, whose clients read `{"error": "..."}`.
const OLLAMA_ROUTES: &[&str] = &[
    "/api/chat",
    "/api/generate",
    "/api/tags",
    "/api/show",
    "/api/pull",
    "/api/push",
    "/api/delete",
    "/api/copy",
    "/api/create",
    "/api/ps",
    "/api/embed",
    "/api/embeddings",
    "/api/version",
];

/// The wire dialect a request speaks, for the envelope of an error: the Messages API's
/// under its path or its version header, Ollama's on the routes Ollama defines, OpenAI's
/// else.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dialect {
    OpenAi,
    Anthropic,
    Ollama,
}

impl Dialect {
    fn of(req: &axum::extract::Request) -> Self {
        Self::of_parts(req.uri().path(), req.headers())
    }

    fn of_parts(path: &str, headers: &axum::http::HeaderMap) -> Self {
        if path.starts_with("/v1/messages") || headers.contains_key("anthropic-version") {
            Self::Anthropic
        } else if OLLAMA_ROUTES.contains(&path) || path.starts_with("/api/blobs/") {
            Self::Ollama
        } else {
            Self::OpenAi
        }
    }

    fn error_body(
        self,
        anthropic_type: &str,
        openai_code: &str,
        message: &str,
    ) -> serde_json::Value {
        match self {
            Self::Anthropic => serde_json::json!({
                "type": "error",
                "error": {"type": anthropic_type, "message": message}
            }),
            Self::OpenAi => serde_json::json!({
                "error": {
                    "message": message,
                    "type": if openai_code == "unauthorized" { "invalid_request_error" } else { anthropic_type },
                    "code": openai_code
                }
            }),
            Self::Ollama => serde_json::json!({ "error": message }),
        }
    }
}

/// Bytes of an error body read to re-envelope it: an error is a short message, and a
/// larger body is passed on as it is.
const ERROR_BODY_MAX_BYTES: usize = 64 * 1024;

/// An OpenAI-envelope error body (`{"error": {"message"}}`) as Ollama's
/// (`{"error": "message"}`); `None` for any other body.
fn ollama_error_body(bytes: &[u8]) -> Option<serde_json::Value> {
    let v: serde_json::Value = serde_json::from_slice(bytes).ok()?;
    let message = v.pointer("/error/message")?.as_str()?;
    Some(serde_json::json!({ "error": message }))
}

/// Re-envelope an error answered on an Ollama route: the handlers and extractors raise
/// the shared `ApiError`, whose body is OpenAI's.
/// Counts the request while its handler runs, see [`Arrived`](crate::inference::engine::llm_engine::Arrived).
async fn count_arrival(
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    let _arrived = crate::inference::engine::llm_engine::Arrived::enter();
    next.run(req).await
}

async fn dialect_error_envelope(
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    let dialect = Dialect::of(&req);
    let res = next.run(req).await;
    if dialect != Dialect::Ollama || res.status().is_success() {
        return res;
    }
    let (mut parts, body) = res.into_parts();
    let Ok(bytes) = axum::body::to_bytes(body, ERROR_BODY_MAX_BYTES).await else {
        return axum::response::Response::from_parts(parts, axum::body::Body::empty());
    };
    match ollama_error_body(&bytes) {
        Some(v) => {
            parts.headers.remove(axum::http::header::CONTENT_LENGTH);
            parts.headers.insert(
                axum::http::header::CONTENT_TYPE,
                axum::http::HeaderValue::from_static("application/json"),
            );
            axum::response::Response::from_parts(parts, axum::body::Body::from(v.to_string()))
        }
        None => axum::response::Response::from_parts(parts, axum::body::Body::from(bytes)),
    }
}

#[cfg(test)]
mod dialect_tests {
    use super::*;

    #[test]
    fn ollama_routes_speak_ollama() {
        let h = axum::http::HeaderMap::new();
        assert_eq!(Dialect::of_parts("/api/chat", &h), Dialect::Ollama);
        assert_eq!(Dialect::of_parts("/api/generate", &h), Dialect::Ollama);
        assert_eq!(
            Dialect::of_parts("/api/blobs/sha256:ab", &h),
            Dialect::Ollama
        );
        assert_eq!(
            Dialect::of_parts("/v1/chat/completions", &h),
            Dialect::OpenAi
        );
        assert_eq!(Dialect::of_parts("/api/inflight", &h), Dialect::OpenAi);
        assert_eq!(Dialect::of_parts("/v1/messages", &h), Dialect::Anthropic);
        assert_eq!(
            Dialect::Ollama.error_body("rate_limit_error", "too_many_requests", "slow down"),
            serde_json::json!({"error": "slow down"})
        );
    }

    /// The shared error body becomes Ollama's; anything else passes unchanged.
    #[test]
    fn an_api_error_is_re_enveloped_for_ollama() {
        let openai = openai_error_body(StatusCode::NOT_FOUND, "model 'x' not found").to_string();
        assert_eq!(
            ollama_error_body(openai.as_bytes()),
            Some(serde_json::json!({"error": "model 'x' not found"}))
        );
        assert_eq!(ollama_error_body(br#"{"error":"already"}"#), None);
        assert_eq!(ollama_error_body(b"not json"), None);
    }
}

/// Anthropic SDKs read the request id from `request-id`; the id minted as
/// `x-request-id` is mirrored there.
async fn mirror_request_id(
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    let id = req.headers().get("x-request-id").cloned();
    let version = req.headers().get("anthropic-version").cloned();
    let mut res = next.run(req).await;
    if let Some(id) = id {
        res.headers_mut()
            .insert(axum::http::HeaderName::from_static("request-id"), id);
    }
    if let Some(v) = version {
        res.headers_mut()
            .insert(axum::http::HeaderName::from_static("anthropic-version"), v);
    }
    res
}

/// OpenAI's `logprobs.content[]` entries for chat completions.
pub(crate) fn openai_logprobs_content(
    lps: &[crate::inference::engine::llm_engine::TokenLogprob],
) -> serde_json::Value {
    serde_json::json!(lps
        .iter()
        .map(|lp| {
            serde_json::json!({
                "token": lp.text,
                "logprob": lp.logprob,
                "bytes": lp.text.as_bytes(),
                "top_logprobs": lp.top.iter().map(|(_, t, l)| serde_json::json!({
                    "token": t, "logprob": l, "bytes": t.as_bytes()
                })).collect::<Vec<_>>(),
            })
        })
        .collect::<Vec<_>>())
}

/// Ollama's `logprobs[]` entries, the same shape.
pub(crate) fn ollama_logprobs(
    lps: &[crate::inference::engine::llm_engine::TokenLogprob],
) -> serde_json::Value {
    openai_logprobs_content(lps)
}

/// The legacy completions shape: parallel arrays.
pub(crate) fn completions_logprobs(
    lps: &[crate::inference::engine::llm_engine::TokenLogprob],
    offset_base: usize,
) -> serde_json::Value {
    let mut offset = offset_base;
    let mut offsets = Vec::with_capacity(lps.len());
    for lp in lps {
        offsets.push(offset);
        offset += lp.text.len();
    }
    serde_json::json!({
        "tokens": lps.iter().map(|lp| lp.text.clone()).collect::<Vec<_>>(),
        "token_logprobs": lps.iter().map(|lp| lp.logprob).collect::<Vec<_>>(),
        "top_logprobs": lps.iter().map(|lp| {
            lp.top.iter().map(|(_, t, l)| (t.clone(), *l)).collect::<std::collections::BTreeMap<_, _>>()
        }).collect::<Vec<_>>(),
        "text_offset": offsets,
    })
}
