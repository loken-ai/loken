//! TTS engine - Parler-TTS synthesis (mini-v1 / large-v1).
//!
//! End-to-end flow:
//!   1. `load_parler("parler-tts/parler-tts-mini-v1")` downloads model +
//!      tokenizer + config via hf-hub (cached after first call).
//!   2. `synthesize(text, voice_desc, opts)` tokenises text + the voice
//!      description, runs the decoder loop to produce audio codes, then
//!      uses the DAC audio encoder to decode codes -> PCM at the
//!      checkpoint's native rate.
//!   3. Result is `f32` mono PCM at `TtsResult.sample_rate` (mini-v1:
//!      44.1 kHz, large-v1: 24 kHz). The HTTP handler wraps that in a
//!      WAV header sized for that rate.
//!
//! Parler-TTS keeps its text encoder and its DAC vocoder in F32. The decoder, which
//! dominates the cost of a synthesis, is held in half precision on a card unless the
//! fidelity level asks for the weights as stored.
//! The text encoder runs once per description, on the host, and is not part of the card's
//! demand.

use crate::inference::engine::llm_engine::{Fidelity, FloatWeights};
use crate::inference::sample::token_sampling::LogitsProcessor;
use crate::tensor::VarBuilder;
use crate::tensor::{DType, Device, Tensor};
use anyhow::{anyhow, Context, Result as AnyResult};
// The Parler-TTS model, carried here with the decode path specialised for this stack (
// loken so the vendored fork stays pristine vs upstream).
use crate::inference::model::kyutai::cond::{load_voice as load_kyutai_voice, KyutaiConditioner};
use crate::inference::model::kyutai::depformer::KyutaiDepformer;
use crate::inference::model::kyutai::gen::{generate as kyutai_generate, prepare_entries};
use crate::inference::model::kyutai::lm::KyutaiLm;
use crate::inference::model::kyutai::mimi::KyutaiMimiDecoder;
use crate::inference::model::parler::{Config, Generation, Model as ParlerModel};
use crate::inference::model::piper::{PiperVoice, SynthOpts};
use crate::inference::model::pocket_tts::{
    load_wav_mono_24k, placed_by_the_route, resolve_paths, speech_chunks as pocket_speech_chunks,
    MimiEncoder, PocketTts,
};
use crate::inference::model::qwen3_tts::decoder::CodecDecoder;
use crate::inference::model::styletts2::{StyleTts2, Voices as StyleVoices};
use crate::inference::model::qwen3_tts::{
    Blocks as Qwen3Blocks, ClonePrompt, Overrides as Qwen3Overrides, Qwen3Tts,
    Request as Qwen3Request,
};
use crate::inference::token::sentencepiece::SentencePiece;
use hf_hub::api::sync::ApiBuilder;
use std::sync::Arc;
use tokenizers::Tokenizer;
use tokio::sync::Mutex;
use tracing::info;

use crate::inference::engine::prompt_cache::{PromptTextCache, TTS_DESCRIPTION_CACHE_CAP};

/// Default sample rate Parler models commonly emit at. Real value comes
/// from `config.audio_encoder.sampling_rate` per checkpoint and lives
/// on `TtsModelState.sample_rate`. Use that for header/format work
/// once the engine is loaded; this constant is for cold-path defaults.
pub const TTS_SAMPLE_RATE: u32 = 44_100;

/// Synthesis-time options. `voice_description` is the free-form prompt
/// Parler uses to control timbre / pitch / pace; `voice` is an
/// OpenAI-style preset name that the HTTP layer maps to a description.
///
/// A knob left `None` takes the checkpoint's own `generation_config.json`.
#[derive(Debug, Clone)]
pub struct TtsSynthParams {
    pub voice_description: String,
    /// Nucleus mass.
    pub top_p: Option<f64>,
    /// Candidate count.
    pub top_k: Option<usize>,
    /// Temperature for the logits processor (0.0 = greedy).
    pub temperature: Option<f64>,
    pub seed: u64,
    /// Cap on autoregressive decode steps.
    /// It never exceeds what the model allows, and `None` runs to that limit.
    pub max_steps: Option<usize>,
    /// The language a checkpoint that names its languages speaks, by the name it gives it.
    /// `None` leaves the language to the model.
    pub language: Option<String>,
    /// The speaker embedding a Base checkpoint clones, `None` for every other voice.
    pub speaker: Option<Vec<f32>>,
    /// The name of the speaker a CustomVoice checkpoint names, or of the voice file a style
    /// vector checkpoint holds, `None` for every other voice.
    pub named: Option<String>,
    /// The pace a model that takes one speaks at, 1 for its own.
    /// The route resamples the speech of a model that does not take it.
    pub speed: f32,
}

impl Default for TtsSynthParams {
    fn default() -> Self {
        Self {
            voice_description: "A clear, expressive English speaker in a high-quality recording."
                .to_string(),
            top_p: None,
            top_k: None,
            temperature: None,
            seed: 0,
            max_steps: None,
            language: None,
            speaker: None,
            named: None,
            speed: 1.0,
        }
    }
}

/// Output of a synthesis call: PCM samples + sample rate.
#[derive(Debug, Clone)]
pub struct TtsResult {
    pub pcm: Vec<f32>,
    pub sample_rate: u32,
}

/// What a caller wants to know about a load, and how it stops one.
///
/// Both halves are thread-local scopes (`progress::scoped`, `cancel::scoped`) and the
/// reading happens on a pooled blocking thread, so NEITHER can be inherited from the
/// request: published by the caller they would reach nobody. They are carried across the
/// fan-out explicitly, which is the contract both modules document.
///
/// Default is "nobody is watching": a CLI, a test and a parity harness load exactly as
/// they did before, with no reporter published and nothing that can cancel.
#[derive(Default, Clone)]
pub struct LoadWatch {
    /// Counts the weights as they are read. Every safetensors tensor in the process is
    /// read through one function, so this arrives without any TTS backend knowing.
    pub report: Option<crate::inference::serve::progress::SharedProgressFn>,
    /// Stops the read. Without one, a load whose client has gone finishes the checkpoint
    /// for nobody and the next request is told the card is busy on its behalf.
    pub cancel: Option<crate::inference::serve::cancel::CancelToken>,
}

/// Run a blocking TTS load with `watch` published for its duration, and only for it.
///
/// The guard lives in THIS async frame: when the caller's future is dropped - the client
/// left, the stream was abandoned - the frame drops with it, the token fires, and the load
/// bails at the next tensor instead of reading the rest of the checkpoint for nobody.
async fn watched_load<T: Send + 'static>(
    what: &'static str,
    watch: LoadWatch,
    f: impl FnOnce() -> AnyResult<T> + Send + 'static,
) -> AnyResult<(T, Option<String>)> {
    let token = watch.cancel.unwrap_or_default();
    let guard = crate::inference::serve::cancel::CancelGuard::new(token.clone());
    let report = watch.report;
    let joined = tokio::task::spawn_blocking(move || -> AnyResult<(T, Option<String>)> {
        let _stop = crate::inference::serve::cancel::scoped::publish(&token);
        let _counts = report.map(crate::inference::serve::progress::scoped::publish);
        let held = crate::tensor::layer::held::collect();
        f().map(|loaded| (loaded, held.formats()))
    })
    .await;
    guard.disarm();
    joined
        .map_err(|e| anyhow!("{what} load join: {e:#}"))?
        .inspect(|(_, formats)| log_running_format(what, formats.as_deref()))
        .inspect_err(|e| crate::inference::engine::log_engine_error("tts", "load", e))
}

/// Logs the formats the projections of the speech model `what` run in.
pub(crate) fn log_running_format(what: &str, formats: Option<&str>) {
    info!(
        "{what}: the projections run in {}",
        formats.unwrap_or("no format a projection notes")
    );
}

/// Parler-TTS backend state (HF autoregressive codec model + DAC vocoder).
struct ParlerInner {
    model: ParlerModel,
    tokenizer: Tokenizer,
    /// LRU keyed by voice description. Holds the T5-encoded
    /// representation so repeated synth calls with the same
    /// description skip the ~5 ms encoder pass on mini-v1, and
    /// alternating between a few descriptions (A/B comparing
    /// voices) doesn't pay the encoder cost on every flip.
    /// Cleared by `unload`.
    description_cache: PromptTextCache<Tensor>,
}

/// Kyutai pocket-tts backend: flow-matching TTS conditioned on a catalogue voice.
/// The voice conditioning (`speaker_proj(mimi_encode(ref))`) is computed once at
/// load and reused; output is 24 kHz mono.
struct PocketTtsInner {
    model: PocketTts,
    tokenizer: SentencePiece,
    /// `[T_spk, 1024]` voice conditioning (native tensor).
    voice: crate::tensor::Tensor,
    /// The codec's encoder, which turns the end of a chunk into voice rows.
    encoder: MimiEncoder,
    /// Samples of the voice clip.
    clip_samples: usize,
}

/// Speaks `text` by pocket-tts in its reference's chunks, each waveform given to `emit` as soon
/// as it is drawn.
fn pocket_speak(
    inner: &PocketTtsInner,
    text: &str,
    seed: u64,
    mut emit: impl FnMut(Vec<f32>) -> AnyResult<()>,
) -> AnyResult<()> {
    let chunks = pocket_speech_chunks(&inner.tokenizer, text);
    inner
        .model
        .speak_chunks(
            &inner.encoder,
            &inner.tokenizer,
            &chunks,
            &inner.voice,
            inner.clip_samples,
            seed,
            |pcm| emit(pcm).map_err(|e| crate::tensor::Error::msg(format!("{e:#}"))),
        )
        .map_err(|e| anyhow!("pocket-tts synth: {e}"))
}

/// Kyutai `tts-1.6b-en_fr` backend: Moshi/Delayed-Streams TTS (Helium LM + Depformer +
/// Mimi codec), multilingual en/fr, conditioned on a precomputed tts-voices embedding.
struct KyutaiInner {
    lm: KyutaiLm,
    depformer: KyutaiDepformer,
    cond: KyutaiConditioner,
    mimi: KyutaiMimiDecoder,
    tokenizer: SentencePiece,
    /// `[512, T]` voice conditioning (native tensor).
    voice: crate::tensor::Tensor,
    ndevice: crate::tensor::Device,
    cfg_coef: f32,
}

/// A speech talker over codec codes: the talker and its code predictor, the codec decoder, and
/// the bytes of the 3 blocks.
struct Qwen3TtsInner {
    tts: Qwen3Tts,
    decoder: CodecDecoder,
    blocks: Qwen3Blocks,
}

/// A speech model whose voice is a style vector: the model and the voice files of its
/// checkpoint, read at load.
struct StyleVocoderInner {
    model: StyleTts2,
    voices: StyleVoices,
}

/// Speaks `text` in the voice `params.named` names, one chunk of phonemes at a time, each
/// waveform given to `emit` as soon as it is drawn.
///
/// The language is `params.language`, else the one the voice's name gives.
/// A chunk holds at most the phonemes the encoder reads, cut at punctuation.
/// One stream of draws runs through every chunk, seeded by `params.seed`.
fn style_speak(
    inner: &StyleVocoderInner,
    prepared: &crate::inference::media::speech_text::Prepared,
    params: &TtsSynthParams,
    mut emit: impl FnMut(Vec<f32>) -> AnyResult<()>,
) -> AnyResult<()> {
    use crate::inference::model::styletts2;
    let voice = params
        .named
        .as_deref()
        .ok_or_else(|| anyhow!("style-vector speech: the request names no voice"))?;
    if !inner.voices.has(voice) {
        return Err(anyhow!(
            "style-vector speech: '{voice}' is not a voice of the loaded checkpoint; its voices: {}",
            inner.voices.names().join(", ")
        ));
    }
    let language = params
        .language
        .clone()
        .or_else(|| styletts2::voice_language(voice).map(str::to_string))
        .ok_or_else(|| anyhow!("style-vector speech: name the language of voice '{voice}'"))?;
    let front = styletts2::front(&language).map_err(|e| anyhow!("{e}"))?;
    let segments = styletts2::phonemes_of(&front, prepared.pieces()).map_err(|e| anyhow!("{e}"))?;
    if segments.is_empty() {
        return Err(anyhow!("style-vector speech: the text holds nothing to say"));
    }
    let budget = inner.model.phoneme_budget();
    let mut draws = styletts2::generator::Draws::new(params.seed);
    for segment in segments {
        for chunk in styletts2::chunks(&segment, budget) {
            let row = inner.voices.row(voice, chunk.chars().count())?;
            let spoken = inner.model.speak(&chunk, row, params.speed, &mut draws)?;
            emit(spoken.audio)?;
        }
    }
    Ok(())
}

/// Loaded TTS backend. Parler-TTS is the English HF codec model; Piper is the
/// full-Rust native VITS voice; PocketTts is the flow-matching TTS;
/// Kyutai is the multilingual en/fr Delayed-Streams TTS.
/// Qwen3Tts speaks a voice described in words.
/// StyleVocoderTts speaks the voice files of its checkpoint.
enum Backend {
    Parler(ParlerInner),
    Piper(PiperVoice),
    PocketTts(PocketTtsInner),
    Kyutai(KyutaiInner),
    Qwen3Tts(Box<Qwen3TtsInner>),
    StyleVocoderTts(Box<StyleVocoderInner>),
}

pub struct TtsModelState {
    backend: Backend,
    device: Device,
    sample_rate: u32,
}

/// Shared TTS engine - one loaded model at a time. Loads are cached so
/// repeated synthesis calls reuse the same `ParlerModel`.
pub struct TtsEngine {
    model_state: Arc<Mutex<Option<TtsModelState>>>,
    name: Arc<Mutex<Option<String>>>,
    /// GPU bytes the load took, measured. `/api/ps` published 0 here.
    resident_bytes: Arc<Mutex<u64>>,
    /// The formats the projections of the resident model are held in, joined with `+`.
    running_format: Arc<Mutex<Option<String>>>,
    /// The server's fidelity level, which decides the precision a decoder is held in.
    fidelity: Fidelity,
}

impl TtsEngine {
    pub fn new(fidelity: Fidelity) -> Self {
        Self {
            fidelity,
            model_state: Arc::new(Mutex::new(None)),
            resident_bytes: Arc::new(Mutex::new(0)),
            running_format: Arc::new(Mutex::new(None)),
            name: Arc::new(Mutex::new(None)),
        }
    }

    /// Whether a model is resident. A state under a lock is a model being loaded or at
    /// work, which counts as present.
    pub async fn is_loaded(&self) -> bool {
        match self.model_state.try_lock() {
            Ok(guard) => guard.is_some(),
            Err(_) => true,
        }
    }

    /// GPU bytes the resident voice model took, measured across its load.
    pub async fn resident_bytes(&self) -> u64 {
        *self.resident_bytes.lock().await
    }

    pub async fn loaded_name(&self) -> Option<String> {
        self.name.lock().await.clone()
    }

    /// The formats the projections of the resident voice model are held in, joined with `+`.
    pub async fn running_format(&self) -> Option<String> {
        self.running_format.lock().await.clone()
    }

    /// Sample rate of the loaded parler checkpoint, or `None` when no
    /// model is loaded. Used by the HTTP layer to size WAV headers and
    /// `audio/L16` rate parameters correctly per checkpoint.
    pub async fn loaded_sample_rate(&self) -> Option<u32> {
        self.model_state
            .lock()
            .await
            .as_ref()
            .map(|s| s.sample_rate)
    }

    /// Coarse device kind of the loaded TTS model: "CUDA", "CPU", or
    /// "Metal". Used by /api/models/loaded so the GUI Hardware tab
    /// shows the right device badge - earlier code hard-coded "CPU"
    /// because parler-tts was assumed CPU-only, but the loader
    /// actually picks_device() which prefers CUDA when available.
    pub async fn loaded_device(&self) -> Option<String> {
        self.model_state
            .lock()
            .await
            .as_ref()
            .map(|s| match s.device.location() {
                crate::tensor::DeviceLocation::Cuda { .. } => "CUDA".to_string(),
                crate::tensor::DeviceLocation::Cpu => "CPU".to_string(),
            })
    }

    /// The parts of the resident model and where each sits; none when nothing is loaded
    /// or the model is at work under its lock.
    pub fn parts(&self) -> Option<crate::inference::serve::progress::placement::Parts> {
        use crate::inference::serve::progress::placement::whole;
        let guard = self.model_state.try_lock().ok()?;
        let state = guard.as_ref()?;
        let part = |name: &str, runs| (name.to_string(), runs);
        Some(match &state.backend {
            Backend::Parler(p) => vec![
                part("text-encoder", whole(&state.device, 1)),
                part("decoder", whole(&state.device, p.model.decoder.n_layers())),
            ],
            Backend::Piper(voice) => vec![part("", voice.placement())],
            Backend::PocketTts(p) => vec![
                part("flow-lm", p.model.placement()),
                part("mimi-transformer", p.model.codec_transformer_placement()),
            ],
            Backend::Kyutai(k) => vec![
                part("lm", k.lm.placement()),
                part("depformer", k.depformer.placement()),
                part("mimi-transformer", k.mimi.transformer_placement()),
                part("mimi", k.mimi.placement()),
            ],
            Backend::Qwen3Tts(q) => {
                let [talker, predictor] = q.tts.placement();
                vec![
                    part("talker", talker),
                    part("code-predictor", predictor),
                    part("codec-transformer", q.decoder.transformer_placement()),
                    part("codec-decoder", whole(q.decoder.device(), 1)),
                ]
            }
            Backend::StyleVocoderTts(s) => vec![part("", whole(s.model.device(), 1))],
        })
    }

    /// Whether the resident model streams its speech while it draws it.
    ///
    /// pocket-tts sends each chunk as soon as it is drawn.
    /// A style-vector model sends each chunk of phonemes as soon as it is drawn.
    pub async fn streams_frames(&self) -> bool {
        matches!(
            self.model_state.lock().await.as_ref().map(|s| &s.backend),
            Some(Backend::Qwen3Tts(_) | Backend::PocketTts(_) | Backend::StyleVocoderTts(_))
        )
    }

    /// The texts the resident model speaks `text` in, one call each, when its family splits a
    /// text itself.
    ///
    /// A model that splits a text within the call takes the whole text.
    /// pocket-tts cuts the text into its reference's chunks within the call, as each chunk hears
    /// the end of the one before it.
    /// A style-vector model cuts the phonemes of the text at the length its encoder reads.
    /// None when the route cuts the text into sentences.
    pub async fn own_chunks(&self, text: &str) -> Option<Vec<String>> {
        match self.model_state.lock().await.as_ref().map(|s| &s.backend) {
            Some(Backend::Qwen3Tts(_) | Backend::PocketTts(_) | Backend::StyleVocoderTts(_)) => {
                Some(vec![text.trim().to_string()])
            }
            _ => None,
        }
    }

    pub async fn unload(&self) {
        let mut g = self.model_state.lock().await;
        if g.is_some() {
            *g = None;
            let mut n = self.name.lock().await;
            let label = n.take().unwrap_or_else(|| "<unknown>".to_string());
            *self.running_format.lock().await = None;
            info!("Unloaded TTS model: {label}");
        }
    }

    /// Load a Parler-TTS checkpoint from HF. Defaults to mini-v1 when no
    /// id is supplied; users routinely have ~700 MB free for that
    /// snapshot vs the multi-gigabyte large-v1 weights.
    pub async fn load_parler(&self, name: Option<&str>) -> AnyResult<()> {
        self.load_parler_reporting(name, LoadWatch::default()).await
    }

    /// [`Self::load_parler`], with the weights it reads counted into `watch`.
    pub async fn load_parler_reporting(
        &self,
        name: Option<&str>,
        watch: LoadWatch,
    ) -> AnyResult<()> {
        let free_before_load = crate::inference::place::vram_manager::free_total();
        let model_id = resolve_tts_model_id(name);
        info!("Loading TTS model: {model_id}");
        let model_id_clone = model_id.clone();
        let fidelity = self.fidelity;
        let (state, running_format) = watched_load("tts", watch, move || {
            load_parler_blocking(&model_id_clone, fidelity)
        })
        .await?;

        let resident =
            free_before_load.saturating_sub(crate::inference::place::vram_manager::free_total());
        let mut guard = self.model_state.lock().await;
        *guard = Some(state);
        *self.name.lock().await = Some(model_id);
        *self.running_format.lock().await = running_format;
        *self.resident_bytes.lock().await = resident;
        Ok(())
    }

    /// Load a native Piper (VITS) voice. `onnx_path` is resolved by the caller
    /// from the configured models dir; `canonical_name` is the name reported by
    /// `loaded_name()` (e.g. `piper/fr_FR-tom-medium`) so reload logic can tell
    /// voices apart.
    pub async fn load_piper(
        &self,
        onnx_path: std::path::PathBuf,
        canonical_name: String,
    ) -> AnyResult<()> {
        self.load_piper_reporting(onnx_path, canonical_name, LoadWatch::default())
            .await
    }

    /// [`Self::load_piper`], with the load watched by `watch`.
    ///
    /// Piper voices are ONNX, and the ONNX reader is not one of the counted loaders, so
    /// this reports the phase and nothing inside it. That is the honest state of it: the
    /// voice files are tens of megabytes and the load is seconds, which is the case a bar
    /// was never for.
    pub async fn load_piper_reporting(
        &self,
        onnx_path: std::path::PathBuf,
        canonical_name: String,
        watch: LoadWatch,
    ) -> AnyResult<()> {
        let free_before_load = crate::inference::place::vram_manager::free_total();
        info!("Loading TTS model: {canonical_name} ({onnx_path:?})");
        let (state, running_format) =
            watched_load("piper", watch, move || load_piper_blocking(&onnx_path)).await?;

        let resident =
            free_before_load.saturating_sub(crate::inference::place::vram_manager::free_total());
        let mut guard = self.model_state.lock().await;
        *guard = Some(state);
        *self.name.lock().await = Some(canonical_name);
        *self.running_format.lock().await = running_format;
        *self.resident_bytes.lock().await = resident;
        Ok(())
    }

    /// Load Kyutai pocket-tts with a reference voice clip. The checkpoint +
    /// SentencePiece tokenizer resolve via config; `voice_wav` is the target
    /// voice (any sample-rate 16-bit WAV, resampled to 24 kHz).
    pub async fn load_pocket_tts(
        &self,
        voice_wav: std::path::PathBuf,
        canonical_name: String,
    ) -> AnyResult<()> {
        self.load_pocket_tts_reporting(voice_wav, canonical_name, LoadWatch::default())
            .await
    }

    /// [`Self::load_pocket_tts`], with the weights it reads counted into `watch`.
    pub async fn load_pocket_tts_reporting(
        &self,
        voice_wav: std::path::PathBuf,
        canonical_name: String,
        watch: LoadWatch,
    ) -> AnyResult<()> {
        info!("Loading TTS model: {canonical_name} (voice {voice_wav:?})");
        let (state, running_format) = watched_load("pocket-tts", watch, move || {
            load_pocket_tts_blocking(&voice_wav)
        })
        .await?;
        let mut guard = self.model_state.lock().await;
        *guard = Some(state);
        *self.name.lock().await = Some(canonical_name);
        *self.running_format.lock().await = running_format;
        Ok(())
    }

    /// Load Kyutai `tts-1.6b-en_fr` with a precomputed tts-voices embedding.
    /// `voice_name` selects the voice (e.g. `alba-mackenna/a-moment-by`), resolved
    /// against the `kyutai/tts-voices` snapshot; `None` uses the first available.
    pub async fn load_kyutai(
        &self,
        voice_name: Option<String>,
        canonical_name: String,
    ) -> AnyResult<()> {
        self.load_kyutai_reporting(voice_name, canonical_name, LoadWatch::default())
            .await
    }

    /// [`Self::load_kyutai`], with the weights it reads counted into `watch`.
    pub async fn load_kyutai_reporting(
        &self,
        voice_name: Option<String>,
        canonical_name: String,
        watch: LoadWatch,
    ) -> AnyResult<()> {
        info!("Loading TTS model: {canonical_name} (voice {voice_name:?})");
        let (state, running_format) = watched_load("kyutai", watch, move || {
            load_kyutai_blocking(voice_name.as_deref())
        })
        .await?;
        let mut guard = self.model_state.lock().await;
        *guard = Some(state);
        *self.name.lock().await = Some(canonical_name);
        *self.running_format.lock().await = running_format;
        Ok(())
    }

    /// Load the speech talker of the checkpoint at `dir`, with the weights it reads counted
    /// into `watch`.
    pub async fn load_qwen3_tts_reporting(
        &self,
        dir: std::path::PathBuf,
        canonical_name: String,
        watch: LoadWatch,
    ) -> AnyResult<()> {
        info!("Loading TTS model: {canonical_name} ({dir:?})");
        let free_before_load = crate::inference::place::vram_manager::free_total();
        let (state, running_format) =
            watched_load("qwen3-tts", watch, move || load_qwen3_tts_blocking(&dir)).await?;
        let resident =
            free_before_load.saturating_sub(crate::inference::place::vram_manager::free_total());
        let mut guard = self.model_state.lock().await;
        *guard = Some(state);
        *self.name.lock().await = Some(canonical_name);
        *self.running_format.lock().await = running_format;
        *self.resident_bytes.lock().await = resident;
        Ok(())
    }

    /// Load the style-vector speech model of the checkpoint at `dir` with every voice file it
    /// holds, the weights it reads counted into `watch`.
    pub async fn load_style_vocoder_reporting(
        &self,
        dir: std::path::PathBuf,
        canonical_name: String,
        watch: LoadWatch,
    ) -> AnyResult<()> {
        info!("Loading TTS model: {canonical_name} ({dir:?})");
        let free_before_load = crate::inference::place::vram_manager::free_total();
        let (state, running_format) = watched_load("style-vector speech", watch, move || {
            load_style_vocoder_blocking(&dir)
        })
        .await?;
        let resident =
            free_before_load.saturating_sub(crate::inference::place::vram_manager::free_total());
        let mut guard = self.model_state.lock().await;
        *guard = Some(state);
        *self.name.lock().await = Some(canonical_name);
        *self.running_format.lock().await = running_format;
        *self.resident_bytes.lock().await = resident;
        Ok(())
    }

    /// Synthesise `text` into `out`, mono PCM at the loaded checkpoint's rate, in pieces sent
    /// as they are decoded.
    ///
    /// A model that does not stream its speech sends it whole.
    /// Dropping the returned future cancels the synthesis.
    pub async fn synthesize_streamed(
        &self,
        text: String,
        params: TtsSynthParams,
        out: tokio::sync::mpsc::UnboundedSender<Vec<f32>>,
    ) -> AnyResult<()> {
        // Every speech model reads the prepared text.
        // A phonemiser takes the runs, a model that reads letters takes their text.
        let prepared = crate::inference::media::speech_text::prepare(
            &text,
            crate::inference::media::speech_text::lexicon(),
        );
        let text = prepared.text();
        if !self.is_loaded().await {
            self.load_parler(None).await?;
        }
        crate::inference::place::vram_manager::touch("tts");
        let state = self.model_state.clone();
        let token = crate::inference::serve::cancel::CancelToken::new();
        let guard = crate::inference::serve::cancel::CancelGuard::new(token.clone());
        let done = tokio::task::spawn_blocking(move || -> AnyResult<()> {
            crate::inference::serve::cancel::scoped::with(&token, || {
                let mut guard = state.blocking_lock();
                let s = guard
                    .as_mut()
                    .ok_or_else(|| anyhow!("tts unloaded mid-synthesize"))?;
                match &mut s.backend {
                    Backend::Qwen3Tts(inner) => {
                        let clone = speaker_prompt(&params);
                        stream_qwen3_tts(inner, &text, &params, clone.as_ref(), &out)
                    }
                    Backend::PocketTts(inner) => pocket_speak(inner, &text, params.seed, |pcm| {
                        out.send(pcm)
                            .map_err(|_| anyhow!("tts: the listener is gone"))
                    }),
                    Backend::StyleVocoderTts(inner) => style_speak(inner, &prepared, &params, |pcm| {
                        out.send(pcm)
                            .map_err(|_| anyhow!("tts: the listener is gone"))
                    }),
                    _ => {
                        let r = synthesize_blocking(s, &prepared, &params)?;
                        out.send(r.pcm)
                            .map_err(|_| anyhow!("tts: the listener is gone"))
                    }
                }
            })
        })
        .await
        .map_err(|e| anyhow!("tts synth join: {e}"))?
        .inspect_err(|e| crate::inference::engine::log_engine_error("tts", "synthesize", e));
        guard.disarm();
        done
    }

    /// The speaker embedding of the mono clip `samples` at `rate` hertz, by the speaker
    /// encoder of the loaded checkpoint.
    ///
    /// A checkpoint without a speaker encoder refuses it.
    pub async fn speaker_embedding(&self, samples: Vec<f32>, rate: u32) -> AnyResult<Vec<f32>> {
        crate::inference::place::vram_manager::touch("tts");
        let state = self.model_state.clone();
        tokio::task::spawn_blocking(move || -> AnyResult<Vec<f32>> {
            let mut guard = state.blocking_lock();
            let s = guard
                .as_mut()
                .ok_or_else(|| anyhow!("no speech checkpoint is loaded"))?;
            qwen3_speaker_embedding(s, &samples, rate)
        })
        .await
        .map_err(|e| anyhow!("speaker encoder join: {e}"))?
    }

    /// Synthesise `text` and return raw f32 mono PCM at the loaded
    /// checkpoint's native rate (see `TtsResult.sample_rate`).
    pub async fn synthesize(&self, text: String, params: TtsSynthParams) -> AnyResult<TtsResult> {
        // Every speech model reads the prepared text.
        // A phonemiser takes the runs, a model that reads letters takes their text.
        let prepared = crate::inference::media::speech_text::prepare(
            &text,
            crate::inference::media::speech_text::lexicon(),
        );
        if !self.is_loaded().await {
            self.load_parler(None).await?;
        }
        // Bump this engine to most-recently-used so the VRAM pressure protocol reclaims it last.
        crate::inference::place::vram_manager::touch("tts");
        let state = self.model_state.clone();
        // The guard lives in THIS async frame: when the caller's future is dropped
        // (client gone, timeout) the frame drops with it, the token fires, and the
        // decode loop bails at its next step. Nothing else can stop a blocking task.
        let token = crate::inference::serve::cancel::CancelToken::new();
        let guard = crate::inference::serve::cancel::CancelGuard::new(token.clone());
        let out = tokio::task::spawn_blocking(move || -> AnyResult<TtsResult> {
            crate::inference::serve::cancel::scoped::with(&token, || {
                let mut guard = state.blocking_lock();
                let s = guard
                    .as_mut()
                    .ok_or_else(|| anyhow!("tts unloaded mid-synthesize"))?;
                synthesize_blocking(s, &prepared, &params)
            })
        })
        .await
        .map_err(|e| anyhow!("tts synth join: {e}"))?
        .inspect_err(|e| crate::inference::engine::log_engine_error("tts", "synthesize", e));
        guard.disarm();
        out
    }
}

impl Default for TtsEngine {
    fn default() -> Self {
        Self::new(Fidelity::default())
    }
}

// ------------------------------------------------------------
// Internal: HF download + load
// ------------------------------------------------------------

fn load_parler_blocking(model_id: &str, fidelity: Fidelity) -> AnyResult<TtsModelState> {
    let api = {
        let mut b = ApiBuilder::new();
        if let Ok(tok) = std::env::var("HF_TOKEN") {
            b = b.with_token(Some(tok));
        }
        b.build().context("hf-hub api build")?
    };
    let repo = api.model(model_id.to_string());

    let config_path = repo.get("config.json").context("download config.json")?;
    let tokenizer_path = repo
        .get("tokenizer.json")
        .context("download tokenizer.json")?;
    // mini-v1 ships a single safetensors; large-v1 is sharded.
    let weights_path = match repo.get("model.safetensors") {
        Ok(p) => vec![p],
        Err(_) => {
            // Sharded: index file lists the parts.
            let idx_path = repo
                .get("model.safetensors.index.json")
                .context("download model.safetensors.index.json")?;
            let idx_json: serde_json::Value =
                serde_json::from_reader(std::fs::File::open(&idx_path)?)?;
            let mut parts = std::collections::HashSet::new();
            if let Some(map) = idx_json.get("weight_map").and_then(|m| m.as_object()) {
                for v in map.values() {
                    if let Some(s) = v.as_str() {
                        parts.insert(s.to_string());
                    }
                }
            }
            let mut paths = Vec::with_capacity(parts.len());
            for p in parts {
                paths.push(repo.get(&p).with_context(|| format!("download {p}"))?);
            }
            paths
        }
    };

    let tokenizer = Tokenizer::from_file(&tokenizer_path)
        .map_err(|e| anyhow!("load parler tokenizer.json: {e}"))?;
    // The checkpoint's decoding recipe. A checkpoint without the file decodes on the defaults.
    let generation = repo
        .get("generation_config.json")
        .ok()
        .and_then(|path| std::fs::read_to_string(path).ok())
        .map(|json| Generation::from_json(&json))
        .unwrap_or_default();

    let config: Config = serde_json::from_str(&std::fs::read_to_string(&config_path)?)
        .context("parse parler-tts config.json")?;
    let sample_rate = config.audio_encoder.sampling_rate as u32;
    // Placed through the ladder in `place`: the weights as the card holds them, and one decoder
    // pass over its longest utterance beside them.
    // The decoder is held in half precision unless the level keeps the weights as stored.
    // The text encoder and the DAC audio decoder, which is numerically strict, stay F32.
    let half = fidelity.float_weights() != FloatWeights::AsStored;
    let weights_bytes = parler_weights_bytes(&weights_path, half)?;
    let dec = &config.decoder;
    let reserve = crate::inference::place::runtime_demand::transformer_work_reserve(
        weights_bytes,
        dec.max_position_embeddings,
        dec.hidden_size,
        dec.num_attention_heads,
        dec.ffn_dim,
    );
    let (device, model) = crate::inference::place::ladder::load_whole(
        "Parler-TTS",
        weights_bytes,
        reserve,
        |device| {
            let vb = unsafe { VarBuilder::from_files(&weights_path, DType::F32, device)? };
            let t5_vb = unsafe { VarBuilder::from_files(&weights_path, DType::F32, device)? };
            // The text encoder runs once per description, so it stays on the host in F32.
            let text_vb =
                unsafe { VarBuilder::from_files(&weights_path, DType::F32, &Device::Cpu)? };
            let mut model = ParlerModel::new(&config, half, vb, t5_vb, text_vb)?;
            model.generation = generation.clone();
            Ok::<_, crate::tensor::Error>((device.clone(), model))
        },
    )
    .map_err(|e| anyhow!("load parler-tts weights: {e}"))?;
    info!(
        "TTS device: {device:?}, decoder: {}, encoder and codec: F32",
        match half && device.is_cuda() {
            true => "F16",
            false => "F32",
        }
    );

    info!(
        "TTS loaded: parler-tts ({} Hz, vocab={})",
        sample_rate, config.vocab_size
    );

    Ok(TtsModelState {
        backend: Backend::Parler(ParlerInner {
            model,
            tokenizer,
            description_cache: PromptTextCache::new(TTS_DESCRIPTION_CACHE_CAP),
        }),
        device,
        sample_rate,
    })
}

/// Whether a checkpoint tensor belongs to the decoder's projections, the ones held in half
/// precision on a card: the layers and the heads.
fn is_decoder_projection(name: &str) -> bool {
    name.starts_with("decoder.model.decoder.layers.") || name.starts_with("decoder.lm_heads.")
}

/// Whether a checkpoint tensor belongs to the text encoder, which is held on the host.
fn is_text_encoder(name: &str) -> bool {
    name.starts_with("text_encoder.")
}

/// Bytes the checkpoint takes on a card: the decoder's projections as `card_bytes` counts them
/// when `half` is set, the codec and the other tensors in F32, and none of the text encoder.
fn parler_weights_bytes(paths: &[std::path::PathBuf], half: bool) -> AnyResult<u64> {
    use crate::inference::place::runtime_demand::{safetensors_card_split, safetensors_f32_split};
    let sized = |e: String| anyhow!("size parler weights: {e}");
    let (decoder_f32, others) =
        safetensors_f32_split(paths, is_decoder_projection).map_err(sized)?;
    let (decoder_half, _) = safetensors_card_split(paths, is_decoder_projection).map_err(sized)?;
    let (encoder, _) = safetensors_f32_split(paths, is_text_encoder).map_err(sized)?;
    Ok(others - encoder + if half { decoder_half } else { decoder_f32 })
}

/// Load a native Piper (VITS) voice from its `.onnx` path (the `.onnx.json`
/// sibling is read for the phoneme map + sample rate). Full-Rust inference on
/// the native tensor stack - no onnxruntime. The voice path is resolved by the
/// HTTP layer from the configured HF models dir (never hardcoded).
fn load_piper_blocking(onnx_path: &std::path::Path) -> AnyResult<TtsModelState> {
    // The HiFi-GAN decoder (the dominant cost) is all groups==1 convs, which hit the cuBLAS
    // im2col GPU path. Placed through the ladder in `place` on the voice's own size.
    let onnx_bytes = std::fs::metadata(onnx_path)
        .map(|m| m.len())
        .with_context(|| format!("size piper voice {onnx_path:?}"))?;
    let reserve = crate::inference::place::runtime_demand::load_runtime_floor(onnx_bytes);
    let (device, voice) =
        crate::inference::place::ladder::load_whole("Piper voice", onnx_bytes, reserve, |device| {
            PiperVoice::load(onnx_path, device).map(|v| (device.clone(), v))
        })
        .map_err(|e| anyhow!("load piper voice {onnx_path:?}: {e}"))?;
    let sample_rate = voice.sample_rate;
    info!(
        "TTS loaded: native Piper VITS ({} Hz, {:?}) from {onnx_path:?}",
        sample_rate,
        device.location()
    );
    Ok(TtsModelState {
        backend: Backend::Piper(voice),
        device,
        sample_rate,
    })
}

/// Load the style-vector speech model of the checkpoint at `dir`, placed whole through the
/// ladder on the size of its weights, and its voice files on the host.
///
/// Every part runs in F32 at every fidelity level, as the reference does.
fn load_style_vocoder_blocking(dir: &std::path::Path) -> AnyResult<TtsModelState> {
    use crate::inference::model::styletts2;
    let weights = styletts2::weights_file(dir).map_err(|e| anyhow!("{e}"))?;
    let bytes = std::fs::metadata(&weights)
        .map(|m| m.len())
        .with_context(|| format!("size {weights:?}"))?;
    let reserve = crate::inference::place::runtime_demand::load_runtime_floor(bytes);
    let (device, model) = crate::inference::place::ladder::load_whole(
        "style-vector speech model",
        bytes,
        reserve,
        |device| StyleTts2::load(dir, device).map(|m| (device.clone(), m)),
    )
    .map_err(|e| anyhow!("load style-vector speech model {dir:?}: {e}"))?;
    let voices = StyleVoices::read(dir, model.style_width())
        .map_err(|e| anyhow!("read the voices of {dir:?}: {e}"))?;
    info!(
        "TTS loaded: style-vector speech ({} Hz, {:?}, {} voices, {} phonemes a chunk)",
        styletts2::SAMPLE_RATE,
        device.location(),
        voices.names().len(),
        model.phoneme_budget()
    );
    Ok(TtsModelState {
        backend: Backend::StyleVocoderTts(Box::new(StyleVocoderInner { model, voices })),
        device,
        sample_rate: styletts2::SAMPLE_RATE,
    })
}

/// Load pocket-tts (model + encoder + tokenizer) and pre-compute the voice
/// conditioning from `voice_wav`. Runs on CPU (the native flow-matching loop is
/// CPU-validated); 24 kHz mono output.
fn load_pocket_tts_blocking(voice_wav: &std::path::Path) -> AnyResult<TtsModelState> {
    let (ckpt, tok) = resolve_paths();
    let ckpt = ckpt
        .to_str()
        .ok_or_else(|| anyhow!("bad pocket-tts ckpt path"))?;
    if !std::path::Path::new(ckpt).is_file() {
        return Err(anyhow!(
            "pocket-tts checkpoint not found: {ckpt} (set huggingface_models_dir)"
        ));
    }
    if !voice_wav.is_file() {
        return Err(anyhow!(
            "pocket-tts reference voice not found: {voice_wav:?}"
        ));
    }
    // The block placed whole is sized at F32 without the transformers the generic route places
    // with their own demand.
    let (layer_bytes, ckpt_bytes) = crate::inference::place::runtime_demand::safetensors_f32_split(
        &[ckpt],
        placed_by_the_route,
    )
    .map_err(|e| anyhow!("size pocket-tts: {e}"))?;
    info!(
        "pocket-tts: {ckpt_bytes} bytes placed whole, {layer_bytes} bytes of layers placed apart"
    );
    let reserve = crate::inference::place::runtime_demand::load_runtime_floor(ckpt_bytes);
    let mut vsamp = load_wav_mono_24k(voice_wav.to_str().unwrap())
        .map_err(|e| anyhow!("read voice wav: {e}"))?;
    vsamp.truncate(144_000); // up to ~6 s of reference
    let text_chars = crate::api::handlers::audio::TTS_INPUT_MAX_CHARS;
    let (device, model, encoder) =
        crate::inference::place::ladder::load_whole("pocket-tts", ckpt_bytes, reserve, |device| {
            let model = PocketTts::from_safetensors(ckpt, device.clone(), text_chars, vsamp.len())?;
            let encoder = MimiEncoder::from_safetensors(ckpt, device.clone())?;
            Ok::<_, crate::tensor::Error>((device.clone(), model, encoder))
        })
        .map_err(|e| anyhow!("load pocket-tts: {e}"))?;
    info!("pocket-tts device: {:?}", device.location());
    let tokenizer = SentencePiece::from_file(tok.to_str().unwrap())
        .map_err(|e| anyhow!("load sentencepiece: {e}"))?;
    let voice = model
        .voice_from_audio(&encoder, &vsamp)
        .map_err(|e| anyhow!("encode voice: {e}"))?;
    info!(
        "TTS loaded: pocket-tts (24 kHz, voice {} samples)",
        vsamp.len()
    );
    Ok(TtsModelState {
        backend: Backend::PocketTts(PocketTtsInner {
            model,
            tokenizer,
            voice,
            encoder,
            clip_samples: vsamp.len(),
        }),
        device,
        sample_rate: 24_000,
    })
}

/// Resolve the Kyutai tts-1.6b-en_fr checkpoint files + a voice embedding from the
/// configured HF models dir. Returns (dsm_tts, mimi, spm, voice_safetensors).
fn resolve_kyutai_paths(
    voice_name: Option<&str>,
) -> AnyResult<(
    std::path::PathBuf,
    std::path::PathBuf,
    std::path::PathBuf,
    std::path::PathBuf,
)> {
    use crate::inference::cache::hf;
    let snap_dir = |repo: &str| -> AnyResult<std::path::PathBuf> {
        hf::snapshot(repo)
            .ok_or_else(|| anyhow!("no snapshot in {:?} (download {repo})", hf::snapshots(repo)))
    };
    let tts_snap = snap_dir("models--kyutai--tts-1.6b-en_fr")?;
    // The checkpoint is named after its own content hash, so it is found by prefix.
    let dsm = hf::file_starting_with(&tts_snap, "dsm_tts")
        .ok_or_else(|| anyhow!("dsm_tts safetensors not found in {tts_snap:?}"))?;
    let mimi = tts_snap.join("tokenizer-e351c8d8-checkpoint125.safetensors");
    let spm = tts_snap.join("tokenizer_spm_8k_en_fr_audio.model");
    // voice: pick by name (subdir/file prefix) or the first available .safetensors
    let voice_snap = snap_dir("models--kyutai--tts-voices")?;
    let voice = find_kyutai_voice(&voice_snap, voice_name)
        .ok_or_else(|| anyhow!("kyutai voice {voice_name:?} not found under {voice_snap:?}"))?;
    Ok((dsm, mimi, spm, voice))
}

/// Find a voice `.safetensors` under the tts-voices snapshot. `name` may be a full
/// relative path (`alba-mackenna/a-moment-by`) or a substring; `None` picks the first.
fn find_kyutai_voice(snap: &std::path::Path, name: Option<&str>) -> Option<std::path::PathBuf> {
    fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        if let Ok(rd) = std::fs::read_dir(dir) {
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    walk(&p, out);
                } else if p.extension().is_some_and(|x| x == "safetensors") {
                    out.push(p);
                }
            }
        }
    }
    let mut all = Vec::new();
    walk(snap, &mut all);
    all.sort();
    match name {
        None => all.into_iter().next(),
        Some(n) => all
            .into_iter()
            .find(|p| p.to_str().is_some_and(|s| s.contains(n))),
    }
}

fn load_kyutai_blocking(voice_name: Option<&str>) -> AnyResult<TtsModelState> {
    let (dsm, mimi, spm, voice_path) = resolve_kyutai_paths(voice_name)?;
    let dsm = dsm.to_str().ok_or_else(|| anyhow!("bad dsm path"))?;
    // The 1.6 B Helium LM is HeteroPlanned across real free VRAM (GPU->CPU, never OOM) inside
    // from_safetensors_hetero. The small aux towers (depformer / conditioner / mimi / voice)
    // load onto its primary device.
    let lm = KyutaiLm::from_safetensors_hetero(dsm).map_err(|e| anyhow!("load kyutai lm: {e}"))?;
    let ndevice = lm.device().clone();
    let on_gpu = ndevice.is_cuda();
    let depformer = KyutaiDepformer::from_safetensors(dsm, ndevice.clone())
        .map_err(|e| anyhow!("load depformer: {e}"))?;
    let cond = KyutaiConditioner::from_safetensors(dsm, ndevice.clone())
        .map_err(|e| anyhow!("load conditioner: {e}"))?;
    let mimidec = KyutaiMimiDecoder::from_safetensors(mimi.to_str().unwrap(), ndevice.clone())
        .map_err(|e| anyhow!("load mimi: {e}"))?;
    let tokenizer =
        SentencePiece::from_file(spm.to_str().unwrap()).map_err(|e| anyhow!("load spm: {e}"))?;
    let voice = load_kyutai_voice(voice_path.to_str().unwrap(), &ndevice)
        .map_err(|e| anyhow!("load voice: {e}"))?;
    // The streamed decode runs on the LM's primary from the HeteroPlan.
    let device = ndevice.clone();
    info!(
        "TTS loaded: kyutai tts-1.6b-en_fr (24 kHz, {}, voice {voice_path:?})",
        if on_gpu { "hetero" } else { "CPU" }
    );
    Ok(TtsModelState {
        backend: Backend::Kyutai(KyutaiInner {
            lm,
            depformer,
            cond,
            mimi: mimidec,
            tokenizer,
            voice,
            ndevice,
            cfg_coef: 2.0,
        }),
        device,
        sample_rate: 24_000,
    })
}

/// Load the speech talker of the checkpoint at `dir`: the code predictor and the talker
/// through `HeteroPlan` and the ladder, then the codec decoder through `load_whole`.
///
/// The talker's cache holds the most rows its placement affords, up to the positions its
/// configuration names.
/// A variant other than the one this build serves is refused before any weight is read.
fn load_qwen3_tts_blocking(dir: &std::path::Path) -> AnyResult<TtsModelState> {
    use crate::inference::generic_transformer::class_load::Rows;
    use crate::inference::model::qwen3_tts::config::{served_variant, SpeechIds};
    let path = dir.join("config.json");
    let root: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path)?)
        .with_context(|| format!("parse {path:?}"))?;
    served_variant(&root).map_err(|e| anyhow!("{e}"))?;
    let positions = SpeechIds::read(&root)
        .map_err(|e| anyhow!("{e}"))?
        .talker_positions;
    let blocks = Qwen3Blocks::of(dir).map_err(|e| anyhow!("size qwen3-tts: {e}"))?;
    let tts = Qwen3Tts::load(dir, Rows::UpTo(positions))
        .map_err(|e| anyhow!("load qwen3-tts talker: {e}"))?;
    let context = tts.talker.context();
    let decoder = CodecDecoder::load(dir).map_err(|e| anyhow!("load qwen3-tts decoder: {e}"))?;
    let sample_rate = decoder.config().sample_rate as u32;
    let device = tts.predictor_device();
    let gb = |b: u64| b as f64 / 1e9;
    info!(
        "TTS loaded: qwen3-tts ({sample_rate} Hz, talker {:.2} GB, code predictor {:.2} GB, \
         decoder {:.2} GB on {:?}, speaker encoder {:.2} GB, cache of {context} rows)",
        gb(blocks.talker),
        gb(blocks.predictor),
        gb(blocks.decoder),
        decoder.device().location(),
        gb(blocks.speaker)
    );
    Ok(TtsModelState {
        backend: Backend::Qwen3Tts(Box::new(Qwen3TtsInner {
            tts,
            decoder,
            blocks,
        })),
        device,
        sample_rate,
    })
}

/// The language a request asks the speech talker of the checkpoint at `dir` to speak, by the
/// name the checkpoint gives it, `None` leaving the language to the model.
///
/// Absent or `auto`, the language is left to the model.
/// A BCP-47 code resolves to its English name through the language table of speech
/// recognition, and a name stands for itself.
/// A language the checkpoint does not list is refused with the list it speaks.
/// A checkpoint of a variant this build does not serve is refused by name.
pub fn speech_talker_language(
    dir: &std::path::Path,
    requested: Option<&str>,
) -> Result<Option<String>, String> {
    use crate::inference::model::qwen3_tts::config::{served_variant, SpeechIds};
    let path = dir.join("config.json");
    let root: serde_json::Value = std::fs::read_to_string(&path)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .ok_or_else(|| format!("{} cannot be read", path.display()))?;
    served_variant(&root).map_err(|e| e.to_string())?;
    let ids = SpeechIds::read(&root).map_err(|e| e.to_string())?;
    let asked = requested.map(str::trim).unwrap_or_default().to_lowercase();
    if asked.is_empty() || asked == "auto" {
        return Ok(None);
    }
    let primary = asked.split(['-', '_']).next().unwrap_or(&asked);
    let listed = |name: &str| ids.languages.iter().any(|(n, _)| n == name);
    let name = [
        Some(asked.as_str()),
        super::audio_engine::language_name(primary),
    ]
    .into_iter()
    .flatten()
    .find(|n| listed(n));
    if let Some(name) = name {
        return Ok(Some(name.to_string()));
    }
    let mut spoken: Vec<String> = ids
        .languages
        .iter()
        .map(|(n, _)| match super::audio_engine::code_of(n) {
            Some(code) => format!("{code} ({n})"),
            None => n.clone(),
        })
        .collect();
    spoken.sort();
    Err(format!(
        "this checkpoint does not speak '{}': it speaks {}, or auto",
        requested.unwrap_or_default().trim(),
        spoken.join(", ")
    ))
}

/// The waveform of `text` spoken by the speech talker of `inner`.
///
/// The request's sampling values and frame cap replace the checkpoint's.
fn synthesize_qwen3_tts(
    inner: &mut Qwen3TtsInner,
    sample_rate: u32,
    text: &str,
    params: &TtsSynthParams,
    clone: Option<&ClonePrompt>,
) -> AnyResult<TtsResult> {
    let (request, overrides) = qwen3_request(text, params, clone);
    let frames = inner
        .tts
        .speak(&request, &overrides)
        .map_err(|e| anyhow!("qwen3-tts synth: {e}"))?;
    let reference = clone.map_or(&[][..], |c| c.reference_frames());
    let pcm = decode_after(&inner.decoder, reference, &frames)
        .map_err(|e| anyhow!("qwen3-tts decode: {e}"))?;
    tracing::debug!(
        "qwen3-tts: {} frames, {} samples, blocks {} bytes",
        frames.len(),
        pcm.len(),
        inner.blocks.total()
    );
    Ok(TtsResult { pcm, sample_rate })
}

/// The samples of `frames` decoded after the reference frames `reference`.
///
/// The decoder takes the reference frames and the frames drawn as one utterance.
/// The samples of the reference frames are cut from the waveform.
fn decode_after(
    decoder: &CodecDecoder,
    reference: &[Vec<u32>],
    frames: &[Vec<u32>],
) -> crate::tensor::Result<Vec<f32>> {
    if reference.is_empty() {
        return decoder.decode(frames);
    }
    let all: Vec<Vec<u32>> = reference.iter().chain(frames).cloned().collect();
    let pcm = decoder.decode(&all)?;
    let cut = (reference.len() * decoder.config().frame_samples).min(pcm.len());
    Ok(pcm[cut..].to_vec())
}

/// The talker's request and overrides of `text` with `params`, in the voice `clone` clones
/// when given.
///
/// The voice description is the design text, absent when empty.
/// It is the style of a named speaker.
fn qwen3_request<'a>(
    text: &'a str,
    params: &'a TtsSynthParams,
    clone: Option<&'a ClonePrompt>,
) -> (Qwen3Request<'a>, Qwen3Overrides) {
    let request = Qwen3Request {
        text,
        design: Some(params.voice_description.as_str()).filter(|d| !d.trim().is_empty()),
        speaker: params.named.as_deref(),
        language: params.language.as_deref(),
        seed: params.seed,
        clone,
    };
    let overrides = Qwen3Overrides {
        temperature: params.temperature.map(|t| t as f32),
        top_k: params.top_k,
        top_p: params.top_p.map(|p| p as f32),
        max_frames: params.max_steps,
    };
    (request, overrides)
}

/// The waveform of `text` spoken by the speech talker of `inner`, sent to `out` in pieces
/// while the talker draws its frames.
///
/// The talker draws frames on this thread.
/// The decoder runs on a thread of its own.
/// Each time it is free, it takes every frame drawn since its last decode and sends their
/// samples.
/// A piece `out` no longer takes stops the decoder, and the frame loop at its next frame.
/// The reference frames of `clone` go through the decoder first, their samples not sent.
fn stream_qwen3_tts(
    inner: &mut Qwen3TtsInner,
    text: &str,
    params: &TtsSynthParams,
    clone: Option<&ClonePrompt>,
    out: &tokio::sync::mpsc::UnboundedSender<Vec<f32>>,
) -> AnyResult<()> {
    let (request, overrides) = qwen3_request(text, params, clone);
    let reference = clone.map_or(&[][..], |c| c.reference_frames());
    let Qwen3TtsInner { tts, decoder, .. } = inner;
    let decoder: &CodecDecoder = decoder;
    std::thread::scope(|scope| {
        let (tx, rx) = std::sync::mpsc::channel::<Vec<u32>>();
        let worker = scope.spawn(move || -> AnyResult<()> {
            let mut stream = decoder.stream();
            if !reference.is_empty() {
                stream
                    .push(reference)
                    .map_err(|e| anyhow!("qwen3-tts decode: {e}"))?;
            }
            while let Ok(first) = rx.recv() {
                let mut frames = vec![first];
                frames.extend(rx.try_iter());
                let pcm = stream
                    .push(&frames)
                    .map_err(|e| anyhow!("qwen3-tts decode: {e}"))?;
                out.send(pcm)
                    .map_err(|_| anyhow!("qwen3-tts: the listener is gone"))?;
            }
            Ok(())
        });
        let spoken = tts.speak_streamed(&request, &overrides, &mut |codes| {
            tx.send(codes.to_vec())
                .map_err(|_| crate::tensor::Error::msg("the decoder stopped"))
        });
        drop(tx);
        let decoded = worker
            .join()
            .map_err(|_| anyhow!("qwen3-tts: the decoder thread panicked"))?;
        decoded?;
        let utterance = spoken.map_err(|e| anyhow!("qwen3-tts synth: {e}"))?;
        tracing::debug!("qwen3-tts: {} frames streamed", utterance.frames.len());
        Ok(())
    })
}

/// The speech talker of `state`, refused for another backend.
fn qwen3_inner(state: &mut TtsModelState) -> AnyResult<&mut Qwen3TtsInner> {
    match &mut state.backend {
        Backend::Qwen3Tts(inner) => Ok(inner),
        _ => Err(anyhow!("the model is not a speech talker")),
    }
}

/// The clone prompt of the speaker embedding `params` carries, `None` when it carries none.
fn speaker_prompt(params: &TtsSynthParams) -> Option<ClonePrompt> {
    params.speaker.clone().map(|speaker| ClonePrompt {
        speaker,
        reference: None,
    })
}

/// What a speech talker checkpoint offers a stored voice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TalkerVoice {
    /// The checkpoint speaks a voice cloned from a speaker embedding.
    pub clones: bool,
    /// The checkpoint turns a clip into a speaker embedding.
    pub encodes: bool,
    /// The width of a speaker embedding the checkpoint takes.
    pub width: usize,
    /// The checkpoint speaks a voice described in words.
    pub describes: bool,
    /// The checkpoint speaks the speakers its configuration names.
    pub names: bool,
}

/// What the speech talker checkpoint at `dir` offers a stored voice, read from its
/// configuration.
pub fn speech_talker_voice(dir: &std::path::Path) -> Result<TalkerVoice, String> {
    use crate::inference::model::qwen3_tts::config::{served_variant, speaker_rate, talker_width};
    use crate::inference::model::qwen3_tts::Variant;
    let path = dir.join("config.json");
    let root: serde_json::Value = std::fs::read_to_string(&path)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .ok_or_else(|| format!("{} cannot be read", path.display()))?;
    let variant = served_variant(&root).map_err(|e| e.to_string())?;
    Ok(TalkerVoice {
        clones: variant == Variant::Base,
        encodes: speaker_rate(&root).map_err(|e| e.to_string())?.is_some(),
        width: talker_width(&root).map_err(|e| e.to_string())?,
        describes: variant == Variant::VoiceDesign,
        names: variant == Variant::CustomVoice,
    })
}

/// The speakers the speech talker checkpoint at `dir` names, sorted by name, empty for a
/// checkpoint that names none.
pub fn speech_talker_speakers(
    dir: &std::path::Path,
) -> Result<Vec<crate::inference::model::qwen3_tts::config::NamedSpeaker>, String> {
    use crate::inference::model::qwen3_tts::config::named_speakers;
    let path = dir.join("config.json");
    let root: serde_json::Value = std::fs::read_to_string(&path)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .ok_or_else(|| format!("{} cannot be read", path.display()))?;
    Ok(named_speakers(&root))
}

/// The speaker embedding of the mono clip `samples` at `rate` hertz, by the speaker encoder
/// of the Base checkpoint of `state`.
pub fn qwen3_speaker_embedding(
    state: &mut TtsModelState,
    samples: &[f32],
    rate: u32,
) -> AnyResult<Vec<f32>> {
    qwen3_inner(state)?
        .tts
        .speaker_embedding(samples, rate)
        .map_err(|e| anyhow!("qwen3-tts speaker encoder: {e}"))
}

/// The waveform of `text` spoken in the voice `clone` by the Base checkpoint of `state`.
///
/// The language, the seed and the sampling values come from `params`.
pub fn qwen3_clone_blocking(
    state: &mut TtsModelState,
    text: &str,
    params: &TtsSynthParams,
    clone: &ClonePrompt,
) -> AnyResult<TtsResult> {
    let sample_rate = state.sample_rate;
    synthesize_qwen3_tts(qwen3_inner(state)?, sample_rate, text, params, Some(clone))
}

/// [`qwen3_clone_blocking`] sent to `out` in pieces while the talker draws its frames.
pub fn qwen3_clone_streamed(
    state: &mut TtsModelState,
    text: &str,
    params: &TtsSynthParams,
    clone: &ClonePrompt,
    out: &tokio::sync::mpsc::UnboundedSender<Vec<f32>>,
) -> AnyResult<()> {
    stream_qwen3_tts(qwen3_inner(state)?, text, params, Some(clone), out)
}

// ------------------------------------------------------------
// Internal: synthesis pipeline
// ------------------------------------------------------------

/// Speaks the prepared text `prepared`.
/// A phonemiser takes its runs, any other model its text.
fn synthesize_blocking(
    s: &mut TtsModelState,
    prepared: &crate::inference::media::speech_text::Prepared,
    params: &TtsSynthParams,
) -> AnyResult<TtsResult> {
    let text = &prepared.text();
    let sample_rate = s.sample_rate;
    match &mut s.backend {
        Backend::Parler(inner) => synthesize_parler(inner, &s.device, sample_rate, text, params),
        Backend::Piper(voice) => {
            // Piper is deterministic VITS: ignore the Parler voice-description
            // prompt; honour `seed` for reproducible noise. Defaults mirror
            // Piper's own `infer` (noise 0.667, noise_w 0.8, length 1.0).
            let opts = SynthOpts {
                seed: params.seed,
                ..SynthOpts::default()
            };
            let pcm = voice
                .tts(prepared.pieces(), opts)
                .map_err(|e| anyhow!("piper synth: {e}"))?;
            Ok(TtsResult { pcm, sample_rate })
        }
        Backend::PocketTts(inner) => {
            // Flow-matching TTS; honour `seed` for reproducible noise.
            let mut pcm = Vec::new();
            pocket_speak(inner, text, params.seed, |p| {
                pcm.extend(p);
                Ok(())
            })?;
            Ok(TtsResult { pcm, sample_rate })
        }
        Backend::Kyutai(inner) => {
            // Multilingual Delayed-Streams TTS; temp 0.6 default, `seed` reproducible.
            let entries = prepare_entries(&inner.tokenizer, text);
            let pcm = kyutai_generate(
                &inner.lm,
                &inner.depformer,
                &inner.cond,
                &inner.mimi,
                entries,
                &inner.voice,
                inner.cfg_coef,
                0.6,
                params.seed,
                &inner.ndevice,
            )
            .map_err(|e| anyhow!("kyutai synth: {e}"))?;
            Ok(TtsResult { pcm, sample_rate })
        }
        Backend::Qwen3Tts(inner) => {
            let clone = speaker_prompt(params);
            synthesize_qwen3_tts(inner, sample_rate, text, params, clone.as_ref())
        }
        Backend::StyleVocoderTts(inner) => {
            let mut pcm = Vec::new();
            style_speak(inner, prepared, params, |p| {
                pcm.extend(p);
                Ok(())
            })?;
            Ok(TtsResult { pcm, sample_rate })
        }
    }
}

fn synthesize_parler(
    s: &mut ParlerInner,
    device: &Device,
    sample_rate: u32,
    text: &str,
    params: &TtsSynthParams,
) -> AnyResult<TtsResult> {
    let device = device.clone();

    let prompt_ids = s
        .tokenizer
        .encode(text, true)
        .map_err(|e| anyhow!("tokenize prompt: {e}"))?
        .get_ids()
        .to_vec();
    let prompt = Tensor::new(prompt_ids.as_slice(), &device)?.unsqueeze(0)?;

    // Encode the voice description through the T5 encoder, but only
    // when it isn't already in the LRU. Repeated synth calls with one
    // voice hit; back-and-forth between a few alternatives stays warm
    // up to TTS_DESCRIPTION_CACHE_CAP. Saves the ~5 ms encoder pass
    // per call on mini-v1.
    let encoded = if let Some(enc) = s.description_cache.get(params.voice_description.as_str()) {
        enc
    } else {
        let description_ids = s
            .tokenizer
            .encode(params.voice_description.as_str(), true)
            .map_err(|e| anyhow!("tokenize voice description: {e}"))?
            .get_ids()
            .to_vec();
        let description = Tensor::new(description_ids.as_slice(), &device)?.unsqueeze(0)?;
        let enc = s.model.encode_description(&description)?;
        s.description_cache
            .insert(params.voice_description.clone(), enc.clone());
        enc
    };

    let sampling = s
        .model
        .generation
        .sampling(params.temperature, params.top_k, params.top_p);
    let lp = LogitsProcessor::from_sampling(params.seed, sampling);
    let limit = s.model.step_limit(prompt_ids.len());
    let max_steps = params.max_steps.map_or(limit, |asked| asked.min(limit));
    let codes = s
        .model
        .generate_with_encoded(&prompt, &encoded, lp, max_steps)?;
    // The decode_codes path expects an [bsz, codebooks, T] tensor; the
    // generate result is [codebooks, T] on CPU.
    let codes = codes.to_dtype(DType::I64)?;
    let codes = codes.unsqueeze(0)?.to_device(&device)?;
    let pcm = s.model.audio_encoder.decode_codes(&codes)?;
    // Squeeze to a 1D mono buffer. pcm shape is [1, 1, T].
    let pcm = pcm
        .flatten_all()?
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?;
    // MEMORY: bounded by the generation's codes, at most `step_limit` steps of samples.
    let pcm = pcm.to_vec1::<f32>()?;
    Ok(TtsResult { pcm, sample_rate })
}

/// The Hugging Face id a Parler load fetches: the caller's id, which the API has already
/// resolved from any alias, or the default checkpoint when the caller names none.
pub(crate) fn resolve_tts_model_id(name: Option<&str>) -> String {
    name.unwrap_or(DEFAULT_PARLER).to_string()
}

/// The checkpoint a speech request that names no model loads.
const DEFAULT_PARLER: &str = "parler-tts/parler-tts-mini-v1";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_tts_model_id_defaults_to_mini_v1() {
        // Most callers omit `model` - the default must resolve to
        // mini-v1 so the first-load experience fits in ~700 MB free.
        assert_eq!(resolve_tts_model_id(None), "parler-tts/parler-tts-mini-v1",);
    }

    #[test]
    fn resolve_tts_model_id_passes_full_hf_paths_through() {
        // Custom forks or non-Parler vendors. Full slash-form ids are
        // threaded through verbatim - no lowercasing (HF model ids
        // are case-sensitive on disk).
        assert_eq!(
            resolve_tts_model_id(Some("ylacombe/parler-tts-mini-jenny-30H")),
            "ylacombe/parler-tts-mini-jenny-30H",
        );
        assert_eq!(resolve_tts_model_id(Some("OpenSci/MyTTS")), "OpenSci/MyTTS",);
    }

    #[test]
    fn tts_synth_params_default_leaves_decoding_to_the_model() {
        // A knob the caller leaves unset is the checkpoint's to decide.
        let p = TtsSynthParams::default();
        assert_eq!(p.temperature, None);
        assert_eq!(p.top_p, None);
        assert_eq!(p.top_k, None);
        assert_eq!(p.max_steps, None);
        assert!(
            p.voice_description.to_lowercase().contains("english"),
            "default voice_description should hint at English to avoid \
             multilingual codebook drift, got: {:?}",
            p.voice_description
        );
    }

    /// A safetensors bundle with one f32 per name, so a load has something real to read.
    fn write_bundle(path: &std::path::Path, names: &[&str]) {
        let data: Vec<[u8; 4]> = (0..names.len())
            .map(|i| (i as f32 + 1.0).to_le_bytes())
            .collect();
        let tensors: Vec<_> = names
            .iter()
            .zip(&data)
            .map(|(n, d)| {
                (
                    (*n).to_string(),
                    safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![1], d)
                        .unwrap(),
                )
            })
            .collect();
        safetensors::serialize_to_file(tensors, None, path).unwrap();
    }

    /// The reporter and the token are THREAD-LOCAL scopes and the reading happens on a
    /// pooled blocking thread, so neither can be inherited: published by the request they
    /// would reach nobody, and a streaming client would be back to watching a load in
    /// silence. This pins the carry across the fan-out - the one link in the chain that can
    /// break without any compiler noticing.
    #[tokio::test]
    async fn a_watched_load_reports_the_weights_it_reads() {
        use crate::inference::serve::progress::{phase, SharedProgressFn};
        use crate::tensor::safetensors_io::SafeTensorsLoader;

        let dir = crate::test_dir("tts_watch_report");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("weights.safetensors");
        let names = ["a", "b", "c", "d"];
        write_bundle(&path, &names);

        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = seen.clone();
        let report: SharedProgressFn = std::sync::Arc::new(move |p: &str, d: usize, t: usize| {
            sink.lock().unwrap().push((p.to_string(), d, t));
        });
        let read_path = path.clone();
        watched_load(
            "test",
            LoadWatch {
                report: Some(report),
                cancel: None,
            },
            move || {
                let loader = unsafe { SafeTensorsLoader::multi(&[&read_path]) }
                    .map_err(|e| anyhow!("{e}"))?;
                for n in names {
                    loader.load(n).map_err(|e| anyhow!("{e}"))?;
                }
                Ok(())
            },
        )
        .await
        .expect("a nominal load succeeds");

        let got = seen.lock().unwrap().clone();
        assert_eq!(
            got,
            vec![
                (phase::LOAD_MODEL.to_string(), 1, 4),
                (phase::LOAD_MODEL.to_string(), 2, 4),
                (phase::LOAD_MODEL.to_string(), 3, 4),
                (phase::LOAD_MODEL.to_string(), 4, 4),
            ],
            "the weights a TTS backend reads must be counted into the watch it was given"
        );
        // And the scopes are torn down: these threads are handed to the next request, and a
        // reporter left behind would send its counts into a channel that belongs to nobody.
        assert!(crate::inference::serve::progress::scoped::current().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A watched load hands back the formats the projections it built are held in.
    #[tokio::test]
    async fn a_watched_load_names_the_formats_of_its_projections() {
        use crate::tensor::{layer::Linear, DType, Tensor};
        let (_, formats) = watched_load("test", LoadWatch::default(), || {
            Linear::new(Tensor::zeros((2, 2), DType::F16)?, None)?;
            Linear::new(Tensor::zeros((2, 2), DType::F32)?, None)?;
            Ok(())
        })
        .await
        .expect("a nominal load succeeds");
        assert_eq!(formats.as_deref(), Some("f16+f32"));
    }

    /// A client that leaves during a load must not leave the checkpoint arriving for
    /// nobody - the card would then be claimed on behalf of a request that has gone, and
    /// the next one told it was busy.
    #[tokio::test]
    async fn a_watched_load_stops_when_its_token_fires() {
        use crate::inference::serve::cancel::CancelToken;
        use crate::tensor::safetensors_io::SafeTensorsLoader;

        let dir = crate::test_dir("tts_watch_cancel");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("weights.safetensors");
        let names = ["a", "b", "c", "d"];
        write_bundle(&path, &names);

        let token = CancelToken::new();
        token.cancel(); // the stream was dropped before the load got a thread
        let read_path = path.clone();
        let err = watched_load(
            "test",
            LoadWatch {
                report: None,
                cancel: Some(token),
            },
            move || {
                let loader = unsafe { SafeTensorsLoader::multi(&[&read_path]) }
                    .map_err(|e| anyhow!("{e}"))?;
                for n in names {
                    loader.load(n).map_err(|e| anyhow!("{e}"))?;
                }
                Ok(())
            },
        )
        .await
        .expect_err("an abandoned load must refuse")
        .to_string();
        assert!(err.contains("cancelled"), "an error that says why: {err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod qwen3_tts_tests {
    use super::*;

    /// A checkpoint directory whose configuration lists English and French, of `variant`.
    fn talker_config_dir(tag: &str, variant: &str) -> std::path::PathBuf {
        let dir = crate::inference::generic_transformer::class_load::tests::scratch(tag);
        let mut root = crate::inference::load::hf_config::tests::speech_config();
        root["tts_model_type"] = serde_json::json!(variant);
        for (k, v) in [
            ("tts_bos_token_id", 13),
            ("tts_eos_token_id", 14),
            ("tts_pad_token_id", 15),
        ] {
            root[k] = serde_json::json!(v);
        }
        let t = &mut root["talker_config"];
        for (i, k) in [
            "codec_pad_id",
            "codec_bos_id",
            "codec_eos_token_id",
            "codec_think_id",
            "codec_nothink_id",
            "codec_think_bos_id",
            "codec_think_eos_id",
        ]
        .into_iter()
        .enumerate()
        {
            t[k] = serde_json::json!(30 + i);
        }
        t["codec_language_id"] = serde_json::json!({"english": 37, "french": 38});
        t["max_position_embeddings"] = serde_json::json!(64);
        std::fs::write(dir.join("config.json"), root.to_string()).unwrap();
        dir
    }

    #[test]
    fn a_language_resolves_to_a_name_the_checkpoint_lists() {
        let dir = talker_config_dir("language", "voice_design");
        let resolve = |l: Option<&str>| speech_talker_language(&dir, l);
        assert_eq!(resolve(None), Ok(None));
        assert_eq!(resolve(Some("Auto")), Ok(None));
        assert_eq!(resolve(Some("fr")), Ok(Some("french".to_string())));
        assert_eq!(resolve(Some("en-GB")), Ok(Some("english".to_string())));
        assert_eq!(resolve(Some("French")), Ok(Some("french".to_string())));
        let refused = resolve(Some("de")).unwrap_err();
        assert!(
            refused.contains("'de'") && refused.contains("en (english), fr (french)"),
            "{refused}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_checkpoint_of_another_variant_is_refused_by_name() {
        let dir = talker_config_dir("variant", "other_variant");
        let refused = speech_talker_language(&dir, None).unwrap_err();
        assert!(refused.contains("other_variant"), "{refused}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A CustomVoice checkpoint names its speakers, and no other variant does.
    #[test]
    fn a_custom_voice_checkpoint_names_its_speakers() {
        let dir = talker_config_dir("named_voices", "custom_voice");
        let path = dir.join("config.json");
        let mut root: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        root["talker_config"]["spk_id"] = serde_json::json!({"bob": 39, "Alice": 29});
        std::fs::write(&path, root.to_string()).unwrap();
        let voice = speech_talker_voice(&dir).unwrap();
        assert!(voice.names && !voice.describes && !voice.clones);
        let speakers = speech_talker_speakers(&dir).unwrap();
        let names: Vec<&str> = speakers.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["Alice", "bob"]);
        assert!(speakers.iter().all(|s| s.dialect.is_none()));
        let _ = std::fs::remove_dir_all(&dir);
        let dir = talker_config_dir("described_voices", "voice_design");
        let voice = speech_talker_voice(&dir).unwrap();
        assert!(voice.describes && !voice.names);
        assert!(speech_talker_speakers(&dir).unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The waveform of `text` designed by `design`, drawn with `seed`.
    fn speak(state: &mut TtsModelState, text: &str, design: &str, seed: u64) -> TtsResult {
        let params = TtsSynthParams {
            voice_description: design.to_string(),
            seed,
            language: Some("english".to_string()),
            ..TtsSynthParams::default()
        };
        let prepared = crate::inference::media::speech_text::prepare(
            text,
            crate::inference::media::speech_text::lexicon(),
        );
        synthesize_blocking(state, &prepared, &params).unwrap()
    }

    /// The published checkpoint speaks the fixture text at its rate, gives the same samples for
    /// the same request, and other samples for another description.
    #[test]
    #[cfg_attr(
        not(feature = "model-tests"),
        ignore = "needs a checkpoint in the model store"
    )]
    fn the_published_speech_talker_speaks_a_described_voice() {
        let Some(dir) = crate::inference::load::hf_config::tests::speech_snapshot() else {
            eprintln!("the published checkpoint is not in the test store");
            return;
        };
        let mut state = load_qwen3_tts_blocking(&dir).unwrap();
        let frame_samples = match &state.backend {
            Backend::Qwen3Tts(q) => {
                eprintln!(
                    "talker cache of {} rows, layers {:?}",
                    q.tts.talker.context(),
                    q.tts.placement()
                );
                q.decoder.config().frame_samples
            }
            _ => unreachable!("the checkpoint loads the speech talker"),
        };
        let text = "Hello, this is a short test.";
        let design = "A calm young woman with a warm, clear voice.";
        let t0 = std::time::Instant::now();
        let a = speak(&mut state, text, design, 7);
        let took = t0.elapsed().as_secs_f64();
        let seconds = a.pcm.len() as f64 / a.sample_rate as f64;
        eprintln!(
            "{} samples at {} Hz: {seconds:.2} s of speech in {took:.2} s",
            a.pcm.len(),
            a.sample_rate
        );
        assert_eq!(a.pcm.len() % frame_samples, 0);
        assert!((1.0..10.0).contains(&seconds), "{seconds} s");
        let b = speak(&mut state, text, design, 7);
        assert_eq!(a.pcm, b.pcm);
        let other = speak(&mut state, text, "An old man with a deep, rough voice.", 7);
        assert_ne!(a.pcm, other.pcm);
    }

    #[test]
    fn a_base_checkpoint_without_a_speaker_encoder_config_is_served() {
        let dir = talker_config_dir("base_variant", "base");
        assert_eq!(
            speech_talker_language(&dir, Some("fr")),
            Ok(Some("french".to_string()))
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The voice design checkpoint speaks a sentence from a description.
    /// The Base checkpoint then speaks 3 other sentences in that voice in the in-context mode,
    /// and the same 3 from its speaker embedding only.
    /// The 7 waveforms are written as WAV files with an index, for the ear.
    #[test]
    #[cfg_attr(
        not(feature = "model-tests"),
        ignore = "needs both published checkpoints in the test store"
    )]
    fn a_designed_voice_is_cloned_by_the_base_checkpoint() {
        use crate::inference::load::hf_config::tests::{speech_snapshot, speech_snapshot_of};
        use crate::inference::model::qwen3_tts::Reference;
        let (Some(design_dir), Some(base_dir)) = (
            speech_snapshot(),
            speech_snapshot_of("models--Qwen--Qwen3-TTS-12Hz-1.7B-Base"),
        ) else {
            eprintln!("a published checkpoint is not in the test store");
            return;
        };
        let out =
            crate::inference::generic_transformer::class_load::tests::scratch("clone-renders");
        let design = "A calm young woman with a warm, clear voice.";
        let spoken = "Good morning, I will read you the news of the day.";
        let texts = [
            "The weather stays mild until the end of the week.",
            "Please close the door quietly when you leave the room.",
            "Numbers like twelve and forty two are easy to say.",
        ];
        let params = TtsSynthParams {
            voice_description: design.to_string(),
            seed: 7,
            language: Some("english".to_string()),
            ..TtsSynthParams::default()
        };
        let mut index = Vec::new();
        let mut write = |name: &str, pcm: &[f32], rate: u32, line: String| {
            std::fs::write(
                out.join(name),
                crate::inference::media::audio_io::write_wav(pcm, rate),
            )
            .unwrap();
            index.push(format!("{name}\t{line}"));
        };
        let t0 = std::time::Instant::now();
        let (frames, pcm, rate, design_blocks) = {
            let mut state = load_qwen3_tts_blocking(&design_dir).unwrap();
            let rate = state.sample_rate;
            let inner = qwen3_inner(&mut state).unwrap();
            let (request, overrides) = qwen3_request(spoken, &params, None);
            let frames = inner.tts.speak(&request, &overrides).unwrap();
            let pcm = inner.decoder.decode(&frames).unwrap();
            (frames, pcm, rate, inner.blocks)
        };
        eprintln!(
            "designed {} frames in {:.1} s, blocks {design_blocks:?}",
            frames.len(),
            t0.elapsed().as_secs_f64()
        );
        write(
            "0-design.wav",
            &pcm,
            rate,
            format!("voice design\tdescription: {design}\ttext: {spoken}"),
        );
        let mut state = load_qwen3_tts_blocking(&base_dir).unwrap();
        let base_blocks = qwen3_inner(&mut state).unwrap().blocks;
        eprintln!("base blocks {base_blocks:?}");
        let speaker = qwen3_speaker_embedding(&mut state, &pcm, rate).unwrap();
        eprintln!(
            "speaker embedding of {} values, norm {:.3}",
            speaker.len(),
            speaker.iter().map(|x| x * x).sum::<f32>().sqrt()
        );
        let in_context = ClonePrompt {
            speaker: speaker.clone(),
            reference: Some(Reference {
                text: spoken.to_string(),
                frames: frames.clone(),
            }),
        };
        let speaker_only = ClonePrompt {
            speaker,
            reference: None,
        };
        let clone_params = TtsSynthParams {
            voice_description: String::new(),
            ..params.clone()
        };
        for (mode, clone) in [("in-context", &in_context), ("speaker-only", &speaker_only)] {
            for (i, text) in texts.iter().enumerate() {
                let t = std::time::Instant::now();
                let got = qwen3_clone_blocking(&mut state, text, &clone_params, clone).unwrap();
                let seconds = got.pcm.len() as f64 / got.sample_rate as f64;
                eprintln!(
                    "{mode} {i}: {seconds:.2} s of speech in {:.1} s",
                    t.elapsed().as_secs_f64()
                );
                assert!((1.0..20.0).contains(&seconds), "{seconds} s");
                write(
                    &format!("{}-{mode}.wav", i + 1),
                    &got.pcm,
                    got.sample_rate,
                    format!("clone {mode}\tfrom 0-design.wav\ttext: {text}"),
                );
            }
        }
        std::fs::write(out.join("index.txt"), index.join("\n") + "\n").unwrap();
        eprintln!("renders in {}", out.display());
    }
}

#[cfg(all(test, feature = "audio"))]
mod placement_probe {
    use super::*;

    /// The large checkpoint's placement demand and the text encoder's time on the host.
    /// Reads the checkpoint from the hub cache that the environment names.
    #[test]
    #[cfg_attr(
        not(feature = "model-tests"),
        ignore = "needs the large checkpoint in the hub cache"
    )]
    fn the_large_checkpoint_places_its_decoder_and_codec_on_a_card() {
        let repo = hf_hub::Cache::from_env().model("parler-tts/parler-tts-large-v1".to_string());
        let (Some(config), Some(index)) = (
            repo.get("config.json"),
            repo.get("model.safetensors.index.json"),
        ) else {
            return;
        };
        let json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(index).unwrap()).unwrap();
        let mut parts: Vec<String> = json["weight_map"]
            .as_object()
            .unwrap()
            .values()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        parts.sort();
        parts.dedup();
        let paths: Vec<std::path::PathBuf> = parts.iter().map(|p| repo.get(p).unwrap()).collect();
        let config: Config =
            serde_json::from_str(&std::fs::read_to_string(config).unwrap()).unwrap();
        let gb = |b: u64| b as f64 / 1e9;
        let all = parler_weights_bytes(&paths, false).unwrap();
        let card = parler_weights_bytes(&paths, true).unwrap();
        let (total, _) =
            crate::inference::place::runtime_demand::safetensors_f32_split(&paths, |_| true)
                .unwrap();
        let (encoder, _) =
            crate::inference::place::runtime_demand::safetensors_f32_split(&paths, is_text_encoder)
                .unwrap();
        let dec = &config.decoder;
        let reserve = crate::inference::place::runtime_demand::transformer_work_reserve(
            card,
            dec.max_position_embeddings,
            dec.hidden_size,
            dec.num_attention_heads,
            dec.ffn_dim,
        );
        let kv = 2
            * dec.num_hidden_layers as u64
            * dec.hidden_size as u64
            * dec.max_position_embeddings as u64
            * 4;
        eprintln!(
            "large: file in F32 {:.2} GB, text encoder {:.2} GB, card with F32 decoder {:.2} GB, \
             card with F16 decoder {:.2} GB, reserve {:.2} GB, self-attention cache at the \
             longest utterance {:.2} GB, demand {:.2} GB",
            gb(total),
            gb(encoder),
            gb(all),
            gb(card),
            gb(reserve),
            gb(kv),
            gb(card + reserve)
        );
        // The text encoder on the host, F32.
        let vb = unsafe { VarBuilder::from_files(&paths, DType::F32, &Device::Cpu).unwrap() };
        let t0 = std::time::Instant::now();
        let mut model = crate::inference::model::t5::encoder::T5EncoderModel::load(
            vb.pp("text_encoder"),
            &config.text_encoder,
        )
        .unwrap();
        eprintln!("text encoder load {:?}", t0.elapsed());
        let ids: Vec<u32> = (0..32).map(|i| 5 + i as u32).collect();
        let ids = Tensor::new(ids.as_slice(), &Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        for run in 0..3 {
            let t = std::time::Instant::now();
            let out = model.forward(&ids).unwrap();
            eprintln!("text encoder run {run}: {:?} {:?}", t.elapsed(), out.dims());
        }
    }
}
