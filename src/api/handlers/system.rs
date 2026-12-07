//! System/ops endpoints: health, devices, distributed stats, multi-device
//! config, layer perf, inflight status and speculative-draft attach.

use super::*;

pub(crate) async fn health_check(
    state: axum::extract::State<APIServer>,
) -> Json<serde_json::Value> {
    // Cheap status snapshot: how many models the server has warm,
    // uptime in seconds, and the build version. Useful for k8s
    // readiness probes + simple monitoring dashboards that hit /health
    // periodically. The full Stats line goes to logs every 10s; this
    // endpoint just exposes the most relevant counters.
    //
    // `loaded_models` counts ALL engines that are currently warm:
    // text LLMs (state.engines is a Vec, one entry per loaded LLM)
    // plus image / audio (ASR) / TTS (each engine holds 0 or 1).
    // Pre-fix this only counted LLMs, so a server with Z-Image
    // loaded reported loaded_models=0 - misleading for k8s probes
    // that bound a "ready" threshold to that count.
    let llm_count = state.engines.read().await.len();
    // A family that is not compiled holds nothing, which is the honest answer here and
    // keeps the readiness count adding up rather than needing a second shape.
    #[cfg(feature = "image")]
    let image_loaded = state.image_engine.is_loaded().await;
    #[cfg(not(feature = "image"))]
    let image_loaded = false;
    #[cfg(feature = "audio")]
    let audio_loaded = state.audio_engine.is_loaded().await;
    #[cfg(not(feature = "audio"))]
    let audio_loaded = false;
    #[cfg(feature = "audio")]
    let tts_loaded = state.tts_engine.is_loaded().await;
    #[cfg(not(feature = "audio"))]
    let tts_loaded = false;
    let loaded_models =
        llm_count + usize::from(image_loaded) + usize::from(audio_loaded) + usize::from(tts_loaded);
    let uptime_s = SERVER_START
        .get()
        .map(|s| s.elapsed().as_secs())
        .unwrap_or(0);
    Json(serde_json::json!({
        "status": "healthy",
        "service": "loken",
        "version": crate::stamp::version(),
        "time": crate::timestamp::now_rfc3339(),
        "uptime_seconds": uptime_s,
        "loaded_models": loaded_models,
        // Per-engine breakdown so clients can tell WHICH modality
        // is warm without separately probing /api/show.
        "loaded": {
            "llms": llm_count,
            "image": image_loaded,
            "audio": audio_loaded,
            "tts":   tts_loaded,
        },
    }))
}

/// Process-wide start time, set once on first server startup so the
/// /health endpoint can report uptime. `OnceLock` keeps it lock-free
/// after the first set.
pub(crate) static SERVER_START: std::sync::OnceLock<std::time::Instant> =
    std::sync::OnceLock::new();

/// Observability: snapshot of in-flight + queued requests by priority.
/// Useful for diagnosing why a request is waiting.
pub(crate) async fn inflight_status(
    State(state): State<APIServer>,
) -> Json<crate::api::gate::GateSnapshot> {
    Json(crate::api::gate::snapshot_of(&state.gates().await).await)
}

#[derive(Debug, Deserialize)]
pub(crate) struct DraftAttachRequest {
    /// The target model that should receive the draft attachment. Must be
    /// loaded before this call.
    target: String,
    /// Draft model id. Tokenizer must match the target's exactly.
    draft: String,
    /// CUDA device index for the draft. If omitted, the fastest card.
    #[serde(default)]
    device_index: Option<usize>,
}

#[derive(Debug, Serialize)]
pub(crate) struct DraftAttachResponse {
    target: String,
    draft: String,
    target_vocab: usize,
    draft_vocab: usize,
    tokenizer_fp_match: bool,
    status: &'static str,
}

#[derive(serde::Deserialize)]
pub(crate) struct PipelineTailRequest {
    pub model: String,
    pub from: usize,
    pub to: usize,
    /// The node running the layers after `to`, as `host:port`; absent for the final segment.
    #[serde(default)]
    pub next: Option<String>,
    /// The context window the head serves, which the segment must be able to hold.
    #[serde(default)]
    pub context: Option<usize>,
}

#[derive(serde::Serialize)]
pub(crate) struct PipelineTailResponse {
    pub port: u16,
}

/// Run this node as one segment of a pipeline for a model, serving layers `[from, to)` and relaying
/// to `next` when it is not the final segment. The head calls this when the cluster's auto-tune
/// decides a split pays; the reply carries the wire port the upstream connects its link to. Not an
/// operator endpoint - it is the cluster talking to itself.
pub(crate) async fn pipeline_tail_start(
    State(state): State<APIServer>,
    Json(req): Json<PipelineTailRequest>,
) -> Result<Json<PipelineTailResponse>, ApiError> {
    if state.cluster_handle().is_none() {
        return Err(ApiError::NotFound("this node is in no cluster".into()));
    }
    validate_model_id(&req.model)?;
    let name = normalize_model_id(&req.model);
    let next = match req.next.as_deref() {
        Some(s) => Some(
            s.parse::<std::net::SocketAddr>()
                .map_err(|e| ApiError::Validation(format!("bad next address {s}: {e}")))?,
        ),
        None => None,
    };
    // Without a secret no handshake proves the next segment, so it must be a known peer.
    if let Some(next) = next {
        if crate::distributed::cluster_auth::current().is_none()
            && !state.is_peer_address(next.ip()).await
        {
            return Err(ApiError::Validation(format!(
                "next address {next} is no peer of this cluster"
            )));
        }
    }
    let port = state
        .become_pipeline_tail(&name, req.from, req.to, next, req.context)
        .await
        .map_err(ApiError::Internal)?;
    Ok(Json(PipelineTailResponse { port }))
}

#[derive(serde::Deserialize)]
pub(crate) struct ClusterMeasureRequest {
    pub model: String,
}

#[derive(serde::Serialize)]
pub(crate) struct ClusterMeasureResponse {
    pub card_ms: f64,
    pub host_ms: f64,
    pub card_bytes: u64,
}

/// Measure what a layer of a model costs on this node, from a sample of its layers when the model
/// is not loaded here, and publish it to the cluster. A head asks this of every peer it has no
/// cost for before it plans a cut. Not an operator endpoint - it is the cluster talking to itself.
pub(crate) async fn cluster_measure(
    State(state): State<APIServer>,
    Json(req): Json<ClusterMeasureRequest>,
) -> Result<Json<ClusterMeasureResponse>, ApiError> {
    validate_model_id(&req.model)?;
    let name = normalize_model_id(&req.model);
    let (card_ms, host_ms, card_bytes) = state
        .measure_model(&name)
        .await
        .map_err(ApiError::Internal)?;
    Ok(Json(ClusterMeasureResponse {
        card_ms,
        host_ms,
        card_bytes,
    }))
}

#[derive(serde::Deserialize)]
pub(crate) struct ClusterPrefillRequest {
    pub model: String,
    /// The prompt as the asking instance formatted it, which this one tokenizes alike.
    pub prompt: String,
}

/// Read a prompt for another instance serving the same model and answer its KV cache, which
/// that instance imports and decodes from.
/// An instance that accepts the streamed answer hears the reading as it goes, then the cache.
pub(crate) async fn cluster_prefill(
    State(state): State<APIServer>,
    headers: axum::http::HeaderMap,
    Json(req): Json<ClusterPrefillRequest>,
) -> Result<axum::response::Response, ApiError> {
    use crate::distributed::prefill_stream::{self, Record};
    validate_model_id(&req.model)?;
    let name = normalize_model_id(&req.model);
    let streamed = headers
        .get_all(axum::http::header::ACCEPT)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .any(prefill_stream::accepted);
    if !streamed {
        let bytes = state
            .read_prompt_for_peer(&name, &req.prompt, None)
            .await
            .map_err(ApiError::Internal)?;
        return axum::response::Response::builder()
            .header(axum::http::header::CONTENT_TYPE, "application/octet-stream")
            .body(axum::body::Body::from(bytes))
            .map_err(|e| ApiError::Internal(e.to_string()));
    }
    let probe = Arc::new(crate::request_metrics::RequestProbe::default());
    let heard = Arc::clone(&probe);
    let body = async_stream::stream! {
        let read = state.read_prompt_for_peer(&name, &req.prompt, Some(heard));
        tokio::pin!(read);
        let mut tick = tokio::time::interval(crate::api::request_figures::PREFILL_REPORT_PERIOD);
        let mut told = (0, 0);
        let last = loop {
            let read = tokio::select! {
                read = &mut read => Some(read),
                _ = tick.tick() => None,
            };
            if let Some(read) = read {
                break read;
            }
            let (done, total) = probe.prefill();
            if total > 0 && (done, total) != told {
                told = (done, total);
                let record = Record::Progress { done, total };
                yield Ok::<_, std::io::Error>(prefill_stream::line(&record));
            }
        };
        match last {
            Ok(bytes) => {
                let handover = bytes.len() as u64;
                yield Ok(prefill_stream::line(&Record::Handover { handover }));
                yield Ok(bytes);
            }
            Err(error) => yield Ok(prefill_stream::line(&Record::Error { error })),
        }
    };
    axum::response::Response::builder()
        .header(axum::http::header::CONTENT_TYPE, prefill_stream::MEDIA_TYPE)
        .body(axum::body::Body::from_stream(body))
        .map_err(|e| ApiError::Internal(e.to_string()))
}

/// Attach a speculative draft model to a target. Validates that the ordinary
/// vocabularies agree and that every id the draft answers is a row of the
/// target's logits before the attach succeeds; otherwise the call returns an
/// error and the target is left untouched.
pub(crate) async fn draft_attach(
    State(state): State<APIServer>,
    Json(request): Json<DraftAttachRequest>,
) -> Result<Json<DraftAttachResponse>, ApiError> {
    validate_model_id(&request.target)?;
    validate_model_id(&request.draft)?;
    let target_name = state.served_model_id(&request.target).await;
    let draft_name = state.served_model_id(&request.draft).await;

    if let Some(refusal) = state.companion_refusal(&draft_name).await {
        return Err(ApiError::NotFound(refusal));
    }

    // Confirm target is loaded.
    let target_engine = state
        .get_engine(&target_name)
        .await
        .map_err(|_| ApiError::NotFound(format!("Target model '{}' not loaded", target_name)))?;
    let target_fp = target_engine
        .tokenizer_fingerprint()
        .await
        .ok_or_else(|| ApiError::Internal("Target model has no tokenizer".into()))?;
    let target_vocab = target_engine.vocab_size().await.unwrap_or(0);

    // The draft runs a step per drafted token, so it goes on the fastest card unless the
    // caller names one.
    let draft_device_idx = request
        .device_index
        .or_else(|| crate::inference::place::room::fastest_card("llm"));

    // Build a fresh engine for the draft, loaded on the chosen device.
    let mut draft_config = state.config_for_model(&draft_name);
    draft_config.device_index = draft_device_idx;
    // Force CUDA-only on the draft device (no multi-GPU split for the draft).
    draft_config.disable_arc_layers = true;
    let draft_engine = Arc::new(LlmEngine::with_config(draft_config));
    if let Err(e) = draft_engine.load_model().await {
        return Err(ApiError::Internal(format!("Draft load failed: {}", e)));
    }
    let draft_fp = draft_engine
        .tokenizer_fingerprint()
        .await
        .ok_or_else(|| ApiError::Internal("Draft model has no tokenizer".into()))?;
    let draft_vocab = draft_engine.vocab_size().await.unwrap_or(0);

    let fp_match = crate::inference::engine::llm_engine::can_draft(
        target_fp,
        target_vocab,
        draft_fp,
        draft_vocab,
    );
    if !fp_match {
        // Drop the draft engine's resources before erroring out.
        let _ = draft_engine.unload().await;
        return Err(ApiError::Validation(format!(
            "Tokenizer fingerprint mismatch: target {} (vocab {}) vs draft {} (vocab {}). \
             Speculative decoding requires the same ordinary vocabulary, and no more \
             logits on the draft than on the target.",
            target_fp, target_vocab, draft_fp, draft_vocab
        )));
    }

    let target_on_host = target_engine
        .layers_on_host_and_cards()
        .await
        .is_some_and(|(host, _)| host);
    let drafter_on_card = draft_engine
        .layers_on_host_and_cards()
        .await
        .is_some_and(|(_, card)| card);
    if !crate::inference::engine::llm_engine::placement_can_pay(target_on_host, drafter_on_card) {
        let _ = draft_engine.unload().await;
        return Err(ApiError::Validation(format!(
            "No card has room for the draft '{draft_name}', and a draft on the host cannot \
             speed up '{target_name}', which is held on the cards."
        )));
    }

    target_engine
        .attach_drafter(draft_name.clone(), draft_engine)
        .await;

    info!(
        "✅ Draft '{}' attached to '{}' (vocab={}, fp_match={})",
        draft_name, target_name, target_vocab, fp_match
    );

    Ok(Json(DraftAttachResponse {
        target: target_name,
        draft: draft_name,
        target_vocab,
        draft_vocab,
        tokenizer_fp_match: fp_match,
        status: "attached",
    }))
}

#[derive(Debug, Deserialize)]
pub(crate) struct DraftDetachRequest {
    target: String,
}

pub(crate) async fn draft_detach(
    State(state): State<APIServer>,
    Json(request): Json<DraftDetachRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    validate_model_id(&request.target)?;
    let target_name = state.served_model_id(&request.target).await;
    let target_engine = state
        .get_engine(&target_name)
        .await
        .map_err(|_| ApiError::NotFound(format!("Target '{}' not loaded", target_name)))?;
    let detached = target_engine.detach_drafter().await;
    if let Some(draft_id) = detached {
        info!("Draft '{}' detached from '{}'", draft_id, target_name);
        Ok(Json(
            serde_json::json!({"target": target_name, "detached": draft_id}),
        ))
    } else {
        Ok(Json(
            serde_json::json!({"target": target_name, "detached": null}),
        ))
    }
}

pub(crate) async fn draft_status(State(state): State<APIServer>) -> Json<serde_json::Value> {
    let engines = state.engines.read().await;
    let mut pairs = Vec::new();
    for entry in engines.iter() {
        if let Some(draft) = entry.engine.drafter_id() {
            pairs.push(serde_json::json!({
                "target": entry.model_id,
                "draft": draft,
                "draft_length": entry.engine.draft_length(),
            }));
        }
    }
    Json(serde_json::json!({"pairs": pairs}))
}

/// Where a decode step's time goes, by layer: what issuing each layer costs on the
/// calling thread, which is what tells a layer that dispatches to a card from one that
/// runs on the host. Recorded only while measurement is on, since the stage timers it
/// shares the switch with synchronise with the device.
///
/// `?enable=1` switches measurement on and zeroes the counters, `?enable=0` switches it
/// off; the reply says whether it is on. Layers recorded without a model name belong to
/// the resident text model, and are named after it here so a reader never sees a blank.
/// `model=<name>` keeps one model's layers, `sort=tps` orders them fastest first.
pub(crate) async fn layer_performance_endpoint(
    State(state): State<APIServer>,
    Query(params): Query<std::collections::HashMap<String, String>>,
) -> Json<serde_json::Value> {
    use crate::inference::place::layer_perf::{global_tracker, stages};
    match params.get("enable").map(String::as_str) {
        Some("1") => {
            global_tracker().reset();
            stages::reset();
            stages::set_enabled(true);
        }
        Some("0") => stages::set_enabled(false),
        _ => {}
    }
    let resident = state
        .engines
        .read()
        .await
        .first()
        .map(|e| e.model_id.clone())
        .unwrap_or_default();
    let mut metrics = global_tracker().get_metrics();
    for l in &mut metrics {
        if l.model_name.is_empty() {
            l.model_name = resident.clone();
        }
    }
    let mut filtered: Vec<_> = match params.get("model") {
        Some(name) => metrics
            .into_iter()
            .filter(|l| &l.model_name == name)
            .collect(),
        None => metrics,
    };
    if matches!(params.get("sort").map(String::as_str), Some("tps")) {
        filtered.sort_by(|a, b| {
            b.tokens_per_second
                .partial_cmp(&a.tokens_per_second)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }
    Json(serde_json::json!({
        "measuring": stages::enabled(),
        "layers": layers_to_json(&filtered),
    }))
}

/// Where a decode step's time goes, by stage.
///
/// `?enable=1` switches the measurement on and zeroes it, `?enable=0` switches it off.
/// It is off by default because each stage boundary synchronises with the device: that is
/// what makes the numbers real, and what makes them too expensive to leave running.
pub(crate) async fn stage_performance_endpoint(
    Query(params): Query<std::collections::HashMap<String, String>>,
) -> Json<serde_json::Value> {
    use crate::inference::place::layer_perf::stages;
    use crate::inference::stage_prof::{stage_prof_enable, stage_prof_snapshot};
    let experts = crate::inference::expert_counters::global();
    match params.get("enable").map(String::as_str) {
        Some("1") => {
            stages::reset();
            stages::set_enabled(true);
            stage_prof_enable(true);
            experts.enable(true);
        }
        Some("0") => {
            stages::set_enabled(false);
            stage_prof_enable(false);
            experts.enable(false);
        }
        _ => {}
    }
    let counted = experts.report();
    let ws_cover_71 = experts.coverage(71);
    let (expert_hits, expert_misses) = (counted.hits, counted.misses);
    let ws_cover_120 = experts.coverage(120);
    // The stages a model names through the stage profile, beside the generic tracker.
    let offload_total: u64 = stage_prof_snapshot().iter().map(|(_, ns, _)| *ns).sum();
    let offload_stages: Vec<serde_json::Value> = stage_prof_snapshot()
        .iter()
        .map(|(name, ns, n)| {
            serde_json::json!({
                "stage": name,
                "total_us": ns / 1000,
                "share": if offload_total > 0 { *ns as f64 / offload_total as f64 } else { 0.0 },
                "calls": n,
            })
        })
        .collect();
    let prediction = serde_json::json!({
        "routed_again": counted.routed_again, "decoded_routed": counted.decoded_routed,
        "read_for_compute": counted.read_for_compute, "read_for_ahead": counted.read_for_ahead,
        "routed": counted.guess_routed, "named": counted.guess_named,
        "unkept": counted.guess_unkept, "unkept_named": counted.guess_unkept_named,
        "host_bytes": counted.host_bytes, "tier_pairs": counted.tier_pairs,
        "never_kept": counted.never_kept, "left_at_prompt": counted.left_at_prompt,
        "left_at_decode": counted.left_at_decode, "missed_ahead": counted.missed_ahead,
        "absent_kept": counted.absent_kept, "absent_missed": counted.absent_missed,
        "absent_ahead": counted.absent_ahead,
        "replaced": counted.replaced, "skipped": counted.skipped,
    });
    let (sums, calls) = stages::snapshot();
    // The share is against the stages that partition a layer-call; the two nested inside
    // the expert block are reported beside them, not counted twice.
    let total: u64 = sums.iter().take(stages::PARTITION).map(|(_, v)| *v).sum();
    Json(serde_json::json!({
        "enabled": stages::enabled(),
        "layer_calls": calls,
        "total_us": total,
        "offload_total_us": offload_total / 1000,
        "offload_stages": offload_stages,
        "working_set_per_layer": counted.working_set,
        "ws_coverage_top71": ws_cover_71,
        "expert_hits": expert_hits,
        "expert_misses": expert_misses,
        "expert_card_pairs": counted.card_pairs.iter()
            .map(|&(card, pairs)| serde_json::json!({ "card": card, "pairs": pairs })).collect::<Vec<_>>(),
        "expert_hit_rate": if expert_hits + expert_misses > 0 { expert_hits as f64 / (expert_hits + expert_misses) as f64 } else { 0.0 },
        "ws_coverage_top120": ws_cover_120,
        "prediction": prediction,
        "host_tier_trace": experts.take_trace(),
        "host_fast_calls": stages::host_paths().0,
        "host_rejects": stages::host_paths().1.iter()
            .map(|(k, v)| serde_json::json!({ "cause": k, "calls": v })).collect::<Vec<_>>(),
        "topk_fast_calls": stages::topk_paths().0,
        "topk_slow_calls": stages::topk_paths().1,
        "stages": sums.iter().map(|(name, us)| serde_json::json!({
            "stage": name,
            "total_us": us,
            "share": if total > 0 { *us as f64 / total as f64 } else { 0.0 },
            "us_per_layer_call": if calls > 0 { *us as f64 / calls as f64 } else { 0.0 },
        })).collect::<Vec<_>>(),
    }))
}

/// Pure transform from in-process LayerPerformance records to the wire
/// JSON shape consumed by the GUI's LayerPerfRecord deserializer.
/// Extracted so a unit test can pin the schema without spinning up axum.
/// The runtime that drives a device: the backend a measurement names, where `type` keeps the
/// device class (a card of either vendor is `CUDA` there).
fn backend_of(d: &crate::distributed::ComputeDevice) -> &'static str {
    use crate::distributed::DeviceType;
    match d.device_type {
        #[cfg(feature = "gpu")]
        DeviceType::Cuda if crate::tensor::gpu_runtime::is_nvidia_ordinal(d.id) => "cuda",
        DeviceType::Cuda => "rocm",
        DeviceType::Cpu => "cpu",
        DeviceType::IntelArc | DeviceType::IntelXe => "opencl",
        DeviceType::Metal => "metal",
        DeviceType::Remote => "remote",
    }
}

fn layers_to_json(
    metrics: &[crate::inference::place::layer_perf::LayerPerformance],
) -> Vec<serde_json::Value> {
    metrics
        .iter()
        .map(|l| {
            serde_json::json!({
                "layer_idx": l.layer_idx,
                "device_type": l.device_type,
                "model_name": l.model_name,
                "total_duration_ms": l.total_duration.as_secs_f64() * 1000.0,
                "token_count": l.token_count,
                "avg_ms_per_token": l.avg_ms_per_token,
                "tokens_per_second": l.tokens_per_second,
                "early_exit_count": l.early_exit_count,
            })
        })
        .collect()
}

/// List available compute devices with detailed availability status
pub(crate) async fn list_devices(
    State(state): State<APIServer>,
) -> Result<Json<serde_json::Value>, ApiError> {
    // Per-request log at DEBUG, not INFO - the GUI's Hardware-tab
    // auto-refresh polls this every 2s. INFO would flood the server
    // log with ~7.5 listing lines / minute of zero-value noise.
    debug!("Listing compute devices with availability status");
    // Between jobs the pool holds nothing anyone is using; returned to the driver before
    // the probe, so the figures read here are what a card really has. Not while work
    // runs: the pool's blocks are then the next step's, and taking them would only make
    // the step allocate them again.
    if !state.work_in_flight().await {
        crate::inference::engine::llm_engine::trim_cuda_pools();
    }

    use crate::distributed::DeviceManager;

    // Detect devices
    let mut device_manager = DeviceManager::new();
    device_manager
        .detect_devices()
        .map_err(|e| ApiError::Internal(format!("Failed to detect devices: {}", e)))?;

    // The 15-line HardwareTopology::log_summary() used to fire here on
    // every request. Combined with the GUI's 2s auto-refresh that was
    // ~112 lines of repeated topology dump per minute. The topology is
    // already logged once at server startup, so dropping the per-request
    // call eliminates the spam without losing observability.

    // Query NVML once up-front for live per-CUDA-device telemetry.
    // Map is by NVML index; non-CUDA devices fall back to None. We
    // capture free VRAM + utilization + temperature + power in a
    // single pass so each device row gets all four without re-init'ing
    // NVML per field.
    #[derive(Clone, Copy, Default)]
    struct CudaLive {
        free: Option<u64>,
        util_gpu_pct: Option<f32>,
        util_mem_pct: Option<f32>,
        temp_c: Option<f32>,
        power_w: Option<f32>,
        power_limit_w: Option<f32>,
    }
    let cuda_live: std::collections::HashMap<usize, CudaLive> = {
        #[cfg(feature = "gpu")]
        {
            let mut m = std::collections::HashMap::new();
            if let Ok(nvml) = nvml_wrapper::Nvml::init() {
                if let Ok(count) = nvml.device_count() {
                    for i in 0..count {
                        let Ok(dev) = nvml.device_by_index(i) else {
                            continue;
                        };
                        let free = dev.memory_info().ok().map(|mi| mi.free);
                        let util = dev.utilization_rates().ok();
                        let util_gpu_pct = util.as_ref().map(|u| u.gpu as f32);
                        let util_mem_pct = util.as_ref().map(|u| u.memory as f32);
                        // Temperature: GPU core sensor.
                        let temp_c = dev
                            .temperature(
                                nvml_wrapper::enum_wrappers::device::TemperatureSensor::Gpu,
                            )
                            .ok()
                            .map(|t| t as f32);
                        // Power usage in mW -> W; limit in mW -> W.
                        let power_w = dev.power_usage().ok().map(|mw| mw as f32 / 1000.0);
                        let power_limit_w =
                            dev.enforced_power_limit().ok().map(|mw| mw as f32 / 1000.0);
                        m.insert(
                            i as usize,
                            CudaLive {
                                free,
                                util_gpu_pct,
                                util_mem_pct,
                                temp_c,
                                power_w,
                                power_limit_w,
                            },
                        );
                    }
                }
            }
            m
        }
        #[cfg(not(feature = "gpu"))]
        std::collections::HashMap::new()
    };

    // The host's compute load, so the CPU row carries a utilization the way a card does.
    // NVML answers for a card; nothing did for the host, which left its row without the one
    // number that says whether a model placed on it is actually working.
    let cpu_pct = state.stats_monitor.cpu_usage().await;

    // Build detailed device info with availability
    let devices: Vec<serde_json::Value> = device_manager.devices().iter().map(|d| {
        let (status, reason, suggestion) = match &d.availability {
            crate::distributed::DeviceAvailability::Available => {
                ("available", None::<String>, None::<String>)
            }
            crate::distributed::DeviceAvailability::Unavailable { reason, suggestion } => {
                ("unavailable", Some(reason.to_string()), Some(suggestion.clone()))
            }
        };

        // Live NVML telemetry lookup for CUDA devices. Map key is the
        // NVML index which equals our device id for CUDA enumerations.
        let live = matches!(d.device_type, crate::distributed::DeviceType::Cuda)
            .then(|| cuda_live.get(&d.id).copied())
            .flatten()
            .unwrap_or_default();

        // NVML answers for a card; the host answers for itself. Reporting null here left the
        // CPU row with no free memory at all, which a reader has to take either as unmeasured
        // or as a full machine.
        let free_bytes = match d.device_type {
            crate::distributed::DeviceType::Cuda => live.free,
            _ => {
                let mut sys = sysinfo::System::new();
                sys.refresh_memory();
                Some(sys.available_memory())
            }
        };

        serde_json::json!({
            "id": d.id,
            "type": d.device_type.to_string(),
            "backend": backend_of(d),
            "name": d.name,
            "memory_gb": d.memory_gb(),
            "memory_bytes": d.memory_bytes,
            "free_bytes": free_bytes,
            "utilization_gpu_percent": match d.device_type {
                crate::distributed::DeviceType::Cuda => live.util_gpu_pct,
                _ => Some(cpu_pct),
            },
            "utilization_memory_percent": live.util_mem_pct,
            "temperature_c": live.temp_c,
            "power_watts": live.power_w,
            "power_limit_watts": live.power_limit_w,
            "priority": d.priority,
            "status": status,
            "reason": reason,
            "suggestion": suggestion,
            "usable_memory_gb": d.available_memory_for_model() as f64 / (1024.0 * 1024.0 * 1024.0)
        })
    }).collect();

    // The Vulkan and OpenCL devices a plan may give layers to, the same list the load reads.
    // The probes above list the cards of the native runtimes and the host only.
    let devices = {
        use crate::inference::place::layer_executor::DeviceKind;
        let mut devices = devices;
        for (kind, free) in crate::inference::place::ladder::layer_accelerators(0) {
            let (id, kind_name, backend, priority) = match kind {
                DeviceKind::Vulkan(index) => (index, "Vulkan", "vulkan", 60),
                DeviceKind::OpenCL(index) => (index, "OpenCL", "opencl", 70),
                _ => continue,
            };
            let (name, total) =
                crate::inference::place::ladder::accelerator_facts(kind).unwrap_or_default();
            // A card a native runtime already lists keeps its row.
            if backend == "opencl" && devices.iter().any(|d| d["name"] == name.as_str()) {
                continue;
            }
            devices.push(serde_json::json!({
                "id": id,
                "type": kind_name,
                "backend": backend,
                "name": name,
                "memory_gb": total as f64 / (1024.0 * 1024.0 * 1024.0),
                "memory_bytes": total,
                "free_bytes": free,
                "utilization_gpu_percent": null,
                "utilization_memory_percent": null,
                "temperature_c": null,
                "power_watts": null,
                "power_limit_watts": null,
                "priority": priority,
                "status": "available",
                "reason": null,
                "suggestion": null,
                "usable_memory_gb": free as f64 / (1024.0 * 1024.0 * 1024.0),
            }));
        }
        devices
    };

    let available_count = devices
        .iter()
        .filter(|d| d["status"] == "available")
        .count();
    let total_memory_gb: f64 = devices.iter().filter_map(|d| d["memory_gb"].as_f64()).sum();

    // Cumulative session energy for the GUI's Hardware-tab Energy card.
    // `None` (-> JSON null) when energy reporting is disabled, so the GUI
    // shows a "measurement off" hint instead of stale zeros. This rides
    // the existing 2s Hardware-tab poll - no extra endpoint/request.
    let energy =
        crate::energy_report::is_enabled().then(|| crate::energy_report::tracker().snapshot());

    Ok(Json(serde_json::json!({
        "devices": devices,
        "summary": {
            "total_devices": devices.len(),
            "available_devices": available_count,
            "unavailable_devices": devices.len() - available_count,
            "total_memory_gb": total_memory_gb,
            // What this binary was built with, so the Hardware tab can tell "no device" from
            // "no support compiled in".
            "compiled_features": crate::COMPILED_FEATURES
                .iter()
                .map(|&(name, on)| (name.to_string(), serde_json::Value::Bool(on)))
                .collect::<serde_json::Map<_, _>>()
        },
        "energy": energy
    })))
}

/// What this node believes about its peers (GET /api/cluster/peers).
///
/// `/api/cluster/state` answers "what am I"; this answers "who do I see". Only the pair makes
/// an asymmetric partition visible: a node every observer can reach may still be unable to
/// reach its neighbour.
///
/// As cheap and side-effect free as the state endpoint, and for the same reason - the gossip
/// round trip is what prices a hand-over, so anything slow here biases routing.
pub(crate) async fn cluster_peers(
    State(state): State<APIServer>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let Some(cluster) = state.cluster_handle() else {
        return Ok(Json(serde_json::json!({ "clustered": false, "peers": [] })));
    };
    let now = crate::distributed::cluster_runtime::now_ms(state.cluster_started());
    Ok(Json(serde_json::json!({
        "clustered": true,
        "peers": cluster.peer_view(now),
    })))
}

#[derive(serde::Deserialize)]
pub(crate) struct ClusterReachRequest {
    pub node_id: String,
    pub endpoint: String,
}

/// Whether this node reaches the asking node at the endpoint it announces
/// (POST /api/cluster/reach).
/// A node that is reached is polled from now on.
/// A node that is not opens a tunnel to this one.
/// Not an operator endpoint: it is the cluster talking to itself.
pub(crate) async fn cluster_reach(
    State(state): State<APIServer>,
    Json(req): Json<ClusterReachRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let Some(cluster) = state.cluster_handle() else {
        return Err(ApiError::NotFound("this node is in no cluster".into()));
    };
    let Some(auth) = crate::distributed::cluster_auth::current() else {
        return Err(ApiError::Validation(
            "this node has no cluster secret, and a tunnel needs one".into(),
        ));
    };
    let reachable = crate::distributed::cluster_runtime::answer_reach(
        &auth,
        cluster,
        &req.node_id,
        &req.endpoint,
    )
    .await;
    Ok(Json(serde_json::json!({ "reachable": reachable })))
}

#[derive(serde::Deserialize)]
pub(crate) struct ClusterManifestRequest {
    pub model: String,
}

/// The manifest of an Ollama model this node lists, for a peer that copies the model.
/// Not an operator endpoint: it is the cluster talking to itself.
pub(crate) async fn cluster_manifest(
    State(state): State<APIServer>,
    Json(req): Json<ClusterManifestRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    validate_model_id(&req.model)?;
    let name = normalize_model_id(&req.model);
    crate::distributed::model_copy::listed_manifest(state.model_manager.ollama(), &name)
        .map(Json)
        .ok_or_else(|| ApiError::NotFound(format!("this node lists no model {name}")))
}

/// A blob of a model this node lists, by its digest, with Range support, for a peer that
/// copies the model.
/// Not an operator endpoint: it is the cluster talking to itself.
pub(crate) async fn cluster_blob(
    State(state): State<APIServer>,
    axum::extract::Path(digest): axum::extract::Path<String>,
    request: axum::extract::Request,
) -> axum::response::Response {
    crate::distributed::model_copy::serve_blob(state.model_manager.ollama(), &digest, request).await
}

/// What this node has to execute with, and what is running on it.
///
/// Read from the state the server already holds. It used to build a `DistributedEngine` and
/// run device detection per request, which probes every card on an HTTP call - and two of the
/// four numbers it returned came from that throwaway engine, so `active_sessions` and
/// `remote_servers` were always zero however busy the node was.
pub(crate) async fn distributed_stats(
    State(state): State<APIServer>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let mut devices = 0usize;
    let mut total_bytes = 0u64;
    let mut free_bytes = 0u64;
    if let Some(gm) = state.gpu_manager.as_ref() {
        for d in gm.get_devices() {
            devices += 1;
            if let Ok(info) = d.memory_info() {
                total_bytes += info.total;
                free_bytes += info.free;
            }
        }
    }

    let engines = state.engines.read().await;
    let mut resident = Vec::with_capacity(engines.len());
    let mut sessions = 0usize;
    for entry in engines.iter() {
        let live = entry.engine.session_count().await;
        sessions += live;
        resident.push(serde_json::json!({
            "model": entry.model_id,
            "sessions": live,
        }));
    }
    drop(engines);

    // Peers, from the membership the node already maintains. A cluster of one reports zero
    // rather than counting itself: the question is who else could take work.
    let (peers_alive, peers_known) = match state.cluster_handle() {
        Some(cluster) => {
            let now = crate::distributed::cluster_runtime::now_ms(state.cluster_started());
            let view = cluster.peer_view(now);
            let known = view.iter().filter(|p| !p.is_self).count();
            let alive = view.iter().filter(|p| !p.is_self && p.alive).count();
            (alive, known)
        }
        None => (0, 0),
    };

    Ok(Json(serde_json::json!({
        "total_devices": devices,
        "total_memory_gb": total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        "free_memory_gb": free_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        "active_sessions": sessions,
        "loaded_models": resident,
        "peers_alive": peers_alive,
        "peers_known": peers_known,
        "clustered": state.cluster_handle().is_some(),
    })))
}

/// The largest model on this machine that would fit in what is free right now.
///
/// Answered from the catalogue rather than from a ladder of sizes. A table mapping "80 GB or
/// more" to the string "70B" advises about models the machine may not hold and cannot account
/// for quantisation, which is most of what decides whether a checkpoint fits.
pub(crate) async fn recommended_model(
    State(state): State<APIServer>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let (mut free_bytes, mut total_bytes) = (0u64, 0u64);
    if let Some(gm) = state.gpu_manager.as_ref() {
        for d in gm.get_devices() {
            if let Ok(info) = d.memory_info() {
                free_bytes += info.free;
                total_bytes += info.total;
            }
        }
    }

    // Every load pays an overhead no formula predicts from the weights - CUDA contexts, the
    // cuBLAS workspace, preloaded module images - and advising up to the last free byte would
    // recommend a model that cannot be loaded.
    //
    // It is measured rather than written down: what the cards hold, less the weights of what
    // is resident, is what this machine is paying for its loads right now. With nothing
    // loaded there is nothing to measure, and the answer says so instead of charging a number
    // from another machine.
    let engines = state.engines.read().await;
    let mut resident_weights = 0u64;
    for entry in engines.iter() {
        resident_weights += entry.engine.get_model_size().await;
    }
    let resident_count = engines.len();
    drop(engines);

    let overhead = (resident_count > 0)
        .then(|| {
            total_bytes
                .saturating_sub(free_bytes)
                .saturating_sub(resident_weights)
        })
        .map(|paid| paid / resident_count as u64);
    let budget = free_bytes.saturating_sub(overhead.unwrap_or(0));

    let mut catalogue = state
        .model_manager
        .list_models()
        .await
        .map_err(|e| ApiError::Internal(format!("listing models: {e}")))?;
    // What the tags route lists: present weights a loader reads.
    catalogue.retain(|m| state.serves_weights(m));
    let sized: Vec<(String, u64)> = catalogue.iter().map(|m| (m.id.clone(), m.size)).collect();
    let (best, fits) = largest_that_fits(&sized, budget);

    Ok(Json(serde_json::json!({
        "free_memory_gb": free_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        "budget_gb": budget as f64 / (1024.0 * 1024.0 * 1024.0),
        "recommended": best.map(|(id, size)| serde_json::json!({
            "model": id,
            "size_gb": *size as f64 / (1024.0 * 1024.0 * 1024.0),
        })),
        "fits_now": fits,
        "catalogue": catalogue.len(),
        // Named rather than left to be inferred from the gap between the two figures, and
        // null rather than zero when no load has happened for it to be measured on.
        "measured_load_overhead_bytes": overhead,
        "measured_over_loads": resident_count,
    })))
}

/// The biggest entry that fits a budget, and how many do.
///
/// Ties go to the name that sorts first, so two builds of one machine answer the same thing;
/// a catalogue walk in directory order would not.
fn largest_that_fits(catalogue: &[(String, u64)], budget: u64) -> (Option<&(String, u64)>, usize) {
    let fits: Vec<&(String, u64)> = catalogue
        .iter()
        .filter(|(_, size)| *size <= budget)
        .collect();
    let best = fits
        .iter()
        .copied()
        .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
    (best, fits.len())
}

// ============================================================================
// Multi-Device Endpoints
// ============================================================================

// Placement is decided at load time from live VRAM, so there is nothing for a caller to
// plan or configure; what it can ask for is the truth about what is loaded. That is
// `/api/multi-device/status` below, which reports the resident models with their real
// device and layer counts, and `/api/ps`, which reports the per-device segment topology.

/// Get multi-device status and configuration
pub(crate) async fn get_multi_device_status(
    State(state): State<APIServer>,
) -> Result<Json<serde_json::Value>, ApiError> {
    info!("Getting multi-device status");

    // Get loaded engines
    let engines = state.engines.read().await;
    let mut loaded_models = Vec::new();

    for entry in engines.iter() {
        let device_name = entry.engine.get_device_name().await;
        let model_size = entry.engine.get_model_size().await;
        let metadata = entry.engine.get_metadata().await;

        loaded_models.push(serde_json::json!({
            "model": entry.model_id,
            "device": device_name,
            "size_gb": model_size as f64 / (1024.0 * 1024.0 * 1024.0),
            "num_layers": metadata.as_ref().map(|m| m.num_layers as u32),
            "keep_alive_minutes": entry.keep_alive_minutes
        }));
    }

    // GPU memory snapshot: per-device + summed across all GPUs.
    // Previously this only reported the GPU with the most memory,
    // which underreports total VRAM by 50%+ on multi-GPU setups.
    // Also surfaces live utilization / temperature / power so
    // monitoring SDKs don't need a separate /api/gpu/live endpoint
    // (all four call NVML, so amortizing into one request is cheaper
    // than four separate ones).
    let mut per_gpu: Vec<serde_json::Value> = Vec::new();
    let mut total_bytes: u64 = 0;
    let mut total_free_bytes: u64 = 0;
    if let Some(gm) = state.gpu_manager.as_ref() {
        for (idx, d) in gm.get_devices().iter().enumerate() {
            let info = d.memory_info().ok();
            let total = info.as_ref().map(|i| i.total).unwrap_or(0);
            let free = info.as_ref().map(|i| i.free).unwrap_or(0);
            total_bytes += total;
            total_free_bytes += free;

            // Live metrics - each call queries NVML and returns Err
            // on a non-NVIDIA / no-NVML setup. Wrap each in `ok()` so
            // a partial failure (e.g. fan info unavailable on a
            // headless workstation) doesn't blank the whole entry.
            let util = d.utilization().ok();
            let temp = d.temperature().ok();
            let power = d.power_info().ok();

            per_gpu.push(serde_json::json!({
                "id": idx,
                "name": d.name(),
                "total_bytes": total,
                "free_bytes": free,
                "utilization_gpu_percent": util.as_ref().map(|u| u.gpu * 100.0),
                "utilization_memory_percent": util.as_ref().map(|u| u.memory * 100.0),
                "temperature_c": temp.as_ref().map(|t| t.gpu),
                "power_watts": power.as_ref().map(|p| p.power),
                "power_limit_watts": power.as_ref().map(|p| p.limit),
            }));
        }
    }

    Ok(Json(serde_json::json!({
        "loaded_models": loaded_models,
        "gpu_memory_gb": total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        "gpu_free_gb": total_free_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        "gpus": per_gpu,
        "total_loaded_models": loaded_models.len(),
        "multi_device_enabled": true
    })))
}

// ============================================================================
// Model/Layer Swapping Handlers
// ============================================================================

/// Swap model handler (POST /api/swap)
pub(crate) async fn swap_model_handler(
    State(state): State<APIServer>,
    Json(request): Json<SwapModelRequest>,
) -> Result<Json<SwapModelResponse>, ApiError> {
    validate_model_id(&request.current_model)?;
    validate_model_id(&request.new_model)?;
    let current_model = state.served_model_id(&request.current_model).await;
    let new_model = state.served_model_id(&request.new_model).await;

    info!("Model swap request: {} -> {}", current_model, new_model);

    let keep_alive = request.keep_alive.as_deref();

    match state
        .swap_model(&current_model, &new_model, keep_alive)
        .await
    {
        Ok(()) => Ok(Json(SwapModelResponse {
            status: "success".to_string(),
            message: format!("Successfully swapped {} with {}", current_model, new_model),
            previous_model: current_model,
            current_model: new_model,
        })),
        Err(e) => Err(e),
    }
}

/// Attach or detach adapters on a loaded model, without reloading it (POST /api/layers/swap).
///
/// The body carries the set the model should end up with, so the same request always leaves
/// the same model however many times it is sent.
///
/// It waits for the token in flight: the swap takes the model lock a generate holds, rather
/// than rewriting weights under a running decode. Sessions are dropped by the swap - a KV
/// cache holds the answers of the weights that filled it.
pub(crate) async fn swap_layers_handler(
    State(state): State<APIServer>,
    Json(request): Json<SwapLayerRequest>,
) -> Result<Response, ApiError> {
    validate_model_id(&request.model)?;
    for adapter in &request.adapters {
        // Adapter names index a directory, so they go through the same screen as a model id.
        validate_model_id(&adapter.name)?;
    }

    let engines = state.engines.read().await;
    let Some(entry) = engines.iter().find(|e| e.model_id == request.model) else {
        return Err(ApiError::NotFound(format!(
            "{} is not loaded; adapters attach to a resident model",
            request.model
        )));
    };
    let engine = entry.engine.clone();
    drop(engines);

    let wanted: Vec<(String, f32)> = request
        .adapters
        .iter()
        .map(|a| (a.name.clone(), a.strength))
        .collect();

    info!(
        "adapter swap on {}: {} requested",
        request.model,
        wanted.len()
    );
    let report = engine
        .set_adapters(&wanted)
        .await
        .map_err(ApiError::Validation)?;

    Ok(Json(serde_json::json!({
        "model": request.model,
        "attached": report.attached,
        "projections_adapted": report.projections,
        "entries_unmatched": report.unmatched,
    }))
    .into_response())
}

#[cfg(test)]
mod tests {
    /// A device names the runtime that drives it, apart from its class.
    #[test]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
    fn a_device_names_its_backend() {
        use crate::distributed::{ComputeDevice, DeviceType};
        let cpu = ComputeDevice::new(0, DeviceType::Cpu, "CPU".into(), 0);
        assert_eq!(super::backend_of(&cpu), "cpu");
        let arc = ComputeDevice::new(1, DeviceType::IntelArc, "Arc".into(), 0);
        assert_eq!(super::backend_of(&arc), "opencl");
    }

    use super::*;

    #[test]
    fn layers_to_json_emits_expected_wire_keys() {
        use std::time::Duration;
        let metrics = vec![crate::inference::place::layer_perf::LayerPerformance {
            layer_idx: 7,
            device_type: "CUDA".into(),
            model_name: "z-image-turbo".into(),
            total_duration: Duration::from_millis(250),
            token_count: 5,
            avg_ms_per_token: 50.0,
            tokens_per_second: 20.0,
            early_exit_count: 0,
        }];
        let json = layers_to_json(&metrics);
        assert_eq!(json.len(), 1);
        let obj = json[0].as_object().expect("layer entry is an object");
        // Pinning the keys the GUI's LayerPerfRecord depends on.
        for key in [
            "layer_idx",
            "device_type",
            "model_name",
            "total_duration_ms",
            "token_count",
            "avg_ms_per_token",
            "tokens_per_second",
            "early_exit_count",
        ] {
            assert!(obj.contains_key(key), "missing wire key: {key}");
        }
        assert_eq!(obj["layer_idx"], 7);
        assert_eq!(obj["device_type"], "CUDA");
        assert_eq!(obj["model_name"], "z-image-turbo");
        // 250 ms duration -> 250.0 (within float tolerance).
        let dur = obj["total_duration_ms"].as_f64().unwrap();
        assert!((dur - 250.0).abs() < 1e-6, "duration was {dur}");
    }

    #[test]
    fn layers_to_json_empty_input_yields_empty_array() {
        let json = layers_to_json(&[]);
        assert!(json.is_empty());
    }

    #[test]
    fn layers_to_json_model_filter_is_caller_responsibility() {
        // The endpoint applies the ?model= filter before calling
        // layers_to_json; this helper itself is a pure transform so
        // the test just demonstrates that filtering input slices
        // works as expected (covers the same logic the endpoint uses).
        use std::time::Duration;
        let metrics = vec![
            crate::inference::place::layer_perf::LayerPerformance {
                layer_idx: 0,
                device_type: "CUDA".into(),
                model_name: "qwen3:latest".into(),
                total_duration: Duration::from_millis(100),
                token_count: 5,
                avg_ms_per_token: 20.0,
                tokens_per_second: 50.0,
                early_exit_count: 0,
            },
            crate::inference::place::layer_perf::LayerPerformance {
                layer_idx: 0,
                device_type: "CUDA".into(),
                model_name: "gemma4:latest".into(),
                total_duration: Duration::from_millis(200),
                token_count: 4,
                avg_ms_per_token: 50.0,
                tokens_per_second: 20.0,
                early_exit_count: 0,
            },
        ];
        let target = "qwen3:latest";
        let filtered: Vec<_> = metrics
            .into_iter()
            .filter(|l| l.model_name == target)
            .collect();
        let json = layers_to_json(&filtered);
        assert_eq!(json.len(), 1);
        assert_eq!(json[0]["model_name"], "qwen3:latest");
    }
}

/// What this node publishes to its peers.
///
/// Deliberately cheap and side-effect free: a peer polls it on every gossip round, and the
/// round-trip time of THIS request is what the router uses to price a hand-over. Anything slow
/// here would inflate the measured latency of the node it describes and bias routing away from
/// a peer that is in fact fine.
pub(crate) async fn cluster_state(
    State(state): State<APIServer>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let report = state.cluster_report().await;
    Ok(Json(serde_json::to_value(report).map_err(|e| {
        ApiError::Internal(format!("cluster state: {e}"))
    })?))
}

/// How much of a prompt this node already holds, answered for a peer.
///
/// The peer cannot compute this for us: the tokeniser belongs to the model, and only the node
/// that loaded it can turn text into the tokens its own cache is keyed on. Sending the question
/// instead of a hashing convention is what makes prefix-aware routing work whatever the
/// architecture - and it stays exact, because the figure comes from the same function the
/// local prefill path uses.
///
/// A model that is not resident answers zero rather than an error: "I hold none of it" is a
/// perfectly good answer to route on, and an error would make the asking node retry or wait.
pub(crate) async fn cluster_prefix(
    State(state): State<APIServer>,
    Json(body): Json<serde_json::Value>,
) -> Result<Json<crate::distributed::routing::PrefixAnswer>, ApiError> {
    let model = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or_default();
    let prompt = body
        .get("prompt")
        .and_then(|v| v.as_str())
        .unwrap_or_default();
    // A model not resident here holds none of the prompt and no sequence to share with it.
    let answer = state.cached_prompt_tokens(model, prompt).await.unwrap_or(
        crate::distributed::routing::PrefixAnswer {
            cached_tokens: 0,
            resident_shared_tokens: Some(0),
        },
    );
    Ok(Json(answer))
}

#[cfg(test)]
mod recommendation_tests {
    use super::largest_that_fits;

    fn catalogue() -> Vec<(String, u64)> {
        vec![
            ("small:1b".to_string(), 1 << 30),
            ("mid:8b".to_string(), 5 << 30),
            ("big:70b".to_string(), 40 << 30),
        ]
    }

    /// The largest that fits, not the largest there is.
    #[test]
    fn the_recommendation_is_bounded_by_the_budget() {
        let c = catalogue();
        let (best, fits) = largest_that_fits(&c, 6 << 30);
        assert_eq!(best.map(|(id, _)| id.as_str()), Some("mid:8b"));
        assert_eq!(fits, 2);
    }

    /// A machine with nothing free recommends nothing, rather than the smallest thing on disk.
    #[test]
    fn nothing_fits_is_an_answer() {
        let c = catalogue();
        let (best, fits) = largest_that_fits(&c, 0);
        assert!(best.is_none());
        assert_eq!(fits, 0);
    }

    /// Two entries of one size resolve the same way every time.
    #[test]
    fn a_tie_is_broken_by_name() {
        let c = vec![("b:1".to_string(), 1 << 30), ("a:1".to_string(), 1 << 30)];
        let (best, _) = largest_that_fits(&c, 2 << 30);
        assert_eq!(best.map(|(id, _)| id.as_str()), Some("a:1"));
    }
}
