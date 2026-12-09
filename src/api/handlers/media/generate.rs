//! Split out of the parent module; see its header for what this file is part of.
//!
//! `use super::*` keeps the names its items referred to before the split in reach.

use super::*;

/// Did every one of these failures come from the CLIENT stopping the render?
///
/// A cancellation is not a server error. It arrived as one - HTTP 500, logged at ERROR
/// - so a user pressing Cancel, or a client that reissues a request, saw "Internal
/// Server Error" and the log recorded a fault that never happened. It also buried the
/// real failures: eight cancellations in a row look exactly like eight crashes.
pub(super) fn all_cancelled(failures: &[String]) -> bool {
    !failures.is_empty()
        && failures.iter().all(|f| {
            let l = f.to_lowercase();
            l.contains("cancel") || l.contains("aborted by the client")
        })
}

/// What a stopped render should answer: the client closed the request, so nothing was
/// produced and nothing went wrong.
pub(super) const CLIENT_CLOSED_REQUEST: u16 = 499;

/// A render the resident family refused over a request parameter, as the validation
/// error it is: the client can retry without the parameter, so it answers 400.
pub(super) fn refused_parameter(
    e: &(dyn std::error::Error + Send + Sync + 'static),
) -> Option<ApiError> {
    e.downcast_ref::<crate::inference::engine::image_engine::UnsupportedParameter>()
        .map(|refusal| ApiError::Validation(refusal.to_string()))
}

/// Whether this node's catalogue holds the family, judged by the same rule a peer is
/// judged by. Judged by a checkpoint finder instead, a node that served the family from
/// a hub directory answered no and handed its own renders to a smaller peer.
pub(crate) async fn image_served_here(state: &APIServer, model_name: &str) -> bool {
    holds_image_model(&state.local_node_state().await, model_name)
}

/// What the family's hot component and this request's scratch take on one card: the
/// figure the fit is judged by here, and the demand a peer's cards are judged by.
pub(crate) fn image_hot_bytes(
    state: &APIServer,
    model_name: &str,
    geom: crate::inference::place::runtime_demand::RequestGeometry,
) -> u64 {
    let Ok(loader) = image_loader(&state.huggingface_models_dir, model_name) else {
        return 0;
    };
    family_hot_bytes(&state.huggingface_models_dir, loader, model_name)
        + family_runtime_bytes(&state.huggingface_models_dir, loader, model_name, geom)
}

/// Whether a node's catalogue holds the checkpoint `model_name` names, by the rules the
/// local catalogue resolves a name by: the entry's id, a repository's name without its
/// owner, or the repository an entry of the OpenAI model list stands for. A catalogue lists
/// names only, so a peer is judged by the name the request and its catalogue share.
pub(crate) fn holds_image_model(
    peer: &crate::distributed::membership::NodeState,
    model_name: &str,
) -> bool {
    let bare = |m: &str| {
        m.trim()
            .strip_suffix(":latest")
            .unwrap_or(m.trim())
            .to_string()
    };
    let want = bare(model_name);
    let repo = crate::api::handlers::offered_repository(&want);
    peer.serves.as_ref().is_some_and(|catalogue| {
        catalogue.iter().any(|m| {
            let m = bare(m);
            let short = m.rsplit('/').next().unwrap_or(&m);
            m.eq_ignore_ascii_case(&want)
                || short.eq_ignore_ascii_case(&want)
                || repo.is_some_and(|r| m.eq_ignore_ascii_case(r))
        })
    })
}

/// Render, and when the render runs out of card memory recover through the request
/// ladder of [`crate::inference::place::recover::retry_on_oom`].
///
/// The card is shared: another engine, another process or a concurrent request can take
/// the room between the placement and the denoise, and a resident model does not move on
/// its own, so every later request would fail the same way.
pub(super) async fn generate_image_resilient(
    state: &APIServer,
    model_name: &str,
    geom: crate::inference::place::runtime_demand::RequestGeometry,
    prompt: &str,
    params: crate::inference::engine::image_engine::ImageGenParams,
) -> Result<
    crate::inference::engine::image_engine::RenderedImage,
    Box<dyn std::error::Error + Send + Sync>,
> {
    // Make this render's activation peak visible to every OTHER subsystem for as long as
    // it runs. NVML reports what is ALLOCATED, and a denoise allocates its scratch as it
    // goes, so a model loading alongside a render reads the card as far emptier than it
    // is about to be and places on top of memory this request has already committed to.
    // The weights are deliberately NOT declared: they are resident and already visible,
    // and counting them twice would push the other subsystem to the host for nothing.
    // The family has to resolve to a loader before it can be reserved for: a family with
    // no budget of its own must be refused by name here, never declared at another
    // family's figure.
    let loader = image_loader(&state.huggingface_models_dir, model_name)?;
    let _demand = crate::inference::place::recover::hold_scratch(
        crate::inference::place::vram_manager::MEDIA_OWNER,
        family_runtime_bytes(&state.huggingface_models_dir, loader, model_name, geom),
    );
    // An exhausted card is a placement that stopped being true: each re-plan drops the
    // resident and loads it one pressure rung further off the cards, the last rung on the
    // host, so the walk ends in something that runs. Nothing is recorded from a failed
    // attempt: the free memory where a render stopped is not the demand it would have held.
    crate::inference::place::recover::retry_on_oom(
        model_name,
        || {
            state
                .image_engine
                .generate_image_seeded(prompt, params.clone())
        },
        crate::inference::place::recover::oom_message,
        crate::inference::place::ladder::release_pools,
        || std::future::ready(0),
        |_, _| async move {
            replan_image(state, model_name, geom)
                .await
                .err()
                .map(|e| Err(e.into()))
        },
    )
    .await
}

/// A render's answer as the gather hands it back.
pub(crate) type ImageAnswer = Result<
    crate::inference::engine::image_engine::RenderedImage,
    Box<dyn std::error::Error + Send + Sync>,
>;

/// Renders gathered by their batch key; each job is a prompt and its parameters.
pub(crate) type ImageGather = crate::inference::serve::gather::Gather<
    crate::inference::engine::image_engine::ImageBatchKey,
    (String, ImageGenParams),
    ImageAnswer,
>;

/// The model load a gathered render waited on failed; carries the load's message.
#[derive(Debug)]
pub(crate) struct GatheredLoadFailed(pub(crate) String);

impl std::fmt::Display for GatheredLoadFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for GatheredLoadFailed {}

/// Whether renders of `model_name` are gathered: the family denoises several requests as
/// one batch.
pub(crate) fn gathers_renders(state: &APIServer, model_name: &str) -> bool {
    matches!(
        image_loader(&state.huggingface_models_dir, model_name),
        Ok(ImageFamily::Sdxl)
    )
}

/// The card memory one more render of this geometry takes beside the others of a batch.
fn image_row_bytes(
    state: &APIServer,
    model_name: &str,
    geom: crate::inference::place::runtime_demand::RequestGeometry,
) -> u64 {
    image_loader(&state.huggingface_models_dir, model_name)
        .map(|loader| family_runtime_bytes(&state.huggingface_models_dir, loader, model_name, geom))
        .unwrap_or(0)
}

/// Render at once when no render of this batch key runs, or as one group with the renders
/// of the key queued behind the running one, as many at once as the roomiest card takes.
/// The group takes the media gate and makes sure of the model once for all of it, so the
/// caller holds neither.
///
/// A render with no batch key (a source image, a mask, a control image, regions) takes
/// the gate and renders alone.
pub(crate) async fn render_gathered(
    state: &APIServer,
    model_name: &str,
    geom: crate::inference::place::runtime_demand::RequestGeometry,
    prompt: &str,
    params: ImageGenParams,
) -> ImageAnswer {
    let job = (prompt.to_string(), params);
    let Some(key) = crate::inference::engine::image_engine::ImageBatchKey::of(model_name, &job.1)
    else {
        return render_group(state.clone(), model_name.to_string(), geom, vec![job])
            .await
            .pop()
            .unwrap_or_else(|| Err("the render ended without an image".into()));
    };
    // The rows a batch holds are counted when the batch is formed, once the render ahead of it
    // has ended and its pooled memory is back with the driver, not while it still holds it.
    let per_row = image_row_bytes(state, model_name, geom);
    let cap = move || {
        crate::inference::engine::llm_engine::trim_cuda_pools();
        crate::inference::serve::gather::rows_that_fit(per_row, usize::MAX)
    };
    let runner = state.clone();
    let model = model_name.to_string();
    state
        .image_gather
        .submit(key, job, cap, move |jobs| async move {
            render_group(runner, model, geom, jobs).await
        })
        .await
        .unwrap_or_else(|| Err("the batch this render joined ended without its image".into()))
}

/// One gate pass for a gathered group: load, then render it in batches of as many renders
/// as the roomiest card takes, answers in job order.
async fn render_group(
    state: APIServer,
    model_name: String,
    geom: crate::inference::place::runtime_demand::RequestGeometry,
    jobs: Vec<(String, ImageGenParams)>,
) -> Vec<ImageAnswer> {
    let _media_guard = state.media_lock_for(&model_name, "image").await;
    if let Err(e) = ensure_image_model_loaded(&state, &model_name, geom).await {
        return jobs
            .iter()
            .map(|_| Err(GatheredLoadFailed(e.clone()).into()))
            .collect();
    }
    let per_row = image_row_bytes(&state, &model_name, geom);
    let mut answers = Vec::with_capacity(jobs.len());
    let mut rest = jobs;
    while !rest.is_empty() {
        let take = crate::inference::serve::gather::rows_that_fit(per_row, rest.len());
        let tail = rest.split_off(take);
        let batch = std::mem::replace(&mut rest, tail);
        answers.extend(render_batch(&state, &model_name, geom, batch, per_row).await);
    }
    answers
}

/// Several renders as one batch through the denoiser; each alone, through the recovery
/// ladder, when there is one render, when the resident family does not batch, or when the
/// batch fails.
async fn render_batch(
    state: &APIServer,
    model_name: &str,
    geom: crate::inference::place::runtime_demand::RequestGeometry,
    batch: Vec<(String, ImageGenParams)>,
    per_row: u64,
) -> Vec<ImageAnswer> {
    if batch.len() > 1 {
        let _demand = crate::inference::place::recover::hold_scratch(
            crate::inference::place::vram_manager::MEDIA_OWNER,
            per_row.saturating_mul(batch.len() as u64),
        );
        match state.image_engine.generate_batch(batch.clone()).await {
            Ok(Some(images)) => {
                return images
                    .into_iter()
                    .map(|answer| answer.map_err(Into::into))
                    .collect()
            }
            Ok(None) => {}
            Err(e) => warn!(
                "image: a batch of {} renders failed ({e}); rendering each alone",
                batch.len()
            ),
        }
    }
    let mut answers = Vec::with_capacity(batch.len());
    for (prompt, params) in batch {
        answers.push(generate_image_resilient(state, model_name, geom, &prompt, params).await);
    }
    answers
}

/// Drops the resident image model and loads it again at the pressure in force, for a
/// render that ran out of card memory.
pub(super) async fn replan_image(
    state: &APIServer,
    model_name: &str,
    geom: crate::inference::place::runtime_demand::RequestGeometry,
) -> Result<(), String> {
    state.image_engine.unload().await;
    ensure_image_model_loaded(state, model_name, geom).await
}

/// A spawned task that must not outlive the request that wanted it.
///
/// A load driven from inside an SSE generator runs in a task of its own so its progress
/// can be forwarded while it happens. Nothing links that task to the connection, so a
/// client that stops reading leaves gigabytes loading for nobody - and the engine
/// answers the NEXT request with "every GPU is busy" on behalf of a request that has
/// gone. Aborting drops the loader's future, which fires the cancel guards it already
/// carries.
pub(crate) struct AbortOnDrop<T>(pub(crate) tokio::task::JoinHandle<T>);

impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// `geom` is the geometry the caller is about to generate at. It is REQUIRED, not
/// optional with a default: placement reserves scratch for this request, and a
/// stand-in resolution is exactly the fixed reserve this replaced.
pub(crate) async fn ensure_image_model_loaded(
    state: &APIServer,
    model_name: &str,
    geom: crate::inference::place::runtime_demand::RequestGeometry,
) -> Result<(), String> {
    ensure_image_model_loaded_reporting(state, model_name, geom, None).await
}

/// [`ensure_image_model_loaded`], with the loader's stage lines and weight counts sent
/// to `report` as they happen.
///
/// The channel is what a STREAMING route forwards to its client. Without one the loaders
/// build a `LoadStage` with no sink, so every stage line and every tensor count is
/// discarded on the floor - which is why `/v1/images/generations` streamed the denoise
/// alone and nothing at all for the minute before it.
pub(crate) async fn ensure_image_model_loaded_reporting(
    state: &APIServer,
    model_name: &str,
    geom: crate::inference::place::runtime_demand::RequestGeometry,
    report: Option<tokio::sync::mpsc::Sender<ImageEngineLoadingProgress>>,
) -> Result<(), String> {
    // Resolve the loader BEFORE anything is unloaded or reserved: a name whose files declare
    // no image model must fail here, never fall through to another family's loader - and
    // the VRAM budgets below are keyed on it too, so it also decides what this load reserves.
    let loader = image_loader(&state.huggingface_models_dir, model_name)?;
    let current = state.image_engine.model_name().await;
    // Same FAMILY is not enough: a drop-in and its base share the family but are different
    // checkpoints, and the resident is swapped whenever the requested one differs. When both
    // resolve to a file the files are compared; otherwise the names are, so a checkpoint
    // served from a repository still serves a later request for itself.
    let resident_ckpt = state.image_engine.resident_ckpt_id().await;
    let requested_local = requested_checkpoint(&state.huggingface_models_dir, model_name)
        .and_then(|p| p.file_name().map(|f| f.to_string_lossy().to_string()));
    let kind_matches = resident_serves_request(
        &state.huggingface_models_dir,
        current.as_deref(),
        resident_ckpt.as_deref(),
        model_name,
        requested_local.as_deref(),
    );
    // GPU REPATRIATION: a model that loaded while VRAM was tight stays demoted (split
    // across cards, or spilled to CPU) for as long as it is resident, paying transfers
    // on every step long after the pressure is gone. When the resident IS demoted and
    // a single card can now hold its hot component plus this family's runtime reserve,
    // drop it so the load below re-plans it whole. Only on a request for that same
    // model, so the reload cost buys a better placement for the request that pays it.
    let mut repatriate = false;
    if kind_matches && state.image_engine.resident_is_demoted().await {
        // Ask for what the placement will ACTUALLY need: the weights AND the runtime
        // scratch that shares the card. `family_hot_bytes` is the weights;
        // `family_runtime_bytes` is the scratch, and adding it ONCE is the demand.
        // Adding it twice - which this did - asks for a card that does not exist and
        // silently made repatriation unreachable for every large family.
        let reserve = family_runtime_bytes(&state.huggingface_models_dir, loader, model_name, geom);
        let hot = family_hot_bytes(&state.huggingface_models_dir, loader, model_name) + reserve;
        let fit = crate::inference::place::room::free_fit(hot);
        // A split ACROSS THE GPUS is a normal placement; a spill to the CPU is not. If the
        // cards can hold it between them, re-planning is worth the reload whatever one card
        // can do alone.
        if fit.whole || fit.across {
            tracing::info!(
                "image: resident {model_name} is split/spilled and the GPUs can now take it \
                 ({:.1} GB incl. {:.1} GB reserve; {} whole, {} across) - re-planning",
                hot as f64 / 1e9,
                reserve as f64 / 1e9,
                if fit.whole { "fits" } else { "does not fit" },
                if fit.across { "fits" } else { "does not fit" },
            );
            repatriate = true;
        }
    }
    // THE RESIDENT WAS PLACED FOR A SMALLER REQUEST.
    //
    // A placement reserves denoise scratch for the geometry that triggered it, and a
    // later request for the same model can ask for four times the tokens - so the
    // resident has to be re-planned when the new request needs more than the placed one
    // did. That is the ONLY thing this asks.
    //
    // It used to ask whether the card still had the whole demand FREE, which is a
    // different question with a wrong answer: after a load, free VRAM sits near the
    // reserve by design, because the resident's own weights are what consumed it. So the
    // check fired on every request, unloaded twelve gigabytes and reloaded them between
    // two variations of the same picture - each one slower than the last until one
    // failed outright. A guard that trips in the nominal case is worse than no guard.
    let mut restretch = false;
    if kind_matches && !repatriate {
        if let Some(placed) = state.image_engine.resident_placed_for().await {
            if placed != geom {
                let need =
                    family_runtime_bytes(&state.huggingface_models_dir, loader, model_name, geom);
                let had =
                    family_runtime_bytes(&state.huggingface_models_dir, loader, model_name, placed);
                if need > had {
                    tracing::info!(
                        "image: resident {model_name} was placed for {}x{} ({:.1} GB) and this \
                         request needs {:.1} GB for {}x{} - re-planning",
                        placed.width,
                        placed.height,
                        had as f64 / 1e9,
                        need as f64 / 1e9,
                        geom.width,
                        geom.height,
                    );
                    restretch = true;
                }
            }
        }
    }
    if state.image_engine.is_loaded().await && (!kind_matches || repatriate || restretch) {
        state.image_engine.unload().await;
    }
    if !state.image_engine.is_loaded().await {
        // Pressure protocol (vram_manager): make sure SOME GPU can host the family's hot
        // component. The probe inside trims the mempools first (freed tensors from prior work
        // otherwise read as used); idle residents of other engines are reclaimed ONLY when the
        // hot component would otherwise land on CPU - hetero placement around them is always
        // preferred.
        // The pressure protocol must ask for what the placement will ACTUALLY need:
        // weights AND the runtime scratch. Asking for weights alone let a card that
        // fits the model exactly win, and the generation then OOM'd on its first
        // workspace allocation (observed: 'mmq workspace' after a chat model had
        // taken the other card).
        let hot = family_hot_bytes(&state.huggingface_models_dir, loader, model_name)
            + family_runtime_bytes(&state.huggingface_models_dir, loader, model_name, geom);
        use crate::inference::place::vram_manager::Headroom;
        match crate::inference::place::vram_manager::gpu_headroom("image", hot, 0).await {
            // No CUDA at all: the CPU path is the intended one here.
            Headroom::Ready | Headroom::NoGpu => {}
            // No card of this machine holds it at any occupancy: the plan spills to the
            // host and the listing says so, rather than a wait that no gap can end.
            Headroom::Spills => {
                tracing::info!(
                    "image: no card of this machine holds {model_name} ({:.1} GB); the plan \
                     spills to the host",
                    hot as f64 / 1e9
                );
            }
            // Busy models hold the room: the choice every model makes against them decides
            // whether this load waits for them or is placed around them.
            Headroom::Busy => {
                state
                    .evict_to_make_room(
                        model_name,
                        hot,
                        0,
                        crate::api::handlers::model_manager::Incoming::Media { steps: None, hot },
                    )
                    .await;
            }
        }
        // A headroom check is not a RESERVATION: between the check above and the upload
        // below, another engine can take the card, and a lost race surfaces as a load that
        // ran out of memory. The request ladder recovers it: the pools come back, then the
        // partial load is dropped and, once a gap opens, placed again one rung further off.
        type LoadErr = Box<dyn std::error::Error + Send + Sync>;
        // Serialise against any OTHER subsystem's load. Taken AFTER the headroom protocol
        // on purpose - that step can wait on a busy resident, and holding the admission
        // lock through the wait would block the very loader it is waiting for.
        let _admission = crate::inference::place::vram_manager::load_admission().await;
        let started = std::time::Instant::now();
        let load_result: Result<(), LoadErr> = crate::inference::place::recover::retry_on_oom(
            model_name,
            || {
                // Cloned per attempt: a retry builds a new `LoadStage`, and the caller's
                // receiver has to outlive all of them.
                let report = report.clone();
                async move {
                    // Load-scoped cancellation: if the client disconnects while the (long)
                    // load runs, this future is dropped, the guard fires, and the blocking
                    // loader bails at its next per-tensor/per-block check.
                    let load_cancel = crate::inference::serve::cancel::CancelToken::new();
                    let load_guard =
                        crate::inference::serve::cancel::CancelGuard::new(load_cancel.clone());
                    let loaded = load_image_family(
                        &state.image_engine,
                        &state.huggingface_models_dir,
                        loader,
                        model_name,
                        geom,
                        None,
                        report,
                        Some(load_cancel.clone()),
                    )
                    .await;
                    load_guard.disarm();
                    loaded
                }
            },
            crate::inference::place::recover::oom_message,
            crate::inference::place::ladder::release_pools,
            || std::future::ready(0),
            |_, _| async move {
                state.image_engine.unload().await;
                let room =
                    crate::inference::place::vram_manager::gpu_headroom("image", hot, 0).await;
                if room == Headroom::Busy {
                    state
                        .evict_to_make_room(
                            model_name,
                            hot,
                            0,
                            crate::api::handlers::model_manager::Incoming::Media {
                                steps: None,
                                hot,
                            },
                        )
                        .await;
                }
                None
            },
        )
        .await;
        load_result.map_err(|e| format!("load image model: {e}"))?;
        // The load time a choice between waiting and a plan around busy work reads.
        crate::distributed::rate_meter::record_load(model_name, started.elapsed().as_secs_f64());
    } else {
        // ALREADY RESIDENT: the pressure protocol above only runs on the load path,
        // so a generation against a warm image model never checked whether some
        // OTHER engine had meanwhile filled the card. That is the "edit -> enhance
        // -> edit" failure: the enhancer left a chat model resident and the second
        // edit died allocating its MMQ workspace. Ask for the family's runtime
        // headroom here too - reclaiming idle residents of other engines when, and
        // only when, the card would otherwise be too tight.
        // Runtime headroom for ONE generation of this family. Derived where the
        // engine exposes a derivation, else a family floor measured from the
        // engines' own peaks (T5/CLIP encode + DiT activations + VAE decode).
        // Covering only one family here is what let the failure come back on
        // /v1/images/generations with a Flux model after an enhance left a chat
        // model resident.
        let need = family_runtime_bytes(&state.huggingface_models_dir, loader, model_name, geom);
        if need > 0 {
            crate::inference::place::vram_manager::ensure_gpu_headroom("image", need, 0).await;
        }
    }
    crate::inference::place::vram_manager::touch("image");
    Ok(())
}

/// Handle image generation requests (Flux or Z-Image models)
pub(crate) async fn handle_image_generation(
    state: &APIServer,
    model_name: &str,
    request: &OllamaGenerateRequest,
) -> Result<Response, ApiError> {
    // One media job at a time: two diffusion engines cannot share these cards,
    // and letting them try is what produced the OOM storm (see `media_gate`).
    let _media_guard = state.media_lock_for(model_name, "image").await;

    // Extract image generation params from options
    let options = request.options.as_ref();
    let input_image = request
        .images
        .as_ref()
        .and_then(|imgs| imgs.first().cloned());
    // Apply the same per-image size cap the /v1/images/* multipart paths
    // use. The DefaultBodyLimit gates the WHOLE request body, so
    // without this check a single Ollama-shape POST could ship an outsized
    // base64 image through `images[0]` - the engine would then try to
    // decode + VAE-encode it and either OOM or take minutes. Estimate
    // decoded bytes from the b64 string length (base64 expands raw bytes
    // by ~4/3) so we reject before paying the decode cost.
    if let Some(ref b64) = input_image {
        let estimated_bytes = b64.len().saturating_mul(3) / 4;
        if let Err(e) = validate_image_input_size(estimated_bytes) {
            return Err(ApiError::Validation(e));
        }
    }
    let defaults = image_model_defaults(&state.huggingface_models_dir, model_name)
        .map_err(ApiError::Validation)?;
    let default_steps: u64 = defaults.steps as u64;
    let default_guidance: f64 = defaults.guidance;
    let default_size: u64 = defaults.size as u64;
    // Resolve seed: caller-provided wins, else pick + echo a random
    // one so the user can reproduce a generation they liked. Matches
    // the /v1/images/* behaviour from f8456d0.
    let resolved_seed = options
        .and_then(|o| o.get("seed").and_then(serde_json::Value::as_u64))
        .unwrap_or_else(rand_u64);
    let requested_steps_u64 = options
        .and_then(|o| o.get("num_steps").and_then(serde_json::Value::as_u64))
        .unwrap_or(default_steps);
    // Boundary check the caller-supplied num_steps before it reaches
    // the engine: a value like 100000 would pin the GPU on a single
    // /api/chat request. The check is symmetric with the /v1/images/*
    // endpoints' validation so chat-client behaviour matches the
    // OpenAI-shaped path.
    let requested_steps_u32 = u32::try_from(requested_steps_u64).unwrap_or(u32::MAX);
    if let Err(e) = validate_image_num_steps(requested_steps_u32) {
        return Err(ApiError::Validation(e));
    }
    let requested_height_u64 = options
        .and_then(|o| o.get("height").and_then(serde_json::Value::as_u64))
        .unwrap_or(default_size);
    let requested_width_u64 = options
        .and_then(|o| o.get("width").and_then(serde_json::Value::as_u64))
        .unwrap_or(default_size);
    // Bound-check caller-supplied dimensions before they reach
    // ImageGenParams. Without this an options.width=100000 would
    // try to allocate ~40 GB of latents (OOM/hang). Same cap as the
    // /v1/images/* parser so chat and OpenAI surfaces agree.
    let height_usize = usize::try_from(requested_height_u64).unwrap_or(usize::MAX);
    let width_usize = usize::try_from(requested_width_u64).unwrap_or(usize::MAX);
    // What the placement below must reserve denoise scratch for. Copy, so the
    // detached loader task can take it without cloning anything.
    let geom =
        crate::inference::place::runtime_demand::RequestGeometry::new(width_usize, height_usize);
    if let Err(e) = validate_image_dimensions(width_usize, height_usize) {
        return Err(ApiError::Validation(e));
    }
    // Clamp guidance + strength to the same ranges /v1/images/* uses.
    // clamp_finite_f64 also catches NaN / Inf coming in via the JSON
    // body - NaN strength feeds NaN into the noise mix and produces a
    // black image (or crashes the downstream kernel); Inf guidance
    // propagates NaN through Flux's embedded-guidance tensor. Either
    // value is nonsense the server shouldn't pass through.
    let raw_guidance = options
        .and_then(|o| o.get("guidance").and_then(serde_json::Value::as_f64))
        .unwrap_or(default_guidance);
    let raw_strength = options
        .and_then(|o| o.get("strength").and_then(serde_json::Value::as_f64))
        .unwrap_or(0.75);
    // Solver and sigma curve, both optional: the scheduler decides WHICH noise levels
    // the run visits, the sampler how it moves between two of them.
    let sampler_name = options
        .and_then(|o| o.get("sampler").and_then(serde_json::Value::as_str))
        .map(str::to_string);
    let lora_list =
        parse_loras(options.and_then(|o| o.get("loras"))).map_err(super::ApiError::Validation)?;
    let scheduler_name = options
        .and_then(|o| o.get("scheduler").and_then(serde_json::Value::as_str))
        .map(str::to_string);
    let params = ImageGenParams {
        step_reuse: step_reuse_from(options),
        negative_prompt: options
            .and_then(|o| o.get("negative_prompt"))
            .and_then(|v| v.as_str())
            .map(str::to_string),
        regions: parse_regions(options.and_then(|o| o.get("regions"))),
        mask: None,
        control_image: None,
        control_scale: 1.0,
        cancel: crate::inference::serve::cancel::CancelToken::new(),
        height: height_usize,
        width: width_usize,
        num_steps: requested_steps_u64 as usize,
        guidance: clamp_finite_f64(raw_guidance, 0.0, 30.0, default_guidance),
        seed: Some(resolved_seed),
        input_image,
        strength: clamp_finite_f64(raw_strength, 0.0, 1.0, 0.75),
        kontext: false,
        sampler: sampler_name.clone(),
        scheduler: scheduler_name.clone(),
        loras: lora_list.clone(),
    };

    let start = std::time::Instant::now();
    let caller = crate::inference::engine::cache_scope::CacheScope::current();
    let render_id = crate::api::request_id::render_id();

    if request.stream {
        // Streaming mode: start SSE immediately and show loading + generation progress.
        //
        // Getting the model up is `ensure_image_model_loaded_reporting`'s job, exactly as
        // on the non-streaming branch below. This route used to carry its OWN copy of the
        // family-to-loader dispatch so it could stream the loader's stage lines, and the
        // copy fell behind: it never grew an SDXL arm, so its `_ =>` default handed every
        // SDXL request to the Flux loader. The reporting channel is what removes the
        // reason to duplicate the table at all.
        let image_engine = state.image_engine.clone();
        let model_name_owned = model_name.to_string();
        let prompt = request.prompt.clone();
        // For re-planning a render that runs out of VRAM: this route names no size,
        // so it renders at the family default and reserves for that.
        let stream_state = state.clone();
        let node_s = state.node_name();
        let stream_geom = crate::inference::place::runtime_demand::RequestGeometry::new(
            defaults.size,
            defaults.size,
        );

        let stream = async_stream::stream! {
            // The media gate and the job record last as long as the render: the handler
            // returns with the response built, the stream is what renders.
            let _media_guard = _media_guard;
            let _registered = crate::inference::serve::cancel::registry::Entry::new(
                caller,
                &render_id,
                &params.cancel,
            );
            // Phase 1: get the model up, REPORTING - the single family-aware entry point,
            // which also owns the unload-on-family-switch, the headroom protocol and the
            // load retry cascade this route never had.
            {
                let (load_tx, mut load_rx) =
                    tokio::sync::mpsc::channel::<ImageEngineLoadingProgress>(32);
                let load_state = stream_state.clone();
                let load_model = model_name_owned.clone();
                // The load runs beside this generator so its stage lines can be forwarded
                // while it happens - and is ABORTED when the generator is dropped, so a
                // client that stops reading does not leave gigabytes loading for nobody.
                let mut load_task = AbortOnDrop(tokio::spawn(async move {
                    ensure_image_model_loaded_reporting(&load_state, &load_model, geom, Some(load_tx))
                        .await
                }));
                // Drained to CHANNEL CLOSE, not to the loader's own "done": a load that
                // lost its card retries, and each attempt announces a completion of its own.
                let mut load_failed: Option<String> = None;
                while let Some(ev) = load_rx.recv().await {
                    match ev {
                        ImageEngineLoadingProgress::Stage(msg) => {
                            let chunk = serde_json::json!({
                                "model": model_name_owned,
                                "created_at": crate::timestamp::now_rfc3339(),
                                "response": msg,
                                "done": false,
                                "node": node_s,
                            });
                            yield Ok::<_, axum::Error>(Event::default().data(chunk.to_string()));
                        }
                        ImageEngineLoadingProgress::Error(msg) => load_failed = Some(msg),
                        ImageEngineLoadingProgress::Done => {}
                    }
                }
                let outcome = match (&mut load_task.0).await {
                    Ok(r) => r,
                    Err(e) => Err(format!("image load task failed: {e}")),
                };
                if let Err(e) = outcome.map_err(|e| load_failed.unwrap_or(e)) {
                    error!("Failed to load image model: {e}");
                    let chunk = serde_json::json!({
                        "model": model_name_owned,
                        "created_at": crate::timestamp::now_rfc3339(),
                        "response": format!("Failed to load image model: {e}"),
                        "done": true,
                        "done_reason": "error",
                        "error": e,
                    });
                    yield Ok(Event::default().data(chunk.to_string()));
                    return;
                }
            }

            // Phase 2: Generate image with progress.
            //
            // An exhausted card is a placement that stopped being true, not a broken
            // render: re-plan one pressure rung further off the cards and render again.
            // Reachable from BOTH the failed call and the mid-render event, because the
            // denoise reports exhaustion as an event.
            let mut pressure = crate::inference::place::recover::Pressure::new();
            'render: loop {
            let attempt_params = params.clone();
            let _cg = crate::inference::serve::cancel::CancelGuard::new(attempt_params.cancel.clone());
            let _res = image_engine.generate_image_stream(&prompt, attempt_params).await;
            _cg.disarm();
            if let Err(e) = &_res {
                if crate::inference::place::ladder::is_out_of_memory(e)
                    && pressure.raise(&model_name_owned, e).is_some()
                {
                    let _ = replan_image(&stream_state, &model_name_owned, stream_geom).await;
                    continue 'render;
                }
            }
            match _res {
                Ok(mut rx) => {
                    while let Some(event) = rx.recv().await {
                        if let ImageStreamEvent::Error(msg) = &event {
                            if crate::inference::place::ladder::is_out_of_memory(msg)
                                && pressure.raise(&model_name_owned, msg).is_some()
                            {
                                let _ = replan_image(&stream_state, &model_name_owned, stream_geom).await;
                                continue 'render;
                            }
                        }
                        match event {
                            ImageStreamEvent::Progress { completed, total } => {
                                let chunk = serde_json::json!({
                                    "model": model_name_owned,
                                    "created_at": crate::timestamp::now_rfc3339(),
                                    "response": format_image_step_progress(completed, total),
                                    "done": false,
                                    "completed": completed,
                                    "total": total,
                                    "node": node_s,
                                });
                                yield Ok(Event::default().data(chunk.to_string()));
                            }
                            ImageStreamEvent::Complete { image_base64 } => {
                                let chunk = serde_json::json!({
                                    "model": model_name_owned,
                                    "created_at": crate::timestamp::now_rfc3339(),
                                    "response": format_seed_echo(resolved_seed),
                                    "done": true,
                                    "done_reason": "stop",
                                    "images": [image_base64],
                                });
                                yield Ok(Event::default().data(chunk.to_string()));
                            }
                            ImageStreamEvent::Error(e) => {
                                // Engine-layer log already emitted via
                                // log_engine_error; only the wire-format
                                // shaping happens here.
                                let chunk = serde_json::json!({
                                    "error": format!("Image generation error: {}", e),
                                });
                                yield Ok(Event::default().data(chunk.to_string()));
                            }
                        }
                    }
                }
                Err(e) => {
                    crate::inference::engine::log_engine_error("image", "stream-init", &e);
                    let chunk = serde_json::json!({
                        "error": format!("Error starting image generation: {e:#}"),
                    });
                    yield Ok(Event::default().data(chunk.to_string()));
                }
            }
            break;
            }
        };
        Ok(Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response())
    } else {
        // Non-streaming: route the family-aware ensure() so a request that
        // switches between Flux and Z-Image unloads the previous model first
        // (otherwise the second load races against the first's still-resident
        // weights and produces CUDA_ERROR_OUT_OF_MEMORY on tight 16 GB GPUs).
        // No explicit geometry on this route: reserve for what the family will
        // actually render, which is its own default size.
        // The family's default is a square side, and it is what this route renders.
        let side = defaults.size;
        let geom = crate::inference::place::runtime_demand::RequestGeometry::new(side, side);
        if let Err(e) = ensure_image_model_loaded(state, model_name, geom).await {
            error!("Failed to load image model: {}", e);
            let mut response = OllamaGenerateResponse::new(
                model_name.to_string(),
                format!("Failed to load image model: {}", e),
            );
            response.done = true;
            response.done_reason = Some("error".to_string());
            return Ok(Json(response).into_response());
        }

        let _registered = crate::inference::serve::cancel::registry::Entry::new(
            caller,
            &render_id,
            &params.cancel,
        );
        let _cg = crate::inference::serve::cancel::CancelGuard::new(params.cancel.clone());
        let _res = generate_image_resilient(state, model_name, geom, &request.prompt, params).await;
        _cg.disarm();
        match _res {
            Ok(rendered) => {
                let total_duration = start.elapsed().as_nanos() as u64;
                // Echo the seed in the assistant message body so the
                // GUI surfaces it to the user verbatim. They can
                // copy-paste this back into options.seed on the next
                // request to re-roll the same generation. (The
                // `images` field already carries the bytes; this
                // text annotation is the reproducibility hook.)
                let mut response = OllamaGenerateResponse::new(
                    model_name.to_string(),
                    format_seed_echo(rendered.seed),
                );
                response.done = true;
                response.done_reason = Some("stop".to_string());
                response.total_duration = Some(total_duration);
                response.images = Some(vec![rendered.png_base64]);
                Ok(Json(response).into_response())
            }
            Err(e) => {
                if let Some(refusal) = refused_parameter(e.as_ref()) {
                    return Err(refusal);
                }
                error!("Image generation error: {}", e);
                let mut response = OllamaGenerateResponse::new(
                    model_name.to_string(),
                    format!("Image generation error: {}", e),
                );
                response.done = true;
                response.done_reason = Some("error".to_string());
                Ok(Json(response).into_response())
            }
        }
    }
}

// ------------
// OpenAI-compatible image generation
// ------------
