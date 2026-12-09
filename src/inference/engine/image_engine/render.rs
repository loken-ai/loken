//! Part of `impl ImageEngine`, split out of the parent module.
//!
//! Rust lets one inherent impl live in several modules of a crate, so this is the
//! same impl - only the file changed. Methods that were private are `pub(super)`
//! here, which is the reach they had when they sat beside their callers.

use super::*;
use crate::inference::sample::StepSink;

impl ImageEngine {
    /// Generate an image from a text prompt (non-streaming).
    /// Returns base64-encoded PNG.
    pub async fn generate_image(
        &self,
        prompt: &str,
        params: ImageGenParams,
    ) -> Result<String, Box<dyn std::error::Error + Send + Sync>> {
        self.generate_image_seeded(prompt, params)
            .await
            .map(|r| r.png_base64)
    }

    /// Generate an image and report the seed it was drawn from, which is the caller's
    /// or a fresh one when the request named none (see [`ImageGenParams::resolve_seed`]).
    pub async fn generate_image_seeded(
        &self,
        prompt: &str,
        mut params: ImageGenParams,
    ) -> Result<RenderedImage, Box<dyn std::error::Error + Send + Sync>> {
        let model_state = self.model_state.clone();
        let prompt = prompt.to_string();
        let seed = params.resolve_seed();
        let fidelity = self.fidelity;

        let result = tokio::task::spawn_blocking(move || -> AnyResult<String> {
            let mut guard = model_state.blocking_lock();
            let state = guard
                .as_mut()
                .ok_or_else(|| anyhow!("Image model not loaded"))?;
            render_on(
                state,
                fidelity,
                &prompt,
                &params,
                seed,
                &crate::inference::sample::no_progress,
            )
        })
        .await?;

        result
            .map(|png_base64| RenderedImage { png_base64, seed })
            .map_err(boxed_engine_error)
    }

    /// Render several requests as one batch through the denoiser, one image per request
    /// in request order, each from its own seed.
    ///
    /// The requests share a size, a step count, a solver, a sigma curve and an adapter
    /// set, and none carries a source image, a mask or a control image (see
    /// [`ImageBatchKey`]). `None` when the resident family does not render in batches or a
    /// request asks for something it refuses; the caller then renders each alone, which
    /// also answers the refusal.
    pub async fn generate_batch(
        &self,
        mut jobs: Vec<(String, ImageGenParams)>,
    ) -> Result<Option<Vec<BatchedImage>>, Box<dyn std::error::Error + Send + Sync>> {
        let seeds: Vec<u64> = jobs.iter_mut().map(|(_, p)| p.resolve_seed()).collect();
        let model_state = self.model_state.clone();
        let presence = self.presence_cell();
        let fidelity = self.fidelity;
        let result =
            tokio::task::spawn_blocking(move || -> AnyResult<Option<Vec<BatchedImage>>> {
                let mut guard = model_state.blocking_lock();
                let state = guard
                    .as_mut()
                    .ok_or_else(|| anyhow!("Image model not loaded"))?;
                super::remember(&presence, state);
                if jobs.iter().any(|(_, p)| {
                    MediaCapabilities::of(&state.model)
                        .refuse_unsupported(family_of_model(&state.model), p)
                        .is_err()
                }) {
                    return Ok(None);
                }
                let _precision = crate::inference::media::precision::GemmPrecision::pin(
                    render_reduces(&state.model, fidelity),
                );
                let LoadedImageModel::Sdxl(pipe) = &mut state.model else {
                    return Ok(None);
                };
                render_sdxl_batch(pipe, &jobs, &seeds).map(Some)
            })
            .await?;
        result.map_err(boxed_engine_error)
    }

    /// Generate an image with streaming progress updates.
    ///
    /// A request with no seed renders from a fresh one; a caller that echoes the seed
    /// resolves it first with [`ImageGenParams::resolve_seed`].
    pub async fn generate_image_stream(
        &self,
        prompt: &str,
        mut params: ImageGenParams,
    ) -> Result<
        tokio::sync::mpsc::Receiver<ImageStreamEvent>,
        Box<dyn std::error::Error + Send + Sync>,
    > {
        let model_state = self.model_state.clone();
        let presence = self.presence_cell();
        let prompt = prompt.to_string();
        let seed = params.resolve_seed();
        let fidelity = self.fidelity;
        // Channel size sized to a comfortable HD-mode (Z-Image 18 steps,
        // Flux schnell HD 8 steps) plus a buffer for late receivers.
        // 64 is well above any sane num_steps and keeps the producer
        // from blocking when the SSE consumer is briefly slow.
        let (tx, rx) = tokio::sync::mpsc::channel::<ImageStreamEvent>(64);

        std::thread::spawn(move || {
            let mut guard = model_state.blocking_lock();
            let state = match guard.as_mut() {
                Some(s) => s,
                None => {
                    let _ =
                        tx.blocking_send(ImageStreamEvent::Error("Image model not loaded".into()));
                    return;
                }
            };
            super::remember(&presence, state);

            let progress = |completed, total| {
                let _ = tx.blocking_send(ImageStreamEvent::Progress { completed, total });
            };
            match render_on(state, fidelity, &prompt, &params, seed, &progress) {
                Ok(base64_png) => {
                    let _ = tx.blocking_send(ImageStreamEvent::Complete {
                        image_base64: base64_png,
                    });
                }
                Err(e) => {
                    crate::inference::engine::log_engine_error("image", "generate", &e);
                    let _ = tx.blocking_send(ImageStreamEvent::Error(format!("{e:#}")));
                }
            }
        });

        Ok(rx)
    }
}

/// Render one image on the resident model: the one path both entry points share.
///
/// Every family draws its noise from `seed` and reports its denoise steps to `on_step`,
/// so a streaming caller sees the same progress whichever family is resident.
/// The render's GEMMs run at the precision `fidelity` and the family allow.
fn render_on(
    state: &mut LoadedImageModelState,
    fidelity: crate::inference::engine::llm_engine::Fidelity,
    prompt: &str,
    params: &ImageGenParams,
    seed: u64,
    on_step: StepSink,
) -> AnyResult<String> {
    MediaCapabilities::of(&state.model)
        .refuse_unsupported(family_of_model(&state.model), params)
        .map_err(anyhow::Error::new)?;
    state.device.set_seed(seed)?;

    let _precision = crate::inference::media::precision::GemmPrecision::pin(render_reduces(
        &state.model,
        fidelity,
    ));
    // The model's pace counts the denoise steps of the render, beside other requests or alone.
    let (_, running) = crate::inference::engine::llm_engine::requests_on(None);
    let pace = crate::inference::engine::llm_engine::Pace::of_model(&state.name);
    let (signature, held) = plan_signature(state);
    pace.placed(signature, held);
    let job = std::cell::RefCell::new(pace.steps(Some(params.num_steps as u64), running > 0));
    let counted = |completed: usize, total: usize| {
        let mut job = job.borrow_mut();
        job.runs(total as u64);
        job.step();
        on_step(completed, total);
    };
    let on_step: StepSink = &counted;

    match &mut state.model {
        LoadedImageModel::Flux(flux_state) => generate_flux_image(
            flux_state,
            &state.device,
            state.dtype,
            prompt,
            params,
            on_step,
        ),
        LoadedImageModel::ZImage(zimg_state) => generate_zimage(
            &state.device,
            state.dtype,
            zimg_state,
            prompt,
            params,
            on_step,
        ),
        LoadedImageModel::Flux2(flux2_state) => crate::inference::engine::flux2_engine::generate(
            flux2_state,
            prompt,
            params.width,
            params.height,
            params.num_steps,
            params.guidance as f32,
            seed,
            &params.cancel,
            on_step,
        ),
        LoadedImageModel::QwenImage(qwen_state) => match &params.input_image {
            // Instruction edit: the loaded checkpoint IS the edit DiT, conditioned on the
            // source image.
            Some(src) => crate::inference::engine::qwen_image_engine::generate_edit(
                qwen_state,
                prompt,
                src,
                params.width,
                params.height,
                params.num_steps,
                params.guidance as f32,
                seed,
                &params.cancel,
                params.negative_prompt.as_deref(),
                on_step,
            ),
            None => crate::inference::engine::qwen_image_engine::generate(
                qwen_state,
                prompt,
                params.width,
                params.height,
                params.num_steps,
                params.guidance as f32,
                seed,
                &params.cancel,
                params.step_reuse,
                params.negative_prompt.as_deref(),
                on_step,
            ),
        },
        LoadedImageModel::Boogu(boogu_state) => crate::inference::engine::boogu_engine::generate(
            boogu_state,
            prompt,
            params.width,
            params.height,
            params.num_steps,
            params.guidance as f32,
            seed,
            &params.cancel,
            on_step,
        ),
        LoadedImageModel::Sdxl(pipe) => render_sdxl(pipe, prompt, params, seed, on_step),
    }
}

/// SDXL, several requests denoised as one batch. The adapters, the solver and the decode
/// tiling are set once from the first request, which [`ImageBatchKey`] makes them share.
/// The answer to one row of a batch: its image, or why it has none.
pub type BatchedImage = Result<RenderedImage, String>;

fn render_sdxl_batch(
    pipe: &mut crate::inference::model::sdxl::pipeline::SdxlPipeline,
    jobs: &[(String, ImageGenParams)],
    seeds: &[u64],
) -> AnyResult<Vec<BatchedImage>> {
    use crate::inference::model::sdxl::pipeline::SdxlRow;
    use crate::inference::model::sdxl::sampling::{SamplerKind, SchedulerKind};
    let Some((_, first)) = jobs.first() else {
        return Ok(Vec::new());
    };
    pipe.set_loras(&first.loras)
        .map_err(|e| anyhow!("lora: {e}"))?;
    pipe.set_control(None, first.control_scale)
        .map_err(|e| anyhow!("control image: {e}"))?;
    pipe.set_sampling(
        first
            .sampler
            .as_deref()
            .map(SamplerKind::parse)
            .unwrap_or_default(),
        first
            .scheduler
            .as_deref()
            .map(SchedulerKind::parse)
            .unwrap_or_default(),
    );
    let tile = super::vae_decode_tile(pipe.vae_device(), first.width, first.height);
    pipe.set_vae_tile(tile.map(|t| (t, VAE_TILE_OVERLAP)));
    let rows: Vec<SdxlRow<'_>> = jobs
        .iter()
        .zip(seeds)
        .map(|((prompt, params), seed)| SdxlRow {
            prompt,
            negative: negative_of(params),
            guidance: params.guidance as f32,
            seed: *seed,
            cancel: Some(&params.cancel),
        })
        .collect();
    info!(
        "sdxl: {} requests in one batch at {}x{}, {} steps",
        rows.len(),
        first.width,
        first.height,
        first.num_steps
    );
    let images = pipe
        .generate_batch(
            &rows,
            first.width,
            first.height,
            first.num_steps,
            &crate::inference::sample::no_progress,
        )
        .map_err(|e| anyhow!("sdxl batch: {e}"))?;
    images
        .into_iter()
        .zip(seeds)
        .map(|(rgb, seed)| match rgb {
            // A row whose request went away left the pass; it is answered on its own.
            None => Ok(Err("generation cancelled (client disconnected)".to_string())),
            Some(rgb) => Ok(Ok(RenderedImage {
                png_base64: rgb_to_png_base64(rgb, first.width, first.height)?,
                seed: *seed,
            })),
        })
        .collect()
}

/// SDXL: attach this request's adapters, control image and solver, then sample.
///
/// Adapters and the control image are per REQUEST: whatever the last request left is
/// cleared before this one's is applied, so a later render is never styled or posed by
/// conditioning its caller did not ask for. The media gate runs one generation at a
/// time, so plain fields on the pipeline are enough.
fn render_sdxl(
    pipe: &mut crate::inference::model::sdxl::pipeline::SdxlPipeline,
    prompt: &str,
    params: &ImageGenParams,
    seed: u64,
    on_step: StepSink,
) -> AnyResult<String> {
    use crate::inference::model::sdxl::sampling::{SamplerKind, SchedulerKind};
    let n = pipe
        .set_loras(&params.loras)
        .map_err(|e| anyhow!("lora: {e}"))?;
    if !params.loras.is_empty() {
        info!("sdxl: {} lora(s) on {n} projections", params.loras.len());
    }
    pipe.set_control(params.control_image.as_deref(), params.control_scale)
        .map_err(|e| anyhow!("control image: {e}"))?;
    if params.control_image.is_some() {
        info!(
            "sdxl: structural conditioning at {:.2}",
            params.control_scale
        );
    }
    pipe.set_sampling(
        params
            .sampler
            .as_deref()
            .map(SamplerKind::parse)
            .unwrap_or_default(),
        params
            .scheduler
            .as_deref()
            .map(SchedulerKind::parse)
            .unwrap_or_default(),
    );
    let tile = super::vae_decode_tile(pipe.vae_device(), params.width, params.height);
    if let Some(t) = tile {
        info!("sdxl VAE: whole-image decode does not fit; tiling at {t} latent px");
    }
    pipe.set_vae_tile(tile.map(|t| (t, VAE_TILE_OVERLAP)));
    let rgb = match params.input_image.as_deref() {
        // img2img: the source is resized to the render size, since the sampler works on
        // one latent grid.
        Some(src) => {
            let init = decode_base64_to_rgb8(src, params.width, params.height)?;
            pipe.generate_img2img(
                prompt,
                negative_of(params),
                &init,
                params.width,
                params.height,
                params.num_steps,
                params.guidance as f32,
                params.strength as f32,
                seed,
                Some(&params.cancel),
                on_step,
            )
            .map_err(|e| anyhow!("sdxl img2img: {e}"))?
        }
        None => pipe
            .generate(
                prompt,
                negative_of(params),
                params.width,
                params.height,
                params.num_steps,
                params.guidance as f32,
                seed,
                Some(&params.cancel),
                on_step,
            )
            .map_err(|e| anyhow!("sdxl generate: {e}"))?,
    };
    rgb_to_png_base64(rgb, params.width, params.height)
}
