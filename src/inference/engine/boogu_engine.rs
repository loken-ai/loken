//! Boogu-Image text-to-image engine. Pipeline: Qwen3-VL-8B encode -> DMD few-step student DiT
//! -> FLUX VAE decode -> PNG.
//!
//! All heavy components are RESIDENT: the fp8 checkpoints are folded + re-quantized to Q8_0 once
//! at load (fp8_scaled QVarBuilder) and placed by HeteroPlan (DiT undivided on the fastest GPU
//! that fits, encoder on the best-fit remaining device, OOM-fallback cascade; never hardcoded).
//! The sampler is the DMD student predict/renoise loop and the conditioning byte-matches the
//! reference pipeline's chat template; both are validated against the official implementation
//! (see native_boogu_dit's ref-diff tests).

use anyhow::{anyhow, Result as AnyResult};

use crate::inference::model::boogu::dit::BooguTransformer2DModel;
use crate::inference::model::flux::vae::{AutoEncoder, Config as VaeConfig};
use crate::inference::model::qwen3vl::textenc::Qwen3VlTextEncoder;
use crate::inference::place::ladder::load_blocks_reserving;
use crate::tensor::DType;
use crate::tensor::{Device, Tensor as NT};

/// Relative paths under `huggingface_models_dir`.
pub(crate) const REL_DIT: &str = "boogu/diffusion_models/boogu_image_turbo_fp8_scaled.safetensors";
const REL_ENC: &str = "boogu/text_encoders/qwen3vl_8b_fp8_scaled.safetensors";
const REL_VAE: &str = "boogu/vae/flux1_vae_bf16.safetensors";
/// Qwen3-VL shares the Qwen2 BPE tokenizer (vocab 151936); reuse the local Qwen2.5-VL one.
const REL_TOK: &str = "qwen2.5-vl/tokenizer.json";

const NEG_PROMPT: &str = "blurry, low quality, distorted, ugly, deformed";

/// The DiT conditions on the Qwen3-VL hidden states over the FULL chat-templated sequence,
/// exactly as the reference pipeline builds it: `apply_chat_template([system, user])` with the
/// official T2I system prompt (`SYSTEM_PROMPT_4_T2I_UNIFIED`), NO assistant generation prompt,
/// and NO tokens dropped (the reference passes the whole sequence, system prompt included; only
/// vision-token features are ever removed, which a text-to-image prompt has none of).
const SYS_PREFIX: &str = "<|im_start|>system\nYou are a helpful assistant that generates high-quality images based on user instructions. The instructions are as follows.<|im_end|>\n<|im_start|>user\n";
const SYS_SUFFIX: &str = "<|im_end|>\n";

/// Resident state: the DiT (Q8_0, on the fastest GPU), the Qwen3-VL encoder (Q8_0, on a second
/// GPU when one has room, else CPU), the FLUX VAE, and the tokenizer. Everything is quantized to
/// Q8_0 ONCE at load and kept RESIDENT across generations - `generate` reuses these, it never
/// reloads or requantizes. The DiT (~10 GB) and encoder (~9 GB) do not co-fit one 16 GB GPU, so
/// they are placed on separate GPUs (same policy as qwen_image_engine).
pub struct BooguModelState {
    /// DiT, its blocks distributed across devices by the plan. Run 2x/step under CFG - the hot path.
    dit: BooguTransformer2DModel,
    /// The DiT's I/O device (its input latent + output live here; == `dit.input_device()`).
    dit_device: Device,
    /// Qwen3-VL text encoder, its layers distributed by the plan (placement is never hardcoded).
    encoder: Qwen3VlTextEncoder,
    /// FLUX VAE decoder (facade substrate; handles the latent scale/shift internally).
    vae: AutoEncoder,
    /// Facade device the VAE decodes on (the DiT's GPU).
    vae_facade_dev: crate::tensor::Device,
    /// CPU copy of the FLUX VAE (~160 MB), the never-OOM fallback: the DiT stays resident on the
    /// GPU, so a large (1k-2k) VAE upsampling can exceed the GPU's remaining VRAM even tiled.
    vae_cpu: AutoEncoder,
    tokenizer: tokenizers::Tokenizer,
    /// Leading tokens dropped from the encoder output. 0 for text-to-image: the reference
    /// pipeline conditions on the FULL templated sequence (kept for the edit path, which removes
    /// vision-token features).
    drop_idx: usize,
}

impl BooguModelState {
    /// The formats the matrices of the DiT are held in, joined with `+`.
    pub fn running_format(&self) -> Option<String> {
        self.dit.running_format()
    }

    /// Whether the DiT is running split across devices - see
    /// [`BooguTransformer2DModel::is_split`].
    pub fn dit_is_split(&self) -> bool {
        self.dit.is_split()
    }
}

/// Native generation side of the family (Boogu-Image is a 1K-resolution model per its card):
/// the geometry the measured reserve below was taken at.
const NATIVE_SIDE: usize = 1024;
/// The FLUX VAE's spatial reduction and the widest channel count of its last decoder level.
const VAE_STRIDE: usize = 8;
const VAE_DECODER_WIDTH: usize = 128;

/// VRAM one generation needs FREE beyond the weights at `width x height`: the one figure
/// the load placement and the admission both plan against.
///
/// The measured reserve scaled linearly by the DiT's token count (image patches plus the
/// padded caption), never below the VAE decode, which is a sequential phase. Once a render
/// of this shape has been measured, the measurement replaces the estimate.
pub fn runtime_headroom_bytes(dit: &std::path::Path, width: usize, height: usize) -> u64 {
    use crate::inference::place::runtime_demand as demand;
    let vae = demand::vae_decode_bytes(height, width, VAE_DECODER_WIDTH);
    // A projection dequantises its weight before its product, in F32 on a card without BF16
    // matrix units: the largest weight's copy is kept whatever the image's size.
    let dequant = crate::inference::load::fp8_scaled::largest_2d_elems(dit)
        * std::mem::size_of::<f32>() as u64;
    demand::planning_demand(
        "boogu",
        width,
        height,
        demand::scale_measured(&measured_at_native(), dit_tokens(width, height))
            .max(vae)
            .max(dequant),
    )
}

/// The runtime scratch one generation was measured to need at `NATIVE_SIDE` square.
fn measured_at_native() -> crate::inference::place::runtime_demand::MeasuredReserve {
    crate::inference::place::runtime_demand::MeasuredReserve {
        bytes: 5 << 30,
        reference_tokens: dit_tokens(NATIVE_SIDE, NATIVE_SIDE),
    }
}

/// Tokens the DiT attends over at `width x height`: image patches plus the padded caption.
fn dit_tokens(width: usize, height: usize) -> usize {
    let cfg = crate::inference::model::boogu::dit::Config::default();
    crate::inference::place::runtime_demand::latent_tokens(
        height,
        width,
        VAE_STRIDE,
        cfg.patch_size,
    ) + crate::inference::engine::image_engine::FLUX_TEXT_TOKENS
}

/// Size of the family's HOT component checkpoint (the DiT) - the figure the pressure protocol
/// needs BEFORE the engine load runs. 0 when the file is absent.
pub fn hot_component_bytes(hf_models_dir: &str) -> u64 {
    std::fs::metadata(std::path::Path::new(hf_models_dir).join(REL_DIT))
        .map(|m| m.len())
        .unwrap_or(0)
}
/// Deterministic gaussian noise source (Box-Muller over splitmix64). ONE stateful stream per
/// generation, drawn from sequentially - mirroring the reference pipeline's single torch
/// `generator` that produces the init latent AND every renoise draw. Separate per-draw streams
/// with related seeds are NOT independent (xorshift/LCG state relations survive the whole
/// stream), and the DMD renoise assumes fresh white noise each step: correlated re-injections
/// leave structured residue the denoiser was never trained to remove.
struct NoiseRng {
    s: u64,
}

impl NoiseRng {
    fn new(seed: u64) -> Self {
        // splitmix64 scrambles the (possibly tiny) user seed into a well-mixed state.
        NoiseRng {
            s: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    fn next_u64(&mut self) -> u64 {
        // splitmix64: sequential, full-period, avalanching - draws are independent.
        self.s = self.s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn fill(&mut self, n: usize) -> Vec<f32> {
        let mut u = || (self.next_u64() >> 11) as f32 / (1u64 << 53) as f32;
        (0..n)
            .map(|_| {
                let (a, b) = (u().max(1e-9), u());
                (-2.0 * a.ln()).sqrt() * (std::f32::consts::TAU * b).cos()
            })
            .collect()
    }
}

/// The pixel side of an image whose latent is `latent` wide.
pub fn pixels_of_latent(latent: usize) -> usize {
    latent * VAE_STRIDE
}

/// Load the Boogu DiT of `dit_path` through the ladder.
///
/// Each card keeps free the runtime reserve a render of `geom` takes.
/// A card that runs out of memory during the build hands the blocks to the next rung.
pub fn load_dit(
    dit_path: &std::path::Path,
    geom: crate::inference::place::runtime_demand::RequestGeometry,
    narrows: bool,
    cancel: Option<&crate::inference::serve::cancel::CancelToken>,
) -> AnyResult<BooguTransformer2DModel> {
    let gpu_reserve = runtime_headroom_bytes(dit_path, geom.width, geom.height);
    tracing::info!(
        "Boogu runtime reserve for {}x{}: {:.2} GB/GPU",
        geom.width,
        geom.height,
        gpu_reserve as f64 / 1e9
    );
    // Held as stored, each value takes twice the bytes the file stores it in.
    let held_per_stored = if narrows { 1 } else { 2 };
    let dit_sz = std::fs::metadata(dit_path).map_or(0, |m| m.len() * held_per_stored);
    // The plan distributes the main stack, double-stream then single-stream blocks. Undivided
    // on the fastest GPU that fits (hot path); OOM-fallback cascade -> split -> CPU (never OOM).
    let dit_blocks = crate::inference::load::shapes::Shapes::read(&[dit_path])
        .map(|s| {
            crate::inference::model::boogu::dit::Config::default().with_depths_of(&s.canonical())
        })
        .map_err(|e| anyhow!("Boogu DiT: {e}"))?
        .stack_blocks();
    let dit_path_str = dit_path.to_string_lossy().to_string();
    load_blocks_reserving(
        dit_blocks,
        dit_sz,
        gpu_reserve,
        "Boogu DiT",
        cancel,
        |plan| {
            BooguTransformer2DModel::load_cancellable(&dit_path_str, plan, narrows, cancel)
                .map_err(|e| anyhow!("{e}"))
        },
    )
}

/// Load Boogu RESIDENT: the DiT (Q8_0) on `primary` (the fastest GPU), the Qwen3-VL encoder (Q8_0)
/// on a second GPU (or CPU on a single-GPU host), and the FLUX VAE - all quantized once and kept
/// across generations. `generate` reuses them; nothing is reloaded or requantized per request.
pub fn load(
    hf_models_dir: &str,
    primary: &Device,
    geom: crate::inference::place::runtime_demand::RequestGeometry,
    narrows: bool,
    cancel: Option<&crate::inference::serve::cancel::CancelToken>,
) -> AnyResult<BooguModelState> {
    let base = std::path::Path::new(hf_models_dir);
    let dit_path = base.join(REL_DIT);
    let enc_path = base.join(REL_ENC);
    let vae_path = base.join(REL_VAE);
    let tok_path = base.join(REL_TOK);
    for (p, what) in [
        (&dit_path, "DiT"),
        (&enc_path, "encoder"),
        (&vae_path, "VAE"),
        (&tok_path, "tokenizer"),
    ] {
        if !p.exists() {
            return Err(anyhow!("Boogu {what} not found at {}", p.display()));
        }
    }

    let tokenizer =
        tokenizers::Tokenizer::from_file(&tok_path).map_err(|e| anyhow!("Boogu tokenizer: {e}"))?;
    // The reference pipeline conditions on the FULL templated sequence (system prompt included) -
    // nothing is dropped for text-to-image.
    let drop_idx = 0usize;

    // Placement is decided by the ladder (fastest-GPU-first, spill to the next GPU then CPU) -
    // NEVER a hardcoded device. The DiT is placed first; the encoder is placed on what the
    // cards offer once the DiT is resident.
    let _ = primary; // placement comes from the plan, not the caller's hint
    let gpu_reserve = runtime_headroom_bytes(&dit_path, geom.width, geom.height);
    let dit = load_dit(&dit_path, geom, narrows, cancel)?;

    let enc_sz = std::fs::metadata(&enc_path).map(|m| m.len()).unwrap_or(0);
    // One-shot encoder: best-fit remaining device (undivided on the fastest GPU that still fits,
    // e.g. GPU1 whole rather than splitting GPU0's leftover); same OOM-fallback cascade.
    let enc_layers =
        crate::inference::model::qwen3vl::textenc::Config::from_checkpoint(&[&enc_path])
            .map_err(|e| anyhow!("Boogu encoder: {e}"))?
            .n_layers;
    let enc_path_str = enc_path.to_string_lossy().to_string();
    let encoder = load_blocks_reserving(
        enc_layers,
        enc_sz,
        gpu_reserve,
        "Boogu encoder",
        cancel,
        |plan| {
            Qwen3VlTextEncoder::load_cancellable(&enc_path_str, plan, cancel)
                .map_err(|e| anyhow!("{e}"))
        },
    )?;

    // The DiT's I/O device (where its output lands) is where the VAE decodes.
    let dit_input_device = dit.input_device().clone();
    // FLUX VAE (small, ~160 MB) on the DiT's I/O device (the facade IS native).
    let vae_facade_dev = dit_input_device.clone();
    let vae_native_dev = dit_input_device.clone();
    let vae_vb = unsafe {
        crate::tensor::VarBuilder::from_files(
            &[vae_path.to_string_lossy().to_string()],
            crate::tensor::DType::F32,
            &vae_native_dev,
        )
        .map_err(|e| anyhow!("Boogu VAE VarBuilder: {e}"))?
    };
    let vae = AutoEncoder::new(&VaeConfig::schnell(), vae_vb)
        .map_err(|e| anyhow!("Boogu VAE load: {e}"))?;

    // CPU copy for the never-OOM decode fallback (small: ~160 MB).
    let vae_cpu_vb = unsafe {
        crate::tensor::VarBuilder::from_files(
            &[vae_path.to_string_lossy().to_string()],
            crate::tensor::DType::F32,
            &crate::tensor::Device::Cpu,
        )
        .map_err(|e| anyhow!("Boogu VAE CPU VarBuilder: {e}"))?
    };
    let vae_cpu = AutoEncoder::new(&VaeConfig::schnell(), vae_cpu_vb)
        .map_err(|e| anyhow!("Boogu VAE CPU load: {e}"))?;

    Ok(BooguModelState {
        dit,
        dit_device: dit_input_device,
        encoder,
        vae,
        vae_facade_dev,
        vae_cpu,
        tokenizer,
        drop_idx,
    })
}

/// Generate one image. Encodes positive + negative prompts (loading then dropping the encoder),
/// runs the flow-match Euler sampler with CFG on the resident DiT, then FLUX-VAE-decodes to a PNG
/// base64 string.
pub fn generate(
    state: &BooguModelState,
    prompt: &str,
    width: usize,
    height: usize,
    num_steps: usize,
    guidance: f32,
    seed: u64,
    cancel: &crate::inference::serve::cancel::CancelToken,
    on_step: crate::inference::sample::StepSink,
) -> AnyResult<String> {
    let dev = &state.dit_device;
    let steps = num_steps.max(1);
    // Boogu-Turbo reference default is CFG 1.0 (distilled without classifier-free guidance).
    let cfg_scale = if guidance > 0.0 { guidance } else { 1.0 };
    // FLUX VAE downsample 8; latent is 16-channel.
    let (lh, lw) = (height / 8, width / 8);
    if lh == 0 || lw == 0 {
        return Err(anyhow!("Boogu: image too small ({width}x{height})"));
    }

    // 1) Encode positive + negative prompts on the RESIDENT encoder (its own GPU), then move the
    //    conditioning to the DiT's device. No load/requantize here - the encoder stays resident.
    let dit = &state.dit;
    let (txt, txt_len, neg, neg_len) = {
        // Wrap in the Qwen chat template and drop the system prefix (only the user prompt conditions).
        let pos_tpl = format!("{SYS_PREFIX}{prompt}{SYS_SUFFIX}");
        let neg_tpl = format!("{SYS_PREFIX}{NEG_PROMPT}{SYS_SUFFIX}");
        let p = state
            .encoder
            .encode_text(&state.tokenizer, &pos_tpl, state.drop_idx)
            .map_err(|e| anyhow!("Boogu encode+: {e}"))?;
        let n = state
            .encoder
            .encode_text(&state.tokenizer, &neg_tpl, state.drop_idx)
            .map_err(|e| anyhow!("Boogu encode-: {e}"))?;
        let pl = p.shape().dims()[0];
        let nl = n.shape().dims()[0];
        (p.to_device(dev)?, pl, n.to_device(dev)?, nl)
    };

    // 2) Init the noise latent [in_ch, lh, lw] on the DiT's device (the DiT is already resident).
    let in_ch = dit.in_channels();
    let latn = in_ch * lh * lw;
    let mut rng = NoiseRng::new(seed);
    let mut x = NT::from_vec_f32(rng.fill(latn), (in_ch, lh, lw))?.to_device(dev)?;

    // 3) DMD student few-step sampler (the Boogu-Turbo distillation). NOT flow-match Euler: the
    //    turbo model is a Distribution-Matching-Distillation student and inference is a
    //    predict-then-renoise loop over an ASCENDING sigma schedule where sigma is the DATA weight
    //    (sigma=1 => clean, sigma=0 => noise), the opposite of the flow-match convention.
    //      sigmas = linspace(conditioning_sigma, 1.0, steps+1)[:-1]  (conditioning_sigma = 0.001)
    //      predict:  x0 = latents + (1 - sigma) * model_pred     (model_pred = raw DiT output)
    //      renoise:  latents = (1 - sigma_next) * noise + sigma_next * x0   (fresh noise per step)
    //    The distilled student runs WITHOUT classifier-free guidance (guidance is forced to 1.0),
    //    so there is a single conditional forward per step and the negative prompt is unused.
    let _ = (&neg, neg_len, cfg_scale);
    const CONDITIONING_SIGMA: f32 = 0.001;
    let sig: Vec<f32> = (0..steps)
        .map(|k| CONDITIONING_SIGMA + (k as f32) * (1.0 - CONDITIONING_SIGMA) / steps as f32)
        .collect();
    on_step(0, steps);
    for i in 0..steps {
        cancel.bail()?;
        let sigma = sig[i];
        // predict: x0 = x + (1 - sigma) * model_pred
        let pred = dit.forward(&x, sigma, &txt, txt_len)?;
        let x0 = x.add(&pred.affine(1.0 - sigma, 0.0)?)?;
        if i + 1 < steps {
            // renoise to the next (higher = cleaner) sigma with fresh gaussian noise drawn from
            // the SAME sequential stream as the init latent (independent across steps).
            let sn = sig[i + 1];
            let nz = NT::from_vec_f32(rng.fill(latn), (in_ch, lh, lw))?.to_device(dev)?;
            x = nz.affine(1.0 - sn, 0.0)?.add(&x0.affine(sn, 0.0)?)?;
        } else {
            x = x0;
        }
        on_step(i + 1, steps);
    }

    // 4) FLUX VAE decode: [in_ch, lh, lw] -> facade [1, in_ch, lh, lw] -> [1, 3, H, W]. The DiT
    //    stays resident on this GPU, so the VAE's 8x upsampling of a 1k-2k image can exceed the
    //    remaining VRAM. Tiled decode bounds peak VRAM (a small latent is a single tile = plain
    //    decode); on any failure (OOM), fall back to the resident CPU VAE, which never OOMs.
    let lat = &x
        .unsqueeze(0)?
        .to_device(&state.vae_facade_dev)
        .map_err(|e| anyhow!("Boogu latent->facade: {e}"))?;
    let img = match state.vae.decode_tiled(lat, 64, 8) {
        Ok(img) => img,
        Err(e) => {
            tracing::warn!("Boogu VAE GPU decode failed ({e}); falling back to CPU VAE");
            let lat_cpu = &x
                .unsqueeze(0)?
                .to_device(&crate::tensor::Device::Cpu)
                .map_err(|e| anyhow!("Boogu latent->CPU facade: {e}"))?;
            state
                .vae_cpu
                .decode(lat_cpu)
                .map_err(|e| anyhow!("Boogu VAE CPU decode: {e}"))?
        }
    };
    let img = &img
        .to_dtype(DType::F32)
        .map_err(|e| anyhow!("Boogu image to f32: {e}"))?;

    // 5) Last 3 dims [3, H, W], range ~[-1, 1] -> RGB PNG -> base64.
    crate::inference::media::image_processor::signed_image_to_png_base64(img)
        .map_err(|e| anyhow!("Boogu PNG encode: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reserve follows the request and meets the measured figure at the native size.
    #[test]
    fn the_reserve_scales_with_the_request_from_the_measured_point() {
        let none = std::path::Path::new("no-checkpoint.safetensors");
        let native = runtime_headroom_bytes(none, NATIVE_SIDE, NATIVE_SIDE);
        assert!(native >= measured_at_native().bytes);
        assert!(runtime_headroom_bytes(none, 512, 512) < native);
        assert!(runtime_headroom_bytes(none, 2048, 2048) > native);
    }

    /// A small image's reserve still holds the F32 copy of the checkpoint's largest weight.
    #[test]
    fn a_small_image_keeps_room_for_the_largest_weight() {
        use safetensors::tensor::{Dtype, TensorView};
        let (rows, cols) = (1024usize, 4096usize);
        let bytes = vec![0u8; rows * cols];
        let dir = crate::test_dir("boogu-reserve");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("dit.safetensors");
        let tensors = vec![(
            "img_in.weight".to_string(),
            TensorView::new(Dtype::F8_E4M3, vec![rows, cols], &bytes).unwrap(),
        )];
        safetensors::serialize_to_file(tensors, None, &path).unwrap();
        let copy = (rows * cols * std::mem::size_of::<f32>()) as u64;
        assert!(runtime_headroom_bytes(&path, 128, 128) >= copy);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// End-to-end: load Boogu on the fastest GPU and generate one small image. Validates the full
    /// pipeline (encoder Q8_0 -> drop -> DiT Q8_0 -> FLUX VAE -> PNG) fits a single GPU sequentially
    /// and produces a decodable PNG. Ignored (heavy, needs local weights + a GPU):
    ///   cargo test --release -p loken boogu_generate_one_image -- --ignored --nocapture
    #[test]
    #[cfg_attr(not(feature = "model-tests"), ignore = "needs the Boogu checkpoints")]
    fn boogu_generate_one_image() {
        let hf = crate::inference::cache::hf::models_dir();
        let dev = crate::inference::place::device_probe::probe_cuda_devices(0)
            .into_iter()
            .next()
            .map(|(_, _, d)| d)
            .unwrap_or(Device::Cpu);
        println!("boogu E2E on {dev:?}");
        let state = load(
            &hf,
            &dev,
            crate::inference::place::runtime_demand::RequestGeometry::new(512, 512),
            crate::inference::engine::llm_engine::Fidelity::default().narrows(),
            None,
        )
        .expect("load boogu");
        // Known-good config (turbo few-step): 4 steps, CFG 4.0.
        let cancel = crate::inference::serve::cancel::CancelToken::new();
        let b64 = generate(
            &state,
            "a red apple on a wooden table",
            512,
            512,
            4,
            4.0,
            42,
            &cancel,
            &crate::inference::sample::no_progress,
        )
        .expect("generate");
        use base64::Engine;
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(&b64)
            .expect("b64");
        let out = crate::test_dir("boogu-e2e").join("boogu_e2e.png");
        std::fs::write(&out, &bytes).expect("write png");
        println!("boogu E2E wrote {} bytes -> {}", bytes.len(), out.display());
        assert!(bytes.len() > 1000, "PNG suspiciously small");
    }
}
