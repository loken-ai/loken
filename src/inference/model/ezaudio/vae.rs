//! EzAudio (MIT, text->SFX) Oobleck VAE decoder loader.
//!
//! EzAudio ships its weights as torch `.pt` (read full-Rust via [`crate::tensor::pth`]),
//! and its autoencoder is the SAME Oobleck conv architecture as ACE-Step's VAE - only the config
//! differs (24 kHz mono, 4 decoder blocks, strides [10,6,4,2], channels 1024->512->256->128, latent
//! 128, downsample 480). So this module just maps EzAudio's `.pt` decoder tensors onto the existing
//! [`OobleckDecoder`] and reuses its forward (`decode_chunked`) unchanged.

use crate::inference::model::acestep::vae::{
    fuse_weight_norm, BlockW, ConvW, OobleckDecoder, ResUnitW, SnakeW,
};
use crate::tensor::{Device as ND, Result, Tensor as NT};
use std::collections::HashMap;

/// Resolve one of EzAudio's `.pt` checkpoints from the HF cache.
pub fn ezaudio_pt(rel: &str) -> std::path::PathBuf {
    crate::inference::cache::hf::file("models--OpenSound--EzAudio", rel)
}

fn get<'a>(m: &'a HashMap<String, NT>, name: &str) -> Result<&'a NT> {
    m.get(name)
        .ok_or_else(|| crate::tensor::Error(format!("ezaudio-vae: missing tensor `{name}`")))
}

/// Build a `ConvW` from a weight-norm pair (`weight_v`/`weight_g`) + bias, mirroring
/// `vae_load_conv`'s kernel layout (conv `[c_out,c_in,k]`; convT raw `[c_in,c_out,k]`),
/// held in half precision on a card when `narrows` is set.
fn conv_from_pt(
    m: &HashMap<String, NT>,
    prefix: &str,
    (is_convt, narrows): (bool, bool),
    eps: f32,
    dev: &ND,
) -> Result<ConvW> {
    let vt = get(m, &format!("{prefix}.weight_v"))?;
    let gt = get(m, &format!("{prefix}.weight_g"))?;
    let vd = vt.dims().to_vec();
    let v = vt.to_vec_f32();
    let g = gt.to_vec_f32();
    let d0 = g.len();
    let w = fuse_weight_norm(&v, &g, d0, eps);
    let (c_out, c_in, k) = if is_convt {
        (vd[1], vd[0], vd[2])
    } else {
        (vd[0], vd[1], vd[2])
    };
    let b = match m.get(&format!("{prefix}.bias")) {
        Some(t) => t.to_vec_f32(),
        None => vec![0.0; c_out],
    };
    ConvW::from_fused(w, (c_out, c_in, k), b, is_convt, narrows, dev)
}

/// Build a `SnakeW` from `alpha`/`beta` (pre-exp'd: `alpha=exp(α)`, `inv_beta=1/exp(β)`),
/// matching `vae_load_snake`.
fn snake_from_pt(m: &HashMap<String, NT>, prefix: &str, dev: &ND) -> Result<SnakeW> {
    let a = get(m, &format!("{prefix}.alpha"))?.to_vec_f32();
    let b = get(m, &format!("{prefix}.beta"))?.to_vec_f32();
    let c = a.len();
    let alpha: Vec<f32> = a.iter().map(|x| x.exp()).collect();
    let inv_beta: Vec<f32> = b.iter().map(|x| 1.0 / x.exp()).collect();
    Ok(SnakeW {
        alpha: NT::from_vec_f32(alpha, (1, c, 1))?.to_device(dev)?,
        inv_beta: NT::from_vec_f32(inv_beta, (1, c, 1))?.to_device(dev)?,
        c,
    })
}

/// What the decoder puts on the card, from the checkpoint already in memory.
///
/// The weight-norm pair is fused into one kernel held in half precision on a card when
/// `narrows` is set, so the resident set is the direction of each pair at that width; the
/// file also holds the encoder,
/// which this loader does not read. Neither is visible in the file size, which is why this
/// counts tensors.
fn decoder_resident_bytes(m: &HashMap<String, NT>, prefix: &str, narrows: bool) -> u64 {
    let bytes =
        |(k, t): (&String, &NT)| crate::inference::model::half::card_bytes(k, t.dims(), narrows);
    let matched: u64 = m
        .iter()
        .filter(|(k, _)| k.starts_with(prefix))
        .map(bytes)
        .sum();
    if matched > 0 {
        return matched;
    }
    // Never plan against zero: a renamed prefix must charge the whole checkpoint.
    m.iter().map(bytes).sum()
}

/// The decoder's `(channels out, cumulative upsample)` per block, from its transposed
/// convolutions - the two things that set what one decode window costs.
fn decoder_levels(m: &HashMap<String, NT>, prefix: &str, strides: &[usize]) -> Vec<(usize, usize)> {
    let mut levels = Vec::with_capacity(strides.len());
    let mut up = 1usize;
    for (bi, &stride) in strides.iter().enumerate() {
        up *= stride.max(1);
        // ConvT weight is `[c_in, c_out, k]`; the level's cost follows what it EMITS.
        let ch = m
            .get(&format!("{prefix}.{}.layers.1.weight_v", bi + 1))
            .and_then(|t| t.dims().get(1).copied())
            .unwrap_or(0);
        levels.push((ch, up));
    }
    levels
}

/// Load the EzAudio Oobleck VAE decoder from its `.pt`. Key scheme (stable-audio-tools,
/// prefix `autoencoder.decoder.layers.`): 0 = conv_in; 1..=4 = blocks (`.layers.0` Snake,
/// `.layers.1` convT, `.layers.{2,3,4}` ResUnits, each `.layers.{0,1,2,3}` = Snake,conv,Snake,conv);
/// 5 = final Snake; 6 = conv_out. strides [10,6,4,2], dilations [1,3,9].
/// A card holds the kernels in half precision when `narrows` is set.
pub fn load_ezaudio_decoder(pt_path: &str, eps: f32, narrows: bool) -> Result<OobleckDecoder> {
    let m = crate::tensor::pth::read_pt(pt_path)?;
    let p = "autoencoder.decoder.layers";
    let strides = [10usize, 6, 4, 2];
    // Placed on what THIS decoder holds and what ONE of its windows costs, both read from
    // the checkpoint in hand. It was gated on the file's size - with a typed 200 MB when
    // that could not be read - against the 48 kHz decoder's reserve, which upsamples by
    // four times as much as this one does and so was never this decoder's figure.
    let model_size = decoder_resident_bytes(&m, p, narrows);
    let levels = decoder_levels(&m, p, &strides);
    let dev = crate::inference::model::acestep::vae::vae_best_device_with_reserve(
        model_size,
        crate::inference::place::audio_demand::oobleck_reserve(
            crate::inference::place::audio_demand::ACE_VAE_REFERENCE_WINDOW,
            &levels,
            crate::inference::place::audio_demand::OOBLECK_KERNEL,
        ),
    );

    let conv1 = conv_from_pt(&m, &format!("{p}.0"), (false, narrows), eps, &dev)?;
    let dils = [1usize, 3, 9];
    let mut blocks = Vec::with_capacity(4);
    for (bi, &stride) in strides.iter().enumerate() {
        let bp = format!("{p}.{}", bi + 1);
        let snake1 = snake_from_pt(&m, &format!("{bp}.layers.0"), &dev)?;
        let conv_t = conv_from_pt(&m, &format!("{bp}.layers.1"), (true, narrows), eps, &dev)?;
        let mut res = Vec::with_capacity(3);
        for (r, &dilation) in dils.iter().enumerate() {
            let rp = format!("{bp}.layers.{}.layers", r + 2);
            res.push(ResUnitW {
                snake1: snake_from_pt(&m, &format!("{rp}.0"), &dev)?,
                conv1: conv_from_pt(&m, &format!("{rp}.1"), (false, narrows), eps, &dev)?,
                snake2: snake_from_pt(&m, &format!("{rp}.2"), &dev)?,
                conv2: conv_from_pt(&m, &format!("{rp}.3"), (false, narrows), eps, &dev)?,
                dilation,
            });
        }
        blocks.push(BlockW {
            snake1,
            conv_t,
            stride,
            padding: stride / 2,
            res,
        });
    }
    let snake_final = snake_from_pt(&m, &format!("{p}.5"), &dev)?;
    let conv2 = conv_from_pt(&m, &format!("{p}.6"), (false, narrows), eps, &dev)?;
    Ok(OobleckDecoder {
        conv1,
        blocks,
        snake_final,
        conv2,
        device: dev,
    })
}

#[cfg(test)]
mod tests {
    //! The ignored cases here need real weights, a device, or a reference dump on
    //! this machine; nothing about them is automatic. Run one by name with
    //!   cargo test --release -p loken --lib NAME -- --ignored --nocapture
    use super::*;

    #[test]
    #[cfg_attr(
        not(feature = "model-tests"),
        ignore = "prints the tensors of the EzAudio VAE checkpoint"
    )]
    fn dump_decoder_keys() {
        let p = ezaudio_pt("ckpts/vae/1m.pt");
        let m = crate::tensor::pth::read_pt(p.to_str().unwrap()).unwrap();
        let mut keys: Vec<_> = m
            .keys()
            .filter(|k| k.contains("decoder"))
            .cloned()
            .collect();
        keys.sort();
        println!("{} decoder tensors:", keys.len());
        for k in &keys {
            println!("  {k}  {:?}", m[k].dims());
        }
    }

    #[test]
    #[cfg_attr(not(feature = "model-tests"), ignore = "needs EzAudio 1m.pt")]
    fn sanity_decode() {
        use crate::inference::model::acestep::vae::encode_wav_s16le;
        let p = ezaudio_pt("ckpts/vae/1m.pt");
        let narrows = crate::inference::engine::llm_engine::Fidelity::default().narrows();
        let dec = load_ezaudio_decoder(p.to_str().unwrap(), 1e-12, narrows).unwrap();
        let (t, c) = (32usize, 128usize);
        let latent = vec![0.05f32; c * t]; // channel-major [c,t]
                                           // NOTE: `decode()` (untiled) derives t_audio from the actual output. `decode_chunked`
                                           // hardcodes UP=1920 (ACE-Step's 48kHz upsample) and can't yet tile EzAudio's 480x  -
                                           // parameterizing the chunk upsample ratio is a Stage-4 follow-up for long-form decode.
        let (audio, c_out, t_audio) = dec.decode(&latent, c, t).unwrap();
        assert_eq!(c_out, 1, "EzAudio VAE is mono");
        assert_eq!(t_audio, t * 480, "downsample 480 -> {} samples", t * 480);
        assert!(audio.iter().all(|x| x.is_finite()), "non-finite output");
        let wav = encode_wav_s16le(&audio, c_out, t_audio, 24000);
        std::fs::write("results/acestep/ezaudio_vae_sanity.wav", wav).ok();
        println!("✅ EzAudio VAE decode: {t_audio} samples mono @24kHz, all finite");
    }
}
