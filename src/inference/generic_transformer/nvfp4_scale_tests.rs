//! A GGUF file of NVFP4 weights with their `.scale` tensors runs as the blocks times the scales.
//!
//! Each test writes a model twice.
//! The first file holds NVFP4 blocks and a `.scale` tensor beside each weight.
//! The second holds F32 weights: the values the blocks decode to, times their scales.
//! Both files then give the same logits, on the host and on a card.

use super::tiny_model;
use crate::tensor::gguf_write::{write_gguf_with_metadata, GgufEntry};
use crate::tensor::quantized::gguf_file::Value;
use crate::tensor::quantized::{GgmlDType, OutScale};
use crate::tensor::{DType, Device, Tensor};

const EMBD: usize = 64;
const FFN: usize = 64;
const HEADS: usize = 2;
const EXPERTS: usize = 4;
const USED: usize = 2;
const LAYERS: usize = 2;
const VOCAB: usize = 32;

/// The tokens each test reads, then decodes one at a time.
const PROMPT: [u32; 5] = [3, 1, 4, 1, 5];
const DECODED: [u32; 2] = [9, 2];

/// The largest logit difference against the F32 file, as a share of the logits' range.
const SHARE: f32 = 0.03;

/// A deterministic source of weights.
struct Lcg(u32);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        ((self.0 >> 16) as f32 / 65536.0 - 0.5) * 0.4
    }
}

fn f32_entry(name: String, dims: Vec<usize>, values: &[f32]) -> GgufEntry {
    GgufEntry {
        name,
        dims,
        dtype: GgmlDType::F32,
        data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}

/// The weight `<stem>.weight` of `dims` with the output scales `scales` laid out as the file
/// holds them in `scale_dims`.
///
/// The NVFP4 file takes the blocks of random values over their scales, and the scales.
/// The F32 file takes the decoded blocks times their scales.
fn scaled(
    stem: &str,
    dims: Vec<usize>,
    scales: Vec<f32>,
    scale_dims: Vec<usize>,
    rng: &mut Lcg,
    nvfp4: &mut Vec<GgufEntry>,
    wide: &mut Vec<GgufEntry>,
) {
    let n: usize = dims.iter().product();
    let cols = *dims.last().unwrap();
    let rows = dims[dims.len() - 2];
    let scale = OutScale::new(scales.clone(), &dims).unwrap();
    let factor = |i: usize| scale.at(i / cols / rows, i / cols % rows);
    let values: Vec<f32> = (0..n).map(|i| rng.next() / factor(i)).collect();
    let blocks = crate::tensor::quant_cpu::from_float_bytes(GgmlDType::NvFp4, &values).unwrap();
    let mut decoded = vec![0f32; n];
    crate::tensor::quant_cpu::to_float_bytes(GgmlDType::NvFp4, &blocks, &mut decoded).unwrap();
    let product: Vec<f32> = (0..n).map(|i| decoded[i] * factor(i)).collect();
    nvfp4.push(GgufEntry {
        name: format!("{stem}.weight"),
        dims: dims.clone(),
        dtype: GgmlDType::NvFp4,
        data: blocks,
    });
    nvfp4.push(f32_entry(format!("{stem}.scale"), scale_dims, &scales));
    wide.push(f32_entry(format!("{stem}.weight"), dims, &product));
}

/// `n` distinct factors from `base`.
fn factors(n: usize, base: f32) -> Vec<f32> {
    (0..n).map(|i| base * (1.0 + 0.37 * i as f32)).collect()
}

/// A llama model of [`LAYERS`] blocks written twice under `tag`: the NVFP4 file with scales,
/// then the F32 file. `routed` puts experts in place of each feed-forward.
fn write_pair(tag: &str, routed: bool) -> (std::path::PathBuf, std::path::PathBuf) {
    let mut rng = Lcg(23);
    let (mut nvfp4, mut wide) = (Vec::new(), Vec::new());
    let mut both = |e: GgufEntry| {
        nvfp4.push(GgufEntry {
            name: e.name.clone(),
            dims: e.dims.clone(),
            dtype: e.dtype,
            data: e.data.clone(),
        });
        wide.push(e);
    };
    let ones = [1.0f32; EMBD];
    let embd: Vec<f32> = (0..VOCAB * EMBD).map(|_| rng.next()).collect();
    let head: Vec<f32> = (0..VOCAB * EMBD).map(|_| rng.next()).collect();
    both(f32_entry(
        "token_embd.weight".into(),
        vec![VOCAB, EMBD],
        &embd,
    ));
    both(f32_entry("output.weight".into(), vec![VOCAB, EMBD], &head));
    both(f32_entry("output_norm.weight".into(), vec![EMBD], &ones));
    for il in 0..LAYERS {
        both(f32_entry(
            format!("blk.{il}.attn_norm.weight"),
            vec![EMBD],
            &ones,
        ));
        both(f32_entry(
            format!("blk.{il}.ffn_norm.weight"),
            vec![EMBD],
            &ones,
        ));
        if routed {
            let router: Vec<f32> = (0..EXPERTS * EMBD).map(|_| rng.next()).collect();
            both(f32_entry(
                format!("blk.{il}.ffn_gate_inp.weight"),
                vec![EXPERTS, EMBD],
                &router,
            ));
        }
    }
    for il in 0..LAYERS {
        let b = |t: &str| format!("blk.{il}.{t}");
        let base = 0.01 * (1.0 + il as f32);
        // The converter's layouts: 1 factor for a matrix, 1 per expert for a stack.
        for (i, t) in ["attn_q", "attn_k", "attn_v", "attn_output"]
            .iter()
            .enumerate()
        {
            let s = vec![base * (1.0 + 0.5 * i as f32)];
            let (n, w) = (&mut nvfp4, &mut wide);
            scaled(&b(t), vec![EMBD, EMBD], s, vec![1], &mut rng, n, w);
        }
        let (n, w) = (&mut nvfp4, &mut wide);
        if routed {
            let stack = vec![EXPERTS, FFN, EMBD];
            scaled(
                &b("ffn_gate_exps"),
                stack.clone(),
                factors(EXPERTS, base),
                vec![EXPERTS],
                &mut rng,
                n,
                w,
            );
            scaled(
                &b("ffn_up_exps"),
                stack,
                factors(EXPERTS, 1.3 * base),
                vec![EXPERTS],
                &mut rng,
                n,
                w,
            );
            // 1 factor per row of each expert, the layout ggml also reads.
            scaled(
                &b("ffn_down_exps"),
                vec![EXPERTS, EMBD, FFN],
                factors(EXPERTS * EMBD, 0.2 * base),
                vec![EXPERTS, EMBD],
                &mut rng,
                n,
                w,
            );
        } else {
            let s = vec![0.9 * base];
            scaled(&b("ffn_gate"), vec![FFN, EMBD], s, vec![1], &mut rng, n, w);
            let s = vec![1.7 * base];
            scaled(&b("ffn_up"), vec![FFN, EMBD], s, vec![1], &mut rng, n, w);
            // 1 factor per row, the layout ggml also reads.
            let s = factors(EMBD, 0.1 * base);
            scaled(
                &b("ffn_down"),
                vec![EMBD, FFN],
                s,
                vec![EMBD],
                &mut rng,
                n,
                w,
            );
        }
    }
    let u = |k: &str, v: u32| (format!("llama.{k}"), Value::U32(v));
    let mut metadata = vec![
        ("general.architecture".into(), Value::String("llama".into())),
        u("block_count", LAYERS as u32),
        u("embedding_length", EMBD as u32),
        u("feed_forward_length", FFN as u32),
        u("attention.head_count", HEADS as u32),
        u("attention.head_count_kv", HEADS as u32),
        u("context_length", 64),
        (
            "llama.attention.layer_norm_rms_epsilon".into(),
            Value::F32(1e-5),
        ),
        ("llama.rope.freq_base".into(), Value::F32(10000.0)),
    ];
    if routed {
        metadata.push(u("expert_feed_forward_length", FFN as u32));
        metadata.push(u("expert_count", EXPERTS as u32));
        metadata.push(u("expert_used_count", USED as u32));
    }
    let write = |name: &str, entries: &[GgufEntry]| {
        let dir = crate::test_dir(&format!("loken-nvfp4-{tag}-{name}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.gguf");
        write_gguf_with_metadata(&path, &metadata, entries).unwrap();
        path
    };
    (write("scaled", &nvfp4), write("wide", &wide))
}

/// The logits of the last row after the prompt, then after each decoded token.
fn logits(model: &mut super::GenericHeteroTransformer) -> Vec<Vec<f32>> {
    let mut out = Vec::new();
    let mut pos = 0;
    let mut feed = PROMPT.to_vec();
    for &next in DECODED.iter().chain(std::iter::once(&0)) {
        let input = Tensor::new(feed.as_slice(), &Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let l = model.forward(&input, pos).unwrap();
        pos += feed.len();
        out.push(
            l.to_device(&Device::Cpu)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
        );
        feed = vec![next];
    }
    out
}

/// Each step of `got` against the same step of `want`: the largest difference stays within
/// [`SHARE`] of the range of `want`.
fn assert_close(what: &str, got: &[Vec<f32>], want: &[Vec<f32>]) {
    for (step, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g.len(), w.len());
        let lo = w.iter().copied().fold(f32::INFINITY, f32::min);
        let hi = w.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let worst = g
            .iter()
            .zip(w)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let share = worst / (hi - lo).max(f32::MIN_POSITIVE);
        eprintln!("{what} step {step}: largest logit difference {share:.3e} of the range");
        assert!(
            share <= SHARE,
            "{what} step {step}: the scaled NVFP4 logits moved by {share} of their range"
        );
    }
}

/// The dense model: scalar scales on the projections, a scale per row on the down projection.
#[test]
fn nvfp4_projections_run_as_their_blocks_times_their_scales_on_the_host() {
    let (scaled, wide) = write_pair("dense-host", false);
    let got = logits(&mut tiny_model::load(&scaled, LAYERS));
    let want = logits(&mut tiny_model::load(&wide, LAYERS));
    assert_close("dense host", &got, &want);
    tiny_model::remove(&scaled);
    tiny_model::remove(&wide);
}

/// The mixture: a scale per expert on gate and up, a scale per row of each expert on down.
#[test]
fn nvfp4_experts_run_as_their_blocks_times_their_scales_on_the_host() {
    let (scaled, wide) = write_pair("moe-host", true);
    let got = logits(&mut tiny_model::load(&scaled, LAYERS));
    let want = logits(&mut tiny_model::load(&wide, LAYERS));
    assert_close("experts host", &got, &want);
    tiny_model::remove(&scaled);
    tiny_model::remove(&wide);
}

/// A weight's scales follow its experts and its rows when the loader takes them apart.
#[test]
fn a_view_of_a_scaled_weight_keeps_the_scales_of_its_part() {
    let dims = [EXPERTS, FFN, EMBD];
    let values: Vec<f32> = (0..EXPERTS * FFN * EMBD).map(|i| (i % 7) as f32).collect();
    let t = Tensor::from_vec(values, dims.to_vec(), &Device::Cpu).unwrap();
    let scales = factors(EXPERTS, 0.5);
    let stack = std::sync::Arc::new(
        crate::tensor::quantized::QTensor::quantize_onto(&t, GgmlDType::NvFp4, &Device::Cpu)
            .unwrap()
            .with_out_scale(Some(OutScale::new(scales.clone(), &dims).unwrap()))
            .unwrap(),
    );
    let whole = stack
        .dequantize(&Device::Cpu)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let per = FFN * EMBD;
    for (e, s) in scales.iter().enumerate() {
        let view = crate::tensor::quant_view::expert_view(&stack, e).unwrap();
        assert_eq!(view.out_scale().map(|o| o.at(0, 3)), Some(*s));
        let part = view
            .dequantize(&Device::Cpu)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(part, whole[e * per..(e + 1) * per].to_vec());
    }
}

#[cfg(feature = "gpu")]
mod on_a_card {
    use super::*;

    /// [`nvfp4_projections_run_as_their_blocks_times_their_scales_on_the_host`] on card 0,
    /// against the F32 file on the host.
    #[test]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
    fn nvfp4_projections_run_as_their_blocks_times_their_scales_on_a_card() {
        if Device::new_cuda(0).is_err() {
            eprintln!("no card");
            return;
        }
        let (scaled, wide) = write_pair("dense-card", false);
        let got = logits(&mut tiny_model::load_on_card(&scaled, LAYERS));
        let want = logits(&mut tiny_model::load(&wide, LAYERS));
        assert_close("dense card", &got, &want);
        tiny_model::remove(&scaled);
        tiny_model::remove(&wide);
    }

    /// [`nvfp4_experts_run_as_their_blocks_times_their_scales_on_the_host`] on card 0, against
    /// the F32 file on the host.
    #[test]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
    fn nvfp4_experts_run_as_their_blocks_times_their_scales_on_a_card() {
        if Device::new_cuda(0).is_err() {
            eprintln!("no card");
            return;
        }
        let (scaled, wide) = write_pair("moe-card", true);
        let got = logits(&mut tiny_model::load_on_card(&scaled, LAYERS));
        let want = logits(&mut tiny_model::load(&wide, LAYERS));
        assert_close("experts card", &got, &want);
        tiny_model::remove(&scaled);
        tiny_model::remove(&wide);
    }
}
