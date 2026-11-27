//! Tiny models in the BART layout with random weights against a plain port of the reference
//! forward of each variant.
//!
//! The variants differ by what their tensors and configuration hold:
//!
//! | Variant | Norms | Embedding norm | Position offset | Token scale | Activation |
//! |---|---|---|---|---|---|
//! | BART | after each sum | yes | 2 | 1 | `gelu` |
//! | mBART | before each sublayer, and after each stack | yes | 2 | square root of the width | `relu` |
//! | Marian | after each sum | no | 0 | square root of the width | `swish` |
//!
//! The reference recomputes the whole decoder at each position, with a causal mask, over
//! row-major `Vec<f32>` matrices.

use super::super::*;
use super::{add, argmax, assert_close, linear, Weights};
use rand::{RngExt, SeedableRng};

/// What a tiny model of the BART layout holds.
#[derive(Clone, Copy)]
struct Variant {
    pre_norm: bool,
    embed_norm: bool,
    offset: usize,
    scale_embedding: bool,
    activation: &'static str,
    /// The prefix of the stacks' tensors.
    prefix: &'static str,
    logits_bias: bool,
}

const BART: Variant = Variant {
    pre_norm: false,
    embed_norm: true,
    offset: 2,
    scale_embedding: false,
    activation: "gelu",
    prefix: "model.",
    logits_bias: true,
};

const MBART: Variant = Variant {
    pre_norm: true,
    embed_norm: true,
    offset: 2,
    scale_embedding: true,
    activation: "relu",
    prefix: "model.",
    logits_bias: true,
};

const MARIAN: Variant = Variant {
    pre_norm: false,
    embed_norm: false,
    offset: 0,
    scale_embedding: true,
    activation: "swish",
    prefix: "model.",
    logits_bias: true,
};

/// BART saved as the bare stacks: no prefix and no logits bias.
const BARE_BART: Variant = Variant {
    prefix: "",
    logits_bias: false,
    ..BART
};

const D: usize = 16;
const VOCAB: usize = 40;
const POSITIONS: usize = 24;
/// Encoder and decoder heads differ, so each stack reads its own head width.
const ENC_HEADS: usize = 4;
const DEC_HEADS: usize = 2;
const ENC_FFN: usize = 24;
const DEC_FFN: usize = 20;
const LAYERS: usize = 2;
const EPS: f32 = 1e-5;

fn tiny_json(v: Variant) -> serde_json::Value {
    serde_json::json!({
        "is_encoder_decoder": true,
        "d_model": D, "vocab_size": VOCAB, "max_position_embeddings": POSITIONS,
        "encoder_attention_heads": ENC_HEADS, "decoder_attention_heads": DEC_HEADS,
        "encoder_ffn_dim": ENC_FFN, "decoder_ffn_dim": DEC_FFN,
        "encoder_layers": LAYERS, "decoder_layers": LAYERS,
        "activation_function": v.activation,
        "scale_embedding": v.scale_embedding,
        "bos_token_id": 0, "pad_token_id": 1, "eos_token_id": 2,
        "decoder_start_token_id": 2
    })
}

/// Random weights of every tensor variant `v` holds.
fn tiny_weights(v: Variant, seed: u64) -> Weights {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut w = Weights::new();
    let mut put = |name: String, shape: Vec<usize>, norm: bool| {
        let n = shape.iter().product::<usize>();
        let data = (0..n)
            .map(|_| match norm {
                true => 1.0 + rng.random_range(-0.2f32..0.2),
                false => rng.random_range(-0.4f32..0.4),
            })
            .collect();
        w.insert(name, (shape, data));
    };
    let p = v.prefix;
    for (stack, ffn) in [("encoder", ENC_FFN), ("decoder", DEC_FFN)] {
        put(
            format!("{p}{stack}.embed_positions.weight"),
            vec![POSITIONS + v.offset, D],
            false,
        );
        let mut norm = |name: String| {
            put(format!("{name}.weight"), vec![D], true);
            put(format!("{name}.bias"), vec![D], false);
        };
        if v.embed_norm {
            norm(format!("{p}{stack}.layernorm_embedding"));
        }
        if v.pre_norm {
            norm(format!("{p}{stack}.layer_norm"));
        }
        for l in 0..LAYERS {
            let lp = format!("{p}{stack}.layers.{l}");
            let attns: &[&str] = match stack {
                "encoder" => &["self_attn"],
                _ => &["self_attn", "encoder_attn"],
            };
            for attn in attns {
                for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                    put(format!("{lp}.{attn}.{proj}.weight"), vec![D, D], false);
                    put(format!("{lp}.{attn}.{proj}.bias"), vec![D], false);
                }
                put(format!("{lp}.{attn}_layer_norm.weight"), vec![D], true);
                put(format!("{lp}.{attn}_layer_norm.bias"), vec![D], false);
            }
            put(format!("{lp}.fc1.weight"), vec![ffn, D], false);
            put(format!("{lp}.fc1.bias"), vec![ffn], false);
            put(format!("{lp}.fc2.weight"), vec![D, ffn], false);
            put(format!("{lp}.fc2.bias"), vec![D], false);
            put(format!("{lp}.final_layer_norm.weight"), vec![D], true);
            put(format!("{lp}.final_layer_norm.bias"), vec![D], false);
        }
    }
    put(format!("{p}shared.weight"), vec![VOCAB, D], false);
    if v.logits_bias {
        put("final_logits_bias".into(), vec![1, VOCAB], false);
    }
    w
}

fn config(v: Variant, w: &Weights) -> Config {
    Config::read(&tiny_json(v), None, &|n| w.get(n).map(|(s, _)| s.clone())).unwrap()
}

/// The model of `w`, its tensors handed over as `dtype`.
fn built(cfg: &Config, w: &Weights, dtype: DType) -> EncoderDecoder {
    let devices = vec![Device::Cpu; cfg.layers()];
    EncoderDecoder::build(cfg, &devices, false, &|name| {
        w.get(name)
            .map(|(shape, data)| Tensor::from_vec_f32(data.clone(), shape.clone())?.to_dtype(dtype))
            .transpose()
    })
    .unwrap()
}

// The reference, ported from the published BART, mBART and Marian forwards.

/// `nn.LayerNorm` over rows of `w.len()` values.
fn layer_norm(x: &[f32], w: &[f32], b: &[f32]) -> Vec<f32> {
    let d = w.len();
    x.chunks(d)
        .flat_map(|row| {
            let mean = row.iter().sum::<f32>() / d as f32;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
            let r = 1.0 / (var + EPS).sqrt();
            row.iter()
                .zip(w.iter().zip(b))
                .map(move |(v, (g, b))| (v - mean) * r * g + b)
                .collect::<Vec<_>>()
        })
        .collect()
}

/// The error function by its series, in F64.
fn erf(x: f64) -> f64 {
    if x.abs() > 5.0 {
        return x.signum();
    }
    let (mut term, mut sum) = (x, x);
    for n in 1..200 {
        term *= -x * x / n as f64;
        sum += term / (2 * n + 1) as f64;
    }
    sum * 2.0 / std::f64::consts::PI.sqrt()
}

fn act(name: &str, x: f32) -> f32 {
    match name {
        "gelu" => (0.5 * x as f64 * (1.0 + erf(x as f64 / std::f64::consts::SQRT_2))) as f32,
        "relu" => x.max(0.0),
        "swish" => x / (1.0 + (-x).exp()),
        other => unreachable!("no activation {other} in the tiny variants"),
    }
}

/// `BartLinear`: `x [n, k]` through `{p}.weight` and `{p}.bias`.
fn proj(w: &Weights, p: &str, x: &[f32], n: usize) -> Vec<f32> {
    let (shape, weight) = &w[&format!("{p}.weight")];
    let mut y = linear(x, n, weight, shape[0]);
    let bias = &w[&format!("{p}.bias")].1;
    y.chunks_mut(shape[0]).for_each(|row| add(row, bias));
    y
}

/// `BartAttention.forward`: queries from `x [n, D]`, keys and values from `kv [m, D]`, over
/// `heads` heads, with a causal mask when `causal`.
fn ref_attention(
    w: &Weights,
    p: &str,
    heads: usize,
    x: &[f32],
    kv: &[f32],
    causal: bool,
) -> Vec<f32> {
    let dk = D / heads;
    let (n, m) = (x.len() / D, kv.len() / D);
    let scale = (dk as f32).powf(-0.5);
    let q: Vec<f32> = proj(w, &format!("{p}.q_proj"), x, n)
        .into_iter()
        .map(|v| v * scale)
        .collect();
    let k = proj(w, &format!("{p}.k_proj"), kv, m);
    let v = proj(w, &format!("{p}.v_proj"), kv, m);
    let mut ctx = vec![0f32; n * D];
    for head in 0..heads {
        for i in 0..n {
            let mut scores: Vec<f32> = (0..m)
                .map(|j| match causal && j > i {
                    true => f32::NEG_INFINITY,
                    false => (0..dk)
                        .map(|t| q[i * D + head * dk + t] * k[j * D + head * dk + t])
                        .sum(),
                })
                .collect();
            let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            scores.iter_mut().for_each(|s| *s = (*s - max).exp());
            let sum: f32 = scores.iter().sum();
            for t in 0..dk {
                ctx[i * D + head * dk + t] = (0..m)
                    .map(|j| scores[j] / sum * v[j * D + head * dk + t])
                    .sum();
            }
        }
    }
    proj(w, &format!("{p}.out_proj"), &ctx, n)
}

/// The stream `h` after the sublayer `f`, normed by `norm` before it or after the sum.
fn sublayer(
    v: Variant,
    w: &Weights,
    norm: &str,
    h: &mut Vec<f32>,
    f: impl FnOnce(&[f32]) -> Vec<f32>,
) {
    let ln = |x: &[f32]| {
        layer_norm(
            x,
            &w[&format!("{norm}.weight")].1,
            &w[&format!("{norm}.bias")].1,
        )
    };
    match v.pre_norm {
        true => {
            let out = f(&ln(h));
            add(h, &out);
        }
        false => {
            let out = f(h);
            add(h, &out);
            *h = ln(h);
        }
    }
}

fn ref_ffn(v: Variant, w: &Weights, p: &str, x: &[f32]) -> Vec<f32> {
    let n = x.len() / D;
    let h: Vec<f32> = proj(w, &format!("{p}.fc1"), x, n)
        .into_iter()
        .map(|a| act(v.activation, a))
        .collect();
    proj(w, &format!("{p}.fc2"), &h, n)
}

/// The scaled token rows of `ids` plus their position rows, through the embedding norm.
fn ref_embed(v: Variant, w: &Weights, stack: &str, ids: &[u32]) -> Vec<f32> {
    let p = v.prefix;
    let table = &w[&format!("{p}shared.weight")].1;
    let positions = &w[&format!("{p}{stack}.embed_positions.weight")].1;
    let scale = if v.scale_embedding {
        (D as f32).sqrt()
    } else {
        1.0
    };
    let mut h: Vec<f32> = ids
        .iter()
        .enumerate()
        .flat_map(|(i, &t)| {
            let row = &table[t as usize * D..(t as usize + 1) * D];
            let pos = &positions[(i + v.offset) * D..(i + v.offset + 1) * D];
            row.iter()
                .zip(pos)
                .map(|(a, b)| a * scale + b)
                .collect::<Vec<_>>()
        })
        .collect();
    if v.embed_norm {
        let n = format!("{p}{stack}.layernorm_embedding");
        h = layer_norm(&h, &w[&format!("{n}.weight")].1, &w[&format!("{n}.bias")].1);
    }
    h
}

/// The stack's last norm, which only a pre-norm variant holds.
fn ref_stack_norm(v: Variant, w: &Weights, stack: &str, h: Vec<f32>) -> Vec<f32> {
    match v.pre_norm {
        true => {
            let n = format!("{}{stack}.layer_norm", v.prefix);
            layer_norm(&h, &w[&format!("{n}.weight")].1, &w[&format!("{n}.bias")].1)
        }
        false => h,
    }
}

/// `BartForConditionalGeneration.forward`: the logits of every position of `dec_in`.
fn ref_logits(v: Variant, w: &Weights, input: &[u32], dec_in: &[u32]) -> Vec<Vec<f32>> {
    let p = v.prefix;
    let mut h = ref_embed(v, w, "encoder", input);
    for l in 0..LAYERS {
        let lp = format!("{p}encoder.layers.{l}");
        let attn = format!("{lp}.self_attn");
        sublayer(v, w, &format!("{attn}_layer_norm"), &mut h, |x| {
            ref_attention(w, &attn, ENC_HEADS, x, x, false)
        });
        sublayer(v, w, &format!("{lp}.final_layer_norm"), &mut h, |x| {
            ref_ffn(v, w, &lp, x)
        });
    }
    let enc = ref_stack_norm(v, w, "encoder", h);
    let mut h = ref_embed(v, w, "decoder", dec_in);
    for l in 0..LAYERS {
        let lp = format!("{p}decoder.layers.{l}");
        let attn = format!("{lp}.self_attn");
        sublayer(v, w, &format!("{attn}_layer_norm"), &mut h, |x| {
            ref_attention(w, &attn, DEC_HEADS, x, x, true)
        });
        let cross = format!("{lp}.encoder_attn");
        sublayer(v, w, &format!("{cross}_layer_norm"), &mut h, |x| {
            ref_attention(w, &cross, DEC_HEADS, x, &enc, false)
        });
        sublayer(v, w, &format!("{lp}.final_layer_norm"), &mut h, |x| {
            ref_ffn(v, w, &lp, x)
        });
    }
    let out = ref_stack_norm(v, w, "decoder", h);
    let mut logits = linear(
        &out,
        dec_in.len(),
        &w[&format!("{p}shared.weight")].1,
        VOCAB,
    );
    if v.logits_bias {
        let bias = &w["final_logits_bias"].1;
        logits.chunks_mut(VOCAB).for_each(|row| add(row, bias));
    }
    logits.chunks(VOCAB).map(<[f32]>::to_vec).collect()
}

const INPUT: [u32; 10] = [0, 17, 3, 22, 9, 31, 5, 14, 27, 2];
const DEC_IN: [u32; 6] = [2, 0, 30, 4, 19, 6];

/// `w` with every value rounded to BF16.
fn rounded(w: &Weights) -> Weights {
    w.iter()
        .map(|(k, (s, d))| {
            let d = d
                .iter()
                .map(|&x| half::bf16::from_f32(x).to_f32())
                .collect();
            (k.clone(), (s.clone(), d))
        })
        .collect()
}

fn logits_match(v: Variant, dtype: DType) {
    let w = tiny_weights(v, 11);
    let w = match dtype {
        DType::BF16 => rounded(&w),
        _ => w,
    };
    let cfg = config(v, &w);
    let model = built(&cfg, &w, dtype);
    let want = ref_logits(v, &w, &INPUT, &DEC_IN);
    let encoded = model.encode(&INPUT).unwrap();
    let mut decoding = model.start(&encoded).unwrap();
    for (t, &token) in DEC_IN.iter().enumerate() {
        let got = model.step(&mut decoding, token).unwrap().to_vec_f32();
        assert_close(&got, &want[t], &format!("position {t}"));
    }
}

/// BART, normed after each sum, matches the reference at every decoder position.
#[test]
fn bart_logits_match_the_reference() {
    logits_match(BART, DType::F32);
}

/// BART saved as the bare stacks matches the reference without a logits bias.
#[test]
fn bare_bart_logits_match_the_reference() {
    logits_match(BARE_BART, DType::F32);
}

/// mBART, normed before each sublayer and after each stack, matches the reference.
#[test]
fn mbart_logits_match_the_reference() {
    logits_match(MBART, DType::F32);
}

/// Marian, with scaled token rows, no embedding norm and no position offset, matches the
/// reference.
#[test]
fn marian_logits_match_the_reference() {
    logits_match(MARIAN, DType::F32);
}

/// A checkpoint stored in BF16 is held as stored, and its products on the host match the
/// reference over the same values.
#[test]
fn a_bf16_checkpoint_matches_the_reference_over_its_values() {
    logits_match(MBART, DType::BF16);
}

/// The tensors decide the norm placement, the embedding norm, the logits bias and the
/// position offset, and the configuration the rest.
#[test]
fn the_tensors_and_the_configuration_name_the_variant() {
    let w = tiny_weights(MBART, 1);
    let cfg = config(MBART, &w);
    assert_eq!(cfg.layout, Layout::Bart { prefix: "model." });
    assert!(cfg.pre_norm && cfg.stack_norm && cfg.embed_norm && cfg.logits_bias);
    assert_eq!(cfg.positions, config::Positions::Learned { offset: 2 });
    assert_eq!(cfg.embed_scale, 4.0);
    assert_eq!((cfg.encoder.head_dim, cfg.decoder.head_dim), (4, 8));
    assert_eq!(cfg.head, config::Head::Tied { scale: 1.0 });
    let w = tiny_weights(MARIAN, 1);
    let cfg = config(MARIAN, &w);
    assert!(!cfg.pre_norm && !cfg.stack_norm && !cfg.embed_norm);
    assert_eq!(cfg.positions, config::Positions::Learned { offset: 0 });
    assert_eq!(
        cfg.feed_forward.activation,
        crate::tensor::ops::Activation::Silu
    );
    let w = tiny_weights(BARE_BART, 1);
    let cfg = config(BARE_BART, &w);
    assert_eq!(cfg.layout, Layout::Bart { prefix: "" });
    assert!(!cfg.logits_bias);
}

/// The generation keys read `generation_config.json` before `config.json`.
#[test]
fn the_generation_file_comes_first() {
    let w = tiny_weights(BART, 1);
    let shape = |n: &str| w.get(n).map(|(s, _)| s.clone());
    let mut json = tiny_json(BART);
    json["forced_bos_token_id"] = 0.into();
    json["bad_words_ids"] = serde_json::json!([[1], [3, 4]]);
    let generation = serde_json::json!({"decoder_start_token_id": 7, "eos_token_id": [5, 2]});
    let cfg = Config::read(&json, Some(&generation), &shape).unwrap();
    assert_eq!(
        (cfg.decoder_start, cfg.forced_first, cfg.eos),
        (7, Some(0), 5)
    );
    assert_eq!(cfg.suppressed, [1]);
    json.as_object_mut()
        .unwrap()
        .remove("decoder_start_token_id");
    let cfg = Config::read(&json, None, &shape).unwrap();
    assert_eq!(
        cfg.decoder_start, 0,
        "the start falls back to the bos token"
    );
}

/// Greedy generation writes the forced first token, then the reference's greedy tokens with
/// the suppressed token out of reach, and stops at the end-of-sequence token.
#[test]
fn greedy_generation_forces_the_first_token_and_suppresses() {
    // The first seed whose greedy tokens hold a new token after the second.
    let (w, mut cfg, greedy, k) = (0..64)
        .find_map(|seed| {
            let w = tiny_weights(BART, seed);
            let mut cfg = config(BART, &w);
            cfg.forced_first = Some(0);
            let mut seq = vec![cfg.decoder_start, 0];
            let first = argmax(ref_logits(BART, &w, &INPUT, &seq).last().unwrap());
            cfg.suppressed = vec![first];
            for _ in 0..8 {
                let mut logits = ref_logits(BART, &w, &INPUT, &seq).pop().unwrap();
                logits[first as usize] = f32::NEG_INFINITY;
                seq.push(argmax(&logits));
            }
            let greedy = seq[1..].to_vec();
            let k = (2..greedy.len()).find(|&k| !greedy[..k].contains(&greedy[k]))?;
            Some((w, cfg, greedy, k))
        })
        .expect("a seed whose greedy tokens hold a new token after the second");
    cfg.eos = greedy[k];
    let model = built(&cfg, &w, DType::F32);
    let mut pick = |logits: &Tensor| Ok(argmax(&logits.to_vec_f32()));
    let (tokens, end) = model
        .generate(&INPUT, 64, &mut pick, &mut |_| true)
        .unwrap();
    assert_eq!(end, End::Eos);
    assert_eq!(tokens, greedy[..k].to_vec());
}

/// A model with a position table writes no more tokens than the table has rows.
#[test]
fn generation_stops_at_the_end_of_the_position_table() {
    let w = tiny_weights(MARIAN, 11);
    let mut cfg = config(MARIAN, &w);
    cfg.eos = VOCAB as u32;
    let model = built(&cfg, &w, DType::F32);
    let mut pick = |logits: &Tensor| Ok(argmax(&logits.to_vec_f32()));
    let (tokens, end) = model
        .generate(&INPUT, 1000, &mut pick, &mut |_| true)
        .unwrap();
    assert_eq!((tokens.len(), end), (POSITIONS, End::Length));
    assert!(model.encode(&[3; POSITIONS + 1]).is_err());
}

/// A weight is held as stored, an F16 weight the T5 layout keeps out of F16 is widened, and
/// an F32 weight stays F32 on the host whatever the level.
#[test]
fn weights_are_held_as_stored() {
    let t = |dtype| {
        Tensor::from_vec_f32(vec![1.0, -2.0], (1, 2))
            .unwrap()
            .to_dtype(dtype)
            .unwrap()
    };
    let held = |dtype, never_f16| {
        model::hold(t(dtype), &Device::Cpu, true, never_f16)
            .unwrap()
            .dtype()
    };
    assert_eq!(held(DType::BF16, false), DType::BF16);
    assert_eq!(held(DType::F16, false), DType::F16);
    assert_eq!(held(DType::F16, true), DType::F32);
    assert_eq!(held(DType::F32, false), DType::F32);
}

/// The demand counts each tensor at the width it is held in on a card.
#[test]
fn the_demand_counts_held_bytes() {
    let bart = Layout::Bart { prefix: "model." };
    let fc = "model.encoder.layers.0.fc1.weight";
    let wo = "encoder.block.0.layer.1.DenseReluDense.wo.weight";
    let dims = [4, 8];
    assert_eq!(held_bytes(bart, fc, &dims, DType::BF16, false), 64);
    assert_eq!(held_bytes(bart, fc, &dims, DType::F32, false), 128);
    assert_eq!(held_bytes(bart, fc, &dims, DType::F32, true), 64);
    assert_eq!(held_bytes(Layout::T5, wo, &dims, DType::F16, true), 128);
    assert_eq!(held_bytes(Layout::T5, wo, &dims, DType::BF16, false), 64);
    let positions = "model.encoder.embed_positions.weight";
    assert_eq!(held_bytes(bart, positions, &dims, DType::F16, true), 128);
    assert_eq!(
        held_bytes(
            bart,
            "model.encoder.layer_norm.bias",
            &[8],
            DType::BF16,
            true
        ),
        32
    );
}

/// The reference's greedy tokens and leading logits of a checkpoint, in F32.
struct Reference {
    input: &'static [u32],
    /// The tokens the decoder reads at the first 4 steps, and the leading token and logit
    /// after each.
    steps: [(u32, (u32, f32)); 4],
    tokens: &'static [u32],
    /// The prompt and the answer, for a checkpoint that ships its tokenizer.
    text: Option<(&'static str, &'static str)>,
    end: End,
}

/// The model of `dir` against `want`.
fn matches_the_reference(dir: &std::path::Path, want: &Reference) {
    let (model, ..) = EncoderDecoder::load(dir, false).unwrap();
    let encoded = model.encode(want.input).unwrap();
    let mut decoding = model.start(&encoded).unwrap();
    for (token, (want_id, want_logit)) in want.steps {
        let logits = model.step(&mut decoding, token).unwrap().to_vec_f32();
        let top = argmax(&logits);
        assert_eq!(top, want_id, "after {token}");
        assert!(
            (logits[top as usize] - want_logit).abs() < 1e-3 * want_logit.abs().max(1.0),
            "after {token}: {} against {want_logit}",
            logits[top as usize]
        );
    }
    let mut pick = |logits: &Tensor| Ok(argmax(&logits.to_vec_f32()));
    // One step past the tokens reads the end-of-sequence token when the reference wrote it.
    let cap = want.tokens.len() + usize::from(want.end == End::Eos);
    let (tokens, end) = model
        .generate(want.input, cap, &mut pick, &mut |_| true)
        .unwrap();
    assert_eq!(tokens, want.tokens);
    assert_eq!(end, want.end);
    if let Some((prompt, answer)) = want.text {
        assert!(claims_checkpoint_dir(dir));
        let served = TextToText::load(dir, false).unwrap();
        assert_eq!(served.input_ids(prompt).unwrap(), want.input);
        let mut sampler = LogitsProcessor::from_sampling(
            0,
            crate::inference::sample::token_sampling::Sampling::ArgMax,
        );
        let out = served
            .generate(prompt, 64, &mut sampler, &mut |_| true)
            .unwrap();
        assert_eq!(out.tokens, want.tokens);
        assert_eq!(out.text, answer);
    }
}

/// The bart-base checkpoint fills a masked span as the reference does.
///
/// The prompt is `UN Chief Says There Is No <mask> in Syria`.
#[test]
#[cfg_attr(
    not(feature = "model-tests"),
    ignore = "needs facebook/bart-base in the Hugging Face cache"
)]
fn bart_base_fills_the_mask() {
    let dir = crate::inference::cache::hf::snapshot_with(
        "models--facebook--bart-base",
        "model.safetensors",
    )
    .expect("bart-base in the cache");
    matches_the_reference(
        &dir,
        &Reference {
            input: &[0, 4154, 1231, 15674, 345, 1534, 440, 50264, 11, 1854, 2],
            steps: [
                (2, (0, 34.2106)),
                (0, (4154, 30.4423)),
                (4154, (1231, 24.921)),
                (1231, (15674, 28.6484)),
            ],
            tokens: &[0, 4154, 1231, 15674, 345, 1534, 440, 1771, 11, 1854],
            text: Some((
                "UN Chief Says There Is No <mask> in Syria",
                "UN Chief Says There Is No War in Syria",
            )),
            end: End::Eos,
        },
    );
}

/// The tiny random mBART checkpoint writes the reference's tokens.
///
/// The prompt is `Hello world, how are you?`, which the tokenizer ends with `en_XX`.
#[test]
#[cfg_attr(
    not(feature = "model-tests"),
    ignore = "needs tiny-random-MBartForConditionalGeneration in the Hugging Face cache"
)]
fn tiny_mbart_writes_the_reference_tokens() {
    let dir = crate::inference::cache::hf::snapshot_with(
        "models--hf-internal-testing--tiny-random-MBartForConditionalGeneration",
        "model.safetensors",
    )
    .expect("tiny mBART in the cache");
    let mut tokens = vec![230521];
    tokens.extend([20386; 8]);
    tokens.extend([147103; 23]);
    matches_the_reference(
        &dir,
        &Reference {
            input: &[35378, 8999, 4, 3642, 621, 398, 32, 2, 250004],
            steps: [
                (0, (230521, 0.3524)),
                (230521, (20386, 0.3669)),
                (20386, (20386, 0.3974)),
                (20386, (20386, 0.412)),
            ],
            tokens: tokens.leak(),
            text: None,
            end: End::Length,
        },
    );
}

/// The opus-mt-en-de Marian checkpoint translates as the reference does.
///
/// The prompt is `How old are you?`, and the answer `Wie alt bist du?`.
/// The checkpoint ships no `tokenizer.json`, so the ids are the reference tokenizer's.
#[test]
#[cfg_attr(
    not(feature = "model-tests"),
    ignore = "needs Helsinki-NLP/opus-mt-en-de with a model.safetensors in the Hugging Face cache"
)]
fn opus_mt_en_de_translates() {
    let dir = crate::inference::cache::hf::snapshot_with(
        "models--Helsinki-NLP--opus-mt-en-de",
        "model.safetensors",
    )
    .expect("opus-mt-en-de in the cache");
    matches_the_reference(
        &dir,
        &Reference {
            input: &[650, 892, 48, 41, 31, 0],
            steps: [
                (58100, (423, 10.4793)),
                (423, (3283, 10.7832)),
                (3283, (1277, 10.9769)),
                (1277, (143, 9.0481)),
            ],
            tokens: &[423, 3283, 1277, 143, 31],
            text: None,
            end: End::Eos,
        },
    );
}
