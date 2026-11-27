//! A tiny T5 with random weights against a plain port of the reference forward.
//!
//! The reference below recomputes the whole decoder at each position, with a causal mask,
//! over row-major `Vec<f32>` matrices.
//! It shares no code with the module it checks.
//! The BART layout has its own port, in `bart`.

#[cfg(test)]
mod bart;

use super::*;
use rand::{RngExt, SeedableRng};
use std::collections::HashMap;

/// Row-major matrices by tensor name, with their shapes.
pub(super) type Weights = HashMap<String, (Vec<usize>, Vec<f32>)>;

/// The configuration of the tiny model, in the reference's keys.
fn tiny_json(gated: bool, tied: bool) -> serde_json::Value {
    serde_json::json!({
        "architectures": ["T5ForConditionalGeneration"],
        "model_type": "t5",
        "is_encoder_decoder": true,
        "d_model": 16, "d_kv": 4, "num_heads": 3, "d_ff": 24, "vocab_size": 40,
        "num_layers": 2, "num_decoder_layers": 2,
        "relative_attention_num_buckets": 8, "relative_attention_max_distance": 16,
        "layer_norm_epsilon": 1e-6,
        "feed_forward_proj": if gated { "gated-gelu" } else { "relu" },
        "tie_word_embeddings": tied,
        "decoder_start_token_id": 0, "eos_token_id": 1, "pad_token_id": 0,
        "n_positions": 64
    })
}

/// The configuration of a T5 checkpoint whose tensors are the T5 layout's.
fn t5_config(json: &serde_json::Value) -> Config {
    Config::read(json, None, &|n: &str| {
        (n.starts_with("encoder.block.") || n.starts_with("decoder.block.")).then(Vec::new)
    })
    .unwrap()
}

/// Random weights of every tensor the T5 layout names for `cfg`.
fn tiny_weights(cfg: &Config, seed: u64) -> Weights {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut w = Weights::new();
    let (d, inner, ff) = (cfg.hidden, cfg.encoder.inner(), cfg.encoder.ffn);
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
    let config::Positions::RelativeBias { buckets, .. } = cfg.positions else {
        unreachable!("the T5 layout reads relative positions")
    };
    for (stack, layers, subs) in [
        ("encoder", cfg.encoder.layers, 2usize),
        ("decoder", cfg.decoder.layers, 3),
    ] {
        for l in 0..layers {
            for sub in 0..subs {
                let p = format!("{stack}.block.{l}.layer.{sub}");
                put(format!("{p}.layer_norm.weight"), vec![d], true);
                if sub + 1 == subs {
                    if cfg.feed_forward.gated {
                        put(
                            format!("{p}.DenseReluDense.wi_0.weight"),
                            vec![ff, d],
                            false,
                        );
                        put(
                            format!("{p}.DenseReluDense.wi_1.weight"),
                            vec![ff, d],
                            false,
                        );
                    } else {
                        put(format!("{p}.DenseReluDense.wi.weight"), vec![ff, d], false);
                    }
                    put(format!("{p}.DenseReluDense.wo.weight"), vec![d, ff], false);
                    continue;
                }
                let kind = if sub == 0 {
                    "SelfAttention"
                } else {
                    "EncDecAttention"
                };
                for proj in ["q", "k", "v"] {
                    put(format!("{p}.{kind}.{proj}.weight"), vec![inner, d], false);
                }
                put(format!("{p}.{kind}.o.weight"), vec![d, inner], false);
                if l == 0 && sub == 0 {
                    put(
                        format!("{p}.{kind}.relative_attention_bias.weight"),
                        vec![buckets, cfg.encoder.heads],
                        false,
                    );
                }
            }
        }
        put(format!("{stack}.final_layer_norm.weight"), vec![d], true);
    }
    put("shared.weight".into(), vec![cfg.vocab, d], false);
    if cfg.head == config::Head::Own {
        put("lm_head.weight".into(), vec![cfg.vocab, d], false);
    }
    w
}

fn built(cfg: &Config, w: &Weights) -> EncoderDecoder {
    let devices = vec![Device::Cpu; cfg.layers()];
    EncoderDecoder::build(cfg, &devices, false, &|name| {
        w.get(name)
            .map(|(shape, data)| Tensor::from_vec_f32(data.clone(), shape.clone()))
            .transpose()
    })
    .unwrap()
}

/// Writes the tiny gated model with its own head as a checkpoint in `dir`: its configuration,
/// its weights in one safetensors file and a word-level tokenizer of its vocabulary.
pub(crate) fn write_tiny_checkpoint(dir: &std::path::Path) {
    use tokenizers::models::wordlevel::WordLevel;
    let json = tiny_json(true, false);
    let cfg = t5_config(&json);
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), json.to_string()).unwrap();
    let tensors: Vec<(String, Vec<usize>, Vec<u8>)> = tiny_weights(&cfg, 7)
        .into_iter()
        .map(|(name, (shape, data))| {
            let bytes = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            (name, shape, bytes)
        })
        .collect();
    let views: Vec<(String, safetensors::tensor::TensorView)> = tensors
        .iter()
        .map(|(name, shape, bytes)| {
            let view =
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape.clone(), bytes)
                    .unwrap();
            (name.clone(), view)
        })
        .collect();
    safetensors::serialize_to_file(views, None, &dir.join("model.safetensors")).unwrap();
    let vocab: ahash::AHashMap<String, u32> = (0..cfg.vocab as u32)
        .map(|i| (format!("t{i}"), i))
        .collect();
    let model = WordLevel::builder()
        .vocab(vocab)
        .unk_token("t0".into())
        .build()
        .unwrap();
    tokenizers::Tokenizer::new(model)
        .save(dir.join("tokenizer.json"), false)
        .unwrap();
}

// The reference, ported from the published T5 forward.

/// `x [n, k]` times the transpose of `w [m, k]`: `[n, m]`.
pub(super) fn linear(x: &[f32], n: usize, w: &[f32], m: usize) -> Vec<f32> {
    let k = x.len() / n;
    let mut out = vec![0f32; n * m];
    for i in 0..n {
        for j in 0..m {
            out[i * m + j] = (0..k).map(|t| x[i * k + t] * w[j * k + t]).sum();
        }
    }
    out
}

fn layer_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let d = w.len();
    x.chunks(d)
        .flat_map(|row| {
            let var = row.iter().map(|v| v * v).sum::<f32>() / d as f32;
            let r = 1.0 / (var + eps).sqrt();
            row.iter()
                .zip(w)
                .map(move |(v, g)| g * (v * r))
                .collect::<Vec<_>>()
        })
        .collect()
}

fn gelu_new(x: f32) -> f32 {
    0.5 * x * (1.0 + ((2.0 / std::f32::consts::PI).sqrt() * (x + 0.044715 * x.powi(3))).tanh())
}

fn ref_bucket(rel: i64, bidirectional: bool, num_buckets: usize, max_distance: usize) -> usize {
    let mut num_buckets = num_buckets as i64;
    let mut buckets = 0i64;
    let mut rel = rel;
    if bidirectional {
        num_buckets /= 2;
        buckets += if rel > 0 { num_buckets } else { 0 };
        rel = rel.abs();
    } else {
        rel = -rel.min(0);
    }
    let max_exact = num_buckets / 2;
    if rel < max_exact {
        return (buckets + rel) as usize;
    }
    let large = max_exact
        + ((rel as f32 / max_exact as f32).ln() / (max_distance as f32 / max_exact as f32).ln()
            * (num_buckets - max_exact) as f32) as i64;
    (buckets + large.min(num_buckets - 1)) as usize
}

/// `T5Attention.forward`: queries from `x [n, d]`, keys and values from `kv [m, d]`, and an
/// optional relative bias table with its direction; a causal mask when `causal`.
#[allow(clippy::too_many_arguments)]
fn ref_attention(
    w: &Weights,
    p: &str,
    cfg: &Config,
    x: &[f32],
    kv: &[f32],
    bias: Option<(&[f32], bool)>,
    causal: bool,
) -> Vec<f32> {
    let (d, h, dk) = (cfg.hidden, cfg.encoder.heads, cfg.encoder.head_dim);
    let inner = h * dk;
    let (n, m) = (x.len() / d, kv.len() / d);
    let get = |s: &str| &w[&format!("{p}.{s}.weight")].1;
    let q = linear(x, n, get("q"), inner);
    let k = linear(kv, m, get("k"), inner);
    let v = linear(kv, m, get("v"), inner);
    let config::Positions::RelativeBias {
        buckets,
        max_distance,
    } = cfg.positions
    else {
        unreachable!("the T5 layout reads relative positions")
    };
    let mut ctx = vec![0f32; n * inner];
    for head in 0..h {
        for i in 0..n {
            let mut scores: Vec<f32> = (0..m)
                .map(|j| {
                    let mut s: f32 = (0..dk)
                        .map(|t| q[i * inner + head * dk + t] * k[j * inner + head * dk + t])
                        .sum();
                    if let Some((table, bidirectional)) = bias {
                        let b =
                            ref_bucket(j as i64 - i as i64, bidirectional, buckets, max_distance);
                        s += table[b * h + head];
                    }
                    if causal && j > i {
                        s = f32::NEG_INFINITY;
                    }
                    s
                })
                .collect();
            let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            scores.iter_mut().for_each(|s| *s = (*s - max).exp());
            let sum: f32 = scores.iter().sum();
            for t in 0..dk {
                ctx[i * inner + head * dk + t] = (0..m)
                    .map(|j| scores[j] / sum * v[j * inner + head * dk + t])
                    .sum();
            }
        }
    }
    linear(&ctx, n, get("o"), d)
}

fn ref_ffn(w: &Weights, p: &str, cfg: &Config, x: &[f32]) -> Vec<f32> {
    let (d, ff) = (cfg.hidden, cfg.encoder.ffn);
    let n = x.len() / d;
    let get = |s: &str| &w[&format!("{p}.DenseReluDense.{s}.weight")].1;
    let h: Vec<f32> = match cfg.feed_forward.gated {
        true => {
            let g = linear(x, n, get("wi_0"), ff);
            let l = linear(x, n, get("wi_1"), ff);
            g.iter().zip(&l).map(|(a, b)| gelu_new(*a) * b).collect()
        }
        false => linear(x, n, get("wi"), ff)
            .into_iter()
            .map(|a| a.max(0.0))
            .collect(),
    };
    linear(&h, n, get("wo"), d)
}

pub(super) fn add(a: &mut [f32], b: &[f32]) {
    a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
}

fn embed(w: &Weights, d: usize, ids: &[u32]) -> Vec<f32> {
    let table = &w["shared.weight"].1;
    ids.iter()
        .flat_map(|&i| table[i as usize * d..(i as usize + 1) * d].to_vec())
        .collect()
}

/// `T5ForConditionalGeneration.forward`: the logits of every position of `dec_in`.
fn ref_logits(w: &Weights, cfg: &Config, input: &[u32], dec_in: &[u32]) -> Vec<Vec<f32>> {
    let d = cfg.hidden;
    let eps = cfg.eps;
    let norm = |name: &str, x: &[f32]| layer_norm(x, &w[&format!("{name}.weight")].1, eps);
    let enc_table = &w["encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"].1;
    let dec_table = &w["decoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"].1;
    let mut h = embed(w, d, input);
    for l in 0..cfg.encoder.layers {
        let p = format!("encoder.block.{l}");
        let n = norm(&format!("{p}.layer.0.layer_norm"), &h);
        let a = ref_attention(
            w,
            &format!("{p}.layer.0.SelfAttention"),
            cfg,
            &n,
            &n,
            Some((enc_table, true)),
            false,
        );
        add(&mut h, &a);
        let n = norm(&format!("{p}.layer.1.layer_norm"), &h);
        add(&mut h, &ref_ffn(w, &format!("{p}.layer.1"), cfg, &n));
    }
    let enc = norm("encoder.final_layer_norm", &h);
    let mut h = embed(w, d, dec_in);
    for l in 0..cfg.decoder.layers {
        let p = format!("decoder.block.{l}");
        let n = norm(&format!("{p}.layer.0.layer_norm"), &h);
        let a = ref_attention(
            w,
            &format!("{p}.layer.0.SelfAttention"),
            cfg,
            &n,
            &n,
            Some((dec_table, false)),
            true,
        );
        add(&mut h, &a);
        let n = norm(&format!("{p}.layer.1.layer_norm"), &h);
        let a = ref_attention(
            w,
            &format!("{p}.layer.1.EncDecAttention"),
            cfg,
            &n,
            &enc,
            None,
            false,
        );
        add(&mut h, &a);
        let n = norm(&format!("{p}.layer.2.layer_norm"), &h);
        add(&mut h, &ref_ffn(w, &format!("{p}.layer.2"), cfg, &n));
    }
    let mut out = norm("decoder.final_layer_norm", &h);
    let head = match cfg.head {
        config::Head::Tied { .. } => {
            let scale = (d as f32).powf(-0.5);
            out.iter_mut().for_each(|x| *x *= scale);
            &w["shared.weight"].1
        }
        config::Head::Own => &w["lm_head.weight"].1,
    };
    linear(&out, dec_in.len(), head, cfg.vocab)
        .chunks(cfg.vocab)
        .map(<[f32]>::to_vec)
        .collect()
}

pub(super) fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap()
}

pub(super) fn assert_close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-4 * w.abs().max(1.0),
            "{what}: logit {i} is {g}, the reference {w}"
        );
    }
}

const INPUT: [u32; 12] = [5, 17, 3, 22, 9, 31, 2, 14, 27, 8, 11, 1];

fn logits_match(gated: bool, tied: bool) {
    let cfg = t5_config(&tiny_json(gated, tied));
    let w = tiny_weights(&cfg, 7);
    let model = built(&cfg, &w);
    let dec_in = [0u32, 12, 30, 4, 19, 6];
    let want = ref_logits(&w, &cfg, &INPUT, &dec_in);
    let encoded = model.encode(&INPUT).unwrap();
    let mut decoding = model.start(&encoded).unwrap();
    for (t, &token) in dec_in.iter().enumerate() {
        let got = model.step(&mut decoding, token).unwrap().to_vec_f32();
        assert_close(&got, &want[t], &format!("position {t}"));
    }
}

/// The gated-GELU variant with its own head matches the reference at every decoder position.
#[test]
fn gated_logits_match_the_reference() {
    logits_match(true, false);
}

/// The ReLU variant with a tied, scaled head matches the reference at every decoder position.
#[test]
fn tied_relu_logits_match_the_reference() {
    logits_match(false, true);
}

/// Greedy generation writes the reference's greedy tokens and stops at the end-of-sequence
/// token, which it does not return.
#[test]
fn greedy_generation_stops_at_the_eos() {
    let mut cfg = t5_config(&tiny_json(true, false));
    let w = tiny_weights(&cfg, 7);
    let mut seq = vec![cfg.decoder_start];
    for _ in 0..8 {
        let logits = ref_logits(&w, &cfg, &INPUT, &seq);
        seq.push(argmax(logits.last().unwrap()));
    }
    let greedy = &seq[1..];
    let k = (1..greedy.len())
        .find(|&k| !greedy[..k].contains(&greedy[k]))
        .expect("the greedy tokens of this seed hold a new token after the first");
    cfg.eos = greedy[k];
    let model = built(&cfg, &w);
    let mut pick = |logits: &Tensor| Ok(argmax(&logits.to_vec_f32()));
    let (tokens, end) = model
        .generate(&INPUT, 64, &mut pick, &mut |_| true)
        .unwrap();
    assert_eq!(end, End::Eos);
    assert_eq!(tokens, greedy[..k].to_vec());
    let (capped, end) = model.generate(&INPUT, 1, &mut pick, &mut |_| true).unwrap();
    assert_eq!((capped.len(), end), (1, End::Length));
}

/// Values of the reference bucket rule, worked by hand.
#[test]
fn relative_buckets_match_hand_checked_values() {
    for (rel, want) in [
        (0i64, 0usize),
        (1, 17),
        (-1, 1),
        (7, 23),
        (8, 24),
        (-8, 8),
        (12, 25),
        (200, 31),
        (-200, 15),
    ] {
        assert_eq!(
            relative_bucket(rel, true, 32, 128),
            want,
            "bidirectional {rel}"
        );
    }
    for (rel, want) in [
        (0i64, 0usize),
        (3, 0),
        (-1, 1),
        (-15, 15),
        (-16, 16),
        (-20, 17),
        (-64, 26),
        (-127, 31),
        (-128, 31),
        (-500, 31),
    ] {
        assert_eq!(relative_bucket(rel, false, 32, 128), want, "causal {rel}");
    }
}

/// The FLAN-T5 configuration reads as a gated tanh GELU with its own head, and a configuration
/// without the head key reads as tied and scaled.
#[test]
fn the_configuration_names_the_variant() {
    let cfg = t5_config(&tiny_json(true, false));
    assert_eq!(
        cfg.feed_forward,
        config::FeedForward {
            gated: true,
            activation: crate::tensor::ops::Activation::NewGelu
        }
    );
    assert_eq!(cfg.head, config::Head::Own);
    let mut json = tiny_json(false, true);
    json.as_object_mut().unwrap().remove("tie_word_embeddings");
    let cfg = t5_config(&json);
    assert_eq!(cfg.head, config::Head::Tied { scale: 0.25 });
    assert_eq!(
        cfg.feed_forward.activation,
        crate::tensor::ops::Activation::Relu
    );
}

/// The FLAN-T5-large checkpoint translates as the reference does.
///
/// The input ids, the greedy tokens, the text and the leading logit of the first 3 steps are
/// those of the reference implementation run in F32 on the same checkpoint.
#[test]
#[cfg_attr(
    not(feature = "model-tests"),
    ignore = "needs google/flan-t5-large in the Hugging Face cache"
)]
fn flan_t5_large_translates() {
    let dir = crate::inference::cache::hf::snapshot_with(
        "models--google--flan-t5-large",
        "model.safetensors",
    )
    .expect("flan-t5-large in the cache");
    assert!(claims_checkpoint_dir(&dir));
    let model = TextToText::load(&dir, false).unwrap();
    let prompt = "translate English to German: How old are you?";
    let ids = model.input_ids(prompt).unwrap();
    assert_eq!(ids, [13959, 1566, 12, 2968, 10, 571, 625, 33, 25, 58, 1]);
    let encoded = model.model().encode(&ids).unwrap();
    let mut decoding = model.model().start(&encoded).unwrap();
    for (token, (want_id, want_logit)) in
        [0u32, 2739, 2105]
            .into_iter()
            .zip([(2739u32, 9.6185f32), (2105, 5.9402), (436, 5.6479)])
    {
        let logits = model
            .model()
            .step(&mut decoding, token)
            .unwrap()
            .to_vec_f32();
        let top = argmax(&logits);
        assert_eq!(top, want_id);
        assert!((logits[top as usize] - want_logit).abs() < 1e-3);
    }
    let mut sampler = LogitsProcessor::from_sampling(
        0,
        crate::inference::sample::token_sampling::Sampling::ArgMax,
    );
    let out = model
        .generate(prompt, 32, &mut sampler, &mut |_| true)
        .unwrap();
    assert_eq!(out.tokens, [2739, 2105, 436, 292, 58]);
    assert_eq!(out.text, "Wie alte sind Sie?");
    assert_eq!(out.end, End::Eos);
}
