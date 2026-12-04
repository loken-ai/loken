//! The 2 mixers of the Olala model against the reference, and their decode steps against
//! their prompt.
//!
//! Each recorded case is one reference block with seeded weights.
//! Its "prompt" output reads every row without a cache.
//! Its "decode" output, when recorded, reads the first rows as a prompt and each later row as a
//! decode step through the reference's cache.

use super::diff_tpa::{DiffAttention, DiffTpaSettings, GateAct, GateSettings, Rotary, Weight};
use super::mamba3::{Mamba3Mimo, Mamba3Settings};
use super::mixer::Mixer;
use crate::tensor::quantized::{GgmlDType, QTensor};
use crate::tensor::{Device, Tensor};
use serde_json::Value;
use std::sync::Arc;

/// The reference's epsilon of its norms in every recorded case.
const NORM_EPS: f32 = 1e-6;
/// The offset the reference's block adds to a zero-centred gate's input.
const REFERENCE_GATE_BIAS: f32 = 1.15;
/// The largest difference allowed from the reference, and between a prompt and its steps.
const TOLERANCE: f32 = 1e-4;

fn cases() -> Value {
    serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/vectors/olala_mixers.json"
    )))
    .unwrap()
}

fn floats(v: &Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

fn dims(v: &Value) -> Vec<usize> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as usize)
        .collect()
}

/// The tensor of the case's weight `key`, by its name in the reference's block.
fn tensor(case: &Value, key: &str) -> Option<Tensor> {
    case["weights"]
        .get(key)
        .map(|w| Tensor::from_vec(floats(&w["data"]), dims(&w["shape"]), &Device::Cpu).unwrap())
}

/// The case's weight `key` stored in F32, as a mixer reads it.
fn weight(case: &Value, key: &str) -> Option<Weight> {
    tensor(case, key).map(|t| Arc::new(QTensor::quantize(&t, GgmlDType::F32).unwrap()))
}

fn flag(case: &Value, key: &str) -> bool {
    case["settings"]
        .get(key)
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

/// The case's input `[1, tokens, hidden]`.
fn input(case: &Value) -> Tensor {
    let data = floats(&case["input"]);
    let hidden = case["settings"]["hidden_size"].as_u64().unwrap() as usize;
    Tensor::from_vec(data.clone(), (1, data.len() / hidden, hidden), &Device::Cpu).unwrap()
}

fn values(t: &Tensor) -> Vec<f32> {
    t.flatten_all().unwrap().to_vec1::<f32>().unwrap()
}

fn worst(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0f32, f32::max)
}

/// The Mamba-3 mixer of the case, its tensors from `get` by their name in the reference's block.
fn mamba3_from(case: &Value, get: impl Fn(&str) -> Option<Weight>) -> Mamba3Mimo {
    let settings = Mamba3Settings {
        norm_eps: NORM_EPS,
        zero_centered_gamma: flag(case, "zero_centered_gamma"),
    };
    Mamba3Mimo::load(settings, |key| get(&format!("mixer.{key}"))).unwrap()
}

fn mamba3(case: &Value) -> Mixer {
    Mixer::Mamba3(mamba3_from(case, |key| weight(case, key)))
}

/// The attention mixer of the case.
fn attention(case: &Value) -> Mixer {
    Mixer::DiffAttention(attention_from(case, |key| weight(case, key)))
}

/// The attention mixer of the case, with the settings the reference's config sets from the
/// recorded keys and its defaults, its tensors from `get`.
fn attention_from(case: &Value, weights: impl Fn(&str) -> Option<Weight>) -> DiffAttention {
    let get = |k: &str| case["settings"].get(k);
    let heads = get("num_attention_heads").unwrap().as_u64().unwrap() as usize;
    let theta = get("rope_theta").and_then(Value::as_f64).unwrap_or(0.0) as f32;
    let rotary = match get("rope_type").and_then(Value::as_str) {
        Some("rope") => Some(Rotary::Full { theta }),
        Some("p-rope") => Some(Rotary::Partial { theta }),
        _ => None,
    };
    let window = get("slw_wsize").and_then(Value::as_i64).unwrap_or(-1);
    let softcap = get("softcap_attn").and_then(Value::as_f64).unwrap_or(0.0) as f32;
    let settings = DiffTpaSettings {
        heads,
        signal_heads: get("num_signal_heads_diff")
            .and_then(Value::as_u64)
            .map_or(heads / 2, |n| n as usize),
        head_dim: get("head_dim").unwrap().as_u64().unwrap() as usize,
        rank: get("tpa_rank").unwrap().as_u64().unwrap() as usize,
        norm_eps: NORM_EPS,
        zero_centered_gamma: flag(case, "zero_centered_gamma"),
        rotary,
        window: (window >= 0).then_some(window as usize),
        softcap: (softcap > 0.0).then_some(softcap),
        completed_p: flag(case, "use_completed_p"),
        exclusive: flag(case, "xsa"),
    };
    let gate = GateSettings {
        act: match get("gate_act").and_then(Value::as_str) {
            Some("sigmoid") => GateAct::Sigmoid,
            _ => GateAct::Silu,
        },
        bias: match flag(case, "zero_centered_gate") {
            true => REFERENCE_GATE_BIAS,
            false => 0.0,
        },
    };
    DiffAttention::load(settings, gate, weights).unwrap()
}

/// The mixer's output over the whole input must match the reference's within the tolerance.
fn prompt_matches(name: &str, build: fn(&Value) -> Mixer) {
    let all = cases();
    let case = &all[name];
    let mut mixer = build(case);
    let out = mixer.forward(&input(case), 0).unwrap();
    let want = &case["prompt"];
    assert_eq!(&out.dims()[1..], dims(&want["shape"]).as_slice());
    let w = worst(&values(&out), &floats(&want["data"]));
    assert!(w < TOLERANCE, "{name}: worst difference {w}");
}

/// The first rows as a prompt, then each later row as a step, must give the outputs of the
/// whole input as a prompt, and the reference's steps where they are recorded.
fn steps_continue_the_prompt(name: &str, build: fn(&Value) -> Mixer) {
    let all = cases();
    let case = &all[name];
    let x = input(case);
    let tokens = x.dims()[1];
    let prompt = case["prompt_tokens"].as_u64().unwrap() as usize;
    let whole = values(&build(case).forward(&x, 0).unwrap());

    let mut mixer = build(case);
    let mut got = values(&mixer.forward(&x.narrow(1, 0, prompt).unwrap(), 0).unwrap());
    for t in prompt..tokens {
        let row = mixer.forward(&x.narrow(1, t, 1).unwrap(), t).unwrap();
        got.extend(values(&row));
    }
    let w = worst(&got, &whole);
    assert!(w < TOLERANCE, "{name}: steps off the prompt by {w}");
    if let Some(decode) = case.get("decode") {
        let w = worst(&got, &floats(&decode["data"]));
        assert!(w < TOLERANCE, "{name}: steps off the reference's by {w}");
    }
}

#[test]
fn a_default_mamba3_mixer_matches_the_reference() {
    prompt_matches("mamba_defaults", mamba3);
}

#[test]
fn a_mamba3_mixer_with_every_option_matches_the_reference() {
    prompt_matches("mamba_options", mamba3);
}

#[test]
fn a_mamba3_mixer_of_2_groups_matches_the_reference() {
    prompt_matches("mamba_groups", mamba3);
}

#[test]
fn mamba3_steps_continue_the_prompt() {
    for name in ["mamba_defaults", "mamba_options", "mamba_groups"] {
        steps_continue_the_prompt(name, mamba3);
    }
}

#[test]
fn the_published_diff_tpa_mixer_matches_the_reference() {
    prompt_matches("attn_published", attention);
}

#[test]
fn a_diff_tpa_mixer_with_rotary_and_a_head_gate_matches_the_reference() {
    prompt_matches("attn_options", attention);
}

#[test]
fn diff_tpa_steps_continue_the_prompt() {
    for name in ["attn_published", "attn_options"] {
        steps_continue_the_prompt(name, attention);
    }
}

#[test]
fn a_snapshot_restores_the_state_a_step_continues_from() {
    let all = cases();
    for (name, build) in [
        ("mamba_defaults", mamba3 as fn(&Value) -> Mixer),
        ("attn_published", attention),
    ] {
        let case = &all[name];
        let x = input(case);
        let prompt = case["prompt_tokens"].as_u64().unwrap() as usize;
        let mut mixer = build(case);
        mixer.forward(&x.narrow(1, 0, prompt).unwrap(), 0).unwrap();
        let kept = mixer.snapshot().unwrap().unwrap();
        let row = x.narrow(1, prompt, 1).unwrap();
        let first = values(&mixer.forward(&row, prompt).unwrap());
        mixer.restore(&kept).unwrap();
        let again = values(&mixer.forward(&row, prompt).unwrap());
        assert_eq!(first, again, "{name}");
    }
}

/// The formats the published Olala file stores its matrices in.
const STORED_FORMATS: [GgmlDType; 3] = [GgmlDType::Q8_0, GgmlDType::Q6K, GgmlDType::BF16];

/// The steps of a row's 8-bit rounding a mixer's output may move by.
const ROW_STEPS: f32 = 4.0;

/// Values spread evenly over `[-scale, scale]`, the same for the same `seed`.
fn seeded(count: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let unit = (1u64 << 24) as f32;
    (0..count)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / unit * 2.0 - 1.0) * scale
        })
        .collect()
}

type Weights = std::collections::HashMap<String, Weight>;

/// The case's tensors with each projection of the rows widened to `width` inputs of seeded
/// values: once stored in `dtype`, once as its decoded values in F32.
/// The other tensors are the case's, in F32, in both.
fn widened(case: &Value, width: usize, dtype: GgmlDType) -> (Weights, Weights) {
    let hidden = case["settings"]["hidden_size"].as_u64().unwrap() as usize;
    let (mut stored, mut decoded) = (Weights::new(), Weights::new());
    for (i, (key, w)) in case["weights"].as_object().unwrap().iter().enumerate() {
        let shape = dims(&w["shape"]);
        if key.ends_with(".weight") && shape.len() == 2 && shape[1] == hidden {
            let rows = shape[0];
            let scale = 1.0 / (width as f32).sqrt();
            let values = seeded(rows * width, i as u64, scale);
            let t = Tensor::from_vec(values, (rows, width), &Device::Cpu).unwrap();
            let q = QTensor::quantize(&t, dtype).unwrap();
            let back = q
                .dequantize(&Device::Cpu)
                .unwrap()
                .to_dtype(crate::tensor::DType::F32)
                .unwrap();
            let back = QTensor::quantize(&back, GgmlDType::F32).unwrap();
            stored.insert(key.clone(), Arc::new(q));
            decoded.insert(key.clone(), Arc::new(back));
        } else {
            let f = weight(case, key).unwrap();
            stored.insert(key.clone(), f.clone());
            decoded.insert(key.clone(), f);
        }
    }
    (stored, decoded)
}

/// The bytes the tensors of `map` take as stored.
fn stored_bytes(map: &Weights) -> u64 {
    map.values().map(|w| super::diff_tpa::stored_bytes(w)).sum()
}

/// The largest difference, relative to the largest output, between a mixer reading its
/// projections stored in `dtype` and the same mixer reading their decoded values in F32.
///
/// A block format's product rounds its rows to 8-bit values over each block's largest.
/// A half format's product reads its rows in F32.
fn row_rounding(dtype: GgmlDType) -> f32 {
    match dtype {
        GgmlDType::F16 | GgmlDType::BF16 => TOLERANCE,
        _ => ROW_STEPS / i8::MAX as f32,
    }
}

/// A mixer whose projections are stored in a format of the published file holds them in that
/// format, and gives the output of the same mixer holding their decoded values in F32.
/// The outputs differ by the rounding of the rows the product through blocks reads.
#[test]
fn the_olala_mixers_read_their_projections_as_stored() {
    let all = cases();
    let width = GgmlDType::Q6K.block_size();
    for dtype in STORED_FORMATS {
        for name in ["mamba_defaults", "attn_published"] {
            let case = &all[name];
            let (stored, decoded) = widened(case, width, dtype);
            let build = |map: &Weights| -> (Mixer, u64) {
                let get = |k: &str| map.get(k).cloned();
                if name.starts_with("mamba") {
                    let m = mamba3_from(case, get);
                    let bytes = m.weight_bytes();
                    (Mixer::Mamba3(m), bytes)
                } else {
                    let m = attention_from(case, get);
                    let bytes = m.weight_bytes();
                    (Mixer::DiffAttention(m), bytes)
                }
            };
            let (mut held, held_bytes) = build(&stored);
            let (mut wide, _) = build(&decoded);
            assert_eq!(
                held_bytes,
                stored_bytes(&stored),
                "{name} {dtype:?}: held as stored"
            );
            let tokens = input(case).dims()[1];
            let x = Tensor::from_vec(
                seeded(tokens * width, 7, 1.0),
                (1, tokens, width),
                &Device::Cpu,
            )
            .unwrap();
            let got = values(&held.forward(&x, 0).unwrap());
            let want = values(&wide.forward(&x, 0).unwrap());
            let largest = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let w = worst(&got, &want) / largest;
            eprintln!("{name} {dtype:?}: worst relative difference {w}");
            assert!(
                w < row_rounding(dtype),
                "{name} {dtype:?}: {w} off the decoded values"
            );
        }
    }
}
