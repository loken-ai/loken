//! The Olala model loaded from a GGUF file under the converter's tensor names, against the
//! reference's logits for the same weights.
//!
//! `tests/vectors/olala_model.json` holds a tiny model the reference built.
//! It carries the header keys, the tensors as the converter writes them, a prompt and the
//! reference's logits at every position of the prompt.
//! Every weight sits on a grid that the file stores as integers, so the file holds the
//! reference's weights exactly.

use super::*;
use crate::inference::place::layer_executor::HeteroPlan;
use crate::tensor::gguf_write::{write_gguf_with_metadata, GgufEntry};
use crate::tensor::quantized::gguf_file::{self, Value};
use crate::tensor::quantized::GgmlDType;
use serde_json::Value as Json;

/// The largest difference allowed from the reference's logits.
const TOLERANCE: f32 = 1e-3;
/// The largest difference allowed between a decoded step and the same row read in a prompt.
const STEP_TOLERANCE: f32 = 1e-4;
/// The rows of the prompt read as decoded steps after the first rows.
const STEPS: usize = 3;

fn vector() -> Json {
    serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/vectors/olala_model.json"
    )))
    .unwrap()
}

/// The header of the vector's model, each key under its architecture.
fn metadata(v: &Json) -> Vec<(String, Value)> {
    let arch = v["architecture"].as_str().unwrap();
    let mut out = vec![(
        "general.architecture".to_string(),
        Value::String(arch.to_string()),
    )];
    for (key, x) in v["header"].as_object().unwrap() {
        let value = match x {
            Json::Bool(b) => Value::Bool(*b),
            Json::String(s) => Value::String(s.clone()),
            Json::Number(n) if n.is_u64() => Value::U32(n.as_u64().unwrap() as u32),
            Json::Number(n) => Value::F32(n.as_f64().unwrap() as f32),
            other => panic!("header key {key}: {other}"),
        };
        out.push((format!("{arch}.{key}"), value));
    }
    out
}

/// The format a tensor is written in, by its name.
type Format = fn(&str) -> GgmlDType;

/// Every tensor in F32: the file holds the reference's weights exactly.
fn all_f32(_: &str) -> GgmlDType {
    GgmlDType::F32
}

/// The format the published Olala file stores the tensor `name` in.
pub(crate) fn published_format(name: &str) -> GgmlDType {
    let stem = name
        .strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
        .map_or(name, |(_, stem)| stem);
    match stem {
        "ffn_down_exps.weight" => GgmlDType::Q6K,
        "attn_output.weight" | "ffn_down_shexp.weight" | "ffn_latent_up.weight" => GgmlDType::BF16,
        "ssm_in.weight"
        | "ssm_in_dyn.weight"
        | "attn_q.weight"
        | "attn_gate.weight"
        | "attn_lambda.weight"
        | "attn_shift_k.weight"
        | "attn_shift_v.weight"
        | "attn_wa_k.weight"
        | "attn_wa_v.weight"
        | "attn_wb_k.weight"
        | "attn_wb_v.weight"
        | "ffn_latent_down.weight"
        | "ffn_up_exps.weight"
        | "ffn_up_shexp.weight"
        | "output.weight"
        | "token_embd.weight" => GgmlDType::Q8_0,
        _ => GgmlDType::F32,
    }
}

/// Every projection of the blocks' mixers and dense feed-forwards in BF16, every other tensor
/// in F32.
fn projections_bf16(name: &str) -> GgmlDType {
    let stem = name
        .strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'));
    match (published_format(name), stem) {
        (GgmlDType::F32, _) => GgmlDType::F32,
        (_, Some((_, s))) if !s.contains("_exps") => GgmlDType::BF16,
        _ => GgmlDType::F32,
    }
}

/// The published formats, with the vectors of the mixers in BF16: the mixers hold F32 copies
/// of them.
pub(crate) fn narrow_mixer_vectors(name: &str) -> GgmlDType {
    let stem = name
        .strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'));
    match (published_format(name), stem) {
        (GgmlDType::F32, Some((_, s))) if s.starts_with("ssm_") || s.starts_with("attn_") => {
            GgmlDType::BF16
        }
        (format, _) => format,
    }
}

/// The vector's tensors, each value its integer over the grid, each in the format `format`
/// names for it.
/// A tensor whose rows do not fill whole blocks of that format is written in F32.
fn entries(v: &Json, format: Format) -> Vec<GgufEntry> {
    let grid = v["grid"].as_f64().unwrap() as f32;
    v["tensors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| {
            let name = t["name"].as_str().unwrap().to_string();
            let dims: Vec<usize> = t["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|d| d.as_u64().unwrap() as usize)
                .collect();
            let values: Vec<f32> = t["q"]
                .as_array()
                .unwrap()
                .iter()
                .map(|q| q.as_i64().unwrap() as f32 / grid)
                .collect();
            let row = dims.last().copied().unwrap_or(1);
            let dtype = match format(&name) {
                d if row.is_multiple_of(d.block_size()) => d,
                _ => GgmlDType::F32,
            };
            let tensor = Tensor::from_vec(values, dims.as_slice(), &Device::Cpu).unwrap();
            let data = crate::tensor::quantized::QTensor::quantize(&tensor, dtype)
                .unwrap()
                .data()
                .unwrap()
                .into_owned();
            GgufEntry {
                name,
                dims,
                dtype,
                data,
            }
        })
        .collect()
}

/// The vector's model written as a GGUF file in a directory of its own, each tensor in the
/// format `format` names, and the file's path.
pub(crate) fn write_as(tag: &str, format: Format) -> std::path::PathBuf {
    let v = vector();
    let dir = crate::test_dir(&format!("loken-olala-model-{tag}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("m.gguf");
    write_gguf_with_metadata(&path, &metadata(&v), &entries(&v, format)).unwrap();
    path
}

/// The vector's model written in F32.
fn write(tag: &str) -> std::path::PathBuf {
    write_as(tag, all_f32)
}

/// The model of the file at `path`, every layer on the host.
fn load(path: &std::path::Path) -> GenericHeteroTransformer {
    let gguf_file::MappedGguf { content, mmap, .. } = gguf_file::open_mapped(path).unwrap();
    let layers = vector()["header"]["block_count"].as_u64().unwrap() as usize;
    let plan = HeteroPlan::calculate_with_kv(layers, 1 << 20, &[], &[], 1.0, 0);
    GenericHeteroTransformer::from_gguf(content, &mmap[..], &HashMap::new(), &plan).unwrap()
}

/// The logits of the last of `ids`, read at positions from `pos`.
fn logits(model: &mut GenericHeteroTransformer, ids: &[u32], pos: usize) -> Vec<f32> {
    let input = Tensor::from_vec(ids.to_vec(), (1usize, ids.len()), &Device::Cpu).unwrap();
    model
        .forward(&input, pos)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
}

fn prompt(v: &Json) -> Vec<u32> {
    v["prompt"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

/// The reference's logits at position `at` of the prompt.
fn reference_at(v: &Json, at: usize) -> Vec<f32> {
    v["logits"][at]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

fn worst(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "logits are the vocabulary's");
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0f32, f32::max)
}

/// The blocks are assembled from the tensors: Mamba-3 and differential attention mixers, a
/// geodesic residual, and routed experts behind their latent projections.
/// The prompt's last logits are the reference's.
#[test]
fn an_olala_gguf_gives_the_reference_logits() {
    let v = vector();
    let path = write("prompt");
    let mut model = load(&path);
    let kinds: String = model
        .layers
        .iter()
        .map(|l| match l.mixer {
            super::mixer::Mixer::Mamba3(_) => 'M',
            super::mixer::Mixer::DiffAttention(_) => 'V',
            _ => '?',
        })
        .collect();
    assert_eq!(kinds, v["header"]["layer_types"].as_str().unwrap());
    for (i, layer) in model.layers.iter().enumerate() {
        assert!(layer.geodesic.is_some(), "layer {i}: a geodesic residual");
        let moe = layer.moe.as_ref().expect("routed experts");
        assert!(
            moe.routed_down.is_some() && moe.routed_up.is_some(),
            "layer {i}: latent experts"
        );
        assert!(moe.up_relu2, "layer {i}: ungated experts");
    }
    let ids = prompt(&v);
    let got = logits(&mut model, &ids, 0);
    let w = worst(&got, &reference_at(&v, ids.len() - 1));
    drop(model);
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
    assert!(w < TOLERANCE, "worst difference {w} from the reference");
}

/// The steps of their formats' rounding the logits of a file in narrower formats may move by,
/// relative to the largest reference logit.
const ROUNDING_STEPS: f32 = 4.0;

/// The largest difference of the prompt's last logits from the reference's, relative to the
/// largest reference logit, for the file written as `format`.
fn relative_error(tag: &str, format: Format) -> f32 {
    let v = vector();
    let path = write_as(tag, format);
    let mut model = load(&path);
    let ids = prompt(&v);
    let got = logits(&mut model, &ids, 0);
    let want = reference_at(&v, ids.len() - 1);
    drop(model);
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
    let largest = want.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    worst(&got, &want) / largest
}

/// A file whose tensors take the formats the published file stores them in, 8-bit blocks and
/// BF16, gives the reference's logits within the rounding of 8-bit blocks.
/// A tensor whose rows do not fill whole blocks of its format stays F32.
#[test]
fn an_olala_gguf_in_the_published_formats_gives_the_reference_logits() {
    let w = relative_error("published", published_format);
    eprintln!("published formats: worst relative difference {w}");
    assert!(w < ROUNDING_STEPS / i8::MAX as f32, "{w} off the reference");
}

/// A file whose block projections are BF16 gives the reference's logits within the rounding of
/// BF16.
#[test]
fn an_olala_gguf_in_bf16_gives_the_reference_logits() {
    let w = relative_error("bf16", projections_bf16);
    eprintln!("bf16 projections: worst relative difference {w}");
    let step = 2.0f32.powi(-(half::bf16::MANTISSA_DIGITS as i32));
    assert!(w < ROUNDING_STEPS * step, "{w} off the reference");
}

/// Every tensor the published file stores narrower than F32 in BF16: the token table, the
/// output head, the routed expert stacks and the block projections.
fn narrow_tensors_bf16(name: &str) -> GgmlDType {
    match published_format(name) {
        GgmlDType::F32 => GgmlDType::F32,
        _ => GgmlDType::BF16,
    }
}

/// A file whose token table, output head, routed expert stacks and projections are BF16 loads
/// on the host, and its prompt and a decoded step give the reference's logits within the
/// rounding of BF16.
#[test]
fn an_olala_gguf_with_bf16_tables_and_stacks_gives_the_reference_logits() {
    let v = vector();
    let path = write_as("bf16-tables", narrow_tensors_bf16);
    let gguf_file::MappedGguf { content, .. } = gguf_file::open_mapped(&path).unwrap();
    for name in [
        "token_embd.weight",
        "output.weight",
        "blk.0.ffn_down_exps.weight",
    ] {
        assert_eq!(
            content.tensor_infos[name].ggml_dtype,
            GgmlDType::BF16,
            "{name} is stored BF16"
        );
    }
    drop(content);
    let mut model = load(&path);
    let ids = prompt(&v);
    let last = ids.len() - 1;
    let prompt_logits = logits(&mut model, &ids[..last], 0);
    let step_logits = logits(&mut model, &ids[last..], last);
    drop(model);
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
    let step = 2.0f32.powi(-(half::bf16::MANTISSA_DIGITS as i32));
    for (at, got) in [(last - 1, prompt_logits), (last, step_logits)] {
        let want = reference_at(&v, at);
        let largest = want.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let w = worst(&got, &want) / largest;
        eprintln!("bf16 tables and stacks, position {at}: worst relative difference {w}");
        assert!(
            w < ROUNDING_STEPS * step,
            "position {at}: {w} off the reference"
        );
    }
}

/// The rows of the prompt each forward reads when it is read in chunks.
const CHUNK: usize = 3;
/// The rows of queries each attention reads against its cache at a time.
const QUERY_TILE: usize = 2;

/// A prompt longer than several chunks and longer than each attention's window, read in
/// chunks, gives the reference's logits at the end of every chunk.
///
/// Each attention reads its queries in tiles.
/// Its cache never holds more than its window and 1 tile of rows.
/// Its scores never cover more than 1 tile of queries over those rows.
/// The buffers it takes stay within what the placement counts for 1 chunk.
#[test]
fn an_olala_prompt_read_in_chunks_keeps_its_attention_buffers_within_the_window() {
    let v = vector();
    let path = write("chunks");
    let ids = prompt(&v);
    let header = |key: &str| v["header"][key].as_u64().unwrap() as usize;
    let window = header("attention.sliding_window");
    assert!(ids.len() > window + 1, "the prompt passes the window");
    assert!(ids.len() > 2 * CHUNK, "the prompt takes several chunks");
    let mut model = load(&path);
    for layer in model.layers.iter_mut() {
        if let super::mixer::Mixer::DiffAttention(m) = &mut layer.mixer {
            m.set_query_tile(QUERY_TILE);
        }
    }
    let _ = super::diff_tpa::take_taken();
    let mut errors = Vec::new();
    for from in (0..ids.len()).step_by(CHUNK) {
        let to = (from + CHUNK).min(ids.len());
        let got = logits(&mut model, &ids[from..to], from);
        errors.push((to - 1, worst(&got, &reference_at(&v, to - 1))));
    }
    let taken = super::diff_tpa::take_taken();
    let attention = model
        .layers
        .iter()
        .find_map(|l| match &l.mixer {
            super::mixer::Mixer::DiffAttention(m) => Some(m),
            _ => None,
        })
        .expect("an attention layer");
    let s = attention.settings().clone();
    let counted = attention.forward_bytes_at(ids.len(), CHUNK);
    drop(model);
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
    for (at, e) in errors {
        assert!(
            e < TOLERANCE,
            "position {at}: worst difference {e} from the reference"
        );
    }
    let kv_heads = s.heads - s.signal_heads;
    let row = kv_heads * s.head_dim;
    let held = window + QUERY_TILE;
    assert!(taken.scores > 0, "the attention ran on this thread");
    assert!(
        taken.cache <= 2 * held * row,
        "cache of {} floats",
        taken.cache
    );
    assert!(
        taken.cache < 2 * ids.len() * row,
        "the cache stops short of the prompt"
    );
    assert!(
        taken.scores <= s.heads / kv_heads * QUERY_TILE * held,
        "scores of {} floats",
        taken.scores
    );
    assert!(taken.gathered <= 2 * held * s.head_dim);
    assert!(taken.mask <= QUERY_TILE * held);
    // The cache's rows beyond those the cache count holds through a step, in bytes.
    let f = std::mem::size_of::<f32>();
    let beyond = taken.cache.saturating_sub(2 * (window + 1) * row) * f;
    let measured = beyond
        + taken.gathered * f
        + (super::diff_tpa::SCORE_BUFFERS * taken.scores + taken.mask) * f;
    assert!(
        measured as u64 <= counted,
        "the forward took {measured} bytes beyond its cache, the placement counts {counted}"
    );
}

/// The bytes the header counts for the host mixers are the bytes the loaded mixers hold.
///
/// Each mixer holds its tensors in the bytes the header counts: projections as stored, vectors
/// in F32.
/// Between the forwards of a sequence, each Mamba-3 mixer holds its state, and each attention
/// its window: 1 row of keys and values fewer than the count, which holds the row read
/// through a step.
#[test]
fn the_olala_host_mixers_hold_what_the_header_counts() {
    let v = vector();
    let path = write_as("held", narrow_mixer_vectors);
    let gguf_file::MappedGguf { content, .. } = gguf_file::open_mapped(&path).unwrap();
    let header = |key: &str| v["header"][key].as_u64().unwrap() as usize;
    let counted = super::HostMixerBytes::read(&content, 0..header("block_count")).unwrap();
    let mut model = load(&path);
    let ids = prompt(&v);
    let last = ids.len() - 1;
    logits(&mut model, &ids[..last], 0);
    logits(&mut model, &ids[last..], last);
    // 1 row of keys and values of every key head, in F32.
    let kv_row = (2
        * header("attention.head_count_kv")
        * header("attention.key_length")
        * std::mem::size_of::<f32>()) as u64;
    // The work of 1 chunk the placement counts is the largest the loaded attentions count.
    let work = model
        .layers
        .iter()
        .filter_map(|l| match &l.mixer {
            super::mixer::Mixer::DiffAttention(m) => Some(m.forward_bytes_at(ids.len(), CHUNK)),
            _ => None,
        })
        .max()
        .unwrap();
    assert_eq!(counted.forward_at(ids.len(), CHUNK), work);
    assert!(work > 0, "an attention's chunk takes its scores");
    let mut held = 0u64;
    for (il, layer) in model.layers.iter().enumerate() {
        let (weights, stored) = super::loader::host_mixer_tensor_bytes(&content, il);
        assert!(weights > stored, "layer {il}: F32 copies of BF16 vectors");
        held += weights - stored + layer.mixer.state_host_bytes();
        match &layer.mixer {
            super::mixer::Mixer::Mamba3(m) => {
                assert_eq!(m.weight_bytes(), weights, "layer {il}: weights");
                assert_eq!(
                    m.state_bytes(),
                    layer.mixer.state_host_bytes(),
                    "layer {il}"
                );
            }
            super::mixer::Mixer::DiffAttention(m) => {
                assert_eq!(m.weight_bytes(), weights, "layer {il}: weights");
                let w = header("attention.sliding_window");
                assert!(ids.len() > w + 1, "the prompt passes the window");
                held += kv_row;
            }
            _ => panic!("layer {il}: a host mixer"),
        }
    }
    drop(model);
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
    assert_eq!(counted.at(ids.len()), held);
}

/// The prompt's first rows, then each later row as a decoded step, give the reference's logits
/// at every step, and the last step gives what the whole prompt read at once gives.
#[test]
fn olala_decoded_steps_give_the_longer_prompt_logits() {
    let v = vector();
    let path = write("steps");
    let ids = prompt(&v);
    let first = ids.len() - STEPS;
    let mut model = load(&path);
    let got = logits(&mut model, &ids[..first], 0);
    let mut errors = vec![worst(&got, &reference_at(&v, first - 1))];
    let mut last = got;
    for (t, id) in ids.iter().enumerate().skip(first) {
        last = logits(&mut model, &[*id], t);
        errors.push(worst(&last, &reference_at(&v, t)));
    }
    let mut whole = load(&path);
    let at_once = logits(&mut whole, &ids, 0);
    let w = worst(&last, &at_once);
    drop((model, whole));
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
    for (step, e) in errors.iter().enumerate() {
        assert!(
            *e < TOLERANCE,
            "step {step}: worst difference {e} from the reference"
        );
    }
    assert!(
        w < STEP_TOLERANCE,
        "the last step is {w} off the whole prompt"
    );
}
