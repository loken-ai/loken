//! A safetensors checkpoint converted to GGUF gives the model the checkpoint gives.
//!
//! The seeded toy checkpoints of `tests/vectors/dense_llama` are converted with every tensor in
//! F32, the file is loaded by the generic loader, and its logits are compared with those of the
//! checkpoint loaded directly.
//! Their architecture pairs adjacent rotary lanes in a GGUF file and half a head apart in the
//! checkpoint, so the query and key rows are reordered on the way.

use super::dense_convert::{head_rows, plan, DenseSource};
use super::GenericHeteroTransformer;
use crate::inference::load::block_scaled_convert::{convert, Formats};
use crate::inference::place::layer_executor::HeteroPlan;
use crate::tensor::quantized::gguf_file;
use crate::tensor::quantized::GgmlDType;
use crate::tensor::safetensors::MmapedSafetensors;
use crate::tensor::{Device, Tensor};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The chat template the toy checkpoint declares.
const TEMPLATE: &str = "{% for m in messages %}{{ m.content }}{% endfor %}";

/// Every tensor in F32.
const WIDE: Formats = Formats {
    gate_up: GgmlDType::F32,
    down: GgmlDType::F32,
    always_read: GgmlDType::F32,
};

fn vectors(dir: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/vectors/dense_llama")
        .join(dir)
}

/// The toy checkpoint `dir` in a folder of its own, with a tokenizer and a chat template.
fn checkpoint(dir: &str) -> PathBuf {
    let out = crate::test_dir(&format!("loken-dense-convert-{dir}"));
    for file in ["config.json", "model.safetensors"] {
        std::fs::copy(vectors(dir).join(file), out.join(file)).unwrap();
    }
    std::fs::write(out.join("tokenizer.json"), "{}").unwrap();
    let config = serde_json::json!({ "chat_template": TEMPLATE });
    std::fs::write(out.join("tokenizer_config.json"), config.to_string()).unwrap();
    out
}

/// The prompt the reference logits were taken on.
fn prompt(dir: &str) -> Vec<u32> {
    let v = unsafe { MmapedSafetensors::new(vectors(dir).join("vectors.safetensors")) }.unwrap();
    v.load("ids", &Device::Cpu)
        .unwrap()
        .to_dtype(crate::tensor::DType::F32)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
        .iter()
        .map(|v| *v as u32)
        .collect()
}

/// The logits of the last position of `ids`.
fn last_logits(model: &mut GenericHeteroTransformer, ids: &[u32]) -> Vec<f32> {
    let input = Tensor::from_vec(ids.to_vec(), (1usize, ids.len()), &Device::Cpu).unwrap();
    model
        .forward(&input, 0)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
}

fn host_plan(layers: usize) -> HeteroPlan {
    HeteroPlan::calculate_with_kv(layers, 1 << 20, &[], &[], 1.0, 0)
}

/// The checkpoint in `dir` loaded as the engine loads a checkpoint folder.
fn load_checkpoint(dir: &Path) -> GenericHeteroTransformer {
    use crate::inference::load::awq_loader as awql;
    let path = dir.to_string_lossy();
    let cfg = awql::parse_config_json(&path).unwrap();
    let (header, shards) =
        crate::inference::engine::llm_engine::awq_checkpoint(&path, Default::default()).unwrap();
    let ck = super::DenseCheckpoint::open(&header, &shards, &cfg, Default::default()).unwrap();
    GenericHeteroTransformer::from_dense_checkpoint(
        &ck,
        &HashMap::new(),
        &host_plan(cfg.n_layers),
        crate::inference::engine::llm_engine::KvQuant::Off,
        None,
        false,
        false,
    )
    .unwrap()
}

/// The GGUF file at `path` loaded by the generic loader.
fn load_file(path: &Path) -> (gguf_file::Content, GenericHeteroTransformer) {
    let file = std::fs::File::open(path).unwrap();
    let mmap = Arc::new(unsafe { memmap2::Mmap::map(&file).unwrap() });
    let read = || {
        gguf_file::Content::read_mapped(&mut std::io::Cursor::new(&mmap[..]), mmap.clone()).unwrap()
    };
    let layers = read()
        .metadata
        .get("llama.block_count")
        .and_then(|v| v.to_u32().ok())
        .unwrap() as usize;
    let model =
        GenericHeteroTransformer::from_gguf(read(), &mmap[..], &HashMap::new(), &host_plan(layers))
            .unwrap();
    (read(), model)
}

/// The largest difference between `a` and `b`, as a share of the largest magnitude of `b`.
fn worst_share(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().map(|v| v.abs()).fold(0f32, f32::max);
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
        / scale
}

/// Converts the toy checkpoint `dir` with every tensor in F32 and returns the share by which
/// the file's logits differ from the checkpoint's.
fn converted_against_checkpoint(dir: &str) -> f32 {
    let folder = checkpoint(dir);
    let src = DenseSource::open(&folder).unwrap();
    assert!(src.reorders_rotary_rows(), "{dir}: the rows are reordered");
    let p = plan(&src, WIDE, "toy", &HashMap::new()).unwrap();
    assert!(p.tensors.iter().all(|(e, _)| e.dtype == GgmlDType::F32));
    let out = folder.join("toy.gguf");
    convert(
        &src,
        &p,
        &HashMap::new(),
        crate::inference::load::calibrated::Recipe {
            min_rows: 8,
            damping: 1.0,
        },
        &out,
        0,
        &|_, _, _| {},
    )
    .unwrap();
    let (content, mut from_file) = load_file(&out);
    let text = |k: &str| content.metadata.get(k).and_then(|v| v.to_string().ok());
    assert_eq!(
        text("tokenizer.chat_template").map(String::as_str),
        Some(TEMPLATE)
    );
    assert_eq!(text("general.name").map(String::as_str), Some("toy"));
    assert_eq!(
        text("general.architecture").map(String::as_str),
        Some("llama")
    );
    let ids = prompt(dir);
    let got = last_logits(&mut from_file, &ids);
    let want = last_logits(&mut load_checkpoint(&folder), &ids);
    let _ = std::fs::remove_dir_all(&folder);
    worst_share(&got, &want)
}

/// The reorder pairs the rows a rotation pairs, and its inverse undoes it.
#[test]
fn head_rows_pair_the_rows_a_rotation_pairs() {
    assert_eq!(head_rows(8, 8, true), [0, 4, 1, 5, 2, 6, 3, 7]);
    assert_eq!(head_rows(8, 8, false), [0, 2, 4, 6, 1, 3, 5, 7]);
    // A partial rotation moves its own rows only.
    assert_eq!(head_rows(8, 4, true), [0, 2, 1, 3, 4, 5, 6, 7]);
    let to = head_rows(16, 16, true);
    let back = head_rows(16, 16, false);
    let round: Vec<usize> = back.iter().map(|&r| to[r]).collect();
    assert_eq!(round, (0..16).collect::<Vec<_>>());
}

#[test]
fn an_f32_checkpoint_converts_to_a_file_of_the_same_logits() {
    let share = converted_against_checkpoint("f32");
    assert!(share <= 1e-4, "the file's logits differ by {share}");
}

/// A checkpoint stored in BF16 is widened to F32 on the way.
/// The checkpoint's own load computes from the BF16 weights, so agreement is to their precision.
#[test]
fn a_bf16_checkpoint_converts_to_a_file_of_the_same_logits() {
    let share = converted_against_checkpoint("bf16");
    assert!(share <= 1e-2, "the file's logits differ by {share}");
}
