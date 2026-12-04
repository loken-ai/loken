//! Matrices stored merged read as their 2 parts.
//!
//! The toy of `tests/vectors/qwen4exp` stores every projection apart.
//! These tests write it again with the 4 merged forms of a converter, as one file and as a set
//! of 2 parts, and compare the logits of both forms bit for bit.

use super::*;
use crate::inference::engine::llm_engine::KvQuant;
use crate::tensor::gguf_write::{write_gguf_with_metadata, GgufEntry};
use crate::tensor::quantized::gguf_file::Value;
use crate::tensor::quantized::gguf_source::SplitGguf;
use std::path::{Path, PathBuf};

/// The merged stems and the stems of their parts in storage order.
const MERGES: [(&str, [&str; 2]); 4] = [
    ("hc_attn_down_inject", ["hc_attn_down", "hc_attn_inject"]),
    ("hc_ffn_down_inject", ["hc_ffn_down", "hc_ffn_inject"]),
    ("attn_qkv_gate", ["attn_qkv", "attn_gate"]),
    ("ssm_beta_alpha", ["ssm_beta", "ssm_alpha"]),
];

/// The per-layer table the n-gram layer reads, which the second part of a set carries.
const TABLE: &str = "per_layer_token_embd.weight";

fn toy_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/vectors/qwen4exp/toy.gguf")
}

/// The file at `path` mapped, and its header backed by the mapping.
fn mapped(path: &Path) -> (Arc<memmap2::Mmap>, gguf_file::Content) {
    let file = std::fs::File::open(path).unwrap();
    let mmap = Arc::new(unsafe { memmap2::Mmap::map(&file) }.unwrap());
    let mut content =
        gguf_file::Content::read_mapped(&mut std::io::Cursor::new(&mmap[..]), mmap.clone())
            .unwrap();
    content.mmap_owner = Some(mmap.clone() as Arc<dyn std::any::Any + Send + Sync>);
    (mmap, content)
}

/// The metadata of the toy and its tensors, the 4 pairs of every block merged as a converter
/// merges them: the rows of the first part, then the rows of the second.
fn merged_toy() -> (Vec<(String, Value)>, Vec<GgufEntry>) {
    let (mmap, content) = mapped(&toy_path());
    let bytes = |name: &str| {
        let info = &content.tensor_infos[name];
        let start = (content.tensor_data_offset + info.offset) as usize;
        mmap[start..start + info.size_in_bytes()].to_vec()
    };
    let mut merged_away = std::collections::HashSet::new();
    let mut entries = Vec::new();
    let layers = content.metadata["qwen4exp.block_count"].to_u32().unwrap();
    for il in 0..layers {
        for (merged, [a, b]) in MERGES {
            let (a, b) = (
                format!("blk.{il}.{a}.weight"),
                format!("blk.{il}.{b}.weight"),
            );
            let (Some(ia), Some(ib)) = (content.tensor_infos.get(&a), content.tensor_infos.get(&b))
            else {
                continue;
            };
            let (da, db) = (ia.shape.dims(), ib.shape.dims());
            assert_eq!(da[1], db[1], "{a} and {b} read the same input");
            entries.push(GgufEntry {
                name: format!("blk.{il}.{merged}.weight"),
                dims: vec![da[0] + db[0], da[1]],
                dtype: ia.ggml_dtype,
                data: [bytes(&a), bytes(&b)].concat(),
            });
            merged_away.extend([a, b]);
        }
    }
    let mut names: Vec<&String> = content.tensor_infos.keys().collect();
    names.sort();
    for name in names.into_iter().filter(|n| !merged_away.contains(*n)) {
        let info = &content.tensor_infos[name];
        entries.push(GgufEntry {
            name: name.clone(),
            dims: info.shape.dims().to_vec(),
            dtype: info.ggml_dtype,
            data: bytes(name),
        });
    }
    assert_eq!(
        entries.len() + merged_away.len() / 2,
        content.tensor_infos.len(),
        "every merged matrix replaces 2 stored ones"
    );
    assert!(!merged_away.is_empty());
    let mut metadata: Vec<(String, Value)> = content
        .metadata
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    metadata.sort_by(|a, b| a.0.cmp(&b.0));
    (metadata, entries)
}

/// The layers of the toy.
fn toy_layers(content: &gguf_file::Content) -> usize {
    model_layer_count(content, "qwen4exp").unwrap()
}

/// The toy file at `path` loaded on the host.
fn load_file(path: &Path) -> GenericHeteroTransformer {
    let (mmap, content) = mapped(path);
    let layers = toy_layers(&content);
    GenericHeteroTransformer::from_gguf_with_kv_quant(
        content,
        &mmap[..],
        &HashMap::new(),
        &HeteroPlan::forced_gpu(layers, 0, 0),
        KvQuant::Off,
        None,
    )
    .unwrap()
}

/// A prompt past the indexer's budget, its ids spread over the vocabulary.
fn prompt(vocab: usize) -> Vec<u32> {
    (0..40).map(|i| ((i * 37 + 11) % vocab) as u32).collect()
}

/// The logits of every position of `tokens`, as bits.
fn logits(model: &mut GenericHeteroTransformer, tokens: &[u32]) -> Vec<u32> {
    let input = Tensor::from_vec(tokens.to_vec(), (1, tokens.len()), &Device::Cpu).unwrap();
    model
        .forward_all(&input, 0)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

/// The first position and value where 2 runs of logits differ.
fn first_difference(a: &[u32], b: &[u32]) -> Option<(usize, f32, f32)> {
    a.iter()
        .zip(b)
        .position(|(x, y)| x != y)
        .map(|i| (i, f32::from_bits(a[i]), f32::from_bits(b[i])))
}

/// The toy stores no draft block: it runs every block it stores.
#[test]
fn the_toy_runs_every_block_it_stores() {
    let (_, content) = mapped(&toy_path());
    let stored = content.metadata["qwen4exp.block_count"].to_u32().unwrap() as usize;
    assert_eq!(toy_layers(&content), stored);
}

/// A file that stores the 4 pairs merged gives the logits of the file that stores them apart.
#[test]
fn a_file_with_merged_matrices_gives_the_logits_of_the_separate_form() {
    let dir = crate::test_dir("qwen4exp-merged-file");
    let path = dir.join("toy-merged.gguf");
    let (metadata, entries) = merged_toy();
    write_gguf_with_metadata(&path, &metadata, &entries).unwrap();

    let (_, header) = mapped(&path);
    for (merged, _) in MERGES {
        assert!(
            header
                .tensor_infos
                .contains_key(&format!("blk.0.{merged}.weight"))
                || header
                    .tensor_infos
                    .contains_key(&format!("blk.3.{merged}.weight")),
            "the file stores {merged}"
        );
    }

    let vocab = super::wide_tests::toy_vocab();
    let tokens = prompt(vocab);
    let want = logits(&mut load_file(&toy_path()), &tokens);
    let got = logits(&mut load_file(&path), &tokens);
    assert_eq!(got.len(), want.len());
    assert_eq!(first_difference(&got, &want), None, "logits differ");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A set of 2 parts that stores the 4 pairs merged gives the logits of the file that stores them
/// apart. The second part carries the per-layer table alone.
#[test]
fn a_set_with_merged_matrices_gives_the_logits_of_the_separate_form() {
    let dir = crate::test_dir("qwen4exp-merged-set");
    let (one, two) = (
        dir.join("toy-00001-of-00002.gguf"),
        dir.join("toy-00002-of-00002.gguf"),
    );
    let (mut metadata, entries) = merged_toy();
    metadata.push(("split.count".to_string(), Value::U16(2)));
    metadata.push(("split.no".to_string(), Value::U16(0)));
    let (table, rest): (Vec<GgufEntry>, Vec<GgufEntry>) =
        entries.into_iter().partition(|e| e.name == TABLE);
    write_gguf_with_metadata(&one, &metadata, &rest).unwrap();
    let second = vec![
        ("split.count".to_string(), Value::U16(2)),
        ("split.no".to_string(), Value::U16(1)),
    ];
    write_gguf_with_metadata(&two, &second, &table).unwrap();

    let mut set = SplitGguf::open(&one).unwrap();
    merged::list_merged_matrices_of_set(&mut set).unwrap();
    let header = set.merged_content();
    assert!(header.tensor_infos.contains_key("blk.0.attn_qkv.weight"));
    assert!(!header
        .tensor_infos
        .contains_key("blk.0.attn_qkv_gate.weight"));
    let layers = toy_layers(&header);
    let mut model = GenericHeteroTransformer::from_split_gguf(
        &set,
        &HashMap::new(),
        &HeteroPlan::forced_gpu(layers, 0, 0),
        KvQuant::Off,
        None,
        false,
        false,
    )
    .unwrap();

    let vocab = super::wide_tests::toy_vocab();
    let tokens = prompt(vocab);
    let want = logits(&mut load_file(&toy_path()), &tokens);
    let got = logits(&mut model, &tokens);
    assert_eq!(got.len(), want.len());
    assert_eq!(first_difference(&got, &want), None, "logits differ");
    drop(model);
    drop(set);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The parts of a merged matrix take the rows the metadata gives them, and those rows must
/// cover the matrix.
#[test]
fn a_merged_matrix_whose_rows_disagree_with_the_metadata_is_refused() {
    let dir = crate::test_dir("qwen4exp-merged-refused");
    let path = dir.join("toy-merged.gguf");
    let (metadata, entries) = merged_toy();
    write_gguf_with_metadata(&path, &metadata, &entries).unwrap();
    let (_, header) = mapped(&path);

    // The parts take the rows the metadata gives, at offsets that follow each other.
    let parts = merged::merged_row_parts(&header, "qwen4exp").unwrap();
    let qkv_gate = parts
        .iter()
        .find(|(name, _)| name == "blk.0.attn_qkv_gate.weight")
        .expect("block 0 stores its delta-rule input merged");
    let (_, toy) = mapped(&toy_path());
    for (name, rows) in &qkv_gate.1 {
        assert_eq!(*rows, toy.tensor_infos[name].shape.dims()[0], "{name}");
    }
    let mut listed = header;
    merged::list_merged_matrices(&mut listed).unwrap();
    let (qkv, gate) = (
        &listed.tensor_infos["blk.0.attn_qkv.weight"],
        &listed.tensor_infos["blk.0.attn_gate.weight"],
    );
    assert_eq!(gate.offset, qkv.offset + qkv.size_in_bytes() as u64);
    assert!(!listed
        .tensor_infos
        .contains_key("blk.0.attn_qkv_gate.weight"));
    assert_eq!(
        mixer::layer_mixer_kind(&listed, 0),
        mixer::MixerKind::DeltaNet
    );

    // A value head more than the file holds gives rows the matrix does not have.
    let (_, mut wrong) = mapped(&path);
    let heads = wrong.metadata["qwen4exp.ssm.time_step_rank"]
        .to_u32()
        .unwrap();
    wrong.metadata.insert(
        "qwen4exp.ssm.time_step_rank".to_string(),
        Value::U32(heads + 1),
    );
    let e = merged::list_merged_matrices(&mut wrong)
        .unwrap_err()
        .to_string();
    assert!(e.contains("ssm_beta_alpha"), "{e}");

    // A rank the file does not have is refused the same way.
    let (_, mut wrong) = mapped(&path);
    let rank = wrong.metadata["qwen4exp.hyper_connection.low_rank"]
        .to_u32()
        .unwrap();
    wrong.metadata.insert(
        "qwen4exp.hyper_connection.low_rank".to_string(),
        Value::U32(rank - 1),
    );
    let e = merged::list_merged_matrices(&mut wrong)
        .unwrap_err()
        .to_string();
    assert!(e.contains("down_inject"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A block that stores a pair both merged and apart is refused.
#[test]
fn a_block_with_both_forms_is_refused() {
    let dir = crate::test_dir("qwen4exp-merged-both");
    let path = dir.join("toy-both.gguf");
    let (metadata, mut entries) = merged_toy();
    let (_, toy) = mapped(&toy_path());
    let info = &toy.tensor_infos["blk.0.ssm_beta.weight"];
    entries.push(GgufEntry {
        name: "blk.0.ssm_beta.weight".to_string(),
        dims: info.shape.dims().to_vec(),
        dtype: info.ggml_dtype,
        data: vec![0u8; info.size_in_bytes()],
    });
    write_gguf_with_metadata(&path, &metadata, &entries).unwrap();
    let (_, mut header) = mapped(&path);
    let e = merged::list_merged_matrices(&mut header)
        .unwrap_err()
        .to_string();
    assert!(e.contains("both stored"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}
