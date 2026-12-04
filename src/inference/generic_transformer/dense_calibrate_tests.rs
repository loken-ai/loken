//! A calibration record of a safetensors checkpoint holds what its projections saw, and a
//! conversion fitted to it loses less on those rows than one that is not.
//!
//! The dense checkpoint is the seeded toy of `tests/vectors/dense_llama/f32`.
//! The mixture is the toy of `tests/vectors/hf/mixtral`: 4 experts, 2 routed per token.
//! Both run on the host over seeded token prompts.

use super::dense_calibrate::{load_on_host, record};
use super::dense_convert::{plan, DenseSource};
use crate::inference::load::block_scaled_convert::{
    convert, ConvertPlan, ConvertSource, Formats, Produce,
};
use crate::inference::load::calibrated::{Recipe, Records};
use crate::inference::load::calibration::{self, Calibration};
use crate::tensor::gguf_write::PlannedEntry;
use crate::tensor::quantized::{gguf_file, GgmlDType};
use crate::tensor::Device;
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

const RECIPE: Recipe = Recipe {
    min_rows: 8,
    damping: 1.0,
};

/// The toy checkpoint `rel` under `tests/vectors` in a folder of its own, with a tokenizer.
fn checkpoint(rel: &str, tag: &str) -> PathBuf {
    let src = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/vectors")
        .join(rel);
    let out = crate::test_dir(&format!("loken-dense-calibrate-{tag}"));
    for file in ["config.json", "model.safetensors"] {
        std::fs::copy(src.join(file), out.join(file)).unwrap();
    }
    std::fs::write(out.join("tokenizer.json"), "{}").unwrap();
    out
}

/// `count` prompts of `len` tokens below `vocab`, the same every run.
fn prompts(vocab: u32, count: usize, len: usize) -> Vec<Vec<u32>> {
    let mut x = 0x9e37_79b9u32;
    (0..count)
        .map(|_| {
            (0..len)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    x % vocab
                })
                .collect()
        })
        .collect()
}

/// The record of the checkpoint in `folder` over `prompts`, at most `rows` rows per record.
fn recorded(folder: &Path, prompts: &[Vec<u32>], rows: usize) -> (DenseSource, Calibration) {
    let src = DenseSource::open(folder).unwrap();
    let longest = prompts.iter().map(Vec::len).max().unwrap();
    let mut model = load_on_host(&src, folder, longest).unwrap();
    let rec = record(&mut model, prompts, rows, &|_, _| {}).unwrap();
    (src, rec)
}

/// The record written to a file in `folder` and read back as a conversion reads it.
fn written(folder: &Path, rec: &Calibration) -> Records {
    let path = folder.join("record.gguf");
    rec.write(&path, "a test").unwrap();
    calibration::read(&path).unwrap()
}

/// The values of the tensor `name` of the GGUF file at `path`, decoded to F32.
fn file_values(path: &Path, name: &str) -> Vec<f32> {
    let g = gguf_file::open_mapped(path).unwrap();
    g.tensor(name, &Device::Cpu)
        .unwrap()
        .dequantize(&Device::Cpu)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
}

/// The squared error `got` makes against `want`, both `[.., cols]` row-major, on the input rows
/// `xs`, `[n, cols]`.
fn weighted_error(want: &[f32], got: &[f32], xs: &[f32], cols: usize) -> f64 {
    let mut sum = 0f64;
    for x in xs.chunks_exact(cols) {
        for (w, q) in want.chunks_exact(cols).zip(got.chunks_exact(cols)) {
            let d: f64 = x
                .iter()
                .zip(w.iter().zip(q))
                .map(|(x, (w, q))| *x as f64 * (*w as f64 - *q as f64))
                .sum();
            sum += d * d;
        }
    }
    sum
}

/// Writes the file of `plan` at `out` from `src` with `records`, and returns its digest.
fn converted(src: &DenseSource, plan: &ConvertPlan, records: &Records, out: &Path) -> String {
    convert(src, plan, records, RECIPE, out, 0, &|_, _, _| {}).unwrap()
}

/// Every layer of the dense toy records the input of its attention, of its attention's output,
/// of its feed-forward and of its down projection, once per token.
#[test]
fn a_dense_record_holds_each_input_of_each_layer() {
    let folder = checkpoint("dense_llama/f32", "dense");
    let (count, len, kept) = (3, 12, 20);
    let (_, rec) = recorded(&folder, &prompts(50, count, len), kept);
    let _ = std::fs::remove_dir_all(&folder);
    let mut want = BTreeSet::new();
    for layer in 0..2 {
        for (tensor, cols) in [
            ("attn_q", 32),
            ("attn_output", 32),
            ("ffn_up", 32),
            ("ffn_down", 64),
        ] {
            let name = format!("blk.{layer}.{tensor}");
            let seen = &rec.seen[&name];
            assert_eq!(seen.cols, cols, "{name}");
            assert_eq!(seen.count, count * len, "{name}: rows seen");
            assert_eq!(seen.kept(), kept, "{name}: rows kept");
            want.insert(name);
        }
    }
    let got: BTreeSet<String> = rec.seen.keys().cloned().collect();
    assert_eq!(got, want);
}

/// Every layer of the toy mixture records the input of its experts once per token, and each of
/// the 2 experts a token is routed to records the token's row and its down row.
#[test]
fn a_mixture_record_holds_each_expert_its_rows() {
    let folder = checkpoint("hf/mixtral", "mixture");
    let (count, len) = (4, 16);
    let tokens = count * len;
    let (_, rec) = recorded(&folder, &prompts(128, count, len), usize::MAX);
    let _ = std::fs::remove_dir_all(&folder);
    let mut want = BTreeSet::new();
    for layer in 0..2 {
        for tensor in ["attn_q", "attn_output"] {
            let name = format!("blk.{layer}.{tensor}");
            assert_eq!(rec.seen[&name].count, tokens, "{name}");
            want.insert(name);
        }
        let input = format!("blk.{layer}.ffn_inp");
        assert_eq!(rec.seen[&input].count, tokens, "{input}");
        assert_eq!(rec.seen[&input].kept(), tokens, "{input}");
        want.insert(input);
        let pooled = format!("blk.{layer}.ffn_down_exps");
        assert_eq!(rec.seen[&pooled].count, 2 * tokens, "{pooled}");
        assert_eq!(rec.seen[&pooled].kept(), 0, "{pooled} keeps no rows");
        want.insert(pooled);
        let (mut routed, mut down) = (0, 0);
        for e in 0..4 {
            let own = format!("blk.{layer}.ffn_gate_up_exps.{e}");
            let taken = format!("blk.{layer}.ffn_down_exps.{e}");
            if let Some(seen) = rec.seen.get(&own) {
                assert_eq!(seen.cols, 32, "{own}");
                assert_eq!(seen.kept(), seen.count, "{own} keeps every row");
                assert_eq!(rec.seen[&taken].count, seen.count, "{taken}");
                routed += seen.count;
                down += rec.seen[&taken].count;
                want.insert(own);
                want.insert(taken);
            }
        }
        assert_eq!(routed, 2 * tokens, "layer {layer}: routed rows");
        assert_eq!(down, 2 * tokens, "layer {layer}: down rows");
    }
    let got: BTreeSet<String> = rec.seen.keys().cloned().collect();
    assert_eq!(got, want);
}

/// Experts converted to Q4_0 with the record lose less on the rows each expert saw than
/// experts converted without it.
/// A format that takes no importance writes the same bytes with the record as without.
#[test]
fn a_record_fits_the_experts_to_the_rows_they_saw() {
    let folder = checkpoint("hf/mixtral", "fit");
    let (_, rec) = recorded(&folder, &prompts(128, 4, 16), usize::MAX);
    let records = written(&folder, &rec);
    let src = DenseSource::open(&folder).unwrap();
    let formats = |dtype| Formats {
        gate_up: dtype,
        down: dtype,
        always_read: GgmlDType::F32,
    };

    let fitted = plan(&src, formats(GgmlDType::Q4_0), "toy", &records).unwrap();
    let plain = plan(&src, formats(GgmlDType::Q4_0), "toy", &HashMap::new()).unwrap();
    let experts = |p: &ConvertPlan| {
        p.tensors
            .iter()
            .filter(|(_, p)| matches!(p, Produce::Experts { .. }))
            .count()
    };
    assert_eq!(
        experts(&fitted),
        2 * 3,
        "every stack is fitted expert by expert"
    );
    assert_eq!(experts(&plain), 0);
    let (fitted_path, plain_path) = (folder.join("fitted.gguf"), folder.join("plain.gguf"));
    converted(&src, &fitted, &records, &fitted_path);
    converted(&src, &plain, &HashMap::new(), &plain_path);

    let (mut with, mut without) = (0f64, 0f64);
    for layer in 0..2 {
        for stack in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"] {
            let name = format!("blk.{layer}.{stack}.weight");
            let want = src.values(&name).unwrap();
            let got = file_values(&fitted_path, &name);
            let base = file_values(&plain_path, &name);
            let one = want.len() / 4;
            for e in 0..4 {
                let seen = match stack {
                    "ffn_down_exps" => format!("blk.{layer}.ffn_down_exps.{e}"),
                    _ => format!("blk.{layer}.ffn_gate_up_exps.{e}"),
                };
                let Some((importance, xs, _)) = records.get(&seen) else {
                    continue;
                };
                let cols = importance.len();
                let at = e * one..(e + 1) * one;
                with += weighted_error(&want[at.clone()], &got[at.clone()], xs, cols);
                without += weighted_error(&want[at.clone()], &base[at], xs, cols);
            }
        }
    }
    assert!(
        with < without,
        "fitted error {with} against {without} without the record"
    );

    let same_with = plan(&src, formats(GgmlDType::Q8_0), "toy", &records).unwrap();
    let same_without = plan(&src, formats(GgmlDType::Q8_0), "toy", &HashMap::new()).unwrap();
    let a = converted(&src, &same_with, &records, &folder.join("q8-with.gguf"));
    let b = converted(
        &src,
        &same_without,
        &HashMap::new(),
        &folder.join("q8-without.gguf"),
    );
    let _ = std::fs::remove_dir_all(&folder);
    assert_eq!(a, b, "Q8_0 takes no importance");
}

/// A matrix quantised to Q4_0 with the record of its input loses less on the rows it saw than
/// one quantised without it.
#[test]
fn a_record_fits_a_projection_to_the_rows_it_saw() {
    let folder = checkpoint("dense_llama/f32", "projection");
    let (_, rec) = recorded(&folder, &prompts(50, 4, 16), usize::MAX);
    let records = written(&folder, &rec);
    let src = DenseSource::open(&folder).unwrap();
    let name = "blk.0.attn_output.weight".to_string();
    let record = "blk.0.attn_output".to_string();
    let dims = vec![32, 32];
    let entry = || PlannedEntry {
        name: name.clone(),
        dims: dims.clone(),
        dtype: GgmlDType::Q4_0,
        byte_len: crate::inference::load::block_scaled_convert::bytes_per(GgmlDType::Q4_0, 32 * 32),
    };
    let one = |produce: Produce| ConvertPlan {
        metadata: vec![(
            "general.architecture".to_string(),
            gguf_file::Value::String("llama".into()),
        )],
        tensors: vec![(entry(), produce)],
    };
    let fitted = one(Produce::Calibrated {
        stored: name.clone(),
        record: record.clone(),
    });
    let plain = one(Produce::Dense(name.clone()));
    let (fitted_path, plain_path) = (folder.join("fitted.gguf"), folder.join("plain.gguf"));
    converted(&src, &fitted, &records, &fitted_path);
    converted(&src, &plain, &records, &plain_path);
    let want = src.values(&name).unwrap();
    let xs = &records[&record].1;
    let with = weighted_error(&want, &file_values(&fitted_path, &name), xs, 32);
    let without = weighted_error(&want, &file_values(&plain_path, &name), xs, 32);
    let _ = std::fs::remove_dir_all(&folder);
    assert!(
        with < without,
        "fitted error {with} against {without} without the record"
    );
}
