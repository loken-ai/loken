//! The tiny encoder classifiers `scripts/encoder_vectors.py` wrote under `tests/vectors/bert`,
//! loaded as the server loads them and compared with the reference's logits and scores.
//!
//! The published classifier is compared the same way with the dump the reference script writes
//! of it.

use super::*;
use serde_json::Value as Json;

/// The largest gap allowed between a logit or a score and the reference's: the weights are held
/// in F32 on the host, as the reference runs them.
const TOLERANCE: f32 = 1e-4;

fn folder(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/vectors/bert")
        .join(name)
}

fn floats(v: &Json) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

/// The largest gap between `got` and `want`, which must be as long.
fn gap(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

/// The classifier in `dir` gives the reference's ids, logits and scores for each input of
/// `reference`, within `tolerance`.
fn matches_reference(dir: &Path, reference: &Json, tolerance: f32) {
    assert!(claims_checkpoint_dir(dir), "{} is claimed", dir.display());
    let c = Classifier::load(dir, false).unwrap();
    for input in reference["inputs"].as_array().unwrap() {
        let text = input["text"].as_str().unwrap();
        let encoding = c.tokenizer.encode(text, true).unwrap();
        let ids = encoding.get_ids().to_vec();
        let want: Vec<u32> = input["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(ids, want, "{text}: the ids");
        let rows = c
            .encoder
            .hidden_rows(&ids, Some(encoding.get_type_ids()))
            .unwrap();
        let logits = c.head.logits(&c.head.pool.pool(&rows).unwrap()).unwrap();
        let scores = c.head.activation.scores(&logits);
        let (l, s) = (
            gap(&logits, &floats(&input["logits"])),
            gap(&scores, &floats(&input["scores"])),
        );
        eprintln!(
            "{text}: logits {logits:?}, largest gap {l:e}, scores {scores:?}, largest gap {s:e}"
        );
        assert!(l <= tolerance, "{text}: logits {logits:?}");
        assert!(s <= tolerance, "{text}: scores {scores:?}");
    }
    for pair in reference["pairs"].as_array().into_iter().flatten() {
        let ints = |key: &str| -> Vec<u32> {
            pair[key]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .collect()
        };
        let (a, b) = (
            pair["pair"][0].as_str().unwrap(),
            pair["pair"][1].as_str().unwrap(),
        );
        let encoding = c.tokenizer.encode((a, b), true).unwrap();
        assert_eq!(encoding.get_ids(), ints("ids"), "{a} | {b}: the ids");
        assert_eq!(
            encoding.get_type_ids(),
            ints("segments"),
            "{a} | {b}: the segments"
        );
        let rows = c
            .encoder
            .hidden_rows(encoding.get_ids(), Some(encoding.get_type_ids()))
            .unwrap();
        let logits = c.head.logits(&c.head.pool.pool(&rows).unwrap()).unwrap();
        let l = gap(&logits, &floats(&pair["logits"]));
        eprintln!("{a} | {b}: logits {logits:?}, largest gap {l:e}");
        assert!(l <= tolerance, "{a} | {b}: logits {logits:?}");
    }
}

fn reference_of(dir: &Path) -> Json {
    serde_json::from_str(&std::fs::read_to_string(dir.join("reference.json")).unwrap()).unwrap()
}

/// A regression head and a 3-label head give the reference's logits and the scores vLLM answers.
#[test]
fn the_tiny_classifiers_match_the_reference() {
    for name in ["regression", "labels"] {
        let dir = folder(name);
        matches_reference(&dir, &reference_of(&dir), TOLERANCE);
    }
}

/// The head names the labels of the configuration, reads the first row, and scores as the
/// configuration's `problem_type` says.
#[test]
fn the_head_follows_the_configuration() {
    let labels = Classifier::load(&folder("labels"), false).unwrap().head;
    assert_eq!(labels.labels, ["low", "mid", "high"]);
    assert_eq!(labels.pool, Pool::First);
    assert_eq!(labels.activation, head::Activation::Classify);
    let regression = Classifier::load(&folder("regression"), false).unwrap().head;
    assert_eq!(regression.labels, ["LABEL_0"]);
    assert_eq!(regression.activation, head::Activation::Regression);
}

/// The layers are counted in the blocks the plan divides, the tables beside them.
#[test]
fn the_demand_counts_the_layers_and_the_tables() {
    let dir = folder("labels");
    let (demand, positions) = placement_demand(&dir, false).unwrap();
    assert_eq!(demand.layers, 2);
    assert_eq!(positions, 32);
    assert_eq!(demand.kv_bytes_per_layer, 0);
    // 2 layers of 64 wide, 128 in the feed-forward, everything in F32.
    let layer = 4 * (64 * 64 + 64) + 2 * (64 * 128) + 128 + 64 + 2 * 2 * 64;
    assert_eq!(demand.block_bytes, 2 * 4 * layer as u64);
    // The token, position and segment tables and the embedding norm.
    let tables = (64 + 32 + 2) * 64 + 2 * 64;
    assert_eq!(demand.head_bytes, 4 * tables as u64);
}

/// A directory without the encoder's tensors is not claimed.
#[test]
fn a_decoder_checkpoint_is_not_claimed() {
    let llama = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/vectors/hf/llama");
    assert!(!claims_checkpoint_dir(&llama));
}

/// The published classifier gives the logits and the scores of the reference's dump.
///
/// `scripts/hf_checkpoint_reference.py classify SNAPSHOT tests/references/classifin/scores.json`
/// writes the dump.
#[test]
#[cfg_attr(
    not(feature = "model-tests"),
    ignore = "needs the published checkpoint in the model store"
)]
fn the_published_classifier_matches_the_reference() {
    const REPO: &str = "models--OVHaiLLM--ClassiFin";
    let Some(snapshot) = crate::inference::load::hf_config::tests::speech_snapshot_of(REPO) else {
        eprintln!("the published checkpoint is not in the test store");
        return;
    };
    let reference: Json = serde_json::from_str(
        &std::fs::read_to_string(crate::test_reference("classifin", "scores.json")).unwrap(),
    )
    .unwrap();
    // The reference runs in F32 over 12 layers; the host sums in another order.
    matches_reference(&snapshot, &reference, 1e-3);
}
