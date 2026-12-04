//! The generic route on the Qwen4 UD-IQ1_M set against the reference engine's dump.
//!
//! Ignored by default: it needs the set in the Hugging Face tree and maps 22 GB.
//! Run with
//!   cargo test --release --no-default-features --features cpu --lib -- --ignored qwen4_real --nocapture --test-threads=1
//!
//! The prompt is `LICENSE-APACHE` then `calibration_text.txt`, past the context the indexer
//! reads whole, so its selection runs.
//! The dump `tests/vectors/qwen4exp/qwen4-reference.json` holds 2 runs of the reference engine:
//! log-probabilities at several prompt positions and the greedy continuation.
//! The runs differ only in the micro-batch of the prefill.
//! Their difference is the reference's own spread, the scale every check is held to.
//! The model runs on the host.

use super::wide_sparse_real_tests::{argmax, ids_of, resident_mb, row};
use super::*;
use crate::inference::engine::llm_engine::KvQuant;
use crate::tensor::quantized::gguf_source::SplitGguf;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The repository of the Hugging Face tree the test reads.
const REPO: &str = "models--unsloth--Qwen4-35B-A3B-GGUF";

/// The suffix of the set's first part.
const FIRST_PART: &str = "UD-IQ1_M-00001-of-00002.gguf";

/// How much farther the route's hidden states are from the reference's than the reference's
/// are from its twin run.
///
/// Measured by `qwen4_real_stage_trace`: the mean over layers 4 to 38 of the relative L2
/// distance of the mixer ahead of the token mixer, the route's against the reference's own.
/// The log-probabilities may differ in the same proportion and no more.
const DRIFT_RATIO: f32 = 1.81;

/// The reference engine's dump.
#[derive(serde::Deserialize)]
struct Reference {
    /// The prompt's token count.
    prompt_tokens: usize,
    /// The FNV-1a hash of the prompt's token ids, each as 4 little-endian bytes.
    prompt_fnv: u64,
    /// Per compared prompt position, the best tokens of both runs.
    positions: Vec<Position>,
    /// The greedy tokens after the prompt.
    greedy: Vec<u32>,
    /// The twin run's greedy tokens.
    greedy_twin: Vec<u32>,
}

#[derive(serde::Deserialize)]
struct Position {
    pos: usize,
    /// The best tokens and their log-probabilities.
    top: Vec<(u32, f32)>,
    /// The same of the twin run.
    twin: Vec<(u32, f32)>,
}

/// The distance of `other` from the reference at `p`: the mean absolute log-probability
/// difference over the tokens both runs list, weighted by the reference's probability.
fn weighted_distance(p: &Position, other: impl Fn(u32) -> f32) -> f32 {
    let (mut sum, mut weight) = (0f32, 0f32);
    for &(id, lp) in p
        .top
        .iter()
        .filter(|(id, _)| p.twin.iter().any(|t| t.0 == *id))
    {
        sum += lp.exp() * (other(id) - lp).abs();
        weight += lp.exp();
    }
    sum / weight
}

/// The largest weighted distance of the twin run from the reference, over the positions.
fn spread(r: &Reference) -> f32 {
    r.positions
        .iter()
        .map(|p| {
            weighted_distance(p, |id| {
                p.twin.iter().find(|t| t.0 == id).expect("a listed token").1
            })
        })
        .fold(0f32, f32::max)
}

/// How many leading tokens `a` and `b` share.
fn shared_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

fn reference() -> Reference {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/vectors/qwen4exp/qwen4-reference.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).expect("the dump parses")
}

/// The text of the prompt.
fn prompt() -> String {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let read = |p: &str| std::fs::read_to_string(root.join(p)).expect("the prompt file reads");
    read("LICENSE-APACHE") + &read("src/inference/generic_transformer/calibration_text.txt")
}

fn fnv(ids: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in ids.iter().flat_map(|id| id.to_le_bytes()) {
        h ^= b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// The set's first part in the first tree of the test configuration that holds it, with part 2
/// whole beside it when `whole`. `None` when no tree does.
fn first_part(whole: bool) -> Option<PathBuf> {
    let mut found = Vec::new();
    for tree in crate::config::Config::load_test().get_hf_models_dirs() {
        let Some(snapshots) = [tree.join("hub"), tree]
            .into_iter()
            .map(|t| t.join(REPO).join("snapshots"))
            .find(|p| p.is_dir())
        else {
            continue;
        };
        let files = std::fs::read_dir(&snapshots)
            .into_iter()
            .flatten()
            .flatten()
            .flat_map(|snap| {
                std::fs::read_dir(snap.path())
                    .into_iter()
                    .flatten()
                    .flatten()
            })
            .flat_map(|dir| {
                std::fs::read_dir(dir.path())
                    .into_iter()
                    .flatten()
                    .flatten()
            });
        for f in files {
            let name = f.file_name().to_string_lossy().into_owned();
            let second = f
                .path()
                .with_file_name(name.replace("00001-of", "00002-of"));
            if name.ends_with(FIRST_PART) && (!whole || second.is_file()) {
                found.push(f.path());
            }
        }
        if !found.is_empty() {
            break;
        }
    }
    found.sort();
    found.into_iter().next()
}

fn log_softmax(r: &[f32]) -> Vec<f32> {
    let max = r.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = r.iter().map(|&x| ((x - max) as f64).exp()).sum();
    let lse = max + sum.ln() as f32;
    r.iter().map(|&x| x - lse).collect()
}

/// What one placement gave against the reference.
struct Outcome {
    /// Per compared position: the position, the top-1 of both, the largest log-probability
    /// distance over the reference's listed tokens, the weighted distance.
    rows: Vec<(usize, u32, u32, f32, f32)>,
    greedy: Vec<u32>,
}

/// The prompt through `model` in chunks that end at the compared positions, then the greedy
/// steps.
fn run(label: &str, model: &mut GenericHeteroTransformer, ids: &[u32], r: &Reference) -> Outcome {
    let tensor = |t: &[u32]| Tensor::from_vec(t.to_vec(), (1, t.len()), &Device::Cpu).unwrap();
    let mut ends: Vec<usize> = r.positions.iter().map(|p| p.pos).collect();
    ends.push(ids.len() - 1);
    ends.sort_unstable();
    ends.dedup();
    let mut rows = Vec::new();
    let mut last = Vec::new();
    let mut start = 0;
    let t = Instant::now();
    for &end in &ends {
        last = row(&model.forward(&tensor(&ids[start..=end]), start).unwrap());
        start = end + 1;
        if let Some(p) = r.positions.iter().find(|p| p.pos == end) {
            let lp = log_softmax(&last);
            for &(id, ref_lp) in &p.top {
                println!(
                    "{label}: pos {end} id {id} logprob {:.4} reference {ref_lp:.4}",
                    lp[id as usize]
                );
            }
            let max = p
                .top
                .iter()
                .map(|&(id, ref_lp)| (lp[id as usize] - ref_lp).abs())
                .fold(0f32, f32::max);
            let weighted = weighted_distance(p, |id| lp[id as usize]);
            rows.push((end, argmax(&last), p.top[0].0, max, weighted));
        }
    }
    let prefill = t.elapsed().as_secs_f64();
    println!(
        "{label}: prefill of {} tokens in {prefill:.1}s, {:.1} tok/s, resident {} MB",
        ids.len(),
        ids.len() as f64 / prefill,
        resident_mb()
    );
    let mut greedy = Vec::new();
    let t = Instant::now();
    for i in 0..r.greedy.len() {
        let id = argmax(&last);
        greedy.push(id);
        last = row(&model.forward(&tensor(&[id]), ids.len() + i).unwrap());
    }
    let decode = t.elapsed().as_secs_f64();
    println!(
        "{label}: decode of {} tokens in {decode:.1}s, {:.2} tok/s",
        greedy.len(),
        greedy.len() as f64 / decode
    );
    for (pos, ours, theirs, max, weighted) in &rows {
        println!(
            "{label}: pos {pos} top-1 {ours} reference {theirs} max |dlogprob| {max:.4} weighted {weighted:.4}"
        );
    }
    println!("{label}: greedy    {greedy:?}");
    println!("{label}: reference {:?}", r.greedy);
    println!("{label}: twin      {:?}", r.greedy_twin);
    Outcome { rows, greedy }
}

/// The route against the reference, each check held to the reference's own spread:
///
/// - The top-1 token at every compared position.
/// - The weighted distance at every position within [`DRIFT_RATIO`] times the twin run's largest.
/// - The greedy tokens shared with either run for at least as long as the 2 runs share theirs.
fn check(label: &str, o: &Outcome, r: &Reference) {
    let tolerance = DRIFT_RATIO * spread(r);
    println!(
        "{label}: reference spread {:.4}, tolerance {tolerance:.4}",
        spread(r)
    );
    for (pos, ours, theirs, _, weighted) in &o.rows {
        assert_eq!(ours, theirs, "{label}: top-1 at position {pos}");
        assert!(
            *weighted <= tolerance,
            "{label}: weighted distance {weighted} at position {pos}, tolerance {tolerance}"
        );
    }
    let runs = shared_prefix(&r.greedy, &r.greedy_twin);
    let ours = shared_prefix(&o.greedy, &r.greedy).max(shared_prefix(&o.greedy, &r.greedy_twin));
    println!("{label}: greedy shared with the reference {ours}, between its 2 runs {runs}");
    assert!(ours >= runs, "{label}: greedy tokens");
}

fn load(
    split: &SplitGguf,
    cards: &HashMap<usize, Device>,
    plan: &HeteroPlan,
    ctx: usize,
) -> GenericHeteroTransformer {
    let t = Instant::now();
    let m = GenericHeteroTransformer::from_split_gguf(
        split,
        cards,
        plan,
        KvQuant::Off,
        Some(ctx),
        false,
        false,
    )
    .expect("the model loads");
    println!(
        "loaded in {:.1}s, resident {} MB",
        t.elapsed().as_secs_f32(),
        resident_mb()
    );
    m
}

/// The prompt's tokens from the first part's tokenizer equal the reference engine's.
#[test]
#[cfg_attr(
    not(feature = "model-tests"),
    ignore = "needs the first part of the Qwen4 UD-IQ1_M set in the Hugging Face tree"
)]
fn qwen4_real_prompt_tokens() {
    let Some(path) = first_part(false) else {
        eprintln!("the first part is not in the tree");
        return;
    };
    let r = reference();
    let mut f = std::fs::File::open(&path).expect("the first part opens");
    let content = gguf_file::Content::read(&mut f).expect("the header reads");
    let ids = ids_of(&content, &prompt());
    println!("prompt tokens: {}, first {:?}", ids.len(), &ids[..10]);
    assert_eq!(
        (ids.len(), fnv(&ids)),
        (r.prompt_tokens, r.prompt_fnv),
        "prompt tokens"
    );
}

/// The host model against the dump, by the checks of [`check`].
#[test]
#[cfg_attr(
    not(feature = "model-tests"),
    ignore = "needs the Qwen4 UD-IQ1_M set in the Hugging Face tree"
)]
fn qwen4_real_host_against_reference() {
    let Some(path) = first_part(true) else {
        eprintln!("the set is not in the tree");
        return;
    };
    let r = reference();
    let mut split = SplitGguf::open(&path).expect("the set opens");
    // A served load lists the merged matrices as their parts the same way.
    super::merged::list_merged_matrices_of_set(&mut split).expect("the merged matrices list");
    let content = split.merged_content();
    let ids = ids_of(&content, &prompt());
    assert_eq!(
        (ids.len(), fnv(&ids)),
        (r.prompt_tokens, r.prompt_fnv),
        "prompt tokens"
    );
    let arch = content.metadata["general.architecture"]
        .to_string()
        .unwrap()
        .clone();
    let layers = model_layer_count(&content, &arch).expect("a block count");
    let plan = HeteroPlan::calculate_with_kv(layers, 1 << 20, &[], &[], 1.0, 0);
    let mut model = load(
        &split,
        &HashMap::new(),
        &plan,
        ids.len() + r.greedy.len() + 1,
    );
    let o = run("host", &mut model, &ids, &r);
    check("host", &o, &r);
}

/// The last row of each traced stage of every wide layer on the first 16 tokens of the prompt,
/// printed as `TRACE <index> <stage> <values>` for a comparison with the reference engine's
/// tensors.
#[test]
#[cfg_attr(
    not(feature = "model-tests"),
    ignore = "needs the Qwen4 UD-IQ1_M set in the Hugging Face tree"
)]
fn qwen4_real_stage_trace() {
    let Some(path) = first_part(true) else {
        eprintln!("the set is not in the tree");
        return;
    };
    let mut split = SplitGguf::open(&path).expect("the set opens");
    super::merged::list_merged_matrices_of_set(&mut split).expect("the merged matrices list");
    let content = split.merged_content();
    let ids = ids_of(&content, &prompt());
    let ids = &ids[..16];
    let arch = content.metadata["general.architecture"]
        .to_string()
        .unwrap()
        .clone();
    let layers = model_layer_count(&content, &arch).expect("a block count");
    let plan = HeteroPlan::calculate_with_kv(layers, 1 << 20, &[], &[], 1.0, 0);
    let mut model = load(&split, &HashMap::new(), &plan, ids.len() + 1);
    let input = Tensor::from_vec(ids.to_vec(), (1, ids.len()), &Device::Cpu).unwrap();
    super::stage_trace(false);
    let logits = row(&model.forward(&input, 0).unwrap());
    let stages = super::stage_trace(true);
    for (i, (name, v)) in stages.iter().enumerate() {
        let width = v.len() / ids.len();
        let last: Vec<String> = v[v.len() - width..]
            .iter()
            .map(|x| format!("{x:.6e}"))
            .collect();
        println!("TRACE {i} {name} {}", last.join(" "));
    }
    let lp = log_softmax(&logits);
    let mut top: Vec<(usize, f32)> = lp.iter().copied().enumerate().collect();
    top.sort_by(|a, b| b.1.total_cmp(&a.1));
    println!("TRACE logits top {:?}", &top[..8]);
}
