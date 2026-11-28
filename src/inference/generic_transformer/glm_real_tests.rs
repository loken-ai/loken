//! The released GLM-5.3 checkpoint against the reference library run in float32 on the CPU.
//!
//! `scripts/glm_reference.py` writes `tests/vectors/glm/reference.safetensors` from the same
//! shards: the prompt's ids, the outputs of some layers over the prompt, the greedy ids after
//! the prompt and the logits of each step.
//!
//! A value may differ from the reference's by the f32 rounding of the widest sum the model
//! takes: that sum's terms times the f32 epsilon times the largest value compared.
//! Two logits closer than twice that bound may swap, and their greedy id is not compared.
//!
//! The checkpoint is looked for under every HuggingFace directory of the test configuration.
//! The model is read on the host: its fp8 weights stay in the shards' mapping, and the experts
//! a token routes to are read from the disk when the page cache does not hold them.
//!
//! The draft head is the checkpoint's next-token layer: after the prompt, its guesses are
//! counted against the greedy ids the model gives.

use super::*;
use crate::inference::engine::llm_engine::GenericWeights;
use crate::inference::place::layer_executor::HeteroPlan;
use safetensors::SafeTensors;

/// The folder of the release in a HuggingFace hub.
const REPO: &str = "models--zai-org--GLM-5.3";

/// The terms of the widest sum a layer of the checkpoint takes: the heads' values into the
/// output projection, the dense feed-forward's width, or the hidden size.
fn widest_sum(dir: &std::path::Path) -> usize {
    let text = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let c: serde_json::Value = serde_json::from_str(&text).unwrap();
    let u = |k: &str| c[k].as_u64().unwrap_or(0) as usize;
    (u("num_attention_heads") * u("v_head_dim"))
        .max(u("intermediate_size"))
        .max(u("hidden_size"))
}

/// The largest difference f32 rounding allows between `got` and `want`, and the difference.
fn rounding(got: &[f32], want: &[f32], terms: usize) -> (f32, f32) {
    let scale = want.iter().fold(0f32, |m, x| m.max(x.abs()));
    let error = got
        .iter()
        .zip(want)
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    (terms as f32 * f32::EPSILON * scale, error)
}

/// The snapshot of the release that holds its configuration, in the first hub that has one.
fn checkpoint() -> Option<std::path::PathBuf> {
    let roots = crate::config::Config::load_test().get_hf_models_dirs();
    roots.iter().find_map(|root| {
        let mut snaps: Vec<_> = std::fs::read_dir(root.join(REPO).join("snapshots"))
            .ok()?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.join("config.json").exists())
            .collect();
        snaps.sort();
        snaps.pop()
    })
}

/// The release read as the server reads a dense checkpoint, on a plan that keeps every layer
/// on the host.
fn load(dir: &std::path::Path) -> GenericHeteroTransformer {
    use crate::inference::load::awq_loader as awql;
    let dir_str = dir.to_string_lossy().to_string();
    let (_, shards) = awql::checkpoint_shards(dir).unwrap();
    let layers = awql::parse_config_json(&dir_str).unwrap().n_layers;
    let bytes: u64 = shards
        .iter()
        .map(|s| std::fs::metadata(s).map_or(0, |m| m.len()))
        .sum();
    let plan = HeteroPlan::calculate_with_kv(layers, bytes, &[], &[], 1.0, 0);
    GenericWeights::Awq {
        dir: &dir_str,
        shards: &shards,
    }
    .build(
        &HashMap::new(),
        &plan,
        crate::inference::engine::llm_engine::KvQuant::Off,
        None,
        false,
        false,
    )
    .unwrap_or_else(|e| panic!("{}: load failed: {e}", dir.display()))
}

fn reference_bytes() -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/vectors/glm/reference.safetensors");
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn values(v: &SafeTensors<'_>, name: &str) -> Vec<f32> {
    let t = v
        .tensor(name)
        .unwrap_or_else(|_| panic!("the reference has {name}"));
    t.data()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn ids(v: &SafeTensors<'_>, name: &str) -> Vec<u32> {
    values(v, name).iter().map(|x| *x as u32).collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
    let na: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    (dot / (na * nb)) as f32
}

fn argmax(v: &[f32]) -> u32 {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap()
}

fn row(t: &Tensor) -> Vec<f32> {
    let v = t
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let cols = *t.dims().last().unwrap();
    v[v.len() - cols..].to_vec()
}

/// The layers the reference records, each run on the output of the layer before it, give the
/// reference's output over the prompt. The logits of the prompt and of each greedy id fed back
/// carry the reference's largest logits, and the greedy ids are the reference's wherever its two
/// top logits are further apart than the rounding error measured on the prompt.
#[test]
#[cfg_attr(
    not(feature = "long-tests"),
    ignore = "reads hundreds of GB of the release"
)]
fn glm53_matches_the_reference() {
    let Some(dir) = checkpoint() else {
        eprintln!("{REPO} is in no HuggingFace directory of the test configuration");
        return;
    };
    let bytes = reference_bytes();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let prompt = ids(&v, "tokens");
    let greedy = ids(&v, "ids");
    let t0 = std::time::Instant::now();
    let mut model = load(&dir);
    eprintln!("loaded in {:.0} s", t0.elapsed().as_secs_f64());
    let terms = widest_sum(&dir);

    let recorded: Vec<usize> = v
        .names()
        .iter()
        .filter_map(|n| n.strip_prefix("hidden.")?.parse().ok())
        .collect();
    let last = recorded.iter().copied().max().unwrap();
    let input = Tensor::from_vec(prompt.clone(), (1usize, prompt.len()), &Device::Cpu).unwrap();
    let (mut hidden, _) = model.embed_stage(&input, 0).unwrap();
    for il in 0..=last {
        let t = std::time::Instant::now();
        hidden = model
            .run_layers_in(hidden, None, 0, prompt.len(), il, il + 1)
            .unwrap()
            .0;
        let name = format!("hidden.{il}");
        if !recorded.contains(&il) {
            continue;
        }
        let got = hidden
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let want = values(&v, &name);
        let cos = cosine(&got, &want);
        let (bound, error) = rounding(&got, &want, terms);
        eprintln!(
            "layer {il}: cosine {cos:.7}, largest error {error:.3e} within {bound:.3e}, {:.1} s",
            t.elapsed().as_secs_f64()
        );
        assert!(error <= bound, "layer {il}: error {error} past {bound}");
    }

    let steps = greedy.len() - prompt.len();
    for step in 0..steps {
        let t = std::time::Instant::now();
        let (fed, pos) = match step {
            0 => (prompt.clone(), 0),
            _ => (
                vec![greedy[prompt.len() + step - 1]],
                prompt.len() + step - 1,
            ),
        };
        let input = Tensor::from_vec(fed.clone(), (1usize, fed.len()), &Device::Cpu).unwrap();
        let got = row(&model.forward(&input, pos).unwrap());
        let want = values(&v, &format!("logits.{step}"));
        let cos = cosine(&got, &want);
        let (bound, error) = rounding(&got, &want, terms);
        let reference = argmax(&want);
        let mut sorted = want.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let gap = sorted[0] - sorted[1];
        let id = argmax(&got);
        eprintln!(
            "step {step}: id {id} (reference {reference}), gap {gap:.3}, cosine {cos:.6}, largest error {error:.3e} within {bound:.3e}, {:.1} s",
            t.elapsed().as_secs_f64()
        );
        assert!(error <= bound, "step {step}: error {error} past {bound}");
        assert_eq!(
            reference,
            greedy[prompt.len() + step],
            "step {step}: the record"
        );
        if gap > 2.0 * bound {
            assert_eq!(id, reference, "step {step}: the greedy id (gap {gap})");
        }
    }
}

/// After the prompt, the draft head guesses the model's greedy ids: each guess it makes is
/// counted against the id the model gives at the same position.
#[test]
#[cfg_attr(
    not(feature = "long-tests"),
    ignore = "reads hundreds of GB of the release"
)]
fn glm53_draft_head_guesses_the_greedy_ids() {
    let Some(dir) = checkpoint() else {
        eprintln!("{REPO} is in no HuggingFace directory of the test configuration");
        return;
    };
    let bytes = reference_bytes();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let prompt = ids(&v, "tokens");
    let greedy = ids(&v, "ids");
    let mut model = load(&dir);
    assert!(model.has_draft_head(), "the release's next-token layer");
    model.set_capture_feature(true);
    let input = Tensor::from_vec(prompt.clone(), (1usize, prompt.len()), &Device::Cpu).unwrap();
    let mut next = argmax(&row(&model.forward(&input, 0).unwrap()));
    let mut hits = 0;
    let steps = greedy.len() - prompt.len() - 1;
    for step in 0..steps {
        let guess = model.draft_tokens(&[next], 1, 0.0).unwrap();
        let pos = prompt.len() + step;
        let input = Tensor::from_vec(vec![next], (1usize, 1usize), &Device::Cpu).unwrap();
        let after = argmax(&row(&model.forward(&input, pos).unwrap()));
        eprintln!("step {step}: the head guessed {guess:?}, the model gave {after}");
        hits += usize::from(guess.first() == Some(&after));
        next = after;
    }
    eprintln!("the head guessed {hits} of {steps}");
    assert!(hits > 0, "the head guessed none of {steps} greedy ids");
}
