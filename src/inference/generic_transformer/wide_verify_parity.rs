//! The rows of a draft verify against the decode steps they stand for, on a wide-residual model
//! whose layers run on one card and whose routed experts live on the host, as a served model
//! too large for its card runs. Greedy output may not depend on whether the tokens were
//! drafted, so each verified row's logits must equal its step's, bit for bit.
//!
//! Ignored by default: it needs the model in the Hugging Face tree and an idle CUDA card.

use super::*;
use crate::inference::engine::llm_engine::KvQuant;
use crate::tensor::quantized::gguf_source::SplitGguf;

/// The repository of the Hugging Face tree the test reads.
const PARITY_REPO: &str = "models--ISTA-DASLab--Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF";

/// The decode steps the test runs.
const PARITY_STEPS: usize = 320;

/// What the load leaves free on the card for the cache, the step and the prefill.
const CARD_RESERVE: u64 = 3 << 30;

/// The first part of the repository's split file, `None` when the tree does not hold it.
fn first_part() -> Option<std::path::PathBuf> {
    // The store that holds the repository's snapshots, whether its own directory is the hub cache.
    let snapshots = crate::config::Config::load_test()
        .find_hf_model(&format!("hub/{PARITY_REPO}/snapshots"))
        .or_else(|| {
            crate::config::Config::load_test().find_hf_model(&format!("{PARITY_REPO}/snapshots"))
        })?;
    let mut found = Vec::new();
    for snap in std::fs::read_dir(&snapshots).ok()?.flatten() {
        for dir in std::fs::read_dir(snap.path()).ok()?.flatten() {
            for f in std::fs::read_dir(dir.path()).ok()?.flatten() {
                let name = f.file_name().to_string_lossy().into_owned();
                if name.ends_with("-00001-of-00002.gguf") {
                    found.push(f.path());
                }
            }
        }
    }
    found.sort();
    found.into_iter().next()
}

/// The split set at `path` with the draft head beside it as one more part, read under the
/// loader's names as a served load reads it.
fn open_with_head(path: &std::path::Path) -> SplitGguf {
    let head = crate::tensor::quantized::gguf_source::draft_head_beside(path);
    let mut split = SplitGguf::open_with(path, head.as_slice()).expect("the file opens");
    if head.is_some() {
        let content = split.merged_content();
        let meta = |key: &str| {
            let arch = content
                .metadata
                .get("general.architecture")?
                .to_string()
                .ok()?;
            content
                .metadata
                .get(&format!("{arch}.{key}"))?
                .to_u32()
                .ok()
        };
        let last = split.parts().len() - 1;
        let listing = crate::inference::load::mtp_head::checkpoint_listing(
            &split.parts()[last].content,
            meta("block_count").expect("the layer count") as usize,
            meta("attention.indexer.key_length").expect("the indexer's key rows") as usize,
        );
        if let Some(listing) = listing {
            split.relist(last, &listing).expect("the head relists");
        }
    }
    split
}

/// The model with every layer on the card the generic route places the most layers on and
/// every routed expert on the host, the Q8 cache a served model gets, and the card.
/// `None` without the model, or when the route places no layer on a card.
fn load(ctx: usize) -> Option<(GenericHeteroTransformer, Device)> {
    load_as(ctx, None, false)
}

/// [`load`] with the card's budget for the layers and the experts' cache set to `budget`
/// bytes when given, and the draft head beside the model when `head`, `None` without it. A budget the layers
/// take whole leaves the cache no slot.
fn load_as(
    ctx: usize,
    budget: Option<u64>,
    head: bool,
) -> Option<(GenericHeteroTransformer, Device)> {
    let Some(path) = first_part() else {
        eprintln!("the model is not in the tree");
        return None;
    };
    let Some(index) = card_of_most_layers(&path) else {
        eprintln!("the route places no layer on a card: the test has nothing to compare");
        return None;
    };
    // The head is a companion file placed beside the model.
    // A machine without it says so.
    if head && crate::tensor::quantized::gguf_source::draft_head_beside(&path).is_none() {
        eprintln!(
            "no draft head beside {}: the test has nothing to compare",
            path.display()
        );
        return None;
    }
    let card = Device::new_cuda(index).expect("the routed card opens");
    let split = if head {
        open_with_head(&path)
    } else {
        SplitGguf::open(&path).expect("the file opens")
    };
    let layers = super::wide_sparse_real_card_tests::layers_of(&split);
    let free = crate::inference::place::expert_cache::free_now(&card);
    let mut plan = HeteroPlan::forced_gpu(layers, layers, index);
    plan.segments[0].free_memory_bytes = budget.unwrap_or(free.saturating_sub(CARD_RESERVE));
    plan.host_experts_from = Some(0);
    let cards: HashMap<usize, Device> = [(index, card.clone())].into_iter().collect();
    let m = GenericHeteroTransformer::from_split_gguf(
        &split,
        &cards,
        &plan,
        KvQuant::Q8,
        Some(ctx),
        true,
        false,
    )
    .expect("the model loads");
    Some((m, card))
}

/// The card the generic route places the most layers of the split set at `path` on.
/// `None` when the route places no layer on a card.
fn card_of_most_layers(path: &std::path::Path) -> Option<usize> {
    let plan = crate::inference::engine::llm_engine::planned_now(path)
        .expect("the route plans the model")?;
    plan.segments
        .iter()
        .filter_map(|s| match s.kind {
            crate::inference::place::layer_executor::DeviceKind::Cuda(index) => {
                Some((s.layer_end - s.layer_start, index))
            }
            _ => None,
        })
        .max()
        .map(|(_, index)| index)
}

fn host_rows(t: &Tensor) -> Vec<Vec<f32>> {
    let t = t
        .to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap();
    let vocab = t.dims().last().copied().unwrap();
    let flat = t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    flat.chunks(vocab).map(<[f32]>::to_vec).collect()
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |(bi, bv), (i, &x)| {
            if x > bv {
                (i, x)
            } else {
                (bi, bv)
            }
        })
        .0
}

fn row_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
}

/// The prompt of `len` tokens the test decodes after: ids spread over the vocabulary.
fn prompt(len: usize) -> Vec<u32> {
    (0..len as u32).map(|i| 1000 + (i * 37) % 20000).collect()
}

/// The model back to the prompt of `len` tokens read again from its start: the n-gram history
/// follows the sequence and goes back only with it.
fn restart(m: &mut GenericHeteroTransformer, card: &Device, len: usize) {
    m.trim_kv(0);
    read_prompt(m, card, len);
}

/// The prompt of `len` tokens read from position 0 in chunks of [`PROMPT_CHUNK`] rows, the
/// expert caches lending their extra slots first as a served prefill has them: the logits of
/// its last chunk.
fn read_prompt(m: &mut GenericHeteroTransformer, card: &Device, len: usize) -> Tensor {
    m.lend_expert_cache(len, 0);
    let ids = prompt(len);
    let mut last = None;
    for from in (0..len).step_by(PROMPT_CHUNK) {
        let to = (from + PROMPT_CHUNK).min(len);
        let chunk = Tensor::new(&ids[from..to], card)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        last = Some(m.forward(&chunk, from).unwrap());
    }
    last.expect("a prompt of at least one token")
}

/// One decode step of `token` at `pos` through the body the recorded step runs, uncaptured: its
/// logits.
fn graph_step(m: &mut GenericHeteroTransformer, token: u32, pos: usize) -> Vec<f32> {
    m.update_graph_state(pos).unwrap();
    m.embed_for_graph(
        &Tensor::new(&[token], &Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap(),
    )
    .unwrap();
    let row = host_rows(&m.forward_from_hidden().expect("a graph body")).remove(0);
    m.sync_kv_len_for_graph(pos + 1);
    row
}

/// The decode steps after a prompt of `len` tokens through the body the recorded step runs,
/// uncaptured: the rows a served decode gives, the greedy tokens, and the prompt's length.
fn graph_steps(
    m: &mut GenericHeteroTransformer,
    card: &Device,
    len: usize,
) -> (Vec<u32>, usize, Vec<Vec<f32>>) {
    let first = host_rows(&read_prompt(m, card, len));
    let base = len;
    let mut tokens = vec![argmax(first.last().unwrap()) as u32];
    let mut decoded = Vec::with_capacity(PARITY_STEPS);
    for i in 0..PARITY_STEPS {
        let row = graph_step(m, tokens[i], base + i);
        tokens.push(argmax(&row) as u32);
        decoded.push(row);
    }
    m.invalidate_graph_state();
    (tokens, base, decoded)
}

/// The same tokens through the recorded verify windows of every width a draft takes, run as
/// the kernels a graph records: every row has to be its decode step.
#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(
    not(all(feature = "card-tests", feature = "model-tests")),
    ignore = "needs the model in the tree and an idle CUDA card"
)]
fn wide_verify_rows_match_the_decode_steps() {
    let Some((mut m, card)) = load(SHORT_CONTEXT) else {
        return;
    };
    verify_rows_match_steps(&mut m, &card, SHORT_PROMPT);
}

/// [`wide_verify_rows_match_the_decode_steps`] after a prompt longer than the indexer's budget:
/// each query keeps some blocks of the cache and leaves the others.
#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(
    not(all(feature = "card-tests", feature = "model-tests")),
    ignore = "needs the model in the tree and an idle CUDA card"
)]
fn wide_verify_rows_match_the_decode_steps_past_the_budget() {
    let Some((mut m, card)) = load(LONG_CONTEXT) else {
        return;
    };
    let room = m
        .layers
        .iter()
        .filter_map(|l| l.sparse.as_ref())
        .map(qsa::SparseAttention::card_room)
        .max()
        .expect("the model has indexed layers");
    let len = 2 * room;
    assert!(
        len + PARITY_STEPS < LONG_CONTEXT,
        "the prompt and the steps fit the context"
    );
    verify_rows_match_steps(&mut m, &card, len);
}

/// The decode steps after a prompt of `len` tokens against the rows of the recorded windows
/// that verify the same tokens.
#[cfg(feature = "gpu")]
fn verify_rows_match_steps(m: &mut GenericHeteroTransformer, card: &Device, len: usize) {
    let (tokens, base, decoded) = graph_steps(m, card, len);
    println!("greedy tokens: {:?}", &tokens[..16]);
    if let Some(why) = m.verify_window_block() {
        panic!("no recorded window: {why}");
    }
    let most = m.verify_window_rows();
    let stream = crate::tensor::cuda_ext::stream_of(card).unwrap();
    let report = |what: &str, rows: &[Vec<f32>], at: usize| -> (usize, usize, f32) {
        let (mut differing, mut flipped, mut worst) = (0, 0, 0f32);
        let mut line = Vec::new();
        for (r, row) in rows.iter().enumerate() {
            let d = row_diff(row, &decoded[at + r]);
            differing += usize::from(d > 0.0);
            flipped += usize::from(argmax(row) != argmax(&decoded[at + r]));
            worst = worst.max(d);
            line.push(format!("{d:.2e}"));
        }
        println!("{what} rows {at}..{}: {line:?}", at + rows.len());
        (differing, flipped, worst)
    };
    // Recorded windows, run eagerly, every row kept.
    let mut window = (0usize, 0usize, 0f32);
    restart(m, card, len);
    let mut at = 0usize;
    let mut width = 2usize;
    while at + 1 < PARITY_STEPS {
        let rows = width.min(PARITY_STEPS - at).min(most);
        m.verify_window_prepare(base + at, &tokens[at..at + rows])
            .unwrap();
        let got = host_rows(&m.forward_verify_window(rows).unwrap());
        stream.synchronize().unwrap();
        let (d, f, w) = report("window", &got, at);
        window = (window.0 + d, window.1 + f, window.2.max(w));
        m.verify_window_settle(rows).unwrap();
        at += rows;
        width = (width % most + 1).max(2);
    }
    m.invalidate_graph_state();
    println!(
        "recorded windows: {} rows differ, {} argmax flips, worst {:.3e}",
        window.0, window.1, window.2
    );
    assert_eq!(window.0, 0, "a recorded window's row differs from its step");
    // Windows whose last rows carry wrong drafts, cut back to the rows before them: each kept
    // row is its step, and so is every row after the cut.
    restart(m, card, len);
    let mut cut = (0usize, 0usize, 0f32);
    let mut at = 0usize;
    let mut width = 2usize;
    let mut round = 0usize;
    while at + 1 < PARITY_STEPS {
        let rows = width.min(PARITY_STEPS - at).min(most);
        let kept = 1 + round % rows.max(1);
        let kept = kept.min(rows);
        let mut window = tokens[at..at + kept].to_vec();
        window.extend((kept..rows).map(|j| tokens[at + j] ^ WRONG_DRAFT));
        m.verify_window_prepare(base + at, &window).unwrap();
        stream.synchronize().unwrap();
        let logits = m.forward_verify_window(rows).unwrap();
        stream.synchronize().unwrap();
        let got = host_rows(&logits);
        let (d, f, w) = report("cut", &got[..kept], at);
        cut = (cut.0 + d, cut.1 + f, cut.2.max(w));
        m.verify_window_settle(kept).unwrap();
        at += kept;
        // A plain step of the recorded body after the window, as a decode takes one when the
        // head has no guess.
        if at < PARITY_STEPS {
            let row = graph_step(m, tokens[at], base + at);
            let d = row_diff(&row, &decoded[at]);
            cut.0 += usize::from(d > 0.0);
            cut.2 = cut.2.max(d);
            println!("step {at}: {d:.2e}");
            at += 1;
        }
        width = (width % most + 1).max(2);
        round += 1;
    }
    m.invalidate_graph_state();
    println!(
        "windows cut back: {} rows differ, {} argmax flips, worst {:.3e}",
        cut.0, cut.1, cut.2
    );
    assert_eq!(cut.0, 0, "a row after a cut differs from its step");
    // An eager decode step, as the steps before the recording run: the recorded step's bits.
    restart(m, card, len);
    let mut eager = 0usize;
    for (i, step) in decoded.iter().enumerate().take(EAGER_STEPS) {
        let ids = Tensor::new(&tokens[i..=i], card)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        // Odd steps as the one-row verify a decode with a draft head runs its plain steps as.
        let row = match i % 2 {
            0 => host_rows(&m.forward(&ids, base + i).unwrap()).remove(0),
            _ => host_rows(&m.forward_all(&ids, base + i).unwrap()).remove(0),
        };
        eager += usize::from(row_diff(&row, step) > 0.0);
    }
    println!("eager steps: {eager} of {EAGER_STEPS} differ from the recorded step's body");
    assert_eq!(
        eager, 0,
        "an eager decode step differs from the recorded step"
    );
}

/// The first verify window whose row differs from its step, stage by stage: the stages of the
/// window's row and of the step, layer by layer, until the first that differs.
#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(
    not(all(feature = "card-tests", feature = "model-tests")),
    ignore = "needs the model in the tree and an idle CUDA card"
)]
fn wide_window_stages_follow_the_steps() {
    let Some((mut m, card)) = load(SHORT_CONTEXT) else {
        return;
    };
    let m = &mut m;
    let (tokens, base, decoded) = graph_steps(m, &card, SHORT_PROMPT);
    let most = m.verify_window_rows();
    restart(m, &card, SHORT_PROMPT);
    let (mut at, mut width) = (0usize, 2usize);
    let mut found = None;
    while at + 1 < PARITY_STEPS && found.is_none() {
        let rows = width.min(PARITY_STEPS - at).min(most);
        m.verify_window_prepare(base + at, &tokens[at..at + rows])
            .unwrap();
        let got = host_rows(&m.forward_verify_window(rows).unwrap());
        found = (0..rows)
            .find(|&r| row_diff(&got[r], &decoded[at + r]) > 0.0)
            .map(|r| (at, rows, r));
        match found {
            Some(_) => m.verify_window_settle(0).unwrap(),
            None => m.verify_window_settle(rows).unwrap(),
        }
        if found.is_none() {
            at += rows;
            width = (width % most + 1).max(2);
        }
    }
    m.invalidate_graph_state();
    let Some((at, rows, r)) = found else {
        println!("no window differs from its steps");
        return;
    };
    // The window again from the state before it, traced.
    super::stage_trace(false);
    m.verify_window_prepare(base + at, &tokens[at..at + rows])
        .unwrap();
    m.forward_verify_window(rows).unwrap();
    let window = super::stage_trace(true);
    m.verify_window_settle(0).unwrap();
    m.invalidate_graph_state();
    // The steps up to the row, the row's step traced.
    for i in 0..r {
        graph_step(m, tokens[at + i], base + at + i);
    }
    super::stage_trace(false);
    graph_step(m, tokens[at + r], base + at + r);
    let step = super::stage_trace(true);
    m.invalidate_graph_state();
    println!("window rows {at}..{} differs at row {r}", at + rows);
    assert_eq!(window.len(), step.len(), "the same stages ran");
    let stages = 5;
    let mut first = None;
    for (i, ((name, w), (_, s))) in window.iter().zip(&step).enumerate() {
        let width = s.len();
        let row = match w.len() == rows * width {
            true => &w[r * width..(r + 1) * width],
            false => {
                println!(
                    "stage {i} ({name}): {} values for {rows} rows of {width}",
                    w.len()
                );
                continue;
            }
        };
        let d = row_diff(row, s);
        if d > 0.0 && first.is_none() {
            first = Some((i / stages, *name, d));
        }
    }
    println!("first differing stage: {first:?}");
    assert!(
        first.is_none(),
        "a stage of the window differs from its step"
    );
}

/// A card whose budget leaves the experts' cache no slot runs every routed expert on the host,
/// the draft head's among them: its decode steps and its guesses are finite.
#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(
    not(all(feature = "card-tests", feature = "model-tests")),
    ignore = "needs the model in the tree and an idle CUDA card"
)]
fn wide_experts_on_the_host_without_a_slot_decode() {
    use crate::inference::engine::decode_step::VERIFY_ROWS;
    let Some((mut m, card)) = load_as(SHORT_CONTEXT, Some(0), true) else {
        return;
    };
    assert!(m.has_draft_head(), "the model's draft head");
    m.set_capture_feature(true);
    let prompt = prompt(SHORT_PROMPT);
    let ids = Tensor::new(prompt.as_slice(), &card)
        .unwrap()
        .unsqueeze(0)
        .unwrap();
    let first = host_rows(&m.forward(&ids, 0).unwrap());
    let mut next = argmax(first.last().unwrap()) as u32;
    let mut guessed = 0;
    for i in 0..EAGER_STEPS {
        guessed += m.draft_tokens(&[next], VERIFY_ROWS - 1, 0.0).unwrap().len();
        let x = Tensor::new(&[next], &card).unwrap().unsqueeze(0).unwrap();
        let row = host_rows(&m.forward(&x, prompt.len() + i).unwrap()).remove(0);
        assert!(row.iter().all(|v| v.is_finite()), "step {i} is not finite");
        next = argmax(&row) as u32;
    }
    assert!(guessed > 0, "the draft head guessed nothing");
}

/// The bits flipped in a token to make a draft the steps did not take.
const WRONG_DRAFT: u32 = 1;

/// The eager decode steps the test holds against the recorded step's body.
const EAGER_STEPS: usize = 8;

/// The context and the prompt of the test whose queries keep every token.
const SHORT_CONTEXT: usize = 1024;
const SHORT_PROMPT: usize = 24;

/// The context of the test whose queries keep only some blocks.
const LONG_CONTEXT: usize = 8192;

/// Rows of a chunk a test reads its prompt in.
const PROMPT_CHUNK: usize = 512;
