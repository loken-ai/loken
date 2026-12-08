//! The wide-residual model at toy size against the reference that produced its weights.
//!
//! `tests/vectors/qwen4exp/toy.gguf` holds a seeded eight-layer model with every structural
//! feature on (two attention layers behind an indexer whose budget drops blocks at 16 tokens,
//! an n-gram layer, GDN layers, a routed mixture with a shared expert); `vectors.safetensors`
//! the reference's logits for two prompts, one inside the indexer's budget and one past it.

use super::*;
use crate::inference::engine::llm_engine::KvQuant;
use safetensors::SafeTensors;
use std::path::{Path, PathBuf};

fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/vectors/qwen4exp")
}

fn toy() -> GenericHeteroTransformer {
    toy_on(None)
}

/// The toy placed on card `ordinal`, or on the host.
pub(crate) fn toy_on(ordinal: Option<usize>) -> GenericHeteroTransformer {
    toy_with(ordinal, KvQuant::Off)
}

/// The tokens of the toy's vocabulary.
pub(crate) fn toy_vocab() -> usize {
    let file = std::fs::File::open(dir().join("toy.gguf")).unwrap();
    let content = gguf_file::Content::read(&mut std::io::BufReader::new(file)).unwrap();
    content.tensor_infos["token_embd.weight"].shape.dims()[0]
}

/// The toy placed on card `ordinal`, or on the host, with its caches in `kv`.
fn toy_with(ordinal: Option<usize>, kv: KvQuant) -> GenericHeteroTransformer {
    toy_at(&dir().join("toy.gguf"), ordinal, kv)
}

/// The toy of the file at `path` placed on card `ordinal`, or on the host, with its caches in
/// `kv`.
fn toy_at(path: &Path, ordinal: Option<usize>, kv: KvQuant) -> GenericHeteroTransformer {
    let file = std::fs::File::open(path).unwrap();
    let mmap = std::sync::Arc::new(unsafe { memmap2::Mmap::map(&file) }.unwrap());
    let mut content =
        gguf_file::Content::read_mapped(&mut std::io::Cursor::new(&mmap[..]), mmap.clone())
            .unwrap();
    content.mmap_owner = Some(mmap.clone() as Arc<dyn std::any::Any + Send + Sync>);
    let layers = content.metadata["qwen4exp.block_count"].to_u32().unwrap() as usize;
    let cards: HashMap<usize, Device> = match ordinal {
        #[cfg(feature = "gpu")]
        Some(o) => [(o, Device::new_cuda(o).expect("a card for the card test"))]
            .into_iter()
            .collect(),
        _ => HashMap::new(),
    };
    let on_card = if ordinal.is_some() { layers } else { 0 };
    GenericHeteroTransformer::from_gguf_with_kv_quant(
        content,
        &mmap[..],
        &cards,
        &HeteroPlan::forced_gpu(layers, on_card, ordinal.unwrap_or(0)),
        kv,
        None,
    )
    .unwrap()
}

/// The toy with its experts repeated up to the smallest count the routing kernels of a card
/// serve, written once per process.
/// Each expert and its router row appear the same number of times.
/// Its mixtures choose their experts on the card, so its decode step records every layer.
#[cfg(feature = "gpu")]
fn toy_routed_on_card() -> PathBuf {
    use crate::tensor::gguf_write::{write_gguf_with_metadata, GgufEntry};
    static PATH: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    PATH.get_or_init(|| {
        let bytes = std::fs::read(dir().join("toy.gguf")).unwrap();
        let content = gguf_file::Content::read(&mut std::io::Cursor::new(&bytes[..])).unwrap();
        let field = "qwen4exp.expert_count";
        let experts = content.metadata[field].to_u32().unwrap() as usize;
        let served = (1..)
            .map(|times| experts * times)
            .find(|&n| {
                crate::inference::moe_cuda::topk_softmax_serves(n)
                    && crate::inference::moe_cuda::topk_sigmoid_serves(n)
            })
            .unwrap();
        let mut metadata: Vec<(String, gguf_file::Value)> = content
            .metadata
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        for (k, v) in metadata.iter_mut() {
            if k == field {
                *v = gguf_file::Value::U32(served as u32);
            }
        }
        let entries: Vec<GgufEntry> = content
            .tensor_infos
            .iter()
            .map(|(name, info)| {
                let mut dims = info.shape.dims().to_vec();
                let len =
                    info.elem_count() / info.ggml_dtype.block_size() * info.ggml_dtype.type_size();
                let start = (content.tensor_data_offset + info.offset) as usize;
                let mut data = bytes[start..start + len].to_vec();
                // The experts are the outermost dimension of the router and of the expert stacks.
                if name.ends_with("_exps.weight") || name.ends_with("ffn_gate_inp.weight") {
                    assert_eq!(dims[0], experts, "{name}");
                    dims[0] = served;
                    data = data.repeat(served / experts);
                }
                GgufEntry {
                    name: name.clone(),
                    dims,
                    dtype: info.ggml_dtype,
                    data,
                }
            })
            .collect();
        let out = crate::test_dir("qwen4exp-routed-on-card");
        std::fs::create_dir_all(&out).unwrap();
        let path = out.join("toy.gguf");
        write_gguf_with_metadata(&path, &metadata, &entries).unwrap();
        path
    })
    .clone()
}

fn vectors() -> Vec<u8> {
    std::fs::read(dir().join("vectors.safetensors")).unwrap()
}

fn f32s(v: &SafeTensors, name: &str) -> Vec<f32> {
    v.tensor(name)
        .unwrap()
        .data()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

fn ids(v: &SafeTensors, name: &str) -> Vec<u32> {
    v.tensor(name)
        .unwrap()
        .data()
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u32)
        .collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
}

/// The largest magnitude among `x`: the scale errors are judged on.
fn scale_of(x: &[f32]) -> f32 {
    x.iter().fold(0f32, |m, v| m.max(v.abs()))
}

/// Cosine similarity of two vectors.
fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let (na, nb): (f32, f32) = (a.iter().map(|x| x * x).sum(), b.iter().map(|x| x * x).sum());
    dot / (na.sqrt() * nb.sqrt())
}

/// The weights of the toy are float, so the loader requantises its projections and the
/// matmuls quantise their activations: a layer built from them departs from the dense
/// reference by the rounding of those formats, a few percent of the output's scale, and the
/// eight layers compound it. A wrong head order, gate or norm departs by the scale itself.
const QUANTISED_SLACK: f32 = 0.12;

/// The direction the logits keep. Two vectors whose difference is a fraction `e` of their norm
/// and is orthogonal to them have cosine `1 - e^2 / 2`. The host's budget is
/// `QUANTISED_SLACK`; a card adds the rounding of its half-precision activations, an
/// independent error of at most the same size, so the budget doubles. A wrong head order,
/// gate or norm departs by `e` near 1, which this bound rejects.
const MIN_COSINE: f32 = 1.0 - (2.0 * QUANTISED_SLACK) * (2.0 * QUANTISED_SLACK) / 2.0;

/// Logits agree within the rounding, with the same direction, and with the same best token
/// wherever the reference's best leads its runner-up by more than the rounding.
fn within_rounding(got: &[f32], want: &[f32], scale: f32, vocab: usize, what: &str) {
    let d = max_diff(got, want);
    assert!(
        d < QUANTISED_SLACK * scale,
        "{what}: differs by {d} on a scale of {scale}"
    );
    for (row, (g, w)) in got.chunks(vocab).zip(want.chunks(vocab)).enumerate() {
        assert!(
            cosine(g, w) > MIN_COSINE,
            "{what} row {row}: cosine {}",
            cosine(g, w)
        );
        let best = |x: &[f32]| (0..x.len()).max_by(|&a, &b| x[a].total_cmp(&x[b])).unwrap();
        let mut sorted = w.to_vec();
        sorted.sort_by(|a, b| b.total_cmp(a));
        if sorted[0] - sorted[1] > QUANTISED_SLACK * scale {
            assert_eq!(best(g), best(w), "{what} row {row}: best token");
        }
    }
}

#[test]
fn the_toy_logits_match_the_reference_for_a_prompt_inside_and_past_the_budget() {
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let mut model = toy();
    for tag in ["a", "b"] {
        let tokens = ids(&v, &format!("{tag}.ids"));
        let want = f32s(&v, &format!("{tag}.logits"));
        let input = Tensor::from_vec(tokens.clone(), (1, tokens.len()), &Device::Cpu).unwrap();
        let got = model.forward_all(&input, 0).unwrap();
        let got = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        within_rounding(
            &got,
            &want,
            scale_of(&want),
            want.len() / tokens.len(),
            &format!("prompt {tag} logits"),
        );
    }
}

/// A prompt read in chunks at advancing positions keeps the causal masks of its last chunk
/// alone.
#[test]
fn a_chunked_prompt_keeps_the_masks_of_its_last_chunk_alone() {
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let tokens = ids(&v, "a.ids");
    let mut model = toy();
    let chunk = 3;
    assert!(tokens.len() > 2 * chunk, "the prompt spans several chunks");
    for (i, rows) in tokens.chunks(chunk).enumerate() {
        let input = Tensor::from_vec(rows.to_vec(), (1, rows.len()), &Device::Cpu).unwrap();
        model.forward(&input, i * chunk).unwrap();
        let shapes: std::collections::HashSet<usize> =
            model.mask_cache.keys().map(|k| k.0).collect();
        assert!(
            shapes.len() <= 1,
            "chunk {i} left masks of {} shapes",
            shapes.len()
        );
    }
}

#[test]
fn decoding_one_token_at_a_time_gives_the_logits_of_the_whole_prompt() {
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let mut model = toy();
    let tokens = ids(&v, "b.ids");
    let want = f32s(&v, "b.logits");
    let vocab = want.len() / tokens.len();
    for (i, t) in tokens.iter().enumerate() {
        let input = Tensor::from_vec(vec![*t], (1, 1), &Device::Cpu).unwrap();
        let got = model.forward(&input, i).unwrap();
        let got = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        within_rounding(
            &got,
            &want[i * vocab..(i + 1) * vocab],
            scale_of(&want),
            vocab,
            &format!("position {i}"),
        );
    }
}

#[test]
fn a_chunked_prefill_gives_the_logits_of_the_whole_prompt() {
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let mut model = toy();
    let tokens = ids(&v, "b.ids");
    let want = f32s(&v, "b.logits");
    let vocab = want.len() / tokens.len();
    let mut at = 0;
    for chunk in tokens.chunks(7) {
        let input = Tensor::from_vec(chunk.to_vec(), (1, chunk.len()), &Device::Cpu).unwrap();
        let got = model.forward_all(&input, at).unwrap();
        let got = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        within_rounding(
            &got,
            &want[at * vocab..(at + chunk.len()) * vocab],
            scale_of(&want),
            vocab,
            &format!("chunk at {at}"),
        );
        at += chunk.len();
    }
}

#[test]
fn the_mixers_of_the_wide_residual_match_the_reference_exactly() {
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let model = toy();
    let n = ids(&v, "a.ids").len();
    let t = |name: &str, width: usize| {
        Tensor::from_vec(f32s(&v, name), (1, n, width), &Device::Cpu).unwrap()
    };
    let flat = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let wide = super::wide::widen_embedding(&t("a.embed", 64), 4).unwrap();
    let (mixed, inj) = model.layers[0]
        .hyper
        .as_ref()
        .unwrap()
        .attn
        .mix(&wide)
        .unwrap();
    assert!(max_diff(&flat(&mixed), &f32s(&v, "a.layer0_attn_hc_mixed")) < 1e-5);
    assert!(max_diff(&flat(&inj.unwrap()), &f32s(&v, "a.layer0_attn_hc_inj")) < 1e-5);
}

#[test]
fn the_ngram_features_match_the_reference() {
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let mut model = toy();
    let tokens = ids(&v, "a.ids");
    let n = tokens.len();
    let ng = model.ngram.as_mut().unwrap();
    let rows = model.layers[1]
        .ngram
        .as_mut()
        .unwrap()
        .history
        .rows(&ng.meta, &tokens);
    let emb = ng.table.gather(&rows).unwrap();
    let emb =
        Tensor::from_vec(emb, (1, n, ng.meta.heads() * ng.meta.row_dim), &Device::Cpu).unwrap();
    let r = Tensor::from_vec(f32s(&v, "a.layer0_out"), (1, n, 256), &Device::Cpu).unwrap();
    let out = model.layers[1]
        .ngram
        .as_mut()
        .unwrap()
        .forward(&r, &emb, 0)
        .unwrap();
    let got = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert!(max_diff(&got, &f32s(&v, "a.layer1_ple")) < 1e-4);
}

/// The convolution's rows are rewritten where they lie, by a forward and by a restore: a step
/// recorded against them reads what a later token leaves.
#[test]
fn the_ngram_rows_stay_where_they_lie_through_a_forward_and_a_restore() {
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let mut model = toy();
    let tokens = ids(&v, "a.ids");
    let embs: Vec<Tensor> = tokens
        .iter()
        .take(4)
        .map(|t| {
            let ng = model.ngram.as_ref().unwrap();
            let rows = vec![t % 7; ng.meta.heads()];
            let width = ng.meta.heads() * ng.meta.row_dim;
            Tensor::from_vec(ng.table.gather(&rows).unwrap(), (1, 1, width), &Device::Cpu).unwrap()
        })
        .collect();
    let residual = |i: usize| {
        let row: Vec<f32> = (0..256)
            .map(|c| ((c + 7 * i) % 13) as f32 / 13.0 - 0.5)
            .collect();
        Tensor::from_vec(row, (1, 1, 256), &Device::Cpu).unwrap()
    };
    let flat = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let ple = model.layers[1].ngram.as_mut().unwrap();
    for (i, e) in embs.iter().take(3).enumerate() {
        ple.forward(&residual(i), e, i).unwrap();
    }
    let held = ple.carried().unwrap().clone();
    let saved = ple.snapshot().unwrap();
    let before = flat(&held);
    ple.forward(&residual(3), &embs[3], 3).unwrap();
    assert!(
        held.shares_storage(ple.carried().unwrap()),
        "a forward moved the rows"
    );
    assert_ne!(
        flat(ple.carried().unwrap()),
        before,
        "the token left no trace"
    );
    ple.restore(&saved).unwrap();
    assert!(
        held.shares_storage(ple.carried().unwrap()),
        "a restore moved the rows"
    );
    assert_eq!(flat(ple.carried().unwrap()), before);
    let moves = ple.buffer_moves();
    ple.reset();
    assert!(
        held.shares_storage(ple.carried().unwrap()),
        "a reset moved the rows"
    );
    assert!(flat(ple.carried().unwrap()).iter().all(|&v| v == 0.0));
    assert_eq!(ple.buffer_moves(), moves);
}

#[test]
fn the_indexer_keeps_the_tokens_the_reference_keeps() {
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let mut model = toy();
    let n = ids(&v, "b.ids").len();
    let x = Tensor::from_vec(f32s(&v, "b.layer3_attn_hc_mixed"), (1, n, 64), &Device::Cpu).unwrap();
    // Blocks that score alike are an arbitrary pick: two selections agree when every block
    // they disagree on scores the same as the last block kept.
    let mut all_scores: Vec<Vec<f32>> = Vec::new();
    let q_rows = {
        let sp = model.layers[3].sparse.as_mut().unwrap();
        sp.observe_scored(&x, 0, |_, s| all_scores.push(s.to_vec()))
            .unwrap()
            .unwrap()
    };
    let want = f32s(&v, "b.layer3_selected");
    for (i, kept) in q_rows.iter().enumerate() {
        let mut row = vec![0f32; n];
        for t in kept {
            row[*t as usize] = 1.0;
        }
        let reference = &want[i * n..(i + 1) * n];
        if row == reference {
            continue;
        }
        let differing: Vec<usize> = (0..n).filter(|&t| row[t] != reference[t]).collect();
        let scores = &all_scores[i];
        let block = model.layers[3].sparse.as_ref().unwrap().meta.block;
        let tie = differing
            .iter()
            .filter(|&&t| t / block < scores.len())
            .all(|&t| scores[t / block] == scores[differing[0] / block]);
        assert!(
            tie,
            "query {i}: selections differ outside a tie, at {differing:?}"
        );
    }
}

#[test]
fn the_selected_attention_matches_the_reference_block() {
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let mut model = toy();
    let n = ids(&v, "b.ids").len();
    let x = Tensor::from_vec(f32s(&v, "b.layer3_attn_hc_mixed"), (1, n, 64), &Device::Cpu).unwrap();
    let want = f32s(&v, "b.layer3_attn");
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    let flat = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let selected = model.layers[3].wide_attention(&x, None, 0).unwrap();
    let d_sel = max_diff(&flat(&selected), &want);
    // The same block with the budget lifted reads every token and must read as dense.
    let mask = model.make_mask(n, 0, None).ok();
    model.layers[3].sparse = None;
    let dense = model.layers[3]
        .wide_attention(&x, mask.as_ref(), 0)
        .unwrap();
    let d_dense = max_diff(&flat(&dense), &want);
    eprintln!("selected {d_sel} dense {d_dense} scale {scale}");
    assert!(
        d_sel < 0.03 * scale,
        "selected attention differs by {d_sel} on a scale of {scale}"
    );
    assert!(
        d_dense > 2.0 * d_sel,
        "the block cannot tell a selection from dense attention"
    );
}

#[test]
fn a_low_rank_wide_residual_is_not_the_deepseek_v41_family() {
    let file = std::fs::File::open(dir().join("toy.gguf")).unwrap();
    let mmap = unsafe { memmap2::Mmap::map(&file) }.unwrap();
    let content = gguf_file::Content::read(&mut std::io::Cursor::new(&mmap[..])).unwrap();
    assert!(!super::wide_sparse_config::WideSparseMeta::claims(&content));
}

#[test]
fn a_prefix_snapshot_resumes_to_the_same_logits() {
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let mut model = toy();
    let tokens = ids(&v, "b.ids");
    let split = 24;
    let row = |t: &[u32]| Tensor::from_vec(t.to_vec(), (1, t.len()), &Device::Cpu).unwrap();
    let flat = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let logits = model.forward(&row(&tokens[..split]), 0).unwrap();
    model.snapshot_prefix(&tokens[..split], &logits).unwrap();
    let first = flat(&model.forward_all(&row(&tokens[split..]), split).unwrap());
    let (_, length) = model.restore_kv_snapshot(0).unwrap();
    assert_eq!(length, split);
    let again = flat(&model.forward_all(&row(&tokens[split..]), split).unwrap());
    assert_eq!(first, again);
}

/// The disk cache takes the wide model: its indexer caches and n-gram rows are stored.
#[test]
fn the_disk_cache_takes_the_wide_model() {
    let model = toy();
    assert!(model.is_recurrent());
    assert_eq!(model.state_cache_refusal(), None);
}

/// The next turn of a conversation restores the state kept at the boundary, indexer cache and
/// n-gram rows included, when the cards had no room for it during the prefill.
/// It reads only its new tokens and gives the logits of a cold read.
#[test]
fn the_next_turn_resumes_from_the_boundary_kept_after_the_prefill() {
    use crate::inference::engine::model_backend::{
        GenericBackend, ModelBackend, SNAPSHOT_ROOM_HELD_BY_PREFILL,
    };
    struct Held;
    impl Drop for Held {
        fn drop(&mut self) {
            SNAPSHOT_ROOM_HELD_BY_PREFILL.with(|c| c.set(false));
        }
    }
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let tokens = ids(&v, "b.ids");
    let flat = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    // The first turn ends one token past the boundary; the next turn goes on from the boundary
    // with tokens of its own.
    let boundary = tokens.len() / 2;
    let first = tokens[..boundary + 1].to_vec();
    let mut second = tokens[..boundary].to_vec();
    second.extend(
        tokens[boundary..]
            .iter()
            .rev()
            .take(tokens.len() - boundary),
    );
    assert_ne!(first[boundary], second[boundary]);

    let mut b = GenericBackend(toy());
    SNAPSHOT_ROOM_HELD_BY_PREFILL.with(|c| c.set(true));
    let _held = Held;
    b.set_prefix_boundary(Some(boundary));
    b.try_restore_prefix(&first)
        .unwrap()
        .expect("the first turn is read");
    b.set_prefix_boundary(None);
    let warm = b
        .try_restore_prefix(&second)
        .unwrap()
        .expect("the second turn is read");
    assert_eq!(
        b.prefix_covered(),
        boundary,
        "the second turn reads only its new tokens"
    );

    let mut cold = toy();
    let row = |t: &[u32]| Tensor::from_vec(t.to_vec(), (1, t.len()), &Device::Cpu).unwrap();
    cold.forward(&row(&second[..boundary]), 0).unwrap();
    let cold = cold.forward(&row(&second[boundary..]), boundary).unwrap();
    let (warm, cold) = (flat(&warm), flat(&cold));
    let worst = warm
        .iter()
        .zip(&cold)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(worst < 1e-3, "logits differ by {worst}");
}

/// A conversation on the toy whose cards have room for its recurrent states but not for a copy
/// of its attention rows.
/// Each turn after the first reads only its new tokens, from the states kept at the boundary
/// with the indexer cache and the n-gram rows, and the rows cut back to it.
/// Its logits are those of a cold read.
fn resume_from_rows_in_place(ordinal: Option<usize>, kv: KvQuant) {
    use crate::inference::engine::model_backend::{
        GenericBackend, ModelBackend, SNAPSHOT_ROOM_FOR_STATES_ONLY,
    };
    struct Held;
    impl Drop for Held {
        fn drop(&mut self) {
            SNAPSHOT_ROOM_FOR_STATES_ONLY.with(|c| c.set(false));
        }
    }
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let tokens = ids(&v, "b.ids");
    let flat = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    // Each turn shares the previous one up to its boundary, past the indexer's budget, then goes
    // on with tokens of its own.
    let (b1, b2) = (tokens.len() / 2, tokens.len() / 2 + 6);
    let first = tokens.clone();
    let mut second = tokens[..b1].to_vec();
    second.extend(tokens[b1..].iter().rev());
    let mut third = second[..b2].to_vec();
    third.extend(tokens[..9].iter());

    let mut b = GenericBackend(toy_with(ordinal, kv));
    assert!(b.0.layers.iter().any(|l| l.sparse.is_some()));
    assert!(b.0.layers.iter().any(|l| l.ngram.is_some()));
    SNAPSHOT_ROOM_FOR_STATES_ONLY.with(|c| c.set(true));
    let _held = Held;
    let mut turn = |t: &[u32], boundary: usize| {
        crate::inference::engine::llm_engine::honest_reuse_start(&mut b, 0, t);
        b.set_prefix_boundary(Some(boundary));
        let logits = b.try_restore_prefix(t).unwrap().expect("the turn is read");
        (flat(&logits), b.prefix_covered())
    };
    let (_, covered) = turn(&first, b1);
    assert_eq!(covered, 0, "a first turn is read whole");
    let (warm2, covered) = turn(&second, b2);
    assert_eq!(covered, b1, "the second turn reads only its new tokens");
    let (warm3, covered) = turn(&third, third.len() - 1);
    assert_eq!(covered, b2, "and the third its own");

    let cold = |t: &[u32], cuts: &[usize]| {
        let mut m = toy_with(ordinal, kv);
        let dev = m.layers[0].cos.device();
        let mut at = 0;
        let mut out = Vec::new();
        for end in cuts.iter().copied().chain([t.len()]) {
            let x = Tensor::from_vec(t[at..end].to_vec(), (1, end - at), &Device::Cpu)
                .unwrap()
                .to_device(&dev)
                .unwrap();
            out = flat(&m.forward(&x, at).unwrap());
            at = end;
        }
        out
    };
    for (warm, cold) in [
        (warm2, cold(&second, &[b1, b2])),
        (warm3, cold(&third, &[b1, b2, third.len() - 1])),
    ] {
        let worst = max_diff(&warm, &cold);
        assert!(worst < 1e-3, "logits differ by {worst}");
    }
}

#[test]
fn the_next_turn_resumes_from_the_rows_in_place() {
    resume_from_rows_in_place(None, KvQuant::Off);
}

/// [`the_next_turn_resumes_from_the_rows_in_place`] on a card with the quantised cache a served
/// model gets.
#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
fn the_next_turn_resumes_from_the_quantised_rows_in_place_on_a_card() {
    resume_from_rows_in_place(Some(0), KvQuant::Q8);
}

/// [`resume_from_rows_in_place`] with `sides` short requests that share nothing with the
/// conversation read and answered between its 2 turns.
/// The conversation's state is kept in host memory when `on_host`, on the cards otherwise.
/// With `cut_first`, the cache is cut back to the conversation's kept rows before them.
/// The short requests read as they would read cold.
/// The second turn still reads only its new tokens, and its logits are those of a cold read.
fn side_request_between_turns(
    ordinal: Option<usize>,
    kv: KvQuant,
    on_host: bool,
    sides: usize,
    cut_first: bool,
) {
    use crate::inference::engine::model_backend::{
        GenericBackend, ModelBackend, SNAPSHOT_ROOM_FOR_STATES_ONLY, SNAPSHOT_ROOM_HELD_BY_PREFILL,
    };
    struct Held;
    impl Drop for Held {
        fn drop(&mut self) {
            SNAPSHOT_ROOM_FOR_STATES_ONLY.with(|c| c.set(false));
            SNAPSHOT_ROOM_HELD_BY_PREFILL.with(|c| c.set(false));
        }
    }
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let tokens = ids(&v, "b.ids");
    let flat = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let b1 = tokens.len() / 2;
    let first = tokens.clone();
    let mut second = tokens[..b1].to_vec();
    second.extend(tokens[b1..].iter().rev());
    let side: Vec<u32> = tokens[1..10].iter().rev().copied().collect();
    assert_ne!(
        side[0], first[0],
        "the short request shares nothing with the conversation"
    );
    let answer = 4;

    let mut b = GenericBackend(toy_with(ordinal, kv));
    let dev = b.0.layers[0].cos.device();
    match on_host {
        true => SNAPSHOT_ROOM_HELD_BY_PREFILL.with(|c| c.set(true)),
        false => SNAPSHOT_ROOM_FOR_STATES_ONLY.with(|c| c.set(true)),
    }
    let _held = Held;
    let turn = |b: &mut GenericBackend, t: &[u32], boundary: usize| {
        crate::inference::engine::llm_engine::honest_reuse_start(b, 0, t);
        b.set_prefix_boundary(Some(boundary));
        let logits = b.try_restore_prefix(t).unwrap().expect("the turn is read");
        (flat(&logits), b.prefix_covered())
    };
    // A decode of `n` tokens after `t`, whose read ended on `logits`.
    let decode = |b: &mut GenericBackend, t: &[u32], logits: &[f32], n: usize| {
        let mut logits = logits.to_vec();
        for i in 0..n {
            let next = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap();
            let x = Tensor::from_vec(vec![next], (1, 1), &Device::Cpu)
                .unwrap()
                .to_device(&dev)
                .unwrap();
            logits = flat(&b.0.forward(&x, t.len() + i).unwrap());
        }
    };
    let (logits, covered) = turn(&mut b, &first, b1);
    assert_eq!(covered, 0, "a first turn is read whole");
    decode(&mut b, &first, &logits, answer);
    b.set_answer_tokens(answer);
    // A cache cut back to nothing but the conversation's kept rows, as a new placement leaves it.
    if cut_first {
        b.0.trim_kv_keeping_state_for(&second);
    }
    // `sides` different short requests, each read whole and answered, the last one `side`.
    let other: Vec<u32> = tokens[2..9].iter().map(|t| t ^ 1).collect();
    let mut warm_side = Vec::new();
    for t in [&other, &side].into_iter().skip(2 - sides) {
        let (logits, covered) = turn(&mut b, t, t.len() - 1);
        assert_eq!(covered, 0, "the short request is read whole");
        decode(&mut b, t, &logits, answer);
        warm_side = logits;
    }
    b.set_answer_tokens(0);
    let (warm2, covered) = turn(&mut b, &second, second.len() - 1);
    assert_eq!(covered, b1, "the second turn reads only its new tokens");

    let cold = |t: &[u32], cuts: &[usize]| {
        let mut m = toy_with(ordinal, kv);
        let dev = m.layers[0].cos.device();
        let mut at = 0;
        let mut out = Vec::new();
        for end in cuts.iter().copied().chain([t.len()]) {
            let x = Tensor::from_vec(t[at..end].to_vec(), (1, end - at), &Device::Cpu)
                .unwrap()
                .to_device(&dev)
                .unwrap();
            out = flat(&m.forward(&x, at).unwrap());
            at = end;
        }
        out
    };
    for (warm, cold) in [
        (warm_side, cold(&side, &[side.len() - 1])),
        (warm2, cold(&second, &[b1, second.len() - 1])),
    ] {
        let worst = max_diff(&warm, &cold);
        assert!(worst < 1e-3, "logits differ by {worst}");
    }
}

#[test]
fn a_short_request_between_turns_keeps_the_rows_in_place() {
    side_request_between_turns(None, KvQuant::Off, false, 1, false);
}

/// [`a_short_request_between_turns_keeps_the_rows_in_place`] after the cache was cut back to the
/// conversation's kept rows: the short request writes over none of them.
#[test]
fn a_short_request_after_a_cut_writes_over_no_kept_row() {
    side_request_between_turns(None, KvQuant::Off, false, 1, true);
}

/// [`a_short_request_between_turns_keeps_the_rows_in_place`] with the conversation's state kept
/// in host memory and 2 different short requests between its turns.
#[test]
fn a_short_request_between_turns_keeps_a_state_kept_on_the_host() {
    side_request_between_turns(None, KvQuant::Off, true, 2, false);
}

/// [`a_short_request_between_turns_keeps_the_rows_in_place`] on a card with the quantised cache
/// a served model gets.
#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
fn a_short_request_between_turns_keeps_the_quantised_rows_in_place_on_a_card() {
    side_request_between_turns(Some(0), KvQuant::Q8, false, 1, false);
}

/// Where a conversation's state stands when its model is placed again.
#[derive(Clone, Copy, Debug)]
enum KeptAt {
    /// Its recurrent states on the cards, its attention rows left in the cache.
    Cards,
    /// Its recurrent states in host memory, its attention rows left in the cache.
    Host,
    /// As `Cards`, after the read of the next turn failed for a new placement.
    FailedRead,
}

/// A conversation whose model is placed again between its 2 turns, after the first turn's
/// answer.
/// The state kept at the boundary goes to host memory with the rows it stands for, and the
/// model loaded in its place takes it back.
/// The second turn reads only its new tokens.
/// Its logits and the tokens decoded after them are those of the same conversation without the
/// new placement, bit for bit.
/// With `full_card`, the card has no room left beside the model when the state is copied to
/// the host: the copy takes none.
fn turn_after_a_new_placement(ordinal: Option<usize>, kv: KvQuant, at: KeptAt, full_card: bool) {
    use crate::inference::engine::model_backend::{
        GenericBackend, ModelBackend, SNAPSHOT_ROOM_FOR_STATES_ONLY, SNAPSHOT_ROOM_HELD_BY_PREFILL,
    };
    struct Held;
    impl Drop for Held {
        fn drop(&mut self) {
            SNAPSHOT_ROOM_FOR_STATES_ONLY.with(|c| c.set(false));
            SNAPSHOT_ROOM_HELD_BY_PREFILL.with(|c| c.set(false));
        }
    }
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let tokens = ids(&v, "b.ids");
    let bits = |t: &Tensor| -> Vec<u32> {
        t.flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    };
    // The boundary falls past the indexer's budget.
    let b1 = tokens.len() / 2;
    let first = tokens.clone();
    let mut second = tokens[..b1].to_vec();
    second.extend(tokens[b1..].iter().rev());
    let answer = 4;
    let _held = Held;
    match at {
        KeptAt::Cards | KeptAt::FailedRead => SNAPSHOT_ROOM_FOR_STATES_ONLY.with(|c| c.set(true)),
        KeptAt::Host => SNAPSHOT_ROOM_HELD_BY_PREFILL.with(|c| c.set(true)),
    }
    let turn = |b: &mut GenericBackend, t: &[u32], boundary: usize| {
        crate::inference::engine::llm_engine::honest_reuse_start(b, 0, t);
        b.set_prefix_boundary(Some(boundary));
        let logits = b.try_restore_prefix(t).unwrap().expect("the turn is read");
        (logits, b.prefix_covered())
    };
    // The greedy tokens of `n` steps after `t`, whose read ended on `logits`, and the logits of
    // the last step.
    let decode = |b: &mut GenericBackend, t: &[u32], logits: &Tensor, n: usize| {
        let dev = b.0.layers[0].cos.device();
        let mut logits = logits.clone();
        let mut out = Vec::new();
        for i in 0..n {
            let next = logits
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap();
            out.push(next);
            let x = Tensor::from_vec(vec![next], (1, 1), &Device::Cpu)
                .unwrap()
                .to_device(&dev)
                .unwrap();
            logits = b.0.forward(&x, t.len() + i).unwrap();
        }
        (out, bits(&logits))
    };
    let run = |placed_again: bool| {
        let mut b = GenericBackend(toy_with(ordinal, kv));
        let (logits, covered) = turn(&mut b, &first, b1);
        assert_eq!(covered, 0, "a first turn is read whole");
        decode(&mut b, &first, &logits, answer);
        if let KeptAt::FailedRead = at {
            b.0.trim_kv_keeping_state_for(&second);
        }
        if placed_again {
            let ballast = match full_card {
                true => fill_card(&b.0.layers[0].cos.device(), first.len()),
                false => Vec::new(),
            };
            let kept = b.0.take_kept_states();
            drop(ballast);
            assert_eq!(kept.len(), 1, "the state at the boundary is kept ({at:?})");
            assert_eq!(b.0.kv_snapshot_bytes(), 0, "the model keeps no state");
            drop(b);
            b = GenericBackend(toy_with(ordinal, kv));
            assert_eq!(b.0.adopt_kept_states(kept), 1);
        }
        let (logits, covered) = turn(&mut b, &second, second.len() - 1);
        assert_eq!(covered, b1, "the second turn reads only its new tokens");
        let (decoded, last) = decode(&mut b, &second, &logits, answer);
        (bits(&logits), decoded, last)
    };
    let (logits, decoded, last) = run(false);
    let (again, decoded_again, last_again) = run(true);
    assert!(logits == again, "the second turn's logits differ ({at:?})");
    assert_eq!(decoded, decoded_again, "the decoded tokens differ ({at:?})");
    assert!(last == last_again, "the last step's logits differ ({at:?})");
}

#[test]
fn a_turn_after_a_new_placement_takes_back_its_state_on_the_host() {
    for at in [KeptAt::Cards, KeptAt::Host, KeptAt::FailedRead] {
        turn_after_a_new_placement(None, KvQuant::Off, at, false);
    }
}

/// [`a_turn_after_a_new_placement_takes_back_its_state_on_the_host`] on a card with the
/// quantised cache a served model gets.
#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
fn a_turn_after_a_new_placement_takes_back_its_quantised_state_on_a_card() {
    for at in [KeptAt::Cards, KeptAt::Host, KeptAt::FailedRead] {
        turn_after_a_new_placement(Some(0), KvQuant::Q8, at, false);
    }
}

/// [`a_turn_after_a_new_placement_takes_back_its_quantised_state_on_a_card`] with the card
/// full when the state is copied to the host, as it is when the context runs out.
#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
fn a_state_copied_off_a_full_card_survives_a_new_placement() {
    for at in [KeptAt::Cards, KeptAt::Host] {
        turn_after_a_new_placement(Some(0), KvQuant::Q8, at, true);
    }
}

/// Buffers that take what `card` has free, down to its smallest pieces.
/// A copy of the rows of `positions` positions of one KV head then finds no room there.
#[cfg(feature = "gpu")]
fn fill_card(card: &Device, positions: usize) -> Vec<Tensor> {
    crate::inference::place::ladder::release_pools();
    let mut held = Vec::new();
    let mut size = 1usize << 40;
    while size >= 64 {
        match Tensor::zeros_on((size,), DType::U8, card) {
            Ok(t) => held.push(t),
            Err(_) => size /= 2,
        }
    }
    assert!(
        Tensor::zeros_on((positions * 2,), DType::U8, card).is_err(),
        "the card still has room for a head's rows"
    );
    held
}

#[cfg(not(feature = "gpu"))]
fn fill_card(_card: &Device, _positions: usize) -> Vec<Tensor> {
    Vec::new()
}

/// A prompt read layer by layer on a card, the rows of several chunks going through each
/// feed-forward together, gives the logits of its chunks read one after the other.
#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
fn a_prompt_read_layer_by_layer_on_a_card_groups_its_feed_forwards() {
    let vocab = toy_vocab();
    let prompt: Vec<u32> = (0..26u32).map(|i| (i * 7 + 2) % vocab as u32).collect();
    let ids = |v: &[u32]| Tensor::from_vec(v.to_vec(), (1usize, v.len()), &Device::Cpu).unwrap();
    let row = |t: Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    for chunk in [5usize, 9] {
        let mut by_chunk = toy_with(Some(0), KvQuant::Off);
        let mut want = None;
        let mut off = 0;
        while off < prompt.len() {
            let n = chunk.min(prompt.len() - off);
            want = Some(by_chunk.forward(&ids(&prompt[off..off + n]), off).unwrap());
            off += n;
        }
        let want = row(want.unwrap());
        let mut by_layer = toy_with(Some(0), KvQuant::Off);
        super::hetero::FFN_GROUP_ROWS.with(|g| g.set(Some(2 * chunk)));
        let got = by_layer.forward_prefill_layer_major(&ids(&prompt), 0, chunk);
        super::hetero::FFN_GROUP_ROWS.with(|g| g.set(None));
        let got = row(got.unwrap());
        within_rounding(
            &got,
            &want,
            scale_of(&want),
            vocab,
            &format!("chunk {chunk}"),
        );
    }
}

#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
fn the_toy_on_a_card_gives_the_logits_of_the_host() {
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let mut host = toy();
    let mut card = toy_on(Some(0));
    for tag in ["a", "b"] {
        let tokens = ids(&v, &format!("{tag}.ids"));
        let input = Tensor::from_vec(tokens.clone(), (1, tokens.len()), &Device::Cpu).unwrap();
        let on_host = host
            .forward_all(&input, 0)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let input_card = input.to_device(&card.layers[0].cos.device()).unwrap();
        let on_card = card
            .forward_all(&input_card, 0)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let want = f32s(&v, &format!("{tag}.logits"));
        within_rounding(
            &on_card,
            &want,
            scale_of(&want),
            want.len() / tokens.len(),
            &format!("card {tag} against the reference"),
        );
        eprintln!(
            "prompt {tag}: card against host {}",
            max_diff(&on_card, &on_host)
        );
    }
}

/// A card decodes the prompt one token at a time, its indexed layers on the card, and gives the
/// reference's logits at every position.
#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
fn a_card_decoding_one_token_at_a_time_gives_the_logits_of_the_whole_prompt() {
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let mut model = toy_on(Some(0));
    let card = model.layers[0].cos.device();
    let tokens = ids(&v, "b.ids");
    let want = f32s(&v, "b.logits");
    let vocab = want.len() / tokens.len();
    assert!(model.layers[3].indexed_on_card());
    for (i, t) in tokens.iter().enumerate() {
        let input = Tensor::from_vec(vec![*t], (1, 1), &card).unwrap();
        let got = model.forward(&input, i).unwrap();
        let got = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        within_rounding(
            &got,
            &want[i * vocab..(i + 1) * vocab],
            scale_of(&want),
            vocab,
            &format!("position {i}"),
        );
    }
}

/// A dense attention whose rotation covers part of the head decodes on a card, its cache in Q8,
/// as it does on the host.
#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
fn a_card_decoding_a_partly_rotated_dense_attention_matches_the_host() {
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let dense = |mut m: GenericHeteroTransformer| {
        for l in &mut m.layers {
            l.sparse = None;
        }
        m
    };
    let mut host = dense(toy());
    let mut card_model = dense(toy_with(Some(0), KvQuant::Q8));
    let card = card_model.layers[0].cos.device();
    let rotated = card_model.layers.iter().find(|l| l.attends()).unwrap();
    assert!(rotated.rope_dim > 0 && rotated.rope_dim < rotated.head_dim);
    let tokens = ids(&v, "b.ids");
    for (i, t) in tokens.iter().enumerate() {
        let want = host
            .forward(
                &Tensor::from_vec(vec![*t], (1, 1), &Device::Cpu).unwrap(),
                i,
            )
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let got = card_model
            .forward(&Tensor::from_vec(vec![*t], (1, 1), &card).unwrap(), i)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        within_rounding(
            &got,
            &want,
            scale_of(&want),
            want.len(),
            &format!("position {i}"),
        );
    }
}

#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
fn the_fused_card_stages_match_the_tensor_ops() {
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let model = toy_on(Some(0));
    let card = model.layers[0].cos.device();
    let n = ids(&v, "b.ids").len();
    let r = Tensor::from_vec(f32s(&v, "b.layer1_out"), (1, n, 256), &Device::Cpu)
        .unwrap()
        .to_device(&card)
        .unwrap();
    let hc = model.layers[1].hyper.as_ref().unwrap();
    let flat = |t: &Tensor| {
        t.to_device(&Device::Cpu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    let (mixed_ref, inj_ref) = hc.attn.mix(&r).unwrap();
    let xn = hc.attn.normed_on_card(&r).unwrap();
    let (mixed, inj_raw) = hc.attn.mix_on_card(&xn, false).unwrap();
    assert!(
        max_diff(&flat(&mixed), &flat(&mixed_ref)) < 1e-4,
        "the sublayer input"
    );
    let (s, d) = (hc.attn.streams(), hc.attn.dim());
    let weights = (crate::tensor::ops::sigmoid(&(inj_raw.clone().unwrap() / s as f64).unwrap())
        .unwrap()
        * 2.0)
        .unwrap();
    assert!(
        max_diff(&flat(&weights), &flat(&inj_ref.clone().unwrap())) < 1e-5,
        "the write-back weights"
    );
    // the write-back and the next norm, against the tensor ops
    let out = (mixed_ref.clone() * 0.5).unwrap();
    let want = super::hyper::combine(&r, &out, &inj_ref.unwrap()).unwrap();
    let want_norm = super::hyper::grouped_rms(&want, hc.ffn.norm_params().0, s, d, 1e-6).unwrap();
    let (got, got_norm) =
        super::hyper::combine_on_card(&r, &out, &inj_raw.unwrap(), Some(&hc.ffn), s, d).unwrap();
    assert!(max_diff(&flat(&got), &flat(&want)) < 1e-5, "the write-back");
    assert!(
        max_diff(&flat(&got_norm.unwrap()), &flat(&want_norm)) < 1e-4,
        "the next norm"
    );
    // an F16 sublayer output
    let (f16_in, _) = hc.attn.mix_on_card(&xn, true).unwrap();
    assert_eq!(f16_in.dtype(), DType::F16);
    assert!(
        max_diff(&flat(&f16_in), &flat(&mixed_ref)) < 5e-3,
        "the F16 sublayer input"
    );
}

/// The mixer of a decode step runs as two launches for one row and for a short batch, and gives
/// what the tensor ops give; a longer chunk takes the stage-by-stage chain and gives it too.
#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
fn the_fused_mixer_matches_the_tensor_ops_for_a_decode_step() {
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let model = toy_on(Some(0));
    let card = model.layers[0].cos.device();
    let n = ids(&v, "b.ids").len();
    let r = Tensor::from_vec(f32s(&v, "b.layer1_out"), (1, n, 256), &Device::Cpu)
        .unwrap()
        .to_device(&card)
        .unwrap();
    let hc = model.layers[1].hyper.as_ref().unwrap();
    let flat = |t: &Tensor| {
        t.to_device(&Device::Cpu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    for rows in [1, 3, n] {
        let r = r.narrow(1, 0, rows).unwrap();
        let (want, want_inj) = hc.attn.mix(&r).unwrap();
        let xn = hc.attn.normed_on_card(&r).unwrap();
        let (got, got_inj) = hc.attn.mix_on_card(&xn, false).unwrap();
        assert!(
            max_diff(&flat(&got), &flat(&want)) < 1e-4,
            "{rows} rows: input"
        );
        let s = hc.attn.streams() as f64;
        let weights =
            (crate::tensor::ops::sigmoid(&(got_inj.unwrap() / s).unwrap()).unwrap() * 2.0).unwrap();
        assert!(
            max_diff(&flat(&weights), &flat(&want_inj.unwrap())) < 1e-5,
            "{rows} rows: write-back weights"
        );
    }
    let (down, up) = (hc.attn.down_dense().unwrap(), hc.attn.up_dense().unwrap());
    let (down, up) = (&down, &up);
    let xn = hc.attn.normed_on_card(&r.narrow(1, 0, 1).unwrap()).unwrap();
    let fused = crate::inference::moe_cuda::hc_mix_fused(
        &xn,
        down,
        up,
        None,
        hc.attn.streams(),
        hc.attn.dim(),
        false,
    )
    .unwrap();
    assert!(
        fused.is_some_and(|(_, inj)| inj.is_none()),
        "one row takes the launches"
    );
    let long = hc.attn.normed_on_card(&r).unwrap();
    let past = crate::inference::moe_cuda::hc_mix_fused(
        &long,
        down,
        up,
        None,
        hc.attn.streams(),
        hc.attn.dim(),
        false,
    )
    .unwrap();
    assert_eq!(
        past.is_some(),
        n <= crate::inference::moe_cuda::FUSED_MIX_MAX_ROWS
    );
}

/// The mixer launches read half-precision weights and give what they give on the same weights
/// held in single precision, when the values are exact in the narrower format.
#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
fn the_fused_mixer_reads_half_weights_like_single_ones() {
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let model = toy_on(Some(0));
    let card = model.layers[0].cos.device();
    let n = ids(&v, "b.ids").len();
    let r = Tensor::from_vec(f32s(&v, "b.layer1_out"), (1, n, 256), &Device::Cpu)
        .unwrap()
        .to_device(&card)
        .unwrap();
    let hc = model.layers[1].hyper.as_ref().unwrap();
    let streams = hc.attn.streams();
    let dim = hc.attn.dim();
    let round = |t: &Tensor| {
        let half = t.to_dtype(DType::F16).unwrap();
        (half.to_dtype(DType::F32).unwrap(), half)
    };
    let (down32, down16) = round(&hc.attn.down_dense().unwrap());
    let (up32, up16) = round(&hc.attn.up_dense().unwrap());
    let flat = |t: &Tensor| {
        t.to_device(&Device::Cpu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    for rows in [1, 3] {
        let xn = hc
            .attn
            .normed_on_card(&r.narrow(1, 0, rows).unwrap())
            .unwrap();
        let mix = |down: &Tensor, up: &Tensor| {
            crate::inference::moe_cuda::hc_mix_fused(&xn, down, up, None, streams, dim, true)
                .unwrap()
                .expect("the launches take these weights")
                .0
        };
        let want = flat(&mix(&down32, &up32));
        let got = flat(&mix(&down16, &up16));
        assert!(max_diff(&got, &want) < 1e-3, "{rows} rows");
    }
}

/// The mixer launches read int8 rows with a scale for each group of values and give what they
/// give on the same weights widened to single precision.
#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
fn the_fused_mixer_reads_int8_rows_like_the_widened_weights() {
    use crate::inference::moe_cuda::{hc_mix_fused_over, MixWeight};
    let Ok(card) = Device::new_cuda(0) else {
        return;
    };
    let (streams, dim, rank) = (2usize, 64usize, 64usize);
    let k = streams * dim;
    // Weights of a mixer's shapes and a spread of magnitudes, from a fixed generator.
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    let mut matrix = |n: usize, m: usize| {
        let data: Vec<f32> = (0..n * m)
            .map(|i| next() * (1.0 + (i % 7) as f32))
            .collect();
        Tensor::from_vec(data, (n, m), &Device::Cpu)
            .unwrap()
            .to_device(&card)
            .unwrap()
    };
    let (down, up) = (matrix(rank, k), matrix(k, rank));
    let (qd, sd) = hyper::int8_rows(&down, &down.device())
        .unwrap()
        .expect("within the tolerance");
    let (qu, su) = hyper::int8_rows(&up, &up.device())
        .unwrap()
        .expect("within the tolerance");
    // What the rows widen to is what the launches must reproduce.
    let widen =
        |q: &Tensor, s: &Tensor| crate::inference::moe_cuda::hc_dequant(q, s, true).unwrap();
    let (down_w, up_w) = (widen(&qd, &sd), widen(&qu, &su));
    let flat = |t: &Tensor| {
        t.to_device(&Device::Cpu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    for rows in [1usize, 3] {
        let data: Vec<f32> = (0..rows * k).map(|_| next()).collect();
        let xn = Tensor::from_vec(data, (rows, k), &Device::Cpu)
            .unwrap()
            .to_device(&card)
            .unwrap();
        let want = hc_mix_fused_over(
            &xn,
            MixWeight::Dense(&down_w),
            MixWeight::Dense(&up_w),
            None,
            streams,
            dim,
            false,
        )
        .unwrap()
        .expect("the launches take these weights")
        .0;
        let got = hc_mix_fused_over(
            &xn,
            MixWeight::Int8 { q: &qd, scale: &sd },
            MixWeight::Int8 { q: &qu, scale: &su },
            None,
            streams,
            dim,
            false,
        )
        .unwrap()
        .expect("the launches take int8 rows")
        .0;
        assert!(max_diff(&flat(&got), &flat(&want)) < 1e-4, "{rows} rows");
    }
}

/// A mixer handed more rows than its block works on them block by block and gives, row for row,
/// what it gives when it takes them all at once: every operation of the mixer is per row.
#[test]
fn a_mixer_blocked_over_its_rows_matches_the_whole() {
    let m = toy();
    let hc = m.layers[0].hyper.as_ref().expect("a wide layer");
    let wide = m.config.hyper.unwrap().streams * m.config.embedding_length;
    let rows = 2 * hyper::mixer_block_rows() + 37;
    let data: Vec<f32> = (0..rows * wide)
        .map(|i| (((i * 2654435761usize) >> 7) % 2001) as f32 / 1000.0 - 1.0)
        .collect();
    let r = Tensor::from_vec(data, (1, rows, wide), &Device::Cpu).unwrap();
    let (blocked, inj_b) = hc.attn.mix(&r).unwrap();
    let (whole, inj_w) = hc.attn.mix_traced(&r, |_, _| {}).unwrap();
    let flat = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert_eq!(flat(&blocked), flat(&whole));
    assert_eq!(flat(&inj_b.unwrap()), flat(&inj_w.unwrap()));
}

/// A wide model's prefill row before a forward grows with the streams and the routed experts,
/// and the plan keeps room for the rows that give each expert a full tile.
#[test]
fn the_wide_prefill_row_follows_the_model() {
    use crate::inference::engine::model_backend::{
        reserved_chunk_rows, row_bytes_before_a_forward, LayerRow, PrefillShape,
    };
    let plain = LayerRow {
        hidden: 2560,
        streams: 4,
        attention: 7168,
        ffn: 0,
        experts: None,
        ngram: 0,
    };
    let routed = LayerRow {
        experts: Some((160, 10, 640)),
        ..plain
    };
    let wider = LayerRow {
        streams: 8,
        ..plain
    };
    assert!(row_bytes_before_a_forward(&wider) > row_bytes_before_a_forward(&plain));
    assert!(row_bytes_before_a_forward(&routed) > row_bytes_before_a_forward(&plain));
    assert_eq!(
        PrefillShape::before_a_forward(&routed).reserve_rows,
        reserved_chunk_rows(Some((160, 10)))
    );
    assert!(
        PrefillShape::before_a_forward(&routed).reserve_rows
            > PrefillShape::before_a_forward(&plain).reserve_rows
    );
}

/// A prefill pinned at the whole prompt, at a divisor of its length and at a size that leaves a
/// short last chunk gives the logits of the unchunked reference at every position.
#[test]
fn a_prefill_at_any_pinned_chunk_gives_the_unchunked_logits() {
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let tokens = ids(&v, "b.ids");
    let want = f32s(&v, "b.logits");
    let n = tokens.len();
    let vocab = want.len() / n;
    let divisor = (2..n)
        .find(|d| n.is_multiple_of(*d) && n / d > 1)
        .unwrap_or(1);
    let ragged = (2..n)
        .rev()
        .find(|c| !n.is_multiple_of(*c) && n.div_ceil(*c) > 1)
        .unwrap_or(1);
    for chunk in [n, n / divisor, ragged] {
        let mut model = toy();
        let mut at = 0;
        while at < n {
            let len = chunk.min(n - at);
            let input =
                Tensor::from_vec(tokens[at..at + len].to_vec(), (1, len), &Device::Cpu).unwrap();
            let got = model.forward_all(&input, at).unwrap();
            let got = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            within_rounding(
                &got,
                &want[at * vocab..(at + len) * vocab],
                scale_of(&want),
                vocab,
                &format!("chunk {chunk} at {at}"),
            );
            at += len;
        }
    }
}

/// The host's selected attention of an indexed layer for the decoded token `x` at `pos`: the
/// indexer's selection on the host, the attention over the kept tokens.
#[cfg(feature = "gpu")]
fn host_attention(layer: &mut GenericTransformerLayer, x: &Tensor, pos: usize) -> Tensor {
    let selection = layer
        .sparse
        .as_mut()
        .unwrap()
        .observe(x, pos)
        .unwrap()
        .expect("past the indexer's budget");
    layer.attend_selected(x, pos, &selection).unwrap()
}

/// The selected attention of a prompt chunk on a card reduces at the precision of its level.
/// Over an F16 cache on both, the reference level gives what the host gives, to the rounding of
/// IEEE F32 sums.
/// The reduced level gives it to the rounding of TF32 products.
#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
fn a_prompt_on_the_card_attends_at_the_precision_of_its_level() {
    if crate::inference::place::device_probe::card_count() == 0 {
        return;
    }
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let n = ids(&v, "b.ids").len();
    let mixed = f32s(&v, "b.layer3_attn_hc_mixed");
    let width = mixed.len() / n;
    // Each row keeps the even positions before it, and itself.
    let selection: Vec<Vec<u32>> = (0..n as u32)
        .map(|i| (0..=i).filter(|t| t % 2 == 0 || *t == i).collect())
        .collect();
    let attend = |ordinal: Option<usize>, reduced: Option<bool>| -> Vec<f32> {
        let mut model = toy_with(ordinal, KvQuant::Off);
        model.layers[3].kv_f16 = true;
        let dev = model.layers[0].cos.device();
        let x = Tensor::from_vec(mixed.clone(), (1, n, width), &dev).unwrap();
        let _level = reduced.map(crate::tensor::cuda::GemmScope::enter);
        model.layers[3]
            .attend_selected(&x, 0, &selection)
            .unwrap()
            .to_device(&Device::Cpu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    let host = attend(None, None);
    let exact = attend(Some(0), Some(false));
    let reduced = attend(Some(0), Some(true));
    let scale = scale_of(&host);
    let (d_exact, d_reduced) = (max_diff(&exact, &host), max_diff(&reduced, &host));
    assert!(
        d_exact < 1e-5 * scale,
        "the reference level differs from the host by {d_exact} on a scale of {scale}"
    );
    assert!(
        d_reduced < 1e-2 * scale,
        "the reduced level differs from the host by {d_reduced} on a scale of {scale}"
    );
}

/// A decoded token of an indexed layer on a card runs on the card, eagerly: it gives what the host's
/// selected attention gives at every position, and leaves the host's counters where the host's
/// own steps would.
#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
fn an_indexed_layer_decodes_on_the_card_as_the_host_does() {
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let tokens = ids(&v, "b.ids");
    let mixed = f32s(&v, "b.layer3_attn_hc_mixed");
    let width = mixed.len() / tokens.len();
    let split = tokens.len() - 6;
    let mut host = toy_with(Some(0), KvQuant::Q8);
    let mut card = toy_with(Some(0), KvQuant::Q8);
    assert!(card.layers[3].indexed_on_card());
    let dev = host.layers[0].cos.device();
    let row = |p: usize| {
        Tensor::from_vec(
            mixed[p * width..(p + 1) * width].to_vec(),
            (1, 1, width),
            &dev,
        )
        .unwrap()
    };
    let flat = |t: &Tensor| {
        t.to_device(&Device::Cpu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    let prefill = Tensor::from_vec(tokens[..split].to_vec(), (1, split), &dev).unwrap();
    host.forward(&prefill, 0).unwrap();
    card.forward(&prefill, 0).unwrap();
    for p in split..tokens.len() {
        let want = flat(&host_attention(&mut host.layers[3], &row(p), p));
        let got = flat(&card.layers[3].wide_attention(&row(p), None, p).unwrap());
        let d = max_diff(&got, &want);
        assert!(
            d < 1e-2 * scale_of(&want),
            "position {p}: differs by {d} on a scale of {}",
            scale_of(&want)
        );
        assert_eq!(card.layers[3].kv_cache.current_seq_len(), p + 1);
    }
    // The host takes over from the card where the card made the tokens.
    let next = tokens.len();
    let x = row(next - 1);
    let from_host = flat(&host_attention(&mut host.layers[3], &x, next));
    let sparse = card.layers[3].sparse.as_mut().unwrap();
    assert!(sparse.observe(&x, next).unwrap().is_some());
    assert_eq!(sparse.len(), next + 1);
    assert!(from_host.iter().all(|v| v.is_finite()));
}

/// The attention of an indexed layer, recorded once against the buffers of its decode step, gives
/// at every later position what the host's selected attention gives: the indexer on the card
/// holds the tokens, selects and attends, and the caches the two keep agree afterwards.
#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
fn a_recorded_indexed_attention_replays_at_every_position() {
    use crate::tensor::cuda_ext;
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let tokens = ids(&v, "b.ids");
    let mixed = f32s(&v, "b.layer3_attn_hc_mixed");
    let width = mixed.len() / tokens.len();
    let split = tokens.len() - 6;
    // A layer records only where its router chooses on the card.
    let toy = toy_routed_on_card();
    let mut eager = toy_at(&toy, Some(0), KvQuant::Q8);
    let mut stepped = toy_at(&toy, Some(0), KvQuant::Q8);
    assert!(
        stepped.layer_captured(3),
        "{:?}",
        stepped.layer_eager_reason(3)
    );
    let card = eager.layers[0].cos.device();
    let row = |p: usize| {
        Tensor::from_vec(
            mixed[p * width..(p + 1) * width].to_vec(),
            (1, 1, width),
            &card,
        )
        .unwrap()
    };
    let flat = |t: &Tensor| {
        t.to_device(&Device::Cpu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    let prefill = Tensor::from_vec(tokens[..split].to_vec(), (1, split), &card).unwrap();
    eager.forward(&prefill, 0).unwrap();
    stepped.forward(&prefill, 0).unwrap();

    let input = row(split).force_contiguous().unwrap();
    let out = Tensor::zeros_on((1, 1, width), DType::F32, &card).unwrap();
    let stream = stepped.cuda_stream().unwrap();
    let mut graph: Option<cuda_ext::CapturedGraph> = None;
    for p in split..tokens.len() {
        let want = flat(&host_attention(&mut eager.layers[3], &row(p), p));
        stepped.update_graph_state(p).unwrap();
        input.slice_set(&row(p), 0, 0).unwrap();
        if graph.is_none() {
            stream.synchronize().unwrap();
            cuda_ext::begin_capture(&stream).unwrap();
            {
                // What the step makes is freed inside the recording, the answer kept apart.
                let _step = graph::GraphStep::enter();
                let y = stepped.layers[3].forward_sparse_graph(&input).unwrap();
                out.slice_set(&y, 0, 0).unwrap();
            }
            graph = Some(cuda_ext::end_capture(&stream).unwrap().unwrap());
            stream.synchronize().unwrap();
            crate::tensor::cuda::trim_pool(stream.context().ordinal());
            graph.as_ref().unwrap().upload().unwrap();
            stepped.sync_kv_len_for_graph(p);
        }
        graph.as_ref().unwrap().launch().unwrap();
        stream.synchronize().unwrap();
        stepped.sync_kv_len_for_graph(p + 1);
        let got = flat(&out);
        let d = max_diff(&got, &want);
        assert!(
            d < 1e-2 * scale_of(&want),
            "position {p}: differs by {d} on a scale of {}",
            scale_of(&want)
        );
    }
    let on_card = stepped.layers[3]
        .sparse
        .as_ref()
        .unwrap()
        .snapshot_cache()
        .unwrap();
    let on_host = eager.layers[3]
        .sparse
        .as_ref()
        .unwrap()
        .snapshot_cache()
        .unwrap();
    assert_eq!(on_card.len(), tokens.len());
    assert_eq!(on_card.len(), on_host.len());
}

/// A verify of drafted rows that keeps only some of them leaves the model where decoding the kept
/// rows one at a time would: the logits of what follows are the reference's, whether the verify
/// kept every row, some, or just the first.
#[test]
fn a_verify_cut_back_to_the_rows_kept_leaves_the_state_of_decoding_them() {
    verify_cut_back(None, KvQuant::Off);
}

/// [`a_verify_cut_back_to_the_rows_kept_leaves_the_state_of_decoding_them`] on a card.
#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
fn a_verify_cut_back_on_a_card_leaves_the_state_of_decoding_the_kept_rows() {
    verify_cut_back(Some(0), KvQuant::Off);
}

/// The same with the quantised cache a served model gets.
#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
fn a_verify_cut_back_on_a_card_with_a_quantised_cache_leaves_the_decoded_state() {
    verify_cut_back(Some(0), KvQuant::Q8);
}

/// Several verifies in a row, each keeping a different number of its rows, leave the model where
/// decoding the kept tokens one at a time would: the cut-back of one round is not undone, or
/// compounded, by the next.
#[test]
fn verifies_that_follow_each_other_keep_the_state_of_decoding() {
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let tokens = ids(&v, "b.ids");
    let dev = Device::Cpu;
    let step = |m: &mut GenericHeteroTransformer, t: u32, at: usize| -> Vec<f32> {
        let input = Tensor::from_vec(vec![t], (1, 1), &dev).unwrap();
        m.forward(&input, at)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    let mut reference = toy();
    let want: Vec<Vec<f32>> = tokens
        .iter()
        .enumerate()
        .map(|(i, t)| step(&mut reference, *t, i))
        .collect();
    let scale = want.iter().map(|r| scale_of(r)).fold(0f32, f32::max);
    let vocab = want[0].len();
    let mut m = toy();
    for (i, t) in tokens[..2].iter().enumerate() {
        step(&mut m, *t, i);
    }
    let mut pos = 2usize;
    for (rows, kept) in [(3usize, 2usize), (3, 1), (2, 2), (3, 3), (2, 1)] {
        if pos + rows >= tokens.len() {
            break;
        }
        let batch = Tensor::from_vec(tokens[pos..pos + rows].to_vec(), (1, rows), &dev).unwrap();
        let got = m.forward_all(&batch, pos).unwrap();
        let got = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        for r in 0..rows {
            let d = max_diff(&got[r * vocab..(r + 1) * vocab], &want[pos + r]);
            assert!(d < 1e-3 * scale, "pos {pos}: verify row {r} differs by {d}");
        }
        if kept < rows {
            m.trim_kv(pos + kept);
        }
        pos += kept;
    }
    assert!(pos > 6, "the chain ran through several rounds");
}

/// A verify of a few rows through the recorded window gives the logits of decoding them one
/// by one, eagerly and replayed from a graph, and a cut back to the rows kept leaves the state
/// of decoding those rows alone.
#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
fn a_recorded_verify_window_matches_the_decoded_rows_and_cuts_back() {
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let tokens = ids(&v, "b.ids");
    let toy = || toy_on(Some(0));
    let dev = toy().layers[0].cos.device();
    let step = |m: &mut GenericHeteroTransformer, t: u32, at: usize| -> Vec<f32> {
        let input = Tensor::from_vec(vec![t], (1, 1), &dev).unwrap();
        m.forward(&input, at)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    let mut reference = toy();
    let want: Vec<Vec<f32>> = tokens
        .iter()
        .enumerate()
        .map(|(i, t)| step(&mut reference, *t, i))
        .collect();
    let scale = want.iter().map(|r| scale_of(r)).fold(0f32, f32::max);
    let vocab = want[0].len();
    let top = |row: &[f32]| {
        row.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
    };
    let rows_of = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let stream = crate::tensor::cuda_ext::stream_of(&dev).unwrap();
    for (prefix, rows, kept) in [(3usize, 4usize, 2usize), (2, 3, 1), (4, 3, 3)] {
        let mut m = toy();
        for (i, t) in tokens[..prefix].iter().enumerate() {
            step(&mut m, *t, i);
        }
        if let Some(why) = m.verify_window_block() {
            eprintln!("skipping: the toy records no verify ({why})");
            return;
        }
        assert!(
            m.verify_window_rows() >= rows,
            "the toy on a card records a verify of {rows} rows"
        );
        let window = tokens[prefix..prefix + rows].to_vec();
        // Eagerly: the kernels of the recorded window, run at once.
        m.verify_window_prepare(prefix, &window).unwrap();
        let eager = rows_of(&m.forward_verify_window(rows).unwrap());
        stream.synchronize().unwrap();
        for r in 0..rows {
            let row = &eager[r * vocab..(r + 1) * vocab];
            let d = max_diff(row, &want[prefix + r]);
            assert!(d < QUANTISED_SLACK * scale, "eager row {r} differs by {d}");
            assert_eq!(
                top(row),
                top(&want[prefix + r]),
                "eager row {r} names another token"
            );
        }
        // Back to before the rows, recorded, and replayed: the same logits.
        m.verify_window_settle(0).unwrap();
        m.verify_window_prepare(prefix, &window).unwrap();
        stream.synchronize().unwrap();
        crate::tensor::cuda_ext::begin_capture(&stream).unwrap();
        let logits = m.forward_verify_window(rows).unwrap();
        let graph = crate::tensor::cuda_ext::end_capture(&stream)
            .unwrap()
            .expect("a window records kernels");
        graph.launch().unwrap();
        stream.synchronize().unwrap();
        let replayed = rows_of(&logits);
        for r in 0..rows {
            let d = max_diff(
                &replayed[r * vocab..(r + 1) * vocab],
                &eager[r * vocab..(r + 1) * vocab],
            );
            assert!(
                d < 1e-3 * scale,
                "replayed row {r} differs from the eager one by {d}"
            );
        }
        // Cut back to the rows kept: decoding goes on as if those rows alone had been decoded.
        m.verify_window_settle(kept).unwrap();
        let mut alone = toy();
        for (i, t) in tokens[..prefix + kept].iter().enumerate() {
            step(&mut alone, *t, i);
        }
        for i in prefix + kept..prefix + kept + 2 {
            let (got, want_alone) = (step(&mut m, tokens[i], i), step(&mut alone, tokens[i], i));
            let d = max_diff(&got, &want_alone);
            assert!(
                d < QUANTISED_SLACK * scale,
                "prefix {prefix}, {rows} rows, {kept} kept: position {i} differs by {d}"
            );
            assert_eq!(
                top(&got),
                top(&want_alone),
                "position {i} names another token"
            );
        }
    }
}

fn verify_cut_back(ordinal: Option<usize>, kv: KvQuant) {
    let toy = || toy_with(ordinal, kv);
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let tokens = ids(&v, "b.ids");
    let dev = toy().layers[0].cos.device();
    let step = |m: &mut GenericHeteroTransformer, t: u32, at: usize| -> Vec<f32> {
        let input = Tensor::from_vec(vec![t], (1, 1), &dev).unwrap();
        m.forward(&input, at)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    let mut reference = toy();
    assert!(reference.is_recurrent(), "the toy has a recurrent layer");
    let want: Vec<Vec<f32>> = tokens
        .iter()
        .enumerate()
        .map(|(i, t)| step(&mut reference, *t, i))
        .collect();
    let scale = want.iter().map(|r| scale_of(r)).fold(0f32, f32::max);
    // A card's rows of a verify come from the batched kernels, so they agree with the decoded
    // rows to the rounding of the half-width carriers, not to the bit. What is held to the bit
    // there is the state the cut leaves: it is the one a verify of the kept rows alone makes.
    let verify_slack = if ordinal.is_some() {
        QUANTISED_SLACK
    } else {
        1e-3
    };
    let n = tokens.len();
    // A verify taken back whole, none of its rows kept, leaves the state before it.
    for (prefix, rows, kept) in [
        (3usize, 4usize, 1usize),
        (3, 4, 2),
        (2, 5, 4),
        (4, 3, 3),
        (3, 4, 0),
    ] {
        assert!(prefix + rows + 1 < n, "the toy's prompt is long enough");
        let mut m = toy();
        for (i, t) in tokens[..prefix].iter().enumerate() {
            step(&mut m, *t, i);
        }
        let batch =
            Tensor::from_vec(tokens[prefix..prefix + rows].to_vec(), (1, rows), &dev).unwrap();
        let got = m.forward_all(&batch, prefix).unwrap();
        let got = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let vocab = want[0].len();
        let mut noise = 0f32;
        for r in 0..rows {
            let d = max_diff(&got[r * vocab..(r + 1) * vocab], &want[prefix + r]);
            assert!(d < verify_slack * scale, "verify row {r} differs by {d}");
            noise = noise.max(d);
            let top = |row: &[f32]| {
                row.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i)
            };
            assert_eq!(
                top(&got[r * vocab..(r + 1) * vocab]),
                top(&want[prefix + r]),
                "verify row {r} names another token than the decoded row"
            );
        }
        if kept < rows {
            m.trim_kv(prefix + kept);
        }
        // What decoding goes on to give: the decoded rows' own logits on the host, and on a
        // card those after a verify of the kept rows alone.
        let follow: Vec<Vec<f32>> = if ordinal.is_some() {
            let mut alone = toy();
            for (i, t) in tokens[..prefix].iter().enumerate() {
                step(&mut alone, *t, i);
            }
            if kept > 0 {
                let kept_rows =
                    Tensor::from_vec(tokens[prefix..prefix + kept].to_vec(), (1, kept), &dev)
                        .unwrap();
                alone.forward_all(&kept_rows, prefix).unwrap();
            }
            (prefix + kept..prefix + kept + 2)
                .map(|i| step(&mut alone, tokens[i], i))
                .collect()
        } else {
            want[prefix + kept..prefix + kept + 2].to_vec()
        };
        for (j, i) in (prefix + kept..prefix + kept + 2).enumerate() {
            let d = max_diff(&step(&mut m, tokens[i], i), &follow[j]);
            // The kept rows' keys and values came from the batched kernels: the state they leave
            // is as far from the alone one as the batched rows are from the decoded ones.
            assert!(
                d < (1e-3 * scale).max(1.5 * noise),
                "prefix {prefix}, {rows} rows, {kept} kept: position {i} differs by {d} (noise {noise})"
            );
        }
    }
}

/// The toy with a draft head: its layer the indexed attention layer of a second copy, the
/// projections fixed smooth matrices, the output mixer the second copy's.
pub(super) fn toy_with_head() -> GenericHeteroTransformer {
    use crate::tensor::layer::RmsNorm;
    use crate::tensor::quantized::{GgmlDType, QTensor};
    let mut m = toy();
    let mut donor = toy();
    let at = donor
        .layers
        .iter()
        .position(|l| l.sparse.is_some())
        .unwrap();
    let layer = donor.layers.remove(at);
    let layer_dev = donor.layer_devs.remove(at);
    let mixer = donor.output_hyper.take().unwrap();
    let (streams, dim) = (mixer.streams(), mixer.dim());
    let eps = m.config.rms_norm_eps;
    let dev = Device::Cpu;
    let proj = |seed: f32| {
        let w: Vec<f32> = (0..dim * dim)
            .map(|i| (i as f32 * 0.37 + seed).sin() * 0.2)
            .collect();
        let t = Tensor::from_vec(w, (dim, dim), &dev).unwrap();
        QMatMul::from_qtensor(QTensor::quantize(&t, GgmlDType::F32).unwrap()).unwrap()
    };
    m.draft = Some(draft_head::DraftHead {
        layer,
        layer_dev,
        norm_embedding: RmsNorm::from_tensor(Tensor::ones(dim, DType::F32, &dev).unwrap(), eps),
        hidden_gamma: Tensor::ones(streams * dim, DType::F32, &dev).unwrap(),
        fc_embedding: proj(1.0),
        fc_hidden: proj(2.0),
        mixer: Some(mixer),
        next_token: None,
        streams,
        dim,
        eps,
        len: 0,
        committed: 0,
        carried: None,
        fit: (0, 0),
        indexer_mark: None,
        vocab: None,
        #[cfg(feature = "gpu")]
        step: None,
    });
    m
}

/// What the head guesses after `pairs` tokens, the pairs given in the calls `calls` cut
/// (each call is `(first, count)` of `pairs`): the head reads the later calls after the guesses
/// of the earlier ones were cut off.
fn head_guesses(calls: &[(usize, usize)], k: usize) -> Vec<u32> {
    let mut m = toy_with_head();
    let wide = {
        let d = m.draft.as_ref().unwrap();
        d.streams * d.dim
    };
    let vocab = m.config.vocab_size as u32;
    let tokens: Vec<u32> = (0..40u32).map(|i| (i * 5 + 1) % vocab).collect();
    let feature = |from: usize, n: usize| {
        let v: Vec<f32> = (from * wide..(from + n) * wide)
            .map(|i| (i as f32 * 0.011).sin())
            .collect();
        Tensor::from_vec(v, (1, n, wide), &Device::Cpu).unwrap()
    };
    let mut out = Vec::new();
    for &(from, n) in calls {
        m.last_feature = Some(feature(from, n));
        out = m.draft_tokens(&tokens[from..from + n], k, 0.5).unwrap();
    }
    out
}

#[test]
fn the_draft_head_cuts_its_guesses_from_the_indexer_as_from_its_cache() {
    // 36 pairs read in one call, or in four with guesses made in between (the indexer's
    // budget drops blocks at 16 tokens, so the later pairs are past it).
    let whole = head_guesses(&[(0, 36)], 3);
    let cut = head_guesses(&[(0, 12), (12, 9), (21, 7), (28, 8)], 3);
    assert_eq!(whole, cut);
}

/// What the head guesses after a prompt read as chunks of `chunk` rows, layer by layer or chunk
/// by chunk, and one decode step on.
fn head_guesses_after_prompt(layer_major: bool, chunk: usize) -> (Vec<f32>, Vec<u32>) {
    let mut m = toy_with_head();
    m.set_capture_feature(true);
    let vocab = m.config.vocab_size as u32;
    let prompt: Vec<u32> = (0..26u32).map(|i| (i * 7 + 2) % vocab).collect();
    let ids = |v: &[u32]| Tensor::from_vec(v.to_vec(), (1usize, v.len()), &Device::Cpu).unwrap();
    let logits = if layer_major {
        m.forward_prefill_layer_major(&ids(&prompt), 0, chunk)
            .unwrap()
    } else {
        let mut last = None;
        let mut off = 0;
        while off < prompt.len() {
            let n = chunk.min(prompt.len() - off);
            last = Some(m.forward(&ids(&prompt[off..off + n]), off).unwrap());
            off += n;
        }
        last.unwrap()
    };
    let row = logits.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let next = (row
        .iter()
        .enumerate()
        .fold(
            (0, f32::NEG_INFINITY),
            |b, (i, &v)| if v > b.1 { (i, v) } else { b },
        )
        .0) as u32;
    m.forward(&ids(&[next]), prompt.len()).unwrap();
    let guesses = m.draft_tokens(&[next], 3, 0.5).unwrap();
    (row, guesses)
}

#[test]
fn the_draft_head_reads_a_prompt_layer_by_layer_as_chunk_by_chunk() {
    for chunk in [5usize, 9] {
        let by_chunk = head_guesses_after_prompt(false, chunk);
        let by_layer = head_guesses_after_prompt(true, chunk);
        assert_eq!(by_layer, by_chunk, "chunk {chunk}");
    }
}

/// A forward that failed after its n-gram rows were gathered runs again from the same position:
/// the gather finds the history where the first one did and gathers the same rows.
#[test]
fn a_forward_run_again_gathers_the_same_ngram_rows() {
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let mut model = toy();
    let tokens = ids(&v, "a.ids");
    let as_ids = |t: &[u32]| Tensor::from_vec(t.to_vec(), (1, t.len()), &Device::Cpu).unwrap();
    let (head, tail) = tokens.split_at(tokens.len() / 2);
    let pending = |m: &mut GenericHeteroTransformer| {
        let p = m.ngram.as_mut().unwrap().pending.take().unwrap();
        p.flatten_all().unwrap().to_vec1::<f32>().unwrap()
    };
    model.gather_ngram_rows(&as_ids(head), 0).unwrap();
    model.gather_ngram_rows(&as_ids(tail), head.len()).unwrap();
    let first = pending(&mut model);
    model.gather_ngram_rows(&as_ids(tail), head.len()).unwrap();
    assert_eq!(pending(&mut model), first);
    assert!(
        model
            .gather_ngram_rows(&as_ids(tail), head.len() + 1)
            .is_err(),
        "a position the history never stood at is still refused"
    );
}

/// Two copies of the toy decoding at once on one card, from two threads, give the logits each
/// gives alone: the copies share the card's stream and the scratch kept for it.
#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
fn two_models_decoding_at_once_on_a_card_give_the_logits_each_gives_alone() {
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let tokens = ids(&v, "b.ids");
    let decode = || -> Vec<Vec<f32>> {
        let mut m = toy_on(Some(0));
        let card = m.layers[0].cos.device();
        tokens
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let input = Tensor::from_vec(vec![*t], (1, 1), &card).unwrap();
                let got = m.forward(&input, i).unwrap();
                got.flatten_all().unwrap().to_vec1::<f32>().unwrap()
            })
            .collect()
    };
    let alone = decode();
    for round in 0..4 {
        let (a, b) = std::thread::scope(|s| {
            let a = s.spawn(decode);
            let b = s.spawn(decode);
            (a.join().unwrap(), b.join().unwrap())
        });
        for (name, got) in [("first", a), ("second", b)] {
            let differing = (0..tokens.len()).find(|&i| got[i] != alone[i]);
            assert_eq!(
                differing, None,
                "round {round}: the {name} copy departs from the lone decode"
            );
        }
    }
}

/// A recurrent drafter fed a draft of 4 tokens and cut back to any length leaves the state of a
/// drafter that was fed only the tokens kept.
#[test]
fn a_recurrent_drafter_cut_back_holds_the_state_of_the_tokens_kept() {
    use crate::inference::engine::llm_engine::draft_mark::DraftMark;
    use crate::inference::engine::model_backend::{GenericBackend, ModelBackend};
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let tokens = ids(&v, "b.ids");
    let step = |m: &mut GenericBackend, t: u32, at: usize| -> Vec<f32> {
        let input = Tensor::from_vec(vec![t], (1, 1), &Device::Cpu).unwrap();
        m.forward(&input, at)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    let prefix = 3usize;
    for len in prefix..=prefix + 4 {
        let mut drafter = GenericBackend(toy());
        assert!(drafter.is_recurrent(), "the toy has a recurrent layer");
        for (i, t) in tokens[..prefix].iter().enumerate() {
            step(&mut drafter, *t, i);
        }
        let mut mark = DraftMark::take(&drafter, prefix).expect("a recurrent drafter is marked");
        for (i, t) in tokens[prefix..prefix + 4].iter().enumerate() {
            step(&mut drafter, *t, prefix + i);
            mark.fed(*t);
        }
        mark.rewind(&mut drafter, &Device::Cpu, len).unwrap();
        let mut alone = GenericBackend(toy());
        for (i, t) in tokens[..len].iter().enumerate() {
            step(&mut alone, *t, i);
        }
        for i in len..len + 2 {
            assert_eq!(
                step(&mut drafter, tokens[i], i),
                step(&mut alone, tokens[i], i),
                "cut back to {len}: position {i} differs"
            );
        }
    }
}

/// Greedy decoding with a recurrent drafter whose proposals are wrong on every other cycle gives
/// the tokens of decoding without a draft.
#[test]
fn drafting_with_a_recurrent_drafter_gives_the_tokens_of_plain_decoding() {
    use crate::inference::engine::llm_engine::draft_mark::DraftMark;
    use crate::inference::engine::model_backend::{GenericBackend, ModelBackend};
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let prompt = ids(&v, "b.ids")[..4].to_vec();
    let dev = Device::Cpu;
    let step = |m: &mut GenericBackend, t: u32, at: usize| -> Vec<f32> {
        let input = Tensor::from_vec(vec![t], (1, 1), &dev).unwrap();
        m.forward(&input, at)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    let top = |row: &[f32]| {
        row.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap()
    };
    let prefill = |m: &mut GenericBackend| -> u32 {
        let mut last = Vec::new();
        for (i, t) in prompt.iter().enumerate() {
            last = step(m, *t, i);
        }
        top(&last)
    };
    let wanted = 24usize;
    let vocab = step(&mut GenericBackend(toy()), 0, 0).len() as u32;

    let mut plain_model = GenericBackend(toy());
    let mut cur = prefill(&mut plain_model);
    let mut plain = vec![cur];
    while plain.len() < wanted {
        let at = prompt.len() + plain.len() - 1;
        cur = top(&step(&mut plain_model, cur, at));
        plain.push(cur);
    }

    let mut target = GenericBackend(toy());
    let mut drafter = GenericBackend(toy());
    let mut cur = prefill(&mut target);
    prefill(&mut drafter);
    let mut out = vec![cur];
    let (mut cycle, mut rejected) = (0usize, 0usize);
    let k = 3usize;
    while out.len() < wanted {
        let len = prompt.len() + out.len() - 1;
        let mut mark = DraftMark::take(&drafter, len).expect("a recurrent drafter is marked");
        let mut draft = Vec::new();
        let mut tok = cur;
        for i in 0..k {
            let next = top(&step(&mut drafter, tok, len + i));
            mark.fed(tok);
            draft.push(next);
            tok = next;
        }
        if cycle % 2 == 1 {
            draft[1] = (draft[1] + 1) % vocab;
        }
        cycle += 1;
        let mut rows = vec![cur];
        rows.extend_from_slice(&draft);
        let x = Tensor::from_vec(rows.clone(), (1, rows.len()), &dev).unwrap();
        let logits = target
            .forward_all(&x, len)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let rows_of: Vec<&[f32]> = logits.chunks(vocab as usize).collect();
        let mut accepted = 0;
        while accepted < k && top(rows_of[accepted]) == draft[accepted] {
            accepted += 1;
        }
        out.extend_from_slice(&draft[..accepted]);
        cur = top(rows_of[accepted]);
        out.push(cur);
        let kept = len + accepted + 1;
        if accepted < k {
            rejected += 1;
            target.trim_kv(kept);
            mark.rewind(&mut drafter, &dev, kept).unwrap();
        } else {
            step(&mut drafter, draft[k - 1], len + k);
        }
    }
    assert!(rejected > 0, "the wrong proposals were rejected");
    assert_eq!(out[..wanted], plain[..wanted]);
}

/// The logits bits of token `t` decoded at `at`.
fn step_bits(m: &mut GenericHeteroTransformer, t: u32, at: usize) -> Vec<u32> {
    let dev = m.layers[0].cos.device();
    let input = Tensor::from_vec(vec![t], (1, 1), &dev).unwrap();
    m.forward(&input, at)
        .unwrap()
        .to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

/// The host floats the indexers' part of a checkpoint holds, over every layer.
fn index_floats(states: &[Option<mixer::MixerState>]) -> usize {
    states
        .iter()
        .flatten()
        .map(|s| match s {
            mixer::MixerState::Wide(w) => match &w.index {
                Some(mixer::IndexState::Mark(m)) => m.host_floats(),
                Some(mixer::IndexState::Whole(c)) => {
                    let (raw, pooled, lanes, _) = c.parts();
                    raw.len() + pooled.len() + lanes.len()
                }
                None => 0,
            },
            _ => 0,
        })
        .sum()
}

/// Each decode step run a second time from the states copied before it gives the bits of the
/// first run and of a model that ran it once, as a step out of card memory runs again.
/// The copies are written into the buffers of the copy before, and the indexers' part of a
/// copy holds at most the rows of one block each, whatever the context.
fn a_step_run_again_from_its_kept_states_gives_the_same_bits(ordinal: Option<usize>) {
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let tokens = ids(&v, "b.ids");
    let mut model = toy_on(ordinal);
    let mut once = toy_on(ordinal);
    let bound: usize = model
        .layers
        .iter()
        .filter_map(|l| l.sparse.as_ref())
        .map(|s| s.meta.block * s.meta.head_dim)
        .sum();
    assert!(bound > 0, "the toy has an indexed layer");
    let mut kept = Vec::new();
    for (i, &t) in tokens.iter().enumerate() {
        let want = step_bits(&mut once, t, i);
        model.recurrent_checkpoint_into(&mut kept).unwrap();
        assert!(
            index_floats(&kept) < bound,
            "position {i}: the indexers' copy holds {} floats",
            index_floats(&kept)
        );
        let first = step_bits(&mut model, t, i);
        // The caches are cut back to the step's position, as for a step out of card memory.
        model.trim_kv(i);
        model.recurrent_restore(&kept).unwrap();
        let again = step_bits(&mut model, t, i);
        assert_eq!(first, want, "position {i}: the first run");
        assert_eq!(again, want, "position {i}: the run from the kept states");
    }
}

#[test]
fn a_step_run_again_from_its_kept_states_on_the_host_gives_the_same_bits() {
    a_step_run_again_from_its_kept_states_gives_the_same_bits(None);
}

#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
fn a_step_run_again_from_its_kept_states_on_a_card_gives_the_same_bits() {
    a_step_run_again_from_its_kept_states_gives_the_same_bits(Some(0));
}

/// Several steps cut back to the checkpoint taken before them give the bits of their first
/// run again, the block being filled of the indexers on a card included.
fn steps_cut_back_to_their_checkpoint_run_again_to_the_same_bits(ordinal: Option<usize>) {
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let tokens = ids(&v, "b.ids");
    let block = toy()
        .layers
        .iter()
        .find_map(|l| l.sparse.as_ref().map(|s| s.meta.block));
    let block = block.expect("the toy has an indexed layer");
    // Every start within a block, each run crossing into the next block.
    let span = block + 2;
    for start in tokens.len() - span - block..tokens.len() - span {
        let mut model = toy_on(ordinal);
        for (i, &t) in tokens[..start].iter().enumerate() {
            step_bits(&mut model, t, i);
        }
        let checkpoint = model.recurrent_checkpoint().unwrap();
        let run = |m: &mut GenericHeteroTransformer| -> Vec<Vec<u32>> {
            (start..start + span)
                .map(|i| step_bits(m, tokens[i], i))
                .collect()
        };
        let first = run(&mut model);
        model.recurrent_rewind(&checkpoint).unwrap();
        model.trim_kv(start);
        assert_eq!(run(&mut model), first, "cut back to {start}");
    }
}

#[test]
#[cfg_attr(not(feature = "long-tests"), ignore = "a long run on the host")]
fn steps_cut_back_to_their_checkpoint_on_the_host_run_again_to_the_same_bits() {
    steps_cut_back_to_their_checkpoint_run_again_to_the_same_bits(None);
}

#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
fn steps_cut_back_to_their_checkpoint_on_a_card_run_again_to_the_same_bits() {
    steps_cut_back_to_their_checkpoint_run_again_to_the_same_bits(Some(0));
}

/// The decode step run through the step's buffers, as the warm-up, the checks and every replay of
/// a recorded step run it, gives the logits of the eager forward bit for bit, its caches in F16
/// and in Q8_0.
#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
fn a_step_through_its_buffers_gives_the_bits_of_the_eager_forward() {
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let prompt = ids(&v, "b.ids");
    let x = Tensor::from_vec(prompt.clone(), (1, prompt.len()), &Device::Cpu).unwrap();
    let bits = |t: &Tensor| -> Vec<u32> {
        t.to_device(&Device::Cpu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    };
    let argmax = |b: &[u32]| {
        b.iter()
            .map(|&x| f32::from_bits(x))
            .enumerate()
            .fold(
                (0, f32::NEG_INFINITY),
                |m, (i, x)| if x > m.1 { (i, x) } else { m },
            )
            .0 as u32
    };
    let mut parted = Vec::new();
    for kv in [KvQuant::Off, KvQuant::Q8] {
        let (mut eager, mut stepped) = (toy_with(Some(0), kv), toy_with(Some(0), kv));
        let mut row = bits(&eager.forward(&x, 0).unwrap());
        let _ = stepped.forward(&x, 0).unwrap();
        // The eager forward's token is fed to both.
        for i in 0..8 {
            let pos = prompt.len() + i;
            let input = Tensor::from_vec(vec![argmax(&row)], (1, 1), &Device::Cpu).unwrap();
            let want = bits(&eager.forward(&input, pos).unwrap());
            stepped.update_graph_state(pos).unwrap();
            stepped.embed_for_graph(&input).unwrap();
            let got = bits(&stepped.forward_from_hidden().unwrap());
            stepped.sync_kv_len_for_graph(pos + 1);
            let differ = want.iter().zip(&got).filter(|(a, b)| a != b).count();
            if differ > 0 {
                parted.push(format!(
                    "{kv:?}: step {i}, {differ} of {} logits",
                    want.len()
                ));
                break;
            }
            row = want;
        }
    }
    assert!(
        parted.is_empty(),
        "the step parts from the eager forward: {parted:?}"
    );
}

/// The floats of `t`, widened to F64.
#[cfg(feature = "gpu")]
fn floats64(t: &Tensor) -> Vec<f64> {
    t.to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
        .into_iter()
        .map(f64::from)
        .collect()
}

/// The largest absolute difference of `got` to `want`, and its relative L2 distance.
#[cfg(feature = "gpu")]
fn errors(want: &[f64], got: &[f64]) -> (f64, f64) {
    let (mut dd, mut ww, mut mx) = (0f64, 0f64, 0f64);
    for (w, g) in want.iter().zip(got) {
        dd += (w - g) * (w - g);
        ww += w * w;
        mx = mx.max((w - g).abs());
    }
    (mx, (dd / ww).sqrt())
}

/// The toy on card 0 after the prompt and its first decode token, and the residual every layer
/// reads for that token, taken from the eager forward of the token's embedding.
/// The last entry is the residual the head reads.
#[cfg(feature = "gpu")]
fn residuals_of_a_decoded_token(kv: KvQuant) -> (GenericHeteroTransformer, Vec<Tensor>) {
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let prompt = ids(&v, "b.ids");
    let x = Tensor::from_vec(prompt.clone(), (1, prompt.len()), &Device::Cpu).unwrap();
    let mut card = toy_with(Some(0), kv);
    let first = floats64(&card.forward(&x, 0).unwrap());
    let token = first
        .iter()
        .enumerate()
        .fold((0, f64::MIN), |m, (i, &v)| if v > m.1 { (i, v) } else { m })
        .0 as u32;
    let pos = prompt.len();
    let input = Tensor::from_vec(vec![token], (1, 1), &Device::Cpu).unwrap();
    card.update_graph_state(pos).unwrap();
    card.embed_for_graph(&input).unwrap();
    let mut r = card
        .graph_hidden_buffer
        .clone()
        .unwrap()
        .force_contiguous()
        .unwrap();
    let ngram = card.ngram.as_ref().and_then(|g| g.pending.clone());
    let mut seen = Vec::new();
    for li in 0..card.layers.len() {
        seen.push(r.clone());
        let rows = card.layers[li]
            .ngram
            .is_some()
            .then(|| ngram.clone())
            .flatten();
        r = card.layers[li]
            .forward(&r, None, pos, rows.as_ref(), None, None, None)
            .unwrap();
    }
    seen.push(r);
    (card, seen)
}

/// The feed-forward mix of a decoded token, which the recorded step and the eager decode both
/// write in F32, is no farther from the host's mix than the F16 one, layer by layer; the residual
/// after the feed-forward is reported for both.
#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
fn a_decoded_tokens_feed_forward_mix_in_f32_is_the_closer_to_the_host() {
    use super::card_packed::no_farther;
    use super::hyper::{combine, combine_on_card};
    let (mut card, seen) = residuals_of_a_decoded_token(KvQuant::Off);
    let mut host = toy_on(None);
    let mut failed = Vec::new();
    for li in 0..card.layers.len() {
        let r = &seen[li];
        let dev = r.device();
        let r_host = r.to_device(&Device::Cpu).unwrap();
        let ffn = &card.layers[li].hyper.as_ref().expect("a wide layer").ffn;
        let (s, d) = (ffn.streams(), ffn.dim());
        let xn = ffn.normed_on_card(r).unwrap();
        let (m32, inj32) = ffn.mix_on_card(&xn, false).unwrap();
        let (m16, inj16) = ffn.mix_on_card(&xn, true).unwrap();
        let (hm, hi) = host.layers[li]
            .hyper
            .as_ref()
            .unwrap()
            .ffn
            .mix(&r_host)
            .unwrap();
        let want = floats64(&hm);
        let (e32, e16) = (
            errors(&want, &floats64(&m32)),
            errors(&want, &floats64(&m16)),
        );
        eprintln!("layer {li} mix: F32 {e32:?}, F16 {e16:?}");
        if !no_farther(e16.1, e32.1, s * d) {
            failed.push(format!(
                "layer {li}: the F32 mix is farther than the F16 one"
            ));
        }
        let o32 = card.layers[li].feed_forward(&m32, &dev).unwrap();
        let o16 = card.layers[li].feed_forward(&m16, &dev).unwrap();
        let ho = host.layers[li].feed_forward(&hm, &Device::Cpu).unwrap();
        let (r32, _) = combine_on_card(r, &o32, &inj32.unwrap(), None, s, d).unwrap();
        let (r16, _) = combine_on_card(r, &o16, &inj16.unwrap(), None, s, d).unwrap();
        let want = floats64(&combine(&r_host, &ho, &hi.unwrap()).unwrap());
        eprintln!(
            "layer {li} residual after the feed-forward: F32 {:?}, F16 {:?}",
            errors(&want, &floats64(&r32)),
            errors(&want, &floats64(&r16))
        );
    }
    assert!(failed.is_empty(), "{failed:?}");
}

/// The norm a layer hands the next in the recorded step, taken in its write-back, is the norm
/// the eager decode takes of the residual apart, bit for bit, at the distance of both to the
/// norm computed in F64.
#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
fn the_norm_handed_to_the_next_layer_is_the_norm_taken_apart() {
    use super::hyper::combine_on_card;
    let (mut card, seen) = residuals_of_a_decoded_token(KvQuant::Off);
    for li in 0..card.layers.len() - 1 {
        let r = &seen[li];
        let dev = r.device();
        let ffn = &card.layers[li].hyper.as_ref().expect("a wide layer").ffn;
        let (s, d) = (ffn.streams(), ffn.dim());
        let xn = ffn.normed_on_card(r).unwrap();
        let (mixed, inj) = ffn.mix_on_card(&xn, false).unwrap();
        let inj = inj.unwrap();
        let out = card.layers[li].feed_forward(&mixed, &dev).unwrap();
        let next = &card.layers[li + 1]
            .hyper
            .as_ref()
            .expect("a wide layer")
            .attn;
        let (written, chained) = combine_on_card(r, &out, &inj, Some(next), s, d).unwrap();
        let apart = next.normed_on_card(&written).unwrap();
        let (gamma, eps) = next.norm_params();
        let (gamma, res) = (floats64(gamma), floats64(&written));
        let mut want = vec![0f64; res.len()];
        for st in 0..s {
            let row = &res[st * d..(st + 1) * d];
            let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f64>() / d as f64 + eps as f64).sqrt();
            for j in 0..d {
                want[st * d + j] = row[j] * inv * gamma[st * d + j];
            }
        }
        let (chained, apart) = (floats64(&chained.unwrap()), floats64(&apart));
        eprintln!(
            "layer {li} next norm: handed over {:?}, apart {:?}",
            errors(&want, &chained),
            errors(&want, &apart)
        );
        assert_eq!(chained, apart, "layer {li}: the norm handed over");
    }
}

/// The mixer that adds a pending write-back in its own launches writes the residual a separate
/// write-back writes, bit for bit, and gives a mix as close to the F64 one as the separate
/// launches give. Its rows over several residuals at once are each its rows over one.
#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
fn the_mixer_that_adds_the_write_back_gives_the_rows_of_the_separate_launches() {
    use super::card_packed::no_farther;
    use super::hyper::combine_on_card;
    use crate::inference::moe_cuda::PendingWrite;
    let (mut card, seen) = residuals_of_a_decoded_token(KvQuant::Off);
    let mut joined = Vec::new();
    for li in 0..card.layers.len() - 1 {
        let r = &seen[li];
        let dev = r.device();
        let ffn = &card.layers[li].hyper.as_ref().expect("a wide layer").ffn;
        let (s, d) = (ffn.streams(), ffn.dim());
        let xn = ffn.normed_on_card(r).unwrap();
        let (mixed, inj) = ffn.mix_on_card(&xn, false).unwrap();
        let inj = inj.unwrap();
        let out = card.layers[li].feed_forward(&mixed, &dev).unwrap();
        let next = &card.layers[li + 1]
            .hyper
            .as_ref()
            .expect("a wide layer")
            .attn;
        let (written, _) = combine_on_card(r, &out, &inj, None, s, d).unwrap();
        let (apart, apart_inj) = next
            .mix_on_card(&next.normed_on_card(&written).unwrap(), false)
            .unwrap();
        let pending = PendingWrite {
            out: &out,
            inject: &inj,
        };
        let (fused, fused_inj, fused_r) =
            next.mix_pending_on_card(r, Some(pending), false).unwrap();
        assert_eq!(
            floats64(&fused_r),
            floats64(&written),
            "layer {li}: the residual the mixer writes"
        );
        // The mix in F64 from the written residual.
        let (gamma, eps) = next.norm_params();
        let (gamma, res) = (floats64(gamma), floats64(&written));
        let mut xn64 = vec![0f64; res.len()];
        for st in 0..s {
            let row = &res[st * d..(st + 1) * d];
            let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f64>() / d as f64 + eps as f64).sqrt();
            for j in 0..d {
                xn64[st * d + j] = row[j] * inv * gamma[st * d + j];
            }
        }
        let xn64_t = Tensor::from_vec(
            xn64.iter().map(|&v| v as f32).collect::<Vec<_>>(),
            (1, 1, s * d),
            &dev,
        )
        .unwrap();
        let (want, _) = next.mix_on_card(&xn64_t, false).unwrap();
        let want = floats64(&want);
        let (e_fused, e_apart) = (
            errors(&want, &floats64(&fused)),
            errors(&want, &floats64(&apart)),
        );
        eprintln!("layer {li} mix: fused {e_fused:?}, apart {e_apart:?}");
        assert!(
            no_farther(e_fused.1, e_apart.1, s * d),
            "layer {li}: the fused mix is farther from the F64 norm's mix"
        );
        let (fi, ai) = (floats64(&fused_inj.unwrap()), floats64(&apart_inj.unwrap()));
        assert!(errors(&ai, &fi).1 <= 1e-4, "layer {li}: the write weights");
        joined.push((r.clone(), out, inj, fused, fused_r));
    }
    // Every residual at once, as the rows of a verify: each row is its one-row launch.
    let next = &card.layers[1].hyper.as_ref().expect("a wide layer").attn;
    let cat = |f: &dyn Fn(&(Tensor, Tensor, Tensor, Tensor, Tensor)) -> Tensor| {
        Tensor::cat(
            &joined
                .iter()
                .map(f)
                .collect::<Vec<_>>()
                .iter()
                .collect::<Vec<_>>(),
            1,
        )
        .unwrap()
    };
    let (r, out, inj) = (
        cat(&|j| j.0.clone()),
        cat(&|j| j.1.clone()),
        cat(&|j| j.2.clone()),
    );
    let pending = PendingWrite {
        out: &out,
        inject: &inj,
    };
    let (rows, _, rows_r) = next.mix_pending_on_card(&r, Some(pending), false).unwrap();
    let mut alone = Vec::new();
    let mut alone_r = Vec::new();
    for (r1, o1, i1, _, _) in &joined {
        let p = PendingWrite {
            out: o1,
            inject: i1,
        };
        let (m, _, w) = next.mix_pending_on_card(r1, Some(p), false).unwrap();
        alone.extend(floats64(&m));
        alone_r.extend(floats64(&w));
    }
    assert_eq!(floats64(&rows), alone, "the rows' mix");
    assert_eq!(floats64(&rows_r), alone_r, "the rows' residual");
    let _ = &mut card;
}

/// The output mixer by tensor ops, which the recorded step and the eager decode both run, is no
/// farther from the host's mixer than the fused launches, over the residuals of 8 decoded tokens.
#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
fn the_output_mixer_by_tensor_ops_is_no_farther_from_the_host_than_the_fused_one() {
    use super::card_packed::no_farther;
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let prompt = ids(&v, "b.ids");
    let x = Tensor::from_vec(prompt.clone(), (1, prompt.len()), &Device::Cpu).unwrap();
    let mut card = toy_with(Some(0), KvQuant::Off);
    let host = toy_on(None);
    let mut row = floats64(&card.forward(&x, 0).unwrap());
    let (mut worst_ops, mut worst_fused) = ((0f64, 0f64), (0f64, 0f64));
    for i in 0..8 {
        let token = row
            .iter()
            .enumerate()
            .fold((0, f64::MIN), |m, (i, &v)| if v > m.1 { (i, v) } else { m })
            .0 as u32;
        let pos = prompt.len() + i;
        let input = Tensor::from_vec(vec![token], (1, 1), &Device::Cpu).unwrap();
        // The residual the head reads: the last layer's, captured by the head's feature buffer.
        card.update_graph_state(pos).unwrap();
        card.embed_for_graph(&input).unwrap();
        row = floats64(&card.forward_from_hidden().unwrap());
        card.sync_kv_len_for_graph(pos + 1);
        let hidden = card.graph_feature.clone().unwrap();
        let oh = card.output_hyper.as_ref().unwrap();
        let (fused, _) = oh
            .mix_on_card(&oh.normed_on_card(&hidden).unwrap(), false)
            .unwrap();
        let (ops, _) = oh.mix(&hidden).unwrap();
        let (want, _) = host
            .output_hyper
            .as_ref()
            .unwrap()
            .mix(&hidden.to_device(&Device::Cpu).unwrap())
            .unwrap();
        let want = floats64(&want);
        let (e_ops, e_fused) = (
            errors(&want, &floats64(&ops)),
            errors(&want, &floats64(&fused)),
        );
        worst_ops = (worst_ops.0.max(e_ops.0), worst_ops.1.max(e_ops.1));
        worst_fused = (worst_fused.0.max(e_fused.0), worst_fused.1.max(e_fused.1));
    }
    eprintln!("output mixer: tensor ops {worst_ops:?}, fused {worst_fused:?}");
    let width = card.config.embedding_length;
    assert!(
        no_farther(worst_fused.1, worst_ops.1, width),
        "the tensor ops are farther from the host than the fused launches"
    );
}

/// The float head an output mixer reads, held on the card as stored, is no farther from the
/// exact product than the host copy; an F16 copy, which the recorded step read before, is
/// reported beside it.
#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
fn an_output_mixers_float_head_on_the_card_is_no_farther_from_the_exact_product_than_the_host() {
    use super::card_packed::no_farther;
    let (card, seen) = residuals_of_a_decoded_token(KvQuant::Off);
    let hidden = seen.last().unwrap();
    let (mixed, _) = card.output_hyper.as_ref().unwrap().mix(hidden).unwrap();
    let normed = mixed.reshape((1, card.config.embedding_length)).unwrap();
    let mut file = std::fs::File::open(dir().join("toy.gguf")).unwrap();
    let content = gguf_file::Content::read(&mut file).unwrap();
    let w = content
        .tensor(&mut file, "output.weight", &Device::Cpu)
        .unwrap()
        .dequantize(&Device::Cpu)
        .unwrap();
    let (wv, xv) = (floats64(&w), floats64(&normed));
    let exact: Vec<f64> = wv
        .chunks_exact(xv.len())
        .map(|row| row.iter().zip(&xv).map(|(a, b)| a * b).sum())
        .collect();
    let card_head = card
        .output_proj_cuda_qmm
        .as_ref()
        .expect("a card head as stored")
        .forward(&normed)
        .unwrap();
    let host_head = card
        .host_head()
        .unwrap()
        .forward(&normed.to_device(&Device::Cpu).unwrap())
        .unwrap();
    let half = w
        .to_dtype(DType::F16)
        .unwrap()
        .to_device(&normed.device())
        .unwrap();
    let half_head = crate::tensor::quantized::half_head(&normed, &half).unwrap();
    let (on_card, on_host, in_f16) = (
        errors(&exact, &floats64(&card_head)),
        errors(&exact, &floats64(&host_head)),
        errors(&exact, &floats64(&half_head)),
    );
    eprintln!("head product: card as stored {on_card:?}, host copy {on_host:?}, F16 {in_f16:?}");
    assert!(
        no_farther(on_host.1, on_card.1, xv.len()),
        "the card head is farther from the exact product than the host copy"
    );
}

/// A conversation that goes back: its first turn keeps its state partway, decodes through the
/// buffers a recorded step reads, and the caches grow far past it; the second turn shares the
/// first turn's tokens up to that state, then goes on shorter.
/// Before the second turn is read, the caches shrink to what it needs.
/// The steps decoded after it, through the buffers a recorded step reads, give the bits of the
/// same conversation whose caches did not shrink, on the quantised cache and on the half-width
/// cache the indexed layers keep.
#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
fn steps_after_the_caches_shrink_for_a_conversation_that_went_back_keep_their_bits() {
    use crate::inference::engine::model_backend::{
        GenericBackend, ModelBackend, FIT_CACHES_EVERY_PREFILL,
    };
    struct Hook;
    impl Drop for Hook {
        fn drop(&mut self) {
            FIT_CACHES_EVERY_PREFILL.with(|c| c.set(false));
        }
    }
    let _hook = Hook;
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let tokens = ids(&v, "b.ids");
    let n = tokens.len();
    let back = n / 2;
    let first = tokens.clone();
    let mut second = tokens[..back].to_vec();
    second.extend(tokens[back..back + (n - back) / 2].iter().rev());
    let (held, steps) = (1usize << 16, 6usize);
    let bits = |t: &Tensor| -> Vec<u32> {
        t.to_device(&Device::Cpu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    };
    let argmax = |b: &[u32]| {
        b.iter()
            .map(|&x| f32::from_bits(x))
            .enumerate()
            .fold(
                (0, f32::NEG_INFINITY),
                |m, (i, x)| if x > m.1 { (i, x) } else { m },
            )
            .0 as u32
    };
    // Reads `t`, the state at `boundary` kept; the logits and the tokens a kept state spared.
    let turn = |b: &mut GenericBackend, t: &[u32], boundary: usize| {
        b.set_prefix_boundary(Some(boundary));
        let logits = b.try_restore_prefix(t).unwrap().expect("the turn is read");
        (bits(&logits), b.prefix_covered())
    };
    // `steps` greedy steps from position `from` after `row`, each through the buffers a
    // recorded step reads; the logits of each.
    let step = |b: &mut GenericBackend, mut row: Vec<u32>, from: usize| -> Vec<Vec<u32>> {
        let mut out = Vec::new();
        for i in 0..steps {
            let pos = from + i;
            let input = Tensor::from_vec(vec![argmax(&row)], (1, 1), &Device::Cpu).unwrap();
            // A step whose recorded buffers moved records them again, as the engine does.
            if b.0.update_graph_state(pos).is_err() {
                b.0.invalidate_graph_state();
                b.0.update_graph_state(pos).unwrap();
            }
            b.0.embed_for_graph(&input).unwrap();
            row = bits(&b.0.forward_from_hidden().unwrap());
            b.0.sync_kv_len_for_graph(pos + 1);
            out.push(row.clone());
        }
        out
    };
    // The conversation, its caches shrunk before the second turn when `shrink`; the second
    // turn's logits, the tokens it took back and its steps.
    let run = |kv: KvQuant, shrink: bool| {
        let mut b = GenericBackend(toy_with(Some(0), kv));
        let (row, _) = turn(&mut b, &first, back);
        step(&mut b, row, first.len());
        b.0.hold_context(held)
            .unwrap_or_else(|e| panic!("the long context was not held: {e}"));
        FIT_CACHES_EVERY_PREFILL.with(|c| c.set(shrink));
        let (row, covered) = turn(&mut b, &second, second.len() - 1);
        FIT_CACHES_EVERY_PREFILL.with(|c| c.set(false));
        let steps = step(&mut b, row.clone(), second.len());
        (row, covered, steps)
    };
    let mut parted = Vec::new();
    for kv in [KvQuant::Q8, KvQuant::Off] {
        let (want_row, want_covered, want) = run(kv, false);
        let (got_row, got_covered, got) = run(kv, true);
        assert_eq!(
            got_covered, back,
            "{kv:?}: the second turn did not take back its state"
        );
        assert_eq!(
            want_covered, got_covered,
            "{kv:?}: the states taken back differ"
        );
        if want_row != got_row {
            parted.push(format!("{kv:?}: the second turn's logits"));
        }
        for (i, (w, g)) in want.iter().zip(&got).enumerate() {
            let nan = g.iter().filter(|&&x| f32::from_bits(x).is_nan()).count();
            if w != g {
                parted.push(format!("{kv:?}: step {i} ({nan} NaN logits)"));
                break;
            }
        }
    }
    assert!(
        parted.is_empty(),
        "the shrink changed the conversation: {parted:?}"
    );
}

/// A conversation kept with its rows left in the cache, then a shorter conversation that shares
/// its first tokens and is read and answered over the same cache, then the first conversation's
/// next turn: that turn's logits are those of a cold read.
#[test]
fn a_shorter_conversation_read_over_a_kept_one_leaves_it_no_row_of_its_own() {
    use crate::inference::engine::model_backend::{
        GenericBackend, ModelBackend, SNAPSHOT_ROOM_FOR_STATES_ONLY,
    };
    struct Held;
    impl Drop for Held {
        fn drop(&mut self) {
            SNAPSHOT_ROOM_FOR_STATES_ONLY.with(|c| c.set(false));
        }
    }
    let bytes = vectors();
    let v = SafeTensors::deserialize(&bytes).unwrap();
    let tokens = ids(&v, "b.ids");
    let flat = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let shared = tokens.len() / 4;
    let long = tokens.clone();
    let mut next = long.clone();
    next.extend(tokens[..4].iter().rev());
    // The shorter conversation shares the first tokens, then says something else.
    let mut short = tokens[..shared].to_vec();
    short.extend(tokens[shared..tokens.len() / 2].iter().rev());
    assert_ne!(short[shared], long[shared]);

    let mut b = GenericBackend(toy_on(None));
    SNAPSHOT_ROOM_FOR_STATES_ONLY.with(|c| c.set(true));
    let _held = Held;
    let turn = |b: &mut GenericBackend, t: &[u32], boundary: usize| {
        crate::inference::engine::llm_engine::honest_reuse_start(b, 0, t);
        b.set_prefix_boundary(Some(boundary));
        let logits = b.try_restore_prefix(t).unwrap().expect("the turn is read");
        flat(&logits)
    };
    turn(&mut b, &long, long.len() - 1);
    turn(&mut b, &short, short.len() - 1);
    let warm = turn(&mut b, &next, next.len() - 1);

    let mut cold = toy_on(None);
    let mut out = Vec::new();
    let mut at = 0;
    for end in [next.len() - 1, next.len()] {
        let x = Tensor::from_vec(next[at..end].to_vec(), (1, end - at), &Device::Cpu).unwrap();
        out = flat(&cold.forward(&x, at).unwrap());
        at = end;
    }
    let worst = max_diff(&warm, &out);
    assert!(
        worst < 1e-3,
        "the next turn's logits differ from a cold read by {worst}"
    );
}
