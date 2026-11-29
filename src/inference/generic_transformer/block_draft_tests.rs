//! The block draft of the generic route against the records of the V4.1 draft, on the synthetic
//! model of the frozen V4.1 oracle.
//!
//! The oracle's file carries a draft of 2 stages beside its layers.
//! The draft's keys are the V4.1 writer's, its tensors keep the checkpoint's names.
//! The generic loader finds the draft in that file.
//! The records hold what the V4.1 model, backend and draft gave on the same file.

use super::block_draft::BlockDraftMeta;
use super::wide_sparse_frozen as frozen;
use super::wide_sparse_names::ARCH;
use super::wide_sparse_oracle_tests::LAYOUTS;
use super::*;
use crate::inference::engine::model_backend::{GenericBackend, ModelBackend};
use crate::inference::generic_transformer::wide_sparse_toy::{
    real_entries_for, real_md_layout, VOCAB,
};
use crate::tensor::gguf_write::{write_gguf_with_metadata, GgufEntry};
use crate::tensor::quantized::gguf_file::{open_mapped, MappedGguf};
use crate::tensor::quantized::GgmlDType;

/// Width of a stage's query factor.
const Q_RANK: usize = 32;

/// Width of a stage's experts.
const INTER: usize = 64;

/// The draft the synthetic file carries for a model of hidden width `dim`.
///
/// Its ring is shorter than the prompt, so the prompt wraps it.
pub(crate) fn draft_config(dim: usize) -> BlockDraftMeta {
    BlockDraftMeta {
        stages: 2,
        block: 4,
        noise_token: VOCAB as u32 - 1,
        target_layers: vec![1, 2],
        markov_rank: 8,
        routed: 4,
        used: 2,
        window: 6,
        dim,
        streams: 4,
        heads: 2,
        head_dim: 64,
        rope_dim: 16,
        o_groups: 2,
        o_lora_rank: 32,
        gate_temp: 1.0,
        route_scale: 1.5,
        swiglu_limit: 10.0,
        norm_topk: true,
        rms_eps: 1e-6,
        rope_theta: 10_000.0,
        rope_factor: 1.0,
        original_context: 0,
        sinkhorn_iters: 20,
        hc_eps: 1e-6,
        vocab: VOCAB,
    }
}

/// `n` values in `center - amp..center + amp`, drawn from `name` by a 64-bit linear
/// congruential generator.
fn values(n: usize, name: &str, center: f32, amp: f32) -> Vec<f32> {
    let mut s = name.bytes().fold(1469598103934665603u64, |h, b| {
        (h ^ b as u64).wrapping_mul(1099511628211)
    });
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            center + ((s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * amp
        })
        .collect()
}

/// An F32 tensor `name` of `dims`, rows first.
fn entry(name: String, dims: Vec<usize>, center: f32, amp: f32) -> GgufEntry {
    let n = dims.iter().product();
    let data = values(n, &name, center, amp)
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    GgufEntry {
        name,
        dims,
        dtype: GgmlDType::F32,
        data,
    }
}

/// A projection `[out, inp]` whose products keep the scale of their input.
fn matrix(name: String, out: usize, inp: usize) -> GgufEntry {
    entry(name, vec![out, inp], 0.0, (1.0 / inp as f32).sqrt())
}

/// A norm's scale of `n` values near 1.
fn norm(name: String, n: usize) -> GgufEntry {
    entry(name, vec![n], 1.0, 0.1)
}

/// The tensors of the draft `c`, under the checkpoint's names.
pub(crate) fn draft_entries(c: &BlockDraftMeta) -> Vec<GgufEntry> {
    let (dim, hc) = (c.dim, c.streams);
    let mix = (2 + hc) * hc;
    let heads = c.heads * c.head_dim;
    let mut entries = Vec::new();
    for s in 0..c.stages {
        let p = |rest: &str| format!("mtp.{s}.{rest}");
        entries.extend([
            matrix(p("attn.wq_a.weight"), Q_RANK, dim),
            norm(p("attn.q_norm.weight"), Q_RANK),
            matrix(p("attn.wq_b.weight"), heads, Q_RANK),
            matrix(p("attn.wkv.weight"), c.head_dim, dim),
            norm(p("attn.kv_norm.weight"), c.head_dim),
            entry(p("attn.attn_sink"), vec![c.heads], 0.0, 0.5),
            matrix(
                p("attn.wo_a.weight"),
                c.o_groups * c.o_lora_rank,
                heads / c.o_groups,
            ),
            matrix(p("attn.wo_b.weight"), dim, c.o_groups * c.o_lora_rank),
            norm(p("attn_norm.weight"), dim),
            norm(p("ffn_norm.weight"), dim),
            matrix(p("ffn.gate.weight"), c.routed, dim),
            entry(p("ffn.gate.bias"), vec![c.routed], 0.0, 0.1),
        ]);
        let mut expert = |stem: String| {
            entries.extend([
                matrix(format!("{stem}.w1.weight"), INTER, dim),
                matrix(format!("{stem}.w3.weight"), INTER, dim),
                matrix(format!("{stem}.w2.weight"), dim, INTER),
            ]);
        };
        expert(p("ffn.shared_experts"));
        for e in 0..c.routed {
            expert(p(&format!("ffn.experts.{e}")));
        }
        for part in ["attn", "ffn"] {
            entries.extend([
                matrix(p(&format!("hc_{part}_fn")), mix, hc * dim),
                entry(p(&format!("hc_{part}_scale")), vec![3], 1.0, 0.5),
                entry(p(&format!("hc_{part}_base")), vec![mix], 0.0, 0.5),
            ]);
        }
    }
    let last = c.stages - 1;
    entries.extend([
        matrix(
            "mtp.0.main_proj.weight".to_string(),
            dim,
            dim * c.target_layers.len(),
        ),
        norm("mtp.0.main_norm.weight".to_string(), dim),
        norm(format!("mtp.{last}.norm.weight"), dim),
        entry(
            format!("mtp.{last}.markov_head.embed.weight"),
            vec![c.vocab, c.markov_rank],
            0.0,
            1.0,
        ),
        matrix(
            format!("mtp.{last}.markov_head.head.weight"),
            c.vocab,
            c.markov_rank,
        ),
    ]);
    entries
}

/// The synthetic model's file in a band layout, carrying the draft of [`draft_config`] when
/// `with_draft`.
///
/// Mapped twice, so each path takes its own mapping.
pub(crate) fn toy_files(
    (ratios, kv_src, index_src): (&[u32], &[u32], &[u32]),
    with_draft: bool,
) -> (MappedGguf, MappedGguf) {
    let bands: Vec<bool> = (0..ratios.len())
        .map(|l| ratios[l] != 0 || kv_src.contains(&(l as u32)) || index_src.contains(&(l as u32)))
        .collect();
    let mut md = real_md_layout(ratios, kv_src, index_src);
    let dim = md
        .iter()
        .find(|(k, _)| k.ends_with(".embedding_length"))
        .map(|(_, v)| v.to_u32().unwrap() as usize)
        .unwrap();
    let mut entries = real_entries_for(&bands);
    if with_draft {
        let c = draft_config(dim);
        md.extend(c.to_metadata(ARCH));
        entries.extend(draft_entries(&c));
    }
    // Unique per call: cargo runs the tests in parallel.
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = crate::test_dir(&format!("loken-block-draft-{seq}")).join("model.gguf");
    write_gguf_with_metadata(&path, &md, &entries).unwrap();
    let files = (open_mapped(&path).unwrap(), open_mapped(&path).unwrap());
    let _ = std::fs::remove_file(&path);
    files
}

/// The synthetic model's file in a band layout without a draft, and beside it a file that carries
/// the draft of [`draft_config`] alone, in a directory of their own.
///
/// Returns the model file's path.
/// The caller removes its directory.
pub(crate) fn toy_with_companion(
    (ratios, kv_src, index_src): (&[u32], &[u32], &[u32]),
) -> std::path::PathBuf {
    let bands: Vec<bool> = (0..ratios.len())
        .map(|l| ratios[l] != 0 || kv_src.contains(&(l as u32)) || index_src.contains(&(l as u32)))
        .collect();
    let md = real_md_layout(ratios, kv_src, index_src);
    let dim = md
        .iter()
        .find(|(k, _)| k.ends_with(".embedding_length"))
        .map(|(_, v)| v.to_u32().unwrap() as usize)
        .unwrap();
    let c = draft_config(dim);
    // Unique per call: cargo runs the tests in parallel.
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = crate::test_dir(&format!("loken-block-draft-companion-{seq}"));
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("model.gguf");
    write_gguf_with_metadata(&model, &md, &real_entries_for(&bands)).unwrap();
    write_gguf_with_metadata(
        &dir.join("draft.gguf"),
        &c.to_metadata(ARCH),
        &draft_entries(&c),
    )
    .unwrap();
    model
}

/// The generic model of `file`, every layer on the host.
pub(crate) fn generic_of(file: MappedGguf) -> GenericHeteroTransformer {
    let MappedGguf { content, mmap, .. } = file;
    let layers = content
        .metadata
        .iter()
        .find(|(k, _)| k.ends_with(".block_count"))
        .map(|(_, v)| v.to_u32().unwrap() as usize)
        .unwrap();
    let plan = HeteroPlan::calculate_with_kv(layers, 1 << 20, &[], &[], 1.0, 0);
    GenericHeteroTransformer::from_gguf(content, &mmap[..], &HashMap::new(), &plan).unwrap()
}

/// The prompt of the oracle's synthetic model.
pub(crate) fn prompt() -> Vec<u32> {
    (0..24).map(|i| (i * 7 + 3) % VOCAB as u32).collect()
}

fn ids(tokens: &[u32]) -> Tensor {
    Tensor::from_vec(tokens.to_vec(), (1, tokens.len()), &Device::Cpu).unwrap()
}

/// Each row of `vocab` logits of `t`, whatever its rank.
fn rows(t: &Tensor) -> Vec<Vec<f32>> {
    let v = t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    v.chunks_exact(VOCAB).map(<[f32]>::to_vec).collect()
}

/// The greedy choice: the last of the largest.
fn argmax(row: &[f32]) -> u32 {
    row.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap()
}

/// The rows the capture of `model`'s block draft holds, by position.
fn captured(model: &GenericHeteroTransformer) -> Vec<(usize, Vec<f32>)> {
    model
        .wide_sparse
        .as_ref()
        .and_then(|ws| ws.draft.as_ref())
        .expect("the model carries a block draft")
        .capture
        .rows()
}

/// The generic loader finds the draft the file carries, and a file without one gives a model
/// without one.
#[test]
fn the_generic_model_takes_the_draft_its_file_carries() {
    for layout in LAYOUTS {
        let (file, _) = toy_files(layout, true);
        let model = generic_of(file);
        assert!(model.has_block_draft());
        assert!(GenericBackend(model).capabilities().native_draft);
        let (file, _) = toy_files(layout, false);
        let model = generic_of(file);
        assert!(!model.has_block_draft());
        assert!(!GenericBackend(model).capabilities().native_draft);
    }
}

/// A model with a block draft can be cut: each range gives up the draft, and a prompt through
/// the head and the tail gives the bits of the whole model with its draft.
#[test]
fn a_cut_model_gives_up_its_draft_and_runs_as_the_whole_model() {
    let bits = |t: Tensor| -> Vec<u32> {
        let v = t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        v.iter().map(|x| x.to_bits()).collect()
    };
    for layout in LAYOUTS {
        let make = || generic_of(toy_files(layout, true).0);
        let mut whole = make();
        assert_eq!(whole.segment_unsupported_reason(), None);
        let n = whole.segment_layers();
        let tokens = prompt();
        let want = bits(whole.forward(&ids(&tokens), 0).unwrap());
        for cut in 1..n {
            let mut head = make();
            head.narrow_to_layers(0, cut).unwrap();
            let mut tail = make();
            tail.narrow_to_layers(cut, n).unwrap();
            for range in [&head, &tail] {
                assert!(!range.has_block_draft(), "cut at {cut}");
                assert!(
                    range
                        .layers
                        .iter()
                        .all(|l| l.sinkhorn.as_ref().is_none_or(|b| b.capture.is_none())),
                    "cut at {cut}: no layer adds to a capture"
                );
            }
            let boundary = head.wide_head_forward(&ids(&tokens), 0, false).unwrap();
            let got = bits(tail.wide_tail_forward(&boundary, false).unwrap());
            assert_eq!(got, want, "cut at {cut}");
        }
    }
}

/// The rows the generic capture holds have the recorded bits of the rows the V4.1 state
/// captured at the draft's target layers: the last window of a prompt, then each decoded token's.
#[test]
fn the_capture_holds_the_bits_the_v41_state_captures() {
    for (n, layout) in LAYOUTS.into_iter().enumerate() {
        let (file, _) = toy_files(layout, true);
        let c = BlockDraftMeta::from_metadata(&file.content.metadata)
            .unwrap()
            .unwrap();
        let mut model = generic_of(file);

        let prompt = prompt();
        model.forward(&ids(&prompt), 0).unwrap();
        let got = captured(&model);
        let first = prompt.len() - c.window;
        assert_eq!(
            got.iter().map(|(p, _)| *p).collect::<Vec<_>>(),
            (first..prompt.len()).collect::<Vec<_>>()
        );
        let rows: Vec<f32> = got.iter().flat_map(|(_, row)| row.clone()).collect();
        frozen::expect(
            "draft",
            &format!("l{n} prompt rows"),
            &format!("{} {}", got.len(), frozen::digest_f32(&rows)),
        );

        for (j, &t) in [5u32, 9, 13].iter().enumerate() {
            let pos = prompt.len() + j;
            model.forward(&ids(&[t]), pos).unwrap();
            let got = captured(&model);
            let (last, row) = got.last().unwrap();
            assert_eq!(*last, pos);
            frozen::expect_f32("draft", &format!("l{n} decoded {pos}"), row);
        }
    }
}

/// The generic draft guesses what the V4.1 draft guessed, round after round, from the same file:
/// after the prompt, after each verify kept whole or cut back, and after a decoded token.
///
/// The verified blocks hold the draft's guesses, or tokens the model rejects when it has none.
/// The greedy choice of every verified row is the one the V4.1 path made.
#[test]
#[cfg_attr(not(feature = "long-tests"), ignore = "a long run on the host")]
fn the_generic_draft_guesses_as_the_v41_draft() {
    for (n, layout) in LAYOUTS.into_iter().enumerate() {
        let (file, _) = toy_files(layout, true);
        let k = BlockDraftMeta::from_metadata(&file.content.metadata)
            .unwrap()
            .unwrap()
            .block
            - 1;
        let mut generic = GenericBackend(generic_of(file));
        let vocab = VOCAB as u32;
        let key = |what: String| format!("l{n} {what}");

        let prompt = prompt();
        let got = rows(&generic.forward(&ids(&prompt), 0).unwrap());
        let mut next = argmax(got.last().unwrap());
        frozen::expect("draft", &key("first".into()), &format!("{next}"));
        let mut pos = prompt.len();
        let (mut asked, mut kept_whole, mut cut) = (0, 0, 0);
        for round in 0..12 {
            let want = generic.native_draft_tokens(next, k);
            frozen::expect_debug("draft", &key(format!("round{round} guesses")), &want);
            asked += usize::from(!want.is_empty());
            assert!(
                generic.native_draft_tokens(next, k).is_empty(),
                "round {round}: a second ask before the cache moves"
            );
            if round % 4 == 3 {
                let got = rows(&generic.forward(&ids(&[next]), pos).unwrap());
                let chosen = argmax(got.last().unwrap());
                let chose = key(format!("round{round} chosen"));
                frozen::expect("draft", &chose, &format!("{chosen}"));
                next = chosen;
                pos += 1;
                continue;
            }
            let mut guess = match want.is_empty() {
                true => vec![(next + 1) % vocab, (next + 2) % vocab],
                false => want,
            };
            // Every 4th round the last guess is wrong, so that a verify is cut back.
            if round % 4 == 1 {
                if let Some(last) = guess.last_mut() {
                    *last = (*last + 1) % vocab;
                }
            }
            let mut block = vec![next];
            block.extend(&guess);
            let want: Vec<u32> = rows(&generic.forward_all(&ids(&block), pos).unwrap())
                .iter()
                .map(|r| argmax(r))
                .collect();
            frozen::expect_debug("draft", &key(format!("round{round} verified")), &want);
            let accepted = guess.iter().zip(&want).take_while(|(g, c)| g == c).count();
            let keep = accepted + 1;
            if keep == block.len() {
                kept_whole += 1;
            } else {
                cut += 1;
            }
            generic.trim_kv(pos + keep);
            next = want[accepted];
            pos += keep;
        }
        eprintln!("rounds with a guess {asked}, verifies kept whole {kept_whole}, cut back {cut}");
        assert!(cut > 0, "a verify was cut back");
    }
}
