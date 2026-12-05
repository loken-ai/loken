//! A model whose cache is cut over cards takes a prompt another instance read, and gives one it
//! read: the rows travel in the order of their positions, and the ranges are cut again for the
//! cards of the instance that takes them.
//! The decode state of a hybrid with such a cache travels between instances too.

use super::state_cache_tests::{argmax, floats, prompt, write_hybrid};
use super::tiny_model;
use super::GenericHeteroTransformer;
use crate::tensor::{Device, Tensor};

const LAYERS: usize = 3;
/// Blocks of the hybrid of the state cache tests.
const HYBRID_LAYERS: usize = 4;

/// The model at `path` of `layers` blocks on card 0, its cache cut over 2 cards when `cut`.
/// A single card holds both ranges when no second one is there.
fn load(path: &std::path::Path, layers: usize, cut: bool) -> GenericHeteroTransformer {
    let mut m = tiny_model::load_on_card(path, layers);
    if cut {
        let second = usize::from(Device::new_cuda(1).is_ok());
        let cards = [
            Device::new_cuda(0).unwrap(),
            Device::new_cuda(second).unwrap(),
        ];
        assert!(m.attach_context_shards(&cards) > 0, "no layer was cut");
    }
    m
}

fn ids(toks: &[u32]) -> Tensor {
    Tensor::new(toks, &Device::Cpu)
        .unwrap()
        .unsqueeze(0)
        .unwrap()
}

/// The largest difference between 2 rows of logits.
fn worst(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max)
}

/// The bound of the hand-over of a layer split across cards (`tp_tests`).
fn close(got: &[f32], want: &[f32], what: &str) {
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    let off = worst(got, want);
    assert!(off <= 1e-4 * scale, "{what}: off by {off} of {scale}");
}

/// The logits `got` of a model that took a decode state another model read, compared with
/// `alone`, the logits that model computes reading the prompt itself, and with `reader`, the
/// logits of the model that read it, all decoding the same tokens.
///
/// `got` is no farther from `alone` than `reader` is, or than the bound of `close`.
fn near_the_reader(got: &[f32], alone: &[f32], reader: &[f32], what: &str) {
    let scale = alone.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    let (off, apart) = (worst(got, alone), worst(reader, alone));
    eprintln!(
        "{what}: off by {off}, the reader by {apart}, the bound of close {}",
        1e-4 * scale
    );
    assert!(
        off <= apart.max(1e-4 * scale),
        "{what}: off by {off} of {scale}, the reader by {apart}"
    );
}

/// The distance from `x` to the next F16 value away from zero: one F16 spacing at `x`.
fn spacing(x: f32) -> f32 {
    let h = half::f16::from_f32(x.abs());
    half::f16::from_bits(h.to_bits() + 1).to_f32() - h.to_f32()
}

/// `x` moved by one F16 spacing away from zero.
fn moved(x: f32) -> f32 {
    x + spacing(x).copysign(x)
}

/// The logits of `TOKENS` decoded by `model` after it takes `rows` as the cache of `PROMPT`.
fn decoded(
    model: &mut GenericHeteroTransformer,
    rows: crate::inference::engine::model_backend::KvRows,
    dtype: u8,
) -> Vec<Vec<f32>> {
    model
        .import_kv_snapshot(PROMPT.to_vec(), PROMPT.len(), rows, dtype)
        .unwrap();
    let (index, held) = model.best_kv_snapshot(&ASKED).unwrap();
    assert_eq!(held, PROMPT.len(), "the taker kept the prompt");
    model.restore_kv_snapshot(index).unwrap();
    TOKENS
        .iter()
        .enumerate()
        .map(|(i, &t)| floats(&model.forward(&ids(&[t]), PROMPT.len() + i).unwrap()))
        .collect()
}

/// The bound on how far `got`, the logits of a model that took `taken`, may sit from `alone`,
/// the logits it decodes from `own`, the rows it computes reading the prompt itself.
///
/// A row value a cut cache holds is the F16 rounding of the value the cut layer projects.
/// A whole cache holds its values in F32.
/// The cut layer projects and rotates outside the fused kernels a whole layer uses.
/// Its values differ from the whole layer's in their last F32 bits, far below an F16 spacing.
/// So a value of the first layer that crosses sits within one F16 spacing of the value of `own`.
/// Half a spacing is the F16 rounding, at most 2^-11 of the value.
/// The test checks that premise for each value of the first layer.
/// A later layer's values also carry that rounding through the prompt's read of the layers below.
///
/// To first order, a logit moves by the sum of the shares of the values' gaps.
/// `probe` decodes with one value of `own` moved by one F16 spacing, alone.
/// A value's share is what that move gives the logit, times the value's gap in spacings.
/// The sum of the shares' magnitudes bounds the move of the logit.
fn handed(
    got: &[Vec<f32>],
    alone: &[Vec<f32>],
    own: &crate::inference::engine::model_backend::KvRows,
    taken: &crate::inference::engine::model_backend::KvRows,
    mut probe: impl FnMut(crate::inference::engine::model_backend::KvRows) -> Vec<Vec<f32>>,
    what: &str,
) {
    assert_eq!(
        probe(own.clone()),
        alone,
        "{what}: its own rows taken back moved a logit"
    );
    let mut bound: Vec<Vec<f32>> = alone.iter().map(|l| vec![0f32; l.len()]).collect();
    for (layer, (mine, theirs)) in own.iter().zip(taken).enumerate() {
        let (Some(mine), Some(theirs)) = (mine, theirs) else {
            assert!(
                mine.is_none() && theirs.is_none(),
                "{what}: layer {layer} kept no rows"
            );
            continue;
        };
        let mut widest = 0f32;
        for (part, (values, crossed)) in [(&mine.0, &theirs.0), (&mine.1, &theirs.1)]
            .into_iter()
            .enumerate()
        {
            for (i, (&x, &y)) in values.iter().zip(crossed.iter()).enumerate() {
                let gap = (y - x).abs() / spacing(x);
                widest = widest.max(gap);
                assert!(
                    layer > 0 || gap <= 1.0,
                    "{what}: value {i} of part {part} of the first layer crossed as {y}, not \
                     within one F16 spacing of {x}"
                );
                if gap == 0.0 {
                    continue;
                }
                let mut rows = own.clone();
                let row = rows[layer].as_mut().unwrap();
                let values = if part == 0 { &mut row.0 } else { &mut row.1 };
                values[i] = moved(x);
                for (b, (p, a)) in bound.iter_mut().zip(probe(rows).iter().zip(alone)) {
                    for (b, (p, a)) in b.iter_mut().zip(p.iter().zip(a)) {
                        *b += gap * (p - a).abs();
                    }
                }
            }
        }
        eprintln!("{what}: layer {layer} crossed within {widest} F16 spacings");
    }
    for (t, ((g, a), b)) in got.iter().zip(alone).zip(&bound).enumerate() {
        let off = g.iter().zip(a).map(|(g, a)| (g - a).abs());
        let (mut worst, mut room) = (0f32, f32::INFINITY);
        for (o, b) in off.zip(b) {
            worst = worst.max(o);
            room = room.min(b - o);
            assert!(
                o <= *b,
                "{what}: token {t} off by {o}, the bound of the rows {b}"
            );
        }
        eprintln!("{what}: token {t} off by at most {worst}, at least {room} below the bound");
    }
}

/// The prompt a model reads and hands over.
const PROMPT: [u32; 6] = [1, 4, 2, 9, 3, 5];
/// The prompt, then a token: what the taker asks its snapshots for.
const ASKED: [u32; 7] = [1, 4, 2, 9, 3, 5, 8];
/// The tokens decoded after the prompt.
const TOKENS: [u32; 3] = [8, 2, 6];

/// The rows a prompt leaves are handed over between a model whose cache is cut over cards and
/// one whose cache is whole, both ways, and between 2 cut caches.
/// The model that takes them decodes on to the logits it computes reading the prompt itself:
/// bit for bit between 2 cut caches, within the bound of the F16 rows that cross otherwise.
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs a CUDA card")]
fn rows_of_a_cut_cache_are_handed_over_both_ways() {
    let path = tiny_model::write("cut-handover", LAYERS);
    let check = |from_cut: bool, to_cut: bool| {
        let mut from = load(&path, LAYERS, from_cut);
        let mut to = load(&path, LAYERS, to_cut);
        let mut alone = load(&path, LAYERS, to_cut);
        // The snapshot of the prompt each model reads itself.
        let read = |m: &mut GenericHeteroTransformer| {
            m.reserve_context(PROMPT.len());
            m.forward(&ids(&PROMPT), 0).unwrap();
            m.snapshot_kv(PROMPT.to_vec(), PROMPT.len()).unwrap();
            let (index, held) = m.best_kv_snapshot(&ASKED).unwrap();
            assert_eq!(held, PROMPT.len(), "the reader kept the prompt");
            let dtype = m.kv_snapshot_dtype(index).unwrap_or(0);
            (m.export_kv_rows(index, 0, held).unwrap(), dtype)
        };
        let (kv, dtype) = read(&mut from);
        assert_eq!(from.kv_layout(), to.kv_layout(), "one layout for both");
        to.import_kv_snapshot(PROMPT.to_vec(), PROMPT.len(), kv.clone(), dtype)
            .unwrap();
        let (imported, _) = to.best_kv_snapshot(&ASKED).unwrap();
        // A cut cache keeps rows in F16: rows a whole cache held wider come back rounded.
        let taken = to.export_kv_rows(imported, 0, PROMPT.len()).unwrap();
        if from_cut || !to_cut {
            assert!(taken == kv);
        }
        to.restore_kv_snapshot(imported).unwrap();
        // The prefill takes its ranges' blocks as the engine's does, so both read the same blocks.
        let (own, own_dtype) = read(&mut alone);
        let what = format!("from the cut {from_cut} to the cut {to_cut}");
        let (mut got, mut want) = (Vec::new(), Vec::new());
        for (i, &t) in TOKENS.iter().enumerate() {
            let at = PROMPT.len() + i;
            got.push(floats(&to.forward(&ids(&[t]), at).unwrap()));
            want.push(floats(&alone.forward(&ids(&[t]), at).unwrap()));
        }
        if from_cut == to_cut {
            assert!(got == want, "{what}: not bit for bit");
        } else {
            let mut probe = load(&path, LAYERS, to_cut);
            handed(
                &got,
                &want,
                &own,
                &taken,
                |rows| decoded(&mut probe, rows, own_dtype),
                &what,
            );
        }
    };
    check(false, true);
    check(true, false);
    check(true, true);
    tiny_model::remove(&path);
}

/// A conversation on a model whose cache is cut over cards resumes its second turn from the
/// snapshot of its first, after another prompt took the cache.
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs a CUDA card")]
fn a_cut_cache_resumes_a_conversation_from_its_snapshot() {
    let path = tiny_model::write("cut-turns", LAYERS);
    let first = [1u32, 4, 2, 9, 3, 5, 8];
    let second = [1u32, 4, 2, 9, 3, 5, 8, 2, 6, 7];
    let mut m = load(&path, LAYERS, true);
    let mut alone = load(&path, LAYERS, true);
    m.forward(&ids(&first), 0).unwrap();
    m.snapshot_kv(first.to_vec(), first.len()).unwrap();
    m.forward(&ids(&[7, 7, 6, 3]), 0).unwrap();
    let (index, held) = m.best_kv_snapshot(&second).unwrap();
    assert_eq!(held, first.len(), "the first turn is kept");
    let (_, len) = m.restore_kv_snapshot(index).unwrap();
    assert_eq!(len, first.len());
    close(
        &floats(&m.forward(&ids(&second[len..]), len).unwrap()),
        &floats(&alone.forward(&ids(&second), 0).unwrap()),
        "the second turn",
    );
    tiny_model::remove(&path);
}

/// The decode state of a hybrid whose global layer's cache is cut over cards is handed over
/// between it and the hybrid whole, both ways.
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs a CUDA card")]
fn the_state_of_a_hybrid_with_a_cut_cache_is_handed_over_both_ways() {
    hybrid_state_is_handed_over("cut-state", &|path, cut| load(path, HYBRID_LAYERS, cut));
}

/// A model built by `apart`, the hybrid with its cache cut over cards, and the hybrid whole
/// hand their decode state over to each other.
/// The model that takes it resumes from the reader's logits, then decodes on to the logits it
/// computes reading the prompt itself, as [`near_the_reader`] compares them.
fn hybrid_state_is_handed_over(
    tag: &str,
    apart: &dyn Fn(&std::path::Path, bool) -> GenericHeteroTransformer,
) {
    let dir = super::state_cache_tests::scratch_dir(tag);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("hybrid.gguf");
    write_hybrid(&file);
    let tokens = prompt(53);
    for from_cut in [false, true] {
        let mut reader = apart(&file, from_cut);
        let mut decoder = apart(&file, !from_cut);
        let mut alone = apart(&file, !from_cut);
        let what =
            |s: &str| format!("{tag}: {s} after the hand-over from the model apart {from_cut}");
        assert!(reader.carries_handover_state() && decoder.carries_handover_state());
        let (a, b) = (reader.state_layout(1), decoder.state_layout(1));
        assert_eq!(
            (a.kinds, a.geometry),
            (b.kinds, b.geometry),
            "{}",
            what("one layout for both")
        );
        reader.reserve_context(tokens.len());
        let logits = reader.forward(&ids(&tokens), 0).unwrap();
        reader.snapshot_prefix(&tokens, &logits).unwrap();
        let index = reader.state_snapshot_covering(&tokens).unwrap();
        let bytes = reader.export_state(index).unwrap();
        decoder.import_state(tokens.clone(), &bytes).unwrap();
        let (covered, resumed) = decoder.try_restore_prefix(&tokens).unwrap().unwrap();
        assert_eq!(covered, tokens.len());
        assert!(
            floats(&resumed) == floats(&logits),
            "{}",
            what("the reader's logits")
        );
        // The prefill takes its ranges' blocks as the engine's does, so both read the same blocks.
        alone.reserve_context(tokens.len());
        let read = alone.forward(&ids(&tokens), 0).unwrap();
        let mut next = argmax(&floats(&read)) as u32;
        for at in tokens.len()..tokens.len() + 4 {
            let want = floats(&alone.forward(&ids(&[next]), at).unwrap());
            near_the_reader(
                &floats(&decoder.forward(&ids(&[next]), at).unwrap()),
                &want,
                &floats(&reader.forward(&ids(&[next]), at).unwrap()),
                &what(&format!("position {at}")),
            );
            next = argmax(&want) as u32;
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
