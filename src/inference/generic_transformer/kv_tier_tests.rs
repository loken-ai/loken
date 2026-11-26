//! A model whose attending layers keep their pages in host memory past the card's positions
//! computes the logits of the same model whose cache holds the whole sequence.

use super::state_cache_tests::floats;
use super::tiny_model;
use super::GenericHeteroTransformer;
use crate::inference::cache::kv_host_tier::{Selection, TierLoad, TierPlan};
use crate::tensor::{Device, Tensor};

const LAYERS: usize = 3;
/// Positions of a page, and pages each layer holds on its device.
const PAGE: usize = 2;
const SLOTS: usize = 3;

fn ids(toks: &[u32]) -> Tensor {
    Tensor::new(toks, &Device::Cpu)
        .unwrap()
        .unsqueeze(0)
        .unwrap()
}

/// A tier of `SLOTS` pages of `PAGE` positions that reaches the tiny model's context.
fn load(selection: Selection) -> TierLoad {
    TierLoad {
        plan: TierPlan {
            slots: SLOTS,
            fetch_per_step: SLOTS,
            selection,
        },
        page: PAGE,
        reach: 64,
    }
}

/// The largest difference between 2 rows of logits is at most `tol` of the largest logit.
fn close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    let off = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(off <= tol * scale, "{what}: off by {off} of {scale}");
}

/// The prompt in chunks, then decode steps, then a cut and another reply, the logits of every
/// forward of `tiered` within `tol` of `whole`.
fn same_logits(
    tiered: &mut GenericHeteroTransformer,
    whole: &mut GenericHeteroTransformer,
    tol: f32,
) {
    let prompt: Vec<u32> = (0..15)
        .map(|i| (i * 7 + 3) % tiny_model::VOCAB as u32)
        .collect();
    let mut pos = 0;
    for chunk in prompt.chunks(5) {
        let got = floats(&tiered.forward(&ids(chunk), pos).unwrap());
        let want = floats(&whole.forward(&ids(chunk), pos).unwrap());
        close(&got, &want, tol, &format!("prompt rows {pos}.."));
        pos += chunk.len();
    }
    assert!(
        tiered.layers.iter().any(|l| l.kv_tier_engaged()),
        "the prompt passed the card's positions"
    );
    for t in [4u32, 9, 1, 7, 2, 5] {
        let got = floats(&tiered.forward(&ids(&[t]), pos).unwrap());
        let want = floats(&whole.forward(&ids(&[t]), pos).unwrap());
        close(&got, &want, tol, &format!("decode at {pos}"));
        pos += 1;
    }
    assert_eq!(tiered.kv_len(), Some(pos));
    // A cut past the card's positions, then one under them.
    for cut in [12usize, 4] {
        tiered.trim_kv(cut);
        whole.trim_kv(cut);
        assert_eq!(tiered.kv_len(), Some(cut));
        let reply = [3u32, 8, 6, 10, 1, 2, 9, 4];
        let mut at = cut;
        for t in reply {
            let got = floats(&tiered.forward(&ids(&[t]), at).unwrap());
            let want = floats(&whole.forward(&ids(&[t]), at).unwrap());
            close(
                &got,
                &want,
                tol,
                &format!("after the cut to {cut}, decode at {at}"),
            );
            at += 1;
        }
    }
}

#[test]
fn every_page_attended_gives_the_logits_of_the_whole_cache() {
    let path = tiny_model::write("kv-tier", LAYERS);
    let mut tiered = tiny_model::load(&path, LAYERS);
    let mut whole = tiny_model::load(&path, LAYERS);
    assert!(tiered.attach_kv_tier(&load(Selection::Every), 64));
    assert!(tiered.has_kv_tier());
    same_logits(&mut tiered, &mut whole, 1e-4);
    tiny_model::remove(&path);
}

#[test]
fn a_selecting_tier_decodes_past_the_card() {
    let path = tiny_model::write("kv-tier-top", LAYERS);
    let mut m = tiny_model::load(&path, LAYERS);
    assert!(m.attach_kv_tier(&load(Selection::Top(1)), 64));
    let prompt: Vec<u32> = (0..12)
        .map(|i| (i * 5 + 1) % tiny_model::VOCAB as u32)
        .collect();
    let mut logits = floats(&m.forward(&ids(&prompt), 0).unwrap());
    for pos in prompt.len()..prompt.len() + 8 {
        let next = super::state_cache_tests::argmax(&logits) as u32;
        logits = floats(&m.forward(&ids(&[next]), pos).unwrap());
        assert!(logits.iter().all(|v| v.is_finite()), "decode at {pos}");
    }
    assert_eq!(m.kv_len(), Some(prompt.len() + 8));
    tiny_model::remove(&path);
}

/// The tier on cards: one card, then the layers over 2 cards when the machine has them.
#[cfg(feature = "gpu")]
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs a CUDA card")]
fn every_page_attended_on_cards_gives_the_logits_of_the_whole_cache() {
    let path = tiny_model::write("kv-tier-card", LAYERS);
    let runs: Vec<Vec<(usize, usize)>> = match Device::new_cuda(1).is_ok() {
        true => vec![vec![(0, 0)], vec![(0, 0), (1, 1)]],
        false => vec![vec![(0, 0)]],
    };
    for runs in runs {
        let mut tiered = tiny_model::load_on_cards(&path, LAYERS, &runs);
        let mut whole = tiny_model::load_on_cards(&path, LAYERS, &runs);
        assert!(tiered.attach_kv_tier(&load(Selection::Every), 64));
        // The card's attention kernels and the tier's products round apart.
        same_logits(&mut tiered, &mut whole, 1e-3);
    }
    tiny_model::remove(&path);
}
