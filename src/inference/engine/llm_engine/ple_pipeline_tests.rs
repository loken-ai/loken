//! A model with per-layer inputs cut across nodes on loopback, through the head backend: the
//! boundary carries the hidden state and the per-layer inputs of the layers after the sender.
//!
//! Head plus tail give the bits of the model run whole on 1 node, for a prompt and the decode
//! steps after it.

use crate::inference::engine::model_backend::{GenericBackend, ModelBackend};
use crate::inference::engine::pipeline_head::PipelineHeadBackend;
use crate::inference::generic_transformer::{tiny_model, GenericHeteroTransformer};
use crate::inference::place::layer_executor::HeteroPlan;
use crate::tensor::{Device, Tensor};

/// Blocks of the toy model: a cut sits at every one of its inner ends.
const LAYERS: usize = 3;

/// The tokens the decode steps feed, and the position each sits at.
fn decodes() -> Vec<(u32, usize)> {
    [(3u32, 4usize), (7, 5), (5, 6)].to_vec()
}

/// The prompt read at position 0.
fn prompt() -> Vec<u32> {
    [1u32, 4, 2, 9].to_vec()
}

fn ids(v: &[u32]) -> Tensor {
    Tensor::from_vec(v.to_vec(), (1usize, v.len()), &Device::Cpu).unwrap()
}

/// The logits as the bits each float holds, so a cut is compared without a tolerance.
fn bits(t: &Tensor) -> Vec<u32> {
    t.flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

/// The share `[from, to)` of the model at `path`, loaded as the engine loads a layer share: the
/// plan over the share's layers moved to their place in the stack of `layers`.
fn share_of(
    path: &std::path::Path,
    from: usize,
    to: usize,
    layers: usize,
) -> GenericHeteroTransformer {
    let plan =
        HeteroPlan::calculate_with_kv(to - from, 1 << 20, &[], &[], 1.0, 0).shifted(from, layers);
    let g = crate::tensor::quantized::gguf_file::open_mapped(path).unwrap();
    let bytes = g.mmap.clone();
    GenericHeteroTransformer::from_gguf(
        g.content,
        &bytes[..],
        &std::collections::HashMap::new(),
        &plan,
    )
    .unwrap()
}

/// A tail serving `tail` on a loopback port, as a node serves a share.
///
/// Returns its address and the thread that ends when the head hangs up.
fn serve(tail: GenericHeteroTransformer) -> (std::net::SocketAddr, std::thread::JoinHandle<()>) {
    assert_eq!(
        tail.segment_unsupported_reason(),
        None,
        "the share the tail loads can be cut"
    );
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        crate::inference::serve::pipeline_segment::serve_segment(tail, None, listener).unwrap();
    });
    (addr, server)
}

/// The tiny PLE model loads with `ple_dim > 0`, and every share of it can be cut.
#[test]
fn a_ple_share_loads_with_per_layer_inputs_and_can_be_cut() {
    let path = tiny_model::write_ple("ple-share", LAYERS);
    for cut in 1..LAYERS {
        for (from, to) in [(0, cut), (cut, LAYERS)] {
            let share = share_of(&path, from, to, LAYERS);
            assert_eq!(share.segment_range(), (from, to, LAYERS), "cut at {cut}");
            assert_eq!(share.segment_unsupported_reason(), None, "cut at {cut}");
        }
    }
    let whole = tiny_model::load(&path, LAYERS);
    assert!(
        whole.segment_ple_dim() > 0,
        "the PLE model loads with per-layer inputs"
    );
    assert_eq!(
        whole.segment_unsupported_reason(),
        None,
        "a PLE model can be cut"
    );
    let (boundary, ple) = share_of(&path, 0, 1, LAYERS)
        .segment_head_forward(&ids(&[1, 4, 2]), 0)
        .unwrap();
    assert_eq!(
        boundary.dims().to_vec(),
        vec![1, 3, whole.stream_width()],
        "the boundary the head hands on",
    );
    assert_eq!(
        ple.as_ref().map(|p| p.len()),
        Some(LAYERS - 1),
        "the per-layer inputs of the layers after the head",
    );
    tiny_model::remove(&path);
}

/// At every cut, the head backend loaded as the share `[0, cut)` over a tail on loopback gives
/// the bits of the whole model's backend: a prompt and the decode steps after it.
#[test]
fn a_ple_head_and_tail_give_the_bits_of_the_whole_model() {
    let path = tiny_model::write_ple("ple-loopback", LAYERS);
    for cut in 1..LAYERS {
        let (addr, server) = serve(share_of(&path, cut, LAYERS, LAYERS));
        let mut head =
            match PipelineHeadBackend::connect(share_of(&path, 0, cut, LAYERS), addr, cut) {
                Ok(head) => head,
                Err((_, e)) => panic!("{e}"),
            };
        let mut whole = GenericBackend(tiny_model::load(&path, LAYERS));
        let label = format!("cut at {cut}");
        assert_eq!(
            head.capabilities().trim_kv,
            whole.capabilities().trim_kv,
            "{label}: the cut of the cache",
        );
        let mut step = |name: &str, f: &dyn Fn(&mut dyn ModelBackend) -> Tensor| {
            let want = bits(&f(&mut whole));
            let got = bits(&f(&mut head));
            assert_eq!(got, want, "{label}: {name}");
        };
        step("prompt", &|m| m.forward(&ids(&prompt()), 0).unwrap());
        for (tok, at) in decodes() {
            step(&format!("decode at {at}"), &|m| {
                m.forward(&ids(&[tok]), at).unwrap()
            });
        }
        assert!(head.unusable().is_none(), "{label}");
        drop(head);
        server.join().unwrap();
    }
    tiny_model::remove(&path);
}
