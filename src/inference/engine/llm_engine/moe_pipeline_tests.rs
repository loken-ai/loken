//! A mixture-of-experts model whose routed experts sit in host memory, cut across nodes on loopback
//! through the head backend: each segment holds and runs the experts of its own layers, and the
//! boundary hands on the residual between them.
//!
//! Head plus tail give the bits of the model run whole on 1 node, for a prompt and the decode
//! steps after it.

use crate::inference::engine::model_backend::{GenericBackend, ModelBackend};
use crate::inference::engine::pipeline_head::PipelineHeadBackend;
use crate::inference::generic_transformer::{tiny_model, GenericHeteroTransformer};
use crate::inference::place::layer_executor::HeteroPlan;
use crate::tensor::{Device, Tensor};

/// Blocks of the tiny mixture: a cut sits at every one of its inner ends.
const LAYERS: usize = 3;

/// The prompt read at position 0.
fn prompt() -> Vec<u32> {
    [1u32, 4, 2, 9].to_vec()
}

/// The tokens the decode steps feed, and the position each sits at.
fn decodes() -> Vec<(u32, usize)> {
    [(3u32, 4usize), (7, 5), (5, 6)].to_vec()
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

/// Whether any layer of `model` holds its experts in host memory, the case the test names.
fn experts_on_host(model: &GenericHeteroTransformer) -> bool {
    model
        .layers()
        .iter()
        .any(|l| l.moe.as_ref().is_some_and(|m| m.experts_on_host()))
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

/// A share of the tiny mixture holds its own layers, can be cut, and keeps its experts in host
/// memory: the case the pipeline test names.
#[test]
fn a_mixture_share_can_be_cut_and_its_experts_are_on_the_host() {
    let path = tiny_model::write_moe("moe-share", LAYERS);
    for cut in 1..LAYERS {
        for (from, to) in [(0, cut), (cut, LAYERS)] {
            let share = share_of(&path, from, to, LAYERS);
            assert_eq!(share.segment_range(), (from, to, LAYERS), "cut at {cut}");
            assert_eq!(share.segment_unsupported_reason(), None, "cut at {cut}");
            assert!(
                experts_on_host(&share),
                "the share's experts sit on the host"
            );
        }
    }
    let whole = tiny_model::load(&path, LAYERS);
    assert_eq!(
        whole.segment_unsupported_reason(),
        None,
        "a mixture whose experts are on the host can be cut"
    );
    assert!(
        experts_on_host(&whole),
        "the whole model's experts sit on the host"
    );
    tiny_model::remove(&path);
}

/// At every cut, the head backend loaded as the share `[0, cut)` over a tail on loopback gives
/// the bits of the whole model's backend: a prompt and the decode steps after it.
#[test]
fn a_mixture_head_and_tail_give_the_bits_of_the_whole_model() {
    let path = tiny_model::write_moe("moe-loopback", LAYERS);
    for cut in 1..LAYERS {
        let tail = share_of(&path, cut, LAYERS, LAYERS);
        let head_share = share_of(&path, 0, cut, LAYERS);
        let whole_share = tiny_model::load(&path, LAYERS);
        let label = format!("cut at {cut}");
        assert!(
            experts_on_host(&tail),
            "{label}: the tail's experts sit on the host"
        );
        assert!(
            experts_on_host(&head_share),
            "{label}: the head's experts sit on the host",
        );
        assert!(
            experts_on_host(&whole_share),
            "{label}: the whole model's experts sit on the host",
        );
        let (addr, server) = serve(tail);
        let mut head = match PipelineHeadBackend::connect(head_share, addr, cut) {
            Ok(head) => head,
            Err((_, e)) => panic!("{e}"),
        };
        let mut whole = GenericBackend(whole_share);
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
