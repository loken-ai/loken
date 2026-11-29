//! A model whose last layer reads the KV cache of an earlier one, cut across nodes on loopback:
//! the boundary carries the hidden state, and the donor and its reader sit in the same segment.
//!
//! Head plus tail give the bits of the model run whole on 1 node, for a prompt and the decode
//! steps after it.

use crate::inference::engine::model_backend::{GenericBackend, ModelBackend};
use crate::inference::engine::pipeline_head::PipelineHeadBackend;
use crate::inference::generic_transformer::{tiny_model, GenericHeteroTransformer};
use crate::inference::place::layer_executor::HeteroPlan;
use crate::tensor::{Device, Tensor};

/// Blocks of the toy model: a cut sits at every one of its inner ends.
const LAYERS: usize = 4;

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

/// The header keys that make the last layer read the first one's cache, with
/// room for a prompt of a whole prefill chunk and its decode.
fn shared_kv_keys() -> Vec<(String, crate::tensor::quantized::gguf_file::Value)> {
    use crate::tensor::quantized::gguf_file::Value;
    [
        ("llama.attention.sliding_window".into(), Value::U32(64u32)),
        (
            "llama.attention.sliding_window_pattern".into(),
            Value::Array(vec![
                Value::U32(1),
                Value::U32(1),
                Value::U32(1),
                Value::U32(1),
            ]),
        ),
        ("llama.attention.shared_kv_layers".into(), Value::U32(1)),
        ("llama.context_length".into(), Value::U32(64u32)),
    ]
    .to_vec()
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

/// At every cut that `cut_allowed` accepts, the head over a tail on loopback gives
/// the bits of the whole model: a prompt and the decode steps after it.
#[test]
fn a_shared_kv_head_and_tail_give_the_bits_of_the_whole_model() {
    let path = tiny_model::write_wide_with("shared-kv-loop", LAYERS, false, shared_kv_keys());
    let whole = tiny_model::load(&path, LAYERS);
    // The reader is the last layer; its donor is the nearest earlier non-shared one.
    // Cuts between the donor and the reader are refused.
    assert!(
        !whole.cut_allowed(LAYERS - 1),
        "cut between donor and reader refused"
    );
    // Cuts before the donor are allowed.
    for cut in 1..LAYERS - 1 {
        assert!(whole.cut_allowed(cut), "cut at {cut} allowed");
    }
    for cut in 1..LAYERS - 1 {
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
