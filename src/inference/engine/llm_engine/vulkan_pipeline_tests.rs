//! A Vulkan model cut across nodes on loopback, through the head backend: the boundary carries
//! the rows of the residual, and the last segment runs the output head on its device.
//!
//! Head plus tail give the logits of the model run whole on 1 node, within the tolerance the
//! Vulkan toy tests use, for a prompt and 3 decode steps after it.

use crate::inference::engine::model_backend::{GenericBackend, ModelBackend};
use crate::inference::engine::pipeline_head::PipelineHeadBackend;
use crate::inference::generic_transformer::{
    GenericHeteroTransformer,
    vulkan_layers::kinds_tests,
};
use crate::inference::kernel::vulkan;
use crate::inference::place::layer_executor::{DeviceKind, HeteroPlan, HeteroSegment};
use crate::tensor::{Device, Tensor};
use std::collections::HashMap;

/// Blocks of the toy model: a cut sits at every one of its inner ends.
const LAYERS: usize = 2;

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

/// The logits as flat f32 values.
fn flat(t: &Tensor) -> Vec<f32> {
    t.flatten_all()
        .unwrap()
        .to_dtype(crate::tensor::DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
}

/// The share `[from, to)` of the model at `path`, placed on a Vulkan device: the plan over the
/// share's layers moved to their place in the stack of `layers`.
fn share_of(
    path: &std::path::Path,
    from: usize,
    to: usize,
    layers: usize,
    device: usize,
) -> GenericHeteroTransformer {
    let plan = HeteroPlan {
        segments: vec![HeteroSegment {
            kind: DeviceKind::Vulkan(device),
            layer_start: from,
            layer_end: to,
            free_memory_bytes: u64::MAX,
        }],
        tp_cards: None,
        total_layers: layers,
        host_experts_from: None,
    };
    let g = crate::tensor::quantized::gguf_file::open_mapped(path).unwrap();
    let bytes = g.mmap.clone();
    GenericHeteroTransformer::from_gguf(
        g.content,
        &bytes[..],
        &HashMap::new(),
        &plan,
    )
    .unwrap()
}

/// The whole model at `path` placed on a Vulkan device.
fn whole_of(
    path: &std::path::Path,
    layers: usize,
    device: usize,
) -> GenericHeteroTransformer {
    share_of(path, 0, layers, layers, device)
}

/// A tail serving `tail` on a loopback port, as a node serves a share.
///
/// Returns its address and the thread that ends when the head hangs up.
fn serve(tail: GenericHeteroTransformer) -> (std::net::SocketAddr, std::thread::JoinHandle<()>) {
    assert_eq!(
        tail.segment_unsupported_reason(),
        None,
        "the share the tail loads can be cut",
    );
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        crate::inference::serve::pipeline_segment::serve_segment(tail, None, listener).unwrap();
    });
    (addr, server)
}

/// The worst error of `got` against `want`, as a share of the largest logit of `want`.
fn worst(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
    let err = got.iter().zip(want).fold(0f32, |a, (g, w)| a.max((g - w).abs()));
    err / scale.max(f32::MIN_POSITIVE)
}

/// At every cut, the head backend loaded as the share `[0, cut)` over a tail on loopback gives
/// the logits of the whole model within the Vulkan tolerance: a prompt and the decode steps
/// after it.
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs a Vulkan device")]
fn a_vulkan_head_and_tail_give_the_logits_of_the_whole_model() {
    let devices = vulkan::devices();
    if devices.is_empty() {
        eprintln!("no Vulkan device, skipped");
        return;
    }
    let path = kinds_tests::plain_decoder("pipeline");
    // The toy's weights are F32: the bound the Vulkan toys hold F32 weights to.
    let bound = kinds_tests::tolerance(crate::tensor::quantized::GgmlDType::F32);
    for d in devices {
        let mut whole = GenericBackend(whole_of(&path, LAYERS, d.index));
        for cut in 1..LAYERS {
            let (addr, server) = serve(share_of(&path, cut, LAYERS, LAYERS, d.index));
            let mut head =
                match PipelineHeadBackend::connect(
                    share_of(&path, 0, cut, LAYERS, d.index),
                    addr,
                    cut,
                ) {
                    Ok(head) => head,
                    Err((_, e)) => panic!("{e}"),
                };
            let label = format!("vulkan {} cut at {cut}", d.name);
            let mut step = |name: &str, f: &dyn Fn(&mut dyn ModelBackend) -> Tensor| {
                let want = flat(&f(&mut whole));
                let got = flat(&f(&mut head));
                let err = worst(&got, &want);
                eprintln!("{label}: {name}: err {err:.3e} of {bound}");
                assert!(err <= bound, "{label}: {name}: {err} exceeds {bound}");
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
    }
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}
