//! A recurrent hybrid (short convolutions and attention) cut across nodes on loopback, through
//! the head backend: each segment keeps the recurrent states of its own layers, and a cut back
//! over the rows a verify rejected restores them the way the whole model does inside the verify.
//!
//! Head plus tail give the bits of the model run whole on 1 node, for a prompt, the decode steps
//! after it, and a verify of 4 rows followed by a cut back that keeps 2 of them.

use crate::inference::engine::model_backend::{GenericBackend, ModelBackend};
use crate::inference::engine::pipeline_head::PipelineHeadBackend;
use crate::inference::generic_transformer::state_cache_tests::{
    prompt as token_prompt, write_hybrid,
};
use crate::inference::generic_transformer::GenericHeteroTransformer;
use crate::inference::place::layer_executor::HeteroPlan;
use crate::tensor::{Device, Tensor};

/// Blocks of the hybrid file: short convolutions in blocks 0 and 2, global attention in block 1,
/// window attention in block 3. A cut sits at every one of its inner ends.
const LAYERS: usize = 4;

/// The hybrid file, written into a directory of its own and removed on drop.
struct File {
    dir: std::path::PathBuf,
    path: std::path::PathBuf,
}

impl File {
    /// Write the hybrid file into a directory of its own, named by `tag`.
    fn new(tag: &str) -> Self {
        let dir = crate::test_dir(&format!("loken-recurrent-pipeline-{tag}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("hybrid.gguf");
        write_hybrid(&path);
        Self { dir, path }
    }
}

impl File {
    /// The model of `path` holding only the layers `[from, to)`, read as the engine loads a share.
    fn share(&self, from: usize, to: usize) -> GenericHeteroTransformer {
        let plan = HeteroPlan::calculate_with_kv(to - from, 1 << 20, &[], &[], 1.0, 0)
            .shifted(from, LAYERS);
        let g = crate::tensor::quantized::gguf_file::open_mapped(&self.path).unwrap();
        let bytes = g.mmap.clone();
        GenericHeteroTransformer::from_gguf(
            g.content,
            &bytes[..],
            &std::collections::HashMap::new(),
            &plan,
        )
        .unwrap()
    }
}

impl Drop for File {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// The prompt read at position 0.
fn prompt() -> Vec<u32> {
    token_prompt(6)
}

/// The tokens the decode steps feed, and the position each sits at.
fn decodes() -> Vec<(u32, usize)> {
    [(3u32, 6usize), (7, 7), (5, 8)].to_vec()
}

/// The 4 drafted rows of the verify, and the position they start at.
fn draft() -> Vec<u32> {
    [1u32, 4, 2, 9].to_vec()
}

/// The position the verify starts at.
fn verify_at() -> usize {
    9
}

/// The rows the cut keeps of the verify, then the token and position the step after it sits at.
fn kept() -> usize {
    2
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

/// A tail serving `tail` on a loopback port, as a node serves a share.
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

/// At every cut, the head backend loaded as the share `[0, cut)` over a tail on loopback gives
/// the bits of the whole model's backend: a prompt, the decode steps after it, and a verify of
/// 4 rows followed by a cut back that keeps 2 of them.
#[test]
fn a_recurrent_head_and_tail_give_the_bits_of_the_whole_model() {
    let file = File::new("loopback");
    for cut in 1..LAYERS {
        let (addr, server) = serve(file.share(cut, LAYERS));
        let mut head = match PipelineHeadBackend::connect(file.share(0, cut), addr, cut) {
            Ok(head) => head,
            Err((_, e)) => panic!("{e}"),
        };
        let mut whole = GenericBackend(file.share(0, LAYERS));
        let label = format!("cut at {cut}");
        // A recurrent model cuts back only inside the verify just recorded, on both sides.
        assert_eq!(
            head.capabilities().trim_kv,
            whole.capabilities().trim_kv,
            "{label}: the cut of the cache",
        );
        // Run one forward over both and compare the bits each gives.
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
        // A verify of 4 rows at once: the logits of every row, as the whole model gives them.
        step("verify", &|m| {
            m.forward_all(&ids(&draft()), verify_at()).unwrap()
        });
        drop(step);
        // A cut back that keeps 2 of the verify's rows, on both the whole model and the head.
        let keep = verify_at() + kept();
        whole.trim_kv(keep);
        head.trim_kv(keep);
        // The step after the cut, run again over both and compared.
        let mut step = |name: &str, f: &dyn Fn(&mut dyn ModelBackend) -> Tensor| {
            let want = bits(&f(&mut whole));
            let got = bits(&f(&mut head));
            assert_eq!(got, want, "{label}: {name}");
        };
        step("decode after the cut", &|m| {
            m.forward(&ids(&[8]), keep).unwrap()
        });
        assert!(head.unusable().is_none(), "{label}");
        drop(head);
        server.join().unwrap();
    }
}
