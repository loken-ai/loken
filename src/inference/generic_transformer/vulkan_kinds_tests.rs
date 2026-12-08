//! The layer kinds the Vulkan stack runs beyond a plain decoder.
//!
//! A toy model of each kind, placed whole on every Vulkan device, gives the host's logits.
//! A census lists, for every model of the store, why the Vulkan layers refuse it.

use super::*;
use crate::inference::place::layer_executor::{DeviceKind, HeteroSegment};
use crate::tensor::gguf_write::{write_gguf_with_metadata, GgufEntry};
use crate::tensor::quantized::gguf_file::{self, Value};
use crate::tensor::quantized::{GgmlDType, QTensor};
use std::collections::HashMap;

/// Width of the toy models: a multiple of the 32 columns the mat-vec reads.
const HIDDEN: usize = 64;
const HEADS: usize = 2;
const HEAD_DIM: usize = HIDDEN / HEADS;
const FFN: usize = 64;
const VOCAB: usize = 40;
const LAYERS: usize = 2;
/// Experts of the toy mixtures, how many a token uses, and the width of one.
const EXPERTS: usize = 8;
const USED: usize = 2;
const EXPERT_FFN: usize = 32;

/// A toy model as it is written: its header and its tensors.
struct Toy {
    arch: String,
    meta: Vec<(String, Value)>,
    entries: Vec<GgufEntry>,
    seed: u32,
    /// The format of the layers' matrices.
    dtype: GgmlDType,
}

impl Toy {
    /// A decoder of [`LAYERS`] layers under architecture key `arch`, with its embeddings, its
    /// head and the attention norms of every layer.
    fn new(arch: &str, dtype: GgmlDType) -> Self {
        Self::of_widths(arch, dtype, (HIDDEN, HEADS, FFN))
    }

    /// [`Self::new`] over a residual of `hidden`, with `heads` heads and an FFN of `ffn`.
    fn of_widths(
        arch: &str,
        dtype: GgmlDType,
        (hidden, heads, ffn): (usize, usize, usize),
    ) -> Self {
        let mut toy = Self {
            arch: arch.to_string(),
            meta: Vec::new(),
            entries: Vec::new(),
            seed: 11,
            dtype,
        };
        toy.meta
            .push(("general.architecture".into(), Value::String(arch.into())));
        for (k, v) in [
            ("block_count", LAYERS),
            ("embedding_length", hidden),
            ("feed_forward_length", ffn),
            ("attention.head_count", heads),
            ("attention.head_count_kv", heads),
            ("context_length", 128),
        ] {
            toy.key(k, Value::U32(v as u32));
        }
        toy.key("attention.layer_norm_rms_epsilon", Value::F32(1e-5));
        toy.key("rope.freq_base", Value::F32(10000.0));
        toy.matrix_in("token_embd.weight", VOCAB, hidden, GgmlDType::F32);
        toy.matrix_in("output.weight", VOCAB, hidden, GgmlDType::F32);
        toy.norm("output_norm.weight", hidden);
        for il in 0..LAYERS {
            toy.norm(&format!("blk.{il}.attn_norm.weight"), hidden);
        }
        toy
    }

    /// Adds key `k` of the architecture to the header.
    fn key(&mut self, k: &str, v: Value) {
        self.meta.push((format!("{}.{k}", self.arch), v));
    }

    /// Deterministic values in `[-0.2, 0.2)`.
    fn values(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| {
                self.seed = self.seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((self.seed >> 16) as f32 / 65536.0 - 0.5) * 0.4
            })
            .collect()
    }

    /// A matrix of `rows` outputs over `cols` inputs in `dtype`.
    fn matrix_in(&mut self, name: &str, rows: usize, cols: usize, dtype: GgmlDType) {
        let v = self.values(rows * cols);
        let data = match dtype {
            GgmlDType::F32 => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            _ => {
                let t = Tensor::from_vec(v, (rows, cols), &Device::Cpu).unwrap();
                QTensor::quantize(&t, dtype)
                    .unwrap()
                    .data()
                    .unwrap()
                    .into_owned()
            }
        };
        self.entries.push(GgufEntry {
            name: name.to_string(),
            dims: vec![rows, cols],
            dtype,
            data,
        });
    }

    /// A matrix of the layers' format.
    fn matrix(&mut self, name: &str, rows: usize, cols: usize) {
        self.matrix_in(name, rows, cols, self.dtype);
    }

    /// `experts` matrices of `rows` by `cols` stacked, in the layers' format.
    fn experts(&mut self, name: &str, experts: usize, rows: usize, cols: usize) {
        self.matrix(name, experts * rows, cols);
        let last = self.entries.last_mut().unwrap();
        last.dims = vec![experts, rows, cols];
    }

    /// A vector of `n` F32 values near `around`.
    fn vector(&mut self, name: &str, n: usize, around: f32) {
        let data = self
            .values(n)
            .iter()
            .flat_map(|x| (around + x).to_le_bytes())
            .collect();
        self.entries.push(GgufEntry {
            name: name.to_string(),
            dims: vec![n],
            dtype: GgmlDType::F32,
            data,
        });
    }

    /// An RMS norm weight near 1.
    fn norm(&mut self, name: &str, n: usize) {
        self.vector(name, n, 1.0);
    }

    /// The key, value and output projections of every layer, and a query projection of
    /// `q_rows` rows.
    fn attention(&mut self, q_rows: usize) {
        for il in 0..LAYERS {
            self.matrix(&format!("blk.{il}.attn_q.weight"), q_rows, HIDDEN);
            self.matrix(&format!("blk.{il}.attn_k.weight"), HIDDEN, HIDDEN);
            self.matrix(&format!("blk.{il}.attn_v.weight"), HIDDEN, HIDDEN);
            self.matrix(&format!("blk.{il}.attn_output.weight"), HIDDEN, HIDDEN);
        }
    }

    /// A dense SwiGLU FFN behind its norm in every layer.
    fn dense_ffn(&mut self) {
        for il in 0..LAYERS {
            self.norm(&format!("blk.{il}.ffn_norm.weight"), HIDDEN);
            self.matrix(&format!("blk.{il}.ffn_gate.weight"), FFN, HIDDEN);
            self.matrix(&format!("blk.{il}.ffn_up.weight"), FFN, HIDDEN);
            self.matrix(&format!("blk.{il}.ffn_down.weight"), HIDDEN, FFN);
        }
    }

    /// Routed SwiGLU experts behind the FFN norm in every layer: [`EXPERTS`] of them, a token
    /// using [`USED`].
    fn routed_ffn(&mut self) {
        self.key("expert_count", Value::U32(EXPERTS as u32));
        self.key("expert_used_count", Value::U32(USED as u32));
        self.key("expert_feed_forward_length", Value::U32(EXPERT_FFN as u32));
        for il in 0..LAYERS {
            let p = format!("blk.{il}");
            self.norm(&format!("{p}.ffn_norm.weight"), HIDDEN);
            self.matrix_in(
                &format!("{p}.ffn_gate_inp.weight"),
                EXPERTS,
                HIDDEN,
                GgmlDType::F32,
            );
            self.experts(
                &format!("{p}.ffn_gate_exps.weight"),
                EXPERTS,
                EXPERT_FFN,
                HIDDEN,
            );
            self.experts(
                &format!("{p}.ffn_up_exps.weight"),
                EXPERTS,
                EXPERT_FFN,
                HIDDEN,
            );
            self.experts(
                &format!("{p}.ffn_down_exps.weight"),
                EXPERTS,
                HIDDEN,
                EXPERT_FFN,
            );
        }
    }

    /// The model written under a directory of its own, and the path of the file.
    fn write(self, tag: &str) -> std::path::PathBuf {
        let dir = crate::test_dir(&format!("loken-vulkan-kind-{tag}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("{}.gguf", self.dtype.gguf_name()));
        write_gguf_with_metadata(&path, &self.meta, &self.entries).unwrap();
        path
    }
}

/// The model in `path` with every layer on `kind`.
fn load_on(path: &std::path::Path, kind: DeviceKind) -> GenericHeteroTransformer {
    let file = std::fs::File::open(path).unwrap();
    let mmap = std::sync::Arc::new(unsafe { memmap2::Mmap::map(&file).unwrap() });
    let content =
        gguf_file::Content::read_mapped(&mut std::io::Cursor::new(&mmap[..]), mmap.clone())
            .unwrap();
    let plan = HeteroPlan {
        segments: vec![HeteroSegment {
            kind,
            layer_start: 0,
            layer_end: LAYERS,
            free_memory_bytes: u64::MAX,
        }],
        tp_cards: None,
        total_layers: LAYERS,
        host_experts_from: None,
        level: Default::default(),
    };
    // A card placement runs on the card the plan names.
    let cards: HashMap<usize, Device> = match kind {
        DeviceKind::Cuda(i) => HashMap::from([(i, Device::cuda_if_available(i).unwrap())]),
        _ => HashMap::new(),
    };
    GenericHeteroTransformer::from_gguf(content, &mmap[..], &cards, &plan).unwrap()
}

/// The logits of a prompt longer than a mat-vec step, then of 3 decoded tokens.
fn logits(m: &mut GenericHeteroTransformer) -> Vec<Vec<f32>> {
    let prompt: Vec<u32> = (0..12).map(|i| (i * 7 + 3) % VOCAB as u32).collect();
    let mut out = Vec::new();
    let mut pos = 0;
    for ids in [prompt, vec![5], vec![17], vec![29]] {
        let n = ids.len();
        let t = Tensor::new(&ids[..], &Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let l = m.forward(&t, pos).unwrap();
        out.push(
            l.to_device(&Device::Cpu)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
        );
        pos += n;
    }
    out
}

/// Fails unless the toy in `path`, whole on every Vulkan device, gives logits within
/// `tolerance` of the largest host logit at every step.
fn vulkan_matches_host(path: &std::path::Path, what: &str, tolerance: f32) {
    let want = logits(&mut load_on(path, DeviceKind::Cpu));
    let devices = crate::inference::vulkan::devices();
    if devices.is_empty() {
        eprintln!("{what}: no Vulkan device, skipped");
    }
    for d in devices {
        let mut m = load_on(path, DeviceKind::Vulkan(d.index));
        assert!(
            !m.vulkan.is_empty(),
            "{what} {}: no layer on Vulkan",
            d.name
        );
        let got = logits(&mut m);
        for (step, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                g.iter().all(|v| v.is_finite()),
                "{what}: a logit is not finite"
            );
            let scale = w.iter().fold(0f32, |a, v| a.max(v.abs()));
            let err = g.iter().zip(w).fold(0f32, |a, (g, w)| a.max((g - w).abs()));
            println!("{what} {} step {step}: {err:.3e} of {scale:.3e}", d.name);
            assert!(
                err <= tolerance * scale,
                "{what} {}: step {step} is {err} from the host, beyond {tolerance} of {scale}",
                d.name
            );
        }
    }
}

/// The formats the toys are written in: F32 runs the float mat-vec at every token count, Q8_0
/// the integer mat-vec and mat-mat.
const FORMATS: [GgmlDType; 2] = [GgmlDType::F32, GgmlDType::Q8_0];

/// The bound of a toy's logits, a share of the largest host logit.
///
/// F32 weights are held to the bound of the routed experts of a real model.
/// Q8_0 weights read int8 activations rounded apart from the host's, and are held to the bound
/// of a float checkpoint.
pub(crate) fn tolerance(dtype: GgmlDType) -> f32 {
    match dtype {
        GgmlDType::F32 => 0.01,
        _ => 0.05,
    }
}

/// A plain F32 decoder the Vulkan stack runs, written under `tag`; its file path.
/// The same toy `a_plain_decoder_runs_on_vulkan` builds: attention with a query of
/// one row per head lane and a dense FFN, in F32.
#[cfg(all(test, feature = "vulkan"))]
pub(crate) fn plain_decoder(tag: &str) -> std::path::PathBuf {
    let mut toy = Toy::new("llama", GgmlDType::F32);
    toy.attention(HEADS * HEAD_DIM);
    toy.dense_ffn();
    toy.write(tag)
}

/// A decoder of none of the kinds below: the gap of each format with nothing new in it.
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs a Vulkan device")]
fn a_plain_decoder_runs_on_vulkan() {
    for dtype in FORMATS {
        let mut toy = Toy::new("llama", dtype);
        toy.attention(HEADS * HEAD_DIM);
        toy.dense_ffn();
        let path = toy.write("plain");
        vulkan_matches_host(&path, &format!("plain {dtype:?}"), tolerance(dtype));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }
}

/// A query projection that carries a gate for each head: the attention output is gated by the
/// sigmoid of the gate's rows.
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs a Vulkan device")]
fn a_gated_attention_output_runs_on_vulkan() {
    for dtype in FORMATS {
        let mut toy = Toy::new("llama", dtype);
        toy.attention(2 * HEADS * HEAD_DIM);
        toy.dense_ffn();
        let path = toy.write("gated-attention");
        let file = std::fs::File::open(&path).unwrap();
        let content = gguf_file::Content::read(&mut std::io::BufReader::new(file)).unwrap();
        let config = GenericTransformerConfig::from_gguf(&content, "llama").unwrap();
        assert!(config.attn_output_gate, "the toy's query carries no gate");
        vulkan_matches_host(
            &path,
            &format!("gated attention {dtype:?}"),
            tolerance(dtype),
        );
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }
}

/// A shared SwiGLU expert beside the routed ones, its output weighed by the sigmoid of a
/// scalar gate, and without that gate.
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs a Vulkan device")]
fn a_shared_expert_runs_on_vulkan() {
    for (dtype, gated) in [
        (GgmlDType::F32, true),
        (GgmlDType::Q8_0, true),
        (GgmlDType::Q8_0, false),
    ] {
        let mut toy = Toy::new("llama", dtype);
        toy.attention(HEADS * HEAD_DIM);
        toy.routed_ffn();
        for il in 0..LAYERS {
            let p = format!("blk.{il}");
            toy.matrix(&format!("{p}.ffn_gate_shexp.weight"), FFN, HIDDEN);
            toy.matrix(&format!("{p}.ffn_up_shexp.weight"), FFN, HIDDEN);
            toy.matrix(&format!("{p}.ffn_down_shexp.weight"), HIDDEN, FFN);
            if gated {
                toy.vector(&format!("{p}.ffn_gate_inp_shexp.weight"), HIDDEN, 0.0);
            }
        }
        let path = toy.write("shared-expert");
        let what = format!("shared expert {dtype:?} gated {gated}");
        vulkan_matches_host(&path, &what, tolerance(dtype));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }
}

/// Experts routed by the sigmoid of their logits, chosen on the scores plus a bias, their
/// weights renormalised and scaled, and neither.
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs a Vulkan device")]
fn sigmoid_routing_runs_on_vulkan() {
    for (dtype, normalize) in [
        (GgmlDType::F32, true),
        (GgmlDType::Q8_0, true),
        (GgmlDType::F32, false),
    ] {
        let mut toy = Toy::new("llama", dtype);
        toy.attention(HEADS * HEAD_DIM);
        toy.routed_ffn();
        // llama.cpp numbers the sigmoid gating function 2.
        toy.key("expert_gating_func", Value::U32(2));
        toy.key("expert_weights_norm", Value::Bool(normalize));
        toy.key("expert_weights_scale", Value::F32(2.5));
        for il in 0..LAYERS {
            toy.vector(&format!("blk.{il}.exp_probs_b.bias"), EXPERTS, 0.0);
        }
        let path = toy.write("sigmoid-routing");
        let what = format!("sigmoid routing {dtype:?} normalised {normalize}");
        vulkan_matches_host(&path, &what, tolerance(dtype));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }
}

/// Key heads, value heads and the width of a head of the toy delta rules: 2 value heads a key
/// head, and rows wider than a subgroup.
const DELTA_K_HEADS: usize = 2;
const DELTA_V_HEADS: usize = 4;
const DELTA_DIM: usize = 64;
const DELTA_TAPS: usize = 4;

/// A hybrid of a gated delta rule in layer 0 and a gated attention in layer 1, each followed
/// by its FFN: dense, or routed beside a gated shared expert.
/// The delta rule's gates are 2 matrices, or one packed by key head.
fn delta_toy(arch: &str, dtype: GgmlDType, packed: bool, tiled: bool) -> Toy {
    let mut toy = Toy::new(arch, dtype);
    for (k, v) in [
        ("ssm.conv_kernel", DELTA_TAPS),
        ("ssm.state_size", DELTA_DIM),
        ("ssm.group_count", DELTA_K_HEADS),
        ("ssm.time_step_rank", DELTA_V_HEADS),
        ("ssm.inner_size", DELTA_V_HEADS * DELTA_DIM),
        ("full_attention_interval", LAYERS),
    ] {
        toy.key(k, Value::U32(v as u32));
    }
    toy.key("ssm.v_head_reordered", Value::Bool(tiled));
    let qkv = 2 * DELTA_K_HEADS * DELTA_DIM + DELTA_V_HEADS * DELTA_DIM;
    let inner = DELTA_V_HEADS * DELTA_DIM;
    toy.matrix("blk.0.attn_qkv.weight", qkv, HIDDEN);
    toy.matrix("blk.0.attn_gate.weight", inner, HIDDEN);
    if packed {
        toy.matrix("blk.0.ssm_ba.weight", 2 * DELTA_V_HEADS, HIDDEN);
    } else {
        toy.matrix("blk.0.ssm_alpha.weight", DELTA_V_HEADS, HIDDEN);
        toy.matrix("blk.0.ssm_beta.weight", DELTA_V_HEADS, HIDDEN);
    }
    let taps = toy.values(qkv * DELTA_TAPS);
    toy.entries.push(GgufEntry {
        name: "blk.0.ssm_conv1d.weight".into(),
        dims: vec![qkv, DELTA_TAPS],
        dtype: GgmlDType::F32,
        data: taps.iter().flat_map(|x| (4.0 * x).to_le_bytes()).collect(),
    });
    // The decay rates are stored negated.
    toy.vector("blk.0.ssm_a", DELTA_V_HEADS, -1.0);
    toy.vector("blk.0.ssm_dt.bias", DELTA_V_HEADS, 0.0);
    toy.norm("blk.0.ssm_norm.weight", DELTA_DIM);
    toy.matrix("blk.0.ssm_out.weight", HIDDEN, inner);
    toy.matrix("blk.1.attn_q.weight", 2 * HEADS * HEAD_DIM, HIDDEN);
    toy.matrix("blk.1.attn_k.weight", HIDDEN, HIDDEN);
    toy.matrix("blk.1.attn_v.weight", HIDDEN, HIDDEN);
    toy.matrix("blk.1.attn_output.weight", HIDDEN, HIDDEN);
    toy.norm("blk.1.attn_q_norm.weight", HEAD_DIM);
    toy.norm("blk.1.attn_k_norm.weight", HEAD_DIM);
    match packed {
        false => {
            for il in 0..LAYERS {
                toy.norm(&format!("blk.{il}.post_attention_norm.weight"), HIDDEN);
                toy.matrix(&format!("blk.{il}.ffn_gate.weight"), FFN, HIDDEN);
                toy.matrix(&format!("blk.{il}.ffn_up.weight"), FFN, HIDDEN);
                toy.matrix(&format!("blk.{il}.ffn_down.weight"), HIDDEN, FFN);
            }
        }
        true => {
            toy.routed_ffn();
            for il in 0..LAYERS {
                let p = format!("blk.{il}");
                // The routed FFN's norm goes under the stem the family stores it with.
                let norm = toy
                    .entries
                    .iter_mut()
                    .find(|e| e.name == format!("{p}.ffn_norm.weight"))
                    .unwrap();
                norm.name = format!("{p}.post_attention_norm.weight");
                toy.matrix(&format!("{p}.ffn_gate_shexp.weight"), FFN, HIDDEN);
                toy.matrix(&format!("{p}.ffn_up_shexp.weight"), FFN, HIDDEN);
                toy.matrix(&format!("{p}.ffn_down_shexp.weight"), HIDDEN, FFN);
                toy.vector(&format!("{p}.ffn_gate_inp_shexp.weight"), HIDDEN, 0.0);
            }
        }
    }
    toy
}

/// A gated delta rule beside a gated attention: its gates split or packed, its value heads
/// reading their key heads in blocks or tiled, with a dense FFN or routed experts.
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs a Vulkan device")]
fn a_gated_delta_rule_runs_on_vulkan() {
    for (arch, dtype, packed, tiled) in [
        ("qwen35", GgmlDType::F32, false, false),
        ("qwen35", GgmlDType::Q8_0, false, true),
        ("qwen3next", GgmlDType::F32, true, false),
        ("qwen3next", GgmlDType::Q8_0, true, false),
    ] {
        let path = delta_toy(arch, dtype, packed, tiled).write("delta");
        let m = load_on(&path, DeviceKind::Cpu);
        assert!(
            m.layers[0].mixer.is_recurrent(),
            "{arch}: the toy's layer 0 holds no delta rule"
        );
        drop(m);
        let what = format!("delta rule {arch} {dtype:?} packed {packed} tiled {tiled}");
        vulkan_matches_host(&path, &what, tolerance(dtype));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }
}

/// The logits of `ids` at `pos`, flat.
fn step(m: &mut GenericHeteroTransformer, ids: &[u32], pos: usize, all: bool) -> Vec<f32> {
    let t = Tensor::new(ids, &Device::Cpu)
        .unwrap()
        .unsqueeze(0)
        .unwrap();
    let l = match all {
        true => m.forward_all(&t, pos).unwrap(),
        false => m.forward(&t, pos).unwrap(),
    };
    l.to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
}

/// A delta rule whose state a Vulkan device holds gives the same logits after a snapshot and
/// a restore of its state, and after a verify cut back to its first row, as without them.
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs a Vulkan device")]
fn a_delta_state_on_vulkan_returns_where_it_was() {
    let path = delta_toy("qwen35", GgmlDType::Q8_0, false, false).write("delta-state");
    let prompt: Vec<u32> = (0..12).map(|i| (i * 7 + 3) % VOCAB as u32).collect();
    let n = prompt.len();
    for d in crate::inference::vulkan::devices() {
        let mut m = load_on(&path, DeviceKind::Vulkan(d.index));
        assert!(!m.vulkan.is_empty(), "{}: no layer on Vulkan", d.name);
        step(&mut m, &prompt, 0, false);
        let kept = m.layers[0].mixer.snapshot().unwrap().unwrap();
        let first = step(&mut m, &[5], n, false);
        let second = step(&mut m, &[17], n + 1, false);
        // A restore puts the state back on the device before the next step.
        m.layers[0].mixer.restore(&kept).unwrap();
        assert_eq!(
            step(&mut m, &[5], n, false),
            first,
            "{}: a restored state gives other logits",
            d.name
        );
        // The state the device read back is the host's after the same prompt.
        let mut host = load_on(&path, DeviceKind::Cpu);
        step(&mut host, &prompt, 0, false);
        let matrices = |s: &super::mixer::MixerState| match s {
            super::mixer::MixerState::DeltaNet(Some(super::mixer::SsmState::Host { conv, h })) => {
                (conv.clone(), h.clone())
            }
            _ => panic!("a delta state not held as host values"),
        };
        let (want_conv, want_h) = matrices(&host.layers[0].mixer.snapshot().unwrap().unwrap());
        let (got_conv, got_h) = matrices(&kept);
        for (what, got, want) in [("window", got_conv, want_conv), ("state", got_h, want_h)] {
            let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
            let err = got
                .iter()
                .zip(&want)
                .fold(0f32, |a, (g, w)| a.max((g - w).abs()));
            println!("delta {what} {}: {err:.3e} of {scale:.3e}", d.name);
            assert!(
                err <= tolerance(GgmlDType::Q8_0) * scale,
                "{}: the device's {what} is {err} from the host's",
                d.name
            );
        }
        // A verify of 3 rows cut back to its first row leaves the state that row left.
        m.layers[0].mixer.restore(&kept).unwrap();
        step(&mut m, &[5, 17, 29], n, true);
        m.trim_kv(n + 1);
        assert_eq!(
            step(&mut m, &[17], n + 1, false),
            second,
            "{}: a verify cut back gives other logits",
            d.name
        );
    }
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

/// The first part of the Qwen3.8 IQ1_M split file in the Hugging Face tree, `None` when the
/// tree does not hold it.
fn qwen38_first_part() -> Option<std::path::PathBuf> {
    let repo = "models--ISTA-DASLab--Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF";
    // The store that holds the repository's snapshots, whether its own directory is the hub cache.
    let snapshots = crate::config::Config::load_test()
        .find_hf_model(&format!("hub/{repo}/snapshots"))
        .or_else(|| {
            crate::config::Config::load_test().find_hf_model(&format!("{repo}/snapshots"))
        })?;
    let mut found = Vec::new();
    for snap in std::fs::read_dir(&snapshots).ok()?.flatten() {
        for dir in std::fs::read_dir(snap.path()).ok()?.flatten() {
            for f in std::fs::read_dir(dir.path()).ok()?.flatten() {
                if f.file_name()
                    .to_string_lossy()
                    .ends_with("IQ1_M-00001-of-00002.gguf")
                {
                    found.push(f.path());
                }
            }
        }
    }
    found.sort();
    found.into_iter().next()
}

/// A hybrid whose layer 0 is the gated delta rule of layer 0 of the Qwen3.8 IQ1_M file, its
/// tensors copied as the file stores them, beside a gated attention layer of the same width.
/// The header gives the file's delta-rule dimensions.
/// The FFNs, the norms, the embeddings and the head are the toy's, in `dtype`.
fn qwen38_delta_toy(path: &std::path::Path, dtype: GgmlDType) -> Toy {
    let file = std::fs::File::open(path).unwrap();
    let mmap = unsafe { memmap2::Mmap::map(&file).unwrap() };
    let content = gguf_file::Content::read(&mut std::io::Cursor::new(&mmap[..])).unwrap();
    let meta = |k: &str| match content.metadata.get(&format!("qwen4exp.{k}")) {
        Some(v) => v.to_u32().unwrap() as usize,
        None => panic!("the file has no qwen4exp.{k}"),
    };
    let hidden = meta("embedding_length");
    let ffn = 2 * hidden;
    let (heads, head_dim) = (hidden / 128, 128);
    let mut toy = Toy::of_widths("qwen35", dtype, (hidden, heads, ffn));
    for k in [
        "ssm.conv_kernel",
        "ssm.state_size",
        "ssm.group_count",
        "ssm.time_step_rank",
        "ssm.inner_size",
    ] {
        toy.key(k, Value::U32(meta(k) as u32));
    }
    toy.key("full_attention_interval", Value::U32(LAYERS as u32));
    // The file's value heads read their key heads tiled.
    toy.key("ssm.v_head_reordered", Value::Bool(true));
    for stem in [
        "attn_qkv.weight",
        "attn_gate.weight",
        "ssm_alpha.weight",
        "ssm_beta.weight",
        "ssm_conv1d.weight",
        "ssm_a",
        "ssm_dt.bias",
        "ssm_norm.weight",
        "ssm_out.weight",
    ] {
        let name = format!("blk.0.{stem}");
        let t = content
            .tensor_mapped(&mmap[..], &name, &Device::Cpu)
            .unwrap();
        toy.entries.push(GgufEntry {
            name,
            dims: t.shape().dims().to_vec(),
            dtype: t.dtype(),
            data: t.data().unwrap().into_owned(),
        });
    }
    toy.matrix("blk.1.attn_q.weight", 2 * heads * head_dim, hidden);
    toy.matrix("blk.1.attn_k.weight", hidden, hidden);
    toy.matrix("blk.1.attn_v.weight", hidden, hidden);
    toy.matrix("blk.1.attn_output.weight", hidden, heads * head_dim);
    toy.norm("blk.1.attn_q_norm.weight", head_dim);
    toy.norm("blk.1.attn_k_norm.weight", head_dim);
    for il in 0..LAYERS {
        toy.norm(&format!("blk.{il}.post_attention_norm.weight"), hidden);
        toy.matrix(&format!("blk.{il}.ffn_gate.weight"), ffn, hidden);
        toy.matrix(&format!("blk.{il}.ffn_up.weight"), ffn, hidden);
        toy.matrix(&format!("blk.{il}.ffn_down.weight"), hidden, ffn);
    }
    toy
}

/// Decoded tokens a second of `m` after the toy prompt, over `steps` steps.
fn decode_rate(m: &mut GenericHeteroTransformer, steps: usize) -> f64 {
    let prompt: Vec<u32> = (0..12).map(|i| (i * 7 + 3) % VOCAB as u32).collect();
    step(m, &prompt, 0, false);
    let start = std::time::Instant::now();
    for i in 0..steps {
        step(m, &[(i % VOCAB) as u32], prompt.len() + i, false);
    }
    steps as f64 / start.elapsed().as_secs_f64()
}

/// The gated delta rule of the Qwen3.8 IQ1_M file, on every Vulkan device, gives the host's
/// logits within the Q8_0 bound, and on a HIP or CUDA card of the build as well.
/// Prints the decode rate of each placement.
#[test]
#[cfg_attr(
    not(feature = "model-tests"),
    ignore = "needs the Qwen3.8 IQ1_M checkpoint"
)]
fn the_qwen38_delta_rule_runs_on_vulkan() {
    let Some(part) = qwen38_first_part() else {
        eprintln!("no Qwen3.8 IQ1_M file, skipped");
        return;
    };
    let dtype = GgmlDType::Q8_0;
    let path = qwen38_delta_toy(&part, dtype).write("qwen38-delta");
    let what = "Qwen3.8 delta rule";
    vulkan_matches_host(&path, what, tolerance(dtype));
    let steps = 64;
    let mut host = load_on(&path, DeviceKind::Cpu);
    let want = logits(&mut host);
    println!("{what}: host {:.1} tok/s", decode_rate(&mut host, steps));
    drop(host);
    for d in crate::inference::vulkan::devices() {
        let mut m = load_on(&path, DeviceKind::Vulkan(d.index));
        println!(
            "{what}: vulkan {}: {:.1} tok/s",
            d.name,
            decode_rate(&mut m, steps)
        );
    }
    #[cfg(feature = "gpu")]
    if crate::tensor::Device::cuda_if_available(0).is_ok_and(|d| d.is_cuda()) {
        let mut m = load_on(&path, DeviceKind::Cuda(0));
        let got = logits(&mut m);
        for (step, (g, w)) in got.iter().zip(&want).enumerate() {
            let scale = w.iter().fold(0f32, |a, v| a.max(v.abs()));
            let err = g.iter().zip(w).fold(0f32, |a, (g, w)| a.max((g - w).abs()));
            println!("{what} card 0 step {step}: {err:.3e} of {scale:.3e}");
            assert!(
                err <= tolerance(dtype) * scale,
                "{what}: card 0 step {step} off the host"
            );
        }
        let mut m = load_on(&path, DeviceKind::Cuda(0));
        println!("{what}: card 0: {:.1} tok/s", decode_rate(&mut m, steps));
    }
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

/// Why the Vulkan layers refuse each model of the store, read from its header.
///
/// Prints every reason of every model, then the reasons ranked by the models they refuse.
#[test]
#[cfg_attr(
    not(feature = "model-tests"),
    ignore = "needs a checkpoint in the model store"
)]
fn census_of_the_store() {
    let mut tags = Vec::new();
    for store in crate::config::Config::load_test().get_ollama_models_dirs() {
        let library = store.join("manifests/registry.ollama.ai/library");
        for name in std::fs::read_dir(&library).unwrap().flatten() {
            for tag in std::fs::read_dir(name.path()).unwrap().flatten() {
                tags.push(format!(
                    "{}:{}",
                    name.file_name().to_string_lossy(),
                    tag.file_name().to_string_lossy()
                ));
            }
        }
    }
    tags.sort();
    tags.dedup();
    let mut ranked: std::collections::BTreeMap<String, Vec<String>> = Default::default();
    for tag in &tags {
        let path = crate::inference::generic_transformer::native_judge::model_blob(tag);
        let Ok(file) = std::fs::File::open(&path) else {
            continue;
        };
        let Ok(content) = gguf_file::Content::read(&mut std::io::BufReader::new(file)) else {
            continue;
        };
        let arch = content
            .metadata
            .get("general.architecture")
            .and_then(|v| v.to_string().ok())
            .cloned()
            .unwrap_or_default();
        let reasons = store_reasons(&content, &arch);
        println!("{tag} ({arch}): {}", reasons.join("; "));
        for r in reasons {
            ranked.entry(r).or_default().push(tag.clone());
        }
    }
    let mut ranked: Vec<_> = ranked.into_iter().collect();
    ranked.sort_by_key(|(_, t)| std::cmp::Reverse(t.len()));
    println!("--- by models refused");
    for (why, tags) in ranked {
        println!("{:3} {why}: {}", tags.len(), tags.join(" "));
    }
}

/// Every reason the Vulkan layers refuse the model of `content`, or send some of its layers
/// to the host, read from its header.
fn store_reasons(content: &gguf_file::Content, arch: &str) -> Vec<String> {
    use super::mixer::{layer_has_ffn, layer_mixer_kind, MixerKind};
    use crate::inference::vulkan::stack::{heads_refusal, matrix_refusal};
    // The config builder needs the RoPE pairing of the architecture.
    if crate::inference::model_facts::rope_pairing(arch).is_err() {
        return vec!["no generic config".into()];
    }
    let Ok(config) = GenericTransformerConfig::from_gguf(content, arch) else {
        return vec!["no generic config".into()];
    };
    let mut out: Vec<String> = config_refusals(&config)
        .into_iter()
        .map(String::from)
        .collect();
    out.extend(heads_refusal(
        config.n_head,
        config.n_kv_head,
        config.head_dim,
    ));
    let has = |name: &str| content.tensor_infos.contains_key(name);
    let mut formats = std::collections::BTreeSet::new();
    let mut kinds = std::collections::BTreeSet::new();
    for il in 0..config.n_layers {
        for t in LAYER_TENSORS {
            if let Some(info) = content.tensor_infos.get(&format!("blk.{il}.{t}.weight")) {
                let cols = info.shape.dims().last().copied().unwrap_or(0);
                if let Some(why) = matrix_refusal(info.ggml_dtype, cols) {
                    formats.insert(why);
                }
            }
        }
        let kind = layer_mixer_kind(content, il);
        if !matches!(kind, MixerKind::Attention | MixerKind::Absent) {
            kinds.insert(format!("a recurrent layer ({kind:?})"));
        }
        if kind == MixerKind::Attention && !layer_has_ffn(content, il) {
            kinds.insert("an attention layer without an FFN".to_string());
        }
        let p = format!("blk.{il}");
        if has(&format!("{p}.ffn_up_shexp.weight")) && !has(&format!("{p}.ffn_gate_shexp.weight")) {
            kinds.insert("a shared expert without a gate".to_string());
        }
        if has(&format!("{p}.ffn_gate_inp.weight")) {
            if config.expert_sqrt_softplus_gating.is_some() {
                kinds.insert("routing by sqrt-softplus scores".to_string());
            }
            if config.flags.n_experts > 256 {
                kinds.insert("more than 256 experts".to_string());
            }
            if !has(&format!("{p}.ffn_gate_exps.weight")) {
                kinds.insert("routed experts without a gate".to_string());
            }
        }
    }
    out.extend(formats);
    out.extend(kinds);
    out
}
