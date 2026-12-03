//! Every allocation that grows with a model or a prompt says how its size is held.
//!
//! An allocation sized by a weight, a stack of experts, a cache or a prompt can exceed the
//! memory of the host or of a card: the process is then killed, or the card refuses.
//! This gate reads the tree for the calls that allocate in proportion to their input and
//! requires each to carry a `MEMORY:` comment on its line or in the comment block above it.
//!
//! The comment names one of 2 classes:
//! - `MEMORY: bounded <by what>`: the size is bounded by a unit the placement already plans,
//!   such as 1 vector, 1 expert, 1 weight of 1 layer or 1 tile of rows.
//! - `MEMORY: budget <which check>`: the size is checked against the room measured before it
//!   is taken, and a smaller form is taken when the room is short.
//!
//! The sites without a comment are counted per file in `MEMORY_DEBT`, and the count only goes
//! down.

use super::placement_invariants::{code_only, fleet_sources, production};

/// Calls whose allocation grows with what they are given.
const SIZED_CALLS: [&str; 12] = [
    ".dequantize(",
    ".dequantize_f16(",
    ".dequantize_f32(",
    ".to_vec1",
    ".to_vec2",
    ".to_vec3",
    "alloc_zeros(",
    ".alloc(",
    "Tensor::zeros(",
    "Tensor::zeros_on(",
    "Tensor::cat(",
    "Tensor::stack(",
];

/// How many lines above a call its comment may sit.
const COMMENT_REACH: usize = 8;

/// The marker a classified site carries.
const MARKER: &str = "MEMORY:";

/// The classes a marker may name.
const CLASSES: [&str; 2] = ["bounded", "budget"];

/// Whether a line's code (comment removed) is a call this gate counts.
fn is_sized(rel: &str, line: &str) -> bool {
    let file = rel.rsplit('/').next().unwrap_or(rel);
    if file.starts_with("tests_") || file.ends_with("_tests.rs") || file == "kat.rs" {
        return false;
    }
    let code = code_only(line);
    let t = code.trim_start();
    if t.starts_with("fn ")
        || t.starts_with("pub fn ")
        || t.starts_with("pub(crate) fn ")
        || t.starts_with("pub(super) fn ")
        || t.starts_with("use ")
    {
        return false;
    }
    SIZED_CALLS.iter().any(|c| code.contains(c))
}

/// Whether `line` carries a marker that names a class.
fn classifies(line: &str) -> bool {
    line.split(MARKER)
        .nth(1)
        .is_some_and(|rest| CLASSES.iter().any(|c| rest.trim_start().starts_with(c)))
}

/// The sites of one file's production text without a class, as line numbers.
fn unclassified(rel: &str, text: &str) -> Vec<usize> {
    let lines: Vec<&str> = production(text).lines().collect();
    let mut out = Vec::new();
    for (i, l) in lines.iter().enumerate() {
        if !is_sized(rel, l) {
            continue;
        }
        let from = i.saturating_sub(COMMENT_REACH);
        let classified = classifies(l)
            || lines[from..i]
                .iter()
                .any(|p| p.trim_start().starts_with("//") && classifies(p));
        if !classified {
            out.push(i + 1);
        }
    }
    out
}

fn counts() -> std::collections::BTreeMap<String, usize> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut out = std::collections::BTreeMap::new();
    for path in fleet_sources() {
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(&path)
            .display()
            .to_string();
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let n = unclassified(&rel, &text).len();
        if n > 0 {
            out.insert(rel, n);
        }
    }
    out
}

/// Files with sized sites that carry no `MEMORY:` class yet, with how many. The list only
/// shrinks: classify a site, or bound it, and lower the count.
/// Regenerate with `cargo test memory_debt_listing -- --ignored --nocapture`.
const MEMORY_DEBT: &[(&str, usize)] = &[
    ("distributed/protocol.rs", 9),
    ("inference/cache/kv_tier_card.rs", 3),
    ("inference/cache/paged_attention.rs", 6),
    ("inference/cache/paged_kv.rs", 2),
    ("inference/cache/q4_kv.rs", 2),
    ("inference/cache/quant_kv.rs", 1),
    ("inference/codec/dac.rs", 1),
    ("inference/codec/melband.rs", 8),
    ("inference/engine/audio_engine.rs", 3),
    ("inference/engine/image_engine/mod.rs", 1),
    ("inference/engine/llm_engine/beam.rs", 1),
    ("inference/engine/llm_engine/classify.rs", 2),
    ("inference/engine/llm_engine/decode.rs", 11),
    ("inference/engine/llm_engine/embed.rs", 2),
    ("inference/engine/llm_engine/generate.rs", 5),
    ("inference/engine/llm_engine/mod.rs", 3),
    ("inference/engine/llm_engine/quality.rs", 1),
    ("inference/engine/llm_engine/query.rs", 1),
    ("inference/engine/llm_engine/sequential.rs", 1),
    ("inference/engine/llm_engine/step_graph.rs", 1),
    ("inference/engine/tts_engine.rs", 1),
    ("inference/generic_transformer/adapters.rs", 4),
    ("inference/generic_transformer/block_draft.rs", 3),
    ("inference/generic_transformer/block_scaled_experts.rs", 3),
    ("inference/generic_transformer/card_band.rs", 1),
    ("inference/generic_transformer/card_mixers.rs", 2),
    ("inference/generic_transformer/card_packed.rs", 1),
    ("inference/generic_transformer/compressed_band.rs", 9),
    ("inference/generic_transformer/context_parallel.rs", 5),
    ("inference/generic_transformer/draft_head.rs", 14),
    ("inference/generic_transformer/dsa.rs", 1),
    ("inference/generic_transformer/expert_tier.rs", 9),
    ("inference/generic_transformer/expert_tier/exact.rs", 5),
    ("inference/generic_transformer/expert_tier/graph.rs", 3),
    ("inference/generic_transformer/graph.rs", 3),
    ("inference/generic_transformer/hetero.rs", 26),
    ("inference/generic_transformer/hyper.rs", 6),
    ("inference/generic_transformer/hyper/sinkhorn.rs", 5),
    ("inference/generic_transformer/key_scale.rs", 3),
    ("inference/generic_transformer/latent_mqa.rs", 3),
    ("inference/generic_transformer/layer_attn.rs", 6),
    ("inference/generic_transformer/layer_cpu_attn.rs", 17),
    ("inference/generic_transformer/layer_forward.rs", 19),
    ("inference/generic_transformer/layer_rows_cpu.rs", 3),
    ("inference/generic_transformer/layer_tier.rs", 1),
    ("inference/generic_transformer/loader.rs", 64),
    ("inference/generic_transformer/loader/wide_sparse.rs", 11),
    ("inference/generic_transformer/mixer.rs", 25),
    ("inference/generic_transformer/mla.rs", 2),
    ("inference/generic_transformer/moe_weights.rs", 19),
    ("inference/generic_transformer/ngram.rs", 4),
    ("inference/generic_transformer/ngram/engram.rs", 6),
    ("inference/generic_transformer/opencl_layers.rs", 2),
    ("inference/generic_transformer/projection.rs", 9),
    ("inference/generic_transformer/qsa.rs", 1),
    ("inference/generic_transformer/qsa/card.rs", 18),
    ("inference/generic_transformer/routing_calibration.rs", 2),
    ("inference/generic_transformer/speculate.rs", 1),
    ("inference/generic_transformer/splice.rs", 3),
    ("inference/generic_transformer/state_cache.rs", 1),
    ("inference/generic_transformer/verify_window.rs", 11),
    ("inference/generic_transformer/vulkan_layers.rs", 1),
    ("inference/generic_transformer/wide.rs", 4),
    ("inference/generic_transformer/wide_always_read.rs", 3),
    ("inference/generic_transformer/wide_expert_card.rs", 1),
    ("inference/generic_transformer/wide_pipeline.rs", 1),
    ("inference/generic_transformer/wide_sparse_card_stream.rs", 12),
    ("inference/generic_transformer/wide_sparse_card_tier.rs", 1),
    ("inference/generic_transformer/wide_sparse_host_tier.rs", 1),
    ("inference/generic_transformer/wide_sparse_layer.rs", 7),
    ("inference/kernel/fused/buffers/conv.rs", 2),
    ("inference/kernel/fused/buffers/norm.rs", 4),
    ("inference/kernel/fused_cpu.rs", 3),
    ("inference/load/calibration.rs", 2),
    ("inference/load/fp8_scaled.rs", 1),
    ("inference/load/onnx_exec.rs", 2),
    ("inference/load/requantize.rs", 2),
    ("inference/media/midi.rs", 1),
    ("inference/model/acestep/cond.rs", 3),
    ("inference/model/acestep/dit/mod.rs", 11),
    ("inference/model/acestep/fsq.rs", 3),
    ("inference/model/acestep/lm/mod.rs", 13),
    ("inference/model/acestep/music.rs", 2),
    ("inference/model/acestep/pipeline.rs", 1),
    ("inference/model/acestep/textenc.rs", 3),
    ("inference/model/acestep/vae.rs", 2),
    ("inference/model/attention.rs", 2),
    ("inference/model/audio_in/mod.rs", 1),
    ("inference/model/audio_in/source.rs", 1),
    ("inference/model/chronos2/mod.rs", 2),
    ("inference/model/clip/text.rs", 2),
    ("inference/model/clip/vision.rs", 1),
    ("inference/model/embedding/multi_vector.rs", 1),
    ("inference/model/encoder_decoder/model.rs", 1),
    ("inference/model/ezaudio/dit.rs", 1),
    ("inference/model/flux/common.rs", 5),
    ("inference/model/flux/hetero.rs", 15),
    ("inference/model/flux/opencl.rs", 6),
    ("inference/model/flux/sampling.rs", 6),
    ("inference/model/half.rs", 2),
    ("inference/model/kyutai/cond.rs", 1),
    ("inference/model/kyutai/depformer.rs", 8),
    ("inference/model/kyutai/gen.rs", 1),
    ("inference/model/kyutai/helium.rs", 2),
    ("inference/model/kyutai/lm.rs", 2),
    ("inference/model/kyutai/mimi.rs", 1),
    ("inference/model/mixformer/mod.rs", 1),
    ("inference/model/moondream/vision.rs", 1),
    ("inference/model/piper/mod.rs", 2),
    ("inference/model/pixtral/mod.rs", 3),
    ("inference/model/pocket_tts/mod.rs", 10),
    ("inference/model/qwen25/vision.rs", 3),
    ("inference/model/qwen3/encoder.rs", 2),
    ("inference/model/qwen35/vision.rs", 3),
    ("inference/model/qwen3_tts/predictor.rs", 1),
    ("inference/model/qwen3_tts/speaker.rs", 6),
    ("inference/model/qwen_image/textenc.rs", 5),
    ("inference/model/rope.rs", 3),
    ("inference/model/sdpa.rs", 1),
    ("inference/model/sdxl/pipeline.rs", 2),
    ("inference/model/sdxl/text.rs", 1),
    ("inference/model/sdxl/unet.rs", 2),
    ("inference/model/stable_audio/mod.rs", 5),
    ("inference/model/t5/encoder.rs", 1),
    ("inference/model/timestral/mod.rs", 4),
    ("inference/model/vae_blocks.rs", 2),
    ("inference/model/wan/dit/layers.rs", 5),
    ("inference/model/zimage/dit/mod.rs", 8),
    ("inference/model/zimage/hetero.rs", 9),
    ("inference/model/zimage/text_encoder.rs", 1),
    ("inference/moe_cuda/dense/float_matvec.rs", 2),
    ("inference/moe_cuda/mmq_experts.rs", 1),
    ("inference/moe_cuda/routing.rs", 4),
    ("inference/moe_cuda_cpu/mod.rs", 47),
    ("inference/place/device_probe.rs", 3),
    ("inference/serve/batched_forward.rs", 2),
    ("inference/serve/continuous_serve.rs", 4),
    ("inference/serve/eagle.rs", 4),
    ("inference/serve/pipeline_segment.rs", 5),
    ("inference/serve/spec_kv_cache.rs", 13),
    ("microbench/decode_inputs.rs", 1),
    ("microbench/decode_layer.rs", 2),
    ("microbench/kernel_picks.rs", 1),
    ("microbench/mamba2_prompt.rs", 3),
    ("microbench/shared_verify.rs", 2),
    ("microbench/shortconv_prompt.rs", 1),
    ("microbench/verify_float.rs", 1),
    ("tensor/blockscaled/bf16.rs", 1),
    ("tensor/blockscaled/fp4.rs", 1),
    ("tensor/blockscaled/fp8.rs", 1),
    ("tensor/blockscaled/projection.rs", 7),
    ("tensor/cuda/device.rs", 2),
    ("tensor/cuda/storage.rs", 1),
    ("tensor/gpu_runtime/dual/driver/safe.rs", 3),
    ("tensor/gpu_runtime/hip/driver/safe.rs", 3),
    ("tensor/heap.rs", 1),
    ("tensor/kv_cache.rs", 3),
    ("tensor/layer/embedding.rs", 2),
    ("tensor/layer/norm.rs", 1),
    ("tensor/lora.rs", 2),
    ("tensor/ops/activation.rs", 4),
    ("tensor/ops/attention.rs", 8),
    ("tensor/ops/host.rs", 1),
    ("tensor/ops/norm.rs", 3),
    ("tensor/ops/softmax.rs", 4),
    ("tensor/quantized/kernel_matmul.rs", 3),
    ("tensor/quantized/matmul.rs", 6),
    ("tensor/quantized/out_scale.rs", 1),
    ("tensor/quantized/qtensor.rs", 4),
    ("tensor/quantized/varbuilder.rs", 2),
    ("tensor/safetensors_io.rs", 1),
    ("tensor/tensor/host.rs", 5),
    ("tensor/varbuilder.rs", 1),
];

#[test]
fn the_scanner_counts_an_unclassified_site_and_skips_a_classified_one() {
    let bare = "fn f() {\n    let w = q.dequantize(&dev)?;\n}\n";
    assert_eq!(unclassified("x.rs", bare), vec![2]);
    let above = "fn f() {\n    // MEMORY: bounded by 1 expert.\n    let w = q.dequantize(&dev)?;\n}\n";
    assert!(unclassified("x.rs", above).is_empty());
    let same = "let v = t.to_vec1::<f32>()?; // MEMORY: budget room::free_now\n";
    assert!(unclassified("x.rs", same).is_empty());
    let unnamed = "// MEMORY: it is fine\nlet w = q.dequantize(&dev)?;\n";
    assert_eq!(unclassified("x.rs", unnamed), vec![2]);
    let far = format!(
        "// MEMORY: bounded stale\n{}let w = Tensor::cat(&[a, b], 0)?;\n",
        "let a = 1;\n".repeat(COMMENT_REACH + 1)
    );
    assert_eq!(unclassified("x.rs", &far).len(), 1);
    let tests = "fn a() {}\n#[cfg(test)]\nmod t { fn b() { q.dequantize(&d); } }\n";
    assert!(unclassified("x.rs", tests).is_empty());
    assert!(unclassified("y_tests.rs", bare).is_empty());
}

#[test]
fn every_sized_site_states_how_its_size_is_held() {
    let found = counts();
    let debt: std::collections::BTreeMap<String, usize> = MEMORY_DEBT
        .iter()
        .map(|(f, n)| (f.to_string(), *n))
        .collect();
    let mut problems = Vec::new();
    for (file, now) in &found {
        match debt.get(file) {
            None => problems.push(format!(
                "{file}: {now} sized site(s) without a `{MARKER} bounded|budget` class"
            )),
            Some(was) if now > was => problems.push(format!("{file}: {now} grew from {was}")),
            Some(was) if now < was => {
                problems.push(format!("{file}: {now} shrank from {was}; lower its debt"))
            }
            Some(_) => {}
        }
    }
    for file in debt.keys().filter(|f| !found.contains_key(*f)) {
        problems.push(format!("{file}: clean now; remove it from MEMORY_DEBT"));
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

#[test]
#[cfg_attr(not(feature = "long-tests"), ignore = "prints the memory debt")]
fn memory_debt_listing() {
    for (f, n) in counts() {
        println!("    (\"{f}\", {n}),");
    }
}

#[test]
#[cfg_attr(not(feature = "long-tests"), ignore = "prints the sized sites")]
fn memory_site_listing() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    for path in fleet_sources() {
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(&path)
            .display()
            .to_string();
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        for n in unclassified(&rel, &text) {
            println!(
                "SITE {rel}:{n}: {}",
                text.lines().nth(n - 1).unwrap_or("").trim()
            );
        }
    }
}
