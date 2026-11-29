//! The mat-vec kernels against the host's dequantised weights, on every Vulkan device listed.
//! A machine without one passes them without running anything.

use super::stack::{grouped_probe, matvec_probe, RawTensor};
use crate::tensor::quantized::{GgmlDType, QTensor};
use crate::tensor::{Device, Tensor};

/// A deterministic spread of values in `[-1, 1)`.
fn values(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s as f32 / u32::MAX as f32) * 2.0 - 1.0
        })
        .collect()
}

/// Runs `dtype` on `tokens` tokens through the integer kernels (`coop` false) or, where a device
/// has them, the cooperative-matrix ones, whose f16 tiles round the weights and activations.
fn check(dtype: GgmlDType, tokens: usize, coop: bool) {
    let (rows, cols) = (70, 512);
    let w = Tensor::from_vec(values(rows * cols, 7), (rows, cols), &Device::Cpu).unwrap();
    let q = QTensor::quantize(&w, dtype).unwrap();
    let dense = q
        .dequantize(&Device::Cpu)
        .unwrap()
        .to_dtype(crate::tensor::DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let x = values(tokens * cols, 11);
    let raw = RawTensor {
        dtype,
        rows,
        cols,
        bytes: q.data().unwrap(),
    };
    for d in super::devices() {
        let (got, shared) = matvec_probe(d.index, &raw, &x, tokens, coop).unwrap();
        // The kernels read int8 blocks of 32 for every format but the floats, as the quantiser
        // makes them, `shared` values to a scale.
        let seen = if matches!(dtype, GgmlDType::F16 | GgmlDType::BF16 | GgmlDType::F32) {
            x.clone()
        } else {
            x.chunks(shared)
                .flat_map(|b| {
                    let mx = b.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let (d, inv) = (mx / 127.0, if mx > 0.0 { 127.0 / mx } else { 0.0 });
                    b.iter()
                        .map(move |v| (v * inv).round_ties_even().clamp(-127.0, 127.0) * d)
                })
                .collect()
        };
        let want: Vec<f32> = (0..tokens)
            .flat_map(|t| {
                let (seen, dense) = (&seen, &dense);
                (0..rows).map(move |r| {
                    (0..cols)
                        .map(|c| dense[r * cols + c] as f64 * seen[t * cols + c] as f64)
                        .sum::<f64>() as f32
                })
            })
            .collect();
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        let err = got
            .iter()
            .zip(&want)
            .fold(0f32, |m, (g, w)| m.max((g - w).abs()));
        println!(
            "{} on {}: max error {err:.2e} of {scale:.2e}",
            dtype.gguf_name(),
            d.name
        );
        assert!(
            err <= scale * if coop { 2e-3 } else { 1e-4 },
            "{} on {}: error {err} of {scale}",
            dtype.gguf_name(),
            d.name
        );
    }
}

#[test]
fn matvec_q4k() {
    check(GgmlDType::Q4K, 3, false);
}

#[test]
fn matvec_q5k() {
    check(GgmlDType::Q5K, 3, false);
}

#[test]
fn many_tokens_q5k() {
    check(GgmlDType::Q5K, 40, false);
}

#[test]
fn matvec_q6k() {
    check(GgmlDType::Q6K, 3, false);
}

#[test]
fn matvec_q8_0() {
    check(GgmlDType::Q8_0, 3, false);
}

#[test]
fn matvec_q5_0() {
    check(GgmlDType::Q5_0, 3, false);
}

#[test]
fn matvec_mxfp4() {
    check(GgmlDType::MxFp4, 3, false);
}

#[test]
fn many_tokens_mxfp4() {
    check(GgmlDType::MxFp4, 40, false);
}

#[test]
fn matvec_f16() {
    check(GgmlDType::F16, 3, false);
}

#[test]
fn matvec_bf16() {
    check(GgmlDType::BF16, 3, false);
}

#[test]
fn many_tokens_bf16() {
    check(GgmlDType::BF16, 40, false);
}

#[test]
fn matvec_f32() {
    check(GgmlDType::F32, 3, false);
}

#[test]
fn many_tokens_f32() {
    check(GgmlDType::F32, 40, false);
}

#[test]
fn matmat_q4k() {
    check(GgmlDType::Q4K, 40, false);
}

#[test]
fn matmat_q6k() {
    check(GgmlDType::Q6K, 40, false);
}

#[test]
fn matmat_q8_0() {
    check(GgmlDType::Q8_0, 40, false);
}

#[test]
fn matmat_q5_0() {
    check(GgmlDType::Q5_0, 40, false);
}

#[test]
fn coop_q4k() {
    check(GgmlDType::Q4K, 100, true);
}

#[test]
fn coop_q6k() {
    check(GgmlDType::Q6K, 100, true);
}

#[test]
fn coop_q8_0() {
    check(GgmlDType::Q8_0, 100, true);
}

#[test]
fn coop_q5_0() {
    check(GgmlDType::Q5_0, 100, true);
}

#[test]
fn coop_f16() {
    check(GgmlDType::F16, 100, true);
}

#[test]
fn matmat_f16() {
    check(GgmlDType::F16, 40, false);
}

/// The grouped expert kernel of `dtype` against the per-pair kernel on the same routes, with
/// the activations of the tokens, or with `by_pair` of the pairs.
///
/// Expert 0 has more pairs than a tile holds.
/// Expert 2 has a single pair.
/// Expert 3 has none.
fn grouped(dtype: GgmlDType, by_pair: bool) {
    let (experts, rows, cols, used, tokens) = (4, 70, 512, 2, 40);
    let w = Tensor::from_vec(
        values(experts * rows * cols, 7),
        (experts * rows, cols),
        &Device::Cpu,
    )
    .unwrap();
    let q = QTensor::quantize(&w, dtype).unwrap();
    let raw = RawTensor {
        dtype,
        rows: experts * rows,
        cols,
        bytes: q.data().unwrap(),
    };
    let chosen: Vec<u32> = (0..tokens)
        .flat_map(|t| [0, if t == 7 { 2 } else { 1 }])
        .collect();
    let xrows = if by_pair { chosen.len() } else { tokens };
    let x = values(xrows * cols, 11);
    for d in super::devices() {
        let (got, want, shared) =
            grouped_probe(d.index, &raw, experts, &x, &chosen, used, by_pair).unwrap();
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        let err = got
            .iter()
            .zip(&want)
            .fold(0f32, |m, (g, w)| m.max((g - w).abs()));
        println!(
            "{} grouped on {}: max error {err:.2e} of {scale:.2e}, {shared} values a scale",
            dtype.gguf_name(),
            d.name
        );
        assert!(got.iter().all(|v| v.is_finite()), "{}", d.name);
        assert!(
            err <= scale * 1e-4,
            "{} on {}: error {err} of {scale}",
            dtype.gguf_name(),
            d.name
        );
    }
}

#[test]
fn grouped_q4k() {
    grouped(GgmlDType::Q4K, false);
}

#[test]
fn grouped_q6k() {
    grouped(GgmlDType::Q6K, true);
}

#[test]
fn grouped_q8_0() {
    grouped(GgmlDType::Q8_0, false);
}

#[test]
fn grouped_q5_0() {
    grouped(GgmlDType::Q5_0, true);
}

/// The cache store keeps each key and value at the f16 nearest to it, ties to even.
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
fn cache_store_rounds_to_nearest() {
    let (heads, hd) = (4, 128);
    let k = values(heads * hd, 3);
    let v = values(heads * hd, 5);
    for d in super::devices() {
        let (kc, vc) = super::stack::cache_store_probe(d.index, &k, &v, heads, hd).unwrap();
        let off = |got: &[u16], want: &[f32]| {
            got.iter()
                .zip(want)
                .filter(|(g, w)| **g != half::f16::from_f32(**w).to_bits())
                .count()
        };
        let (bk, bv) = (off(&kc, &k), off(&vc, &v));
        println!(
            "cache store on {}: {bk} keys and {bv} values of {} off the nearest f16",
            d.name,
            k.len()
        );
        assert_eq!((bk, bv), (0, 0), "{}", d.name);
    }
}

/// A stack of one delta-rule layer of `shape` over a residual of `hidden`, its matrices F32
/// and its FFN one block wide, on device `device`.
fn delta_stack(
    device: usize,
    hidden: usize,
    shape: super::stack::DeltaShape,
) -> super::VulkanStack {
    use super::stack::{
        DeltaTensors, DenseSpec, FfnTensors, GateTensors, LayerTensors, MixerTensors, Routing,
    };
    let f32_matrix = |rows: usize, cols: usize, seed: u32| RawTensor {
        dtype: GgmlDType::F32,
        rows,
        cols,
        bytes: std::borrow::Cow::Owned(
            values(rows * cols, seed)
                .iter()
                .flat_map(|v| (v * 0.05).to_le_bytes())
                .collect(),
        ),
    };
    let (cd, vw, vg) = (shape.conv_dim(), shape.v_heads * shape.v_dim, shape.v_heads);
    let ffn = 32;
    let head_dim = shape.k_dim;
    let spec = DenseSpec {
        hidden,
        n_head: 1,
        n_kv: 1,
        head_dim,
        ffn,
        eps: 1e-6,
        rope_dim: head_dim,
        rope_adjacent: false,
        attn_scale: 1.0,
        ctx: 64,
        gelu: false,
        experts: 0,
        used: 0,
        expert_ffn: 0,
        norm_topk: false,
        residual_scale: None,
        attn_softcap: None,
        swiglu_clamp: None,
        shared_ffn: 0,
        routing: Routing::Softmax,
        delta: Some(shape),
    };
    let layer = LayerTensors {
        attn_norm: Some(vec![1.0; hidden]),
        mixer: MixerTensors::Delta(DeltaTensors {
            qkv: f32_matrix(cd, hidden, 1),
            z: f32_matrix(vw, hidden, 2),
            gates: GateTensors::Split {
                alpha: f32_matrix(vg, hidden, 3),
                beta: f32_matrix(vg, hidden, 4),
            },
            out: f32_matrix(hidden, vw, 5),
            conv: values(cd * shape.taps, 6),
            a: vec![-1.0; vg],
            dt_bias: vec![0.0; vg],
            norm: vec![1.0; shape.v_dim],
        }),
        ffn_norm: Some(vec![1.0; hidden]),
        ffn: FfnTensors::Dense {
            gate: f32_matrix(ffn, hidden, 7),
            up: f32_matrix(ffn, hidden, 8),
            down: f32_matrix(hidden, ffn, 9),
        },
        post_attn_norm: None,
        post_ffn_norm: None,
    };
    let half = head_dim / 2;
    let table = (vec![1.0; spec.ctx * half], vec![0.0; spec.ctx * half]);
    super::VulkanStack::new(device, spec, [Ok(layer)], &[table], half).unwrap()
}

/// Microseconds the delta rule's convolution and scan take on a step of `tokens` rows, the
/// least of `runs` timed steps.
fn delta_times(stack: &super::VulkanStack, tokens: usize, runs: usize) -> (f64, f64) {
    let mut best = (f64::MAX, f64::MAX);
    for _ in 0..runs {
        let times = stack.profile(tokens, 5).unwrap();
        let of = |prefix: &str| {
            times
                .iter()
                .filter(|(k, _)| k.starts_with(prefix))
                .map(|(_, us)| us)
                .sum::<f64>()
        };
        best = (best.0.min(of("delta_conv")), best.1.min(of("delta_scan")));
    }
    best
}

/// The lanes of the delta rule's kernels around the ones the stack picks when it is built,
/// timed at the shapes of the 0.8B and the 9B qwen3.5 models and of Qwen3.8, on a decode step
/// and on a prefill step.
/// Prints each choice's time beside the picked one's.
#[test]
#[ignore = "a microbench: run by hand on a machine with Vulkan devices"]
fn delta_lanes_sweep() {
    use super::stack::DeltaShape;
    let shapes = [
        ("qwen3.5 0.8b", 1024, 16, 16),
        ("qwen3.5 9b", 4096, 16, 32),
        ("qwen3.8", 2560, 16, 48),
    ];
    for d in super::devices() {
        for (name, hidden, k_heads, v_heads) in shapes {
            let shape = DeltaShape {
                k_heads,
                v_heads,
                k_dim: 128,
                v_dim: 128,
                taps: 4,
                tiled: false,
                gate_sigmoid: false,
                eps: 1e-6,
            };
            let mut stack = delta_stack(d.index, hidden, shape);
            let tuned = [1, super::stack::MAX_TOKENS].map(|t| (t, stack.delta_lanes(t)));
            for (tokens, derived) in tuned {
                stack.set_delta_lanes(derived);
                let base = delta_times(&stack, tokens, 20);
                println!(
                    "{} {name} tokens {tokens}: derived {derived:?}: conv {:.1} us, scan {:.1} us",
                    d.name, base.0, base.1
                );
                for conv in [32, 64, 128, 256, 512] {
                    stack.set_delta_lanes((conv, derived.1, derived.2));
                    let t = delta_times(&stack, tokens, 20);
                    println!("  conv lanes {conv}: {:.1} us", t.0);
                }
                for row in [2, 4, 8, 16, 32] {
                    for rows in [1, 2, 4, 8, 16, 32, 64]
                        .into_iter()
                        .filter(|r| row * r <= 256)
                    {
                        stack.set_delta_lanes((derived.0, row, row * rows));
                        let t = delta_times(&stack, tokens, 20);
                        println!(
                            "  scan {row} lanes a row, {rows} rows a workgroup: {:.1} us",
                            t.1
                        );
                    }
                }
            }
        }
    }
}
