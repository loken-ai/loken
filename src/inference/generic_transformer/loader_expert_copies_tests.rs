//! The fused gate and up stack of GELU experts, built 1 expert at a time.

use super::loader::fused_gate_up_q8;
use crate::tensor::quantized::{GgmlDType, QTensor};
use crate::tensor::{Device, Tensor};
use std::sync::Arc;

const EXPERTS: usize = 3;
const FFN: usize = 64;
const HIDDEN: usize = 256;

/// Values spread over [-1, 1], the same for the same `seed`.
fn values(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i + seed) * 37) % 101) as f32 / 50.0 - 1.0)
        .collect()
}

/// A stack of `[EXPERTS, FFN, HIDDEN]` in `dtype`.
fn stack(seed: usize, dtype: GgmlDType) -> Arc<QTensor> {
    let t = Tensor::from_vec(
        values(EXPERTS * FFN * HIDDEN, seed),
        (EXPERTS, FFN, HIDDEN),
        &Device::Cpu,
    )
    .unwrap();
    Arc::new(QTensor::quantize(&t, dtype).unwrap())
}

/// The stack built 1 expert at a time holds the blocks of the whole concatenation quantised.
#[test]
fn the_fused_stack_built_per_expert_equals_the_whole_stack_quantised() {
    for dtype in [GgmlDType::Q8_0, GgmlDType::Q4K] {
        let (gate, up) = (stack(0, dtype), stack(7, dtype));
        let fused = fused_gate_up_q8(&gate, &up).unwrap();
        let whole = Tensor::cat(
            &[
                &gate.dequantize(&Device::Cpu).unwrap(),
                &up.dequantize(&Device::Cpu).unwrap(),
            ],
            1,
        )
        .unwrap();
        let whole = QTensor::quantize(&whole, GgmlDType::Q8_0).unwrap();
        assert_eq!(fused.data(), &whole.data().unwrap()[..], "{dtype:?}");
    }
}

/// Stacks of different shapes have no fused stack.
#[test]
fn stacks_of_different_shapes_are_refused() {
    let gate = stack(0, GgmlDType::Q8_0);
    let t = Tensor::from_vec(values(2 * FFN * HIDDEN, 1), (2, FFN, HIDDEN), &Device::Cpu).unwrap();
    let up = Arc::new(QTensor::quantize(&t, GgmlDType::Q8_0).unwrap());
    assert!(fused_gate_up_q8(&gate, &up).is_err());
}
