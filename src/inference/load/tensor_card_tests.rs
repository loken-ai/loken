//! The card encoders and products of the tensor layer held to the host encoders and products
//! of the loader.

use crate::tensor::cuda::*;
use crate::tensor::quantized::GgmlDType;

/// The card encoders of iq2_s, iq3_s, iq4_xs, iq4_nl, q4_K, q5_K and q6_K write the host
/// encoders' blocks, with an importance and without.
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
fn card_exact_encoders_write_the_host_blocks() {
    let Ok(dev) = CudaDevice::new(0) else {
        eprintln!("no CUDA device; the card exact encoders are NOT covered by this run");
        return;
    };
    let (r, cols) = (48usize, 1024usize);
    let xs = rows(r, cols);
    let imp = importance(cols);
    let ones = vec![1f32; cols];
    for dtype in [
        GgmlDType::Iq2S,
        GgmlDType::Iq3S,
        GgmlDType::Iq4Xs,
        GgmlDType::Iq4Nl,
        GgmlDType::Q4K,
        GgmlDType::Q5K,
        GgmlDType::Q6K,
    ] {
        for guided in [true, false] {
            let host = if guided {
                crate::inference::load::calibrated::quantize_projection(
                    dtype,
                    &xs,
                    r,
                    cols,
                    Some(&(imp.clone(), Vec::new(), 0)),
                    false,
                    crate::inference::load::calibrated::Recipe {
                        min_rows: usize::MAX,
                        damping: 1.0,
                    },
                )
                .unwrap()
            } else {
                crate::tensor::quant_cpu::from_float_bytes(dtype, &xs).unwrap()
            };
            let card =
                gpu_quantize_exact(&dev, dtype, &xs, guided.then_some(&imp[..]), cols).unwrap();
            let w = if guided { &imp } else { &ones };
            let (e_card, e_host) = (
                weighted(dtype, &card, &xs, w),
                weighted(dtype, &host, &xs, w),
            );
            let block = dtype.type_size();
            let off = differing(&card, &host, block);
            eprintln!(
                "{dtype:?} guided {guided}: {off} of {} blocks differ, card {e_card} host {e_host}",
                host.len() / block
            );
            assert_eq!(
                off, 0,
                "{dtype:?} guided {guided}: the card wrote other blocks"
            );
        }
    }
}

/// Seconds each encoder takes on a 2304 by 5120 matrix, weighted, on the card and on the host.
#[test]
#[cfg_attr(not(feature = "long-tests"), ignore = "a timing, not a check")]
fn time_the_encoders_on_an_expert_matrix() {
    let Ok(dev) = CudaDevice::new(0) else {
        return;
    };
    let (r, cols) = (2304usize, 5120usize);
    let xs = rows(r, cols);
    let imp = importance(cols);
    for dtype in [
        GgmlDType::Iq2Xxs,
        GgmlDType::Iq3Xxs,
        GgmlDType::Iq2S,
        GgmlDType::Iq3S,
        GgmlDType::Iq4Xs,
        GgmlDType::Iq4Nl,
        GgmlDType::Q2K,
        GgmlDType::Q3K,
        GgmlDType::Q4K,
        GgmlDType::Q5K,
        GgmlDType::Q6K,
    ] {
        let card = |dev: &CudaDevice| -> Vec<u8> {
            match dtype {
                GgmlDType::Iq2Xxs => gpu_quantize_iq2_xxs(dev, &xs, Some(&imp), cols),
                GgmlDType::Iq3Xxs => gpu_quantize_iq3_xxs(dev, &xs, Some(&imp), cols),
                GgmlDType::Q2K => gpu_quantize_q2_k_guided(dev, &xs, &imp, cols),
                GgmlDType::Q3K => gpu_quantize_q3_k_guided(dev, &xs, &imp, cols),
                _ => gpu_quantize_exact(dev, dtype, &xs, Some(&imp), cols),
            }
            .unwrap()
        };
        card(&dev);
        let start = std::time::Instant::now();
        card(&dev);
        let on_card = start.elapsed().as_secs_f64();
        let start = std::time::Instant::now();
        crate::inference::load::calibrated::quantize_projection(
            dtype,
            &xs,
            r,
            cols,
            Some(&(imp.clone(), Vec::new(), 0)),
            false,
            crate::inference::load::calibrated::Recipe {
                min_rows: usize::MAX,
                damping: 1.0,
            },
        )
        .unwrap();
        let on_host = start.elapsed().as_secs_f64();
        eprintln!("{dtype:?}: card {on_card:.3} s, host {on_host:.3} s");
    }
}

/// A rectangular row-major product on the card equals the one on the CPU, to rounding.
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
fn gpu_matmul_host_matches_the_cpu() {
    let Ok(dev) = CudaDevice::new(0) else {
        eprintln!("no CUDA device; the GPU matmul is NOT covered by this run");
        return;
    };
    let (m, k, n) = (37usize, 53usize, 29usize);
    let value = |i: usize, salt: u32| {
        let h = (i as u32 ^ salt)
            .wrapping_mul(2_654_435_761)
            .rotate_left(11);
        (h >> 8) as f32 / (1 << 24) as f32 - 0.5
    };
    let a: Vec<f32> = (0..m * k).map(|i| value(i, 7)).collect();
    let b: Vec<f32> = (0..k * n).map(|i| value(i, 91)).collect();
    let mut want = vec![0f32; m * n];
    crate::inference::load::compensate::cpu_product(&a, &b, &mut want, (m, k, n)).unwrap();
    let mut got = vec![0f32; m * n];
    gpu_matmul_host(&dev, &a, &b, &mut got, (m, k, n)).unwrap();
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() <= 1e-4 * w.abs().max(1.0), "{g} against {w}");
    }
}

// The rows, weights and readbacks the tests share.

/// Rows with a spread, a heavy tail, sign runs, an empty block and a constant one.
fn rows(rows: usize, cols: usize) -> Vec<f32> {
    let mut v = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        v ^= v << 13;
        v ^= v >> 7;
        v ^= v << 17;
        (v >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0
    };
    (0..rows * cols)
        .map(|i| {
            let (r, c) = (i / cols, i % cols);
            match r % 6 {
                0 if c < 256 => 0.0,
                1 if c < 256 => 0.013,
                2 => next() * 0.02 + if c % 97 == 0 { 0.4 } else { 0.0 },
                3 => next().abs() * 0.05,
                4 => next().powi(3) * 0.1,
                _ => next() * 0.03,
            }
        })
        .collect()
}

fn importance(cols: usize) -> Vec<f32> {
    (0..cols)
        .map(|c| 0.05 + ((c * 37) % 97) as f32 / 40.0)
        .collect()
}

/// The weighted error a quantisation leaves, relative to the weight's weighted size.
fn weighted(dtype: GgmlDType, b: &[u8], xs: &[f32], imp: &[f32]) -> f64 {
    let mut got = vec![0f32; xs.len()];
    crate::tensor::quant_cpu::to_float_bytes(dtype, b, &mut got).unwrap();
    let (mut num, mut den) = (0f64, 0f64);
    for (i, (g, t)) in got.iter().zip(xs).enumerate() {
        let w = imp[i % imp.len()] as f64;
        num += w * (*g as f64 - *t as f64).powi(2);
        den += w * (*t as f64).powi(2);
    }
    (num / den).sqrt()
}

/// Blocks of `block` bytes that differ between `a` and `b`.
fn differing(a: &[u8], b: &[u8], block: usize) -> usize {
    a.chunks(block)
        .zip(b.chunks(block))
        .filter(|(x, y)| x != y)
        .count()
}
