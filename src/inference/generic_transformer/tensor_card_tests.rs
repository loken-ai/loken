//! The card kernels of the tensor layer held to the host code of the generic transformer:
//! the expert products, the hyper-connection stream, the rounding of the compressed band
//! and of the latent cache, and the paired projection.

use crate::tensor::cuda::*;
use crate::tensor::cuda_ext::CudaSlice;
use crate::tensor::quantized::GgmlDType;

/// Routed experts on the card are the host's bit for bit on every card path: one row, a
/// decode's block, a verify's instances, a prompt's rows from staged and from resident weights,
/// and a layer's rows. Where an expert runs must not change what it gives, or a greedy decode
/// depends on which experts earlier requests left on the card.
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
fn card_experts_are_the_hosts_bit_for_bit() {
    for (format, gate, down) in [
        (ExpertFormat::Iq2XxsQ2K, GgmlDType::Iq2Xxs, GgmlDType::Q2K),
        (ExpertFormat::Iq3XxsQ3K, GgmlDType::Iq3Xxs, GgmlDType::Q3K),
    ] {
        card_experts_match_the_host(format, gate, down, (1024, 512, 11));
    }
}

/// IQ2_XXS and Q2_K experts are the host's bit for bit when a warp takes the sub-blocks of a
/// row in several passes of its lanes, the last pass short, and over tiles of every length.
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
fn card_experts_over_short_lane_passes_are_the_hosts_bit_for_bit() {
    card_experts_match_the_host(
        ExpertFormat::Iq2XxsQ2K,
        GgmlDType::Iq2Xxs,
        GgmlDType::Q2K,
        (5 * 256, 3 * 256, 2 * EXACT_TILE + 1),
    );
}

/// The bit-for-bit check of experts with `gate` gate and up and a `down` down, `dim` and
/// `inter` wide, over `n` rows.
fn card_experts_match_the_host(
    format: ExpertFormat,
    gate: GgmlDType,
    down: GgmlDType,
    (dim, inter, n): (usize, usize, usize),
) {
    use crate::inference::generic_transformer::block_scaled_experts::BlockScaledExpert;
    use crate::tensor::blockscaled::projection::Projection;
    use crate::tensor::quantized::QTensor;
    use crate::tensor::{Device, Tensor};
    let Ok(dev) = CudaDevice::new(0) else {
        eprintln!("no CUDA device; the card experts are NOT covered by this run");
        return;
    };
    let limit = 7.0f32;
    let draw = |seed: u32, len: usize, scale: f32| -> Vec<f32> {
        (0..len)
            .map(|i| {
                (((i as u32)
                    .wrapping_add(seed.wrapping_mul(0x9E37_79B9))
                    .wrapping_mul(2_654_435_761)
                    .rotate_left(11)
                    >> 8) as f32
                    / (1 << 24) as f32
                    - 0.5)
                    * scale
            })
            .collect()
    };
    let quant = |w: Vec<f32>, rows: usize, cols: usize, dtype: GgmlDType| {
        let t = Tensor::from_vec(w, (rows, cols), &Device::Cpu).unwrap();
        Projection::Quant(std::sync::Arc::new(QTensor::quantize(&t, dtype).unwrap()))
    };
    let experts: Vec<BlockScaledExpert> = (0..3u32)
        .map(|j| BlockScaledExpert {
            gate: quant(draw(10 * j + 1, inter * dim, 0.08), inter, dim, gate),
            up: quant(draw(10 * j + 2, inter * dim, 0.08), inter, dim, gate),
            down: quant(draw(10 * j + 3, dim * inter, 0.08), dim, inter, down),
        })
        .collect();
    // Rows large enough for the clamps to bite, one of zeros, one with a lone extreme.
    let mut x = draw(99, n * dim, 6.0);
    x[4 * dim..5 * dim].fill(0.0);
    x[7 * dim + 300] = 400.0;
    let row = |t: usize| &x[t * dim..(t + 1) * dim];
    let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();

    // The host: each expert over each row, and the rows entering its down projection.
    let host: Vec<Vec<(Vec<f32>, Vec<f32>)>> = experts
        .iter()
        .map(|e| {
            (0..n)
                .map(|t| {
                    let xe = Tensor::from_vec(row(t).to_vec(), (1, dim), &Device::Cpu).unwrap();
                    let h = std::cell::RefCell::new(Vec::new());
                    let seen = |r: &[f32]| *h.borrow_mut() = r.to_vec();
                    let out = e
                        .forward_seen(&xe, limit, Some(&seen))
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap();
                    (h.into_inner(), out)
                })
                .collect()
        })
        .collect();
    let stream = dev.stream();
    let bytes = |p: &Projection| match p {
        Projection::Quant(q) => q.data().unwrap().into_owned(),
        _ => unreachable!(),
    };
    let host_bytes: Vec<[Vec<u8>; 3]> = experts
        .iter()
        .map(|e| [bytes(&e.gate), bytes(&e.up), bytes(&e.down)])
        .collect();
    let on_card: Vec<[std::sync::Arc<CudaSlice<u8>>; 3]> = host_bytes
        .iter()
        .map(|b| {
            b.clone()
                .map(|w| std::sync::Arc::new(stream.clone_htod(&w).unwrap()))
        })
        .collect();
    let tables = &expert_tables(&dev, format).unwrap();
    let refs: Vec<(&CudaSlice<u8>, &CudaSlice<u8>, &CudaSlice<u8>)> =
        on_card.iter().map(|w| (&*w[0], &*w[1], &*w[2])).collect();

    for t in 0..n {
        let (h, out) = gpu_expert_row(
            &dev,
            refs[1].0,
            refs[1].1,
            refs[1].2,
            tables,
            (dim, inter),
            row(t),
            limit,
        )
        .unwrap();
        assert_eq!(
            bits(&h),
            bits(&host[1][t].0),
            "{format:?} card row h, row {t}"
        );
        assert_eq!(
            bits(&out),
            bits(&host[1][t].1),
            "{format:?} card row, row {t}"
        );
        let block =
            gpu_expert_rows_grouped(&dev, &refs, tables, (dim, inter), row(t), limit).unwrap();
        for (j, (_, o)) in block.iter().enumerate() {
            assert_eq!(
                bits(o),
                bits(&host[j][t].1),
                "{format:?} card block, expert {j} row {t}"
            );
        }
    }
    // A verify's instances: each expert over some of the rows, the instances of one expert
    // together, more of them than a tile.
    let picks: Vec<(usize, usize)> = (0..experts.len())
        .flat_map(|j| {
            (0..n)
                .filter(move |t| (t + j) % 3 != 0)
                .map(move |t| (j, t))
        })
        .collect();
    let inst: Vec<(&CudaSlice<u8>, &CudaSlice<u8>, &CudaSlice<u8>)> =
        picks.iter().map(|&(j, _)| refs[j]).collect();
    let xs: Vec<f32> = picks
        .iter()
        .flat_map(|&(_, t)| row(t).iter().copied())
        .collect();
    let got = gpu_expert_rows_grouped_multi(&dev, &inst, tables, (dim, inter), &xs, limit).unwrap();
    for (k, &(j, t)) in picks.iter().enumerate() {
        assert_eq!(
            bits(&got[k]),
            bits(&host[j][t].1),
            "{format:?} card instances, expert {j} row {t}"
        );
    }
    // A prompt's rows, from staged weights and from the card's.
    for j in 0..experts.len() {
        for resident in [false, true] {
            let weights = if resident {
                on_card[j].clone().map(ExpertWeight::Card)
            } else {
                [
                    ExpertWeight::Host(&host_bytes[j][0]),
                    ExpertWeight::Host(&host_bytes[j][1]),
                    ExpertWeight::Host(&host_bytes[j][2]),
                ]
            };
            let (h, out) =
                gpu_expert_tokens(&dev, weights, tables, (inter, dim), &x, limit).unwrap();
            for t in 0..n {
                assert_eq!(
                    bits(&h[t * inter..(t + 1) * inter]),
                    bits(&host[j][t].0),
                    "{format:?} card prompt h, expert {j} row {t}"
                );
                assert_eq!(
                    bits(&out[t * dim..(t + 1) * dim]),
                    bits(&host[j][t].1),
                    "{format:?} card prompt, expert {j} row {t} resident {resident}"
                );
            }
        }
    }
    // A layer's rows, read where the layer's input lies.
    let layer = gpu_layer_begin(&dev, &x, dim).unwrap();
    for j in 0..experts.len() {
        let toks: Vec<u32> = (0..n as u32)
            .filter(|t| (*t as usize + j).is_multiple_of(2))
            .collect();
        let weights = [
            ExpertWeight::Host(&host_bytes[j][0]),
            ExpertWeight::Host(&host_bytes[j][1]),
            ExpertWeight::Host(&host_bytes[j][2]),
        ];
        let out = gpu_expert_layer_rows(&dev, weights, tables, (inter, dim), &layer, &toks, limit)
            .unwrap();
        for (r, &t) in toks.iter().enumerate() {
            assert_eq!(
                bits(&out[r * dim..(r + 1) * dim]),
                bits(&host[j][t as usize].1),
                "{format:?} card layer, expert {j} row {t}"
            );
        }
    }
}

/// The stream's mixes, collapse and update on the card equal the host's, to rounding.
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
fn gpu_hc_stream_matches_the_cpu() {
    use crate::inference::generic_transformer::hyper::sinkhorn::{SinkhornMeta, SinkhornMixer};
    use crate::tensor::{Device, Tensor};
    let Ok(dev) = CudaDevice::new(0) else {
        eprintln!("no CUDA device; the card stream is NOT covered by this run");
        return;
    };
    let (n, hc, d) = (37usize, 4usize, 96usize);
    let mix_hc = (2 + hc) * hc;
    let wave = |len: usize, k: f32, amp: f32, off: f32| -> Vec<f32> {
        (0..len)
            .map(|i| ((i as f32) * k).sin() * amp + off)
            .collect()
    };
    let x = wave(n * hc * d, 0.173, 1.5, 0.1);
    let func = wave(mix_hc * hc * d, 0.071, 0.2, 0.0);
    let scale = [0.7f32, 1.1, 0.9];
    let base = wave(mix_hc, 0.9, 0.5, 0.0);
    let (iters, norm_eps, hc_eps) = (20usize, 1e-6f32, 1e-6f32);
    let rt = Tensor::from_vec(x.clone(), (1, n, hc * d), &Device::Cpu).unwrap();
    let ft = Tensor::from_vec(func.clone(), (mix_hc, hc * d), &Device::Cpu).unwrap();
    let st = Tensor::from_vec(scale.to_vec(), 3, &Device::Cpu).unwrap();
    let bt = Tensor::from_vec(base.clone(), mix_hc, &Device::Cpu).unwrap();
    let meta = SinkhornMeta {
        streams: hc,
        iterations: iters,
        eps: hc_eps,
    };
    let mixer = SinkhornMixer::new(&ft, &st, &bt, meta, d, norm_eps).unwrap();
    let want = mixer.mixes(&rt).unwrap();
    let mut s = HcStreamDev::open(&dev, &x, hc, d).unwrap();
    let (pre, post, comb) = s
        .mixes(&dev, &func, &scale, &base, iters, norm_eps, hc_eps)
        .unwrap();
    let close = |a: &[f32], b: &[f32], what: &str| {
        let worst = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        let range = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(
            worst <= 2e-5 * range.max(1.0),
            "{what}: worst {worst} of {range}"
        );
    };
    close(&pre, &want.pre.concat(), "pre");
    close(&post, &want.post.concat(), "post");
    close(
        &comb,
        &want
            .comb
            .iter()
            .flatten()
            .flatten()
            .copied()
            .collect::<Vec<_>>(),
        "comb",
    );
    // The collapse and the update, from the host's own coefficients.
    let w = wave(d, 0.37, 0.3, 1.0);
    let wt = Tensor::from_vec(w.clone(), d, &Device::Cpu).unwrap();
    let collapsed =
        crate::tensor::ops::rms_norm(&mixer.pre(&rt, &want.pre).unwrap(), &wt, 1e-6).unwrap();
    let got = s.pre_norm(&dev, &want.pre.concat(), &w, 1e-6).unwrap();
    close(
        &got,
        &collapsed.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
        "collapse",
    );
    let xo = wave(n * d, 0.53, 0.8, 0.0);
    let xot = Tensor::from_vec(xo.clone(), (1, n, d), &Device::Cpu).unwrap();
    let after = mixer.post(&xot, &rt, &want.post, &want.comb).unwrap();
    s.post(
        &dev,
        &xo,
        &want.post.concat(),
        &want
            .comb
            .iter()
            .flatten()
            .flatten()
            .copied()
            .collect::<Vec<_>>(),
    )
    .unwrap();
    close(
        &s.rows(&dev, 0, n).unwrap(),
        &after.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
        "update",
    );
    close(
        &s.rows(&dev, n - 1, 1).unwrap(),
        &after.flatten_all().unwrap().to_vec1::<f32>().unwrap()[(n - 1) * hc * d..],
        "last row",
    );
}

/// The card's fp8 and fp4 round trips give the host's bits on rows of varied magnitude.
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
fn the_card_rounds_as_the_host_does() {
    let Ok(dev) = CudaDevice::new(0) else {
        eprintln!("no CUDA device; the card rounding is NOT covered by this run");
        return;
    };
    let rows = 7usize;
    let v: Vec<f32> = (0..rows * 128)
        .map(|i| {
            let r = i / 128;
            ((i as f32) * 0.37).sin() * 10f32.powi(r as i32 - 3)
                + if i % 97 == 0 { 400.0 } else { 0.0 }
        })
        .collect();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    let mut want8 = v.clone();
    crate::inference::generic_transformer::latent_mqa::fp8_round_trip(&mut want8, 32);
    let mut x = upload_f32(&dev, "t", &v).unwrap();
    fp8_round(&dev, &mut x, 32).unwrap();
    assert_eq!(bits(&download(&dev, &x)), bits(&want8), "fp8");
    for (block, pow2) in [(16usize, false), (32, true)] {
        let mut want4 = v.clone();
        crate::inference::generic_transformer::compressed_band::fp4_round_trip(
            &mut want4, block, pow2,
        );
        let mut x = upload_f32(&dev, "t", &v).unwrap();
        fp4_round(&dev, &mut x, block, pow2).unwrap();
        assert_eq!(bits(&download(&dev, &x)), bits(&want4), "fp4 block {block}");
    }
}

/// The card keeps the candidate blocks the host keeps, and a reader's scores outside them
/// become -inf, for scores with ties and a reach short of the width.
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
fn the_card_keeps_the_hosts_candidate_blocks() {
    use crate::inference::generic_transformer::compressed_band::{
        apply_candidate_mask as host_apply, select_candidate_blocks,
    };
    let Ok(dev) = CudaDevice::new(0) else {
        eprintln!("no CUDA device; the card candidate blocks are NOT covered by this run");
        return;
    };
    for (width, reach, block, keep) in [
        (5000usize, 4321usize, 64usize, 16usize),
        (700, 700, 32, 8),
        (100, 37, 16, 4),
        (50, 50, 64, 3),
        (9, 0, 4, 2),
    ] {
        // Ties: every third score repeats; positions past the reach are -inf.
        let scores: Vec<f32> = (0..width)
            .map(|i| {
                if i < reach {
                    ((i / 3) as f32 * 0.731).sin()
                } else {
                    f32::NEG_INFINITY
                }
            })
            .collect();
        let want = select_candidate_blocks(&scores, 1, width, &[reach], keep, block);
        let sd = upload_f32(&dev, "s", &scores).unwrap();
        let mask = candidate_mask(&dev, &sd, reach, block, keep).unwrap();
        let got: Vec<bool> = download(&dev, &mask).iter().map(|&f| f != 0.0).collect();
        assert_eq!(
            got, want,
            "width {width} reach {reach} block {block} keep {keep}"
        );
        let reader: Vec<f32> = wave(width, 0.37, 2.0);
        let mut rd = upload_f32(&dev, "r", &reader).unwrap();
        apply_candidate_mask(&dev, &mut rd, &mask).unwrap();
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&download(&dev, &rd)),
            bits(&host_apply(&reader, &want))
        );
    }
}

/// Two weights of one format over one activation in one launch give each the bits of its
/// own launch.
#[test]
#[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
fn a_pair_of_weights_matches_two_launches() {
    use crate::tensor::quantized::{GgmlDType, QTensor};
    use crate::tensor::{Device, Tensor};
    let Ok(dev) = Device::new_cuda(0) else {
        return;
    };
    let k = 2560usize;
    let weight =
        |n: usize, seed: usize| -> crate::inference::generic_transformer::projection::QMatMul {
            let t = Tensor::from_vec(
                (0..n * k)
                    .map(|i| (((i * 7919 + seed) % 2003) as f32 - 1000.0) * 0.0007)
                    .collect(),
                (n, k),
                &dev,
            )
            .unwrap();
            let qt = QTensor::quantize_onto(&t, GgmlDType::Q4K, &dev).unwrap();
            crate::inference::generic_transformer::projection::QMatMul::from_qtensor(qt).unwrap()
        };
    let (wq, wk) = (weight(2048, 3), weight(1024, 11));
    let x = Tensor::from_vec(
        (0..k)
            .map(|i| ((i * 31 % 211) as f32 - 100.0) * 0.013)
            .collect(),
        (1, 1, k),
        &dev,
    )
    .unwrap();
    let a = wq
        .quantize_for_matvec(&x)
        .unwrap()
        .expect("the mat-vec takes the row");
    let (q, kk) = wq
        .forward_quantized_pair(&wk, &a)
        .unwrap()
        .expect("the pair is two weights of one format");
    let host = |t: &Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert_eq!(host(&q), host(&wq.forward_quantized(&a).unwrap().unwrap()));
    assert_eq!(host(&kk), host(&wk.forward_quantized(&a).unwrap().unwrap()));
}

// The rows, weights and readbacks the tests share.

fn wave(len: usize, k: f32, amp: f32) -> Vec<f32> {
    (0..len).map(|i| ((i as f32) * k).sin() * amp).collect()
}

fn download(dev: &CudaDevice, s: &CudaSlice<f32>) -> Vec<f32> {
    dev.stream().clone_dtoh(s).unwrap()
}
