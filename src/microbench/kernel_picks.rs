//! The kernel picks loken makes on a card, each swept around the pick: one mechanism a bench.
//!
//! - `matvec-pick`: a product of 2 to 8 rows over a quantised weight, through the plain
//!   mat-vec, the decode-order mat-vec and the tiled kernels, against the kernel the timing of
//!   the shape picked.
//! - `split-pick`: the splits of the paged decode, the split-K decode and the flash prefill
//!   attention, at each power of two from 1, against the split count loken's timing picks.
//! - `norm-pick`: the wide and the narrow RMSNorm kernels at row counts around the most rows
//!   loken gives the wide one.
//! - `moe-warps-pick`: the warps of an expert mat-vec block, at each power of two, against the
//!   count loken's timing picks.
//!
//! Each table names the fastest variant and the pick, and the pick's time over the fastest one.
//! A pick within run-to-run noise of the fastest shows a ratio within the spread the table also
//! gives: the 10th to 90th percentile of the fastest variant, over its median.

/// One measured setting of a swept parameter.
#[derive(Clone, Debug, PartialEq)]
pub struct Setting {
    pub label: String,
    pub median_us: f64,
    /// The 90th percentile over the 10th of the setting's calls.
    pub spread: f64,
}

/// The line of a sweep: each setting's median, the fastest, the pick and the pick's time over
/// the fastest one.
pub fn sweep_line(what: &str, settings: &[Setting], pick: &str) -> String {
    let fastest = settings
        .iter()
        .min_by(|a, b| a.median_us.total_cmp(&b.median_us));
    let picked = settings.iter().find(|s| s.label == pick);
    let mut out = format!("{what}:");
    for s in settings {
        out.push_str(&format!(" {}={:.1}", s.label, s.median_us));
    }
    match (fastest, picked) {
        (Some(f), Some(p)) => out.push_str(&format!(
            " | fastest {} | pick {} | pick/fastest {:.3} | spread of fastest {:.3}\n",
            f.label,
            p.label,
            p.median_us / f.median_us.max(f64::MIN_POSITIVE),
            f.spread
        )),
        _ => out.push_str(&format!(" | pick {pick} not swept\n")),
    }
    out
}

#[cfg(feature = "gpu")]
mod device {
    use super::*;
    use crate::microbench::marlin_rows::copies_for;
    use crate::microbench::stats::{run_for, Summary};
    use crate::microbench::{Context, Fail, Measured};
    use crate::tensor::cuda::MMVQ_PLAIN_BATCH;
    use crate::tensor::quantized::{GgmlDType, QHostTensor, QKernelMatMul};
    use crate::tensor::{DType, Device, Tensor};
    use std::sync::Arc;
    use std::time::Duration;

    /// The bytes of `blocks` synthetic blocks of `dtype`, each block's first 2 bytes a small
    /// finite f16.
    fn blocks(dtype: GgmlDType, count: usize, seed: u32) -> Vec<u8> {
        let size = dtype.type_size();
        let mut state = 0x9E37_79B9u32 ^ seed;
        (0..count * size)
            .map(|i| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                match i % size {
                    0 => 0x00,
                    1 => 0x2C,
                    _ => (state >> 24) as u8,
                }
            })
            .collect()
    }

    fn format_of(name: &str) -> Result<GgmlDType, String> {
        Ok(match name {
            "q4_0" => GgmlDType::Q4_0,
            "q4_1" => GgmlDType::Q4_1,
            "q5_0" => GgmlDType::Q5_0,
            "q5_1" => GgmlDType::Q5_1,
            "q8_0" => GgmlDType::Q8_0,
            "q2_k" => GgmlDType::Q2K,
            "q3_k" => GgmlDType::Q3K,
            "q4_k" => GgmlDType::Q4K,
            "q5_k" => GgmlDType::Q5K,
            "q6_k" => GgmlDType::Q6K,
            other => return Err(format!("no format `{other}`")),
        })
    }

    /// The card's second-level cache, in bytes.
    fn l2(card: &crate::microbench::card::Card) -> usize {
        card.dev
            .mmq_device_info()
            .map_or(0, |i| i.l2_bytes.max(0) as usize)
    }

    /// The median and spread of `samples`.
    fn setting(label: String, samples: &[f64]) -> Setting {
        let s = Summary::of(samples);
        Setting {
            label,
            median_us: s.median_us,
            spread: s.p90_us / s.p10_us.max(f64::MIN_POSITIVE),
        }
    }

    pub fn matvec(cx: &Context) -> Result<Vec<Measured>, String> {
        let card = cx.card.ok_or("matvec-pick needs a card")?;
        let o = cx.options;
        let (hidden, inter) = (cx.shapes.hidden, o.inter.unwrap_or(4 * cx.shapes.hidden));
        let device = Device::Cuda(card.dev.clone());
        let target = Duration::from_secs_f64(o.seconds);
        let fail = Fail::default();
        let stream = card.dev.stream().clone();
        let mut measured = Vec::new();
        for name in &o.formats {
            let dtype = format_of(name)?;
            for (n, k) in [(hidden, hidden), (inter, hidden), (hidden, inter)] {
                if !k.is_multiple_of(dtype.block_size()) {
                    continue;
                }
                let bytes = n * k / dtype.block_size() * dtype.type_size();
                let copies = (0..copies_for(l2(card), bytes))
                    .map(|c| {
                        let host = QHostTensor::from_bytes(
                            &blocks(dtype, n * k / dtype.block_size(), c as u32),
                            dtype,
                            vec![n, k],
                        )
                        .map_err(|e| format!("{e:?}"))?;
                        QKernelMatMul::from_qtensor_on(Arc::new(host), &device)
                            .map_err(|e| format!("{e:?}"))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                let x = stream
                    .alloc_zeros::<f32>(MMVQ_PLAIN_BATCH * k)
                    .map_err(|e| format!("{e:?}"))?;
                let shape = format!("{name} {n}x{k}");
                let mut lines = String::new();
                for rows in 2..=MMVQ_PLAIN_BATCH {
                    let pick = copies[0]
                        .picked_kernel(rows)
                        .ok_or("the weight is not on the card")?;
                    let mut settings = Vec::new();
                    for (kernel, label) in
                        crate::tensor::quantized::MATVEC_KERNELS.iter().enumerate()
                    {
                        let mut next = 0usize;
                        let samples = run_for(target, || {
                            let w = &copies[next % copies.len()];
                            next += 1;
                            let t = std::time::Instant::now();
                            fail.ok(w.product_through(&x, rows, kernel));
                            fail.ok(card.dev.synchronize());
                            t.elapsed().as_secs_f64() * 1e6
                        });
                        let variant = format!("{shape} rows={rows} {label}");
                        fail.check(&variant)?;
                        settings.push(setting(label.to_string(), &samples));
                        measured.push(Measured {
                            variant,
                            bytes: Some(bytes as u64),
                            samples_us: samples,
                            note: (kernel == pick).then(|| "loken's pick".to_string()),
                        });
                    }
                    let labels = crate::tensor::quantized::MATVEC_KERNELS;
                    lines.push_str(&sweep_line(
                        &format!("{shape} rows={rows}"),
                        &settings,
                        labels[pick],
                    ));
                }
                print!("{lines}");
            }
        }
        Ok(measured)
    }

    pub fn splits(cx: &Context) -> Result<Vec<Measured>, String> {
        let card = cx.card.ok_or("split-pick needs a card")?;
        let o = cx.options;
        let heads = o.heads.ok_or("split-pick needs --heads")?;
        let kv_heads = o.kv_heads.unwrap_or(heads);
        let hd = o.head_dim.unwrap_or(crate::microbench::DEFAULT_HEAD_DIM);
        let device = Device::Cuda(card.dev.clone());
        let target = Duration::from_secs_f64(o.seconds);
        let fail = Fail::default();
        let tensor = |e: crate::tensor::Error| format!("{e:?}");
        let resident = card.dev.mmq_device_info().map_or(1, |i| i.resident_warps());
        let mut measured = Vec::new();
        let ctx = o.context;
        for &batch in &o.block {
            // The paged cache: every sequence holds `ctx` keys in its own pages.
            let bs = o.block_size;
            let pages = ctx.div_ceil(bs);
            let feat = kv_heads * hd;
            let kp = Tensor::randn(0f32, 0.5, (batch * pages * bs, feat), &device)
                .and_then(|t| t.to_dtype(DType::F16))
                .map_err(tensor)?;
            let vp = kp.clone();
            let table: Vec<i32> = (0..(batch * pages) as i32).collect();
            let table = Tensor::from_vec(table, (batch, pages), &Device::Cpu)
                .and_then(|t| t.to_device(&device))
                .map_err(tensor)?;
            let lens = Tensor::from_vec(vec![ctx as i32; batch], batch, &Device::Cpu)
                .and_then(|t| t.to_device(&device))
                .map_err(tensor)?;
            let q = Tensor::randn(0f32, 0.5, (batch, heads, hd), &device)
                .and_then(|t| t.to_dtype(DType::F16))
                .map_err(tensor)?;
            let scale = 1.0 / (hd as f32).sqrt();
            // The split count loken takes, as the kernel launches it: one GQA block of up to 4
            // heads sharing a KV head, of `PGQ_WARPS` warps, or a warp a head.
            let groups = heads / kv_heads.max(1);
            let gb = [4usize, 2, 1]
                .into_iter()
                .find(|g| groups.is_multiple_of(*g))
                .unwrap_or(1);
            let lanes = match [64, 128, 256].contains(&hd) {
                true => batch * (heads / gb) * 4,
                false => batch * heads,
            };
            let pick = crate::inference::kernel::fused::timed_paged_splits(
                &q,
                (&kp, &vp),
                (batch, heads, kv_heads, hd),
                (bs, pages),
            )
            .unwrap_or_else(|| {
                crate::inference::kernel::fused::paged_splits(resident, lanes, hd, pages * bs)
            });
            let mut sweep = vec![];
            let mut s = 1usize;
            while s <= pages.max(1) && s <= (4 * pick.next_power_of_two()).max(2 * ctx.isqrt()) {
                sweep.push(s);
                s *= 2;
            }
            if !sweep.contains(&pick) {
                sweep.push(pick);
            }
            let mut settings = Vec::new();
            for &n in &sweep {
                let samples = run_for(target, || {
                    let t = std::time::Instant::now();
                    fail.ok(crate::inference::kernel::fused::paged_flash_decode_split(
                        &q,
                        &kp,
                        &vp,
                        &table,
                        &lens,
                        scale,
                        (batch, heads, kv_heads, hd),
                        (bs, pages),
                        Some(n),
                    )
                    .map(drop));
                    fail.ok(device.synchronize());
                    t.elapsed().as_secs_f64() * 1e6
                });
                let variant = format!("paged decode b={batch} ctx={ctx} splits={n}");
                fail.check(&variant)?;
                settings.push(setting(n.to_string(), &samples));
                measured.push(Measured {
                    variant,
                    bytes: None,
                    samples_us: samples,
                    note: (n == pick).then(|| "loken's pick".to_string()),
                });
            }
            print!(
                "{}",
                sweep_line(
                    &format!("paged decode {batch} rows x {heads} heads, {ctx} keys"),
                    &settings,
                    &pick.to_string()
                )
            );
            // The split-K decode over a contiguous cache `[batch, kv_heads, ctx, hd]`.
            let k = Tensor::randn(0f32, 0.5, (batch, kv_heads, ctx, hd), &device)
                .and_then(|t| t.to_dtype(DType::F16))
                .map_err(tensor)?;
            let q1 = q.reshape((batch, heads, 1, hd)).map_err(tensor)?;
            let shape = (batch, heads, kv_heads, ctx, hd);
            let pick = crate::inference::kernel::fused::timed_decode_splits(
                &q1,
                (None, None),
                shape,
                |n| {
                    crate::inference::kernel::fused::flash_decode_split(
                        &q1,
                        &k,
                        &k,
                        (None, None),
                        scale,
                        shape,
                        Some(n),
                    )
                    .map(drop)
                },
            )
            .unwrap_or_else(|| {
                crate::inference::kernel::fused::decode_splits(resident, batch * heads, ctx)
            });
            let mut sweep = vec![];
            let mut s = 1usize;
            while s <= ctx && s <= 4 * pick {
                sweep.push(s);
                s *= 2;
            }
            let mut settings = Vec::new();
            for &n in &sweep {
                let samples = run_for(target, || {
                    let t = std::time::Instant::now();
                    fail.ok(crate::inference::kernel::fused::flash_decode_split(
                        &q1,
                        &k,
                        &k,
                        (None, None),
                        scale,
                        (batch, heads, kv_heads, ctx, hd),
                        Some(n),
                    )
                    .map(drop));
                    fail.ok(device.synchronize());
                    t.elapsed().as_secs_f64() * 1e6
                });
                let variant = format!("split-K decode b={batch} ctx={ctx} splits={n}");
                fail.check(&variant)?;
                settings.push(setting(n.to_string(), &samples));
                measured.push(Measured {
                    variant,
                    bytes: None,
                    samples_us: samples,
                    note: (n == pick).then(|| "loken's pick".to_string()),
                });
            }
            print!(
                "{}",
                sweep_line(
                    &format!("split-K decode {batch} rows x {heads} heads, {ctx} keys"),
                    &settings,
                    &pick.to_string()
                )
            );
        }
        // The flash prefill of one sequence: a chunk of `--rows` queries over `ctx` keys.
        let seq_q = o.rows.min(ctx);
        let qf = Tensor::randn(0f32, 0.5, (1, heads, seq_q, hd), &device)
            .and_then(|t| t.to_dtype(DType::F16))
            .map_err(tensor)?;
        let kf = Tensor::randn(0f32, 0.5, (1, kv_heads, ctx, hd), &device)
            .and_then(|t| t.to_dtype(DType::F16))
            .map_err(tensor)?;
        let scale = 1.0 / (hd as f32).sqrt();
        let pick = crate::inference::kernel::fused::timed_prefill_splits(
            &qf,
            &kf,
            &kf,
            (heads, kv_heads),
            scale,
            0,
        )
        .unwrap_or_else(|| {
            crate::inference::kernel::fused::pick_prefill_nsplit(&qf, heads, seq_q, ctx)
        });
        let mut settings = Vec::new();
        let mut n = 1usize;
        while n <= (4 * pick).max(2 * (ctx / 16).isqrt()) && n * 16 <= ctx {
            let samples = run_for(target, || {
                let t = std::time::Instant::now();
                fail.ok(crate::inference::kernel::fused::flash_prefill_f16_split(
                    &qf,
                    &kf,
                    &kf,
                    (heads, kv_heads),
                    scale,
                    0,
                    Some(n),
                )
                .map(drop));
                fail.ok(device.synchronize());
                t.elapsed().as_secs_f64() * 1e6
            });
            let variant = format!("flash prefill {seq_q}x{ctx} splits={n}");
            fail.check(&variant)?;
            settings.push(setting(n.to_string(), &samples));
            measured.push(Measured {
                variant,
                bytes: None,
                samples_us: samples,
                note: (n == pick).then(|| "loken's pick".to_string()),
            });
            n *= 2;
        }
        if !settings.iter().any(|s| s.label == pick.to_string()) {
            let samples = run_for(target, || {
                let t = std::time::Instant::now();
                fail.ok(crate::inference::kernel::fused::flash_prefill_f16_split(
                    &qf,
                    &kf,
                    &kf,
                    (heads, kv_heads),
                    scale,
                    0,
                    Some(pick),
                )
                .map(drop));
                fail.ok(device.synchronize());
                t.elapsed().as_secs_f64() * 1e6
            });
            fail.check("flash prefill pick")?;
            settings.push(setting(pick.to_string(), &samples));
        }
        print!(
            "{}",
            sweep_line(
                &format!("flash prefill {seq_q} queries x {heads} heads, {ctx} keys"),
                &settings,
                &pick.to_string()
            )
        );
        Ok(measured)
    }

    pub fn norm(cx: &Context) -> Result<Vec<Measured>, String> {
        let card = cx.card.ok_or("norm-pick needs a card")?;
        let o = cx.options;
        let cols = cx.shapes.hidden;
        let target = Duration::from_secs_f64(o.seconds);
        let fail = Fail::default();
        let dev = &card.dev;
        let pick = crate::tensor::cuda::wide_norm_rows(dev, cols);
        if pick == 0 {
            println!("rows of {cols}: the wide kernel takes none on this card");
            return Ok(Vec::new());
        }
        let stream = dev.stream().clone();
        let most = 4 * pick;
        let x = stream
            .alloc_zeros::<f32>(most * cols)
            .map_err(|e| format!("{e:?}"))?;
        let w = stream
            .alloc_zeros::<f32>(cols)
            .map_err(|e| format!("{e:?}"))?;
        let y = stream
            .alloc_zeros::<f32>(most * cols)
            .map_err(|e| format!("{e:?}"))?;
        let mut measured = Vec::new();
        let mut rows_list: Vec<usize> = std::iter::successors(Some(1usize), |r| Some(r * 2))
            .take_while(|r| *r <= most)
            .flat_map(|r| [r, r + r / 2])
            .chain([pick, pick + 1])
            .filter(|r| (1..=most).contains(r))
            .collect();
        rows_list.sort_unstable();
        rows_list.dedup();
        for rows in rows_list {
            let mut settings = Vec::new();
            for (wide, label) in [(true, "wide"), (false, "narrow")] {
                let name = if wide {
                    "fused_rmsnorm_wide_f32"
                } else {
                    "fused_rmsnorm_f32"
                };
                let func = dev.fused_fn(name).map_err(|e| format!("{e:?}"))?;
                let cfg = crate::tensor::cuda::row_norm_cfg(dev, rows, cols, wide);
                fail.ok(crate::tensor::cuda::allow_dynamic_shared(
                    dev,
                    &func,
                    cfg.shared_mem_bytes,
                    crate::tensor::cuda::WIDE_NORM_STATIC_SMEM,
                ));
                let (eps, cols_i) = (1e-6f32, cols as i32);
                let samples = run_for(target, || {
                    use crate::tensor::gpu_runtime::driver::PushKernelArg;
                    let t = std::time::Instant::now();
                    let mut b = stream.launch_builder(&func);
                    b.arg(&x).arg(&w).arg(&y).arg(&eps).arg(&cols_i);
                    fail.ok(unsafe { b.launch(cfg) }.map(drop));
                    fail.ok(dev.synchronize());
                    t.elapsed().as_secs_f64() * 1e6
                });
                let variant = format!("rmsnorm {rows}x{cols} {label}");
                fail.check(&variant)?;
                settings.push(setting(label.to_string(), &samples));
                measured.push(Measured {
                    variant,
                    bytes: Some((2 * rows * cols * 4) as u64),
                    samples_us: samples,
                    note: None,
                });
            }
            let picked = match crate::tensor::cuda::wide_row_block(dev, rows, cols) {
                true => "wide",
                false => "narrow",
            };
            print!(
                "{}",
                sweep_line(&format!("rmsnorm {rows}x{cols}"), &settings, picked)
            );
        }
        Ok(measured)
    }

    pub fn moe_warps(cx: &Context) -> Result<Vec<Measured>, String> {
        let card = cx.card.ok_or("moe-warps-pick needs a card")?;
        let o = cx.options;
        let device = Device::Cuda(card.dev.clone());
        let hidden = cx.shapes.hidden;
        let inter = o.expert_inter();
        let (pairs, experts) = (o.pairs, o.experts);
        let dtype = format_of(o.formats.first().map_or("q4_k", |s| s.as_str()))?;
        let target = Duration::from_secs_f64(o.seconds);
        let fail = Fail::default();
        let stack = |rows: usize, cols: usize, seed: u32| -> Result<_, String> {
            let host = QHostTensor::from_bytes(
                &blocks(dtype, experts * rows * cols / dtype.block_size(), seed),
                dtype,
                vec![experts, rows, cols],
            )
            .map_err(|e| format!("{e:?}"))?;
            crate::tensor::quantized::QTensor::from_native(Arc::new(host), &device)
                .map_err(|e| format!("{e:?}"))
        };
        let (gate, up, down) = (
            stack(inter, hidden, 1)?,
            stack(inter, hidden, 2)?,
            stack(hidden, inter, 3)?,
        );
        let mut measured = Vec::new();
        for &rows in &o.block {
            let n = rows * pairs;
            let mut state = 0x2545_F491u32 ^ rows as u32;
            let mut chosen: Vec<u32> = Vec::with_capacity(n);
            for _ in 0..rows {
                let mut row: Vec<u32> = Vec::new();
                while row.len() < pairs {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let e = (state >> 8) % experts as u32;
                    if !row.contains(&e) {
                        row.push(e);
                    }
                }
                chosen.extend(row);
            }
            let on = |v: Vec<u32>| {
                Tensor::from_vec(v, n, &Device::Cpu)
                    .and_then(|t| t.to_device(&device))
                    .map_err(|e| format!("{e:?}"))
            };
            let ids = on(chosen)?;
            let order = on((0..n as u32).collect())?;
            let wts = Tensor::from_vec(vec![1.0 / pairs as f32; n], n, &Device::Cpu)
                .and_then(|t| t.to_device(&device))
                .map_err(|e| format!("{e:?}"))?;
            // MEMORY: bounded by the microbench's shape: `rows` of `hidden`.
            let x = Tensor::zeros_on((rows, hidden), DType::F32, &device)
                .map_err(|e| format!("{e:?}"))?;
            // The counts loken's timing picks for the 2 launches at this shape.
            crate::inference::moe_cuda::sweep_mat_vec_warps(0);
            let h0 = crate::inference::moe_cuda::moe_gemm_gguf_gate_up_silu_mul(
                &x, &gate, &up, &order, &ids, pairs,
            )
            .map_err(|e| format!("{e:?}"))?;
            let pick_gu = crate::inference::moe_cuda::last_mat_vec_warps().max(0) as usize;
            crate::inference::moe_cuda::moe_gemm_gguf_down_reduce(
                &h0, &down, &order, &ids, &wts, pairs, rows, None, None, None,
            )
            .map_err(|e| format!("{e:?}"))?;
            let pick_dn = crate::inference::moe_cuda::last_mat_vec_warps().max(0) as usize;
            let mut gu_settings = Vec::new();
            let mut dn_settings = Vec::new();
            let mut warps = 1usize;
            let info = card.dev.mmq_device_info().map_err(|e| format!("{e:?}"))?;
            while warps * info.warp_size.max(1) as usize <= info.max_threads_per_block as usize {
                crate::inference::moe_cuda::sweep_mat_vec_warps(warps as i32);
                let gate_up = || {
                    crate::inference::moe_cuda::moe_gemm_gguf_gate_up_silu_mul(
                        &x, &gate, &up, &order, &ids, pairs,
                    )
                };
                let h = gate_up().map_err(|e| format!("{e:?}"))?;
                let gu = run_for(target, || {
                    let t = std::time::Instant::now();
                    fail.ok(gate_up().map(drop));
                    fail.ok(device.synchronize());
                    t.elapsed().as_secs_f64() * 1e6
                });
                let dn = run_for(target, || {
                    let t = std::time::Instant::now();
                    fail.ok(crate::inference::moe_cuda::moe_gemm_gguf_down_reduce(
                        &h, &down, &order, &ids, &wts, pairs, rows, None, None, None,
                    )
                    .map(drop));
                    fail.ok(device.synchronize());
                    t.elapsed().as_secs_f64() * 1e6
                });
                let tag = format!("{dtype:?} {experts} experts {hidden}/{inter}, {rows} x {pairs}");
                fail.check(&tag)?;
                gu_settings.push(setting(warps.to_string(), &gu));
                dn_settings.push(setting(warps.to_string(), &dn));
                for (what, samples, pick) in [("gate and up", gu, pick_gu), ("down", dn, pick_dn)] {
                    measured.push(Measured {
                        variant: format!("{tag} {what} warps={warps}"),
                        bytes: None,
                        samples_us: samples,
                        note: (warps == pick).then(|| "loken's pick".to_string()),
                    });
                }
                warps *= 2;
            }
            crate::inference::moe_cuda::sweep_mat_vec_warps(0);
            let tag = format!("{dtype:?} {hidden}/{inter}, {rows} x {pairs} pairs");
            print!(
                "{}{}",
                sweep_line(
                    &format!("{tag} gate and up"),
                    &gu_settings,
                    &pick_gu.to_string()
                ),
                sweep_line(&format!("{tag} down"), &dn_settings, &pick_dn.to_string())
            );
        }
        Ok(measured)
    }
}

#[cfg(feature = "gpu")]
pub use device::{matvec, moe_warps, norm, splits};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_names_the_fastest_and_the_pick() {
        let s = |label: &str, median_us: f64| Setting {
            label: label.into(),
            median_us,
            spread: 1.1,
        };
        let line = sweep_line("x", &[s("1", 20.0), s("2", 10.0), s("4", 11.0)], "4");
        assert!(line.contains("fastest 2"));
        assert!(line.contains("pick 4"));
        assert!(line.contains("pick/fastest 1.100"));
        assert!(sweep_line("x", &[s("1", 1.0)], "8").contains("not swept"));
    }
}
