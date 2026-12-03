//! Split out of the parent module; see its header for what this file is part of.
//!
//! `use super::*` keeps the names its items referred to before the split in reach.

use super::*;

/// cfg-parity twin of `moe_cuda_cpu::clear_expert_cache` - the CUDA module
/// keeps no per-expert CPU QMatMul cache, so there is nothing to drop.
pub fn clear_expert_cache() {}

/// Whether the fused routing kernel serves `n_experts`: whole warps of 32, at most 512.
pub fn topk_softmax_serves(n_experts: usize) -> bool {
    n_experts != 0 && n_experts.is_multiple_of(32) && n_experts <= 512
}

/// Top-k softmax over expert logits -> (weights, expert ids).
pub fn topk_softmax(
    logits: &Tensor,
    n_expert_used: usize,
    with_norm: bool,
) -> Result<(Tensor, Tensor)> {
    let dims = logits.dims();
    if dims.len() != 2 {
        crate::tensor::bail!("topk_softmax requires a 2D logits tensor, got {:?}", dims);
    }
    let n_rows = dims[0];
    let n_experts = dims[1];
    if !topk_softmax_serves(n_experts) {
        crate::tensor::bail!(
            "topk_softmax serves expert counts that are whole warps (a multiple of 32, up to 512); got {}",
            n_experts
        );
    }
    if n_expert_used == 0 || n_expert_used > n_experts {
        crate::tensor::bail!(
            "topk_softmax: n_expert_used={} out of range (n_experts={})",
            n_expert_used,
            n_experts
        );
    }
    if logits.dtype() != DType::F32 {
        crate::tensor::bail!(
            "topk_softmax: expected f32 logits, got {:?}",
            logits.dtype()
        );
    }
    let dev = logits.device().as_cuda_device()?;
    let logits = logits.contiguous()?;
    let (logits_storage, _) = logits.storage_and_layout();
    let logits_slice = match &*logits_storage {
        StorageView::Cuda(c) => c.as_cuda_slice::<f32>()?,
        _ => crate::tensor::bail!("topk_softmax: logits must be a cuda tensor"),
    };

    let weights = unsafe { dev.alloc::<f32>(n_rows * n_expert_used) }?;
    let ids = unsafe { dev.alloc::<u32>(n_rows * n_expert_used) }?;
    let stream = dev.cuda_stream().cu_stream() as i64;

    unsafe {
        loken_topk_softmax(
            logits_slice.device_ptr(logits_slice.stream()).0 as *const f32,
            weights.device_ptr(weights.stream()).0 as *mut f32,
            ids.device_ptr(ids.stream()).0 as *mut u32,
            n_rows as i32,
            n_experts as i32,
            n_expert_used as i32,
            if with_norm { 1 } else { 0 },
            stream,
        );
    }

    let weights_storage = CudaStorage::wrap_cuda_slice(weights, dev.clone());
    let weights = tensor_from_cuda_storage(weights_storage, (n_rows, n_expert_used))?;
    let ids_storage = CudaStorage::wrap_cuda_slice(ids, dev.clone());
    let ids = tensor_from_cuda_storage(ids_storage, (n_rows, n_expert_used))?;
    Ok((weights, ids))
}

/// [`batched_argmax`] writing the ids into `out`, `[n_rows]` U32 on the card: nothing returns
/// to the host, so a recorded step can take it.
/// The top of each row of `logits` `[rows, vocab]` into `ids` (u32, ties to the lowest index)
/// and the softmax mass relative to it, the sum of `exp(l - max)`, into `mass` (F32): one launch.
pub fn top_and_mass_into(logits: &Tensor, ids: &Tensor, mass: &Tensor) -> Result<()> {
    let (n_rows, vocab) = logits.dims2()?;
    if ids.dtype() != DType::U32 || ids.elem_count() != n_rows {
        crate::tensor::bail!("top_and_mass_into: the ids buffer holds {n_rows} u32 ids");
    }
    if mass.dtype() != DType::F32 || mass.elem_count() != n_rows {
        crate::tensor::bail!("top_and_mass_into: the mass buffer holds {n_rows} F32 values");
    }
    let dev = logits.device().as_cuda_device()?;
    let logits = logits.to_dtype(DType::F32)?.contiguous()?;
    let (storage, _) = logits.storage_and_layout();
    let (ids_storage, ids_layout) = ids.storage_and_layout();
    let (mass_storage, mass_layout) = mass.storage_and_layout();
    let stream = dev.cuda_stream().cu_stream() as i64;
    let (s, i, m) = match (&*storage, &*ids_storage, &*mass_storage) {
        (StorageView::Cuda(s), StorageView::Cuda(i), StorageView::Cuda(m)) => (
            s.as_cuda_slice::<f32>()?,
            i.as_cuda_slice::<u32>()?,
            m.as_cuda_slice::<f32>()?,
        ),
        _ => crate::tensor::bail!("top_and_mass_into: cuda only"),
    };
    unsafe {
        loken_top_and_mass_f32(
            s.device_ptr(s.stream()).0 as *const std::ffi::c_void,
            (i.device_ptr(i.stream()).0 as *mut u32).add(ids_layout.start_offset()),
            (m.device_ptr(m.stream()).0 as *mut f32).add(mass_layout.start_offset()),
            n_rows as i32,
            vocab as i32,
            stream,
        )
    };
    Ok(())
}

pub fn batched_argmax_into(logits: &Tensor, out: &Tensor) -> Result<()> {
    let (n_rows, vocab) = logits.dims2()?;
    if out.dtype() != DType::U32 || out.elem_count() != n_rows {
        crate::tensor::bail!("batched_argmax_into: the ids buffer holds {n_rows} u32 ids");
    }
    let dev = logits.device().as_cuda_device()?;
    let logits = logits.to_dtype(DType::F32)?.contiguous()?;
    let (storage, _) = logits.storage_and_layout();
    let (out_storage, out_layout) = out.storage_and_layout();
    let stream = dev.cuda_stream().cu_stream() as i64;
    let s = match &*storage {
        StorageView::Cuda(c) => c.as_cuda_slice::<f32>()?,
        _ => crate::tensor::bail!("batched_argmax_into: cuda only"),
    };
    let o = match &*out_storage {
        StorageView::Cuda(c) => c.as_cuda_slice::<u32>()?,
        _ => crate::tensor::bail!("batched_argmax_into: cuda only"),
    };
    let out_ptr =
        unsafe { (o.device_ptr(o.stream()).0 as *mut u32).add(out_layout.start_offset()) };
    unsafe {
        loken_batched_argmax_f32(
            s.device_ptr(s.stream()).0 as *const std::ffi::c_void,
            out_ptr,
            n_rows as i32,
            vocab as i32,
            stream,
        )
    };
    Ok(())
}

/// Batched argmax over `[n_rows, vocab]` logits -> `n_rows` token ids in ONE custom CUDA
/// launch (not a slow per-op argmax + per-row host scan). For the continuous-batching
/// deterministic decode sampler. Ties break to the lowest index (host-argmax parity).
pub fn batched_argmax(logits: &Tensor) -> Result<Vec<u32>> {
    let (n_rows, vocab) = logits.dims2()?;
    let dev = logits.device().as_cuda_device()?;
    let logits = logits.contiguous()?;
    let (storage, _) = logits.storage_and_layout();
    let out = unsafe { dev.alloc::<u32>(n_rows) }?;
    let stream = dev.cuda_stream().cu_stream() as i64;
    let out_ptr = out.device_ptr(out.stream()).0 as *mut u32;
    match logits.dtype() {
        DType::F16 => {
            let s = match &*storage {
                StorageView::Cuda(c) => c.as_cuda_slice::<half::f16>()?,
                _ => crate::tensor::bail!("batched_argmax: cuda only"),
            };
            unsafe {
                loken_batched_argmax_f16(
                    s.device_ptr(s.stream()).0 as *const std::ffi::c_void,
                    out_ptr,
                    n_rows as i32,
                    vocab as i32,
                    stream,
                )
            };
        }
        DType::F32 => {
            let s = match &*storage {
                StorageView::Cuda(c) => c.as_cuda_slice::<f32>()?,
                _ => crate::tensor::bail!("batched_argmax: cuda only"),
            };
            unsafe {
                loken_batched_argmax_f32(
                    s.device_ptr(s.stream()).0 as *const std::ffi::c_void,
                    out_ptr,
                    n_rows as i32,
                    vocab as i32,
                    stream,
                )
            };
        }
        d => crate::tensor::bail!("batched_argmax: unsupported dtype {d:?}"),
    }
    let out_storage = CudaStorage::wrap_cuda_slice(out, dev.clone());
    let t = tensor_from_cuda_storage(out_storage, (n_rows,))?;
    // MEMORY: bounded by 1 id a row.
    t.to_vec1::<u32>()
}

/// Stable ascending sort of a 1-D u32 tensor on its card: the sorted keys, then the position
/// each came from. Equal keys keep their order. Nothing is read back to the host, so the sort
/// sits inside a captured decode.
pub fn stable_sort_u32(keys: &Tensor) -> Result<(Tensor, Tensor)> {
    if keys.dtype() != DType::U32 || keys.dims().len() != 1 {
        crate::tensor::bail!(
            "stable_sort_u32: expected a 1-D u32 tensor, got {:?} {:?}",
            keys.dtype(),
            keys.dims()
        );
    }
    let n = keys.elem_count();
    let dev = keys.device().as_cuda_device()?;
    let keys = keys.contiguous()?;
    let (storage, layout) = keys.storage_and_layout();
    let slice = match &*storage {
        StorageView::Cuda(c) => c.as_cuda_slice::<u32>()?,
        _ => crate::tensor::bail!("stable_sort_u32: keys must be a cuda tensor"),
    };
    let first = layout.start_offset() * std::mem::size_of::<u32>();
    let sorted = unsafe { dev.alloc::<u32>(n) }?;
    let order = unsafe { dev.alloc::<u32>(n) }?;
    let stream = dev.cuda_stream().cu_stream() as i64;
    unsafe {
        loken_stable_sort_u32(
            (slice.device_ptr(slice.stream()).0 + first as u64) as *const u32,
            sorted.device_ptr(sorted.stream()).0 as *mut u32,
            order.device_ptr(order.stream()).0 as *mut u32,
            n as i32,
            stream,
        );
    }
    let sorted = tensor_from_cuda_storage(CudaStorage::wrap_cuda_slice(sorted, dev.clone()), (n,))?;
    let order = tensor_from_cuda_storage(CudaStorage::wrap_cuda_slice(order, dev.clone()), (n,))?;
    Ok((sorted, order))
}

/// Batched top-k + softmax-denominator front-end for the CB sampled path. Per row returns
/// the top-`k` logits (descending) + their vocab indices + (rowmax, denom) - one custom
/// CUDA launch, transferring only [n_rows.k]+[n_rows.2] instead of the full [n_rows,vocab].
/// The host reconstructs full-vocab probs `exp((l-rowmax)/T)/denom` and finishes top-p +
/// multinomial over just k entries. WARNING: masks `logits` in place (safe on the CB decode
/// buffer, overwritten by the next graph replay). Returns (top_logits, top_idx, stats).
pub fn batched_topk_denom(
    logits: &Tensor,
    k: usize,
    temperature: f64,
    pen_rows: &[i32],
    pen_toks: &[u32],
    rp: f32,
) -> Result<(Vec<f32>, Vec<u32>, Vec<f32>)> {
    let (n_rows, vocab) = logits.dims2()?;
    let dev = logits.device().as_cuda_device()?;
    let logits = logits.contiguous()?;
    let (storage, _) = logits.storage_and_layout();
    let out_logit = unsafe { dev.alloc::<f32>(n_rows * k) }?;
    let out_idx = unsafe { dev.alloc::<u32>(n_rows * k) }?;
    let out_stats = unsafe { dev.alloc::<f32>(n_rows * 2) }?;
    let stream = dev.cuda_stream().cu_stream() as i64;
    let (lp, ip, sp) = (
        out_logit.device_ptr(out_logit.stream()).0 as *mut f32,
        out_idx.device_ptr(out_idx.stream()).0 as *mut u32,
        out_stats.device_ptr(out_stats.stream()).0 as *mut f32,
    );
    let inv_temp = (1.0 / temperature) as f32;
    // Upload the flattened (row, recent-token) pairs for the in-place repeat-penalty scatter.
    let n_pen = pen_rows.len();
    let (rp_ptr, tk_ptr, rows_dev, toks_dev) = if n_pen > 0 && rp > 1.0 {
        let rows_dev = Tensor::from_vec(pen_rows.to_vec(), (n_pen,), &crate::tensor::Device::Cpu)?
            .to_device(&logits.device())?;
        let toks_dev = Tensor::from_vec(pen_toks.to_vec(), (n_pen,), &crate::tensor::Device::Cpu)?
            .to_device(&logits.device())?;
        let (rs, _) = rows_dev.storage_and_layout();
        let (ts, _) = toks_dev.storage_and_layout();
        let rptr = match &*rs {
            StorageView::Cuda(c) => {
                let sl = c.as_cuda_slice::<i32>()?;
                sl.device_ptr(sl.stream()).0 as *const i32
            }
            _ => std::ptr::null(),
        };
        let tptr = match &*ts {
            StorageView::Cuda(c) => {
                let sl = c.as_cuda_slice::<u32>()?;
                sl.device_ptr(sl.stream()).0 as *const u32
            }
            _ => std::ptr::null(),
        };
        (rptr, tptr, Some(rows_dev), Some(toks_dev))
    } else {
        (std::ptr::null(), std::ptr::null(), None, None)
    };
    let _keep = (rows_dev, toks_dev);
    match logits.dtype() {
        DType::F16 => {
            let s = match &*storage {
                StorageView::Cuda(c) => c.as_cuda_slice::<half::f16>()?,
                _ => crate::tensor::bail!("cuda only"),
            };
            let lg = s.device_ptr(s.stream()).0 as *mut std::ffi::c_void;
            if !rp_ptr.is_null() {
                unsafe {
                    loken_repeat_penalty_f16(
                        lg,
                        rp_ptr,
                        tk_ptr,
                        rp,
                        n_pen as i32,
                        vocab as i32,
                        stream,
                    )
                };
            }
            unsafe {
                loken_batched_topk_denom_f16(
                    lg,
                    lp,
                    ip,
                    sp,
                    n_rows as i32,
                    vocab as i32,
                    k as i32,
                    inv_temp,
                    stream,
                )
            };
        }
        DType::F32 => {
            let s = match &*storage {
                StorageView::Cuda(c) => c.as_cuda_slice::<f32>()?,
                _ => crate::tensor::bail!("cuda only"),
            };
            let lg = s.device_ptr(s.stream()).0 as *mut std::ffi::c_void;
            if !rp_ptr.is_null() {
                unsafe {
                    loken_repeat_penalty_f32(
                        lg,
                        rp_ptr,
                        tk_ptr,
                        rp,
                        n_pen as i32,
                        vocab as i32,
                        stream,
                    )
                };
            }
            unsafe {
                loken_batched_topk_denom_f32(
                    lg,
                    lp,
                    ip,
                    sp,
                    n_rows as i32,
                    vocab as i32,
                    k as i32,
                    inv_temp,
                    stream,
                )
            };
        }
        d => crate::tensor::bail!("batched_topk_denom: unsupported dtype {d:?}"),
    }
    // MEMORY: bounded by `k` picks a row and 2 values a row.
    let tl = tensor_from_cuda_storage(
        CudaStorage::wrap_cuda_slice(out_logit, dev.clone()),
        (n_rows * k,),
    )?
    .to_vec1::<f32>()?;
    // MEMORY: bounded by `k` picks a row.
    let ti = tensor_from_cuda_storage(
        CudaStorage::wrap_cuda_slice(out_idx, dev.clone()),
        (n_rows * k,),
    )?
    .to_vec1::<u32>()?;
    // MEMORY: bounded by 2 values a row.
    let ts = tensor_from_cuda_storage(
        CudaStorage::wrap_cuda_slice(out_stats, dev.clone()),
        (n_rows * 2,),
    )?
    .to_vec1::<f32>()?;
    Ok((tl, ti, ts))
}

#[cfg(test)]
mod stable_sort_tests {
    use super::*;

    /// The card sort against a stable host sort, over a whole tensor and over a view that
    /// starts inside its storage.
    #[test]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
    fn the_card_sort_matches_a_stable_host_sort() {
        let Ok(dev) = crate::tensor::Device::new_cuda(0) else {
            eprintln!("skipping: no usable CUDA device");
            return;
        };
        let skip = 5;
        let all: Vec<u32> = (0..300u32).map(|i| (i * 7919) % 17).collect();
        let whole = Tensor::from_vec(all.clone(), (all.len(),), &dev).unwrap();
        let view = whole.narrow(0, skip, all.len() - skip).unwrap();
        for (keys, t) in [(&all[..], &whole), (&all[skip..], &view)] {
            let (sorted, order) = stable_sort_u32(t).unwrap();
            let mut idx: Vec<u32> = (0..keys.len() as u32).collect();
            idx.sort_by_key(|&i| keys[i as usize]);
            let want: Vec<u32> = idx.iter().map(|&i| keys[i as usize]).collect();
            assert_eq!(sorted.to_vec1::<u32>().unwrap(), want);
            assert_eq!(order.to_vec1::<u32>().unwrap(), idx);
        }
    }
}

#[cfg(test)]
mod topk_softmax_tests {
    use super::*;

    /// The fused routing kernel against a host softmax and selection, at expert counts that are
    /// not powers of two.
    #[test]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
    fn the_fused_router_matches_a_host_softmax_at_every_served_width() {
        let Ok(dev) = crate::tensor::Device::new_cuda(0) else {
            eprintln!("skipping: no usable CUDA device");
            return;
        };
        for n_experts in (1..=16).map(|w| w * 32) {
            for with_norm in [true, false] {
                let rows = 3;
                let k = 10;
                let logits: Vec<f32> = (0..rows * n_experts)
                    .map(|i| (((i as u64 * 2654435761) >> 7) % 1000) as f32 / 90.0 - 5.0)
                    .collect();
                let t = Tensor::from_vec(logits.clone(), (rows, n_experts), &dev).unwrap();
                let (w, ids) = topk_softmax(&t, k, with_norm).unwrap();
                let (w, ids) = (w.to_vec2::<f32>().unwrap(), ids.to_vec2::<u32>().unwrap());
                for r in 0..rows {
                    let row = &logits[r * n_experts..(r + 1) * n_experts];
                    let max = row.iter().cloned().fold(f32::MIN, f32::max);
                    let exp: Vec<f32> = row.iter().map(|v| (v - max).exp()).collect();
                    let sum: f32 = exp.iter().sum();
                    let mut order: Vec<usize> = (0..n_experts).collect();
                    order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
                    let chosen = &order[..k];
                    let kept: f32 = chosen.iter().map(|&e| exp[e] / sum).sum();
                    let mut got: Vec<(u32, f32)> =
                        ids[r].iter().cloned().zip(w[r].iter().cloned()).collect();
                    got.sort_by_key(|g| g.0);
                    let mut want: Vec<(u32, f32)> = chosen
                        .iter()
                        .map(|&e| (e as u32, exp[e] / sum / if with_norm { kept } else { 1.0 }))
                        .collect();
                    want.sort_by_key(|g| g.0);
                    for (g, h) in got.iter().zip(&want) {
                        assert_eq!(
                            g.0, h.0,
                            "{n_experts} experts, row {r}: the chosen experts differ"
                        );
                        assert!(
                            (g.1 - h.1).abs() < 1e-5,
                            "{n_experts} experts, row {r}: {} against {}",
                            g.1,
                            h.1
                        );
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod top_and_mass_tests {
    use super::*;
    use crate::tensor::Device;

    /// The top and the softmax mass of each row match a host sum, the lowest index winning a tie.
    #[test]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs an idle CUDA card")]
    fn the_top_and_mass_of_each_row_match_the_host() {
        let dev = Device::new_cuda(0).expect("a card for the card test");
        let (rows, vocab) = (3, 66_055);
        let mut v: Vec<f32> = (0..rows * vocab)
            .map(|i| {
                ((i as u32).wrapping_mul(2_654_435_761) >> 8) as f32 / (1u32 << 24) as f32 * 8.0
            })
            .collect();
        v[vocab + 17] = 20.0;
        v[vocab + 40_000] = 20.0;
        let logits = Tensor::from_vec(v.clone(), (rows, vocab), &dev).unwrap();
        let ids = Tensor::zeros_on((rows,), DType::U32, &dev).unwrap();
        let mass = Tensor::zeros_on((rows,), DType::F32, &dev).unwrap();
        top_and_mass_into(&logits, &ids, &mass).unwrap();
        let ids: Vec<u32> = ids.to_vec1().unwrap();
        let mass: Vec<f32> = mass.to_vec1().unwrap();
        for r in 0..rows {
            let row = &v[r * vocab..(r + 1) * vocab];
            let (mut top, mut at) = (f32::NEG_INFINITY, 0);
            for (i, &x) in row.iter().enumerate() {
                if x > top {
                    (top, at) = (x, i);
                }
            }
            let want: f64 = row.iter().map(|&x| f64::from(x - top).exp()).sum();
            assert_eq!(ids[r] as usize, at, "row {r}");
            assert!(
                (f64::from(mass[r]) - want).abs() < want * 1e-4,
                "row {r}: {} against {want}",
                mass[r]
            );
        }
        assert_eq!(ids[1], 17);
    }
}
