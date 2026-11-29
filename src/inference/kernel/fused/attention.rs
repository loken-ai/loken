//! Split out of the parent module; see its header for what this file is part of.
//!
//! `use super::*` keeps the names its items referred to before the split in reach.

use super::*;

/// Capture-safe PAGED flash-decode: Q `[b,n_head,hd]` attends over a flat paged KV
/// store `kp/vp` `[num_slots, feat]` (feat=n_kv*hd) using per-seq `block_table`
/// `[b,max_blocks]` + `seq_lens` `[b]` (both i32, read on-device -> graph-safe).
/// Returns `[b,n_head,hd]` f16. The paged gather + attention are fused (no
/// index_select, which would bake its index at capture).
pub fn paged_flash_decode(
    q: &Tensor,
    kp: &Tensor,
    vp: &Tensor,
    block_table: &Tensor,
    seq_lens: &Tensor,
    scale: f32,
    batch: usize,
    n_head: usize,
    n_kv: usize,
    head_dim: usize,
    block_size: usize,
    max_blocks: usize,
) -> Result<Option<Tensor>> {
    paged_flash_decode_split(
        q,
        kp,
        vp,
        block_table,
        seq_lens,
        scale,
        (batch, n_head, n_kv, head_dim),
        (block_size, max_blocks),
        None,
    )
}

/// [`paged_flash_decode`] with the KV cut in `nsplit` splits when given, in the splits the card
/// takes otherwise: the microbench sweeps the count around the card's.
#[allow(clippy::too_many_arguments)]
pub fn paged_flash_decode_split(
    q: &Tensor,
    kp: &Tensor,
    vp: &Tensor,
    block_table: &Tensor,
    seq_lens: &Tensor,
    scale: f32,
    (batch, n_head, n_kv, head_dim): (usize, usize, usize, usize),
    (block_size, max_blocks): (usize, usize),
    nsplit: Option<usize>,
) -> Result<Option<Tensor>> {
    let forced = nsplit;
    use crate::tensor::cuda_ext::DevicePtr;
    use crate::tensor::StorageView::Cuda as C;
    use core::ffi::c_void;
    if !q.device().is_cuda()
        || !head_dim.is_multiple_of(32)
        || !(32..=256).contains(&head_dim)
        || q.dtype() != DType::F16
        || kp.dtype() != DType::F16
    {
        return Ok(None);
    }
    let feat = n_kv * head_dim;
    let q = q.contiguous()?;
    let out = unsafe { Tensor::empty((batch, n_head, head_dim), DType::F16, &q.device())? };
    let dev = q.device().as_cuda_device()?;
    let stream = dev.cuda_stream().cu_stream() as i64;
    // KV-split: each (head, batch) KV scan is cut across `nsplit` z-blocks, so a decode of
    // few rows fills the card instead of running a warp a head over the whole sequence.
    // `nsplit` depends on the grid and the block table's width alone, constant per graph.
    // Each split reads its KV range from the on-device `seq_lens`, so it stays correct as the
    // sequence grows across replays.
    // A grid that fills the card's resident warps keeps `nsplit` 1: the plain kernel.
    // The query heads one block of the GQA kernel serves, sharing their KV head; `None` for a
    // shape only the one-warp-per-head kernels take.
    let gqa_heads = paged_gqa_heads(n_head, n_kv, head_dim, feat, q.layout().start_offset());
    let lanes = match gqa_heads {
        Some(gb) => batch * (n_head / gb) * PAGED_GQA_WARPS,
        None => batch * n_head,
    }
    .max(1);
    let resident = card_resident_warps(&q).unwrap_or(lanes);
    let capacity = max_blocks * block_size;
    let nsplit = forced
        .or_else(|| {
            timed_paged_splits(
                &q,
                (kp, vp),
                (batch, n_head, n_kv, head_dim),
                (block_size, max_blocks),
            )
        })
        .unwrap_or_else(|| paged_splits(resident, lanes, head_dim, capacity));
    let parts = if nsplit > 1 {
        let n = batch * n_head * nsplit;
        let pm = unsafe { Tensor::empty((n,), DType::F32, &q.device())? };
        let pl = unsafe { Tensor::empty((n,), DType::F32, &q.device())? };
        let pa = unsafe { Tensor::empty((n * head_dim,), DType::F32, &q.device())? };
        Some((pm, pl, pa))
    } else {
        None
    };
    let (qs, ql) = q.storage_and_layout();
    let (ks, _) = kp.storage_and_layout();
    let (vs, _) = vp.storage_and_layout();
    let (bts, btl) = block_table.storage_and_layout();
    let (sls, sll) = seq_lens.storage_and_layout();
    let (os, _) = out.storage_and_layout();
    if let (C(qc), C(kc), C(vc), C(btc), C(slc), C(oc)) = (&*qs, &*ks, &*vs, &*bts, &*sls, &*os) {
        let qsl = qc.as_cuda_slice::<half::f16>()?;
        let ksl = kc.as_cuda_slice::<half::f16>()?;
        let vsl = vc.as_cuda_slice::<half::f16>()?;
        let btsl = btc.as_cuda_slice::<i32>()?;
        let slsl = slc.as_cuda_slice::<i32>()?;
        let osl = oc.as_cuda_slice::<half::f16>()?;
        let qp = (qsl.device_ptr(qsl.stream()).0 + (ql.start_offset() * 2) as u64) as *const c_void;
        let kpp = ksl.device_ptr(ksl.stream()).0 as *const c_void;
        let vpp = vsl.device_ptr(vsl.stream()).0 as *const c_void;
        let btp =
            (btsl.device_ptr(btsl.stream()).0 + (btl.start_offset() * 4) as u64) as *const i32;
        let slp =
            (slsl.device_ptr(slsl.stream()).0 + (sll.start_offset() * 4) as u64) as *const i32;
        let op = osl.device_ptr(osl.stream()).0 as *mut c_void;
        if let Some(gb) = gqa_heads {
            let (mut pmp, mut plp, mut pap) = (
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            );
            if let Some((pm, pl, pa)) = parts.as_ref() {
                let (pms, _) = pm.storage_and_layout();
                let (pls, _) = pl.storage_and_layout();
                let (pas, _) = pa.storage_and_layout();
                let (C(pmc), C(plc), C(pac)) = (&*pms, &*pls, &*pas) else {
                    return Ok(None);
                };
                let pmsl = pmc.as_cuda_slice::<f32>()?;
                let plsl = plc.as_cuda_slice::<f32>()?;
                let pasl = pac.as_cuda_slice::<f32>()?;
                pmp = pmsl.device_ptr(pmsl.stream()).0 as *mut f32;
                plp = plsl.device_ptr(plsl.stream()).0 as *mut f32;
                pap = pasl.device_ptr(pasl.stream()).0 as *mut f32;
            }
            unsafe {
                loken_paged_flash_decode_gqa_f16(
                    qp,
                    kpp,
                    vpp,
                    btp,
                    slp,
                    op,
                    pmp,
                    plp,
                    pap,
                    batch as i32,
                    n_head as i32,
                    n_kv as i32,
                    nsplit as i32,
                    gb as i32,
                    head_dim as i32,
                    scale,
                    block_size as i32,
                    max_blocks as i32,
                    feat as i32,
                    stream,
                );
            }
            return Ok(Some(out));
        }
        if let Some((pm, pl, pa)) = parts.as_ref() {
            let (pms, _) = pm.storage_and_layout();
            let (pls, _) = pl.storage_and_layout();
            let (pas, _) = pa.storage_and_layout();
            if let (C(pmc), C(plc), C(pac)) = (&*pms, &*pls, &*pas) {
                let pmsl = pmc.as_cuda_slice::<f32>()?;
                let plsl = plc.as_cuda_slice::<f32>()?;
                let pasl = pac.as_cuda_slice::<f32>()?;
                let pmp = pmsl.device_ptr(pmsl.stream()).0 as *mut f32;
                let plp = plsl.device_ptr(plsl.stream()).0 as *mut f32;
                let pap = pasl.device_ptr(pasl.stream()).0 as *mut f32;
                unsafe {
                    loken_paged_flash_decode_split_f16(
                        qp,
                        kpp,
                        vpp,
                        btp,
                        slp,
                        op,
                        pmp,
                        plp,
                        pap,
                        batch as i32,
                        n_head as i32,
                        n_kv as i32,
                        nsplit as i32,
                        head_dim as i32,
                        scale,
                        block_size as i32,
                        max_blocks as i32,
                        feat as i32,
                        stream,
                    );
                }
                return Ok(Some(out));
            }
        }
        unsafe {
            loken_paged_flash_decode_f16(
                qp,
                kpp,
                vpp,
                btp,
                slp,
                op,
                batch as i32,
                n_head as i32,
                n_kv as i32,
                head_dim as i32,
                scale,
                block_size as i32,
                max_blocks as i32,
                feat as i32,
                stream,
            );
        }
        return Ok(Some(out));
    }
    Ok(None)
}

/// Warps the card of `t` holds resident at once, or `None` off a card.
pub(crate) fn card_resident_warps(t: &Tensor) -> Option<usize> {
    let dev = t.device().as_cuda_device().ok()?;
    dev.0.mmq_device_info().ok().map(|i| i.resident_warps())
}

/// The splits of a decode attention over `kv_len` keys whose grid runs `warps` warps for each
/// split: a power of two, so the scratch takes few sizes as the cache grows.
/// Enough splits that the grid fills the card's `resident` warps.
/// No more than the square root of `kv_len`.
/// A split scans its keys one after another and the combine reads the splits one after another,
/// so the 2 serial runs are equal there and their sum is shortest.
/// 1 when no split pays: the plain kernel.
pub(crate) fn decode_splits(resident: usize, warps: usize, kv_len: usize) -> usize {
    let fill = resident.div_ceil(warps.max(1)).next_power_of_two();
    let balance = kv_len.isqrt().max(1);
    let balance = 1usize << balance.ilog2();
    fill.min(balance)
}

/// The splits of the paged decode for this shape on the card of `q`, timed once per card and
/// shape: `None` at the `reference` level, while a graph records, or when the timing fails, and
/// the caller takes [`paged_splits`].
///
/// The split count is fixed for a graph while the keys grow, so the timing runs every sequence
/// at the block table's capacity.
/// It reads the call's own key and value pool `kp`, `vp`: the kernel only reads them, so their
/// contents do not matter, and no memory grows with the capacity.
/// The timed block table walks the pool's pages.
/// Its scratch is first taken once without the retrying allocation: on a card without that
/// room the timing is left out, so it never makes the pool give memory back.
/// Every power of two up to twice [`paged_balance`] is timed, and the count of the lowest
/// median wins.
pub fn timed_paged_splits(
    q: &Tensor,
    (kp, vp): (&Tensor, &Tensor),
    (batch, n_head, n_kv, head_dim): (usize, usize, usize, usize),
    (block_size, max_blocks): (usize, usize),
) -> Option<usize> {
    type Key = (usize, usize, usize, usize, usize, usize, usize);
    static CHOSEN: OnceLock<crate::tensor::choice::Remembered<Key, usize>> = OnceLock::new();
    let device = q.device();
    if crate::tensor::choice::fixed_order() || crate::tensor::cuda_ext::capture_active(&device) {
        return None;
    }
    let card = device.as_cuda_device().ok()?;
    let ordinal = card.0.ordinal();
    let key = (
        ordinal, batch, n_head, n_kv, head_dim, block_size, max_blocks,
    );
    let id = crate::tensor::cuda::pick_identity(&card.0);
    let shape = format!("{key:?}");
    let place = ("paged decode attention splits", &id, shape.as_str());
    crate::tensor::choice::kept(CHOSEN.get_or_init(Default::default), &key, place, || {
        let started = std::time::Instant::now();
        let capacity = max_blocks * block_size;
        let pages = (kp.dims().first().copied().unwrap_or(0) / block_size.max(1)).max(1);
        let most = 2 * paged_balance(head_dim, capacity);
        let counts: Vec<usize> = std::iter::successors(Some(1usize), |n| Some(n * 2))
            .take_while(|n| *n <= most.min(max_blocks.max(1)))
            .collect();
        // The output and the partials of the widest count, taken once without a retry.
        let widest = counts.last().copied().unwrap_or(1);
        let scratch = batch * n_head * (head_dim + widest * (head_dim + 2));
        drop(unsafe { card.0.stream().alloc::<f32>(scratch) }.ok()?);
        let table: Vec<i32> = (0..batch * max_blocks)
            .map(|i| (i % pages) as i32)
            .collect();
        let table = Tensor::from_vec(table, (batch, max_blocks), &device).ok()?;
        let lens = Tensor::from_vec(vec![capacity as i32; batch], batch, &device).ok()?;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let (table, lens) = (&table, &lens);
        let runs: Vec<Box<dyn Fn() -> Result<()> + '_>> = counts
            .iter()
            .map(|&n| {
                Box::new(move || {
                    paged_flash_decode_split(
                        q,
                        kp,
                        vp,
                        table,
                        lens,
                        scale,
                        (batch, n_head, n_kv, head_dim),
                        (block_size, max_blocks),
                        Some(n),
                    )
                    .map(drop)
                }) as Box<dyn Fn() -> Result<()> + '_>
            })
            .collect();
        let t = crate::tensor::choice::timings(
            &runs,
            1,
            || Ok(()),
            || device.synchronize(),
            |t| (1..runs.len()).all(|i| (0..i).all(|j| t.settled(i, j))),
        )
        .ok()?;
        let best = (0..counts.len()).min_by(|a, b| t.median[*a].total_cmp(&t.median[*b]))?;
        crate::tensor::choice::log_pick(
            "paged decode attention splits",
            &format!("{batch} rows x {n_head} heads over {n_kv}, head {head_dim}, {capacity} keys"),
            &format!("card {ordinal}"),
            &counts[best].to_string(),
            &format!(
                "medians {:?} us for {:?} splits, {} rounds in {} ms",
                t.median
                    .iter()
                    .map(|v| (v * 10.0).round() / 10.0)
                    .collect::<Vec<_>>(),
                counts,
                t.rounds,
                started.elapsed().as_millis()
            ),
        );
        Some(counts[best])
    })
}

/// The most splits of the paged decode over a block table of `capacity` keys at head `head_dim`:
/// the square root of the steps a split takes over the capacity.
/// The combine reads the splits one after another while a split scans its steps one after
/// another.
/// A step is the tokens a block holds at a time: each of its warps holds 32 lanes over rows of
/// `head_dim / 8` lanes.
pub(crate) fn paged_balance(head_dim: usize, capacity: usize) -> usize {
    let step = (32 / (head_dim / 8).max(1)).max(1) * PAGED_GQA_WARPS;
    (capacity / step).isqrt().max(1)
}

/// The splits of the paged decode whose grid runs `lanes` warps a split: as many as fill the
/// card's `resident` warps, at most [`paged_balance`].
pub fn paged_splits(resident: usize, lanes: usize, head_dim: usize, capacity: usize) -> usize {
    resident
        .div_ceil(lanes.max(1))
        .min(paged_balance(head_dim, capacity))
        .max(1)
}

/// The warps one (head, split) of the multi-warp split decode kernel runs (`W` in
/// `tp_mw_flash_decode_split`).
const MULTI_WARP_SPLIT_WARPS: usize = 4;

/// The warps of one block of the paged GQA decode kernel (`PGQ_WARPS` in `flash_decode_f16.cu`).
const PAGED_GQA_WARPS: usize = 4;

/// The query heads one block of the paged GQA decode kernel serves: the most of 4, 2 and 1
/// that divides the heads sharing a KV head. `None` where the kernel has no build for the head
/// size or its 16-byte runs would not be aligned: the query's start, the slot width `feat`.
fn paged_gqa_heads(
    n_head: usize,
    n_kv: usize,
    head_dim: usize,
    feat: usize,
    q_start: usize,
) -> Option<usize> {
    const HALVES_PER_RUN: usize = 8;
    if ![64, 128, 256].contains(&head_dim)
        || n_kv == 0
        || !n_head.is_multiple_of(n_kv)
        || !feat.is_multiple_of(HALVES_PER_RUN)
        || !q_start.is_multiple_of(HALVES_PER_RUN)
    {
        return None;
    }
    let groups = n_head / n_kv;
    [4, 2, 1].into_iter().find(|gb| groups.is_multiple_of(*gb))
}

/// Split count over the KV axis for flash-prefill (batch==1) on the card of `q`.
/// The plain grid has a warp for each 16 queries of each head.
/// At late chunks each warp scans the whole KV alone and the card starves.
/// Enough splits that the grid fills the card's resident warps.
/// No more than the square root of the KV tiles of 16 keys a warp scans.
/// A split scans its tiles one after another and the combine reads the splits one after another,
/// so the 2 serial runs are equal there and their sum is shortest.
pub(crate) fn pick_prefill_nsplit(q: &Tensor, n_head: usize, seq_q: usize, seq_kv: usize) -> usize {
    // Queries and keys of one tensor-core tile of the kernel.
    const TILE: usize = 16;
    let base_warps = (seq_q.div_ceil(TILE) * n_head).max(1);
    let resident = card_resident_warps(q).unwrap_or(base_warps);
    let by_fill = resident.div_ceil(base_warps);
    let by_work = (seq_kv / TILE).isqrt().max(1);
    let nsplit = by_fill.min(by_work).max(1);
    crate::tensor::choice::log_pick_once(&("prefill splits", resident, base_warps, nsplit), || {
        [
            "flash prefill splits".into(),
            format!("{seq_q} queries x {n_head} heads"),
            format!("{resident} resident warps"),
            nsplit.to_string(),
            format!("first at {seq_kv} keys"),
        ]
    });
    nsplit
}

/// The splits of [`flash_prefill_f16`] over these inputs, timed once per card, shape and power
/// of two of queries and of keys: `None` at the `reference` level, while a graph records, or
/// when the timing fails, and the caller takes [`pick_prefill_nsplit`].
/// Every power of two up to the square root of the key tiles of 16 is timed on the call's own
/// inputs, and the count of the lowest median wins.
pub fn timed_prefill_splits(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    (n_head, n_kv): (usize, usize),
    scale: f32,
    window: i32,
) -> Option<usize> {
    type Key = (usize, usize, usize, usize, usize, usize, bool);
    static CHOSEN: OnceLock<crate::tensor::choice::Remembered<Key, usize>> = OnceLock::new();
    let device = q.device();
    if crate::tensor::choice::fixed_order() || crate::tensor::cuda_ext::capture_active(&device) {
        return None;
    }
    let (_, _, seq_q, hd) = q.dims4().ok()?;
    let seq_kv = k.dims4().ok()?.2;
    let ordinal = device.as_cuda_device().ok()?.0.ordinal();
    let (q_bucket, kv_bucket) = (seq_q.next_power_of_two(), seq_kv.next_power_of_two());
    let key = (ordinal, n_head, n_kv, hd, q_bucket, kv_bucket, window > 0);
    let id = crate::tensor::cuda::pick_identity(&device.as_cuda_device().ok()?.0);
    let shape = format!("{key:?}");
    let place = ("flash prefill splits", &id, shape.as_str());
    crate::tensor::choice::kept(CHOSEN.get_or_init(Default::default), &key, place, || {
        // Queries and keys of one tensor-core tile of the kernel.
        const TILE: usize = 16;
        let started = std::time::Instant::now();
        let counts: Vec<usize> = std::iter::successors(Some(1usize), |n| Some(n * 2))
            .take_while(|n| *n <= (seq_kv / TILE).isqrt().max(1))
            .collect();
        let runs: Vec<Box<dyn Fn() -> Result<()> + '_>> = counts
            .iter()
            .map(|&n| {
                Box::new(move || {
                    flash_prefill_f16_split(q, k, v, (n_head, n_kv), scale, window, Some(n))
                        .map(drop)
                }) as Box<dyn Fn() -> Result<()> + '_>
            })
            .collect();
        let t = crate::tensor::choice::timings(
            &runs,
            1,
            || Ok(()),
            || device.synchronize(),
            |t| (1..runs.len()).all(|i| (0..i).all(|j| t.settled(i, j))),
        )
        .ok()?;
        let best = (0..counts.len()).min_by(|a, b| t.median[*a].total_cmp(&t.median[*b]))?;
        crate::tensor::choice::log_pick(
            "flash prefill splits",
            &format!(
                "{n_head} heads over {n_kv}, head {hd}, up to {q_bucket} queries over {kv_bucket} keys"
            ),
            &format!("card {ordinal}"),
            &counts[best].to_string(),
            &format!(
                "medians {:?} us for {:?} splits at {seq_q} queries over {seq_kv} keys, {} rounds \
                 in {} ms",
                t.median
                    .iter()
                    .map(|v| (v * 10.0).round() / 10.0)
                    .collect::<Vec<_>>(),
                counts,
                t.rounds,
                started.elapsed().as_millis()
            ),
        );
        Some(counts[best])
    })
}

/// Whether the build carries the DiT flash kernel for `card`: the AMD build for a card with
/// BF16 matrix instructions, the NVIDIA builds for compute capabilities 9.0 and 12.0 only, the
/// architectures whose shared memory holds its tile.
#[cfg(feature = "gpu")]
pub fn flash_dit_ships_for(card: &crate::tensor::cuda::CudaDevice) -> bool {
    card.has_bf16_matrix_cores()
        && (!card.is_nvidia()
            || card
                .mmq_device_info()
                .is_ok_and(|i| matches!(i.cc, 900 | 1200)))
}

/// Fused FlashAttention-2-style PREFILL for GQA over F16 K/V (seq_q > 1, causal).
///
/// Replaces the `q.kᵀ -> softmax -> att.v` chain that materializes the
/// `[n_head, seq_q, seq_kv]` scores in HBM (the O(seq²) long-context prefill
/// loss). Tiles QxK, online-softmax in SRAM, tensor-core mma.sync for both GEMMs;
/// GQA + causal (+ optional sliding-window) mask handled analytically in-kernel
/// Non-causal BF16 flash attention for a diffusion transformer's self-attention.
///
/// `q`/`k`/`v`: `[b, n_head, seq, head_dim]`, BF16 or F32 on CUDA, head_dim 64 or 128, no
/// GQA and no mask. Returns `[b, n_head, seq_q, head_dim]` in the caller's dtype, or `None`
/// when the shapes or the device are outside what the kernel covers - the caller then runs
/// its ordinary tiled path.
///
/// The point is what it does NOT do: the tiled path writes a `[tile, seq]` score slab per
/// head to HBM, reads it back for the softmax, writes it again and reads it a third time.
/// Here that slab never leaves shared memory. Measured on this workload, attention is 82%
/// of a 14B block and runs at 31 TFLOP/s where the same card's BF16 GEMMs reach 86, so the
/// traffic is the cost and removing it is the whole win.
pub fn flash_dit_bf16(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    // Tokens per video frame, for the radial mask. 0 = dense (every tile computed).
    frame_tokens: usize,
    // Patches across one frame, so the mask can measure distance in two dimensions rather
    // than along the raster index - the difference between a neighbourhood and a full-width
    // strip, and at a 64-patch-wide frame that is most of the cost.
    grid_w: usize,
    // Patches of one frame at the resolution the model was trained at: the most of its own
    // frame a patch attends to.
    native_tokens: usize,
) -> Result<Option<Tensor>> {
    use crate::tensor::cuda_ext::DevicePtr;
    use crate::tensor::StorageView::Cuda as C;
    use core::ffi::c_void;
    if !q.device().is_cuda() {
        return Ok(None);
    }
    let out_dtype = q.dtype();
    let (b, nh, seq_q, hd) = q.dims4()?;
    let (bk, nhk, seq_kv, hdk) = k.dims4()?;
    if hd != hdk || (hd != 64 && hd != 128) || nh != nhk || bk != b || seq_q == 0 || seq_kv == 0 {
        return Ok(None);
    }
    if k.dims4()? != v.dims4()? {
        return Ok(None);
    }
    // A card the build carries no image of the kernel for runs the launch without writing the
    // output, and the launch reports nothing.
    if !flash_dit_ships_for(q.device().as_cuda_device()?.native()) {
        return Ok(None);
    }
    // This kernel ships SASS only for the architectures whose shared memory fits its
    // tile, and a missing kernel image is an ASYNC error the raw launcher cannot
    // report. The first call on each device is synchronized and checked; a card the
    // image does not cover is remembered and every later call takes the fallback.
    static DIT_LAUNCH_OK: OnceLock<std::sync::Mutex<std::collections::HashMap<usize, bool>>> =
        OnceLock::new();
    let ordinal = q.device().as_cuda_device()?.ordinal();
    let verdict = DIT_LAUNCH_OK
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&ordinal)
        .copied();
    if verdict == Some(false) {
        return Ok(None);
    }
    let q = q.to_dtype(DType::BF16)?.contiguous()?;
    let k = k.to_dtype(DType::BF16)?.contiguous()?;
    let v = v.to_dtype(DType::BF16)?.contiguous()?;
    let out = unsafe { Tensor::empty((b, nh, seq_q, hd), DType::BF16, &q.device())? };
    let dev = q.device().as_cuda_device()?;
    let stream = dev.cuda_stream().cu_stream() as i64;
    let (qs, ql) = q.storage_and_layout();
    let (ks, kl) = k.storage_and_layout();
    let (vs, vl) = v.storage_and_layout();
    let (os, _) = out.storage_and_layout();
    if let (C(qc), C(kc), C(vc), C(oc)) = (&*qs, &*ks, &*vs, &*os) {
        let qsl = qc.as_cuda_slice::<half::bf16>()?;
        let ksl = kc.as_cuda_slice::<half::bf16>()?;
        let vsl = vc.as_cuda_slice::<half::bf16>()?;
        let osl = oc.as_cuda_slice::<half::bf16>()?;
        let qp = (qsl.device_ptr(qsl.stream()).0 + (ql.start_offset() * 2) as u64) as *const c_void;
        let kp = (ksl.device_ptr(ksl.stream()).0 + (kl.start_offset() * 2) as u64) as *const c_void;
        let vp = (vsl.device_ptr(vsl.stream()).0 + (vl.start_offset() * 2) as u64) as *const c_void;
        let op = osl.device_ptr(osl.stream()).0 as *mut c_void;
        unsafe {
            if hd == 64 {
                flash_dit_bf16_hd64_raw(
                    qp,
                    kp,
                    vp,
                    op,
                    b as i32,
                    nh as i32,
                    seq_q as i32,
                    seq_kv as i32,
                    scale,
                    frame_tokens as i32,
                    grid_w as i32,
                    native_tokens as i32,
                    stream,
                );
            } else {
                flash_dit_bf16_hd128_raw(
                    qp,
                    kp,
                    vp,
                    op,
                    b as i32,
                    nh as i32,
                    seq_q as i32,
                    seq_kv as i32,
                    scale,
                    frame_tokens as i32,
                    grid_w as i32,
                    native_tokens as i32,
                    stream,
                );
            }
        }
        if verdict.is_none() {
            let landed = dev.synchronize().is_ok();
            DIT_LAUNCH_OK
                .get_or_init(Default::default)
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(ordinal, landed);
            if !landed {
                tracing::warn!(
                    "flash_dit_bf16: first launch on gpu {ordinal} failed - this card has \
                     no image for the kernel; using the ordinary attention path"
                );
                return Ok(None);
            }
        }
        return Ok(Some(out.to_dtype(out_dtype)?));
    }
    Ok(None)
}

/// The attention of `q` `[1, n_head, seq_q, hd]` over `k`, `v` `[1, n_kv, seq_kv, hd]`, the keys'
/// positions starting `pos_off` before the first query row's (row i attends key j iff
/// `j <= i + pos_off`), left unnormalized: each row's maximum score and sum of exponentials,
/// `[1, n_head, seq_q, 1]`, and its weighted values `[1, n_head, seq_q, hd]`, all F32. `None`
/// when the device or shapes are unsupported.
pub fn flash_prefill_parts_f16(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    pos_off: i64,
) -> Result<Option<(Tensor, Tensor, Tensor)>> {
    use crate::tensor::cuda_ext::DevicePtr;
    use crate::tensor::StorageView::Cuda as C;
    use core::ffi::c_void;
    // The kernel is written with f16 warp fragments: a card without them takes the caller's path.
    if !q.device().is_cuda() || !q.device().as_cuda_device()?.has_f16_matrix_cores() {
        return Ok(None);
    }
    let (b, n_head, seq_q, hd) = q.dims4()?;
    let (bk, n_kv, seq_kv, hdk) = k.dims4()?;
    if b != 1
        || bk != 1
        || hd != hdk
        || (hd != 64 && hd != 128)
        || n_kv == 0
        || !n_head.is_multiple_of(n_kv)
        || seq_q < 1
        || seq_kv < 1
        || i32::try_from(pos_off).is_err()
    {
        return Ok(None);
    }
    let q = q.to_dtype(DType::F16)?.contiguous()?;
    let k = k.to_dtype(DType::F16)?.contiguous()?;
    let v = v.to_dtype(DType::F16)?.contiguous()?;
    let nsplit = pick_prefill_nsplit(&q, n_head, seq_q, seq_kv);
    let parts = unsafe {
        Tensor::empty(
            (n_head * seq_q * nsplit * (hd + 2),),
            DType::F32,
            &q.device(),
        )?
    };
    let dev = q.device().as_cuda_device()?;
    let stream = dev.cuda_stream().cu_stream() as i64;
    {
        let (qs, ql) = q.storage_and_layout();
        let (ks, kl) = k.storage_and_layout();
        let (vs, vl) = v.storage_and_layout();
        let (pas, _) = parts.storage_and_layout();
        let (C(qc), C(kc), C(vc), C(pac)) = (&*qs, &*ks, &*vs, &*pas) else {
            return Ok(None);
        };
        let qsl = qc.as_cuda_slice::<half::f16>()?;
        let ksl = kc.as_cuda_slice::<half::f16>()?;
        let vsl = vc.as_cuda_slice::<half::f16>()?;
        let pasl = pac.as_cuda_slice::<f32>()?;
        let qp = (qsl.device_ptr(qsl.stream()).0 + (ql.start_offset() * 2) as u64) as *const c_void;
        let kp = (ksl.device_ptr(ksl.stream()).0 + (kl.start_offset() * 2) as u64) as *const c_void;
        let vp = (vsl.device_ptr(vsl.stream()).0 + (vl.start_offset() * 2) as u64) as *const c_void;
        let pap = pasl.device_ptr(pasl.stream()).0 as *mut f32;
        unsafe {
            flash_prefill_parts_f16_raw(
                qp,
                kp,
                vp,
                pap,
                n_head as i32,
                n_kv as i32,
                seq_q as i32,
                seq_kv as i32,
                hd as i32,
                nsplit as i32,
                scale,
                pos_off as i32,
                stream,
            );
        }
    }
    // The splits of a row merged by their maxima; a split no key reached has a maximum of minus
    // infinity, taken as the least finite value so its weight is finite and its sum zero.
    let parts = parts.reshape((1, n_head, seq_q, nsplit, hd + 2))?;
    let m = parts.narrow(4, hd, 1)?;
    let m = m.maximum(&Tensor::new(f32::MIN, &q.device())?.broadcast_as(m.shape())?)?;
    let top = m.max_keepdim(3)?;
    let w = m.broadcast_sub(&top)?.exp()?;
    let sum = (parts.narrow(4, hd + 1, 1)? * &w)?.sum(3)?;
    let out = parts.narrow(4, 0, hd)?.broadcast_mul(&w)?.sum(3)?;
    Ok(Some((top.reshape((1, n_head, seq_q, 1))?, sum, out)))
}

/// (no repeat_kv, no mask tensor read). See cuda/flash_prefill_f16.cu.
///
/// `q`: `[b, n_head, seq_q, hd]`; `k`/`v`: `[b, n_kv, seq_kv, hd]` (all F16). The
/// analytic mask reproduces `make_mask`: query row i (abs pos i + seq_kv - seq_q)
/// attends key j iff `j <= abs_i && (window <= 0 || j + window >= abs_i)`. Returns
/// `[b, n_head, seq_q, hd]` F16, or `None` (-> caller's chain fallback) when the
/// shapes/dtype/device/head_dim are unsupported.
pub fn flash_prefill_f16(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    n_head: usize,
    n_kv: usize,
    scale: f32,
    window: i32,
) -> Result<Option<Tensor>> {
    flash_prefill_f16_split(q, k, v, (n_head, n_kv), scale, window, None)
}

/// [`flash_prefill_f16`] with the keys cut in `nsplit` splits when given, in the splits the card
/// takes otherwise: the microbench sweeps the count around the card's.
pub fn flash_prefill_f16_split(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    (n_head, n_kv): (usize, usize),
    scale: f32,
    window: i32,
    nsplit: Option<usize>,
) -> Result<Option<Tensor>> {
    let forced = nsplit;
    use crate::tensor::cuda_ext::DevicePtr;
    use crate::tensor::StorageView::Cuda as C;
    use core::ffi::c_void;
    // The kernel is written with f16 warp fragments: a card without them takes the caller's path.
    if !q.device().is_cuda() || !q.device().as_cuda_device()?.has_f16_matrix_cores() {
        return Ok(None);
    }
    let out_dtype = q.dtype();
    let (b, nh, seq_q, hd) = q.dims4()?;
    let (bk, nkv, seq_kv, hdk) = k.dims4()?;
    if hd != hdk
        || (hd != 64 && hd != 128)
        || nh != n_head
        || nkv != n_kv
        || bk != b
        || n_kv == 0
        || !n_head.is_multiple_of(n_kv)
        || seq_q < 1
        || seq_kv < seq_q
    {
        return Ok(None);
    }
    // Tensor-core WMMA needs F16 inputs. GPU prefill runs the attention in F32,
    // so cast Q/K/V to F16 (O(seq.hd), cheap vs the avoided O(seq²) scores) with
    // F32 online-softmax accumulation in-kernel - the standard flash-attention
    // precision. Output is cast back to the caller's dtype. Contiguous as the
    // kernel indexes [b,n_head,seq_q,hd] / [b,n_kv,seq_kv,hd] row-major.
    let q = q.to_dtype(DType::F16)?.contiguous()?;
    let k = k.to_dtype(DType::F16)?.contiguous()?;
    let v = v.to_dtype(DType::F16)?.contiguous()?;
    let out = unsafe { Tensor::empty((b, n_head, seq_q, hd), DType::F16, &q.device())? };
    let dev = q.device().as_cuda_device()?;
    let stream = dev.cuda_stream().cu_stream() as i64;
    let (qs, ql) = q.storage_and_layout();
    let (ks, kl) = k.storage_and_layout();
    let (vs, vl) = v.storage_and_layout();
    let (os, _) = out.storage_and_layout();
    if let (C(qc), C(kc), C(vc), C(oc)) = (&*qs, &*ks, &*vs, &*os) {
        let qsl = qc.as_cuda_slice::<half::f16>()?;
        let ksl = kc.as_cuda_slice::<half::f16>()?;
        let vsl = vc.as_cuda_slice::<half::f16>()?;
        let osl = oc.as_cuda_slice::<half::f16>()?;
        let qp = (qsl.device_ptr(qsl.stream()).0 + (ql.start_offset() * 2) as u64) as *const c_void;
        let kp = (ksl.device_ptr(ksl.stream()).0 + (kl.start_offset() * 2) as u64) as *const c_void;
        let vp = (vsl.device_ptr(vsl.stream()).0 + (vl.start_offset() * 2) as u64) as *const c_void;
        let op = osl.device_ptr(osl.stream()).0 as *mut c_void;
        // Split-K over the KV axis for batch==1 when the KV scan is long enough to
        // starve the plain (nqblk*n_head)-warp grid - nsplitx more blocks fill the
        // GPU at late prefill chunks (seq_q=512 fixed but seq_kv -> full prompt).
        let nsplit = match (b, forced) {
            (1, Some(n)) => n.max(1),
            (1, None) => timed_prefill_splits(&q, &k, &v, (n_head, n_kv), scale, window)
                .unwrap_or_else(|| pick_prefill_nsplit(&q, n_head, seq_q, seq_kv)),
            _ => 1,
        };
        if nsplit > 1 {
            let n_rows = n_head * seq_q; // combine touches exactly these rows (batch==1)
            let parts =
                unsafe { Tensor::empty((n_rows * nsplit * (hd + 2),), DType::F32, &q.device())? };
            let (pas, _) = parts.storage_and_layout();
            if let C(pac) = &*pas {
                let pasl = pac.as_cuda_slice::<f32>()?;
                let pap = pasl.device_ptr(pasl.stream()).0 as *mut f32;
                unsafe {
                    flash_prefill_split_f16_raw(
                        qp,
                        kp,
                        vp,
                        pap,
                        op,
                        b as i32,
                        n_head as i32,
                        n_kv as i32,
                        seq_q as i32,
                        seq_kv as i32,
                        hd as i32,
                        nsplit as i32,
                        scale,
                        window,
                        stream,
                    );
                }
                return Ok(Some(out.to_dtype(out_dtype)?));
            }
        }
        unsafe {
            flash_prefill_f16_raw(
                qp,
                kp,
                vp,
                op,
                b as i32,
                n_head as i32,
                n_kv as i32,
                seq_q as i32,
                seq_kv as i32,
                hd as i32,
                scale,
                window,
                stream,
            );
        }
        return Ok(Some(out.to_dtype(out_dtype)?));
    }
    Ok(None)
}

/// Capture-safe PAGED KV write: scatter B new tokens' K/V (`[b,feat]`) into the
/// paged store `kp/vp` at `slot_dev[bi]` (slot read on-device -> graph-safe).
pub fn paged_kv_write(
    k_new: &Tensor,
    v_new: &Tensor,
    kp: &Tensor,
    vp: &Tensor,
    slot_dev: &Tensor,
    batch: usize,
    feat: usize,
) -> Result<()> {
    use crate::tensor::cuda_ext::DevicePtr;
    use crate::tensor::StorageView::Cuda as C;
    use core::ffi::c_void;
    if !k_new.device().is_cuda() || k_new.dtype() != DType::F16 {
        return Ok(());
    }
    let k_new = k_new.contiguous()?;
    let v_new = v_new.contiguous()?;
    let dev = k_new.device().as_cuda_device()?;
    let stream = dev.cuda_stream().cu_stream() as i64;
    let (kns, knl) = k_new.storage_and_layout();
    let (vns, vnl) = v_new.storage_and_layout();
    let (kps, _) = kp.storage_and_layout();
    let (vps, _) = vp.storage_and_layout();
    let (sds, sdl) = slot_dev.storage_and_layout();
    if let (C(knc), C(vnc), C(kpc), C(vpc), C(sdc)) = (&*kns, &*vns, &*kps, &*vps, &*sds) {
        let knsl = knc.as_cuda_slice::<half::f16>()?;
        let vnsl = vnc.as_cuda_slice::<half::f16>()?;
        let kpsl = kpc.as_cuda_slice::<half::f16>()?;
        let vpsl = vpc.as_cuda_slice::<half::f16>()?;
        let sdsl = sdc.as_cuda_slice::<i32>()?;
        let knp =
            (knsl.device_ptr(knsl.stream()).0 + (knl.start_offset() * 2) as u64) as *const c_void;
        let vnp =
            (vnsl.device_ptr(vnsl.stream()).0 + (vnl.start_offset() * 2) as u64) as *const c_void;
        let kpp = kpsl.device_ptr(kpsl.stream()).0 as *mut c_void;
        let vpp = vpsl.device_ptr(vpsl.stream()).0 as *mut c_void;
        let sdp =
            (sdsl.device_ptr(sdsl.stream()).0 + (sdl.start_offset() * 4) as u64) as *const i32;
        unsafe {
            loken_paged_kv_write_f16(knp, vnp, kpp, vpp, sdp, batch as i32, feat as i32, stream);
        }
    }
    Ok(())
}

/// gpt-oss flash-attention decode (seq=1) with per-head sinks + GQA, in one F16 launch,
/// with a `kv_start` offset: attends positions
/// `[kv_start, kv_len)` of the K/V buffers by bumping the base pointers
/// `kv_start` rows - no narrow (a middle-dim narrow is a device COPY of the
/// whole cache on this substrate) and no additive mask. This is how the
/// gpt-oss decode enforces its sliding window (window w ⇒ positions
/// `[kv_len-w, kv_len)` visible): the masked-out prefix contributes exactly
/// 0 to the softmax, so skipping the scan is mathematically identical and
/// O(w) instead of O(kv_len). `mask`, if given, is `[kv_len-kv_start]` F32
/// covering only the scanned rows.
pub fn gptoss_flash_decode_win(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    sinks: Option<&Tensor>,
    scale: f32,
    batch: usize,
    n_head: usize,
    n_kv: usize,
    kv_start: usize,
    kv_len: usize,
    head_dim: usize,
) -> Result<Option<Tensor>> {
    use crate::tensor::cuda_ext::DevicePtr;
    use crate::tensor::StorageView::Cuda as C;
    use core::ffi::c_void;
    if !q.device().is_cuda()
        || head_dim != 64
        || q.dtype() != DType::F16
        || k.dtype() != DType::F16
        || v.dtype() != DType::F16
        || kv_start >= kv_len
    {
        return Ok(None);
    }
    // The scanned span (kernel-visible kv length). All kernel calls below use
    // this; the base-pointer bump below skips the first kv_start rows.
    let kv_len = kv_len - kv_start;
    let q = q.contiguous()?;
    // k,v keep their (possibly strided) layout; require contiguous innermost (hd) dim.
    let kst_lay = k.layout();
    let kst = kst_lay.stride();
    let vst_lay = v.layout();
    let vst = vst_lay.stride();
    if kst[3] != 1 || vst[3] != 1 {
        return Ok(None);
    }
    let out = unsafe { Tensor::empty((batch, n_head, head_dim), DType::F16, &q.device())? };
    let dev = q.device().as_cuda_device()?;
    let stream = dev.cuda_stream().cu_stream() as i64;

    let sinks_c = match sinks {
        Some(s) => Some(s.contiguous()?),
        None => None,
    };
    let mask_c = match mask {
        Some(m) => Some(m.contiguous()?),
        None => None,
    };
    let (qs, ql) = q.storage_and_layout();
    let (ks, kl) = k.storage_and_layout();
    let (vs, vl) = v.storage_and_layout();
    let (os, _) = out.storage_and_layout();
    let ss = sinks_c.as_ref().map(|s| s.storage_and_layout());
    let ms = mask_c.as_ref().map(|m| m.storage_and_layout());

    if let (C(qc), C(kc), C(vc), C(oc)) = (&*qs, &*ks, &*vs, &*os) {
        let qsl = qc.as_cuda_slice::<half::f16>()?;
        let ksl = kc.as_cuda_slice::<half::f16>()?;
        let vsl = vc.as_cuda_slice::<half::f16>()?;
        let osl = oc.as_cuda_slice::<half::f16>()?;
        let qp = (qsl.device_ptr(qsl.stream()).0 + (ql.start_offset() * 2) as u64) as *const c_void;
        // kv_start rows skipped via base-pointer bump (row stride = kst/vst[2]).
        let kp = (ksl.device_ptr(ksl.stream()).0
            + ((kl.start_offset() + kv_start * kst[2]) * 2) as u64)
            as *const c_void;
        let vp = (vsl.device_ptr(vsl.stream()).0
            + ((vl.start_offset() + kv_start * vst[2]) * 2) as u64)
            as *const c_void;
        let op = osl.device_ptr(osl.stream()).0 as *mut c_void;
        let mut sp: *const f32 = std::ptr::null();
        if let Some((sstore, _)) = &ss {
            if let C(sc) = &**sstore {
                let ssl = sc.as_cuda_slice::<f32>()?;
                sp = ssl.device_ptr(ssl.stream()).0 as *const f32;
            }
        }
        let mut mp: *const f32 = std::ptr::null();
        if let Some((mstore, mlayout)) = &ms {
            if let C(mc) = &**mstore {
                let msl = mc.as_cuda_slice::<f32>()?;
                mp = (msl.device_ptr(msl.stream()).0 + (mlayout.start_offset() * 4) as u64)
                    as *const f32;
            }
        }
        // Split-K Flash-Decoding: the single-warp kernel scans the whole kv_len serially, a warp
        // a head, and leaves the card idle.
        // The split kernel gives each (head, split) a warp, and the multi-warp one gives it
        // `MULTI_WARP_SPLIT_WARPS` warps that share its keys.
        // The kernel uses `nsplit` as the stride of its partials, so the scratch is allocated
        // at exactly `nsplit`: a power of two keeps it to few sizes as kv grows.
        // Split-K is bit-exact at any split count.
        let resident = card_resident_warps(&q).unwrap_or(batch * n_head);
        let one_warp = decode_splits(resident, batch * n_head, kv_len);
        // The multi-warp kernel serves a row with no sinks and no mask, at head 64, batch 1, once
        // its single-warp splits stop at the card's fill with each split longer than the
        // combine: more warps on a split then shorten its scan.
        let fill = resident
            .div_ceil((batch * n_head).max(1))
            .next_power_of_two();
        let use_mw = batch == 1
            && sinks_c.is_none()
            && mask_c.is_none()
            && one_warp == fill
            && kv_len / one_warp.max(1) > one_warp;
        let nsplit = if use_mw {
            decode_splits(resident, n_head * MULTI_WARP_SPLIT_WARPS, kv_len)
        } else {
            one_warp
        };
        let ordinal = dev.0.ordinal();
        crate::tensor::choice::log_pick_once(
            &(
                "split-K decode splits",
                ordinal,
                batch,
                n_head,
                use_mw,
                nsplit,
            ),
            || {
                [
                    "split-K decode attention splits".into(),
                    format!(
                        "{batch} rows x {n_head} heads{}",
                        if use_mw { ", 4 warps a split" } else { "" }
                    ),
                    format!("card {ordinal}"),
                    nsplit.to_string(),
                    format!("{resident} resident warps, first at {kv_len} keys"),
                ]
            },
        );
        if nsplit > 1 {
            // F32 scratch at exactly `nsplit` (matches the kernel's stride).
            let part_m =
                unsafe { Tensor::empty((batch, n_head, nsplit), DType::F32, &q.device())? };
            let part_l =
                unsafe { Tensor::empty((batch, n_head, nsplit), DType::F32, &q.device())? };
            let part_acc = unsafe {
                Tensor::empty((batch, n_head, nsplit, head_dim), DType::F32, &q.device())?
            };
            let (pms, _) = part_m.storage_and_layout();
            let (pls, _) = part_l.storage_and_layout();
            let (pas, _) = part_acc.storage_and_layout();
            if let (C(pmc), C(plc), C(pac)) = (&*pms, &*pls, &*pas) {
                let pmsl = pmc.as_cuda_slice::<f32>()?;
                let plsl = plc.as_cuda_slice::<f32>()?;
                let pasl = pac.as_cuda_slice::<f32>()?;
                let pmp = pmsl.device_ptr(pmsl.stream()).0 as *mut f32;
                let plp = plsl.device_ptr(plsl.stream()).0 as *mut f32;
                let pap = pasl.device_ptr(pasl.stream()).0 as *mut f32;
                unsafe {
                    if use_mw {
                        // batch==1 -> batch strides are irrelevant; the probe kernel
                        // takes (head, pos) strides only and q contiguous [n_head, hd].
                        tp_mw_flash_decode_split(
                            qp,
                            kp,
                            vp,
                            pmp,
                            plp,
                            pap,
                            op,
                            n_head as i32,
                            n_kv as i32,
                            kv_len as i32,
                            nsplit as i32,
                            head_dim as i32,
                            scale,
                            kst[1] as i64,
                            kst[2] as i64,
                            vst[1] as i64,
                            vst[2] as i64,
                            stream,
                        );
                    } else {
                        gptoss_flash_decode_split_f16(
                            qp,
                            kp,
                            vp,
                            mp,
                            sp,
                            op,
                            pmp,
                            plp,
                            pap,
                            batch as i32,
                            n_head as i32,
                            n_kv as i32,
                            kv_len as i32,
                            nsplit as i32,
                            head_dim as i32,
                            scale,
                            kst[0] as i64,
                            kst[1] as i64,
                            kst[2] as i64,
                            vst[0] as i64,
                            vst[1] as i64,
                            vst[2] as i64,
                            stream,
                        );
                    }
                }
            }
            drop(pms);
            drop(pls);
            drop(pas);
        } else {
            unsafe {
                gptoss_flash_decode_f16(
                    qp,
                    kp,
                    vp,
                    mp,
                    sp,
                    op,
                    batch as i32,
                    n_head as i32,
                    n_kv as i32,
                    kv_len as i32,
                    head_dim as i32,
                    scale,
                    kst[0] as i64,
                    kst[1] as i64,
                    kst[2] as i64,
                    vst[0] as i64,
                    vst[1] as i64,
                    vst[2] as i64,
                    stream,
                );
            }
        }
    }
    drop(qs);
    drop(ks);
    drop(vs);
    drop(ss);
    drop(os);
    drop(ms);
    let _ = &sinks_c;
    Ok(Some(out))
}
