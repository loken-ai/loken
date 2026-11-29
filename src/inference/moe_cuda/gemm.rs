//! Split out of the parent module; see its header for what this file is part of.
//!
//! `use super::*` keeps the names its items referred to before the split in reach.
//!
//! Every entry point below describes one expert launch the same way: read the extents out of
//! the activation and the expert stack, take the address of each buffer the kernel walks,
//! launch, and wrap what was written back into a tensor. The three steps live in [`Extents`],
//! [`dev_addr`] and [`tensor_from_f32_slice`], so an entry point is left saying only which
//! kernel it drives and what that kernel needs beyond the common set.

use super::*;
use crate::tensor::cuda_ext::tensor_from_f32_slice;
use crate::tensor::kernel_ffi::CudaDType;
use crate::tensor::quantized::GgmlDType;
use core::ffi::c_void;
use half::{bf16, f16};

/// The weight formats the expert kernels serve, and the number each is known by.
///
/// `cuda/moe/moe_gguf.cu` dispatches on that number and its table is these same rows  -
/// the entry points used to carry a copy each, differing by a row or two, which is how a
/// format came to be accepted here and unhandled there.
const EXPERT_QUANT_CODES: [(GgmlDType, i32); 19] = [
    (GgmlDType::Q8_0, 0),
    (GgmlDType::Q4K, 1),
    (GgmlDType::Q2K, 2),
    (GgmlDType::Q3K, 3),
    (GgmlDType::Q5K, 4),
    (GgmlDType::Q6K, 5),
    (GgmlDType::Q5_0, 6),
    (GgmlDType::MxFp4, 7),
    (GgmlDType::Q5_1, 8),
    (GgmlDType::Iq4Nl, 9),
    (GgmlDType::Iq4Xs, 10),
    (GgmlDType::Iq3Xxs, 11),
    (GgmlDType::Iq3S, 12),
    (GgmlDType::Iq2S, 13),
    (GgmlDType::Q2_0, 14),
    (GgmlDType::Iq2Xxs, 15),
    (GgmlDType::Iq1S, 16),
    (GgmlDType::Iq1M, 17),
    (GgmlDType::Tq2_0, 18),
];

/// Whether the expert kernels serve this weight format at all.
///
/// The loaders ask this to decide whether to fuse a layer's projections into one tensor or
/// keep them apart, and they used to answer it with a list of their own. Four such lists
/// disagreed: two of them left MXFP4 out, so a gpt-oss checkpoint was refused a path its
/// kernels serve. The table above is the only thing that knows, so it is what answers.
pub(crate) fn expert_kernels_serve(dtype: GgmlDType) -> bool {
    gguf_quant_code(dtype, "").is_ok()
}

/// The number the kernels know `dtype` by, or the refusal naming the entry point that asked.
fn gguf_quant_code(dtype: GgmlDType, entry: &str) -> Result<i32> {
    match EXPERT_QUANT_CODES
        .iter()
        .find(|(served, _)| *served == dtype)
    {
        Some((_, code)) => Ok(*code),
        None => crate::tensor::bail!("{entry}: no expert kernel for {dtype:?} weights"),
    }
}

thread_local! {
    /// The warps the expert mat-vecs of this thread take in place of the timed count, 0 for none.
    static SWEEP_WARPS: std::cell::Cell<i32> = const { std::cell::Cell::new(0) };
    /// The warps the last expert mat-vec of this thread took, 0 for the launch's own count.
    static LAST_WARPS: std::cell::Cell<i32> = const { std::cell::Cell::new(0) };
}

/// Makes the expert mat-vecs of this thread take `warps` warps, 0 for the timed count: the
/// microbench sweeps the count with it.
pub fn sweep_mat_vec_warps(warps: i32) {
    SWEEP_WARPS.with(|w| w.set(warps));
}

/// The warps the last expert mat-vec of this thread took, 0 for the launch's own count.
pub fn last_mat_vec_warps() -> i32 {
    LAST_WARPS.with(std::cell::Cell::get)
}

/// What `launch` returns, run with the warps of an expert mat-vec block that the launch `entry`
/// takes for the shape `ext` of format `dtype` on the card of `input`.
///
/// Each (card, launch, format, rows, row length, power of two of pairs) times every power of
/// two of warps up to the most a block holds, once, at its first call outside a graph
/// recording, and keeps the count of the lowest median.
/// A call while a graph records takes the launch's own count until its shape is timed.
/// The count moves no bits: a warp owns whole rows.
///
/// `keeps` is an output the launch adds into: the timing restores it before each run and after
/// the last one.
fn with_mat_vec_warps(
    entry: &'static str,
    input: &Tensor,
    ext: &Extents,
    dtype: i32,
    keeps: Option<&crate::tensor::gpu_runtime::driver::CudaSlice<f32>>,
    launch: impl Fn() -> Result<i32>,
) -> Result<i32> {
    type Key = (usize, &'static str, i32, i32, i32, usize);
    static CHOSEN: std::sync::OnceLock<crate::tensor::choice::Remembered<Key, i32>> =
        std::sync::OnceLock::new();
    let device = input.device();
    let card = device.as_cuda_device()?;
    let ordinal = card.0.ordinal();
    let pairs = (ext.m.max(1) as usize).next_power_of_two();
    let key = (ordinal, entry, dtype, ext.n, ext.k, pairs);
    let chosen = CHOSEN.get_or_init(Default::default);
    let set = |w: i32| unsafe { super::loken_moe_force_mat_vec_warps(w) };
    let sweep = SWEEP_WARPS.with(std::cell::Cell::get);
    let warps = match chosen.get(&key) {
        _ if sweep > 0 => sweep,
        Some(w) => w,
        None if crate::tensor::cuda_ext::capture_active(&device) => 0,
        None => crate::tensor::choice::kept(
            chosen,
            &key,
            (
                "expert mat-vec warps",
                &crate::tensor::cuda::pick_identity(&card.0),
                &format!("{key:?}"),
            ),
            || {
                let info = card.0.mmq_device_info().ok()?;
                let most = (info.max_threads_per_block / info.warp_size.max(1)).max(1);
                let counts: Vec<i32> = std::iter::successors(Some(1i32), |w| Some(w * 2))
                    .take_while(|w| *w <= most)
                    .collect();
                let started = std::time::Instant::now();
                let launch = &launch;
                // A copy of the output the launch adds into, and its restore.
                let stream = card.cuda_stream();
                let snapshot = match keeps {
                    Some(out) => Some(stream.clone_dtod(out).ok()?),
                    None => None,
                };
                let restore = || -> Result<()> {
                    let (Some(out), Some(snap)) = (keeps, snapshot.as_ref()) else {
                        return Ok(());
                    };
                    let (dst, _g) = out.device_ptr(&stream);
                    let (src, _h) = snap.device_ptr(&stream);
                    let st = unsafe {
                        crate::tensor::gpu_runtime::driver::sys::cuMemcpyDtoDAsync_v2(
                            dst,
                            src,
                            out.len() * std::mem::size_of::<f32>(),
                            stream.cu_stream(),
                        )
                    };
                    match st {
                        crate::tensor::gpu_runtime::driver::sys::CUresult::CUDA_SUCCESS => Ok(()),
                        e => crate::tensor::bail!("{entry}: output restore failed: {e:?}"),
                    }
                };
                let runs: Vec<Box<dyn Fn() -> Result<()> + '_>> = counts
                    .iter()
                    .map(|&w| {
                        Box::new(move || {
                            set(w);
                            let status = launch();
                            set(0);
                            crate::inference::kernel::launch_status(status?, entry)
                        }) as Box<dyn Fn() -> Result<()> + '_>
                    })
                    .collect();
                // A count the card refuses is left out of the choice.
                let refused: Vec<bool> = runs
                    .iter()
                    .map(|r| restore().and_then(|_| r()).is_err())
                    .collect();
                let t = crate::tensor::choice::timings(
                    &runs
                        .iter()
                        .zip(&refused)
                        .filter(|(_, no)| !**no)
                        .map(|(r, _)| Box::new(r) as Box<dyn Fn() -> Result<()> + '_>)
                        .collect::<Vec<_>>(),
                    1,
                    restore,
                    || device.synchronize(),
                    |t| (1..t.median.len()).all(|i| (0..i).all(|j| t.settled(i, j))),
                )
                .ok()?;
                restore().ok()?;
                let kept: Vec<i32> = counts
                    .iter()
                    .zip(&refused)
                    .filter(|(_, no)| !**no)
                    .map(|(w, _)| *w)
                    .collect();
                let best = (0..kept.len()).min_by(|a, b| t.median[*a].total_cmp(&t.median[*b]))?;
                crate::tensor::choice::log_pick(
                    "expert mat-vec warps",
                    &format!(
                        "{entry} format {dtype} {}x{}, up to {pairs} pairs",
                        ext.n, ext.k
                    ),
                    &format!("card {ordinal}"),
                    &kept[best].to_string(),
                    &format!(
                        "medians {:?} us for {:?} warps at {} pairs, {} rounds in {} ms",
                        t.median
                            .iter()
                            .map(|v| (v * 10.0).round() / 10.0)
                            .collect::<Vec<_>>(),
                        kept,
                        ext.m,
                        t.rounds,
                        started.elapsed().as_millis()
                    ),
                );
                Some(kept[best])
            },
        )
        .unwrap_or(0),
    };
    LAST_WARPS.with(|w| w.set(warps));
    set(warps);
    let status = launch();
    set(0);
    status
}

/// What one expert launch is described by, in the width the kernels read it at: `m` rows of
/// activation against a stack of `experts` matrices of `n` rows by `k` columns, each token
/// visiting `topk` of them.
#[derive(Clone, Copy)]
struct Extents {
    experts: i32,
    topk: i32,
    m: i32,
    n: i32,
    k: i32,
}

impl Extents {
    /// Read the extents from the activation and the expert stack it runs against.
    ///
    /// `stack` is the weight shape - `[experts, n, k]`, or `[n, k]` for a lone expert.
    /// `expanded` says whether the activation already holds one row per (token, expert)
    /// pair: when it does not, the launch writes `topk` rows for every row it reads.
    /// The invariant every expert kernel rests on is checked here - the activation and the
    /// stack agree on `k`.
    fn read(
        entry: &str,
        input: &Tensor,
        stack: &[usize],
        topk: usize,
        expanded: bool,
    ) -> Result<Self> {
        let (rows, k) = input.dims2()?;
        let (experts, n, stack_k) = match stack {
            [n, k] => (1usize, *n, *k),
            [e, n, k] => (*e, *n, *k),
            s => crate::tensor::bail!("{entry}: an expert stack is 2D or 3D, got {s:?}"),
        };
        if k != stack_k {
            crate::tensor::bail!("{entry}: activation K={k} against expert K={stack_k}");
        }
        Ok(Self {
            experts: experts as i32,
            topk: topk as i32,
            m: (if expanded { rows } else { rows * topk }) as i32,
            n: n as i32,
            k: k as i32,
        })
    }

    /// Refuse a `k` the kernels cannot walk: they step eight quantised values at a time.
    fn require_k_by_eight(&self, entry: &str) -> Result<()> {
        if self.k % 8 != 0 {
            crate::tensor::bail!("{entry}: K={} is not a multiple of 8", self.k);
        }
        Ok(())
    }

    /// Halve the output width: a gate‖up stack holds both projections in one matrix and the
    /// launch writes only what they combine into.
    fn combine_halves(&mut self, entry: &str) -> Result<()> {
        if self.n % 2 != 0 {
            crate::tensor::bail!(
                "{entry}: a gate‖up stack has an even row count, got {}",
                self.n
            );
        }
        self.n /= 2;
        Ok(())
    }

    /// The `[rows, columns]` the launch writes.
    fn out_shape(&self) -> (usize, usize) {
        (self.m as usize, self.n as usize)
    }

    /// How many f32 the launch writes.
    fn out_elems(&self) -> usize {
        let (rows, cols) = self.out_shape();
        rows * cols
    }
}

/// Where a tensor's elements sit on the device.
///
/// Every buffer handed to an expert kernel is contiguous from its first element - that is what
/// `contiguous()` returns, and what the tensors coming out of a kernel are - so the address of
/// the storage is the address of the data.
fn dev_addr<T: CudaDType>(t: &Tensor, what: &str) -> Result<u64> {
    let (storage, _) = t.storage_and_layout();
    match &*storage {
        StorageView::Cuda(c) => {
            let slice = c.as_cuda_slice::<T>()?;
            let (addr, _read) = slice.device_ptr(slice.stream());
            Ok(addr)
        }
        _ => crate::tensor::bail!("{what} must be on a CUDA device"),
    }
}

/// The addresses of the routing plan the kernels walk: `slots[i]` is the (token, choice) pair
/// the i-th sorted row is built from, and `experts[i]` the expert that row is multiplied by.
/// Sorting by expert is what makes each expert's rows one contiguous run. Both lists are u32
/// here and signed on the kernel's side - the same thirty-two bits either way.
fn plan_addrs(slots: &Tensor, experts: &Tensor) -> Result<(*const i32, *const i32)> {
    Ok((
        dev_addr::<u32>(slots, "sorted_token_ids")? as *const i32,
        dev_addr::<u32>(experts, "experts_ids")? as *const i32,
    ))
}

/// Address of an f32 argument a launch may or may not have - the router's weights, a
/// per-expert bias - with null standing for absent, which is how the kernels read it.
fn opt_f32_addr(t: Option<&Tensor>, what: &str) -> Result<*const f32> {
    match t {
        Some(t) => Ok(dev_addr::<f32>(t, what)? as *const f32),
        None => Ok(std::ptr::null()),
    }
}

/// A per-expert bias table packed for the launch, and the tensor that owns it. The address is
/// only valid while that tensor lives, so the caller holds it until the kernel has been given
/// its arguments.
fn bias_arg(bias: Option<&Tensor>, what: &str) -> Result<(Option<Tensor>, *const f32)> {
    let held = bias.map(|t| t.contiguous()).transpose()?;
    let addr = opt_f32_addr(held.as_ref(), what)?;
    Ok((held, addr))
}

/// MoE expert GEMM over GGUF-quantized weights (decode mmvq / prefill WMMA).
/// Batched GGUF-quantised GEMM, one matmul per expert over a shared activation.
pub fn moe_gemm_gguf(
    input: &Tensor,
    weights: &crate::tensor::quantized::QTensor,
    topk_weights: &Option<Tensor>,
    sorted_token_ids: &Tensor,
    experts_ids: &Tensor,
    topk: usize,
    is_prefill: bool,
    dtype: DType,
) -> Result<Tensor> {
    const ENTRY: &str = "moe_gemm_gguf";
    if input.dtype() != DType::F32 {
        crate::tensor::bail!("{ENTRY} only accepts f32 inputs");
    }
    // With the router's weights the launch reduces rows that are already one per (token,
    // expert) pair; without them it is the launch that expands a token into those rows.
    let ext = Extents::read(
        ENTRY,
        input,
        weights.shape().dims(),
        topk,
        topk_weights.is_some(),
    )?;
    ext.require_k_by_eight(ENTRY)?;
    let dev = input.device().as_cuda_device()?;
    let gguf_dtype = gguf_quant_code(weights.dtype(), ENTRY)?;
    // MXFP4 experts have no WMMA prefill kernel; route prefill through the
    // (row-per-warp) mmvq path too. Correct numerics, slightly slower prefill  -
    // acceptable since decode is the bottleneck and prefill is infrequent.
    // The WMMA prefill kernel needs bf16 fragments: an NVIDIA card from Ampere or an AMD card
    // with matrix instructions. Elsewhere the family ships no code, so such a card takes the
    // mmvq path for prefill too.
    let is_prefill =
        is_prefill && weights.dtype() != GgmlDType::MxFp4 && dev.has_bf16_matrix_cores();
    let weight_ptr = weights.device_ptr()?;
    let scale = opt_f32_addr(topk_weights.as_ref(), "topk_weights")?;
    let (slots, experts) = plan_addrs(sorted_token_ids, experts_ids)?;
    let output = unsafe { dev.alloc::<f32>(ext.out_elems()) }?;
    let out = output.device_ptr(output.stream()).0 as *mut c_void;
    let stream = dev.cuda_stream().cu_stream() as i64;
    unsafe {
        if is_prefill {
            // The WMMA kernel reads the activation at the model's own width; `inp` owns that
            // copy until the launch has been handed its address.
            let inp = input.to_dtype(dtype)?;
            let (input_ptr, input_dtype) = match dtype {
                DType::F16 => (dev_addr::<f16>(&inp, "input")? as *const c_void, 0),
                DType::BF16 => (dev_addr::<bf16>(&inp, "input")? as *const c_void, 1),
                d => crate::tensor::bail!("{ENTRY}: prefill reads f16 or bf16, not {d:?}"),
            };
            launch_status(
                loken_moe_gemm_gguf_prefill(
                    input_ptr,
                    weight_ptr,
                    slots,
                    experts,
                    scale,
                    out,
                    ext.experts,
                    ext.topk,
                    ext.m,
                    ext.n,
                    ext.k,
                    input_dtype,
                    gguf_dtype,
                    stream,
                ),
                "loken_moe_gemm_gguf_prefill",
            )?;
        } else {
            launch_status(
                with_mat_vec_warps("loken_moe_gemm_gguf", input, &ext, gguf_dtype, None, || {
                    Ok(loken_moe_gemm_gguf(
                        dev_addr::<f32>(input, "input")? as *const f32,
                        weight_ptr as *const c_void,
                        slots,
                        experts,
                        scale,
                        out,
                        ext.experts,
                        ext.topk,
                        ext.m,
                        ext.n,
                        ext.k,
                        gguf_dtype,
                        stream,
                    ))
                })?,
                "loken_moe_gemm_gguf",
            )?;
        }
    }
    tensor_from_f32_slice(output, ext.out_shape(), &input.device())
}

/// Fused MoE gate GEMM + up GEMM + SiLU.mul in ONE launch (separate gate/up
/// weights). Decode (mmvq) path: quantizes the input to q8_1 once internally.
/// `input` [M, K] f32; `gate_weights`/`up_weights` [E, N, K]; returns [M.topk, N].
pub fn moe_gemm_gguf_gate_up_silu_mul(
    input: &Tensor,
    gate_weights: &crate::tensor::quantized::QTensor,
    up_weights: &crate::tensor::quantized::QTensor,
    sorted_token_ids: &Tensor,
    experts_ids: &Tensor,
    topk: usize,
) -> Result<Tensor> {
    moe_gemm_gguf_gate_up_silu_mul_over(
        input,
        gate_weights,
        up_weights,
        None,
        sorted_token_ids,
        experts_ids,
        topk,
    )
}

/// Where a launch over a cache held in two allocations finds the second one's experts.
#[derive(Clone, Copy)]
pub enum MoreExperts<S> {
    /// These stacks, their addresses taken when the launch is made.
    Stacks(S),
    /// `slots` experts in stacks whose card addresses the card reads at launch time from
    /// `table`, one `u64` per stack in the order the launch reads them (gate then up, or down),
    /// null while the stacks hold nothing: a recorded launch reads the stacks the table names
    /// when it is replayed.
    Table { table: u64, slots: usize },
}

/// [`moe_gemm_gguf_gate_up_silu_mul`] over the experts of the gate and up stacks and, numbered
/// after them, those of `more` (its gate and up stacks): one launch serves a cache held in two
/// allocations.
pub fn moe_gemm_gguf_gate_up_silu_mul_over(
    input: &Tensor,
    gate_weights: &crate::tensor::quantized::QTensor,
    up_weights: &crate::tensor::quantized::QTensor,
    more: Option<
        MoreExperts<(
            &crate::tensor::quantized::QTensor,
            &crate::tensor::quantized::QTensor,
        )>,
    >,
    sorted_token_ids: &Tensor,
    experts_ids: &Tensor,
    topk: usize,
) -> Result<Tensor> {
    const ENTRY: &str = "gate_up_silu_mul";
    if input.dtype() != DType::F32 {
        crate::tensor::bail!("{ENTRY} only accepts f32 inputs");
    }
    if up_weights.shape().dims() != gate_weights.shape().dims() {
        crate::tensor::bail!("{ENTRY}: the gate and up stacks differ in shape");
    }
    let ext = Extents::read(ENTRY, input, gate_weights.shape().dims(), topk, false)?;
    ext.require_k_by_eight(ENTRY)?;
    let gguf_dtype = gguf_quant_code(gate_weights.dtype(), ENTRY)?;
    let dev = input.device().as_cuda_device()?;
    let (slots, experts) = plan_addrs(sorted_token_ids, experts_ids)?;
    let output = unsafe { dev.alloc::<f32>(ext.out_elems()) }?;
    let stream = dev.cuda_stream().cu_stream() as i64;
    unsafe {
        if let Some(more) = more {
            let (alt_gate, alt_up, alt_at, more_slots) = match more {
                MoreExperts::Stacks((more_gate, more_up)) => {
                    if more_gate.dtype() != gate_weights.dtype()
                        || more_up.dtype() != gate_weights.dtype()
                        || more_gate.shape().dims()[1..] != gate_weights.shape().dims()[1..]
                        || more_up.shape().dims() != more_gate.shape().dims()
                    {
                        crate::tensor::bail!(
                            "{ENTRY}: the second stacks differ in format or shape"
                        );
                    }
                    (
                        more_gate.device_ptr()? as *const c_void,
                        more_up.device_ptr()? as *const c_void,
                        std::ptr::null(),
                        more_gate.shape().dims()[0],
                    )
                }
                MoreExperts::Table { table, slots } => (
                    std::ptr::null(),
                    std::ptr::null(),
                    table as *const *const c_void,
                    slots,
                ),
            };
            launch_status(
                with_mat_vec_warps(
                    "loken_moe_gemm_gguf_gate_up_silu_mul_two",
                    input,
                    &ext,
                    gguf_dtype,
                    None,
                    || {
                        Ok(loken_moe_gemm_gguf_gate_up_silu_mul_two(
                            dev_addr::<f32>(input, "input")? as *const f32,
                            gate_weights.device_ptr()? as *const c_void,
                            up_weights.device_ptr()? as *const c_void,
                            alt_gate,
                            alt_up,
                            ext.experts,
                            alt_at,
                            slots,
                            experts,
                            output.device_ptr(output.stream()).0 as *mut f32,
                            ext.experts + more_slots as i32,
                            ext.topk,
                            ext.m,
                            ext.n,
                            ext.k,
                            gguf_dtype,
                            stream,
                        ))
                    },
                )?,
                "loken_moe_gemm_gguf_gate_up_silu_mul_two",
            )?;
        } else {
            launch_status(
                with_mat_vec_warps(
                    "loken_moe_gemm_gguf_gate_up_silu_mul",
                    input,
                    &ext,
                    gguf_dtype,
                    None,
                    || {
                        Ok(loken_moe_gemm_gguf_gate_up_silu_mul(
                            dev_addr::<f32>(input, "input")? as *const f32,
                            gate_weights.device_ptr()? as *const c_void,
                            up_weights.device_ptr()? as *const c_void,
                            slots,
                            experts,
                            output.device_ptr(output.stream()).0 as *mut f32,
                            ext.experts,
                            ext.topk,
                            ext.m,
                            ext.n,
                            ext.k,
                            gguf_dtype,
                            stream,
                        ))
                    },
                )?,
                "loken_moe_gemm_gguf_gate_up_silu_mul",
            )?;
        }
    }
    tensor_from_f32_slice(output, ext.out_shape(), &input.device())
}

/// [`moe_gemm_gguf_gate_up_silu_mul_over`] over the first `*live` of `pairs` routed pairs, the
/// count and the pairs' rows (`sorted_token_ids`) and experts (`expert_ids`) read from the
/// card at launch time, so that a recorded launch runs what the host hands it: `[pairs, n]`.
#[allow(clippy::too_many_arguments)]
pub fn moe_gemm_gguf_gate_up_silu_mul_live(
    input: &Tensor,
    gate_weights: &crate::tensor::quantized::QTensor,
    up_weights: &crate::tensor::quantized::QTensor,
    sorted_token_ids: u64,
    expert_ids: u64,
    live: u64,
    pairs: usize,
    topk: usize,
) -> Result<Tensor> {
    const ENTRY: &str = "gate_up_silu_mul_live";
    if input.dtype() != DType::F32 {
        crate::tensor::bail!("{ENTRY} only accepts f32 inputs");
    }
    if up_weights.shape().dims() != gate_weights.shape().dims()
        || up_weights.dtype() != gate_weights.dtype()
    {
        crate::tensor::bail!("{ENTRY}: the gate and up stacks differ in shape or format");
    }
    let ext = Extents::read(ENTRY, input, gate_weights.shape().dims(), topk, false)?;
    if ext.m as usize != pairs {
        crate::tensor::bail!("{ENTRY}: {pairs} pairs against {} rows of {topk}", ext.m);
    }
    ext.require_k_by_eight(ENTRY)?;
    let gguf_dtype = gguf_quant_code(gate_weights.dtype(), ENTRY)?;
    let dev = input.device().as_cuda_device()?;
    let output = unsafe { dev.alloc::<f32>(ext.out_elems()) }?;
    let stream = dev.cuda_stream().cu_stream() as i64;
    unsafe {
        launch_status(
            with_mat_vec_warps(
                "loken_moe_gemm_gguf_gate_up_silu_mul_live",
                input,
                &ext,
                gguf_dtype,
                None,
                || {
                    Ok(loken_moe_gemm_gguf_gate_up_silu_mul_live(
                        dev_addr::<f32>(input, "input")? as *const f32,
                        gate_weights.device_ptr()? as *const c_void,
                        up_weights.device_ptr()? as *const c_void,
                        sorted_token_ids as *const i32,
                        expert_ids as *const i32,
                        output.device_ptr(output.stream()).0 as *mut f32,
                        ext.experts,
                        ext.topk,
                        ext.m,
                        ext.n,
                        ext.k,
                        gguf_dtype,
                        live as *const u32,
                        stream,
                    ))
                },
            )?,
            "loken_moe_gemm_gguf_gate_up_silu_mul_live",
        )?;
    }
    tensor_from_f32_slice(output, ext.out_shape(), &input.device())
}

/// [`moe_gemm_gguf_down_reduce_over`] up to the pairs' rows: `[pairs, hidden]`, each routed
/// pair's down projection at its weight, for a caller that sums a row's pairs itself.
#[allow(clippy::too_many_arguments)]
pub fn moe_gemm_gguf_down_pairs_over(
    input: &Tensor,
    weights: &crate::tensor::quantized::QTensor,
    more: Option<MoreExperts<&crate::tensor::quantized::QTensor>>,
    sorted_token_ids: &Tensor,
    expert_ids: &Tensor,
    topk_weights: &Tensor,
    topk: usize,
) -> Result<Tensor> {
    const ENTRY: &str = "down_pairs";
    if input.dtype() != DType::F32 {
        crate::tensor::bail!("{ENTRY}: input must be F32");
    }
    let ext = Extents::read(ENTRY, input, weights.shape().dims(), topk, true)?;
    let gguf_dtype = gguf_quant_code(weights.dtype(), ENTRY)?;
    let dev = input.device().as_cuda_device()?;
    let (slots, experts) = plan_addrs(sorted_token_ids, expert_ids)?;
    let (pairs, hidden) = ext.out_shape();
    let out = unsafe { dev.alloc::<f32>(pairs * hidden) }?;
    let stream = dev.cuda_stream().cu_stream() as i64;
    let (alt, alt_at, alt_from, more_slots) = match more {
        Some(MoreExperts::Stacks(m)) => {
            if m.dtype() != weights.dtype() || m.shape().dims()[1..] != weights.shape().dims()[1..]
            {
                crate::tensor::bail!("{ENTRY}: the second stack differs in format or shape");
            }
            (
                m.device_ptr()? as *const c_void,
                std::ptr::null(),
                ext.experts,
                m.shape().dims()[0],
            )
        }
        Some(MoreExperts::Table { table, slots }) => (
            std::ptr::null(),
            table as *const *const c_void,
            ext.experts,
            slots,
        ),
        None => (std::ptr::null(), std::ptr::null(), 0, 0),
    };
    let experts_all = ext.experts + more_slots as i32;
    unsafe {
        launch_status(
            with_mat_vec_warps(
                "loken_moe_gemm_gguf_down_pairs_two",
                input,
                &ext,
                gguf_dtype,
                None,
                || {
                    Ok(loken_moe_gemm_gguf_down_pairs_two(
                        dev_addr::<f32>(input, "input")? as *const f32,
                        weights.device_ptr()? as *const c_void,
                        alt,
                        alt_from,
                        alt_at,
                        slots,
                        experts,
                        dev_addr::<f32>(topk_weights, "topk_weights")? as *const f32,
                        out.device_ptr(out.stream()).0 as *mut f32,
                        experts_all,
                        ext.topk,
                        ext.m,
                        ext.n,
                        ext.k,
                        gguf_dtype,
                        stream,
                    ))
                },
            )?,
            "loken_moe_gemm_gguf_down_pairs_two",
        )?;
    }
    tensor_from_f32_slice(out, (pairs, hidden), &input.device())
}

/// [`moe_gemm_gguf_down_pairs_over`] over the first `*live` routed pairs, their rows, experts
/// and weights read from the card at launch time; the pairs past the count hold zero rows.
#[allow(clippy::too_many_arguments)]
pub fn moe_gemm_gguf_down_pairs_live(
    input: &Tensor,
    weights: &crate::tensor::quantized::QTensor,
    sorted_token_ids: u64,
    expert_ids: u64,
    topk_weights: u64,
    live: u64,
    topk: usize,
) -> Result<Tensor> {
    const ENTRY: &str = "down_pairs_live";
    if input.dtype() != DType::F32 {
        crate::tensor::bail!("{ENTRY}: input must be F32");
    }
    let ext = Extents::read(ENTRY, input, weights.shape().dims(), topk, true)?;
    let gguf_dtype = gguf_quant_code(weights.dtype(), ENTRY)?;
    let dev = input.device().as_cuda_device()?;
    let (pairs, hidden) = ext.out_shape();
    let out = unsafe { dev.alloc::<f32>(pairs * hidden) }?;
    let stream = dev.cuda_stream().cu_stream() as i64;
    unsafe {
        launch_status(
            with_mat_vec_warps(
                "loken_moe_gemm_gguf_down_pairs_live",
                input,
                &ext,
                gguf_dtype,
                None,
                || {
                    Ok(loken_moe_gemm_gguf_down_pairs_live(
                        dev_addr::<f32>(input, "input")? as *const f32,
                        weights.device_ptr()? as *const c_void,
                        sorted_token_ids as *const i32,
                        expert_ids as *const i32,
                        topk_weights as *const f32,
                        out.device_ptr(out.stream()).0 as *mut f32,
                        ext.experts,
                        ext.topk,
                        ext.m,
                        ext.n,
                        ext.k,
                        gguf_dtype,
                        live as *const u32,
                        stream,
                    ))
                },
            )?,
            "loken_moe_gemm_gguf_down_pairs_live",
        )?;
    }
    tensor_from_f32_slice(out, (pairs, hidden), &input.device())
}

/// Fused MoE gate GEMM + up GEMM + per-expert bias + OAI clamped-SwiGLU in ONE
/// launch (gpt-oss). Avoids materializing the [M.topk, N] gate/up intermediates.
/// `gate_bias`/`up_bias` are [E, N] f32 (or None). Supports MXFP4 experts (case 7).
pub fn moe_gemm_gguf_gate_up_swiglu_oai(
    input: &Tensor,
    gate_weights: &crate::tensor::quantized::QTensor,
    up_weights: &crate::tensor::quantized::QTensor,
    gate_bias: Option<&Tensor>,
    up_bias: Option<&Tensor>,
    sorted_token_ids: &Tensor,
    experts_ids: &Tensor,
    topk: usize,
    alpha: f64,
    limit: f64,
) -> Result<Tensor> {
    const ENTRY: &str = "gate_up_swiglu_oai";
    if input.dtype() != DType::F32 {
        crate::tensor::bail!("{ENTRY} only accepts f32 inputs");
    }
    if up_weights.shape().dims() != gate_weights.shape().dims() {
        crate::tensor::bail!("{ENTRY}: the gate and up stacks differ in shape");
    }
    let ext = Extents::read(ENTRY, input, gate_weights.shape().dims(), topk, false)?;
    ext.require_k_by_eight(ENTRY)?;
    let gguf_dtype = gguf_quant_code(gate_weights.dtype(), ENTRY)?;
    let dev = input.device().as_cuda_device()?;
    let (gate_held, gate_bias_ptr) = bias_arg(gate_bias, "gate_bias")?;
    let (up_held, up_bias_ptr) = bias_arg(up_bias, "up_bias")?;
    let (slots, experts) = plan_addrs(sorted_token_ids, experts_ids)?;
    let output = unsafe { dev.alloc::<f32>(ext.out_elems()) }?;
    let stream = dev.cuda_stream().cu_stream() as i64;
    unsafe {
        launch_status(
            with_mat_vec_warps(
                "loken_moe_gemm_gguf_gate_up_swiglu_oai",
                input,
                &ext,
                gguf_dtype,
                None,
                || {
                    Ok(loken_moe_gemm_gguf_gate_up_swiglu_oai(
                        dev_addr::<f32>(input, "input")? as *const f32,
                        gate_weights.device_ptr()? as *const c_void,
                        up_weights.device_ptr()? as *const c_void,
                        slots,
                        experts,
                        gate_bias_ptr,
                        up_bias_ptr,
                        output.device_ptr(output.stream()).0 as *mut f32,
                        ext.experts,
                        ext.topk,
                        ext.m,
                        ext.n,
                        ext.k,
                        gguf_dtype,
                        alpha as f32,
                        limit as f32,
                        stream,
                    ))
                },
            )?,
            "loken_moe_gemm_gguf_gate_up_swiglu_oai",
        )?;
    }
    drop(gate_held);
    drop(up_held);
    tensor_from_f32_slice(output, ext.out_shape(), &input.device())
}

/// Fused MoE gate GEMM + up GEMM + the bounded SwiGLU in one launch: the gate clamped from
/// above at `limit`, the up value on both sides, then `silu(gate) * up`.
/// `input` [M, K] f32; `gate_weights`/`up_weights` [E, N, K]; returns [M.topk, N].
pub fn moe_gemm_gguf_gate_up_swiglu_limited(
    input: &Tensor,
    gate_weights: &crate::tensor::quantized::QTensor,
    up_weights: &crate::tensor::quantized::QTensor,
    sorted_token_ids: &Tensor,
    experts_ids: &Tensor,
    topk: usize,
    limit: f32,
) -> Result<Tensor> {
    const ENTRY: &str = "gate_up_swiglu_limited";
    if input.dtype() != DType::F32 {
        crate::tensor::bail!("{ENTRY} only accepts f32 inputs");
    }
    if up_weights.shape().dims() != gate_weights.shape().dims()
        || up_weights.dtype() != gate_weights.dtype()
    {
        crate::tensor::bail!("{ENTRY}: the gate and up stacks differ in shape or format");
    }
    let ext = Extents::read(ENTRY, input, gate_weights.shape().dims(), topk, false)?;
    ext.require_k_by_eight(ENTRY)?;
    let gguf_dtype = gguf_quant_code(gate_weights.dtype(), ENTRY)?;
    let dev = input.device().as_cuda_device()?;
    let (slots, experts) = plan_addrs(sorted_token_ids, experts_ids)?;
    let output = unsafe { dev.alloc::<f32>(ext.out_elems()) }?;
    let stream = dev.cuda_stream().cu_stream() as i64;
    unsafe {
        launch_status(
            with_mat_vec_warps(
                "loken_moe_gemm_gguf_gate_up_swiglu_limited",
                input,
                &ext,
                gguf_dtype,
                None,
                || {
                    Ok(loken_moe_gemm_gguf_gate_up_swiglu_limited(
                        dev_addr::<f32>(input, "input")? as *const f32,
                        gate_weights.device_ptr()? as *const c_void,
                        up_weights.device_ptr()? as *const c_void,
                        slots,
                        experts,
                        output.device_ptr(output.stream()).0 as *mut f32,
                        ext.experts,
                        ext.topk,
                        ext.m,
                        ext.n,
                        ext.k,
                        gguf_dtype,
                        limit,
                        stream,
                    ))
                },
            )?,
            "loken_moe_gemm_gguf_gate_up_swiglu_limited",
        )?;
    }
    tensor_from_f32_slice(output, ext.out_shape(), &input.device())
}

/// Fused MoE gate||up GEMM + GeLU.mul -> concat.
pub fn moe_gemm_gguf_gate_up_gelu_mul_concat(
    input: &Tensor,
    gate_up_weights: &crate::tensor::quantized::QTensor,
    sorted_token_ids: &Tensor,
    experts_ids: &Tensor,
    topk: usize,
) -> Result<Tensor> {
    const ENTRY: &str = "gate_up_gelu_mul_concat";
    if input.dtype() != DType::F32 {
        crate::tensor::bail!("{ENTRY}: input must be F32");
    }
    let mut ext = Extents::read(ENTRY, input, gate_up_weights.shape().dims(), topk, false)?;
    ext.combine_halves(ENTRY)?;
    ext.require_k_by_eight(ENTRY)?;
    let gguf_dtype = gguf_quant_code(gate_up_weights.dtype(), ENTRY)?;
    let dev = input.device().as_cuda_device()?;
    let (slots, experts) = plan_addrs(sorted_token_ids, experts_ids)?;
    let output = unsafe { dev.alloc::<f32>(ext.out_elems()) }?;
    let stream = dev.cuda_stream().cu_stream() as i64;
    unsafe {
        launch_status(
            with_mat_vec_warps(
                "loken_moe_gemm_gguf_gate_up_gelu_mul_concat",
                input,
                &ext,
                gguf_dtype,
                None,
                || {
                    Ok(loken_moe_gemm_gguf_gate_up_gelu_mul_concat(
                        dev_addr::<f32>(input, "input")? as *const f32,
                        gate_up_weights.device_ptr()? as *const c_void,
                        slots,
                        experts,
                        output.device_ptr(output.stream()).0 as *mut c_void,
                        ext.experts,
                        ext.topk,
                        ext.m,
                        ext.n,
                        ext.k,
                        gguf_dtype,
                        stream,
                    ))
                },
            )?,
            "loken_moe_gemm_gguf_gate_up_gelu_mul_concat",
        )?;
    }
    tensor_from_f32_slice(output, ext.out_shape(), &input.device())
}

/// Fused MoE down-projection + top-k reduction (optionally folding a residual
/// add).
pub fn moe_gemm_gguf_down_reduce(
    input: &Tensor,
    weights: &crate::tensor::quantized::QTensor,
    sorted_token_ids: &Tensor,
    expert_ids: &Tensor,
    topk_weights: &Tensor,
    topk: usize,
    n_real_tokens: usize,
    residual: Option<&Tensor>,
    down_bias: Option<&Tensor>,
    add_after: Option<&Tensor>,
) -> Result<Tensor> {
    moe_gemm_gguf_down_reduce_over(
        input,
        weights,
        None,
        sorted_token_ids,
        expert_ids,
        topk_weights,
        topk,
        n_real_tokens,
        residual,
        down_bias,
        add_after,
    )
}

/// [`moe_gemm_gguf_down_reduce`] over the experts of `weights` and, numbered after them, those of
/// `more`: one launch serves a cache held in two allocations.
pub fn moe_gemm_gguf_down_reduce_over(
    input: &Tensor,
    weights: &crate::tensor::quantized::QTensor,
    more: Option<&crate::tensor::quantized::QTensor>,
    sorted_token_ids: &Tensor,
    expert_ids: &Tensor,
    topk_weights: &Tensor,
    topk: usize,
    n_real_tokens: usize,
    residual: Option<&Tensor>,
    down_bias: Option<&Tensor>,
    add_after: Option<&Tensor>,
) -> Result<Tensor> {
    const ENTRY: &str = "down_reduce";
    if input.dtype() != DType::F32 {
        crate::tensor::bail!("{ENTRY}: input must be F32");
    }
    // The rows arriving here are the sorted (token, expert) pairs the gate/up launch wrote;
    // the reduction folds each token's `topk` of them back into one.
    let ext = Extents::read(ENTRY, input, weights.shape().dims(), topk, true)?;
    if ext.m as usize != n_real_tokens * topk {
        crate::tensor::bail!(
            "{ENTRY}: input M={} != n_real_tokens={n_real_tokens} x topk={topk}",
            ext.m
        );
    }
    let gguf_dtype = gguf_quant_code(weights.dtype(), ENTRY)?;
    let dev = input.device().as_cuda_device()?;
    let (slots, experts) = plan_addrs(sorted_token_ids, expert_ids)?;
    let (_, hidden) = ext.out_shape();
    let out_count = n_real_tokens * hidden;
    let stream = dev.cuda_stream().cu_stream() as i64;
    // The kernel adds each token's routed rows into its output, so a residual is folded by
    // starting the buffer at the residual instead of at zero: a device copy when it already
    // is f32, a widening one when it is not.
    let out_alloc = match residual {
        Some(res) => {
            let res = res.contiguous()?;
            if res.shape().elem_count() != out_count {
                crate::tensor::bail!("{ENTRY}: residual elem mismatch");
            }
            let alloc = unsafe { dev.alloc::<f32>(out_count) }?;
            let dst = alloc.device_ptr(alloc.stream()).0;
            match res.dtype() {
                DType::F32 => {
                    dev.cuda_stream().context().bind_to_thread()?;
                    let src = dev_addr::<f32>(&res, "residual")?;
                    unsafe {
                        let st = crate::tensor::gpu_runtime::driver::sys::cuMemcpyDtoDAsync_v2(
                            dst,
                            src,
                            out_count * std::mem::size_of::<f32>(),
                            dev.cuda_stream().cu_stream(),
                        );
                        if st != crate::tensor::gpu_runtime::driver::sys::CUresult::CUDA_SUCCESS {
                            crate::tensor::bail!(
                                "cuMemcpyDtoDAsync (residual init) failed: {st:?}"
                            );
                        }
                    }
                }
                DType::F16 => unsafe {
                    let src = dev_addr::<f16>(&res, "residual")? as *const c_void;
                    loken_cast_init_f32_from_dtype(
                        dst as *mut f32,
                        src,
                        out_count as i32,
                        0,
                        stream,
                    );
                },
                DType::BF16 => unsafe {
                    let src = dev_addr::<bf16>(&res, "residual")? as *const c_void;
                    loken_cast_init_f32_from_dtype(
                        dst as *mut f32,
                        src,
                        out_count as i32,
                        1,
                        stream,
                    );
                },
                d => crate::tensor::bail!("{ENTRY}: residual dtype {d:?} unsupported"),
            }
            alloc
        }
        // Written whole by the fold when a tensor is joined after it, so it needs no fill.
        None if add_after.is_some() => unsafe { dev.alloc::<f32>(out_count) }?,
        None => dev.alloc_zeros::<f32>(out_count)?,
    };
    // Its address, read from where the view starts.
    let add_addr = match add_after {
        Some(a) => {
            if residual.is_some()
                || a.dtype() != DType::F32
                || a.elem_count() != out_count
                || !a.is_contiguous()
            {
                crate::tensor::bail!(
                    "{ENTRY}: add_after must be a lone contiguous F32 tensor of the output's size"
                );
            }
            let (_, layout) = a.storage_and_layout();
            dev_addr::<f32>(a, "add_after")?
                + (layout.start_offset() * std::mem::size_of::<f32>()) as u64
        }
        None => 0,
    };
    // Per-expert down bias [num_experts, size_n] F32: folded into each routed row
    // (Σ_slot w.db) - replaces an index_select+broadcast_mul+sum+add
    // chain whose temporaries broke CUDA-graph capture. Persistent F32 weight
    // (ld_f32_opt at load) -> graph-safe pointer.
    if let Some(db) = down_bias {
        if db.dtype() != DType::F32 {
            crate::tensor::bail!("{ENTRY}: down_bias must be F32, got {:?}", db.dtype());
        }
        if db.dims2()?.1 != hidden {
            crate::tensor::bail!(
                "{ENTRY}: down_bias dim1 {} != size_n {hidden}",
                db.dims2()?.1
            );
        }
    }
    let (bias_held, down_bias_ptr) = bias_arg(down_bias, "down_bias")?;
    unsafe {
        if let Some(more) = more {
            if more.dtype() != weights.dtype()
                || more.shape().dims()[1..] != weights.shape().dims()[1..]
            {
                crate::tensor::bail!("{ENTRY}: the second stack differs in format or shape");
            }
            launch_status(
                with_mat_vec_warps(
                    "loken_moe_gemm_gguf_down_reduce_two",
                    input,
                    &ext,
                    gguf_dtype,
                    Some(&out_alloc),
                    || {
                        Ok(loken_moe_gemm_gguf_down_reduce_two(
                            dev_addr::<f32>(input, "input")? as *const f32,
                            weights.device_ptr()? as *const c_void,
                            more.device_ptr()? as *const c_void,
                            ext.experts,
                            slots,
                            experts,
                            dev_addr::<f32>(topk_weights, "topk_weights")? as *const f32,
                            out_alloc.device_ptr(out_alloc.stream()).0 as *mut f32,
                            ext.experts + more.shape().dims()[0] as i32,
                            ext.topk,
                            ext.m,
                            ext.n,
                            ext.k,
                            gguf_dtype,
                            down_bias_ptr,
                            add_addr as *const f32,
                            stream,
                        ))
                    },
                )?,
                "loken_moe_gemm_gguf_down_reduce_two",
            )?;
        } else {
            launch_status(
                with_mat_vec_warps(
                    "loken_moe_gemm_gguf_down_reduce",
                    input,
                    &ext,
                    gguf_dtype,
                    Some(&out_alloc),
                    || {
                        Ok(loken_moe_gemm_gguf_down_reduce(
                            dev_addr::<f32>(input, "input")? as *const f32,
                            weights.device_ptr()? as *const c_void,
                            slots,
                            experts,
                            dev_addr::<f32>(topk_weights, "topk_weights")? as *const f32,
                            out_alloc.device_ptr(out_alloc.stream()).0 as *mut f32,
                            ext.experts,
                            ext.topk,
                            ext.m,
                            ext.n,
                            ext.k,
                            gguf_dtype,
                            down_bias_ptr,
                            add_addr as *const f32,
                            stream,
                        ))
                    },
                )?,
                "loken_moe_gemm_gguf_down_reduce",
            )?;
        }
    }
    drop(bias_held);
    tensor_from_f32_slice(out_alloc, (n_real_tokens, hidden), &input.device())
}
