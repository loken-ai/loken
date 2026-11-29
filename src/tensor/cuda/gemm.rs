//! Split out of the parent module; see its header for what this file is part of.
//!
//! `use super::*` keeps the names its items referred to before the split in reach.

use super::*;

pub fn gemm_reduced_precision_f32() -> bool {
    GEMM_SCOPE
        .with(std::cell::Cell::get)
        .unwrap_or_else(|| MM_F32_REDUCED.load(std::sync::atomic::Ordering::Relaxed))
}

thread_local! {
    /// Whether the float GEMMs of this thread reduce in TF32 and fast BF16.
    /// `None` leaves them to the process's level.
    static GEMM_SCOPE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// While alive, the float GEMMs of this thread reduce as `reduced` says, whatever the process's
/// level.
/// F32 reduces in TF32 and BF16 in fast BF16 when `reduced`.
/// F16 accumulates in F32 either way.
/// Another thread keeps its own level.
/// The previous choice of this thread comes back on drop.
#[must_use = "the choice ends when the scope drops"]
pub struct GemmScope {
    previous: Option<bool>,
    /// The scope belongs to the thread that entered it.
    _thread: std::marker::PhantomData<*const ()>,
}

impl GemmScope {
    pub fn enter(reduced: bool) -> Self {
        Self {
            previous: GEMM_SCOPE.with(|s| s.replace(Some(reduced))),
            _thread: std::marker::PhantomData,
        }
    }
}

impl Drop for GemmScope {
    fn drop(&mut self) {
        GEMM_SCOPE.with(|s| s.set(self.previous));
    }
}

/// API-compat: allow fp16 accumulation in f16 GEMMs.
pub fn set_gemm_reduced_precision_f16(b: bool) {
    MM_F16_REDUCED.store(b, std::sync::atomic::Ordering::Relaxed)
}
pub fn gemm_reduced_precision_f16() -> bool {
    match GEMM_SCOPE.with(std::cell::Cell::get) {
        Some(_) => false,
        None => MM_F16_REDUCED.load(std::sync::atomic::Ordering::Relaxed),
    }
}
/// API-compat: allow bf16 (FAST_16BF) reductions in bf16 GEMMs.
pub fn set_gemm_reduced_precision_bf16(b: bool) {
    MM_BF16_REDUCED.store(b, std::sync::atomic::Ordering::Relaxed)
}
pub fn gemm_reduced_precision_bf16() -> bool {
    GEMM_SCOPE
        .with(std::cell::Cell::get)
        .unwrap_or_else(|| MM_BF16_REDUCED.load(std::sync::atomic::Ordering::Relaxed))
}

/// Batched row-major matmul via cuBLAS: `[b, m, k] x [b, k, n] -> [b, m, n]`.
/// Row-major through column-major cuBLAS by computing Cᵀ = Bᵀ.Aᵀ (operand
/// swap), the standard trick - the result lands row-major with no transposes.
pub fn matmul_f32(
    dev: &CudaDevice,
    a: &CudaSlice<f32>,
    b: &CudaSlice<f32>,
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
) -> Result<CudaSlice<f32>> {
    matmul_f32_inner(dev, a, b, batch, m, k, n, gemm_reduced_precision_f32())
}

/// f32 matmul with TF32 tensor-core math (~1e-3 rel error) - for conv/image
/// workloads where pixel-level precision tolerates it. Exact paths keep
/// [`matmul_f32`].
pub fn matmul_f32_tf32(
    dev: &CudaDevice,
    a: &CudaSlice<f32>,
    b: &CudaSlice<f32>,
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
) -> Result<CudaSlice<f32>> {
    matmul_f32_inner(dev, a, b, batch, m, k, n, true)
}

pub(super) fn matmul_f32_inner(
    dev: &CudaDevice,
    a: &CudaSlice<f32>,
    b: &CudaSlice<f32>,
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    tf32: bool,
) -> Result<CudaSlice<f32>> {
    use crate::tensor::gpu_runtime::cublas::sys;
    use crate::tensor::gpu_runtime::cublas::sys::cublasOperation_t::CUBLAS_OP_N;
    use crate::tensor::gpu_runtime::driver::{DevicePtr, DevicePtrMut};
    let stream = dev.stream();
    // beta = 0 - the gemm overwrites every element, no zero-fill needed.
    let mut out = with_oom_retry(dev, "matmul", || unsafe {
        stream.alloc::<f32>(batch * m * n)
    })?;
    // Same compute-type selection as the reference gemm_strided_batched_f32.
    let compute_type = if tf32 {
        sys::cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_TF32
    } else {
        sys::cublasComputeType_t::CUBLAS_COMPUTE_32F
    };
    let alpha = 1.0f32;
    let beta = 0.0f32;
    let blas = dev.blas()?;
    {
        let (a_ptr, _ga) = a.device_ptr(stream);
        let (b_ptr, _gb) = b.device_ptr(stream);
        let (c_ptr, _gc) = out.device_ptr_mut(stream);
        unsafe {
            crate::tensor::gpu_runtime::cublas::result::gemm_strided_batched_ex(
                *blas.handle(),
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                n as i32,
                m as i32,
                k as i32,
                &alpha as *const f32 as *const _,
                b_ptr as *const _,
                sys::cudaDataType_t::CUDA_R_32F,
                n as i32,
                (k * n) as i64,
                a_ptr as *const _,
                sys::cudaDataType_t::CUDA_R_32F,
                k as i32,
                (m * k) as i64,
                &beta as *const f32 as *const _,
                c_ptr as *mut _,
                sys::cudaDataType_t::CUDA_R_32F,
                n as i32,
                (m * n) as i64,
                batch as i32,
                compute_type,
                sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        }
        .map_err(|e| cublas_err("gemm", e))?;
    }
    Ok(out)
}

/// Batched row-major `A[b, m, k] @ B[b, n, k]^T -> [b, m, n]` with B given
/// UNtransposed: the tensor-op facade computes `x.matmul(&w.t()?)`
/// without materializing the transpose - cuBLAS gets the original buffer
/// with `transa=T`. Mirroring that exact call (same operand pointers, same
/// trans flags, same compute type) keeps the flipped substrate BIT-EXACT
/// with the facade on the attention `q @ k^T` matmuls, where the previous
/// materialize-then-OP_N route picked a different cuBLAS kernel (different
/// reduction order, ~1e-6 rel - amplified across 36 layers into greedy-token
/// flips).
macro_rules! matmul_nt_impl {
    ($name:ident, $t:ty, $cuda_t:ident, $reduced:ident, $rt:expr) => {
        pub fn $name(
            dev: &CudaDevice,
            a: &CudaSlice<$t>,
            b: &CudaSlice<$t>,
            batch: usize,
            m: usize,
            k: usize,
            n: usize,
        ) -> Result<CudaSlice<$t>> {
            use crate::tensor::gpu_runtime::cublas::sys;
            use crate::tensor::gpu_runtime::driver::{DevicePtr, DevicePtrMut};
            let stream = dev.stream();
            let mut out = with_oom_retry(dev, "matmul_nt", || unsafe {
                stream.alloc::<$t>(batch * m * n)
            })?;
            let (compute_type, alpha_ptr, beta_ptr, _hold): (
                _,
                *const std::ffi::c_void,
                *const std::ffi::c_void,
                Box<dyn std::any::Any>,
            ) = $rt($reduced());
            let blas = dev.blas()?;
            {
                let (a_ptr, _ga) = a.device_ptr(stream);
                let (b_ptr, _gb) = b.device_ptr(stream);
                let (c_ptr, _gc) = out.device_ptr_mut(stream);
                unsafe {
                    crate::tensor::gpu_runtime::cublas::result::gemm_strided_batched_ex(
                        *blas.handle(),
                        sys::cublasOperation_t::CUBLAS_OP_T,
                        sys::cublasOperation_t::CUBLAS_OP_N,
                        n as i32,
                        m as i32,
                        k as i32,
                        alpha_ptr,
                        b_ptr as *const _,
                        sys::cudaDataType_t::$cuda_t,
                        k as i32,
                        (n * k) as i64,
                        a_ptr as *const _,
                        sys::cudaDataType_t::$cuda_t,
                        k as i32,
                        (m * k) as i64,
                        beta_ptr,
                        c_ptr as *mut _,
                        sys::cudaDataType_t::$cuda_t,
                        n as i32,
                        (m * n) as i64,
                        batch as i32,
                        compute_type,
                        sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                    )
                }
                .map_err(|e| cublas_err("gemm_nt", e))?;
            }
            Ok(out)
        }
    };
}

/// `A[b, m, k] @ B[b, n, k]^T` over half-width operands of cuBLAS type `ty`, accumulated and
/// written in F32 into `out`, with cuBLAS held to `compute`.
#[allow(clippy::too_many_arguments)]
fn gemm_nt_half_f32(
    dev: &CudaDevice,
    a: u64,
    b: u64,
    out: u64,
    ty: crate::tensor::gpu_runtime::cublas::sys::cudaDataType_t,
    compute: crate::tensor::gpu_runtime::cublas::sys::cublasComputeType_t,
    [batch, m, k, n]: [usize; 4],
) -> Result<()> {
    use crate::tensor::gpu_runtime::cublas::sys;
    let (alpha, beta) = (1.0f32, 0.0f32);
    let blas = dev.blas()?;
    unsafe {
        crate::tensor::gpu_runtime::cublas::result::gemm_strided_batched_ex(
            *blas.handle(),
            sys::cublasOperation_t::CUBLAS_OP_T,
            sys::cublasOperation_t::CUBLAS_OP_N,
            n as i32,
            m as i32,
            k as i32,
            &alpha as *const f32 as *const std::ffi::c_void,
            b as *const _,
            ty,
            k as i32,
            (n * k) as i64,
            a as *const _,
            ty,
            k as i32,
            (m * k) as i64,
            &beta as *const f32 as *const std::ffi::c_void,
            out as *mut _,
            sys::cudaDataType_t::CUDA_R_32F,
            n as i32,
            (m * n) as i64,
            batch as i32,
            compute,
            sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
        )
    }
    .map_err(|e| cublas_err("gemm_nt_half_f32", e))
}

/// Timed runs of each compute type in [`half_tensor_ops_pay`], after one that is not timed;
/// the fastest of them is the one compared.
const HALF_PROBE_RUNS: usize = 3;

/// Whether F16 products of more than one row run faster on this card with cuBLAS free to pick
/// its kernels than held to F32 arithmetic (`CUBLAS_COMPUTE_32F_PEDANTIC`). Measured once per
/// card on the first such product `run` issues, and kept; `run` launches it under the compute
/// type it is given. Inside a graph capture nothing can be timed and the free choice stands.
fn half_tensor_ops_pay(
    dev: &CudaDevice,
    run: impl Fn(crate::tensor::gpu_runtime::cublas::sys::cublasComputeType_t) -> Result<()>,
) -> Result<bool> {
    use crate::tensor::gpu_runtime::cublas::sys::cublasComputeType_t as C;
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static MEASURED: OnceLock<Mutex<HashMap<usize, bool>>> = OnceLock::new();
    let measured = MEASURED.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(&pays) = measured
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&dev.ordinal())
    {
        return Ok(pays);
    }
    if crate::tensor::cuda_ext::capture_active_on(dev.stream()) {
        return Ok(true);
    }
    let fastest = |compute: C| -> Result<std::time::Duration> {
        run(compute)?;
        dev.synchronize()?;
        let mut best = std::time::Duration::MAX;
        for _ in 0..HALF_PROBE_RUNS {
            let t = std::time::Instant::now();
            run(compute)?;
            dev.synchronize()?;
            best = best.min(t.elapsed());
        }
        Ok(best)
    };
    let pays = fastest(C::CUBLAS_COMPUTE_32F)? <= fastest(C::CUBLAS_COMPUTE_32F_PEDANTIC)?;
    measured
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(dev.ordinal(), pays);
    Ok(pays)
}

/// [`matmul_nt_bf16`] summed and written in F32: BF16 operands, F32 accumulation and output.
pub fn matmul_nt_bf16_f32(
    dev: &CudaDevice,
    a: &CudaSlice<half::bf16>,
    b: &CudaSlice<half::bf16>,
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
) -> Result<CudaSlice<f32>> {
    use crate::tensor::gpu_runtime::cublas::sys;
    use crate::tensor::gpu_runtime::driver::{DevicePtr, DevicePtrMut};
    let stream = dev.stream();
    let mut out = with_oom_retry(dev, "matmul_nt_bf16_f32", || unsafe {
        stream.alloc::<f32>(batch * m * n)
    })?;
    {
        let (a_ptr, _ga) = a.device_ptr(stream);
        let (b_ptr, _gb) = b.device_ptr(stream);
        let (c_ptr, _gc) = out.device_ptr_mut(stream);
        gemm_nt_half_f32(
            dev,
            a_ptr as u64,
            b_ptr as u64,
            c_ptr as u64,
            sys::cudaDataType_t::CUDA_R_16BF,
            sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            [batch, m, k, n],
        )?;
    }
    Ok(out)
}

/// [`matmul_nt_f16`] summed and written in F32: F16 operands, F32 accumulation and output.
///
/// A product of more than one row runs under the compute type [`half_tensor_ops_pay`] measured
/// faster on this card; a single row keeps cuBLAS's own choice.
pub fn matmul_nt_f16_f32(
    dev: &CudaDevice,
    a: &CudaSlice<half::f16>,
    b: &CudaSlice<half::f16>,
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
) -> Result<CudaSlice<f32>> {
    use crate::tensor::gpu_runtime::cublas::sys;
    use crate::tensor::gpu_runtime::driver::{DevicePtr, DevicePtrMut};
    let stream = dev.stream();
    let mut out = with_oom_retry(dev, "matmul_nt_f16_f32", || unsafe {
        stream.alloc::<f32>(batch * m * n)
    })?;
    {
        let (a_ptr, _ga) = a.device_ptr(stream);
        let (b_ptr, _gb) = b.device_ptr(stream);
        let (c_ptr, _gc) = out.device_ptr_mut(stream);
        let run = |compute| {
            gemm_nt_half_f32(
                dev,
                a_ptr as u64,
                b_ptr as u64,
                c_ptr as u64,
                sys::cudaDataType_t::CUDA_R_16F,
                compute,
                [batch, m, k, n],
            )
        };
        let compute = if batch * m == 1 || half_tensor_ops_pay(dev, &run)? {
            sys::cublasComputeType_t::CUBLAS_COMPUTE_32F
        } else {
            sys::cublasComputeType_t::CUBLAS_COMPUTE_32F_PEDANTIC
        };
        run(compute)?;
    }
    Ok(out)
}

matmul_nt_impl!(
    matmul_nt_f32,
    f32,
    CUDA_R_32F,
    gemm_reduced_precision_f32,
    |red: bool| {
        use crate::tensor::gpu_runtime::cublas::sys;
        let alpha = Box::new((1.0f32, 0.0f32));
        let ct = if red {
            sys::cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_TF32
        } else {
            sys::cublasComputeType_t::CUBLAS_COMPUTE_32F
        };
        let (ap, bp) = (
            &alpha.0 as *const f32 as *const std::ffi::c_void,
            &alpha.1 as *const f32 as *const std::ffi::c_void,
        );
        (ct, ap, bp, alpha as Box<dyn std::any::Any>)
    }
);
matmul_nt_impl!(
    matmul_nt_bf16,
    half::bf16,
    CUDA_R_16BF,
    gemm_reduced_precision_bf16,
    |red: bool| {
        use crate::tensor::gpu_runtime::cublas::sys;
        let alpha = Box::new((1.0f32, 0.0f32));
        let ct = if red {
            sys::cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_16BF
        } else {
            sys::cublasComputeType_t::CUBLAS_COMPUTE_32F
        };
        let (ap, bp) = (
            &alpha.0 as *const f32 as *const std::ffi::c_void,
            &alpha.1 as *const f32 as *const std::ffi::c_void,
        );
        (ct, ap, bp, alpha as Box<dyn std::any::Any>)
    }
);
matmul_nt_impl!(
    matmul_nt_f16,
    half::f16,
    CUDA_R_16F,
    gemm_reduced_precision_f16,
    |red: bool| {
        use crate::tensor::gpu_runtime::cublas::sys;
        if red {
            let alpha = Box::new((half::f16::ONE, half::f16::ZERO));
            let (ap, bp) = (
                &alpha.0 as *const half::f16 as *const std::ffi::c_void,
                &alpha.1 as *const half::f16 as *const std::ffi::c_void,
            );
            (
                sys::cublasComputeType_t::CUBLAS_COMPUTE_16F,
                ap,
                bp,
                alpha as Box<dyn std::any::Any>,
            )
        } else {
            let alpha = Box::new((1.0f32, 0.0f32));
            let (ap, bp) = (
                &alpha.0 as *const f32 as *const std::ffi::c_void,
                &alpha.1 as *const f32 as *const std::ffi::c_void,
            );
            (
                sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                ap,
                bp,
                alpha as Box<dyn std::any::Any>,
            )
        }
    }
);

/// Partial sums of the norm kernels' reduction tree: the `stree` arrays of the kernels hold
/// this many.
const NORM_TREE: u32 = 256;

/// Static shared memory of a wide norm kernel: its reduction tree.
pub const WIDE_NORM_STATIC_SMEM: u32 = NORM_TREE * 4;

pub(super) fn row_block(cols: usize) -> u32 {
    NORM_TREE.min(cols as u32).max(1).next_power_of_two()
}

/// Threads of a wide norm block over a row of `cols` values on `dev`: the row's length rounded
/// up to a power of two, within the reduction tree and the most threads a block holds.
fn wide_block(dev: &CudaDevice, cols: usize) -> u32 {
    let most = dev
        .mmq_device_info()
        .map_or(NORM_TREE, |i| i.max_threads_per_block.max(0) as u32)
        .max(NORM_TREE);
    (cols as u32).next_power_of_two().clamp(NORM_TREE, most)
}

/// The most rows of `cols` values a launch on `dev` gives the wide norm kernel, 0 for none.
///
/// The wide variant stages the row into shared memory with the full block and keeps the
/// narrow kernel's exact accumulation order, so the two produce bit-identical output.
/// It takes a row that the narrow block needs more than one pass over, and that fits the
/// card's opt-in shared memory of a block.
/// Each row width times both kernels once per card, at its first call outside a graph
/// recording ([`timed_wide_rows`]).
/// Until then it takes as many rows as one wave of its blocks holds ([`wave_rows`]).
pub fn wide_norm_rows(dev: &CudaDevice, cols: usize) -> usize {
    norm_switch(dev, cols).map_or(0, |s| s.prefix)
}

/// Where the wide norm kernel serves rows of one width on one card.
#[derive(Clone, Debug)]
struct NormSwitch {
    /// The most rows up to which it serves every row count.
    prefix: usize,
    /// Past the prefix, the timed row counts with whether it is faster there, in rising order.
    /// A row count takes the verdict of the largest timed count at or below it.
    past: Vec<(usize, bool)>,
}

/// The switch of rows of `cols` values on `dev`: timed once per card and width at the first
/// call outside a graph recording, one wave of wide blocks until then, `None` where the wide
/// kernel does not take the row.
fn norm_switch(dev: &CudaDevice, cols: usize) -> Option<NormSwitch> {
    let wave = wave_rows(dev, cols)?;
    static CHOSEN: std::sync::OnceLock<
        crate::tensor::choice::Remembered<(usize, usize), NormSwitch>,
    > = std::sync::OnceLock::new();
    let untimed = NormSwitch {
        prefix: wave,
        past: Vec::new(),
    };
    let chosen = CHOSEN.get_or_init(Default::default);
    if let Some(s) = chosen.get(&(dev.ordinal(), cols)) {
        return Some(s);
    }
    if crate::tensor::cuda_ext::capture_active_on(dev.stream()) {
        return Some(untimed);
    }
    let id = pick_identity(dev);
    crate::tensor::choice::kept(
        chosen,
        &(dev.ordinal(), cols),
        ("wide RMSNorm", &id, &format!("rows of {cols}")),
        || Some(timed_wide_rows(dev, cols, wave).unwrap_or(untimed.clone())),
    )
}

impl crate::tensor::choice::Kept for NormSwitch {
    fn encode(&self) -> String {
        let past: Vec<String> = self
            .past
            .iter()
            .map(|(r, w)| format!("{r}:{}", u8::from(*w)))
            .collect();
        format!("{};{}", self.prefix, past.join(","))
    }
    fn decode(text: &str) -> Option<Self> {
        let (prefix, past) = text.split_once(';')?;
        let past = past
            .split(',')
            .filter(|p| !p.is_empty())
            .map(|p| {
                let (r, w) = p.split_once(':')?;
                Some((r.parse().ok()?, w == "1"))
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            prefix: prefix.parse().ok()?,
            past,
        })
    }
}

/// The rows of `cols` values one wave of wide norm blocks holds on `dev`: the multiprocessors
/// times the blocks one of them holds, by threads and by shared memory.
/// `None` where the wide kernel does not take the row.
fn wave_rows(dev: &CudaDevice, cols: usize) -> Option<usize> {
    let info = dev.mmq_device_info().ok()?;
    let smem = cols as i64 * 4 + i64::from(WIDE_NORM_STATIC_SMEM);
    if cols < NORM_TREE as usize || smem > info.smpbo {
        return None;
    }
    let by_threads = i64::from(info.threads_per_sm) / i64::from(wide_block(dev, cols));
    let by_smem = info.smem_per_sm / smem;
    Some((i64::from(info.nsm) * by_threads.min(by_smem).max(1)) as usize)
}

/// The most rows the wide norm kernel is not slower than the narrow one at, timed.
/// Both kernels run at each power of two of rows and halfway past it, up to 4 waves of wide
/// blocks.
/// The wide kernel keeps the row counts up to the first where its median passes the narrow one.
/// The row counts between the last kept and that first one are then timed one by one.
fn timed_wide_rows(dev: &CudaDevice, cols: usize, wave: usize) -> Result<NormSwitch> {
    use crate::tensor::gpu_runtime::driver::PushKernelArg;
    let started = std::time::Instant::now();
    let most = 4 * wave;
    let rows: Vec<usize> = std::iter::successors(Some(1usize), |r| Some(r * 2))
        .take_while(|r| *r <= most)
        .flat_map(|r| [r, r + r / 2])
        .filter(|r| *r <= most)
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    let stream = dev.stream();
    let alloc = |n: usize| {
        stream
            .alloc_zeros::<f32>(n)
            .map_err(|e| Error(format!("norm timing buffer: {e:?}")))
    };
    let (x, w, y) = (alloc(most * cols)?, alloc(cols)?, alloc(most * cols)?);
    let (wide_fn, narrow_fn) = (
        dev.fused_fn("fused_rmsnorm_wide_f32")?,
        dev.fused_fn("fused_rmsnorm_f32")?,
    );
    let (eps, cols_i) = (1e-6f32, cols as i32);
    let (x, w, y) = (&x, &w, &y);
    // The medians of the wide and the narrow kernel at each of `counts`, and the rounds taken.
    let time = |counts: &[usize]| -> Result<(Vec<(f64, f64)>, usize)> {
        let mut runs: Vec<Box<dyn Fn() -> Result<()> + '_>> = Vec::new();
        for &r in counts {
            for (func, wide) in [(&wide_fn, true), (&narrow_fn, false)] {
                let cfg = row_norm_cfg(dev, r, cols, wide);
                allow_dynamic_shared(dev, func, cfg.shared_mem_bytes, WIDE_NORM_STATIC_SMEM)?;
                runs.push(Box::new(move || {
                    let mut b = stream.launch_builder(func);
                    b.arg(x).arg(w).arg(y).arg(&eps).arg(&cols_i);
                    unsafe { b.launch(cfg) }
                        .map(drop)
                        .map_err(|e| Error(format!("norm timing launch: {e:?}")))
                }));
            }
        }
        let t = crate::tensor::choice::timings(
            &runs,
            1,
            || Ok(()),
            || dev.synchronize(),
            |t| (0..counts.len()).all(|i| t.settled(2 * i, 2 * i + 1)),
        )?;
        let pairs = t.median.chunks(2).map(|p| (p[0], p[1])).collect();
        Ok((pairs, t.rounds))
    };
    // The last of `counts` in the run from the first where the wide kernel is not slower.
    let last_kept = |counts: &[usize], pairs: &[(f64, f64)]| {
        counts
            .iter()
            .zip(pairs)
            .take_while(|(_, (wide, narrow))| wide <= narrow)
            .last()
            .map(|(r, _)| *r)
    };
    let (coarse, rounds) = time(&rows)?;
    let mut kept = last_kept(&rows, &coarse).unwrap_or(0);
    // Every row count between the last kept and the first lost is timed apart.
    let lost = rows.iter().copied().find(|r| *r > kept);
    let gap: Vec<usize> = lost.map_or(Vec::new(), |l| (kept + 1..l).collect());
    if !gap.is_empty() {
        let (fine, _) = time(&gap)?;
        if let Some(r) = last_kept(&gap, &fine) {
            kept = r;
        }
    }
    let past: Vec<(usize, bool)> = rows
        .iter()
        .zip(&coarse)
        .filter(|(r, _)| **r > kept)
        .map(|(r, (wide, narrow))| (*r, wide <= narrow))
        .collect();
    let t_rounds = rounds;
    let medians: Vec<String> = coarse
        .iter()
        .map(|(a, b)| format!("{a:.1}/{b:.1}"))
        .collect();
    crate::tensor::choice::log_pick(
        "wide RMSNorm",
        &format!("rows of {cols}"),
        &format!("card {}", dev.ordinal()),
        &format!(
            "up to {kept} rows, then at {:?}",
            past.iter().filter(|p| p.1).map(|p| p.0).collect::<Vec<_>>()
        ),
        &format!(
            "medians wide/narrow at rows {rows:?}: {medians:?} us, {t_rounds} rounds, gap {:?} \
             timed apart, in {} ms",
            gap,
            started.elapsed().as_millis()
        ),
    );
    Ok(NormSwitch { prefix: kept, past })
}

/// Which RMSNorm kernel a launch of this shape takes: the wide one for up to
/// [`wide_norm_rows`] rows, and past them at the timed row counts where it was faster.
///
/// Declared once. The decode path launches through `rms_norm_f32` below and the tensor path
/// through the fused buffers.
pub fn wide_row_block(dev: &CudaDevice, rows: usize, cols: usize) -> bool {
    let Some(s) = norm_switch(dev, cols) else {
        return false;
    };
    rows <= s.prefix
        || s.past
            .iter()
            .rev()
            .find(|(r, _)| *r <= rows)
            .is_some_and(|(_, wide)| *wide)
}

/// The launch geometry a row-per-block norm takes, wide or narrow.
pub fn row_norm_cfg(dev: &CudaDevice, rows: usize, cols: usize, wide: bool) -> LaunchConfig {
    let (block, smem) = if wide {
        (wide_block(dev, cols), (cols as u32) * 4)
    } else {
        let b = row_block(cols);
        (b, b * 4)
    };
    LaunchConfig {
        grid_dim: (rows as u32, 1, 1),
        block_dim: (block, 1, 1),
        shared_mem_bytes: smem,
    }
}

/// [`row_norm_cfg`] for a wide launch of `func` on `dev`, with the shared memory it takes
/// allowed.
pub fn wide_norm_cfg(
    dev: &CudaDevice,
    func: &crate::tensor::gpu_runtime::driver::CudaFunction,
    rows: usize,
    cols: usize,
) -> Result<LaunchConfig> {
    let cfg = row_norm_cfg(dev, rows, cols, true);
    allow_dynamic_shared(dev, func, cfg.shared_mem_bytes, WIDE_NORM_STATIC_SMEM)?;
    Ok(cfg)
}

pub fn rms_norm_launch(dev: &CudaDevice, rows: usize, cols: usize) -> (&'static str, LaunchConfig) {
    let wide = wide_row_block(dev, rows, cols);
    let name = if wide {
        "fused_rmsnorm_wide_f32"
    } else {
        "fused_rmsnorm_f32"
    };
    (name, row_norm_cfg(dev, rows, cols, wide))
}

/// The same choice for the add+norm kernel, which reads its summed row back from global
/// memory in the narrow form.
pub fn add_rms_norm_launch(
    dev: &CudaDevice,
    rows: usize,
    cols: usize,
) -> (&'static str, LaunchConfig) {
    let wide = wide_row_block(dev, rows, cols);
    let name = if wide {
        "fused_add_rmsnorm_dual_wide_f32"
    } else {
        "fused_add_rmsnorm_dual_f32"
    };
    (name, row_norm_cfg(dev, rows, cols, wide))
}

/// Whether a decode row of `cols` values may leave its kernel already quantised for the
/// mat-vec that reads it: one row whose quantised form has no padding, on a card that reports
/// its buffer handouts (see [`prequant`]).
pub fn prequant_row(dev: &CudaDevice, rows: usize, cols: usize) -> bool {
    rows == 1
        && cols.is_multiple_of(crate::tensor::quantized::MATRIX_ROW_PADDING)
        && prequant::supported(dev.ordinal())
}

/// A buffer for the q8_1 form of one row of `cols` values.
pub fn alloc_q81(dev: &CudaDevice, cols: usize) -> Result<CudaSlice<u8>> {
    let stream = dev.stream();
    with_oom_retry(dev, "q8_1 row", || unsafe {
        stream.alloc::<u8>(cols / 32 * 36)
    })
}

/// Keeps `q81`, the quantised form of the `k` values in `buf`, for the mat-vec that reads `buf`.
pub fn stash_prequant(
    stream: &std::sync::Arc<crate::tensor::gpu_runtime::driver::CudaStream>,
    buf: &CudaSlice<f32>,
    k: usize,
    q81: CudaSlice<u8>,
) {
    use crate::tensor::gpu_runtime::driver::DevicePtr;
    let (ptr, _guard) = buf.device_ptr(stream);
    prequant::stash(ptr as usize, k, q81);
}

/// `fused_rmsnorm_f32` on a [rows, cols] device buffer.
pub fn rms_norm_f32(
    dev: &CudaDevice,
    x: &CudaSlice<f32>,
    w: &CudaSlice<f32>,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<CudaSlice<f32>> {
    let (kname, cfg) = rms_norm_launch(dev, rows, cols);
    let stream = dev.stream();
    let out = with_oom_retry(dev, "rms_norm", || unsafe {
        stream.alloc::<f32>(rows * cols)
    })?;
    let cols_i32 = cols as i32;
    if kname == "fused_rmsnorm_wide_f32" && prequant_row(dev, rows, cols) {
        // The row also leaves quantised, for the mat-vec that reads it.
        let func = dev.mmvq_fn("rmsnorm_wide_q8_1_f32")?;
        allow_dynamic_shared(dev, &func, cfg.shared_mem_bytes, WIDE_NORM_STATIC_SMEM)?;
        let q81 = alloc_q81(dev, cols)?;
        let mut b = stream.launch_builder(&func);
        b.arg(x);
        b.arg(w);
        b.arg(&out);
        b.arg(&q81);
        b.arg(&eps);
        b.arg(&cols_i32);
        unsafe { b.launch(cfg) }.map_err(|e| Error(format!("rms_norm q8_1 launch: {e}")))?;
        stash_prequant(&stream, &out, cols, q81);
        return Ok(out);
    }
    let func = dev.fused_fn(kname)?;
    allow_dynamic_shared(dev, &func, cfg.shared_mem_bytes, WIDE_NORM_STATIC_SMEM)?;
    let mut b = stream.launch_builder(&func);
    b.arg(x);
    b.arg(w);
    b.arg(&out);
    b.arg(&eps);
    b.arg(&cols_i32);
    unsafe { b.launch(cfg) }.map_err(|e| Error(format!("rms_norm launch: {e}")))?;
    Ok(out)
}

/// `fused_softmax_lastdim_bf16`: BF16 in, BF16 out, F32 arithmetic.
///
/// Bit-identical to `to_dtype(F32) -> softmax_lastdim_f32 -> to_dtype(BF16)`, which is
/// what the attention path did: widening bf16 is exact, the reductions and the exp are
/// the same f32 operations in the same order, and the single rounding at the end is the
/// one the final cast used to do. What it saves is the traffic - the score tile is the
/// largest buffer in a DiT forward and this drops two full passes over it and halves
/// the width of the rest.
pub fn softmax_lastdim_bf16(
    dev: &CudaDevice,
    x: &CudaSlice<half::bf16>,
    rows: usize,
    cols: usize,
) -> Result<CudaSlice<half::bf16>> {
    let func = dev.fused_fn("fused_softmax_lastdim_bf16")?;
    let stream = dev.stream();
    let out = with_oom_retry(dev, "softmax_bf16", || unsafe {
        stream.alloc::<half::bf16>(rows * cols)
    })?;
    let block = row_block(cols);
    let cfg = LaunchConfig {
        grid_dim: (rows as u32, 1, 1),
        block_dim: (block, 1, 1),
        shared_mem_bytes: block * 4,
    };
    let cols_i32 = cols as i32;
    let mut b = stream.launch_builder(&func);
    b.arg(x);
    b.arg(&out);
    b.arg(&cols_i32);
    unsafe { b.launch(cfg) }.map_err(|e| Error(format!("softmax bf16 launch: {e}")))?;
    Ok(out)
}

/// `fused_softmax_lastdim_f32` on a [rows, cols] device buffer.
pub fn softmax_lastdim_f32(
    dev: &CudaDevice,
    x: &CudaSlice<f32>,
    rows: usize,
    cols: usize,
) -> Result<CudaSlice<f32>> {
    let func = dev.fused_fn("fused_softmax_lastdim_f32")?;
    let stream = dev.stream();
    let out = with_oom_retry(dev, "softmax", || unsafe {
        stream.alloc::<f32>(rows * cols)
    })?;
    let block = row_block(cols);
    let cfg = LaunchConfig {
        grid_dim: (rows as u32, 1, 1),
        block_dim: (block, 1, 1),
        shared_mem_bytes: block * 4,
    };
    let cols_i32 = cols as i32;
    let mut b = stream.launch_builder(&func);
    b.arg(x);
    b.arg(&out);
    b.arg(&cols_i32);
    unsafe { b.launch(cfg) }.map_err(|e| Error(format!("softmax launch: {e}")))?;
    Ok(out)
}

// --- Quantized GEMV: the mmvq kernels on native storage ----

#[cfg(test)]
mod prequant_tests {
    use super::*;

    /// The q8_1 rows a norm kernel leaves for the mat-vec carry the codes and pairs the quantise
    /// kernel writes from the same normed rows, value for value.
    #[test]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
    fn a_norm_kernel_quantises_its_rows_as_the_quantise_kernel() {
        let Ok(device) = crate::tensor::Device::new_cuda(0) else {
            eprintln!("no card: the kernels run on a card only");
            return;
        };
        let dev = device.as_cuda_device().unwrap().native().clone();
        let stream = dev.stream().clone();
        let (rows, cols) = (512usize, 4096usize);
        let x: Vec<f32> = (0..rows * cols)
            .map(|i| (i as f32 * 0.618_034).sin() * 3.0 + ((i / cols) as f32 * 0.37).cos())
            .collect();
        let w: Vec<f32> = (0..cols)
            .map(|i| 0.5 + (i as f32 * 0.11).sin().abs())
            .collect();
        let x_dev = stream.clone_htod(&x).unwrap();
        let w_dev = stream.clone_htod(&w).unwrap();
        let out = unsafe { stream.alloc::<f32>(rows * cols) }.unwrap();
        let q81 = unsafe { stream.alloc::<u8>(rows * cols / 32 * 36) }.unwrap();
        let func = dev.mmvq_fn("rmsnorm_wide_q8_1_f32").unwrap();
        let (eps, cols_i32) = (1e-6f32, cols as i32);
        let mut b = stream.launch_builder(&func);
        b.arg(&x_dev);
        b.arg(&w_dev);
        b.arg(&out);
        b.arg(&q81);
        b.arg(&eps);
        b.arg(&cols_i32);
        unsafe { b.launch(wide_norm_cfg(&dev, &func, rows, cols).unwrap()) }.unwrap();
        let plain = crate::tensor::cuda::quantize_q8_1_rows(&dev, &out, cols, rows).unwrap();
        let (fused, plain) = (
            stream.clone_dtoh(&q81).unwrap(),
            stream.clone_dtoh(&plain).unwrap(),
        );
        dev.synchronize().unwrap();
        // A block is 36 bytes: the pair of the scale and the sum, then the 32 codes.
        let differing: Vec<String> = fused
            .iter()
            .zip(&plain)
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .map(|(at, (a, b))| format!("block {} byte {}: {a} for {b}", at / 36, at % 36))
            .collect();
        assert!(
            differing.is_empty(),
            "{} of {} bytes differ from the quantise kernel's: {}",
            differing.len(),
            fused.len(),
            differing.join(", ")
        );
    }
}
