//! Split out of the parent module; see its header for what this file is part of.
//!
//! `use super::*` keeps the names its items referred to before the split in reach.

use super::*;

/// Emergency VRAM reclaim for one device, called between an allocation OOM
/// and its single retry: drop the static quantized-GEMM workspaces (held
/// CudaSlices pin pool memory), drain the stream so pending frees land in
/// the pool, then trim the default mempool (saving/restoring the release
/// threshold so graph-capture mode's u64::MAX setting survives).
///
/// LOCKING INVARIANT: this runs on the OOM'd thread ITSELF, potentially
/// inside a forward that still holds a workspace mutex (mmq_forward keeps
/// its guard across kernel setup). Every lock this function - or anything
/// it calls - acquires MUST be try_lock-with-skip, never a blocking lock:
/// a blocking acquire of a mutex the caller holds is a self-deadlock that
/// freezes the entire server (an incident: a Flux OOM inside MMQ
/// wedged the process for two hours). Skipping a contended workspace is
/// also semantically required - the holder is using it.
pub fn reclaim_pool(dev: &CudaDevice) {
    emergency_reclaim(dev)
}

/// Gives back the scratch of the card that ran out, and its pool's free blocks.
/// A graph that recorded a scratch keeps it; the other cards keep theirs.
pub(super) fn emergency_reclaim(dev: &CudaDevice) {
    let ordinal = dev.ordinal();
    let _ = crate::tensor::quantized::fast_mmvq::release_workspaces_of(ordinal);
    let _ = crate::tensor::quantized::release_mmq_workspaces_of(ordinal);
    let _ = super::quant::release_dequant_scratch_of(ordinal);
    // A graph another thread records on the card would be invalidated by the wait and the trim.
    dev.outside_recordings(|| {
        let _ = dev.stream().synchronize();
        trim_pool(ordinal);
    });
}

/// Gives the device's default memory pool back every block it holds free, so memory the pool
/// cached for transients is available to a graph's allocations and to other allocators.
pub fn trim_pool(ordinal: usize) {
    trim_pool_to(ordinal, 0);
    trim_kept_pool(ordinal);
}

/// Gives the device's default memory pool back the blocks it holds free until it reserves `keep`
/// bytes or holds no free block.
pub fn trim_pool_to(ordinal: usize, keep: u64) {
    unsafe {
        use crate::tensor::gpu_runtime::driver::sys::{
            cuDeviceGetDefaultMemPool, cuMemPoolGetAttribute, cuMemPoolSetAttribute,
            cuMemPoolTrimTo, cudaError_enum, CUmemPool_attribute, CUmemoryPool,
        };
        let ordinal = ordinal as i32;
        let mut pool: CUmemoryPool = std::ptr::null_mut();
        if cuDeviceGetDefaultMemPool(&mut pool, ordinal) != cudaError_enum::CUDA_SUCCESS
            || pool.is_null()
        {
            return;
        }
        let mut threshold: u64 = 0;
        let _ = cuMemPoolGetAttribute(
            pool,
            CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
            &mut threshold as *mut u64 as *mut std::ffi::c_void,
        );
        let zero: u64 = 0;
        let _ = cuMemPoolSetAttribute(
            pool,
            CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
            &zero as *const u64 as *mut std::ffi::c_void,
        );
        let _ = cuMemPoolTrimTo(pool, keep as usize);
        let _ = cuMemPoolSetAttribute(
            pool,
            CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
            &threshold as *const u64 as *mut std::ffi::c_void,
        );
    }
}

thread_local! {
    static KEEPING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While it lives, the card buffers this thread makes come from the pool of kept data of their
/// card.
///
/// The pool of kept data holds the buffers that outlive a pass: the caches of a conversation.
/// The default pool then holds a pass's transients alone, and a trim gives back all it keeps.
pub struct Keeping(bool);

impl Keeping {
    /// Starts taking this thread's card buffers from the pools of kept data.
    pub fn on() -> Self {
        Self(KEEPING.with(|k| k.replace(true)))
    }
}

impl Drop for Keeping {
    fn drop(&mut self) {
        KEEPING.with(|k| k.set(self.0));
    }
}

/// The pools of kept data made so far, by card ordinal.
fn kept_pools() -> std::sync::MutexGuard<'static, std::collections::HashMap<usize, usize>> {
    static POOLS: OnceLock<std::sync::Mutex<std::collections::HashMap<usize, usize>>> =
        OnceLock::new();
    POOLS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// The pool of kept data of card `ordinal`, made on first use.
fn kept_pool(
    ordinal: usize,
) -> std::result::Result<
    crate::tensor::gpu_runtime::driver::sys::CUmemoryPool,
    crate::tensor::gpu_runtime::driver::DriverError,
> {
    use crate::tensor::gpu_runtime::driver::{sys, DriverError};
    let mut pools = kept_pools();
    if let Some(&p) = pools.get(&ordinal) {
        return Ok(p as sys::CUmemoryPool);
    }
    let mut props: sys::CUmemPoolProps = unsafe { std::mem::zeroed() };
    props.allocType = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
    props.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
    props.location.id = ordinal as i32;
    let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
    let r = unsafe { sys::cuMemPoolCreate(&mut pool, &props) };
    if r != sys::CUresult::CUDA_SUCCESS {
        return Err(DriverError(r));
    }
    pools.insert(ordinal, pool as usize);
    Ok(pool)
}

/// Destroys the pool of kept data of card `ordinal`; the next kept buffer makes a new one.
pub fn release_kept_pool(ordinal: usize) {
    if let Some(p) = kept_pools().remove(&ordinal) {
        let _ = unsafe {
            crate::tensor::gpu_runtime::driver::sys::cuMemPoolDestroy(
                p as crate::tensor::gpu_runtime::driver::sys::CUmemoryPool,
            )
        };
    }
}

/// Gives card `ordinal` the free blocks its pool of kept data holds.
fn trim_kept_pool(ordinal: usize) {
    if let Some(&p) = kept_pools().get(&ordinal) {
        let _ = unsafe {
            crate::tensor::gpu_runtime::driver::sys::cuMemPoolTrimTo(
                p as crate::tensor::gpu_runtime::driver::sys::CUmemoryPool,
                0,
            )
        };
    }
}

/// `bytes` bytes from the pool of kept data of `dev`, zeroed when `zeroed` is set.
/// `None` outside a [`Keeping`], for no bytes, and on a card without a stream-ordered allocator.
fn kept_bytes(
    dev: &CudaDevice,
    bytes: usize,
    zeroed: bool,
) -> Option<
    std::result::Result<
        crate::tensor::gpu_runtime::driver::sys::CUdeviceptr,
        crate::tensor::gpu_runtime::driver::DriverError,
    >,
> {
    use crate::tensor::gpu_runtime::driver::{sys, DriverError};
    if !KEEPING.with(|k| k.get()) || bytes == 0 || !dev.context().has_async_alloc() {
        return None;
    }
    // The pools of kept data run on the cards NVIDIA's runtime drives; another card's buffers
    // come from its stream as before.
    if !crate::tensor::gpu_runtime::is_nvidia_ordinal(dev.ordinal()) {
        return None;
    }
    let made = || {
        let pool = kept_pool(dev.ordinal())?;
        dev.context().bind_to_thread()?;
        let stream = dev.stream().cu_stream();
        let mut ptr: sys::CUdeviceptr = 0;
        let mut r = unsafe { sys::cuMemAllocFromPoolAsync(&mut ptr, bytes, pool, stream) };
        // The default pool's free blocks serve no other pool: once the queued work freed them,
        // they go back to the card first.
        if r == sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY && !stream_capturing(dev) {
            let _ = dev.stream().synchronize();
            trim_pool_to(dev.ordinal(), 0);
            r = unsafe { sys::cuMemAllocFromPoolAsync(&mut ptr, bytes, pool, stream) };
        }
        if r != sys::CUresult::CUDA_SUCCESS {
            return Err(DriverError(r));
        }
        if zeroed {
            let r = unsafe { sys::cuMemsetD8Async(ptr, 0, bytes, stream) };
            if r != sys::CUresult::CUDA_SUCCESS {
                let _ = unsafe { sys::cuMemFreeAsync(ptr, stream) };
                return Err(DriverError(r));
            }
        }
        Ok(ptr)
    };
    Some(made())
}

/// A zeroed array of `len` elements on `dev`, from its pool of kept data inside a [`Keeping`].
pub(crate) fn card_zeros<
    T: crate::tensor::gpu_runtime::driver::DeviceRepr
        + crate::tensor::gpu_runtime::driver::ValidAsZeroBits,
>(
    dev: &CudaDevice,
    len: usize,
) -> std::result::Result<
    crate::tensor::gpu_runtime::driver::CudaSlice<T>,
    crate::tensor::gpu_runtime::driver::DriverError,
> {
    match kept_bytes(dev, len * std::mem::size_of::<T>(), true) {
        Some(ptr) => Ok(unsafe { dev.stream().upgrade_device_ptr::<T>(ptr?, len) }),
        // MEMORY: bounded by its caller: the `len` elements it asks for.
        None => dev.stream().alloc_zeros(len),
    }
}

/// An array of `len` elements on `dev` left as the card holds it, from its pool of kept data
/// inside a [`Keeping`].
///
/// # Safety
/// Every element must be written before it is read.
pub(crate) unsafe fn card_uninit<T: crate::tensor::gpu_runtime::driver::DeviceRepr>(
    dev: &CudaDevice,
    len: usize,
) -> std::result::Result<
    crate::tensor::gpu_runtime::driver::CudaSlice<T>,
    crate::tensor::gpu_runtime::driver::DriverError,
> {
    match kept_bytes(dev, len * std::mem::size_of::<T>(), false) {
        Some(ptr) => Ok(unsafe { dev.stream().upgrade_device_ptr::<T>(ptr?, len) }),
        // MEMORY: bounded by its caller: the `len` elements it asks for.
        None => unsafe { dev.stream().alloc(len) },
    }
}

/// The device's default memory pool, when it has one.
fn default_pool(ordinal: usize) -> Option<crate::tensor::gpu_runtime::driver::sys::CUmemoryPool> {
    use crate::tensor::gpu_runtime::driver::sys::{
        cuDeviceGetDefaultMemPool, cudaError_enum, CUmemoryPool,
    };
    let mut pool: CUmemoryPool = std::ptr::null_mut();
    let ok = unsafe { cuDeviceGetDefaultMemPool(&mut pool, ordinal as i32) };
    (ok == cudaError_enum::CUDA_SUCCESS && !pool.is_null()).then_some(pool)
}

/// How many measures of a default pool's peak were started, by every user of the process: a
/// measure another started meanwhile reset the peak the first one reads.
pub fn pool_marks() -> u64 {
    POOL_MARKS.load(std::sync::atomic::Ordering::Acquire)
}

static POOL_MARKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Starts a measure of the default pool's peak use on `ordinal`: the peak is set to what the
/// pool holds now, which is returned.
pub fn pool_mark(ordinal: usize) -> u64 {
    POOL_MARKS.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    use crate::tensor::gpu_runtime::driver::sys::{
        cuMemPoolGetAttribute, cuMemPoolSetAttribute, CUmemPool_attribute,
    };
    let Some(pool) = default_pool(ordinal) else {
        return 0;
    };
    let mut used: u64 = 0;
    unsafe {
        let _ = cuMemPoolGetAttribute(
            pool,
            CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
            &mut used as *mut u64 as *mut std::ffi::c_void,
        );
        // The driver accepts only zero for the peak, which it then raises to the current use.
        let zero: u64 = 0;
        let _ = cuMemPoolSetAttribute(
            pool,
            CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_HIGH,
            &zero as *const u64 as *mut std::ffi::c_void,
        );
    }
    used
}

/// Starts a measure of what the default pool on `ordinal` reserves from the card at most: the
/// peak is set to what it reserves now, which is returned.
pub fn pool_reserved_mark(ordinal: usize) -> u64 {
    use crate::tensor::gpu_runtime::driver::sys::{
        cuMemPoolGetAttribute, cuMemPoolSetAttribute, CUmemPool_attribute,
    };
    let Some(pool) = default_pool(ordinal) else {
        return 0;
    };
    let mut reserved: u64 = 0;
    unsafe {
        let _ = cuMemPoolGetAttribute(
            pool,
            CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT,
            &mut reserved as *mut u64 as *mut std::ffi::c_void,
        );
        // The driver accepts only zero for the peak, which it then raises to what it reserves.
        let zero: u64 = 0;
        let _ = cuMemPoolSetAttribute(
            pool,
            CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH,
            &zero as *const u64 as *mut std::ffi::c_void,
        );
    }
    reserved
}

/// The most the default pool on `ordinal` has reserved from the card since
/// [`pool_reserved_mark`].
pub fn pool_reserved_peak(ordinal: usize) -> u64 {
    use crate::tensor::gpu_runtime::driver::sys::{cuMemPoolGetAttribute, CUmemPool_attribute};
    let Some(pool) = default_pool(ordinal) else {
        return 0;
    };
    let mut high: u64 = 0;
    unsafe {
        let _ = cuMemPoolGetAttribute(
            pool,
            CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH,
            &mut high as *mut u64 as *mut std::ffi::c_void,
        );
    }
    high
}

/// What the default pool on `ordinal` reserves from the card and what of it is in use.
///
/// The reserved bytes not in use serve the pool's next allocations.
/// The driver's free count does not include them.
pub fn pool_use(ordinal: usize) -> (u64, u64) {
    use crate::tensor::gpu_runtime::driver::sys::{cuMemPoolGetAttribute, CUmemPool_attribute};
    let Some(pool) = default_pool(ordinal) else {
        return (0, 0);
    };
    let (mut reserved, mut used): (u64, u64) = (0, 0);
    unsafe {
        let _ = cuMemPoolGetAttribute(
            pool,
            CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT,
            &mut reserved as *mut u64 as *mut std::ffi::c_void,
        );
        let _ = cuMemPoolGetAttribute(
            pool,
            CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
            &mut used as *mut u64 as *mut std::ffi::c_void,
        );
    }
    (reserved, used)
}

/// The memory the recorded graphs of `ordinal` hold: in use, reserved, and their peaks since the
/// device last reset them.
pub fn graph_mem(ordinal: usize) -> [u64; 4] {
    use crate::tensor::gpu_runtime::driver::sys::{
        cuDeviceGetGraphMemAttribute, CUgraphMem_attribute as A,
    };
    let mut out = [0u64; 4];
    let Ok(dev) = crate::tensor::gpu_runtime::driver::result::device::get(ordinal as i32) else {
        return out;
    };
    for (o, a) in out.iter_mut().zip([
        A::CU_GRAPH_MEM_ATTR_USED_MEM_CURRENT,
        A::CU_GRAPH_MEM_ATTR_RESERVED_MEM_CURRENT,
        A::CU_GRAPH_MEM_ATTR_USED_MEM_HIGH,
        A::CU_GRAPH_MEM_ATTR_RESERVED_MEM_HIGH,
    ]) {
        unsafe {
            let _ = cuDeviceGetGraphMemAttribute(dev, a, o as *mut u64 as *mut std::ffi::c_void);
        }
    }
    out
}

/// The most the default pool on `ordinal` has held in use since [`pool_mark`].
pub fn pool_peak(ordinal: usize) -> u64 {
    use crate::tensor::gpu_runtime::driver::sys::{cuMemPoolGetAttribute, CUmemPool_attribute};
    let Some(pool) = default_pool(ordinal) else {
        return 0;
    };
    let mut high: u64 = 0;
    unsafe {
        let _ = cuMemPoolGetAttribute(
            pool,
            CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_HIGH,
            &mut high as *mut u64 as *mut std::ffi::c_void,
        );
    }
    high
}

/// Whether the device's stream is inside a CUDA-graph capture (reclaim's
/// synchronize would abort the capture - skip the retry path then).
pub(super) fn stream_capturing(dev: &CudaDevice) -> bool {
    unsafe {
        use crate::tensor::gpu_runtime::driver::sys::{cuStreamIsCapturing, CUstreamCaptureStatus};
        let mut status = CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
        let _ = cuStreamIsCapturing(dev.stream().cu_stream(), &mut status);
        status != CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
    }
}

/// The call stack as text, when RUST_LIB_BACKTRACE asks for it, ready to append to an error
/// message; empty otherwise.
pub(crate) fn stack_note() -> String {
    let stack = std::backtrace::Backtrace::capture();
    match stack.status() {
        std::backtrace::BacktraceStatus::Captured => format!("\n{stack}"),
        _ => String::new(),
    }
}

/// The callers a backtrace names above the tensor substrate: the server's own functions,
/// innermost first.
fn oom_callers(stack: &str) -> Vec<String> {
    stack
        .lines()
        .filter_map(|l| {
            let (index, name) = l.trim_start().split_once(": ")?;
            index.parse::<usize>().ok()?;
            Some(name.trim())
        })
        .filter(|name| name.contains("loken::") && !name.contains("loken::tensor::"))
        .map(str::to_owned)
        .collect()
}

/// Run a device allocation with one reclaim-and-retry on OOM. Every
/// storage-level allocation funnels through this so a transient landing on
/// a pool full of freed-but-retained memory degrades to a warn + retry
/// instead of a hard failure.
pub(crate) fn with_oom_retry<T>(
    dev: &CudaDevice,
    ctx: &str,
    mut f: impl FnMut() -> std::result::Result<T, crate::tensor::gpu_runtime::driver::DriverError>,
) -> Result<T> {
    match f() {
        Ok(v) => Ok(v),
        Err(e)
            if e.0
                == crate::tensor::gpu_runtime::driver::sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY
                && !stream_capturing(dev) =>
        {
            // The callers name the allocation that did not fit.
            let stack = std::backtrace::Backtrace::force_capture().to_string();
            // PLACEMENT-EXEMPT: read only to say in the warning below how full the card was.
            let free = dev.context().mem_get_info().map_or_else(
                |_| String::new(),
                |(free, total)| format!(" ({} of {} MB free)", free >> 20, total >> 20),
            );
            tracing::warn!(
                "cuda OOM in {ctx} on GPU{}{free}; reclaiming pool and retrying once; from {}",
                dev.ordinal(),
                oom_callers(&stack).join(" < ")
            );
            emergency_reclaim(dev);
            f().map_err(|e2| {
                crate::tensor::oom_notes::note_card_oom(dev.ordinal());
                alloc_err(ctx, e2)
            })
        }
        Err(e) => Err(alloc_err(ctx, e)),
    }
}

/// Map a cuBLAS error into a substrate `Error`, tagging the memory-pressure
/// class (`ALLOC_FAILED`, `NOT_INITIALIZED` - a failed workspace/handle
/// allocation) with the stable `[oom]` marker so `Error::is_oom()` routes the
/// op through the reclaim/retry + CPU-bounce nets instead of failing the
/// request. `INTERNAL_ERROR` is deliberately NOT in the class: it can leave
/// the CUDA context poisoned (every later launch fails), so "recovering" from
/// it mid-graph only defers a worse failure - it must surface as fatal.
pub(crate) fn cublas_err(
    ctx: &str,
    e: crate::tensor::gpu_runtime::cublas::result::CublasError,
) -> Error {
    use crate::tensor::gpu_runtime::cublas::sys::cublasStatus_t as S;
    match e.0 {
        S::CUBLAS_STATUS_ALLOC_FAILED | S::CUBLAS_STATUS_NOT_INITIALIZED => {
            Error(format!("[oom] cublas {ctx}: {e:?}"))
        }
        _ => Error(format!("cublas {ctx}: {e:?}")),
    }
}

/// A CUDA device handle: primary context + its default stream.
pub struct CudaDevice {
    pub(super) ctx: Arc<CudaContext>,
    pub(super) stream: Arc<CudaStream>,
    pub(super) ordinal: usize,
    /// The production fused-kernel module (NVRTC-compiled once per device).
    pub(super) fused_module: OnceLock<Arc<CudaModule>>,
    /// Native elementwise kernels (small ops with no production equivalent).
    pub(super) elementwise_module: OnceLock<Arc<CudaModule>>,
    /// The cuBLAS handle of the card's stream and the workspace of every handle of the card,
    /// made at the first call.
    /// A lease that asks for a larger workspace puts a new set in its place.
    pub(super) blas: std::sync::Mutex<Option<Arc<BlasSet>>>,
    /// The production mmvq quantized-GEMV module (same PTX the live decode
    /// path compiles from cuda/mmvq_gguf.cu).
    pub(super) mmvq_module: OnceLock<Arc<CudaModule>>,
    /// The full relocated quantized.cu module (KV-staging quantize kernels +
    /// dequant; compat shim).
    pub(super) quantized_module: OnceLock<Arc<CudaModule>>,
    /// The quantized module's functions already looked up, by name: a lookup takes the context and
    /// a driver call, and a kernel launched per projection would pay it every time.
    pub(super) quantized_fns: std::sync::Mutex<std::collections::HashMap<String, CudaFunction>>,
    /// Functions of the elementwise, fused and mmvq modules, looked up in the driver once.
    pub(super) module_fns: std::sync::Mutex<std::collections::HashMap<String, CudaFunction>>,
    /// Device attributes for the tiled quantized-matmul dispatch.
    pub(super) mmq_info: OnceLock<MmqDeviceInfo>,
    /// Generic NVRTC custom-module cache keyed by module name (compat
    /// `get_or_load_custom_func` - same per-device-once semantics as the
    /// fork's custom_modules map).
    pub(super) custom_modules: std::sync::Mutex<std::collections::HashMap<String, Arc<CudaModule>>>,
    /// Cached secondary stream for overlap (cuda_ext::fork_stream - one alt
    /// stream per device, lazily created and reused).
    pub(super) alt_stream: OnceLock<Arc<CudaStream>>,
    /// The pool's reservation chunk, measured the first time it can be (see
    /// [`CudaDevice::pool_chunk`]). Zero until then, so a measurement that could not be
    /// taken is retried rather than remembered as an answer.
    pub(super) pool_chunk: std::sync::atomic::AtomicU64,
    /// Marks this device's queued work so another device's stream can wait for it.
    /// One per device and re-recorded in place: a boundary crossing happens once per
    /// token, and creating a driver object that often is a cost on the hot path.
    pub(super) xfer_event: OnceLock<CudaEvent>,
    /// The graph recording of this card (see `begin_capture`).
    pub(super) recording: Recording,
}

/// A cuBLAS workspace allocated for a card, freed when the last holder of its [`BlasSet`] drops
/// it.
pub struct PinnedBlas {
    ctx: Arc<CudaContext>,
    ptr: u64,
    bytes: usize,
}

impl Drop for PinnedBlas {
    fn drop(&mut self) {
        use crate::tensor::gpu_runtime::driver::result::free_sync;
        if self.ctx.bind_to_thread().is_ok() {
            let _ = unsafe { free_sync(self.ptr) };
        }
    }
}

/// A cuBLAS handle on a card's stream and the workspace every handle of the card uses with it.
///
/// The handle keeps this workspace for its whole life: a larger workspace comes with a new set.
/// The set lives while the card holds it, a call holds it or a graph that recorded it lives.
/// The handle goes before the workspace: its destruction waits for the work queued on the card.
pub struct BlasSet {
    handle: crate::tensor::gpu_runtime::cublas::CudaBlas,
    workspace: PinnedBlas,
}

/// A cuBLAS handle of a card, held for the calls made with it.
///
/// The card's handle holds its [`BlasSet`], so a set a larger one replaced lives until the calls
/// made with it are queued.
/// A recording handle belongs to the thread that records on the card.
pub enum BlasCall<'a> {
    Card(Arc<BlasSet>),
    Recording(&'a crate::tensor::gpu_runtime::cublas::CudaBlas),
}

impl std::ops::Deref for BlasCall<'_> {
    type Target = crate::tensor::gpu_runtime::cublas::CudaBlas;
    fn deref(&self) -> &Self::Target {
        match self {
            BlasCall::Card(set) => &set.handle,
            BlasCall::Recording(blas) => blas,
        }
    }
}

/// A cuBLAS workspace of at least the bytes a caller asked for on a card.
/// The card keeps it until its context is released.
pub struct BlasLease(());

/// The workspace cuBLAS recommends a caller give a handle: 32 MiB from compute capability 9.0
/// on, 4 MiB below.
fn recommended_blas_workspace(cc: i32) -> usize {
    if cc >= 900 {
        32 << 20
    } else {
        4 << 20
    }
}

/// Sets `ws` of `bytes` as the workspace of `blas`.
fn set_blas_workspace(
    blas: &crate::tensor::gpu_runtime::cublas::CudaBlas,
    ws: u64,
    bytes: usize,
) -> Result<()> {
    use crate::tensor::gpu_runtime::cublas::sys::cublasSetWorkspace_v2;
    unsafe { cublasSetWorkspace_v2(*blas.handle(), ws as *mut std::ffi::c_void, bytes) }
        .result()
        .map_err(|e| cublas_err("set workspace", e))
}

/// Compute capability / SM count / opt-in smem / warp size - what the MMQ
/// launchers select tile configurations on.
#[derive(Clone, Copy, Debug)]
pub struct MmqDeviceInfo {
    pub cc: i32,
    pub nsm: i32,
    pub smpbo: i64,
    pub warp_size: i32,
    /// Threads one multiprocessor holds resident at once.
    pub threads_per_sm: i32,
    /// Threads one block holds.
    pub max_threads_per_block: i32,
    /// Bytes of shared memory a block takes without asking for more.
    pub smem_per_block: i64,
    /// Bytes of shared memory one multiprocessor holds.
    pub smem_per_sm: i64,
    /// Bytes of the card's second-level cache.
    pub l2_bytes: i64,
}

/// Lets launches of `func` on `dev` take `bytes` of dynamic shared memory beside
/// `static_bytes` of static shared memory, up to the card's opt-in limit.
/// A total within what a block takes without asking changes nothing.
/// An AMD card gives a block its whole local memory without asking.
pub fn allow_dynamic_shared(
    dev: &CudaDevice,
    func: &crate::tensor::gpu_runtime::driver::CudaFunction,
    bytes: u32,
    static_bytes: u32,
) -> Result<()> {
    let info = dev.mmq_device_info()?;
    if i64::from(bytes) + i64::from(static_bytes) <= info.smem_per_block || !dev.is_nvidia() {
        return Ok(());
    }
    #[cfg(all(feature = "cuda", not(feature = "rocm")))]
    let set = func.set_attribute(
        crate::tensor::gpu_runtime::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
        bytes as i32,
    );
    #[cfg(all(feature = "cuda", feature = "rocm"))]
    let set = func.allow_dynamic_shared(bytes);
    #[cfg(not(feature = "cuda"))]
    let set: std::result::Result<(), crate::tensor::gpu_runtime::driver::DriverError> = {
        let _ = func;
        Ok(())
    };
    set.map_err(|e| Error(format!("dynamic shared memory of {bytes} bytes: {e:?}")))
}

/// The card's name and its driver's version: the device a kept kernel pick is keyed on.
/// A NVIDIA card gives the CUDA version its driver supports, an AMD card the version of the
/// kernel driver.
pub fn pick_identity(dev: &CudaDevice) -> crate::tensor::choice::PickDevice {
    static IDS: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<usize, crate::tensor::choice::PickDevice>>,
    > = std::sync::OnceLock::new();
    let mut ids = IDS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    ids.entry(dev.ordinal())
        .or_insert_with(|| crate::tensor::choice::PickDevice {
            card: dev
                .context()
                .name()
                .unwrap_or_else(|_| "unnamed card".into()),
            driver: match dev.is_nvidia() {
                true => nvidia_driver(),
                false => std::fs::read_to_string("/sys/module/amdgpu/version")
                    .map(|v| format!("amdgpu {}", v.trim()))
                    .unwrap_or_else(|_| "amdgpu".into()),
            },
        })
        .clone()
}

/// The CUDA version the NVIDIA driver supports.
fn nvidia_driver() -> String {
    #[cfg(feature = "cuda")]
    {
        let mut version = 0;
        if unsafe { cudarc::driver::sys::cuDriverGetVersion(&mut version) }
            == cudarc::driver::sys::CUresult::CUDA_SUCCESS
        {
            return format!("cuda driver {version}");
        }
    }
    "cuda driver".into()
}

impl MmqDeviceInfo {
    /// Warps the whole card holds resident at once.
    pub fn resident_warps(&self) -> usize {
        self.nsm.max(1) as usize * (self.threads_per_sm / self.warp_size.max(1)).max(1) as usize
    }
}

impl std::fmt::Debug for CudaDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CudaDevice({})", self.ordinal)
    }
}

/// The cards this process has opened, behind one lock that orders opening a card against
/// releasing it.
#[derive(Default)]
struct Cards {
    /// The device every caller of [`CudaDevice::get`] shares, by ordinal, while anyone holds it:
    /// one stream per card, since two instances of a card run on two unordered streams.
    shared: std::collections::HashMap<usize, std::sync::Weak<CudaDevice>>,
    /// Every device opened, by ordinal, with its context: a card is released only once all of
    /// them are gone.
    opened: Vec<(
        usize,
        std::sync::Weak<CudaDevice>,
        std::sync::Weak<CudaContext>,
    )>,
    /// How many times each card has been released.
    releases: std::collections::HashMap<usize, u64>,
}

/// What the driver of card `ordinal` has free for an allocation, read through a context this
/// process holds open on it; `None` when it holds none.
pub fn driver_free(ordinal: usize) -> Option<u64> {
    let ctx = cards()
        .opened
        .iter()
        .filter(|(o, _, _)| *o == ordinal)
        .find_map(|(_, _, c)| c.upgrade())?;
    // PLACEMENT-EXEMPT: the substrate's reading itself; its callers read through `place/`.
    let (free, _) = ctx.mem_get_info().ok()?;
    Some(free as u64)
}

fn cards() -> std::sync::MutexGuard<'static, Cards> {
    static CARDS: OnceLock<std::sync::Mutex<Cards>> = OnceLock::new();
    CARDS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// The shared device whose stream `stream` is.
pub(super) fn shared_card_of(stream: &Arc<CudaStream>) -> Option<Arc<CudaDevice>> {
    cards()
        .shared
        .values()
        .filter_map(std::sync::Weak::upgrade)
        .find(|d| Arc::ptr_eq(&d.stream, stream))
}

/// Runs `f` while no thread records a graph on card `ordinal`, see
/// [`CudaDevice::outside_recordings`]. A card no model holds records nothing.
pub fn outside_recordings_on<R>(ordinal: usize, f: impl FnOnce() -> R) -> R {
    let card = cards()
        .shared
        .get(&ordinal)
        .and_then(std::sync::Weak::upgrade);
    match card {
        Some(card) => card.outside_recordings(f),
        None => f(),
    }
}

/// How many times card `ordinal` has been released: a figure kept about the card's context is
/// stale once this moves.
pub fn card_releases(ordinal: usize) -> u64 {
    cards().releases.get(&ordinal).copied().unwrap_or(0)
}

/// Whether card `ordinal` has a primary context in this process.
pub fn card_context_active(ordinal: usize) -> bool {
    use crate::tensor::gpu_runtime::driver::{result, sys};
    let Ok(dev) = result::device::get(ordinal as i32) else {
        return false;
    };
    let (mut flags, mut active) = (0u32, 0i32);
    let ok = unsafe { sys::cuDevicePrimaryCtxGetState(dev, &mut flags, &mut active) };
    ok == sys::cudaError_enum::CUDA_SUCCESS && active != 0
}

/// What a process-wide cache of card tensors registers: it drops what it holds on card
/// `ordinal`.
///
/// A dropped entry is built again by its next user.
pub type CardCachePurge = fn(usize);

fn card_cache_purges() -> std::sync::MutexGuard<'static, Vec<CardCachePurge>> {
    static PURGES: std::sync::Mutex<Vec<CardCachePurge>> = std::sync::Mutex::new(Vec::new());
    PURGES.lock().unwrap_or_else(|e| e.into_inner())
}

/// Registers `purge`, the drop of what a process-wide cache holds on a card.
///
/// A tensor the cache holds holds its card open.
/// [`release_idle_cards`] runs every registered purge first, so the cache keeps no card open
/// once the models that used it are gone.
pub fn register_card_cache(purge: CardCachePurge) {
    let mut purges = card_cache_purges();
    if !purges.iter().any(|p| std::ptr::fn_addr_eq(*p, purge)) {
        purges.push(purge);
    }
}

/// Releases every card nothing in the process uses any more, and answers the cards released.
///
/// The process-wide caches of card tensors drop what they hold first ([`register_card_cache`]).
/// A card with no device left then loses the per-card caches that hold its memory: constant
/// tables, matmul workspaces, its copy stream. Once no context of it is alive either, its
/// page-locked staging buffers and lent pool are freed and its primary context is reset, which
/// also drops the hold cuBLAS's runtime keeps on it. A card any of these is still busy on is
/// left as it is for the next call. The next user of a released card opens it afresh.
pub fn release_idle_cards() -> Vec<usize> {
    use crate::tensor::gpu_runtime::driver::result;
    if super::runtime::require().is_err() || result::init().is_err() {
        return Vec::new();
    }
    let count = result::device::get_count().unwrap_or(0).max(0) as usize;
    // The purges run outside the lock of the cards: a dropped tensor may drop its device.
    let purges = card_cache_purges().clone();
    for ordinal in 0..count {
        for purge in &purges {
            purge(ordinal);
        }
    }
    let mut g = cards();
    g.shared.retain(|_, d| d.strong_count() > 0);
    g.opened
        .retain(|(_, d, c)| d.strong_count() > 0 || c.strong_count() > 0);
    let mut released = Vec::new();
    for ordinal in 0..count {
        if !card_context_active(ordinal) {
            continue;
        }
        if g.opened
            .iter()
            .any(|(o, d, _)| *o == ordinal && d.strong_count() > 0)
        {
            tracing::debug!("cuda card {ordinal}: a device is still held, release deferred");
            continue;
        }
        if !purge_card_caches(ordinal) {
            tracing::debug!("cuda card {ordinal}: a cache is busy, release deferred");
            continue;
        }
        g.opened
            .retain(|(_, d, c)| d.strong_count() > 0 || c.strong_count() > 0);
        if g.opened.iter().any(|(o, _, _)| *o == ordinal) {
            tracing::debug!("cuda card {ordinal}: a context is still held, release deferred");
            continue;
        }
        if reset_card(ordinal) {
            *g.releases.entry(ordinal).or_insert(0) += 1;
            released.push(ordinal);
        } else {
            tracing::debug!("cuda card {ordinal}: its context did not reset, release deferred");
        }
    }
    if !released.is_empty() {
        tracing::info!("cuda: released the context of card(s) {released:?}");
    }
    released
}

/// Drops what the process-wide caches hold on card `ordinal`, which has no device left. False
/// when one of them is busy.
fn purge_card_caches(ordinal: usize) -> bool {
    if let Some(m) = DEV_CONST_I32.get() {
        match m.try_lock() {
            Ok(mut g) => g.retain(|(o, _), _| *o != ordinal),
            Err(_) => return false,
        }
    }
    crate::tensor::quantized::fast_mmvq::release_workspaces_of(ordinal)
        && crate::tensor::quantized::release_mmq_workspaces_of(ordinal)
        && super::quant::release_dequant_scratch_of(ordinal)
        && super::quant::release_copy_stream(ordinal)
}

crate::tensor::gpu_runtime::aot_kernels! {
    extern "C" {
        /// Frees the stream scratch the kernels keep on the current card.
        fn loken_stream_scratch_release();
    }
}

/// Frees what is left of card `ordinal` under its primary context, which nothing in the process
/// holds but the CUDA runtime, then resets that context. False when the card stays as it was.
fn reset_card(ordinal: usize) -> bool {
    use crate::tensor::gpu_runtime::driver::{result, sys};
    let Ok(dev) = result::device::get(ordinal as i32) else {
        return false;
    };
    let mut ctx: sys::CUcontext = std::ptr::null_mut();
    unsafe {
        if sys::cuDevicePrimaryCtxRetain(&mut ctx, dev) != sys::cudaError_enum::CUDA_SUCCESS
            || ctx.is_null()
        {
            return false;
        }
        let _ = sys::cuCtxPushCurrent_v2(ctx);
        let _ = sys::cuCtxSynchronize();
        loken_stream_scratch_release();
    }
    let freed = super::quant::release_host_buffers(ordinal, ctx as usize);
    crate::tensor::quantized::release_lent_pool(ordinal);
    release_kept_pool(ordinal);
    unsafe {
        let mut popped: sys::CUcontext = std::ptr::null_mut();
        let _ = sys::cuCtxPopCurrent_v2(&mut popped);
        let _ = sys::cuDevicePrimaryCtxRelease_v2(dev);
    }
    freed && unsafe { sys::cuDevicePrimaryCtxReset_v2(dev) } == sys::cudaError_enum::CUDA_SUCCESS
}

impl CudaDevice {
    /// The shared device handle for `ordinal`: the live one while anyone holds it, else a new
    /// one.
    pub fn get(ordinal: usize) -> Result<Arc<Self>> {
        let mut g = cards();
        if let Some(d) = g.shared.get(&ordinal).and_then(std::sync::Weak::upgrade) {
            return Ok(d);
        }
        let d = Self::open(&mut g, ordinal)?;
        g.shared.insert(ordinal, Arc::downgrade(&d));
        Ok(d)
    }

    /// The shared device handles someone holds now, by ordinal.
    /// No card is opened.
    pub fn live() -> Vec<Arc<Self>> {
        let g = cards();
        let mut live: Vec<Arc<Self>> = g
            .shared
            .values()
            .filter_map(std::sync::Weak::upgrade)
            .collect();
        live.sort_by_key(|d| d.ordinal());
        live
    }

    /// A device of its own on `ordinal`, with its own stream.
    pub fn new(ordinal: usize) -> Result<Arc<Self>> {
        Self::open(&mut cards(), ordinal)
    }

    fn open(cards: &mut Cards, ordinal: usize) -> Result<Arc<Self>> {
        super::runtime::require()?;
        tracing::debug!("cuda ctx: creating a context on ordinal {ordinal}");
        let ctx =
            CudaContext::new(ordinal).map_err(|e| Error(format!("cuda context {ordinal}: {e}")))?;
        // Per-slice event tracking OFF, here and not at each loader: with it on,
        // every slice records a read/write event on each use so the driver can
        // order it against a SECOND stream. There is none. A device owns exactly
        // one working stream (below), so within a device the ops are already
        // stream-ordered, and a cross-device transfer records and waits its own
        // event explicitly in `wait_for`. The events order a stream against
        // itself.
        //
        // It also has to happen BEFORE any slice exists, which only the
        // constructor can guarantee: the flip affects slices created after it.
        // Stating it once here rather than at each device-creating loader is the
        // point - the previous arrangement disabled it at eight call sites and
        // still missed the architecture backends, so a model that spans cards
        // spent about a third of its CUDA API time recording and awaiting events
        // nothing could consume. Capturing a decode graph needs it off too: the
        // capture would otherwise await events created outside the capture.
        unsafe { ctx.disable_event_tracking() };
        // A REAL stream, not `ctx.default_stream()`: the legacy NULL stream
        // cannot be captured (CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED broke the
        // gpt-oss/lfm2 graph decode under the flip). Matches the
        // facade: the reference CudaDevice also runs on a `new_stream()`.
        let stream = ctx
            .new_stream()
            .map_err(|e| Error(format!("cuda stream {ordinal}: {e}")))?;
        let dev = Arc::new(Self {
            ctx,
            stream,
            ordinal,
            fused_module: OnceLock::new(),
            elementwise_module: OnceLock::new(),
            blas: std::sync::Mutex::new(None),
            mmvq_module: OnceLock::new(),
            quantized_module: OnceLock::new(),
            quantized_fns: std::sync::Mutex::new(std::collections::HashMap::new()),
            module_fns: std::sync::Mutex::new(std::collections::HashMap::new()),
            mmq_info: OnceLock::new(),
            custom_modules: std::sync::Mutex::new(std::collections::HashMap::new()),
            alt_stream: OnceLock::new(),
            pool_chunk: std::sync::atomic::AtomicU64::new(0),
            xfer_event: OnceLock::new(),
            recording: Recording::default(),
        });
        // Taken HERE because it can only be taken against a pool with nothing spare,
        // and this is the moment that is true: the device has just been opened and
        // nothing has allocated on it yet. One allocation of one byte, two attribute
        // reads, and every later caller gets the answer from the cache.
        let _ = dev.pool_chunk();
        cards
            .opened
            .push((ordinal, Arc::downgrade(&dev), Arc::downgrade(&dev.ctx)));
        Ok(dev)
    }

    /// The two numbers that decide what an allocation COSTS this card, as opposed to
    /// what it asks for: the page the driver hands out physical memory in, and the
    /// boundary it rounds a request up to.
    ///
    /// BOTH ARE READ FROM THE DEVICE, and that is the point of the function. A block
    /// smaller than a page still pins one; a block that is not a multiple of the
    /// alignment still occupies one. The waste that follows is not a property of this
    /// machine, of this model or of this checkpoint - it is a property of the card and
    /// its driver, and asking them is the only way to get it right on a card nobody
    /// has measured. `cuMemGetAllocationGranularity` reports the first; the texture
    /// alignment - which is what the driver guarantees a `cuMemAlloc` pointer meets -
    /// reports the second.
    ///
    /// Falls back to the values the CUDA programming guide states as universal minima
    /// when the driver declines to answer, so a caller always gets a usable pair.
    ///
    /// NOTE ON WHICH ALLOCATOR THIS DESCRIBES. `cuMemGetAllocationGranularity` answers
    /// for a plain `cuMemAlloc`. Allocations here go through the stream-ordered pool
    /// (`CudaStream::alloc` issues `cuMemAllocAsync` whenever the device has one), and
    /// that pool reserves in a much larger unit - measured, not documented, which is
    /// what [`Self::pool_chunk_bytes`] is for. Use this pair for the alignment and for
    /// a device with no pool; use the pool's own figure to account for what a card
    /// reports.
    pub fn alloc_shape(&self) -> (u64, u64) {
        use crate::tensor::gpu_runtime::driver::{result, sys};
        let cu_device = self.stream.context().cu_device();
        let align = unsafe {
            result::device::get_attribute(
                cu_device,
                sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT,
            )
        }
        .unwrap_or(512)
        .max(1) as u64;
        let mut prop: sys::CUmemAllocationProp = unsafe { std::mem::zeroed() };
        prop.type_ = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = self.ordinal as i32;
        let mut page: usize = 0;
        let ok = unsafe {
            sys::cuMemGetAllocationGranularity(
                &mut page,
                &prop,
                sys::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
            )
        };
        let page = if ok == sys::cudaError_enum::CUDA_SUCCESS && page > 0 {
            page as u64
        } else {
            2 << 20
        };
        (page, align)
    }

    /// The unit the STREAM-ORDERED POOL reserves in, measured by asking it for one
    /// byte and watching what it takes from the card.
    ///
    /// WHY MEASURED AND NOT READ. There is no attribute for it: the pool reports what
    /// it has reserved and what is in use, never the step between them. But the step
    /// is the whole difference between the memory a forward holds and the memory a
    /// card reports holding for it, so it cannot be left as a guess or as a constant
    /// somebody measured once on their own hardware. One allocation and two attribute
    /// reads settle it on the card in hand, in microseconds.
    ///
    /// `None` when the pool already had room for the byte - the answer is only visible
    /// against a pool with nothing spare, which in practice means asking early, before
    /// the first model is resident. A caller that gets `None` has learnt something
    /// true (this allocation cost the card nothing) and should keep whatever figure it
    /// had.
    pub fn pool_chunk_bytes(&self) -> Option<u64> {
        use crate::tensor::gpu_runtime::driver::sys::{
            cuDeviceGetDefaultMemPool, cuMemPoolGetAttribute, cudaError_enum, CUmemPool_attribute,
            CUmemoryPool,
        };
        let reserved = |pool: CUmemoryPool| -> u64 {
            let mut v: u64 = 0;
            unsafe {
                let _ = cuMemPoolGetAttribute(
                    pool,
                    CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT,
                    &mut v as *mut u64 as *mut std::ffi::c_void,
                );
            }
            v
        };
        let mut pool: CUmemoryPool = std::ptr::null_mut();
        unsafe {
            if cuDeviceGetDefaultMemPool(&mut pool, self.ordinal as i32)
                != cudaError_enum::CUDA_SUCCESS
                || pool.is_null()
            {
                return None;
            }
        }
        let before = reserved(pool);
        // Through the same call the whole substrate allocates through, so what is
        // measured is the allocator that will be paying.
        let probe = unsafe { self.stream.alloc::<u8>(1) }.ok()?;
        let after = reserved(pool);
        drop(probe);
        after.checked_sub(before).filter(|d| *d > 0)
    }

    /// The unit a pool made as the default one is reserves in, measured on a pool of its own:
    /// one byte allocated from it, what it then reserves, and the pool destroyed.
    /// `None` when the card has no such pool or the measure fails.
    fn fresh_pool_chunk_bytes(&self) -> Option<u64> {
        use crate::tensor::gpu_runtime::driver::sys;
        let mut props: sys::CUmemPoolProps = unsafe { std::mem::zeroed() };
        props.allocType = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        props.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        props.location.id = self.ordinal as i32;
        self.stream.context().bind_to_thread().ok()?;
        let mut pool: sys::CUmemoryPool = std::ptr::null_mut();
        if unsafe { sys::cuMemPoolCreate(&mut pool, &props) } != sys::CUresult::CUDA_SUCCESS {
            return None;
        }
        let stream = self.stream.cu_stream();
        let mut ptr: sys::CUdeviceptr = 0;
        let mut reserved: u64 = 0;
        unsafe {
            if sys::cuMemAllocFromPoolAsync(&mut ptr, 1, pool, stream)
                == sys::CUresult::CUDA_SUCCESS
            {
                let _ = sys::cuMemPoolGetAttribute(
                    pool,
                    sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT,
                    &mut reserved as *mut u64 as *mut std::ffi::c_void,
                );
                let _ = sys::cuMemFreeAsync(ptr, stream);
                let _ = sys::cuStreamSynchronize(stream);
            }
            let _ = sys::cuMemPoolDestroy(pool);
        }
        (reserved > 0).then_some(reserved)
    }

    /// The pool's reservation chunk, remembered once it has been possible to measure it.
    ///
    /// [`Self::pool_chunk_bytes`] only answers against a pool with nothing spare, which
    /// in a live process means early. So the answer is kept the first time it comes, and
    /// `None` afterwards means it has never come - which is a fact the caller must act
    /// on rather than paper over: charging a load at the driver's plain granularity when
    /// the pool reserves sixteen times that under-states what the card gives up, and
    /// under-stating is the direction that admits a placement which does not fit.
    pub fn pool_chunk(&self) -> Option<u64> {
        use std::sync::atomic::Ordering;
        let known = self.pool_chunk.load(Ordering::Relaxed);
        if known > 0 {
            return Some(known);
        }
        let measured = self
            .pool_chunk_bytes()
            .or_else(|| self.fresh_pool_chunk_bytes())?;
        self.pool_chunk.store(measured, Ordering::Relaxed);
        Some(measured)
    }

    /// Device attributes the tiled quantized-matmul launchers dispatch on
    /// (compute capability, SM count, opt-in smem, warp size). Cached.
    /// Whether this card has the Ampere tensor-core instructions a few kernel families are
    /// built on: bf16 WMMA fragments and the `m16n8k32` integer MMA. Neither exists below
    /// sm_80, so those families ship no code for a Turing card and their callers have to
    /// decline the same way they decline an unsupported dtype - a launch would fail.
    pub fn has_ampere_tensor_cores(&self) -> bool {
        self.is_nvidia() && self.mmq_device_info().is_ok_and(|i| i.cc >= 800)
    }

    /// Whether this card is an AMD card with matrix instructions: MFMA from gfx908 in the gfx9
    /// family, WMMA in gfx11 and gfx12. Always false for an NVIDIA card.
    pub fn has_amd_matrix_cores(&self) -> bool {
        #[cfg(feature = "rocm")]
        {
            !self.is_nvidia()
                && self
                    .mmq_device_info()
                    .is_ok_and(|i| amd_has_matrix_units(i.cc - AMD_CC_OFFSET))
        }
        #[cfg(not(feature = "rocm"))]
        false
    }

    /// Whether this card runs the kernels written with 16-bit float warp fragments (`wmma`): the
    /// f16 flash attention of prefill and decode, the indexer's attention over a chunk's rows.
    /// See [`cc_has_f16_fragments`]; a card without them takes those kernels' fallbacks.
    pub fn has_f16_matrix_cores(&self) -> bool {
        self.mmq_device_info()
            .is_ok_and(|i| cc_has_f16_fragments(i.cc))
    }

    /// Whether this card runs the integer matrix-product kernels (the IMMA family): an NVIDIA
    /// card from sm_80, which has the `m16n8k32` integer MMA they are written in, or an AMD
    /// card with matrix instructions, which has integer ones of its own.
    pub fn has_integer_matrix_cores(&self) -> bool {
        self.has_ampere_tensor_cores() || self.has_amd_matrix_cores()
    }

    /// Whether this card runs the 16-bit float matrix kernels with bf16 operands (the MoE
    /// prefill over quantised experts, the DiT and GQA prefill flash attention): an NVIDIA card
    /// from sm_80, which has the bf16 fragments they are written in, or an AMD card with matrix
    /// instructions, which has bf16 ones of its own.
    pub fn has_bf16_matrix_cores(&self) -> bool {
        self.has_ampere_tensor_cores() || self.has_amd_matrix_cores()
    }

    pub fn mmq_device_info(&self) -> Result<MmqDeviceInfo> {
        if let Some(i) = self.mmq_info.get() {
            return Ok(*i);
        }
        use crate::tensor::gpu_runtime::driver::{result, sys};
        let cu_device = self.stream.context().cu_device();
        let attr = |a: sys::CUdevice_attribute, default: i32| -> i32 {
            unsafe { result::device::get_attribute(cu_device, a) }.unwrap_or(default)
        };
        let major = attr(
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
            8,
        );
        let minor = attr(
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
            0,
        );
        // An NVIDIA card's compute capability, or an AMD card's generation above the offset the
        // kernels test, so no NVIDIA-only path opens for it.
        #[cfg(not(feature = "rocm"))]
        let cc = major * 100 + minor * 10;
        #[cfg(feature = "rocm")]
        let cc = if self.is_nvidia() {
            major * 100 + minor * 10
        } else {
            result::device::gcn_arch_name(cu_device)
                .ok()
                .and_then(|name| amd_generation(&name))
                .map_or(AMD_CC_OFFSET, |g| AMD_CC_OFFSET + g)
        };
        let info = MmqDeviceInfo {
            cc,
            nsm: attr(
                sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                1,
            ),
            smpbo: attr(
                sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
                49152,
            ) as i64,
            warp_size: attr(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_WARP_SIZE, 32),
            threads_per_sm: attr(
                sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR,
                1024,
            ),
            max_threads_per_block: attr(
                sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                1024,
            ),
            l2_bytes: attr(
                sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE,
                0,
            )
            .max(0) as i64,
            smem_per_block: attr(
                sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
                49152,
            ) as i64,
            smem_per_sm: attr(
                sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
                49152,
            ) as i64,
        };
        let _ = self.mmq_info.set(info);
        Ok(info)
    }

    /// The cuBLAS handle of [`Self::stream`]: the card's, thread-safe per NVIDIA docs, or the
    /// recording one for the thread that records a graph on the card.
    /// Both use the workspace of the card's [`BlasSet`], which the handle keeps for its life.
    pub fn blas(&self) -> Result<BlasCall<'_>> {
        if let Some(r) = self.recording.mine() {
            let blas = r
                .blas
                .get()
                .ok_or_else(|| Error("recording cuBLAS handle: not made".into()))?;
            return Ok(BlasCall::Recording(blas));
        }
        Ok(BlasCall::Card(self.blas_set(0)?))
    }

    /// The card's [`BlasSet`], with a workspace of at least `bytes`.
    ///
    /// A set too small for `bytes` is replaced by a new one: a new handle with a workspace of
    /// `bytes`, made before any other thread can hold it.
    /// The first set has the workspace cuBLAS recommends.
    /// The replaced set lives on while a call or a graph holds it.
    fn blas_set(&self, bytes: usize) -> Result<Arc<BlasSet>> {
        let mut current = self.blas.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(set) = current.as_ref().filter(|s| s.workspace.bytes >= bytes) {
            return Ok(set.clone());
        }
        let bytes = bytes.max(recommended_blas_workspace(self.mmq_device_info()?.cc));
        let set = Arc::new(self.new_blas_set(bytes)?);
        *current = Some(set.clone());
        Ok(set)
    }

    /// A cuBLAS handle on the card's stream with a workspace of `bytes` of its own.
    fn new_blas_set(&self, bytes: usize) -> Result<BlasSet> {
        use crate::tensor::gpu_runtime::driver::result::malloc_sync;
        self.ctx
            .bind_to_thread()
            .map_err(|e| Error(format!("cuBLAS workspace: {e}")))?;
        let ptr =
            unsafe { malloc_sync(bytes) }.map_err(|e| Error(format!("cuBLAS workspace: {e}")))?;
        let workspace = PinnedBlas {
            ctx: self.ctx.clone(),
            ptr,
            bytes,
        };
        let handle = crate::tensor::gpu_runtime::cublas::CudaBlas::new(self.stream.clone())
            .map_err(|e| cublas_err("init", e))?;
        set_blas_workspace(&handle, ptr, bytes)?;
        Ok(BlasSet { handle, workspace })
    }

    /// Makes the cuBLAS handle of the recorder `r` before its capture begins, and gives it the
    /// workspace of the card's current [`BlasSet`]: a handle made or a workspace taken inside a
    /// capture is recorded into the graph.
    ///
    /// The caller holds the card's recording, so no other thread uses the recorder's handle.
    pub(super) fn ready_recorder(&self, r: &Recorder) -> Result<()> {
        let set = self.blas_set(0)?;
        if r.blas.get().is_none() {
            // The handle's memory is what the card has less once it is made.
            // PLACEMENT-EXEMPT: read only to measure the bytes of the handle made here.
            let free = || self.ctx.mem_get_info().map_or(0, |(free, _)| free as u64);
            let before = free();
            let b = crate::tensor::gpu_runtime::cublas::CudaBlas::new(r.stream.clone())
                .map_err(|e| cublas_err("init", e))?;
            let took = before.saturating_sub(free());
            let _ = r.blas.set(b);
            // The recorder is idle again when only it and its handle hold the stream.
            let _ = r.alone.set(Arc::strong_count(&r.stream));
            self.recording
                .bytes
                .fetch_max(took, std::sync::atomic::Ordering::Relaxed);
        }
        let blas = r
            .blas
            .get()
            .ok_or_else(|| Error("recording cuBLAS handle: not made".into()))?;
        let mut used = r.set.lock().unwrap_or_else(|e| e.into_inner());
        if !used.as_ref().is_some_and(|u| Arc::ptr_eq(u, &set)) {
            set_blas_workspace(blas, set.workspace.ptr, set.workspace.bytes)?;
            *used = Some(set);
        }
        Ok(())
    }

    /// The graph recorders the card made; each lives as long as the card.
    pub fn recorder_count(&self) -> usize {
        self.recording
            .made
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    /// The most card memory one graph recorder took when it was made, 0 before one was.
    /// A recording made while recorded graphs hold every recorder of the card makes one more.
    pub fn recorder_bytes(&self) -> u64 {
        self.recording
            .bytes
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The [`BlasSet`] the calling thread's recording handle uses, for the graph it records.
    pub(super) fn recording_blas_set(&self) -> Option<Arc<dyn std::any::Any + Send + Sync>> {
        let r = self.recording.mine()?;
        let used = r.set.lock().unwrap_or_else(|e| e.into_inner());
        used.as_ref()
            .map(|s| s.clone() as Arc<dyn std::any::Any + Send + Sync>)
    }

    /// A cuBLAS workspace of at least `bytes` for every handle of the card: cuBLAS then
    /// allocates no workspace of its own, which a graph capture forbids.
    /// Both handles share it, as everything they queue runs in the order of the card's stream.
    /// A larger request gives the card a new [`BlasSet`].
    /// The card keeps the workspace until its context is released.
    pub fn lease_blas_workspace(self: &Arc<Self>, bytes: usize) -> Result<BlasLease> {
        self.blas_set(bytes)?;
        Ok(BlasLease(()))
    }

    /// `name` of `module`, from the cache or the driver: a launch of a kernel the step has
    /// launched before costs a map lookup, not a driver call.
    fn cached_fn(
        &self,
        kind: &str,
        module: &std::sync::Arc<crate::tensor::gpu_runtime::driver::CudaModule>,
        name: &str,
    ) -> std::result::Result<CudaFunction, crate::tensor::gpu_runtime::driver::DriverError> {
        let key = format!("{kind}/{name}");
        if let Some(f) = self
            .module_fns
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
        {
            return Ok(f.clone());
        }
        let f = module.load_function(name)?;
        self.module_fns
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, f.clone());
        Ok(f)
    }

    /// Load a function from the native elementwise-kernel module.
    pub fn elementwise_fn(&self, name: &str) -> Result<CudaFunction> {
        if self.elementwise_module.get().is_none() {
            let opts = crate::tensor::gpu_runtime::nvrtc::CompileOptions {
                include_paths: crate::inference::quantized_cuda::cuda_include_paths(),
                arch: crate::inference::quantized_cuda::nvrtc_arch_of_ordinal(self.ordinal()),
                ..Default::default()
            };
            let ptx = super::compile::compile(ELEMENTWISE_SRC, opts)
                .map_err(|e| Error(format!("elementwise nvrtc: {e}")))?;
            let module = self
                .ctx
                .load_module(ptx)
                .map_err(|e| Error(format!("elementwise module load: {e}")))?;
            let _ = self.elementwise_module.set(module);
        }
        self.cached_fn("elementwise", self.elementwise_module.get().unwrap(), name)
            .map_err(|e| Error(format!("elementwise fn `{name}`: {e}")))
    }

    /// Load a function from the production fused-kernel module (compiled once
    /// per device from the same in-crate source the live decode path uses).
    pub fn fused_fn(&self, name: &str) -> Result<CudaFunction> {
        if self.fused_module.get().is_none() {
            let opts = crate::tensor::gpu_runtime::nvrtc::CompileOptions {
                arch: crate::inference::quantized_cuda::nvrtc_arch_of_ordinal(self.ordinal()),
                ..Default::default()
            };
            let ptx =
                super::compile::compile(crate::inference::kernel::fused::fused_cuda_src(), opts)
                    .map_err(|e| Error(format!("fused kernel nvrtc: {e}")))?;
            let module = self
                .ctx
                .load_module(ptx)
                .map_err(|e| Error(format!("fused module load: {e}")))?;
            let _ = self.fused_module.set(module);
        }
        self.cached_fn("fused", self.fused_module.get().unwrap(), name)
            .map_err(|e| Error(format!("fused fn `{name}`: {e}")))
    }

    /// Load a function from the production mmvq module (quantized GEMV - the
    /// exact kernels the live decode path runs for GGUF weights).
    pub fn mmvq_fn(&self, name: &str) -> Result<CudaFunction> {
        if self.mmvq_module.get().is_none() {
            let ptx = crate::inference::quantized_cuda::get_mmvq_ptx_for_ordinal(self.ordinal())
                .map_err(|e| Error(format!("mmvq ptx: {e}")))?;
            let module = self
                .ctx
                .load_module(ptx.clone())
                .map_err(|e| Error(format!("mmvq module load: {e}")))?;
            let _ = self.mmvq_module.set(module);
        }
        self.cached_fn("mmvq", self.mmvq_module.get().unwrap(), name)
            .map_err(|e| Error(format!("mmvq fn `{name}`: {e}")))
    }

    /// Load a function from the full relocated quantized.cu module (the
    /// KV-staging quantize kernels the compat QCudaStorage drives;
    /// same cached PTX the inference launchers compile).
    pub fn quantized_fn(&self, name: &str) -> Result<CudaFunction> {
        if self.quantized_module.get().is_none() {
            let ptx =
                crate::inference::quantized_cuda::get_quantized_ptx_for_ordinal(self.ordinal())
                    .map_err(|e| Error(format!("quantized ptx: {e}")))?;
            let module = self
                .ctx
                .load_module(ptx.clone())
                .map_err(|e| Error(format!("quantized module load: {e}")))?;
            let _ = self.quantized_module.set(module);
        }
        if let Some(f) = self.quantized_fns.lock().unwrap().get(name) {
            return Ok(f.clone());
        }
        let f = self
            .quantized_module
            .get()
            .unwrap()
            .load_function(name)
            .map_err(|e| Error(format!("quantized fn `{name}`: {e}")))?;
        self.quantized_fns
            .lock()
            .unwrap()
            .insert(name.to_string(), f.clone());
        Ok(f)
    }

    /// The device's cached secondary ("alt") stream for overlap work.
    /// Created lazily, reused for the device's lifetime - synchronisation
    /// with the default stream is the caller's job (events).
    pub fn alt_stream(&self) -> Result<Arc<CudaStream>> {
        if let Some(s) = self.alt_stream.get() {
            return Ok(s.clone());
        }
        let s = self
            .ctx
            .new_stream()
            .map_err(|e| Error(format!("alt stream: {e}")))?;
        let _ = self.alt_stream.set(s);
        Ok(self.alt_stream.get().unwrap().clone())
    }

    /// Load `fn_name` from the custom module `module_name`, loading the compiled
    /// `ptx` once per device (compat boundary for the fork's
    /// `get_or_load_custom_func` call sites).
    pub fn custom_fn(
        &self,
        module_name: &str,
        ptx: &crate::tensor::gpu_runtime::nvrtc::Ptx,
        fn_name: &str,
    ) -> Result<CudaFunction> {
        let mut g = self
            .custom_modules
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !g.contains_key(module_name) {
            let module = self
                .ctx
                .load_module(ptx.clone())
                .map_err(|e| Error(format!("custom module `{module_name}` load: {e}")))?;
            g.insert(module_name.to_string(), module);
        }
        g.get(module_name)
            .unwrap()
            .load_function(fn_name)
            .map_err(|e| Error(format!("custom fn `{fn_name}`: {e}")))
    }

    pub fn ordinal(&self) -> usize {
        self.ordinal
    }

    /// Whether NVIDIA's runtime drives this card.
    pub fn is_nvidia(&self) -> bool {
        crate::tensor::gpu_runtime::is_nvidia_ordinal(self.ordinal)
    }

    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    /// The stream all native allocations/copies/launches go through. Existing
    /// kernel launchers take exactly this type. The card's stream, except for the thread that
    /// records a graph on the card, which is given the recording stream until its capture ends.
    #[inline]
    pub fn stream(&self) -> &Arc<CudaStream> {
        match self.recording.mine() {
            Some(r) => &r.stream,
            None => &self.stream,
        }
    }

    /// The card's stream itself, for every thread: what the graphs recorded on the card replay
    /// on. A buffer cached for the stream's work is allocated on it and keyed by it, so a
    /// recording uses the buffers the work it records will replay among.
    pub fn card_stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    pub fn synchronize(&self) -> Result<()> {
        self.stream()
            .synchronize()
            .map_err(|e| Error(format!("cuda sync: {e}")))
    }

    /// A fresh event on this device's context, for a caller that owns a shared resource and
    /// has to order the next user of it behind its own queued work.
    ///
    /// The one this device keeps for cross-device copies is re-recorded in place and cannot
    /// be borrowed for a second purpose: two users recording the same event would each wait
    /// for the other's work rather than their own.
    pub fn new_event(&self) -> Result<CudaEvent> {
        self.ctx
            .new_event(None)
            .map_err(|e| Error(format!("cuda event create: {e}")))
    }

    /// A fresh event that records a time, so `elapsed_ms` between two of them answers.
    ///
    /// `new_event` disables timing and its events cannot be subtracted.
    pub fn new_timed_event(&self) -> Result<CudaEvent> {
        self.ctx
            .new_event(Some(
                crate::tensor::gpu_runtime::driver::sys::CUevent_flags::CU_EVENT_DEFAULT,
            ))
            .map_err(|e| Error(format!("cuda timed event create: {e}")))
    }

    /// Hold this device's stream until everything queued on `src` has finished, without
    /// stopping the host.
    ///
    /// This is the ordering a cross-device copy needs, and the only part of it that was
    /// ever needed: the copy itself is already enqueued on the destination stream, so
    /// what has to be established is that the source's kernels finished producing the
    /// data first. Blocking the host to get that guarantee costs a full pipeline drain
    /// at every boundary, every token - and it also makes the placement uncapturable,
    /// because a stream synchronize is illegal inside a graph capture while an event
    /// record and an event wait are not. Every model spread over more than one card was
    /// paying both prices.
    pub fn wait_for(&self, src: &CudaDevice) -> Result<()> {
        let ev = match src.xfer_event.get() {
            Some(e) => e,
            None => {
                let e = src
                    .ctx
                    .new_event(None)
                    .map_err(|e| Error(format!("cuda event create: {e}")))?;
                let _ = src.xfer_event.set(e);
                src.xfer_event
                    .get()
                    .ok_or_else(|| Error("cuda event create: lost the race".into()))?
            }
        };
        ev.record(src.stream())
            .map_err(|e| Error(format!("cuda event record: {e}")))?;
        self.stream()
            .wait(ev)
            .map_err(|e| Error(format!("cuda event wait: {e}")))
    }
}

/// Forgets the devices nobody holds any more. A card's caches go with its release (see
/// [`release_idle_cards`]).
pub fn clear_device_cache() {
    let mut g = cards();
    g.shared.retain(|_, d| d.strong_count() > 0);
    g.opened
        .retain(|(_, d, c)| d.strong_count() > 0 || c.strong_count() > 0);
}

/// Per-device cache of small immutable i32 meta arrays (permute dims/strides,
/// broadcast shape/stride tables), keyed by content.
///
/// Two reasons this exists instead of a per-call `memcpy_stod`:
///  - CUDA-graph replay correctness: a pageable H2D memcpy captured into a
///    graph records the HOST pointer; the temporary Vec is freed right after
///    capture, so every replay re-reads freed host memory and feeds garbage
///    strides to the gather kernels (out-of-bounds device reads). A cached
///    constant is uploaded once OUTSIDE capture; captured kernels then bake a
///    stable device pointer and replay never touches host memory.
///  - decode-loop overhead: these arrays are shape-derived, so a decode loop
///    re-uploads identical contents every token; the cache replaces an
///    alloc + H2D per call with a map lookup.
pub(super) static DEV_CONST_I32: OnceLock<
    std::sync::Mutex<std::collections::HashMap<(usize, Vec<i32>), Arc<CudaSlice<i32>>>>,
> = OnceLock::new();

/// Device-resident copy of `vals` for `dev` (cached; see [`DEV_CONST_I32`]).
pub(crate) fn dev_const_i32(dev: &CudaDevice, vals: &[i32]) -> Result<Arc<CudaSlice<i32>>> {
    let map = DEV_CONST_I32.get_or_init(|| std::sync::Mutex::new(Default::default()));
    let key = (dev.ordinal(), vals.to_vec());
    if let Some(s) = map.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return Ok(s.clone());
    }
    let stream = dev.stream();
    // Graph capture in flight: a fresh upload here would record an H2D node.
    // Keep it OUT of the persistent cache and leak the host buffer so the
    // captured memcpy node's source stays valid for every replay. Pre-capture
    // warmup makes this path cold.
    let capturing = stream
        .capture_status()
        .ok()
        .map(|st| {
            !matches!(
                st,
                crate::tensor::gpu_runtime::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
            )
        })
        .unwrap_or(false);
    if capturing {
        let host: &'static [i32] = Box::leak(vals.to_vec().into_boxed_slice());
        let mut d = with_oom_retry(dev, "dev_const", || unsafe {
            stream.alloc::<i32>(host.len())
        })?;
        stream
            .memcpy_htod(host, &mut d)
            .map_err(|e| Error(format!("dev_const upload: {e}")))?;
        return Ok(Arc::new(d));
    }
    let d = stream
        .clone_htod(vals)
        .map_err(|e| Error(format!("dev_const upload: {e}")))?;
    // The copy may read `vals` after the call returns, and the caller frees them once it has
    // launched; the constant is cached, so the wait is paid once per shape.
    stream
        .synchronize()
        .map_err(|e| Error(format!("dev_const upload barrier: {e}")))?;
    let arc = Arc::new(d);
    map.lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key, arc.clone());
    Ok(arc)
}

/// Where the kernels' `cc` encoding puts an AMD card: its generation is added to this, so every
/// value at or above it is not an NVIDIA compute capability.
#[cfg(any(feature = "rocm", test))]
pub const AMD_CC_OFFSET: i32 = 0x100_0000;

/// Whether an AMD card of `generation` (`0x1201` for gfx1201) has matrix instructions: MFMA from
/// gfx908 in the gfx9 family, WMMA in gfx11 and gfx12. RDNA2 (gfx103x) and older have none, and a
/// HIP build compiles the fragment kernels to stubs for them.
#[cfg(any(feature = "rocm", test))]
pub fn amd_has_matrix_units(generation: i32) -> bool {
    (0x908..0x1000).contains(&generation) || (0x1100..0x1300).contains(&generation)
}

/// Whether a card of `cc`, in the kernels' encoding, runs the 16-bit float warp fragments: an
/// NVIDIA card from sm_70, or an AMD card (`AMD_CC_OFFSET` + generation) with matrix
/// instructions.
pub fn cc_has_f16_fragments(cc: i32) -> bool {
    #[cfg(any(feature = "rocm", test))]
    if cc >= AMD_CC_OFFSET {
        return amd_has_matrix_units(cc - AMD_CC_OFFSET);
    }
    cc >= 700
}

/// An AMD card's generation from its architecture name: the hexadecimal digits after `gfx`, before
/// any feature suffix (`gfx1201:sramecc-` is `0x1201`, `gfx90a` is `0x90a`).
#[cfg(any(feature = "rocm", test))]
pub fn amd_generation(arch: &str) -> Option<i32> {
    let digits = arch.strip_prefix("gfx")?.split(':').next()?;
    if digits.is_empty() || digits.len() > 4 {
        return None;
    }
    i32::from_str_radix(digits, 16).ok()
}

/// Typed device buffer. Mirrors `CpuStorage`, holding vendored-`cudarc` slices
/// so existing launch sites can consume them directly.
#[derive(Debug)]
pub enum CudaStorage {
    U8(CudaSlice<u8>),
    U32(CudaSlice<u32>),
    I16(CudaSlice<i16>),
    I32(CudaSlice<i32>),
    I64(CudaSlice<i64>),
    F16(CudaSlice<half::f16>),
    BF16(CudaSlice<half::bf16>),
    F32(CudaSlice<f32>),
}

impl CudaStorage {
    /// The stream the buffer was allocated on, which its free is queued on.
    pub fn alloc_stream(&self) -> &Arc<CudaStream> {
        match self {
            Self::U8(s) => s.stream(),
            Self::U32(s) => s.stream(),
            Self::I16(s) => s.stream(),
            Self::I32(s) => s.stream(),
            Self::I64(s) => s.stream(),
            Self::F16(s) => s.stream(),
            Self::BF16(s) => s.stream(),
            Self::F32(s) => s.stream(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pool made as the default one reserves a whole unit for one byte.
    #[test]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
    fn a_fresh_pool_tells_the_unit_it_reserves_in() {
        let Ok(dev) = CudaDevice::new(0) else {
            return;
        };
        let unit = dev
            .fresh_pool_chunk_bytes()
            .expect("the card's pool answers");
        assert!(unit > 1, "a pool reserves more than the byte it hands out");
    }

    /// A card with no memory left answers no unit for a fresh pool and the process goes on.
    #[test]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs a card it fills")]
    fn a_full_card_measures_a_fresh_pool_and_goes_on() {
        let Ok(dev) = CudaDevice::new(0) else {
            return;
        };
        let (free, _) = dev.stream().context().mem_get_info().unwrap();
        // Each size is taken until the card refuses it, then halved, down to a single byte.
        let mut held = Vec::new();
        let mut bytes = free;
        while bytes > 0 {
            match unsafe { dev.stream().alloc::<u8>(bytes) } {
                Ok(b) => held.push(b),
                Err(_) => bytes /= 2,
            }
        }
        assert_eq!(
            dev.fresh_pool_chunk_bytes(),
            None,
            "a full card has no unit"
        );
        drop(held);
    }

    /// The callers of an allocation are the server's functions above the substrate, innermost
    /// first.
    #[test]
    fn the_callers_of_an_allocation_skip_the_substrate() {
        let stack = "   0: loken::tensor::cuda::index::narrow_storage
             at ./src/tensor/cuda/index.rs:10:5
   1: <loken::inference::serve::spec_kv_cache::SpecKvCache>::append
   2: std::rt::lang_start
   3: loken::inference::generic_transformer::graph::restore_layer
";
        assert_eq!(
            oom_callers(stack),
            [
                "<loken::inference::serve::spec_kv_cache::SpecKvCache>::append",
                "loken::inference::generic_transformer::graph::restore_layer",
            ]
        );
    }

    #[test]
    fn an_amd_generation_is_read_from_the_architecture_name() {
        assert_eq!(amd_generation("gfx1201"), Some(0x1201));
        assert_eq!(amd_generation("gfx1201:sramecc-:xnack-"), Some(0x1201));
        assert_eq!(amd_generation("gfx90a"), Some(0x90a));
        assert_eq!(amd_generation("gfx942"), Some(0x942));
        assert_eq!(amd_generation("sm_120"), None);
        assert_eq!(amd_generation("gfx"), None);
        // Above the offset: never read as an NVIDIA compute capability.
        assert!(AMD_CC_OFFSET + 0x1201 > 0x0100000);
    }

    #[test]
    fn a_card_without_matrix_units_takes_the_fragment_kernels_fallbacks() {
        let amd = |arch: &str| AMD_CC_OFFSET + amd_generation(arch).unwrap();
        // RDNA2 has no matrix instructions: its fragment kernels are stubs.
        assert!(!cc_has_f16_fragments(amd("gfx1030")));
        assert!(!cc_has_f16_fragments(amd("gfx1031")));
        for arch in [
            "gfx908", "gfx90a", "gfx942", "gfx1100", "gfx1101", "gfx1102", "gfx1150", "gfx1151",
            "gfx1200", "gfx1201",
        ] {
            assert!(cc_has_f16_fragments(amd(arch)), "{arch}");
        }
        assert!(cc_has_f16_fragments(750));
        assert!(cc_has_f16_fragments(1200));
        assert!(!cc_has_f16_fragments(610));
    }
}
