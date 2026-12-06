//! The raw driver items under their CUDA names. The types are the HIP implementation's; each
//! call goes to the runtime that owns what it names, converting to `cudarc`'s types for CUDA.
//!
//! Every call is routed one of 4 ways:
//!
//! - a card by its ordinal (`on_device!`);
//! - a stream by the runtime that made it (`on_stream!`);
//! - a context, pool, event, graph, executable, node, function or page-locked host range by the
//!   registry its runtime entered it in when it made it (`on_owner!`);
//! - a device address by the runtime that answers it allocated it (`pointer_owner`).
//!
//! A call on a stream that also names device memory is refused when the other runtime
//! allocated that memory (`addressed`).
//!
//! A handle or an address no runtime of the process made is refused with an error and reaches
//! no runtime.
//! A call that takes a second object refuses one of the other runtime.
//! Only the calls that name no object go to the runtime bound on the calling thread:
//! `cuMemHostAlloc` and `cuMemHostRegister_v2` make host memory for the bound card, and
//! `cuCtxSynchronize` waits for the context the thread made current last.

#![allow(non_camel_case_types, non_snake_case, clippy::missing_safety_doc)]

use std::ffi::{c_char, c_int, c_uint, c_void};

use super::super::{bound, sole_runtime, stream_owner, topology, Owners, Runtime};
use crate::tensor::gpu_runtime::hip::driver::sys as hs;
use cudarc::driver::sys as cu;

pub use hs::{
    cudaError_enum, CUDA_KERNEL_NODE_PARAMS_v2_st, CUDA_MEMCPY2D_st, CUarray, CUarray_st,
    CUcontext, CUctx_st, CUdevice, CUdevice_attribute, CUdevice_attribute_enum, CUdeviceptr,
    CUevent, CUevent_flags, CUevent_flags_enum, CUevent_record_flags, CUevent_record_flags_enum,
    CUevent_st, CUfunc_st, CUfunction, CUgraph, CUgraphExec, CUgraphExecUpdateResult,
    CUgraphExecUpdateResultInfo, CUgraphExecUpdateResultInfo_st, CUgraphExecUpdateResult_enum,
    CUgraphExec_st, CUgraphInstantiate_flags, CUgraphInstantiate_flags_enum, CUgraphMem_attribute,
    CUgraphMem_attribute_enum, CUgraphNode, CUgraphNodeType, CUgraphNodeType_enum, CUgraphNode_st,
    CUgraph_st, CUkern_st, CUkernel, CUmemAllocationGranularity_flags,
    CUmemAllocationGranularity_flags_enum, CUmemAllocationProp, CUmemAllocationProp_st,
    CUmemAllocationProp_st__bindgen_ty_1, CUmemAllocationType, CUmemAllocationType_enum,
    CUmemLocation, CUmemLocationType, CUmemLocationType_enum, CUmemLocation_st, CUmemPoolHandle_st,
    CUmemPoolProps, CUmemPoolProps_st, CUmemPool_attribute, CUmemPool_attribute_enum, CUmemoryPool,
    CUmemorytype, CUmemorytype_enum, CUmod_st, CUmodule, CUresult, CUstream, CUstreamCaptureMode,
    CUstreamCaptureMode_enum, CUstreamCaptureStatus, CUstreamCaptureStatus_enum, CUstream_st,
    CUDA_KERNEL_NODE_PARAMS, CUDA_MEMCPY2D, CU_MEMHOSTALLOC_DEVICEMAP, CU_MEMHOSTALLOC_PORTABLE,
    CU_MEMHOSTALLOC_WRITECOMBINED, CU_MEMHOSTREGISTER_DEVICEMAP, CU_MEMHOSTREGISTER_IOMEMORY,
    CU_MEMHOSTREGISTER_PORTABLE, CU_MEMHOSTREGISTER_READ_ONLY,
};

/// Whether a runtime whose driver library opens is in the process.
pub unsafe fn is_culib_present() -> bool {
    super::super::cuda_usable() || super::super::hip_usable()
}

/// A CUDA status as the CUDA-numbered status the GPU paths match on.
#[inline]
pub(crate) fn res(r: cu::CUresult) -> CUresult {
    CUresult::from_hip(r as u32 as c_int)
}

/// The CUDA status of a status: every variant carries CUDA's own number.
pub(crate) fn to_cuda_result(e: CUresult) -> Option<cu::CUresult> {
    // SAFETY: `cudarc`'s status enum is CUDA's, which holds every number the HIP
    // implementation's variants carry.
    Some(unsafe { same::<CUresult, cu::CUresult>(e) })
}

/// A value of one of the HIP implementation's CUDA-numbered enums as `cudarc`'s enum of the same
/// name.
///
/// # Safety
/// `B` must hold the number `a` carries.
#[inline]
pub(crate) unsafe fn same<A: Copy, B: Copy>(a: A) -> B {
    const { assert!(std::mem::size_of::<A>() == std::mem::size_of::<B>()) };
    unsafe { std::mem::transmute_copy(&a) }
}

/// A handle of the HIP implementation as `cudarc`'s handle of the same kind.
#[inline]
pub(crate) fn cuh<A, B>(p: *mut A) -> *mut B {
    p as *mut B
}

/// The runtime and number of the card `dev` names.
fn device(dev: CUdevice) -> Option<(Runtime, c_int)> {
    let (rt, local) = topology().locate(usize::try_from(dev).ok()?)?;
    Some((rt, local as c_int))
}

/// Routes a call on a card: CUDA's form with the card's CUDA number, HIP's with its HIP number.
macro_rules! on_device {
    ($dev:expr, |$d:ident| cuda => $c:expr, hip => $h:expr) => {
        match device($dev) {
            None => CUresult::CUDA_ERROR_INVALID_DEVICE,
            Some((Runtime::Cuda, $d)) => res($c),
            Some((Runtime::Hip, $d)) => $h,
        }
    };
}

/// Routes a call on a stream to the runtime that created it; refuses a stream no runtime made.
macro_rules! on_stream {
    ($s:expr, cuda => $c:expr, hip => $h:expr) => {
        on_owner!(stream_owner($s), cuda => $c, hip => $h)
    };
}

/// Routes a call to `$rt`, the runtime that made the object it names; refuses the call when
/// `$rt` is `None`.
macro_rules! on_owner {
    ($rt:expr, cuda => $c:expr, hip => $h:expr) => {
        match $rt {
            Some(Runtime::Cuda) => res($c),
            Some(Runtime::Hip) => $h,
            None => CUresult::CUDA_ERROR_INVALID_HANDLE,
        }
    };
}

/// The runtime that made `h`, as `set` records it.
#[inline]
fn owner<T>(set: &Owners, h: *const T) -> Option<Runtime> {
    sole_runtime().or_else(|| set.get(h))
}

/// `a` when `b` is the same runtime; `None` otherwise, which refuses the call.
#[inline]
fn both(a: Option<Runtime>, b: Option<Runtime>) -> Option<Runtime> {
    a.filter(|&a| Some(a) == b)
}

/// `rt`, the runtime of a stream, unless the other runtime allocated the device memory at `p`;
/// `None` then, which refuses the call.
/// The stream's runtime is asked first, the other only when the first does not know `p`.
/// Memory neither knows, such as an address a capture reserves before its graph runs, stays
/// with the stream's runtime.
/// The null address names no memory: the runtime answers a copy to it.
#[inline]
pub(crate) fn addressed(rt: Option<Runtime>, p: CUdeviceptr) -> Option<Runtime> {
    if sole_runtime().is_some() || p == 0 {
        return rt;
    }
    let knows = |r: Runtime| match r {
        Runtime::Cuda => {
            let mut ctx: cu::CUcontext = std::ptr::null_mut();
            // SAFETY: the driver looks the address up and writes one context handle.
            let r = unsafe {
                cu::cuPointerGetAttribute(
                    &mut ctx as *mut cu::CUcontext as *mut c_void,
                    cu::CUpointer_attribute::CU_POINTER_ATTRIBUTE_CONTEXT,
                    p,
                )
            };
            r == cu::CUresult::CUDA_SUCCESS
        }
        Runtime::Hip => hs::owns_pointer(p),
    };
    let mine = rt?;
    let other = match mine {
        Runtime::Cuda => Runtime::Hip,
        Runtime::Hip => Runtime::Cuda,
    };
    if knows(mine) || !knows(other) {
        rt
    } else {
        None
    }
}

/// The runtime that allocated the device or page-locked host memory at `p`, as the runtimes
/// answer: CUDA is asked first, HIP after; `None` when neither knows it.
pub(crate) fn pointer_owner(p: CUdeviceptr) -> Option<Runtime> {
    if let Some(rt) = sole_runtime() {
        return Some(rt);
    }
    let mut ctx: cu::CUcontext = std::ptr::null_mut();
    // SAFETY: the driver looks the address up and writes one context handle.
    let cuda = unsafe {
        cu::cuPointerGetAttribute(
            &mut ctx as *mut cu::CUcontext as *mut c_void,
            cu::CUpointer_attribute::CU_POINTER_ATTRIBUTE_CONTEXT,
            p,
        )
    };
    if cuda == cu::CUresult::CUDA_SUCCESS {
        return Some(Runtime::Cuda);
    }
    hs::owns_pointer(p).then_some(Runtime::Hip)
}

pub unsafe fn cuInit(flags: c_uint) -> CUresult {
    let _ = topology();
    let mut r = CUresult::CUDA_ERROR_NOT_INITIALIZED;
    if super::super::cuda_usable() {
        r = res(unsafe { cu::cuInit(flags) });
    }
    if r != CUresult::CUDA_SUCCESS && super::super::hip_usable() {
        r = unsafe { hs::cuInit(flags) };
    }
    r
}

pub unsafe fn cuDeviceGetCount(count: *mut c_int) -> CUresult {
    unsafe { *count = topology().count() as c_int };
    CUresult::CUDA_SUCCESS
}

pub unsafe fn cuDeviceGet(device: *mut CUdevice, ordinal: c_int) -> CUresult {
    if ordinal < 0 || ordinal as usize >= topology().count() {
        return CUresult::CUDA_ERROR_INVALID_DEVICE;
    }
    unsafe { *device = ordinal };
    CUresult::CUDA_SUCCESS
}

pub unsafe fn cuDeviceGetAttribute(
    value: *mut c_int,
    attrib: CUdevice_attribute,
    dev: CUdevice,
) -> CUresult {
    on_device!(dev, |d| cuda => unsafe { cu::cuDeviceGetAttribute(value, same(attrib), d) },
        hip => unsafe { hs::cuDeviceGetAttribute(value, attrib, d) })
}

pub unsafe fn cuDeviceGetName(name: *mut c_char, len: c_int, dev: CUdevice) -> CUresult {
    on_device!(dev, |d| cuda => unsafe { cu::cuDeviceGetName(name, len, d) },
        hip => unsafe { hs::cuDeviceGetName(name, len, d) })
}

pub unsafe fn cuDeviceTotalMem_v2(bytes: *mut usize, dev: CUdevice) -> CUresult {
    on_device!(dev, |d| cuda => unsafe { cu::cuDeviceTotalMem_v2(bytes, d) },
        hip => unsafe { hs::cuDeviceTotalMem_v2(bytes, d) })
}

pub unsafe fn cuDeviceGetPCIBusId(id: *mut c_char, len: c_int, dev: CUdevice) -> CUresult {
    on_device!(dev, |d| cuda => unsafe { cu::cuDeviceGetPCIBusId(id, len, d) },
        hip => unsafe { hs::cuDeviceGetPCIBusId(id, len, d) })
}

/// Cards of different runtimes cannot address each other: their tensors move through host
/// memory.
pub unsafe fn cuDeviceCanAccessPeer(can: *mut c_int, dev: CUdevice, peer: CUdevice) -> CUresult {
    match (device(dev), device(peer)) {
        (Some((Runtime::Cuda, d)), Some((Runtime::Cuda, p))) => {
            res(unsafe { cu::cuDeviceCanAccessPeer(can, d, p) })
        }
        (Some((Runtime::Hip, d)), Some((Runtime::Hip, p))) => unsafe {
            hs::cuDeviceCanAccessPeer(can, d, p)
        },
        (Some(_), Some(_)) => {
            unsafe { *can = 0 };
            CUresult::CUDA_SUCCESS
        }
        _ => CUresult::CUDA_ERROR_INVALID_DEVICE,
    }
}

/// The contexts, memory pools, events, page-locked host ranges, graphs, executables and
/// functions, each with the runtime that made it.
pub(crate) static CONTEXTS: Owners = Owners::new();
static POOLS: Owners = Owners::new();
pub(crate) static EVENTS: Owners = Owners::new();
static HOST: Owners = Owners::new();
static GRAPHS: Owners = Owners::new();
static EXECS: Owners = Owners::new();
pub(crate) static FUNCTIONS: Owners = Owners::new();

/// The nodes a graph listed, each with its runtime and its graph.
static NODES: Owners<(Runtime, usize)> = Owners::new();

/// The runtime that made a graph node.
#[inline]
fn node_owner(node: CUgraphNode) -> Option<Runtime> {
    sole_runtime().or_else(|| NODES.get(node).map(|(rt, _)| rt))
}

thread_local! {
    /// The runtimes of the contexts the calling thread pushed and has not popped, the last on top.
    static PUSHED: std::cell::RefCell<Vec<Runtime>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub unsafe fn cuDevicePrimaryCtxRetain(ctx: *mut CUcontext, dev: CUdevice) -> CUresult {
    on_device!(dev, |d| cuda => {
        let r = unsafe { cu::cuDevicePrimaryCtxRetain(ctx as *mut cu::CUcontext, d) };
        if r == cu::CUresult::CUDA_SUCCESS {
            CONTEXTS.insert(unsafe { *ctx }, Runtime::Cuda);
        }
        r
    },
    hip => {
        let r = unsafe { hs::cuDevicePrimaryCtxRetain(ctx, d) };
        if r == CUresult::CUDA_SUCCESS {
            CONTEXTS.insert(unsafe { *ctx }, Runtime::Hip);
        }
        r
    })
}

/// Makes `ctx` current on the calling thread, and its runtime the bound one.
pub unsafe fn cuCtxPushCurrent_v2(ctx: CUcontext) -> CUresult {
    let rt = owner(&CONTEXTS, ctx);
    let r = on_owner!(rt, cuda => unsafe { cu::cuCtxPushCurrent_v2(cuh(ctx)) },
        hip => unsafe { hs::cuCtxPushCurrent_v2(ctx) });
    if let (Some(rt), CUresult::CUDA_SUCCESS) = (rt, r) {
        super::super::bind(rt);
        PUSHED.with(|p| p.borrow_mut().push(rt));
    }
    r
}

/// Pops the context the calling thread pushed last, from the runtime that made it; refused when
/// the thread pushed none.
pub unsafe fn cuCtxPopCurrent_v2(ctx: *mut CUcontext) -> CUresult {
    let rt = PUSHED.with(|p| p.borrow_mut().pop());
    on_owner!(rt, cuda => unsafe { cu::cuCtxPopCurrent_v2(ctx as *mut cu::CUcontext) },
        hip => unsafe { hs::cuCtxPopCurrent_v2(ctx) })
}

/// Routes a call on a memory pool to the runtime that made it; refuses a pool no runtime made.
macro_rules! on_pool {
    ($p:expr, cuda => $c:expr, hip => $h:expr) => {
        on_owner!(owner(&POOLS, $p), cuda => $c, hip => $h)
    };
}

pub unsafe fn cuDevicePrimaryCtxRelease_v2(dev: CUdevice) -> CUresult {
    on_device!(dev, |d| cuda => unsafe { cu::cuDevicePrimaryCtxRelease_v2(d) },
        hip => unsafe { hs::cuDevicePrimaryCtxRelease_v2(d) })
}

pub unsafe fn cuDevicePrimaryCtxReset_v2(dev: CUdevice) -> CUresult {
    on_device!(dev, |d| cuda => unsafe { cu::cuDevicePrimaryCtxReset_v2(d) },
        hip => unsafe { hs::cuDevicePrimaryCtxReset_v2(d) })
}

pub unsafe fn cuDevicePrimaryCtxGetState(
    dev: CUdevice,
    flags: *mut c_uint,
    active: *mut c_int,
) -> CUresult {
    on_device!(dev, |d| cuda => unsafe { cu::cuDevicePrimaryCtxGetState(d, flags, active) },
        hip => unsafe { hs::cuDevicePrimaryCtxGetState(d, flags, active) })
}

/// Waits for the context the calling thread made current last: the one it pushed last, or the
/// one its bound runtime holds current. Names no object.
pub unsafe fn cuCtxSynchronize() -> CUresult {
    let rt = PUSHED
        .with(|p| p.borrow().last().copied())
        .unwrap_or_else(bound);
    on_owner!(Some(rt), cuda => unsafe { cu::cuCtxSynchronize() },
        hip => unsafe { hs::cuCtxSynchronize() })
}

/// Page-locked host memory for the card bound on the calling thread, entered as its runtime's.
/// Names no object: the caller binds the card that reads the memory.
pub unsafe fn cuMemHostAlloc(p: *mut *mut c_void, bytes: usize, flags: c_uint) -> CUresult {
    let rt = bound();
    let r = on_owner!(Some(rt), cuda => unsafe { cu::cuMemHostAlloc(p, bytes, flags) },
        hip => unsafe { hs::cuMemHostAlloc(p, bytes, flags) });
    if r == CUresult::CUDA_SUCCESS {
        HOST.insert(unsafe { *p }, rt);
    }
    r
}

pub unsafe fn cuMemFreeHost(p: *mut c_void) -> CUresult {
    let rt = sole_runtime().or(HOST.get(p));
    let r = on_owner!(rt, cuda => unsafe { cu::cuMemFreeHost(p) },
        hip => unsafe { hs::cuMemFreeHost(p) });
    if r == CUresult::CUDA_SUCCESS {
        HOST.remove(p);
    }
    r
}

/// Registers host memory with the card bound on the calling thread, entered as its runtime's.
/// Names no object: the caller binds the card whose copies read the memory.
pub unsafe fn cuMemHostRegister_v2(p: *mut c_void, bytes: usize, flags: c_uint) -> CUresult {
    let rt = bound();
    let r = on_owner!(Some(rt), cuda => unsafe { cu::cuMemHostRegister_v2(p, bytes, flags) },
        hip => unsafe { hs::cuMemHostRegister_v2(p, bytes, flags) });
    if r == CUresult::CUDA_SUCCESS {
        HOST.insert(p, rt);
    }
    r
}

pub unsafe fn cuMemHostUnregister(p: *mut c_void) -> CUresult {
    let rt = sole_runtime().or(HOST.get(p));
    let r = on_owner!(rt, cuda => unsafe { cu::cuMemHostUnregister(p) },
        hip => unsafe { hs::cuMemHostUnregister(p) });
    if r == CUresult::CUDA_SUCCESS {
        HOST.remove(p);
    }
    r
}

/// The runtime that made the page-locked host memory at `p`, as it was allocated or registered.
#[cfg(test)]
pub(crate) fn host_owner(p: *const c_void) -> Option<Runtime> {
    owner(&HOST, p)
}

pub unsafe fn cuMemHostGetDevicePointer_v2(
    d: *mut CUdeviceptr,
    host: *mut c_void,
    flags: c_uint,
) -> CUresult {
    on_owner!(owner(&HOST, host),
        cuda => unsafe { cu::cuMemHostGetDevicePointer_v2(d, host, flags) },
        hip => unsafe { hs::cuMemHostGetDevicePointer_v2(d, host, flags) })
}

pub unsafe fn cuMemcpyHtoD_v2(dst: CUdeviceptr, src: *const c_void, bytes: usize) -> CUresult {
    on_owner!(pointer_owner(dst), cuda => unsafe { cu::cuMemcpyHtoD_v2(dst, src, bytes) },
        hip => unsafe { hs::cuMemcpyHtoD_v2(dst, src, bytes) })
}

pub unsafe fn cuMemcpyDtoH_v2(dst: *mut c_void, src: CUdeviceptr, bytes: usize) -> CUresult {
    on_owner!(pointer_owner(src), cuda => unsafe { cu::cuMemcpyDtoH_v2(dst, src, bytes) },
        hip => unsafe { hs::cuMemcpyDtoH_v2(dst, src, bytes) })
}

pub unsafe fn cuMemcpyHtoDAsync_v2(
    dst: CUdeviceptr,
    src: *const c_void,
    bytes: usize,
    stream: CUstream,
) -> CUresult {
    on_owner!(addressed(stream_owner(stream), dst), cuda => unsafe { cu::cuMemcpyHtoDAsync_v2(dst, src, bytes, cuh(stream)) },
        hip => unsafe { hs::cuMemcpyHtoDAsync_v2(dst, src, bytes, stream) })
}

pub unsafe fn cuMemcpyDtoHAsync_v2(
    dst: *mut c_void,
    src: CUdeviceptr,
    bytes: usize,
    stream: CUstream,
) -> CUresult {
    on_owner!(addressed(stream_owner(stream), src), cuda => unsafe { cu::cuMemcpyDtoHAsync_v2(dst, src, bytes, cuh(stream)) },
        hip => unsafe { hs::cuMemcpyDtoHAsync_v2(dst, src, bytes, stream) })
}

pub unsafe fn cuMemcpyDtoDAsync_v2(
    dst: CUdeviceptr,
    src: CUdeviceptr,
    bytes: usize,
    stream: CUstream,
) -> CUresult {
    on_owner!(addressed(addressed(stream_owner(stream), src), dst),
        cuda => unsafe { cu::cuMemcpyDtoDAsync_v2(dst, src, bytes, cuh(stream)) },
        hip => unsafe { hs::cuMemcpyDtoDAsync_v2(dst, src, bytes, stream) })
}

pub unsafe fn cuMemcpy2DAsync_v2(desc: *const CUDA_MEMCPY2D, stream: CUstream) -> CUresult {
    let d = unsafe { &*desc };
    let mut rt = stream_owner(stream);
    if d.srcMemoryType == CUmemorytype::CU_MEMORYTYPE_DEVICE {
        rt = addressed(rt, d.srcDevice);
    }
    if d.dstMemoryType == CUmemorytype::CU_MEMORYTYPE_DEVICE {
        rt = addressed(rt, d.dstDevice);
    }
    match rt {
        None => CUresult::CUDA_ERROR_INVALID_HANDLE,
        Some(Runtime::Hip) => unsafe { hs::cuMemcpy2DAsync_v2(desc, stream) },
        Some(Runtime::Cuda) => {
            let d = unsafe { &*desc };
            // SAFETY: both memory types carry CUDA's own numbers.
            let c = cu::CUDA_MEMCPY2D {
                srcXInBytes: d.srcXInBytes,
                srcY: d.srcY,
                srcMemoryType: unsafe { same(d.srcMemoryType) },
                srcHost: d.srcHost,
                srcDevice: d.srcDevice,
                srcArray: cuh(d.srcArray),
                srcPitch: d.srcPitch,
                dstXInBytes: d.dstXInBytes,
                dstY: d.dstY,
                dstMemoryType: unsafe { same(d.dstMemoryType) },
                dstHost: d.dstHost,
                dstDevice: d.dstDevice,
                dstArray: cuh(d.dstArray),
                dstPitch: d.dstPitch,
                WidthInBytes: d.WidthInBytes,
                Height: d.Height,
            };
            res(unsafe { cu::cuMemcpy2DAsync_v2(&c, cuh(stream)) })
        }
    }
}

pub unsafe fn cuMemsetD8_v2(dst: CUdeviceptr, value: u8, n: usize) -> CUresult {
    on_owner!(pointer_owner(dst), cuda => unsafe { cu::cuMemsetD8_v2(dst, value, n) },
        hip => unsafe { hs::cuMemsetD8_v2(dst, value, n) })
}

pub unsafe fn cuMemsetD8Async(dst: CUdeviceptr, value: u8, n: usize, stream: CUstream) -> CUresult {
    on_owner!(addressed(stream_owner(stream), dst), cuda => unsafe { cu::cuMemsetD8Async(dst, value, n, cuh(stream)) },
        hip => unsafe { hs::cuMemsetD8Async(dst, value, n, stream) })
}

pub unsafe fn cuStreamQuery(stream: CUstream) -> CUresult {
    on_stream!(stream, cuda => unsafe { cu::cuStreamQuery(cuh(stream)) },
        hip => unsafe { hs::cuStreamQuery(stream) })
}

pub unsafe fn cuStreamSynchronize(stream: CUstream) -> CUresult {
    on_stream!(stream, cuda => unsafe { cu::cuStreamSynchronize(cuh(stream)) },
        hip => unsafe { hs::cuStreamSynchronize(stream) })
}

pub unsafe fn cuMemFreeAsync(dptr: CUdeviceptr, stream: CUstream) -> CUresult {
    on_owner!(addressed(stream_owner(stream), dptr), cuda => unsafe { cu::cuMemFreeAsync(dptr, cuh(stream)) },
        hip => unsafe { hs::cuMemFreeAsync(dptr, stream) })
}

pub unsafe fn cuStreamIsCapturing(
    stream: CUstream,
    status: *mut CUstreamCaptureStatus,
) -> CUresult {
    match stream_owner(stream) {
        None => CUresult::CUDA_ERROR_INVALID_HANDLE,
        Some(Runtime::Hip) => unsafe { hs::cuStreamIsCapturing(stream, status) },
        Some(Runtime::Cuda) => {
            let mut s = cu::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
            let r = res(unsafe { cu::cuStreamIsCapturing(cuh(stream), &mut s) });
            if r == CUresult::CUDA_SUCCESS {
                unsafe {
                    *status = match s {
                        cu::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE => {
                            CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
                        }
                        cu::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE => {
                            CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE
                        }
                        _ => CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_INVALIDATED,
                    }
                };
            }
            r
        }
    }
}

pub unsafe fn cuStreamBeginCapture_v2(stream: CUstream, mode: CUstreamCaptureMode) -> CUresult {
    on_stream!(stream, cuda => unsafe { cu::cuStreamBeginCapture_v2(cuh(stream), same(mode)) },
        hip => unsafe { hs::cuStreamBeginCapture_v2(stream, mode) })
}

/// Ends a capture; the graph it returns is entered as the stream's runtime's.
pub unsafe fn cuStreamEndCapture(stream: CUstream, graph: *mut CUgraph) -> CUresult {
    let rt = stream_owner(stream);
    let r = on_owner!(rt, cuda => unsafe { cu::cuStreamEndCapture(cuh(stream), graph as *mut cu::CUgraph) },
        hip => unsafe { hs::cuStreamEndCapture(stream, graph) });
    if let (Some(rt), CUresult::CUDA_SUCCESS) = (rt, r) {
        let g = unsafe { *graph };
        if !g.is_null() {
            GRAPHS.insert(g, rt);
        }
    }
    r
}

pub unsafe fn cuEventRecordWithFlags(event: CUevent, stream: CUstream, flags: c_uint) -> CUresult {
    on_owner!(both(stream_owner(stream), owner(&EVENTS, event)),
        cuda => unsafe { cu::cuEventRecordWithFlags(cuh(event), cuh(stream), flags) },
        hip => unsafe { hs::cuEventRecordWithFlags(event, stream, flags) })
}

/// Lists a graph's nodes; each one listed is entered as the graph's runtime's.
pub unsafe fn cuGraphGetNodes(graph: CUgraph, nodes: *mut CUgraphNode, n: *mut usize) -> CUresult {
    let rt = owner(&GRAPHS, graph);
    let r = on_owner!(rt, cuda => unsafe { cu::cuGraphGetNodes(cuh(graph), nodes as *mut cu::CUgraphNode, n) },
        hip => unsafe { hs::cuGraphGetNodes(graph, nodes, n) });
    if let (Some(rt), CUresult::CUDA_SUCCESS, false) = (rt, r, nodes.is_null()) {
        for i in 0..unsafe { *n } {
            NODES.insert(unsafe { *nodes.add(i) }, (rt, graph as usize));
        }
    }
    r
}

pub unsafe fn cuGraphNodeGetType(node: CUgraphNode, ty: *mut CUgraphNodeType) -> CUresult {
    match node_owner(node) {
        None => CUresult::CUDA_ERROR_INVALID_HANDLE,
        Some(Runtime::Hip) => unsafe { hs::cuGraphNodeGetType(node, ty) },
        Some(Runtime::Cuda) => {
            let mut t = cu::CUgraphNodeType::CU_GRAPH_NODE_TYPE_EMPTY;
            let r = res(unsafe { cu::cuGraphNodeGetType(cuh(node), &mut t) });
            if r == CUresult::CUDA_SUCCESS {
                unsafe { *ty = CUgraphNodeType::from_hip(t as u32 as c_int) };
            }
            r
        }
    }
}

pub unsafe fn cuGraphNodeSetEnabled(exec: CUgraphExec, node: CUgraphNode, on: c_uint) -> CUresult {
    on_owner!(both(owner(&EXECS, exec), node_owner(node)),
        cuda => unsafe { cu::cuGraphNodeSetEnabled(cuh(exec), cuh(node), on) },
        hip => unsafe { hs::cuGraphNodeSetEnabled(exec, node, on) })
}

/// A kernel node's parameters; the function they name is entered as the node's runtime's.
pub unsafe fn cuGraphKernelNodeGetParams_v2(
    node: CUgraphNode,
    params: *mut CUDA_KERNEL_NODE_PARAMS,
) -> CUresult {
    let rt = node_owner(node);
    let r = kernel_node_params(rt, node, params);
    if let (Some(rt), CUresult::CUDA_SUCCESS) = (rt, r) {
        FUNCTIONS.insert(unsafe { (*params).func }, rt);
    }
    r
}

unsafe fn kernel_node_params(
    rt: Option<Runtime>,
    node: CUgraphNode,
    params: *mut CUDA_KERNEL_NODE_PARAMS,
) -> CUresult {
    match rt {
        None => CUresult::CUDA_ERROR_INVALID_HANDLE,
        Some(Runtime::Hip) => unsafe { hs::cuGraphKernelNodeGetParams_v2(node, params) },
        Some(Runtime::Cuda) => {
            // SAFETY: an all-zero parameter block is a valid one for the driver to fill.
            let mut p: cu::CUDA_KERNEL_NODE_PARAMS = unsafe { std::mem::zeroed() };
            let r = res(unsafe { cu::cuGraphKernelNodeGetParams_v2(cuh(node), &mut p) });
            if r == CUresult::CUDA_SUCCESS {
                unsafe {
                    *params = CUDA_KERNEL_NODE_PARAMS {
                        func: cuh(p.func),
                        gridDimX: p.gridDimX,
                        gridDimY: p.gridDimY,
                        gridDimZ: p.gridDimZ,
                        blockDimX: p.blockDimX,
                        blockDimY: p.blockDimY,
                        blockDimZ: p.blockDimZ,
                        sharedMemBytes: p.sharedMemBytes,
                        kernelParams: p.kernelParams,
                        extra: p.extra,
                        kern: cuh(p.kern),
                        ctx: cuh(p.ctx),
                    }
                };
            }
            r
        }
    }
}

pub unsafe fn cuFuncGetName(name: *mut *const c_char, func: CUfunction) -> CUresult {
    on_owner!(owner(&FUNCTIONS, func), cuda => unsafe { cu::cuFuncGetName(name, cuh(func)) },
        hip => unsafe { hs::cuFuncGetName(name, func) })
}

pub unsafe fn cuGraphExecUpdate_v2(
    exec: CUgraphExec,
    graph: CUgraph,
    info: *mut CUgraphExecUpdateResultInfo,
) -> CUresult {
    match both(owner(&EXECS, exec), owner(&GRAPHS, graph)) {
        None => CUresult::CUDA_ERROR_INVALID_HANDLE,
        Some(Runtime::Hip) => unsafe { hs::cuGraphExecUpdate_v2(exec, graph, info) },
        Some(Runtime::Cuda) => {
            // SAFETY: an all-zero report is a valid one for the driver to fill.
            let mut i: cu::CUgraphExecUpdateResultInfo = unsafe { std::mem::zeroed() };
            let r = res(unsafe { cu::cuGraphExecUpdate_v2(cuh(exec), cuh(graph), &mut i) });
            if !info.is_null() {
                let result =
                    if i.result == cu::CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_SUCCESS {
                        CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_SUCCESS
                    } else {
                        CUgraphExecUpdateResult::CU_GRAPH_EXEC_UPDATE_ERROR
                    };
                unsafe {
                    *info = CUgraphExecUpdateResultInfo {
                        result,
                        errorNode: cuh(i.errorNode),
                        errorFromNode: cuh(i.errorFromNode),
                    }
                };
            }
            r
        }
    }
}

/// Instantiates a graph; the executable is entered as the graph's runtime's.
pub unsafe fn cuGraphInstantiateWithFlags(
    exec: *mut CUgraphExec,
    graph: CUgraph,
    flags: u64,
) -> CUresult {
    let rt = owner(&GRAPHS, graph);
    let r = on_owner!(rt, cuda => unsafe { cu::cuGraphInstantiateWithFlags(exec as *mut cu::CUgraphExec, cuh(graph), flags) },
        hip => unsafe { hs::cuGraphInstantiateWithFlags(exec, graph, flags) });
    if let (Some(rt), CUresult::CUDA_SUCCESS) = (rt, r) {
        EXECS.insert(unsafe { *exec }, rt);
    }
    r
}

pub unsafe fn cuGraphExecDestroy(exec: CUgraphExec) -> CUresult {
    let r = on_owner!(owner(&EXECS, exec), cuda => unsafe { cu::cuGraphExecDestroy(cuh(exec)) },
        hip => unsafe { hs::cuGraphExecDestroy(exec) });
    if r == CUresult::CUDA_SUCCESS {
        EXECS.remove(exec);
    }
    r
}

/// Destroys a graph, and forgets it and the nodes it listed.
pub unsafe fn cuGraphDestroy(graph: CUgraph) -> CUresult {
    let r = on_owner!(owner(&GRAPHS, graph), cuda => unsafe { cu::cuGraphDestroy(cuh(graph)) },
        hip => unsafe { hs::cuGraphDestroy(graph) });
    if r == CUresult::CUDA_SUCCESS {
        GRAPHS.remove(graph);
        NODES.remove_where(|&(_, g)| g == graph as usize);
    }
    r
}

pub unsafe fn cuGraphLaunch(exec: CUgraphExec, stream: CUstream) -> CUresult {
    on_owner!(both(stream_owner(stream), owner(&EXECS, exec)),
        cuda => unsafe { cu::cuGraphLaunch(cuh(exec), cuh(stream)) },
        hip => unsafe { hs::cuGraphLaunch(exec, stream) })
}

pub unsafe fn cuGraphUpload(exec: CUgraphExec, stream: CUstream) -> CUresult {
    on_owner!(both(stream_owner(stream), owner(&EXECS, exec)),
        cuda => unsafe { cu::cuGraphUpload(cuh(exec), cuh(stream)) },
        hip => unsafe { hs::cuGraphUpload(exec, stream) })
}

pub unsafe fn cuDeviceGetDefaultMemPool(pool: *mut CUmemoryPool, dev: CUdevice) -> CUresult {
    on_device!(dev, |d| cuda => {
        let r = unsafe { cu::cuDeviceGetDefaultMemPool(pool as *mut cu::CUmemoryPool, d) };
        if r == cu::CUresult::CUDA_SUCCESS {
            POOLS.insert(unsafe { *pool }, Runtime::Cuda);
        }
        r
    },
    hip => {
        let r = unsafe { hs::cuDeviceGetDefaultMemPool(pool, d) };
        if r == CUresult::CUDA_SUCCESS {
            POOLS.insert(unsafe { *pool }, Runtime::Hip);
        }
        r
    })
}

pub unsafe fn cuMemPoolGetAttribute(
    pool: CUmemoryPool,
    attr: CUmemPool_attribute,
    value: *mut c_void,
) -> CUresult {
    on_pool!(pool, cuda => unsafe { cu::cuMemPoolGetAttribute(cuh(pool), same(attr), value) },
        hip => unsafe { hs::cuMemPoolGetAttribute(pool, attr, value) })
}

pub unsafe fn cuMemPoolSetAttribute(
    pool: CUmemoryPool,
    attr: CUmemPool_attribute,
    value: *mut c_void,
) -> CUresult {
    on_pool!(pool, cuda => unsafe { cu::cuMemPoolSetAttribute(cuh(pool), same(attr), value) },
        hip => unsafe { hs::cuMemPoolSetAttribute(pool, attr, value) })
}

pub unsafe fn cuMemPoolDestroy(pool: CUmemoryPool) -> CUresult {
    let r = on_pool!(pool, cuda => unsafe { cu::cuMemPoolDestroy(cuh(pool)) },
        hip => unsafe { hs::cuMemPoolDestroy(pool) });
    if r == CUresult::CUDA_SUCCESS {
        POOLS.remove(pool);
    }
    r
}

pub unsafe fn cuMemPoolTrimTo(pool: CUmemoryPool, keep: usize) -> CUresult {
    on_pool!(pool, cuda => unsafe { cu::cuMemPoolTrimTo(cuh(pool), keep) },
        hip => unsafe { hs::cuMemPoolTrimTo(pool, keep) })
}

/// A memory location with its card numbered in its own runtime, and that runtime; `None` for a
/// card no runtime lists.
fn locate(l: CUmemLocation) -> Option<(Option<Runtime>, CUmemLocation)> {
    if l.type_ != CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE {
        return Some((None, l));
    }
    let (rt, local) = device(l.id)?;
    Some((
        Some(rt),
        CUmemLocation {
            type_: l.type_,
            id: local,
        },
    ))
}

fn cuda_location(l: CUmemLocation) -> cu::CUmemLocation {
    // SAFETY: an all-zero location is a valid one; both fields are set below.
    let mut c: cu::CUmemLocation = unsafe { std::mem::zeroed() };
    c.type_ = unsafe { same(l.type_) };
    c.id = l.id;
    c
}

pub unsafe fn cuMemPoolCreate(pool: *mut CUmemoryPool, props: *const CUmemPoolProps) -> CUresult {
    let mut p = unsafe { *props };
    let Some((rt, location)) = locate(p.location) else {
        return CUresult::CUDA_ERROR_INVALID_DEVICE;
    };
    p.location = location;
    // A pool of host memory names no card: it is the bound runtime's.
    match rt.unwrap_or_else(bound) {
        Runtime::Hip => {
            let r = unsafe { hs::cuMemPoolCreate(pool, &p) };
            if r == CUresult::CUDA_SUCCESS {
                POOLS.insert(unsafe { *pool }, Runtime::Hip);
            }
            r
        }
        Runtime::Cuda => {
            // SAFETY: all-zero properties are valid ones; the fields in use are set below.
            let mut c: cu::CUmemPoolProps = unsafe { std::mem::zeroed() };
            c.allocType = unsafe { same(p.allocType) };
            c.handleTypes = unsafe { same(p.handleTypes) };
            c.location = cuda_location(p.location);
            c.win32SecurityAttributes = p.win32SecurityAttributes;
            c.maxSize = p.maxSize;
            c.usage = p.usage;
            let r = res(unsafe { cu::cuMemPoolCreate(pool as *mut cu::CUmemoryPool, &c) });
            if r == CUresult::CUDA_SUCCESS {
                POOLS.insert(unsafe { *pool }, Runtime::Cuda);
            }
            r
        }
    }
}

pub unsafe fn cuMemAllocFromPoolAsync(
    d: *mut CUdeviceptr,
    bytes: usize,
    pool: CUmemoryPool,
    stream: CUstream,
) -> CUresult {
    on_owner!(both(stream_owner(stream), owner(&POOLS, pool)),
        cuda => unsafe { cu::cuMemAllocFromPoolAsync(d, bytes, cuh(pool), cuh(stream)) },
        hip => unsafe { hs::cuMemAllocFromPoolAsync(d, bytes, pool, stream) })
}

pub unsafe fn cuMemGetAllocationGranularity(
    granularity: *mut usize,
    prop: *const CUmemAllocationProp,
    option: CUmemAllocationGranularity_flags,
) -> CUresult {
    let mut p = unsafe { *prop };
    let Some((rt, location)) = locate(p.location) else {
        return CUresult::CUDA_ERROR_INVALID_DEVICE;
    };
    p.location = location;
    // A location on the host names no card: the bound runtime answers.
    match rt.unwrap_or_else(bound) {
        Runtime::Hip => unsafe { hs::cuMemGetAllocationGranularity(granularity, &p, option) },
        Runtime::Cuda => {
            // SAFETY: all-zero properties are valid ones; the fields in use are set below.
            let mut c: cu::CUmemAllocationProp = unsafe { std::mem::zeroed() };
            c.type_ = unsafe { same(p.type_) };
            c.requestedHandleTypes = unsafe { same(p.requestedHandleTypes) };
            c.location = cuda_location(p.location);
            c.win32HandleMetaData = p.win32HandleMetaData;
            c.allocFlags.compressionType = p.allocFlags.compressionType;
            c.allocFlags.gpuDirectRDMACapable = p.allocFlags.gpuDirectRDMACapable;
            c.allocFlags.usage = p.allocFlags.usage;
            res(unsafe { cu::cuMemGetAllocationGranularity(granularity, &c, same(option)) })
        }
    }
}

pub unsafe fn cuDeviceGetGraphMemAttribute(
    dev: CUdevice,
    attr: CUgraphMem_attribute,
    value: *mut c_void,
) -> CUresult {
    on_device!(dev, |d| cuda => unsafe { cu::cuDeviceGetGraphMemAttribute(d, same(attr), value) },
        hip => unsafe { hs::cuDeviceGetGraphMemAttribute(d, attr, value) })
}

pub unsafe fn cuDeviceGraphMemTrim(dev: CUdevice) -> CUresult {
    on_device!(dev, |d| cuda => unsafe { cu::cuDeviceGraphMemTrim(d) },
        hip => unsafe { hs::cuDeviceGraphMemTrim(d) })
}

#[cfg(test)]
mod tests {
    use super::super::result;
    use super::super::CudaContext;
    use super::*;

    /// The NVIDIA card and the AMD card of the process, when it has both.
    fn both_cards() -> Option<(usize, usize)> {
        let cards = topology().count();
        let nvidia = (0..cards).find(|&o| topology().is_cuda(o))?;
        let amd = (0..cards).find(|&o| !topology().is_cuda(o))?;
        Some((nvidia, amd))
    }

    /// A graph, its executable and nodes, a page-locked host buffer, device copies and a
    /// launcher's stream, each made on one card, are handled by that card's runtime while the
    /// thread is bound to the other card.
    /// A graph and a host buffer no runtime made are refused.
    #[test]
    #[cfg_attr(
        not(feature = "card-tests"),
        ignore = "needs an NVIDIA card and an AMD card"
    )]
    fn objects_of_one_runtime_go_to_it_while_the_other_is_bound() {
        let Some((nvidia, amd)) = both_cards() else {
            return;
        };
        for (card, other) in [(nvidia, amd), (amd, nvidia)] {
            let ctx = CudaContext::new(card).unwrap();
            let other_ctx = CudaContext::new(other).unwrap();
            let stream = ctx.new_stream().unwrap();
            let other_stream = other_ctx.new_stream().unwrap();
            let mut data = stream.clone_htod(&[1u32; 4]).unwrap();
            stream.synchronize().unwrap();
            let addr = data.cu_device_ptr;

            stream
                .begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
                .unwrap();
            stream.memset_zeros(&mut data).unwrap();
            let graph = unsafe { result::stream::end_capture(stream.cu_stream()) }.unwrap();
            assert!(!graph.is_null());

            other_ctx.bind_to_thread().unwrap();
            let flags = CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH;
            let exec = unsafe { result::graph::instantiate(graph, flags) }
                .unwrap_or_else(|e| panic!("card {card}: instantiate under card {other}: {e:?}"));
            let mut n = 0usize;
            unsafe { cuGraphGetNodes(graph, std::ptr::null_mut(), &mut n) }
                .result()
                .unwrap();
            assert!(n >= 1);
            let mut nodes = vec![std::ptr::null_mut(); n];
            unsafe { cuGraphGetNodes(graph, nodes.as_mut_ptr(), &mut n) }
                .result()
                .unwrap();
            let mut ty = CUgraphNodeType::CU_GRAPH_NODE_TYPE_EMPTY;
            unsafe { cuGraphNodeGetType(nodes[0], &mut ty) }
                .result()
                .unwrap();
            unsafe { cuGraphNodeSetEnabled(exec, nodes[0], 1) }
                .result()
                .unwrap();
            unsafe { result::graph::launch(exec, stream.cu_stream()) }
                .unwrap_or_else(|e| panic!("card {card}: launch under card {other}: {e:?}"));
            stream.synchronize().unwrap();
            assert_eq!(stream.clone_dtoh(&data).unwrap(), [0; 4]);

            other_ctx.bind_to_thread().unwrap();
            unsafe { result::graph::exec_destroy(exec) }.unwrap();
            unsafe { result::graph::destroy(graph) }.unwrap();
            assert_eq!(
                unsafe { cuGraphDestroy(graph) },
                CUresult::CUDA_ERROR_INVALID_HANDLE,
                "a destroyed graph is no runtime's"
            );

            // Copies both ways, and a fill, on the card's memory under the other card.
            let seven = [7u32; 4];
            unsafe { cuMemcpyHtoD_v2(addr, seven.as_ptr() as *const c_void, 16) }
                .result()
                .unwrap_or_else(|e| panic!("card {card}: copy in under card {other}: {e:?}"));
            let mut back = [0u32; 4];
            unsafe { cuMemcpyDtoH_v2(back.as_mut_ptr() as *mut c_void, addr, 16) }
                .result()
                .unwrap();
            assert_eq!(back, seven);
            unsafe { cuMemsetD8_v2(addr, 0, 16) }.result().unwrap();
            unsafe { cuMemcpyDtoH_v2(back.as_mut_ptr() as *mut c_void, addr, 16) }
                .result()
                .unwrap();
            assert_eq!(back, [0; 4]);

            // A copy from the card to the other card's memory goes through the host.
            stream.memcpy_htod(&[3u32; 4], &mut data).unwrap();
            let mut there = other_stream.alloc_zeros::<u32>(4).unwrap();
            other_stream.memcpy_dtod(&data, &mut there).unwrap();
            assert_eq!(other_stream.clone_dtoh(&there).unwrap(), [3; 4]);

            // Page-locked memory the card maps, freed under the other card.
            ctx.bind_to_thread().unwrap();
            let host = unsafe { result::malloc_host(64, CU_MEMHOSTALLOC_DEVICEMAP) }.unwrap();
            other_ctx.bind_to_thread().unwrap();
            let mut mapped: CUdeviceptr = 0;
            unsafe { cuMemHostGetDevicePointer_v2(&mut mapped, host, 0) }
                .result()
                .unwrap();
            assert_ne!(mapped, 0);
            assert_eq!(host_owner(host), Some(topology().locate(card).unwrap().0));
            unsafe { result::free_host(host) }.unwrap();
            assert_eq!(
                unsafe { cuMemFreeHost(host) },
                CUresult::CUDA_ERROR_INVALID_HANDLE,
                "freed host memory is no runtime's"
            );

            // A launcher on the card's stream runs in the card's library.
            assert_eq!(
                crate::tensor::gpu_runtime::launch_library(Some(stream.cu_stream() as usize)),
                Some(!topology().is_cuda(card))
            );
            let unknown = 0u64;
            assert_eq!(
                crate::tensor::gpu_runtime::launch_library(Some(&unknown as *const u64 as usize)),
                None
            );

            // The card answers after all of it.
            ctx.bind_to_thread().unwrap();
            ctx.synchronize()
                .unwrap_or_else(|e| panic!("card {card}: {e:?}"));
            other_ctx
                .synchronize()
                .unwrap_or_else(|e| panic!("card {other}: {e:?}"));
            ctx.check_err().unwrap();
            other_ctx.check_err().unwrap();
        }
    }
}
