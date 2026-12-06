//! Both runtimes in one process: the items of the surface the GPU paths use, each one calling
//! `cudarc` for an NVIDIA card and the HIP implementation for an AMD card.
//!
//! The cards are numbered NVIDIA first, then AMD: ordinal `i` is CUDA's device `i` below the
//! CUDA count, HIP's device `i - cuda` above it. A runtime whose libraries do not open lists no
//! card, so a machine with one vendor's stack lists that vendor's cards only.
//!
//! The types are the HIP implementation's, which carry CUDA's names and numbers; an NVIDIA call
//! converts them to `cudarc`'s at the call. A raw call is routed by what it names: a device by
//! its ordinal, a handle or a pointer by the runtime that made it. A handle no runtime of the
//! process made is refused, never forwarded. Only a call that names no object goes to the
//! runtime bound on the calling thread, which every context operation sets.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

pub mod cublas;
pub mod cublaslt;
pub mod driver;
pub mod nccl;
pub mod nvrtc;

/// The runtime that owns a card or a handle.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub(crate) enum Runtime {
    Cuda,
    Hip,
}

/// How many cards each runtime lists.
#[derive(Debug)]
pub(crate) struct Topology {
    pub cuda: usize,
    pub hip: usize,
}

impl Topology {
    /// Whether `ordinal` is an NVIDIA card.
    pub fn is_cuda(&self, ordinal: usize) -> bool {
        ordinal < self.cuda
    }

    /// The runtime of `ordinal` and its number there; `None` past the last card.
    pub fn locate(&self, ordinal: usize) -> Option<(Runtime, usize)> {
        if ordinal < self.cuda {
            Some((Runtime::Cuda, ordinal))
        } else if ordinal < self.cuda + self.hip {
            Some((Runtime::Hip, ordinal - self.cuda))
        } else {
            None
        }
    }

    /// The ordinal of a runtime's device `local`.
    pub fn global(&self, runtime: Runtime, local: usize) -> usize {
        match runtime {
            Runtime::Cuda => local,
            Runtime::Hip => self.cuda + local,
        }
    }

    /// Every card, both runtimes.
    pub fn count(&self) -> usize {
        self.cuda + self.hip
    }
}

/// Whether every library the CUDA paths need opens: the driver, NVRTC, cuBLAS and cuBLASLt.
pub(crate) fn cuda_usable() -> bool {
    static USABLE: OnceLock<bool> = OnceLock::new();
    *USABLE.get_or_init(|| unsafe {
        cudarc::driver::sys::is_culib_present()
            && cudarc::nvrtc::sys::is_culib_present()
            && cudarc::cublas::sys::is_culib_present()
            && cudarc::cublaslt::sys::is_culib_present()
    })
}

/// Whether every library the HIP paths need opens: the runtime, hipRTC, hipBLAS and hipBLASLt.
pub(crate) fn hip_usable() -> bool {
    static USABLE: OnceLock<bool> = OnceLock::new();
    *USABLE.get_or_init(|| unsafe {
        super::hip::driver::sys::is_culib_present()
            && super::hip::nvrtc::sys::is_culib_present()
            && super::hip::cublas::sys::is_culib_present()
            && super::hip::cublaslt::sys::is_culib_present()
    })
}

/// The cards of both runtimes, counted once.
pub(crate) fn topology() -> &'static Topology {
    static TOPOLOGY: OnceLock<Topology> = OnceLock::new();
    TOPOLOGY.get_or_init(|| {
        // The libraries an archive carries beside the executable are opened before the probes.
        let _ = crate::tensor::cuda::runtime::usable();
        let cuda = if crate::gpu::backends::allows(crate::gpu::backends::Backend::Cuda)
            && cuda_usable()
            && cudarc::driver::result::init().is_ok()
        {
            cudarc::driver::result::device::get_count()
                .unwrap_or(0)
                .max(0) as usize
        } else {
            0
        };
        let hip = if crate::gpu::backends::allows(crate::gpu::backends::Backend::Rocm)
            && hip_usable()
            && super::hip::driver::result::init().is_ok()
        {
            super::hip::driver::result::device::get_count()
                .unwrap_or(0)
                .max(0) as usize
        } else {
            0
        };
        tracing::info!(
            "GPU runtimes: {cuda} NVIDIA card(s) through CUDA, {hip} AMD card(s) through HIP"
        );
        Topology { cuda, hip }
    })
}

thread_local! {
    static BOUND: Cell<Option<Runtime>> = const { Cell::new(None) };
}

/// The runtime a thread uses before any context is bound on it: the one that lists cards, CUDA
/// when both do, and a runtime whose libraries open when neither does.
fn default_runtime() -> Runtime {
    let t = topology();
    if t.cuda > 0 || (t.hip == 0 && cuda_usable()) {
        Runtime::Cuda
    } else {
        Runtime::Hip
    }
}

/// The runtime bound on the calling thread.
#[inline]
pub(crate) fn bound() -> Runtime {
    BOUND.with(|b| b.get()).unwrap_or_else(|| {
        let rt = default_runtime();
        BOUND.with(|b| b.set(Some(rt)));
        rt
    })
}

/// Records `runtime` as the one bound on the calling thread.
#[inline]
pub(crate) fn bind(runtime: Runtime) {
    BOUND.with(|b| b.set(Some(runtime)));
}

/// Whether the HIP runtime is bound on the calling thread.
#[inline]
pub(crate) fn bound_is_hip() -> bool {
    bound() == Runtime::Hip
}

/// The runtime that made each raw handle of one kind, for the calls that name a handle.
///
/// A handle is entered when its runtime makes it and removed when that runtime destroys it.
/// A handle no entry names has no known owner: the call that names it is refused.
pub(crate) struct Owners<V: Copy = Runtime>(OnceLock<RwLock<HashMap<usize, V>>>);

impl<V: Copy> Owners<V> {
    pub const fn new() -> Self {
        Self(OnceLock::new())
    }

    fn map(&self) -> &RwLock<HashMap<usize, V>> {
        self.0.get_or_init(|| RwLock::new(HashMap::new()))
    }

    pub fn insert<T>(&self, h: *const T, owner: V) {
        self.map()
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(h as usize, owner);
    }

    pub fn remove<T>(&self, h: *const T) -> Option<V> {
        self.map()
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&(h as usize))
    }

    pub fn get<T>(&self, h: *const T) -> Option<V> {
        self.map()
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(h as usize))
            .copied()
    }

    /// Removes every entry `drop` selects.
    pub fn remove_where(&self, mut drop: impl FnMut(&V) -> bool) {
        self.map()
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|_, v| !drop(v));
    }
}

/// The runtime every handle belongs to when only one runtime lists cards: the other one opens
/// no context and makes no handle.
/// `None` when both list cards.
#[inline]
pub(crate) fn sole_runtime() -> Option<Runtime> {
    let t = topology();
    match (t.cuda, t.hip) {
        (0, 0) => Some(bound()),
        (_, 0) => Some(Runtime::Cuda),
        (0, _) => Some(Runtime::Hip),
        _ => None,
    }
}

/// The streams each runtime made.
pub(crate) static STREAMS: Owners = Owners::new();

/// Bumped each time a stream leaves [`STREAMS`]: a thread's remembered lookup is stale once it
/// moves.
static STREAMS_REMOVED: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// The calling thread's last stream lookup: the count of removals it was made at, the
    /// stream and its runtime.
    static LAST_STREAM: Cell<(u64, usize, Option<Runtime>)> = const { Cell::new((u64::MAX, 0, None)) };
}

/// Enters `stream` as made by `owner`.
pub(crate) fn add_stream<T>(stream: *mut T, owner: Runtime) {
    STREAMS.insert(stream, owner);
}

/// Removes `stream`, which its runtime destroys.
pub(crate) fn remove_stream<T>(stream: *mut T) {
    STREAMS.remove(stream);
    STREAMS_REMOVED.fetch_add(1, Ordering::AcqRel);
}

/// The runtime that made `stream`.
///
/// `None` for a stream no runtime of this process made.
/// `None` for the null stream when both runtimes list cards: it names the default stream of
/// whichever runtime the thread has bound, not one object.
#[inline]
pub(crate) fn stream_owner<T>(stream: *mut T) -> Option<Runtime> {
    if let Some(rt) = sole_runtime() {
        return Some(rt);
    }
    if stream.is_null() {
        return None;
    }
    let removed = STREAMS_REMOVED.load(Ordering::Acquire);
    let (at, last, rt) = LAST_STREAM.with(Cell::get);
    if at == removed && last == stream as usize && rt.is_some() {
        return rt;
    }
    let rt = STREAMS.get(stream);
    LAST_STREAM.with(|l| l.set((removed, stream as usize, rt)));
    rt
}

/// Whether the AMD library of a kernel launcher runs a launch on `stream`; `None` for a stream
/// no runtime of this process made.
pub(crate) fn launch_is_hip(stream: usize) -> Option<bool> {
    stream_owner(stream as *mut std::ffi::c_void).map(|rt| rt == Runtime::Hip)
}

/// CUDA's description of a status, for an error raised on a thread bound to CUDA.
pub(crate) fn cuda_error_string(e: driver::sys::CUresult) -> Option<String> {
    if bound() != Runtime::Cuda || !cuda_usable() {
        return None;
    }
    let e = cudarc::driver::DriverError(driver::sys::to_cuda_result(e)?);
    e.error_string()
        .ok()
        .map(|s| s.to_string_lossy().into_owned())
}
