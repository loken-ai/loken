//! The GPU runtime the tensor layer and the kernels run on, reached through this one module.
//!
//! With the `cuda` feature alone it is the published `cudarc` crate, re-exported as it is: the
//! driver, the libraries (cuBLAS, cuBLASLt, NVRTC, NCCL) and their raw bindings. With `rocm`
//! alone it is the HIP implementation of the same surface. With both, every item dispatches on
//! the runtime that owns it: the cards are numbered NVIDIA first, then AMD, and each context
//! knows which runtime opened it. Every GPU path names `crate::tensor::gpu_runtime::...`, so the
//! callers do not change between the three builds.

#[cfg(all(feature = "cuda", not(feature = "rocm")))]
pub use cudarc::{cublas, cublaslt, driver, nccl, nvrtc};

// Beside CUDA, only the part of the HIP surface the dispatch calls is used.
#[cfg(feature = "rocm")]
#[cfg_attr(feature = "cuda", allow(dead_code, unused_imports))]
mod hip;
#[cfg(all(feature = "rocm", not(feature = "cuda")))]
pub use hip::{cublas, cublaslt, driver, nccl, nvrtc};

#[cfg(all(feature = "cuda", feature = "rocm"))]
mod dual;
#[cfg(all(feature = "cuda", feature = "rocm"))]
pub use dual::{cublas, cublaslt, driver, nccl, nvrtc};

#[cfg(not(any(feature = "cuda", feature = "rocm")))]
compile_error!("the gpu feature needs a runtime feature: cuda or rocm");

/// Whether the card of `ordinal` is driven by NVIDIA's runtime: kernels written in NVIDIA's own
/// instructions run only there, whatever a card reports about itself.
pub fn is_nvidia_ordinal(ordinal: usize) -> bool {
    #[cfg(all(feature = "cuda", feature = "rocm"))]
    return dual::topology().is_cuda(ordinal);
    #[cfg(not(all(feature = "cuda", feature = "rocm")))]
    {
        let _ = ordinal;
        cfg!(feature = "cuda")
    }
}

/// Whether every card the process lists is an NVIDIA card. True in a CUDA build, false in a
/// ROCm build, and in a build with both, true when the HIP runtime lists no card.
pub fn only_nvidia_cards() -> bool {
    #[cfg(all(feature = "cuda", feature = "rocm"))]
    return dual::topology().hip == 0;
    #[cfg(not(all(feature = "cuda", feature = "rocm")))]
    cfg!(feature = "cuda")
}

/// Whether the HIP runtime is the one bound on the calling thread: the last context made
/// current there was an AMD card's. Always false without ROCm, always true without CUDA.
#[inline]
pub fn bound_is_hip() -> bool {
    #[cfg(all(feature = "cuda", feature = "rocm"))]
    return dual::bound_is_hip();
    #[cfg(not(all(feature = "cuda", feature = "rocm")))]
    cfg!(feature = "rocm")
}

/// Declares the launchers of the statically linked kernel libraries, one `extern "C"` block at
/// a time. With one runtime it is that block. With both, each entry becomes a function of the
/// same name and signature that calls the NVIDIA library's symbol, or the AMD library's
/// `loken_hip_`-prefixed one.
///
/// A launcher with an argument named `stream` runs in the library of the runtime that made
/// that stream, whatever the calling thread has bound.
/// A stream no runtime made is refused: the launcher returns [`Refused::refused`].
/// A launcher without a stream names no card object and runs in the bound runtime's library.
macro_rules! aot_kernels {
    (
        $(#[$outer:meta])*
        extern "C" {
            $(
                $(#[$attr:meta])*
                $vis:vis fn $name:ident ( $( $arg:ident : $ty:ty ),* $(,)? ) $( -> $ret:ty )? ;
            )*
        }
    ) => {
        $crate::tensor::gpu_runtime::aot_kernels!(@each [$(#[$outer])*] $(
            { $(#[$attr])* $vis fn $name ( $( $arg : $ty ),* ) $( -> $ret )? }
        )*);
    };
    (@each $outer:tt $( { $($item:tt)* } )*) => {
        $( $crate::tensor::gpu_runtime::aot_kernels!(@one $outer $($item)*); )*
    };
    (
        @one [$(#[$outer:meta])*]
        $(#[$attr:meta])*
        $vis:vis fn $name:ident ( $( $arg:ident : $ty:ty ),* ) $( -> $ret:ty )?
    ) => {
        #[cfg(not(all(feature = "cuda", feature = "rocm")))]
        $(#[$outer])*
        extern "C" {
            $(#[$attr])*
            $vis fn $name( $( $arg: $ty ),* ) $( -> $ret )?;
        }
        #[cfg(all(feature = "cuda", feature = "rocm"))]
        $(#[$outer])*
        $(#[$attr])*
        #[allow(non_snake_case, clippy::too_many_arguments, clippy::missing_safety_doc)]
        #[inline]
        $vis unsafe extern "C" fn $name( $( $arg: $ty ),* ) $( -> $ret )? {
            extern "C" {
                #[link_name = stringify!($name)]
                fn cuda( $( $arg: $ty ),* ) $( -> $ret )?;
                #[link_name = concat!("loken_hip_", stringify!($name))]
                fn hip( $( $arg: $ty ),* ) $( -> $ret )?;
            }
            let stream = $crate::tensor::gpu_runtime::launch_stream(&[
                $( $crate::tensor::gpu_runtime::stream_arg(stringify!($arg), &$arg) ),*
            ]);
            let Some(is_hip) = $crate::tensor::gpu_runtime::launch_library(stream) else {
                return $crate::tensor::gpu_runtime::refused(stringify!($name));
            };
            if is_hip {
                unsafe { hip( $( $arg ),* ) }
            } else {
                unsafe { cuda( $( $arg ),* ) }
            }
        }
    };
}
pub(crate) use aot_kernels;

/// The value of a launcher argument named `stream`, as the stream's address; `None` for any
/// other argument.
#[cfg(all(feature = "cuda", feature = "rocm"))]
#[doc(hidden)]
#[inline(always)]
pub fn stream_arg<T>(name: &str, value: &T) -> Option<usize> {
    if name == "stream" && std::mem::size_of::<T>() == std::mem::size_of::<usize>() {
        // SAFETY: `T` has the size of `usize`; a stream argument is an address.
        Some(unsafe { std::mem::transmute_copy::<T, usize>(value) })
    } else {
        None
    }
}

/// The stream among a launcher's arguments, if it takes one.
#[cfg(all(feature = "cuda", feature = "rocm"))]
#[doc(hidden)]
#[inline(always)]
pub fn launch_stream(args: &[Option<usize>]) -> Option<usize> {
    args.iter().find_map(|a| *a)
}

/// Whether a launch runs in the AMD library: the one of the runtime that made `stream`, or the
/// bound runtime's for a launcher without a stream.
/// `None` for a stream no runtime made.
#[cfg(all(feature = "cuda", feature = "rocm"))]
#[doc(hidden)]
#[inline(always)]
pub fn launch_library(stream: Option<usize>) -> Option<bool> {
    match stream {
        Some(s) => dual::launch_is_hip(s),
        None => Some(dual::bound_is_hip()),
    }
}

/// What a launcher returns when its launch is refused.
#[cfg(all(feature = "cuda", feature = "rocm"))]
pub trait Refused {
    fn refused() -> Self;
}

#[cfg(all(feature = "cuda", feature = "rocm"))]
impl Refused for () {
    fn refused() {}
}

/// The status of a launch the card refused.
#[cfg(all(feature = "cuda", feature = "rocm"))]
impl Refused for i32 {
    fn refused() -> i32 {
        3
    }
}

/// A count no launcher returns: launchers that return a count take no stream and are never
/// refused.
#[cfg(all(feature = "cuda", feature = "rocm"))]
impl Refused for i64 {
    fn refused() -> i64 {
        -1
    }
}

/// Refuses a launch on a stream no runtime made, and logs it: no library is called.
#[cfg(all(feature = "cuda", feature = "rocm"))]
#[doc(hidden)]
#[cold]
pub fn refused<R: Refused>(launcher: &str) -> R {
    tracing::error!("{launcher}: refused a launch on a stream no runtime of the process made");
    R::refused()
}
