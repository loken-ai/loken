//! The tensor layer of loken: tensors and their storage on the host and the cards, the GPU
//! runtimes, the kernels and their launchers, the quantised formats, and the bookkeeping the
//! runtime keeps for the layers above (progress, cancellation, out-of-memory notes).
//!
//! The files stay under `src/`, where the library had them, at the same module paths: the
//! library re-exports each module under its old path.

// Tensor shapes are written `[b, h, d]` throughout the documentation, which rustdoc would
// read as links; the crate's own items are documented from wherever they are reachable.
#![allow(
    rustdoc::broken_intra_doc_links,
    rustdoc::private_intra_doc_links,
    rustdoc::redundant_explicit_links,
    rustdoc::invalid_html_tags
)]
// The host build compiles the shapes of the device path, so what the device path alone
// reads is left in place rather than gated site by site. The default build denies all of it.
#![cfg_attr(
    not(feature = "gpu"),
    allow(
        unused_variables,
        unused_imports,
        unused_mut,
        unused_assignments,
        unused_macros,
        dead_code,
        unreachable_code
    )
)]
// Shapes this code takes on purpose, so the lint gate can deny everything else: kernel
// launchers and forwards take every dimension as an argument, hot loops index several
// arrays by one position, enums carry a resident tensor beside a small variant, a
// clamp on a bound that may be NaN must not panic, reference constants are written at
// their published precision, and a test spells its formula out in full.
#![allow(
    // Named by a clippy this tree is not always built with; the older one must not complain
    // about the name, and `as_chunks` changes nothing the chunked loops rely on.
    unknown_lints,
    clippy::chunks_exact_to_as_chunks,
    // An async trait method expands to a must-use future; the lint reads its own result type twice.
    clippy::double_must_use,
    clippy::excessive_precision,
    clippy::identity_op,
    clippy::manual_range_contains,
    clippy::items_after_test_module,
    clippy::field_reassign_with_default,
    clippy::assertions_on_constants,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::large_enum_variant,
    clippy::result_large_err,
    clippy::needless_range_loop,
    clippy::explicit_counter_loop,
    clippy::manual_clamp,
    clippy::manual_checked_ops,
    clippy::module_inception,
    clippy::new_ret_no_self,
    clippy::doc_lazy_continuation,
    clippy::doc_overindented_list_items
)]

// Public modules

/// The repository root, from this package's manifest directory.
macro_rules! repo_root {
    () => {
        concat!(env!("CARGO_MANIFEST_DIR"), "/../..")
    };
}

// The helpers of loken-base, under the paths the library gave them.
#[allow(unused_imports)]
pub(crate) use loken_base::{cpu, energy, gpu, heap, host_memory, stamp, timestamp};
// The directory of a test, shared by the tests of every package.
#[cfg(test)]
pub(crate) use loken_base::test_dir;
// The kernel archives the card tests call into.
#[cfg(test)]
use loken_kernels as _;

#[path = "../../src/tensor/mod.rs"]
pub mod tensor;

/// The modules of `inference` that belong to the tensor layer, at their paths in the library.
#[path = "../../src/inference"]
pub mod inference {
    #[cfg(feature = "gpu")]
    pub mod moe_cuda;
    #[cfg(feature = "gpu")]
    pub mod quantized_cuda;
    // CPU expert-GEMM fallback, also compiled into the CUDA build.
    #[cfg(feature = "gpu")]
    #[path = "moe_cuda_cpu/mod.rs"]
    pub mod moe_cpu;
    #[cfg(not(feature = "gpu"))]
    #[path = "moe_cuda_cpu/mod.rs"]
    pub mod moe_cuda;
    #[cfg(not(feature = "gpu"))]
    pub use moe_cuda as moe_cpu;
    pub mod kernel;
    pub mod stage_prof;

    /// The bookkeeping of a request the tensor layer reads.
    pub mod serve {
        pub mod cancel;
        pub mod progress;
    }

    /// The caller a cached prefix belongs to.
    pub mod engine {
        pub mod cache_scope;
    }

    /// Attention over a paged KV cache, on the host and the cards.
    pub mod cache {
        pub mod paged_attention;
    }

    /// The rotary position tables.
    pub mod model {
        pub mod rope;
    }
}
