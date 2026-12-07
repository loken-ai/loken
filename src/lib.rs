//! `loken` - OpenAI- and Ollama-compatible HTTP inference server.
//!
//! This library crate is consumed by the `server` binary (and several
//! `test_*` binaries) under `src/bin/`. The HTTP surface lives in [`api`];
//! model loading and per-architecture inference lives in [`inference`];
//! device + system telemetry in [`gpu`] / [`stats`] / [`cpu`]; multi-host
//! distributed work in [`distributed`].
//!
//! The default build pulls in CUDA + OpenCL via the corresponding cargo
//! features. The `cpu` feature carves out a CPU-only build.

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
pub mod api;
pub use loken_base::cli;
pub mod config;
pub use loken_base::cpu;
pub mod distributed;
// Per-request energy measurement (CPU RAPL + GPU NVML) - same core the bench uses,
// here wired into the request path for systematic energy reporting.
pub use loken_base::energy;
pub mod energy_report;
pub use loken_base::gpu;
pub mod inference;
// The microbenches' library side, driven by benches/microbench.rs; a developer's feature.
#[cfg(feature = "microbench")]
pub mod microbench;
mod notice_gate;
// Read by build.rs, and compiled here for its tests only.
#[cfg(test)]
mod build_stamp;
// The kernel archives the tests call into.
#[cfg(test)]
use loken_kernels as _;
pub mod privacy;
pub mod request_metrics;
pub use loken_base::stamp;
pub mod stats;
// Wall-clock timestamps as the API writes and reads them.
pub use loken_base::timestamp;
// Tensor substrate (in-crate native implementation).
pub mod tensor;

// Re-export commonly used types
pub use inference::InferenceEngine;

/// The cargo features this binary was built with, each with whether it is on.
///
/// The startup log and `GET /api/distributed/devices` both read this list.
pub const COMPILED_FEATURES: [(&str, bool); 10] = [
    ("cuda", cfg!(feature = "cuda")),
    ("rocm", cfg!(feature = "rocm")),
    ("opencl", cfg!(feature = "opencl")),
    ("vulkan", cfg!(feature = "vulkan")),
    ("cpu", cfg!(feature = "cpu")),
    ("image", cfg!(feature = "image")),
    ("video", cfg!(feature = "video")),
    ("audio", cfg!(feature = "audio")),
    ("midi", cfg!(feature = "midi")),
    ("metrics", cfg!(feature = "metrics")),
];

/// The names of the features of [`COMPILED_FEATURES`] that are on, in its order.
pub fn compiled_features() -> Vec<&'static str> {
    COMPILED_FEATURES
        .iter()
        .filter_map(|&(name, on)| on.then_some(name))
        .collect()
}

/// The directory of the test `name`, under the crate's target directory.
///
/// The path is `target/test-tmp/<name>-<pid>`, fixed at compile time from the manifest directory.
/// The first call of a process for `name` empties it.
/// Later calls of the same process for `name` return the same directory untouched.
///
/// The tests of a binary share one process.
/// Each call releases the memory earlier tests let go, as an unload does.
/// The host room a test reads then holds no burst of an earlier test.
#[cfg(test)]
pub(crate) fn test_dir(name: &str) -> std::path::PathBuf {
    crate::inference::place::heap::release_unloaded();
    static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("test-tmp")
        .join(format!("{name}-{}", std::process::id()));
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.iter().any(|n| n == name) {
        seen.push(name.to_string());
        let _ = std::fs::remove_dir_all(&dir);
    }
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The file `file` of the reference dumps of `model`.
///
/// The dumps sit in `tests/references/<model>` of the repository, which git ignores.
/// The path is fixed at compile time from the manifest directory.
/// A missing file fails the test with its path.
#[cfg(test)]
pub(crate) fn test_reference(model: &str, file: &str) -> std::path::PathBuf {
    let path = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/references"))
        .join(model)
        .join(file);
    assert!(
        path.exists(),
        "reference dump {} is missing: write it with the reference script of {model}",
        path.display()
    );
    path
}

#[cfg(test)]
mod tests {
    /// The list names each feature once, and the build's runtimes as cargo set them.
    #[test]
    fn the_compiled_features_are_the_build_s() {
        let mut names: Vec<&str> = super::COMPILED_FEATURES.iter().map(|f| f.0).collect();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), super::COMPILED_FEATURES.len());
        let on = super::compiled_features();
        assert_eq!(on.contains(&"cuda"), cfg!(feature = "cuda"));
        assert_eq!(on.contains(&"rocm"), cfg!(feature = "rocm"));
        assert_eq!(on.contains(&"vulkan"), cfg!(feature = "vulkan"));
        assert_eq!(on.contains(&"cpu"), cfg!(feature = "cpu"));
    }
}
