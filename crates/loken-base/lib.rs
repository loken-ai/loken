//! The helpers under every layer of loken: the CPU and its instruction level, the list of
//! GPUs, timestamps, energy figures, the media caps of a request and the stamp of the running
//! program.
//!
//! The files stay under `src/`, where the library had them.
//! The library re-exports each module under its old path.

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

#[path = "../../src/cli.rs"]
pub mod cli;
#[path = "../../src/cpu/mod.rs"]
pub mod cpu;
#[path = "../../src/energy.rs"]
pub mod energy;
#[path = "../../src/gpu/mod.rs"]
pub mod gpu;
#[path = "../../src/inference/place/heap.rs"]
pub mod heap;
#[path = "../../src/host_memory.rs"]
pub mod host_memory;
#[path = "../../src/api/media_limits.rs"]
pub mod media_limits;
#[path = "../../src/stamp.rs"]
pub mod stamp;
#[path = "../../src/stores.rs"]
pub mod stores;
#[path = "../../src/timestamp.rs"]
pub mod timestamp;

/// The directory of the test `name`, under the target directory of the repository.
///
/// The path is `target/test-tmp/<name>-<pid>`, fixed at compile time from the manifest directory.
/// The first call of a process for `name` empties it.
/// Later calls of the same process for `name` return the same directory untouched.
///
/// The tests of a binary share one process.
/// Each call releases the memory earlier tests let go, as an unload does.
/// The host room a test reads then holds no burst of an earlier test.
///
/// Every package of the workspace calls it from its tests.
#[doc(hidden)]
pub fn test_dir(name: &str) -> std::path::PathBuf {
    crate::heap::release_unloaded();
    static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))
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
