//! The version and the commit of the running program.
//!
//! The binaries record them at start, from the stamp their build script reads.
//! A process that records nothing, a test for one, reads the package version and `unknown`.

use std::sync::OnceLock;

static STAMP: OnceLock<(&'static str, &'static str)> = OnceLock::new();

/// Records the version and the commit of the running program. The first call holds.
pub fn set(version: &'static str, commit: &'static str) {
    let _ = STAMP.set((version, commit));
}

/// The version this process answers with.
pub fn version() -> &'static str {
    STAMP.get().map_or(env!("CARGO_PKG_VERSION"), |s| s.0)
}

/// The commit this process was built from.
pub fn commit() -> &'static str {
    STAMP.get().map_or("unknown", |s| s.1)
}
