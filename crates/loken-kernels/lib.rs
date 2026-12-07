//! The GPU kernels compiled ahead of time with nvcc or hipcc, as static archives.
//!
//! The package holds no Rust code: its build script compiles the kernels and names the archives
//! to the linker.
//! The library declares the kernels with `extern "C"` and only the programs link this package,
//! so a kernel edit relinks them and leaves the library as it was.
