//! Z-Image.
//!
//! `crate::inference::model::zimage::<part>`

pub mod dit;
pub mod sampling;
pub mod text_encoder;
pub mod vae;

/// Splits the 34 blocks across CUDA, Arc and CPU. Already built on `dit`'s blocks.
#[cfg(feature = "image")]
pub mod hetero;
/// Intel Arc, via OpenCL kernels written against this architecture directly.
#[cfg(all(feature = "opencl", feature = "image"))]
pub mod opencl;
#[cfg(all(test, feature = "opencl", feature = "image"))]
mod opencl_stage;

/// The Z-Image-Turbo snapshot in the hub cache of the test configuration.
/// It is the first snapshot that holds the transformer, the tokenizer, the text encoder and the VAE.
/// Panics when no configured store holds it.
#[cfg(all(test, feature = "opencl", feature = "image"))]
pub(crate) fn test_snapshot() -> std::path::PathBuf {
    const SNAPSHOT: &str = "models--Tongyi-MAI--Z-Image-Turbo/snapshots";
    // The store that holds the snapshot, whether its own directory is the hub cache or holds it.
    let snaps = crate::config::Config::load_test()
        .find_hf_model(&format!("hub/{SNAPSHOT}"))
        .or_else(|| crate::config::Config::load_test().find_hf_model(SNAPSHOT))
        .unwrap_or_else(|| panic!("no Z-Image-Turbo snapshot in the Hugging Face stores"));
    let complete = |s: &std::path::Path| {
        ["transformer", "text_encoder", "vae"]
            .iter()
            .all(|part| s.join(part).is_dir())
            && s.join("tokenizer/tokenizer.json").is_file()
    };
    std::fs::read_dir(&snaps)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .find(|s| complete(s))
        .unwrap_or_else(|| {
            panic!(
                "no complete Z-Image-Turbo snapshot under {}",
                snaps.display()
            )
        })
}
