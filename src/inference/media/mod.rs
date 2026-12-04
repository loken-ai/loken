//! Reading and writing the container formats a request arrives in or leaves as.
//!
//! `crate::inference::media::<part>`

pub mod audio_io;
#[cfg(feature = "image")]
pub mod gif;
pub mod image_processor;
#[cfg(feature = "midi")]
pub mod midi;
pub mod phonemize;
pub mod precision;
pub mod speech_text;
pub mod video_io;

/// The directory a request's intermediate media files are written to.
///
/// It is `loken/work` under the platform cache directory, created when absent.
/// Without a platform cache directory it is `loken/work` under the working directory.
pub fn work_dir() -> std::path::PathBuf {
    let dir = dirs::cache_dir()
        .unwrap_or_else(|| std::path::PathBuf::from("."))
        .join("loken")
        .join("work");
    let _ = std::fs::create_dir_all(&dir);
    dir
}
