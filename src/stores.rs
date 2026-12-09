//! The model stores of this machine as the configuration names them: the default directories,
//! the `hub/` directory of a Hugging Face store, and the stores the test configuration names.

use std::path::PathBuf;

/// Get OS-aware default Ollama models directory
pub fn default_ollama_models_dir() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        let home = std::env::var("USERPROFILE").unwrap_or_else(|_| ".".to_string());
        PathBuf::from(home).join(".ollama").join("models")
    }
    #[cfg(not(target_os = "windows"))]
    {
        dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".ollama")
            .join("models")
    }
}

/// Get OS-aware default HuggingFace models directory
pub fn default_hf_models_dir() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        let app_data = std::env::var("APPDATA").unwrap_or_else(|_| ".".to_string());
        PathBuf::from(app_data).join("huggingface").join("hub")
    }
    #[cfg(not(target_os = "windows"))]
    {
        dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".cache")
            .join("huggingface")
            .join("hub")
    }
}

/// The `hub/` directory under a configured models directory.
///
/// The configured value may point at the cache root or at `hub/` itself; both are
/// written in the wild, so both are accepted and normalised here rather than at each
/// of the call sites.
pub fn hub_of(dir: PathBuf) -> PathBuf {
    if dir.file_name().is_some_and(|n| n == "hub") {
        dir
    } else {
        dir.join("hub")
    }
}

static OWN_ROOT: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// Names the directory of loken's own data, the `data_dir` of the configuration.
/// The first call holds.
pub fn set_own_root(dir: PathBuf) {
    let _ = OWN_ROOT.set(dir);
}

/// The directory of loken's own data: its calibrations, routing profiles, draft heads, uploaded
/// files and measurements. It is never a model store.
///
/// It is the configured `data_dir`, else `loken/` in the cache directory of this user, else
/// `loken/` in the working directory.
pub fn own_root() -> PathBuf {
    match OWN_ROOT.get() {
        Some(dir) => dir.clone(),
        None => dirs::cache_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("loken"),
    }
}

/// The directory `name` of loken's own data.
pub fn own_dir(name: &str) -> PathBuf {
    own_root().join(name)
}

/// The Ollama and Hugging Face directories `config.test.toml` names at the repository root, each
/// kind in the order listed, the defaults where it names none or is absent.
///
/// The tests of the packages below the configuration read their stores here.
#[doc(hidden)]
pub fn test_config_stores() -> (Vec<PathBuf>, Vec<PathBuf>) {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../config.test.toml");
    let table = std::fs::read_to_string(path)
        .ok()
        .and_then(|text| text.parse::<toml::Table>().ok())
        .unwrap_or_default();
    let dirs = |key: &str| -> Vec<PathBuf> {
        let listed: Vec<String> = match table.get(key) {
            Some(toml::Value::String(dir)) => vec![dir.clone()],
            Some(toml::Value::Array(dirs)) => dirs
                .iter()
                .filter_map(|d| d.as_str().map(str::to_string))
                .collect(),
            _ => Vec::new(),
        };
        listed
            .iter()
            .filter(|d| !d.trim().is_empty())
            .map(PathBuf::from)
            .collect()
    };
    let or_default = |found: Vec<PathBuf>, default: PathBuf| match found.is_empty() {
        true => vec![default],
        false => found,
    };
    (
        or_default(dirs("ollama_models_dir"), default_ollama_models_dir()),
        or_default(dirs("huggingface_models_dir"), default_hf_models_dir()),
    )
}
