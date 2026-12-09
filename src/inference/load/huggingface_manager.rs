use anyhow::{anyhow, Result};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use tracing::{debug, info};

use super::fetch::Phase;
use super::model_dirs;

/// The Hugging Face hub.
pub(crate) const HUB: &str = "https://huggingface.co";

/// Progress callback for download tracking: the phase, the bytes done and the bytes in all.
pub type ProgressCallback = super::fetch::ProgressCallback;

/// HuggingFace Manager for native HF cache directory structure, over one cache or several
/// read as one catalogue. A repository lives whole in one cache.
pub struct HuggingFaceManager {
    /// The cache roots in the order configured.
    dirs: Vec<PathBuf>,
    hf_token: Option<String>,
}

/// If `dir/hub` is itself a directory, treat that as the cache root.
/// One HF API client, its cache rooted in the CONFIGURED models directory.
///
/// hf_hub's default follows the process ENVIRONMENT, so a server launched without
/// HF_HOME quietly resolves ~/.cache and whatever stale artifact lives there - a
/// truncated May conversion of T5 broke every FLUX render exactly that way while the
/// good copy's location was in the config all along. `None` keeps the environment
/// default for callers that have no configured directory yet.
pub fn hf_api(hf_models_dir: Option<&str>) -> Result<super::hub::HubApi> {
    let mut cache = None;
    if let Some(dir) = hf_models_dir {
        // A models directory that does not exist is not one. This argument has been handed a
        // MODEL NAME by a caller whose parameters were in the other order, and because a
        // relative path is a perfectly good path, the download created it and fetched thirteen
        // gigabytes into the source tree next to weights that were already on disk. Nothing
        // failed, so nothing was reported. Refusing here catches that for every caller at once,
        // where a per-call review would have to be right every time.
        let root = std::path::Path::new(dir);
        debug_assert!(
            root.is_dir(),
            "hf_api: {dir:?} is not a directory - a model name reached the models-directory \
             argument, and downloading would create it"
        );
        if !root.is_dir() {
            tracing::error!(
                "hf_api: models directory {dir:?} does not exist; downloads would create it. \
                 Check the caller's argument order - this takes a directory, not a model name."
            );
        }
        cache = Some(root.join("hub"));
    }
    Ok(super::hub::HubApi::new(cache))
}

/// Matches HuggingFace's `HF_HOME` convention where `$HF_HOME/hub` is the
/// per-repo cache and `$HF_HOME/xet` etc. live alongside it.
fn resolve_hub_dir(dir: PathBuf) -> PathBuf {
    let hub = dir.join("hub");
    if hub.is_dir() {
        return hub;
    }
    dir
}

/// Pick the commit SHA to expose for a model directory. HF's canonical
/// branch lives at `refs/main`; some repos (PR previews, alternative
/// branches) only have `refs/refs/pr/<n>` or other custom paths. As a
/// final fallback, when refs are missing entirely but there's exactly
/// one snapshot directory whose name is a 40-char git SHA, use that  -
/// covers the case where the refs subtree was lost in a file move but
/// snapshots survived.
fn pick_revision(model_dir: &std::path::Path) -> Option<String> {
    let refs = model_dir.join("refs");
    // 1. Prefer refs/main
    let main = refs.join("main");
    if let Ok(s) = std::fs::read_to_string(&main) {
        return Some(s.trim().to_string());
    }
    // 2. Walk refs/ recursively for any text file containing a SHA
    if refs.is_dir() {
        let mut stack = vec![refs];
        while let Some(d) = stack.pop() {
            if let Ok(it) = std::fs::read_dir(&d) {
                for e in it.flatten() {
                    let p = e.path();
                    if p.is_dir() {
                        stack.push(p);
                    } else if let Ok(s) = std::fs::read_to_string(&p) {
                        let s = s.trim();
                        if s.len() == 40 && s.chars().all(|c| c.is_ascii_hexdigit()) {
                            return Some(s.to_string());
                        }
                    }
                }
            }
        }
    }
    // 3. Fall back to inferring from snapshots/ subdir names
    let snapshots = model_dir.join("snapshots");
    if let Ok(it) = std::fs::read_dir(&snapshots) {
        for e in it.flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if name.len() == 40 && name.chars().all(|c| c.is_ascii_hexdigit()) {
                return Some(name);
            }
        }
    }
    None
}

/// Splits `owner/repo:SELECTOR` into the repository id and the selector. A bare
/// repository id, or the default tag, carries no selector.
fn split_selector(model_id: &str) -> (&str, Option<&str>) {
    match model_id.split_once(':') {
        Some((repo, sel)) if !sel.is_empty() && sel != "latest" => (repo, Some(sel)),
        Some((repo, _)) => (repo, None),
        None => (model_id, None),
    }
}

/// True when `selector` names the quantisation a repository file belongs to: a
/// directory of the path, or a dash-delimited token of the file name.
fn selector_names_file(selector: &str, rfilename: &str) -> bool {
    let sel = selector.to_ascii_lowercase();
    let lower = rfilename.to_ascii_lowercase();
    let (dirs, file) = match lower.rsplit_once('/') {
        Some((d, f)) => (d, f),
        None => ("", lower.as_str()),
    };
    dirs.split('/').any(|d| d == sel)
        || file.contains(&format!("-{sel}-"))
        || file.ends_with(&format!("-{sel}.gguf"))
}

impl HuggingFaceManager {
    /// Create a new HuggingFace manager pointing to a models cache directory.
    ///
    /// Accepts either the canonical HF cache root (`<dir>/models--*`) or
    /// an `HF_HOME`-style parent (`<dir>/hub/models--*`). When `<dir>/hub`
    /// exists we transparently descend into it so users can set
    /// `huggingface_models_dir = "/path/to/HF_HOME"` in config.toml
    /// without having to remember to append `/hub`.
    ///
    /// When `models_dir` is one of the configured Hugging Face directories, the manager reads
    /// every configured one.
    pub fn new(models_dir: PathBuf) -> Self {
        Self::with_dirs(model_dirs::catalogue_of(
            models_dir,
            crate::config::hf_models_dirs(),
        ))
    }

    /// Create a new manager with HuggingFace token for private repos
    pub fn with_token(models_dir: PathBuf, token: String) -> Self {
        Self {
            hf_token: Some(token),
            ..Self::new(models_dir)
        }
    }

    /// A manager reading the caches `dirs` as one catalogue, each resolved as [`Self::new`]
    /// resolves its directory. No directory at all is the default one.
    pub fn with_dirs(dirs: Vec<PathBuf>) -> Self {
        let dirs = if dirs.is_empty() {
            vec![crate::config::Config::default_hf_models_dir()]
        } else {
            dirs
        };
        Self {
            dirs: dirs.into_iter().map(resolve_hub_dir).collect(),
            hf_token: None,
        }
    }

    /// The caches in the order a repository held by several is read.
    fn read_dirs(&self) -> Vec<PathBuf> {
        model_dirs::read_order(&self.dirs)
    }

    /// List all HuggingFace models across the caches. A model held by several caches is
    /// listed once, from the cache it is read from.
    pub fn list_models(&self) -> Result<Vec<HFModelEntry>> {
        let mut models: Vec<HFModelEntry> = Vec::new();
        let mut copies: std::collections::BTreeMap<String, Vec<PathBuf>> = Default::default();
        for dir in self.read_dirs() {
            let found = match self.list_models_in(&dir) {
                Ok(found) => found,
                Err(e) if self.dirs.len() == 1 => return Err(e),
                Err(e) => {
                    tracing::warn!("Hugging Face directory {} skipped: {e}", dir.display());
                    continue;
                }
            };
            for model in found {
                let holders = copies.entry(model.id.clone()).or_default();
                holders.push(dir.clone());
                if holders.len() == 1 {
                    models.push(model);
                }
            }
        }
        for (id, holders) in &copies {
            model_dirs::report_copies(id, holders);
        }
        Ok(models)
    }

    /// List all HuggingFace models in one cache directory
    /// Supports two layouts:
    /// 1. HF cache format: models--user--repo/snapshots/revision/
    /// 2. Flat local-dir format: directory with GGUF files directly (from `hf download --local-dir`)
    fn list_models_in(&self, models_dir: &Path) -> Result<Vec<HFModelEntry>> {
        if !models_dir.exists() {
            debug!(
                "HuggingFace cache directory does not exist: {:?}",
                models_dir
            );
            return Ok(vec![]);
        }

        let mut models = vec![];
        let mut found_cache_format = false;

        for entry in std::fs::read_dir(models_dir)? {
            let path = entry?.path();
            if !path.is_dir() {
                continue;
            }

            let dir_name = match path.file_name() {
                Some(name) => name.to_string_lossy().to_string(),
                None => continue,
            };

            // HF cache format: models--user--repo
            if !dir_name.starts_with("models--") {
                continue;
            }
            found_cache_format = true;

            let model_id = dir_name
                .strip_prefix("models--")
                .unwrap()
                .replace("--", "/");

            // Resolve commit SHA - prefer refs/main, then any 40-char
            // SHA elsewhere under refs/ (covers PR previews like t5's
            // refs/refs/pr/2), and finally the snapshots/ subdir name
            // as a last-resort fallback.
            let Some(revision) = pick_revision(&path) else {
                debug!("No commit SHA discoverable for model: {}", model_id);
                continue;
            };

            // Scan snapshots directory to get file list and size
            let snapshots_dir = path.join("snapshots").join(&revision);
            let (files, total_size) = if snapshots_dir.exists() {
                self.scan_snapshots(&snapshots_dir).unwrap_or((vec![], 0))
            } else {
                (vec![], 0)
            };

            models.push(HFModelEntry {
                id: model_id.clone(),
                name: model_id.clone(),
                model_id,
                revision,
                size: total_size,
                files,
                downloaded_at: crate::timestamp::now_rfc3339(),
                source: "huggingface".to_string(),
            });
        }

        // If no models--* dirs found, scan for flat local-dir layout (GGUF files directly in dir)
        if !found_cache_format {
            models.extend(Self::scan_flat_directory(models_dir)?);
        }

        Ok(models)
    }

    /// Scan a flat directory for GGUF model files (from `hf download --local-dir`)
    /// Each GGUF file becomes a separate model entry
    fn scan_flat_directory(models_dir: &Path) -> Result<Vec<HFModelEntry>> {
        let mut models = vec![];

        // Try to extract repo name from .cache metadata or README
        let repo_name = Self::detect_repo_name(models_dir).unwrap_or_default();

        for entry in std::fs::read_dir(models_dir)? {
            let entry = entry?;
            let path = entry.path();
            if !path.is_file() {
                continue;
            }

            let filename = match path.file_name() {
                Some(name) => name.to_string_lossy().to_string(),
                None => continue,
            };

            if !filename.to_lowercase().ends_with(".gguf") {
                continue;
            }

            let file_size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);

            let modified_at = std::fs::metadata(&path)
                .ok()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .and_then(|d| crate::timestamp::system_time_rfc3339(std::time::UNIX_EPOCH + d))
                .unwrap_or_else(crate::timestamp::now_rfc3339);

            // Model name: strip .gguf extension
            let stem = filename.strip_suffix(".gguf").unwrap_or(&filename);
            let display_name = if repo_name.is_empty() {
                stem.to_string()
            } else {
                format!("{}/{}", repo_name, stem)
            };

            // Use filename (without extension) as the model ID for loading
            models.push(HFModelEntry {
                id: display_name.clone(),
                name: display_name,
                model_id: filename.clone(),
                revision: String::new(),
                size: file_size,
                files: vec![filename],
                downloaded_at: modified_at,
                source: "huggingface".to_string(),
            });
        }

        if !models.is_empty() {
            info!(
                "Found {} GGUF models in flat HF directory {:?}",
                models.len(),
                models_dir
            );
        }

        Ok(models)
    }

    /// Try to detect the HuggingFace repo name from .cache metadata or README
    fn detect_repo_name(models_dir: &Path) -> Option<String> {
        // Check .cache/huggingface/download/*.metadata for commit hashes
        // The README.md often has the repo info in YAML frontmatter
        let readme = models_dir.join("README.md");
        if readme.exists() {
            if let Ok(content) = std::fs::read_to_string(&readme) {
                // Look for "repo_url:" or "base_model:" or the HF URL pattern
                for line in content.lines().take(30) {
                    // Pattern: "  - unsloth/FLUX.1-schnell-GGUF" or similar
                    if let Some(repo) = line.trim().strip_prefix("- ") {
                        let repo = repo.trim();
                        if repo.contains('/') && !repo.contains(' ') && !repo.starts_with("http") {
                            return Some(repo.to_string());
                        }
                    }
                }
            }
        }
        None
    }

    /// Get the path to a model's files
    /// Supports:
    /// 1. HF cache format: returns snapshots/revision/ directory
    /// 2. Flat local-dir: returns path to the GGUF file directly
    /// 3. model_id can be a filename like "flux1-schnell-Q4_K_S.gguf"
    ///
    /// A model held by several caches is read from the first in read order, and reported once
    /// with the reason.
    pub fn get_model_path(&self, model_id: &str) -> Option<PathBuf> {
        let found: Vec<(PathBuf, PathBuf)> = self
            .read_dirs()
            .into_iter()
            .filter_map(|d| Self::model_path_in(&d, model_id).map(|p| (d, p)))
            .collect();
        let holders: Vec<PathBuf> = found.iter().map(|(d, _)| d.clone()).collect();
        model_dirs::report_copies(model_id, &holders);
        found.into_iter().next().map(|(_, path)| path)
    }

    /// The files of `model_id` in one cache directory.
    ///
    /// `None` for an id that would leave `models_dir` once joined to it.
    fn model_path_in(models_dir: &Path, model_id: &str) -> Option<PathBuf> {
        if !model_dirs::is_store_relative(model_id) {
            return None;
        }
        // Try HF cache format first: models--user--repo/snapshots/revision/
        let dir_name = format!("models--{}", model_id.replace('/', "--"));
        let model_dir = models_dir.join(&dir_name);

        let refs_main = model_dir.join("refs").join("main");
        if refs_main.exists() {
            if let Ok(revision) = std::fs::read_to_string(&refs_main) {
                let revision = revision.trim();
                let snapshot_dir = model_dir.join("snapshots").join(revision);
                if snapshot_dir.exists() {
                    return Some(snapshot_dir);
                }
            }
        }
        // A cache whose refs name no snapshot on disk: its one snapshot is the checkout.
        let snapshots: Vec<PathBuf> = std::fs::read_dir(model_dir.join("snapshots"))
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        if let [only] = snapshots.as_slice() {
            return Some(only.clone());
        }

        // Try flat layout: model_id is a GGUF filename
        // A bare name arrives as `name:latest` from the Ollama-style normalisation; the
        // file on disk carries no tag.
        let bare = model_id.strip_suffix(":latest").unwrap_or(model_id);
        let gguf_path = if bare.ends_with(".gguf") {
            models_dir.join(bare)
        } else {
            models_dir.join(format!("{}.gguf", bare))
        };
        if gguf_path.exists() {
            return Some(gguf_path);
        }

        // Try matching by stem (e.g. "repo/stem" -> "stem.gguf")
        // The configured directory may be an HF_HOME whose `hub/` this manager resolved to;
        // a file dropped at the configured root is found as well.
        if models_dir.file_name().and_then(|n| n.to_str()) == Some("hub") {
            if let Some(root) = models_dir.parent() {
                let at_root = root.join(gguf_path.file_name().unwrap_or_default());
                if at_root.exists() {
                    return Some(at_root);
                }
            }
        }

        if model_id.contains('/') {
            if let Some(stem) = model_id.rsplit('/').next() {
                let gguf_path = models_dir.join(format!("{}.gguf", stem));
                if gguf_path.exists() {
                    return Some(gguf_path);
                }
            }
        }

        None
    }

    /// The id of the cached repository `name` names: its full id, or its name without the
    /// owner, either compared without regard to case. `None` when no cached repository
    /// answers to it, or when two owners' repositories share the name. One repository held by
    /// several caches is one repository.
    pub fn repository_named(&self, name: &str) -> Option<String> {
        let mut found: Option<String> = None;
        for models_dir in self.read_dirs() {
            let Ok(entries) = std::fs::read_dir(&models_dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let dir = entry.file_name().to_string_lossy().to_string();
                let Some(id) = dir.strip_prefix("models--").map(|s| s.replace("--", "/")) else {
                    continue;
                };
                let short = id.rsplit('/').next().unwrap_or(&id);
                if id.eq_ignore_ascii_case(name) {
                    return Some(id);
                }
                if short.eq_ignore_ascii_case(name) {
                    if found.as_ref().is_some_and(|f| *f != id) {
                        return None;
                    }
                    found = Some(id);
                }
            }
        }
        found
    }

    /// Pull a model from HuggingFace (async HTTP download)
    pub async fn pull_model(
        &self,
        model_id: &str,
        progress: Option<ProgressCallback>,
    ) -> Result<()> {
        self.pull_from(HUB, model_id, progress).await
    }

    /// Pulls `model_id` from the hub at `hub`.
    /// Each file comes through the shared download of [`super::fetch`].
    async fn pull_from(
        &self,
        hub: &str,
        model_id: &str,
        progress: Option<ProgressCallback>,
    ) -> Result<()> {
        // `repo:SELECTOR` keeps one quantisation of a GGUF repository.
        let (model_id, selector) = split_selector(model_id);
        info!("🔽 Pulling HuggingFace model: {}", model_id);

        // Validate model_id format
        if !model_id.contains('/') {
            return Err(anyhow!(
                "Invalid HuggingFace model ID: {} (must be user/repo format)",
                model_id
            ));
        }

        let dir_name = format!("models--{}", model_id.replace('/', "--"));

        let client = reqwest::Client::new();

        // Fetch model info from HuggingFace API
        let api_url = format!("{hub}/api/models/{model_id}?blobs=true");
        info!("   📋 Fetching model info from {}", api_url);

        let mut req = client.get(&api_url);

        // Add authentication if token is available
        if let Some(token) = &self.hf_token {
            req = req.header("Authorization", format!("Bearer {}", token));
        }

        let resp = req
            .send()
            .await
            .map_err(|e| anyhow!("Failed to fetch model info: {}", e))?;

        if !resp.status().is_success() {
            return Err(anyhow!(
                "Failed to fetch model info: {} (check model ID and permissions)",
                resp.status()
            ));
        }

        #[derive(Deserialize)]
        struct HFModelInfo {
            #[serde(default)]
            sha: Option<String>,
            #[serde(default)]
            siblings: Vec<HFSibling>,
        }

        #[derive(Deserialize)]
        struct HFSibling {
            rfilename: String,
            #[serde(default)]
            size: Option<u64>,
            #[serde(default)]
            lfs: Option<HFLfs>,
            #[serde(default, rename = "blobId")]
            blob_id: Option<String>,
        }

        #[derive(Deserialize)]
        struct HFLfs {
            #[serde(default)]
            sha256: Option<String>,
        }

        let model_info: HFModelInfo = resp
            .json()
            .await
            .map_err(|e| anyhow!("Failed to parse model info: {}", e))?;

        let revision = model_info.sha.unwrap_or_else(|| "main".to_string());
        info!("   ✓ Model revision: {}", revision);

        // Filter files to download (skip unnecessary files)
        let listing: Vec<&str> = model_info
            .siblings
            .iter()
            .map(|s| s.rfilename.as_str())
            .collect();
        let files_to_download: Vec<&HFSibling> = model_info
            .siblings
            .iter()
            .filter(|f| pulls_file(&f.rfilename, &listing, selector))
            .collect();

        let total_size: u64 = files_to_download.iter().filter_map(|f| f.size).sum();

        info!(
            "   ✓ Will download {} files (~{} MB)",
            files_to_download.len(),
            total_size / (1024 * 1024)
        );

        let wanted: Vec<(&str, Option<u64>)> = files_to_download
            .iter()
            .map(|f| (f.rfilename.as_str(), f.size))
            .collect();
        let dest = self.destination(&dir_name, &revision, &wanted, total_size)?;
        info!("   ✓ {} goes to {}", model_id, dest.display());
        let model_dir = dest.join(&dir_name);
        let fresh = !model_dir.exists();

        // Ensure directories exist
        std::fs::create_dir_all(&model_dir)?;
        std::fs::create_dir_all(model_dir.join("blobs"))?;
        std::fs::create_dir_all(model_dir.join("refs"))?;
        std::fs::create_dir_all(model_dir.join("snapshots"))?;

        let snapshots_dir = model_dir.join("snapshots").join(&revision);
        std::fs::create_dir_all(&snapshots_dir)?;

        let mut downloaded_size: u64 = 0;

        // Download each file
        let pulled = async {
            for (i, file) in files_to_download.iter().enumerate() {
                let file_url =
                    format!("{hub}/{}/resolve/{}/{}", model_id, revision, file.rfilename);

                // A file already in the snapshot or in the blobs at its listed size is kept: a
                // pull that was interrupted resumes at the first file it has not finished.
                let present = snapshots_dir.join(&file.rfilename);
                let sha256 = file
                    .lfs
                    .as_ref()
                    .and_then(|l| l.sha256.as_deref())
                    .filter(|sha| super::fetch::is_sha256_hex(sha))
                    .map(str::to_ascii_lowercase);
                let etag = sha256.clone().or_else(|| file.blob_id.clone());
                if let Some(want) = file.size {
                    if held_in_cache(&model_dir, &present, etag.as_deref(), want)? {
                        info!("   ✓ {} already present", file.rfilename);
                        downloaded_size += want;
                        if let Some(ref cb) = progress {
                            cb(Phase::Downloading, downloaded_size, total_size);
                        }
                        continue;
                    }
                }

                info!("   ⬇ Downloading file {} ({})...", i + 1, file.rfilename);

                if let Some(parent) = present.parent() {
                    std::fs::create_dir_all(parent)?;
                }

                // The listing's sha256 checks the file, else the `x-linked-etag` of the answer.
                let check = match sha256 {
                    Some(sha) => super::fetch::Check::Sha256(sha),
                    None => super::fetch::Check::LinkedEtag,
                };
                // The bytes land in the blob the etag names, and the snapshot links to it.
                let dest = match &etag {
                    Some(etag) => model_dir.join("blobs").join(etag),
                    None => present.clone(),
                };
                let source = super::fetch::Source {
                    client: client.clone(),
                    url: file_url,
                    bearer: self.hf_token.clone(),
                    auth: None,
                };
                let target = super::fetch::Target {
                    dest: dest.clone(),
                    size: file.size,
                    check,
                };
                let base = downloaded_size;
                let size = file.size.unwrap_or_default();
                super::fetch::fetch(source, target, |phase, done| {
                    if let Some(ref cb) = progress {
                        match phase {
                            Phase::Downloading => cb(phase, base + done, total_size),
                            Phase::Verifying => cb(phase, done, size),
                        }
                    }
                })
                .await
                .map_err(|e| gated(model_id, e))?;
                if let Some(etag) = &etag {
                    link_snapshot(&model_dir, &present, etag)?;
                }

                let file_size = std::fs::metadata(&present).map_or(0, |m| m.len());
                downloaded_size += file_size;

                if let Some(ref cb) = progress {
                    cb(Phase::Downloading, downloaded_size, total_size);
                }

                info!("   ✓ Downloaded {} ({} bytes)", file.rfilename, file_size);
            }
            Ok::<(), anyhow::Error>(())
        }
        .await;
        if let Err(e) = pulled {
            if fresh {
                remove_empty_dirs(&model_dir);
            }
            return Err(e);
        }

        // Write refs/main with revision hash
        let refs_main = model_dir.join("refs").join("main");
        std::fs::write(&refs_main, &revision)?;

        if let Some(ref cb) = progress {
            cb(Phase::Downloading, total_size, total_size);
        }

        info!(
            "   ✅ Successfully pulled {} (revision: {})",
            model_id, revision
        );
        self.pull_named_text_model(hub, &snapshots_dir, progress)
            .await
    }

    /// A speech tower that names its text model (`text_model_id` beside an `audio_config` in
    /// its `config.json`) is served with that model: it is pulled too unless the cache already
    /// holds it, so one pull leaves both halves of the model in place.
    async fn pull_named_text_model(
        &self,
        hub: &str,
        snapshot: &Path,
        progress: Option<ProgressCallback>,
    ) -> Result<()> {
        use crate::inference::engine::llm_engine::discover;
        let Some(config) = std::fs::read_to_string(snapshot.join("config.json"))
            .ok()
            .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        else {
            return Ok(());
        };
        let Some(text_id) = discover::named_text_model(&config) else {
            return Ok(());
        };
        if discover::composite_text_dir(snapshot, &self.read_dirs()).is_some() {
            return Ok(());
        }
        info!("   🔗 The checkpoint names its text model {text_id}; pulling it");
        Box::pin(self.pull_from(hub, text_id, progress))
            .await
            .map_err(|e| {
                anyhow!(
                    "the text model {text_id} the checkpoint names did not pull ({e}); \
                     pull it, or a copy of it under another owner, to serve the checkpoint"
                )
            })
    }

    /// The cache a pull of the repository `dir_name` at `revision` lands on, `wanted` its files
    /// with their sizes: the cache holding the repository when it has room for the files it
    /// lacks, else the fastest-reading cache with room for them all.
    fn destination(
        &self,
        dir_name: &str,
        revision: &str,
        wanted: &[(&str, Option<u64>)],
        size: u64,
    ) -> Result<PathBuf> {
        let facts = model_dirs::facts(&self.dirs, |dir| {
            let repo = dir.join(dir_name);
            let snapshot = repo.join("snapshots").join(revision);
            let held: u64 = wanted
                .iter()
                .filter_map(|(file, want)| {
                    let have = std::fs::metadata(snapshot.join(file)).ok()?.len();
                    (Some(have) == *want).then_some(have)
                })
                .sum();
            (held, repo.is_dir())
        });
        let i = model_dirs::choose_destination(&facts, size).map_err(|e| anyhow!(e))?;
        Ok(facts[i].dir.clone())
    }

    /// Delete a model: its repository in every cache holding it.
    pub fn delete_model(&self, model_id: &str) -> Result<()> {
        info!("Deleting HuggingFace model: {}", model_id);

        let dir_name = format!("models--{}", model_id.replace('/', "--"));
        let mut deleted = false;
        for dir in &self.dirs {
            let model_dir = dir.join(&dir_name);
            if model_dir.exists() {
                std::fs::remove_dir_all(&model_dir)?;
                info!("Successfully deleted {} from {}", model_id, dir.display());
                deleted = true;
            }
        }
        if deleted {
            Ok(())
        } else {
            Err(anyhow!("Model not found: {}", model_id))
        }
    }

    /// Scan a snapshots directory to get files and total size
    fn scan_snapshots(&self, snapshots_dir: &Path) -> Result<(Vec<String>, u64)> {
        // Walk the snapshot tree recursively. Models that store weights
        // under subdirectories - Z-Image-Turbo (transformer/, text_encoder/,
        // vae/, tokenizer/, scheduler/), the unsloth GGUF repo (BF16/), and
        // anything else following diffusers' subfolder layout - would
        // otherwise report a phantom size of 0 MB because the top-level
        // listing only sees the subdir entries and skips them.
        //
        // Filenames returned include their snapshot-relative path
        // ('transformer/diffusion_pytorch_model-00001-of-00003.safetensors')
        // so the GUI / API consumers can identify components, not just
        // bare basenames that collide across subdirs.
        let mut files = vec![];
        let mut total_size = 0u64;

        fn walk(
            dir: &std::path::Path,
            rel_prefix: &str,
            files: &mut Vec<String>,
            total_size: &mut u64,
        ) {
            let Ok(entries) = std::fs::read_dir(dir) else {
                return;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                let name = entry.file_name();
                let name_str = name.to_string_lossy().to_string();
                let rel = if rel_prefix.is_empty() {
                    name_str
                } else {
                    format!("{rel_prefix}/{name_str}")
                };
                let Ok(metadata) = std::fs::metadata(&path) else {
                    continue;
                };
                if metadata.is_dir() {
                    walk(&path, &rel, files, total_size);
                } else if metadata.is_file() {
                    *total_size += metadata.len();
                    files.push(rel);
                }
            }
        }

        walk(snapshots_dir, "", &mut files, &mut total_size);
        // A snapshot that holds the framework's layout beside a vendor's native weights
        // serves the framework's: the native file is the same weights again.
        if matches!(
            crate::inference::load::awq_loader::checkpoint_shards(snapshots_dir),
            Ok((false, _))
        ) {
            for f in files.iter().filter(|f| is_native_shard(f)) {
                total_size -= std::fs::metadata(snapshots_dir.join(f)).map_or(0, |m| m.len());
            }
        }
        Ok((files, total_size))
    }

    /// Get model size in bytes
    pub fn get_model_size(&self, model_id: &str) -> Result<u64> {
        if let Some(_path) = self.get_model_path(model_id) {
            if let Ok(models) = self.list_models() {
                for model in models {
                    if model.model_id == model_id {
                        return Ok(model.size);
                    }
                }
            }
        }
        Ok(0)
    }
}

/// Whether the cache `model_dir` holds the file of `want` bytes whose snapshot entry is
/// `present` and whose blob is named `etag`.
///
/// A snapshot entry already there at that size is kept as it is.
/// A blob held without its snapshot entry gets the link.
/// A link to a blob of another size is removed, and the file counts as missing.
fn held_in_cache(model_dir: &Path, present: &Path, etag: Option<&str>, want: u64) -> Result<bool> {
    let entry = std::fs::symlink_metadata(present).ok();
    let Some(etag) = etag else {
        return Ok(std::fs::metadata(present).is_ok_and(|m| m.len() == want));
    };
    let blob = model_dir.join("blobs").join(etag);
    let blob_held = std::fs::metadata(&blob).is_ok_and(|m| m.is_file() && m.len() == want);
    match entry {
        Some(m) if m.file_type().is_symlink() => {
            if std::fs::metadata(present).is_ok_and(|m| m.len() == want) {
                return Ok(true);
            }
            std::fs::remove_file(present)?;
        }
        Some(m) if m.is_file() && m.len() == want => return Ok(true),
        _ => {}
    }
    if blob_held {
        link_snapshot(model_dir, present, etag)?;
        return Ok(true);
    }
    Ok(false)
}

/// Makes the snapshot entry `present` of the cache `model_dir` a relative link to the blob
/// `etag`, as huggingface_hub writes it.
///
/// An entry already linking to that blob is kept.
/// Where the file system refuses links, the blob itself moves to the snapshot, as
/// huggingface_hub does there.
fn link_snapshot(model_dir: &Path, present: &Path, etag: &str) -> Result<()> {
    let rel = present
        .strip_prefix(model_dir)
        .map_err(|_| anyhow!("{} is outside {}", present.display(), model_dir.display()))?;
    let mut target = PathBuf::new();
    for _ in 1..rel.components().count() {
        target.push("..");
    }
    target.push("blobs");
    target.push(etag);
    if std::fs::read_link(present).is_ok_and(|t| t == target) {
        return Ok(());
    }
    if let Some(parent) = present.parent() {
        std::fs::create_dir_all(parent)?;
    }
    #[cfg(unix)]
    let linked = std::os::unix::fs::symlink(&target, present);
    #[cfg(windows)]
    let linked = std::os::windows::fs::symlink_file(&target, present);
    match linked {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            if std::fs::read_link(present).is_ok_and(|t| t == target) {
                Ok(())
            } else {
                Err(anyhow!(
                    "{} is in the way of its link: {e}",
                    present.display()
                ))
            }
        }
        Err(_) => {
            std::fs::rename(model_dir.join("blobs").join(etag), present)?;
            Ok(())
        }
    }
}

/// Whether a pull downloads `rfilename`, a file of a repository whose files are `listing`.
///
/// A pull takes the weights, the configurations, the tokenizer files and the chat template.
/// A GGUF file is taken when `selector` names its quantisation, or when there is no selector.
/// A vendor's native weight file is left when the repository has the usual weights too.
/// The merges of a byte-level BPE tokenizer are taken: it is built from them and its vocabulary.
fn pulls_file(rfilename: &str, listing: &[&str], selector: Option<&str>) -> bool {
    let name = rfilename.to_lowercase();
    if name.ends_with(".gguf") {
        if let Some(sel) = selector {
            return selector_names_file(sel, rfilename);
        }
    }
    if is_native_shard(&name)
        && listing.iter().any(|s| {
            s.eq_ignore_ascii_case("model.safetensors.index.json")
                || s.eq_ignore_ascii_case("model.safetensors")
        })
    {
        return false;
    }
    let file = name.rsplit('/').next().unwrap_or(&name);
    name.ends_with(".safetensors")
        || name.ends_with(".gguf")
        || name.ends_with(".bin")
        || name.ends_with("config.json")
        || name.contains("tokenizer")
        || file == "merges.txt"
        || name.ends_with(".jinja")
        || name.ends_with(".json") && !name.ends_with(".gitattributes")
}

/// A refusal of the hub with 401 or 403, named for what it means: the repository `model_id` is
/// gated.
pub(crate) fn gated(model_id: &str, e: anyhow::Error) -> anyhow::Error {
    match e.downcast_ref::<super::fetch::Refused>() {
        Some(refused) if matches!(refused.status.as_u16(), 401 | 403) => anyhow!(
            "{model_id} is gated: accept the repository's terms and give the hub token ({})",
            refused.status
        ),
        _ => e,
    }
}

/// Removes the empty directories under `dir`, then `dir` when it is left empty.
fn remove_empty_dirs(dir: &Path) {
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            if entry.file_type().is_ok_and(|t| t.is_dir()) {
                remove_empty_dirs(&entry.path());
            }
        }
    }
    let _ = std::fs::remove_dir(dir);
}

/// Whether `name` is a vendor's native weight file (`consolidated*.safetensors`).
fn is_native_shard(name: &str) -> bool {
    name.to_lowercase().starts_with("consolidated") && name.to_lowercase().ends_with(".safetensors")
}

/// HuggingFace model entry (list response)
#[derive(Debug, Clone)]
pub struct HFModelEntry {
    pub id: String,   // Same as model_id
    pub name: String, // Display name
    pub model_id: String,
    pub revision: String,
    pub size: u64,
    pub files: Vec<String>,
    pub downloaded_at: String,
    pub source: String, // "huggingface"
}

/// HuggingFace model metadata (for compatibility)
pub struct HuggingFaceModelMetadata {
    pub name: String,
    pub size_in_gb: f32,
    pub description: String,
}

#[derive(Debug)]
pub enum HuggingFaceError {
    ModelNotFound(String),
    InvalidModelPath(PathBuf),
    IoError(std::io::Error),
}

impl From<std::io::Error> for HuggingFaceError {
    fn from(err: std::io::Error) -> Self {
        HuggingFaceError::IoError(err)
    }
}

#[cfg(test)]
mod selector_tests {
    use super::*;

    #[test]
    fn a_native_weight_file_is_told_by_its_name() {
        assert!(is_native_shard("consolidated.safetensors"));
        assert!(is_native_shard("Consolidated-00001-of-00002.safetensors"));
        assert!(!is_native_shard("model-00001-of-00002.safetensors"));
        assert!(!is_native_shard("consolidated.json"));
        assert!(!is_native_shard("sub/consolidated.safetensors"));
    }

    /// A pull of a speech checkpoint takes every file its loader reads: the weights and
    /// configurations of the talker and of its codec, the files of its BPE tokenizer and its
    /// chat template.
    /// It leaves the model card and the attributes of the repository.
    #[test]
    fn a_pull_takes_every_file_a_bpe_tokenizer_is_built_from() {
        let listing = [
            ".gitattributes",
            "README.md",
            "chat_template.jinja",
            "config.json",
            "generation_config.json",
            "merges.txt",
            "model.safetensors",
            "preprocessor_config.json",
            "speech_tokenizer/config.json",
            "speech_tokenizer/configuration.json",
            "speech_tokenizer/model.safetensors",
            "speech_tokenizer/preprocessor_config.json",
            "tokenizer_config.json",
            "vocab.json",
        ];
        let pulled: Vec<&str> = listing
            .iter()
            .copied()
            .filter(|f| pulls_file(f, &listing, None))
            .collect();
        assert_eq!(pulled, listing[2..].to_vec());
    }

    #[test]
    fn a_selector_splits_off_the_repository_id() {
        assert_eq!(split_selector("a/b:Q4"), ("a/b", Some("Q4")));
        assert_eq!(split_selector("a/b:latest"), ("a/b", None));
        assert_eq!(split_selector("a/b"), ("a/b", None));
    }

    #[test]
    fn a_selector_names_a_directory_or_a_file_token() {
        assert!(selector_names_file(
            "UD-Q4_K_XL",
            "UD-Q4_K_XL/m-UD-Q4_K_XL-00001-of-00004.gguf"
        ));
        assert!(selector_names_file("Q8_0", "m-Q8_0.gguf"));
        assert!(!selector_names_file("Q8_0", "MTP/mtp-m-Q4_K_M.gguf"));
        assert!(!selector_names_file(
            "Q4_K",
            "UD-Q4_K_XL/m-UD-Q4_K_XL-1.gguf"
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A test directory of its own, removed when dropped.
    struct Tmp(PathBuf);
    impl Tmp {
        fn new() -> Self {
            static N: AtomicUsize = AtomicUsize::new(0);
            let n = N.fetch_add(1, Ordering::Relaxed);
            let p = crate::test_dir("loken-hf-tests").join(n.to_string());
            let _ = fs::remove_dir_all(&p);
            fs::create_dir_all(&p).unwrap();
            Tmp(p)
        }
        fn path(&self) -> &std::path::Path {
            &self.0
        }
    }
    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn write(p: &std::path::Path, s: &str) {
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(p, s).unwrap();
    }

    #[test]
    fn resolve_hub_dir_descends_into_hub_subdir() {
        // HF_HOME-style layout: <root>/hub/ exists alongside <root>/xet/.
        let tmp = Tmp::new();
        let root = tmp.path().to_path_buf();
        fs::create_dir_all(root.join("hub")).unwrap();
        fs::create_dir_all(root.join("xet")).unwrap();
        assert_eq!(resolve_hub_dir(root.clone()), root.join("hub"));
        // When already pointing at the hub, no further descent.
        let hub_direct = root.join("hub");
        assert_eq!(resolve_hub_dir(hub_direct.clone()), hub_direct);
    }

    #[test]
    fn pick_revision_prefers_refs_main() {
        let tmp = Tmp::new();
        let model = tmp.path().join("models--foo--bar");
        write(
            &model.join("refs").join("main"),
            "0123456789abcdef0123456789abcdef01234567\n",
        );
        assert_eq!(
            pick_revision(&model).as_deref(),
            Some("0123456789abcdef0123456789abcdef01234567"),
        );
    }

    #[test]
    fn pick_revision_falls_back_to_nested_pr_ref() {
        // Mirrors google/t5-v1_1-xxl which uses refs/refs/pr/2 instead
        // of refs/main - must still surface that SHA.
        let tmp = Tmp::new();
        let model = tmp.path().join("models--google--t5-v1_1-xxl");
        write(
            &model.join("refs").join("refs").join("pr").join("2"),
            "3db68a3ef122daf6e605701de53f766d671c19aa",
        );
        assert_eq!(
            pick_revision(&model).as_deref(),
            Some("3db68a3ef122daf6e605701de53f766d671c19aa"),
        );
    }

    #[test]
    fn pick_revision_falls_back_to_snapshot_dir_name() {
        // refs/ tree entirely missing - infer from the snapshot dir.
        let tmp = Tmp::new();
        let model = tmp.path().join("models--example--model");
        let sha = "abcdef0123456789abcdef0123456789abcdef01";
        fs::create_dir_all(model.join("snapshots").join(sha)).unwrap();
        assert_eq!(pick_revision(&model).as_deref(), Some(sha));
    }

    #[test]
    fn pick_revision_none_when_nothing_present() {
        let tmp = Tmp::new();
        let model = tmp.path().join("models--nothing");
        fs::create_dir_all(&model).unwrap();
        assert!(pick_revision(&model).is_none());
    }

    #[test]
    fn scan_snapshots_recurses_into_subdirectories() {
        // Z-Image-style nested layout: weights live under transformer/,
        // text_encoder/, etc. A non-recursive walk reports 0 bytes and
        // hides the real model size from /api/tags.
        let tmp = Tmp::new();
        let snap = tmp.path().join("snapshots").join("abcdef");
        write(&snap.join("model_index.json"), "{}");
        write(
            &snap.join("transformer").join("model-00001.safetensors"),
            &"x".repeat(100),
        );
        write(
            &snap.join("transformer").join("model-00002.safetensors"),
            &"x".repeat(200),
        );
        write(
            &snap.join("text_encoder").join("model.safetensors"),
            &"y".repeat(50),
        );
        write(&snap.join("vae").join("config.json"), "{}");

        let mgr = HuggingFaceManager::new(tmp.path().to_path_buf());
        let (files, total) = mgr.scan_snapshots(&snap).unwrap();

        // 5 files total: model_index.json + 2 transformer + text_encoder + vae/config
        assert_eq!(files.len(), 5);
        assert_eq!(total, 100 + 200 + 50 + 2 + 2);

        // Filenames carry the snapshot-relative subpath so callers can
        // distinguish 'transformer/model-00001.safetensors' from
        // 'text_encoder/model.safetensors'.
        assert!(files
            .iter()
            .any(|f| f == "transformer/model-00001.safetensors"));
        assert!(files.iter().any(|f| f == "text_encoder/model.safetensors"));
        assert!(files.iter().any(|f| f == "vae/config.json"));
        assert!(files.iter().any(|f| f == "model_index.json"));
    }

    #[test]
    fn list_models_handles_hf_home_layout_with_pr_ref() {
        let tmp = Tmp::new();
        let hub = tmp.path().join("hub");
        let model = hub.join("models--google--t5-v1_1-xxl");
        let sha = "3db68a3ef122daf6e605701de53f766d671c19aa";
        write(&model.join("refs").join("refs").join("pr").join("2"), sha);
        write(&model.join("snapshots").join(sha).join("config.json"), "{}");

        // Pass HF_HOME - the manager should descend into hub/ on its own.
        let mgr = HuggingFaceManager::new(tmp.path().to_path_buf());
        let models = mgr.list_models().expect("list should succeed");
        assert_eq!(models.len(), 1, "should find the t5 model");
        assert_eq!(models[0].model_id, "google/t5-v1_1-xxl");
        assert_eq!(models[0].revision, sha);
    }
}

#[cfg(test)]
mod gguf_lookup_tests {
    use super::*;

    #[test]
    fn a_bare_gguf_name_is_found_with_or_without_the_tag() {
        let dir = crate::test_dir("loken-hf");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("x.gguf"), b"GGUF").unwrap();
        let m = HuggingFaceManager::new(dir.clone());
        assert_eq!(m.get_model_path("x"), Some(dir.join("x.gguf")));
        assert_eq!(m.get_model_path("x:latest"), Some(dir.join("x.gguf")));
        assert_eq!(m.get_model_path("x.gguf"), Some(dir.join("x.gguf")));
        assert_eq!(m.get_model_path("x.gguf:latest"), Some(dir.join("x.gguf")));
        assert_eq!(m.get_model_path("y:latest"), None);
        // An HF_HOME layout: the manager resolves to `hub/`, a file at the root still counts.
        let home = dir.join("home");
        std::fs::create_dir_all(home.join("hub")).unwrap();
        std::fs::write(home.join("z.gguf"), b"GGUF").unwrap();
        let m = HuggingFaceManager::new(home.clone());
        assert_eq!(m.get_model_path("z"), Some(home.join("z.gguf")));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod several_caches_tests {
    use super::*;

    /// Writes a cached repository `id` in `hub` at revision `rev` with one weights file.
    fn put_repo(hub: &Path, id: &str, rev: &str, weights: &str) {
        let repo = hub.join(format!("models--{}", id.replace('/', "--")));
        let snap = repo.join("snapshots").join(rev);
        std::fs::create_dir_all(&snap).unwrap();
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs").join("main"), rev).unwrap();
        std::fs::write(snap.join("model.safetensors"), weights).unwrap();
    }

    /// Two caches form one catalogue: each repository is listed once, one held by both is
    /// read from the first listed when their disks read as fast, and a short name finds a
    /// repository whichever cache holds it.
    #[test]
    fn two_caches_form_one_catalogue() {
        let scratch = super::model_dirs::tests::scratch;
        let (a, b) = (scratch("hf-a"), scratch("hf-b"));
        put_repo(&a, "org/only-a", "r1", "a");
        put_repo(&b, "org/only-b", "r2", "bb");
        put_repo(&a, "org/both", "r3", "ccc");
        put_repo(&b, "org/both", "r4", "dddd");
        let m = HuggingFaceManager::with_dirs(vec![a.clone(), b.clone()]);
        let mut listed: Vec<(String, String)> = m
            .list_models()
            .unwrap()
            .into_iter()
            .map(|e| (e.id, e.revision))
            .collect();
        listed.sort();
        assert_eq!(
            listed,
            [
                ("org/both".to_string(), "r3".to_string()),
                ("org/only-a".to_string(), "r1".to_string()),
                ("org/only-b".to_string(), "r2".to_string()),
            ]
        );
        let snap = |hub: &Path, repo: &str, rev: &str| hub.join(repo).join("snapshots").join(rev);
        assert_eq!(
            m.get_model_path("org/both"),
            Some(snap(&a, "models--org--both", "r3"))
        );
        assert_eq!(
            m.get_model_path("org/only-b"),
            Some(snap(&b, "models--org--only-b", "r2"))
        );
        let reversed = HuggingFaceManager::with_dirs(vec![b.clone(), a.clone()]);
        assert_eq!(
            reversed.get_model_path("org/both"),
            Some(snap(&b, "models--org--both", "r4"))
        );
        assert_eq!(m.repository_named("only-b"), Some("org/only-b".to_string()));
        assert_eq!(m.repository_named("both"), Some("org/both".to_string()));
        // Deleting a repository removes every copy.
        m.delete_model("org/both").unwrap();
        assert_eq!(m.get_model_path("org/both"), None);
        let _ = std::fs::remove_dir_all(&a);
        let _ = std::fs::remove_dir_all(&b);
    }

    /// A pull resumes in the cache holding the repository; a repository held nowhere lands on
    /// the first listed of equally fast disks; one larger than any disk lands nowhere.
    #[test]
    fn a_pull_resumes_where_the_repository_is() {
        let scratch = super::model_dirs::tests::scratch;
        let (a, b) = (scratch("hf-pull-a"), scratch("hf-pull-b"));
        put_repo(&b, "org/partial", "rev", "half");
        let m = HuggingFaceManager::with_dirs(vec![a.clone(), b.clone()]);
        let wanted = [
            ("model.safetensors", Some(4)),
            ("rest.safetensors", Some(10)),
        ];
        assert_eq!(
            m.destination("models--org--partial", "rev", &wanted, 14)
                .unwrap(),
            b
        );
        assert_eq!(
            m.destination("models--org--new", "rev", &wanted, 14)
                .unwrap(),
            a
        );
        assert!(m
            .destination("models--org--new", "rev", &wanted, u64::MAX)
            .is_err());
        let _ = std::fs::remove_dir_all(&a);
        let _ = std::fs::remove_dir_all(&b);
    }
}

#[cfg(test)]
mod pull_tests {
    use super::*;
    use crate::inference::load::fetch::tests::{content, fast, respond, served, sha, Reply};
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    const REVISION: &str = "rev1";

    /// The git blob id the stub hub lists for `bytes`: 40 hex digits, as the hub gives.
    fn blob_id(bytes: &[u8]) -> String {
        sha(bytes)[..40].to_string()
    }

    /// The blob name huggingface_hub gives the file `name` of `bytes`: the sha256 of an LFS
    /// file, else its git blob id.
    fn etag(name: &str, bytes: &[u8]) -> String {
        match name.ends_with(".gguf") {
            true => sha(bytes),
            false => blob_id(bytes),
        }
    }

    /// Asserts the cache `model_dir` holds `files` in the layout of huggingface_hub: each
    /// file in `blobs/<etag>`, each snapshot entry a relative link to it.
    fn assert_hub_layout(model_dir: &Path, files: &[(String, Vec<u8>)]) {
        let snapshot = model_dir.join("snapshots").join(REVISION);
        for (name, bytes) in files {
            let entry = snapshot.join(name);
            let mut want = PathBuf::new();
            for _ in 0..name.split('/').count() + 1 {
                want.push("..");
            }
            want.push("blobs");
            want.push(etag(name, bytes));
            assert_eq!(std::fs::read_link(&entry).unwrap(), want, "{name}");
            assert_eq!(sha(&std::fs::read(&entry).unwrap()), sha(bytes), "{name}");
        }
        assert_eq!(
            std::fs::read_to_string(model_dir.join("refs").join("main")).unwrap(),
            REVISION
        );
    }

    /// A stub hub serving the repository `o/r` of `files`, or refusing them with 401 when
    /// `gated`.
    /// It counts the requests for each file.
    async fn hub(
        files: Vec<(String, Vec<u8>)>,
        gated: bool,
    ) -> (String, Arc<Mutex<HashMap<String, usize>>>) {
        let siblings: Vec<serde_json::Value> = files
            .iter()
            .map(|(name, bytes)| {
                let lfs = name
                    .ends_with(".gguf")
                    .then(|| serde_json::json!({ "sha256": sha(bytes), "size": bytes.len() }));
                serde_json::json!({
                    "rfilename": name,
                    "size": bytes.len(),
                    "lfs": lfs,
                    "blobId": blob_id(bytes),
                })
            })
            .collect();
        let listing = serde_json::json!({ "sha": REVISION, "siblings": siblings });
        let asked: Arc<Mutex<HashMap<String, usize>>> = Arc::default();
        let (count, files) = (asked.clone(), Arc::new(files));
        let file = move |axum::extract::Path((_, _, _, path)): axum::extract::Path<(
            String,
            String,
            String,
            String,
        )>,
                         request: axum::extract::Request| {
            let (count, files) = (count.clone(), files.clone());
            async move {
                *count.lock().unwrap().entry(path.clone()).or_default() += 1;
                let bytes = &files.iter().find(|(name, _)| *name == path).unwrap().1;
                let range = request
                    .headers()
                    .get(axum::http::header::RANGE)
                    .map(|v| v.to_str().unwrap().to_string());
                let rest = served(bytes, range.as_deref(), true);
                let reply = match gated {
                    true => Reply::Fail(axum::http::StatusCode::UNAUTHORIZED),
                    false => fast(rest),
                };
                respond(bytes, range.as_deref(), true, reply)
            }
        };
        let app = axum::Router::new()
            .route(
                "/api/models/{owner}/{repo}",
                axum::routing::get(move || {
                    let listing = listing.clone();
                    async move { axum::Json(listing) }
                }),
            )
            .route(
                "/{owner}/{repo}/resolve/{rev}/{*path}",
                axum::routing::get(file),
            );
        let port = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", port.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(port, app).await.unwrap() });
        (url, asked)
    }

    /// The progress a pull reports, as `(phase, bytes done, total)`.
    type Seen = Arc<Mutex<Vec<(Phase, u64, u64)>>>;

    fn recorder() -> (ProgressCallback, Seen) {
        let seen: Seen = Arc::default();
        let record = seen.clone();
        let callback: ProgressCallback =
            Arc::new(move |phase, done, total| record.lock().unwrap().push((phase, done, total)));
        (callback, seen)
    }

    /// 2 pulls of 1 repository at once ask each file once.
    /// Each pull reports the bytes of all files, never going back, up to their total.
    #[tokio::test(flavor = "multi_thread")]
    async fn two_pulls_of_a_repository_share_each_file_and_report_all_bytes() {
        let dir = model_dirs::tests::scratch("hf-pull");
        let files = vec![
            (
                "config.json".to_string(),
                br#"{"model_type":"tiny"}"#.to_vec(),
            ),
            ("Q/m-00001-of-00002.gguf".to_string(), content(3 << 20)),
            (
                "Q/m-00002-of-00002.gguf".to_string(),
                content((2 << 20) + 7),
            ),
        ];
        let total: u64 = files.iter().map(|(_, b)| b.len() as u64).sum();
        let (url, asked) = hub(files.clone(), false).await;
        let manager = HuggingFaceManager::with_dirs(vec![dir.clone()]);
        let ((first, first_seen), (second, second_seen)) = (recorder(), recorder());

        let (a, b) = tokio::join!(
            manager.pull_from(&url, "o/r", Some(first)),
            manager.pull_from(&url, "o/r", Some(second)),
        );

        a.unwrap();
        b.unwrap();
        let asked = asked.lock().unwrap().clone();
        for (name, _) in &files {
            assert_eq!(asked.get(name), Some(&1), "{name}: {asked:?}");
        }
        for seen in [first_seen, second_seen] {
            let seen = seen.lock().unwrap().clone();
            let held: Vec<(u64, u64)> = seen
                .iter()
                .filter(|(p, _, _)| *p == Phase::Downloading)
                .map(|&(_, done, all)| (done, all))
                .collect();
            assert!(held.windows(2).all(|w| w[0].0 <= w[1].0), "{held:?}");
            assert!(held.iter().all(|&(_, t)| t == total), "{held:?}");
            assert_eq!(held.last(), Some(&(total, total)));
            assert!(
                seen.iter()
                    .all(|&(p, done, all)| p == Phase::Downloading || done <= all),
                "{seen:?}"
            );
        }
        let model_dir = dir.join("models--o--r");
        assert_hub_layout(&model_dir, &files);
        let left: Vec<_> = std::fs::read_dir(model_dir.join("blobs"))
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().contains(".partial"))
            .collect();
        assert!(left.is_empty(), "{left:?}");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A pull of a repository a former pull wrote as plain snapshot files downloads only the
    /// file it lacks, in the layout of huggingface_hub, and leaves the plain files as they are.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_pull_downloads_only_the_files_a_snapshot_lacks() {
        let dir = model_dirs::tests::scratch("hf-adopt");
        let files = vec![
            (
                "config.json".to_string(),
                br#"{"model_type":"tiny"}"#.to_vec(),
            ),
            (
                "chat_template.jinja".to_string(),
                b"{{ messages }}".to_vec(),
            ),
            ("Q/m.gguf".to_string(), content(1 << 20)),
        ];
        let model_dir = dir.join("models--o--r");
        let snapshot = model_dir.join("snapshots").join(REVISION);
        for (name, bytes) in files.iter().filter(|(n, _)| n != "chat_template.jinja") {
            let path = snapshot.join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, bytes).unwrap();
        }
        let (url, asked) = hub(files.clone(), false).await;
        let manager = HuggingFaceManager::with_dirs(vec![dir.clone()]);

        manager.pull_from(&url, "o/r", None).await.unwrap();
        manager.pull_from(&url, "o/r", None).await.unwrap();

        let asked = asked.lock().unwrap().clone();
        assert_eq!(asked.len(), 1, "{asked:?}");
        assert_eq!(asked.get("chat_template.jinja"), Some(&1), "{asked:?}");
        let (fetched, plain): (Vec<_>, Vec<_>) = files
            .into_iter()
            .partition(|(name, _)| name == "chat_template.jinja");
        assert_hub_layout(&model_dir, &fetched);
        for (name, bytes) in plain {
            let entry = snapshot.join(&name);
            assert!(
                std::fs::symlink_metadata(&entry).unwrap().is_file(),
                "{name}"
            );
            assert_eq!(std::fs::read(entry).unwrap(), bytes, "{name}");
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A gated repository fails the pull with a message that says so, and leaves no directory
    /// in the store.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_gated_repository_fails_and_leaves_nothing() {
        let dir = model_dirs::tests::scratch("hf-gated");
        let files = vec![(
            "config.json".to_string(),
            br#"{"model_type":"tiny"}"#.to_vec(),
        )];
        let (url, _) = hub(files, true).await;
        let manager = HuggingFaceManager::with_dirs(vec![dir.clone()]);

        let err = manager.pull_from(&url, "o/r", None).await.unwrap_err();

        let message = err.to_string();
        assert!(
            message.contains("o/r is gated: accept the repository's terms and give the hub token"),
            "{message}"
        );
        assert!(!dir.join("models--o--r").exists());
        let _ = std::fs::remove_dir_all(dir);
    }
}
