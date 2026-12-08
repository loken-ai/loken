//! Part of `impl LlmEngine`, split out of the parent module.
//!
//! Rust lets one inherent impl live in several modules of a crate, so this is the
//! same impl - only the file changed. Methods that were private are `pub(super)`
//! here, which is the reach they had when they sat beside their callers.

use super::*;

impl LlmEngine {
    /// Extract models root path from manifest path
    /// Path: {root}/manifests/{registry}/library/{model_name}/{tag}
    pub(super) fn extract_models_root(
        manifest_path: &std::path::Path,
    ) -> Option<std::path::PathBuf> {
        let mut current = manifest_path;
        while let Some(parent) = current.parent() {
            if current.file_name().is_some_and(|n| n == "manifests") {
                return Some(parent.to_path_buf());
            }
            current = parent;
        }
        None
    }

    /// Find blob file for a given digest in the models root
    pub(super) fn find_blob_for_digest(
        models_root: &std::path::Path,
        digest: &str,
    ) -> Option<std::path::PathBuf> {
        // Split digest into algorithm and hash (e.g., "sha256:abc123" -> "sha256", "abc123")
        let (algo, hash) = if let Some(colon_pos) = digest.find(':') {
            digest.split_at(colon_pos)
        } else {
            ("sha256", digest)
        };
        let hash = hash.strip_prefix(':').unwrap_or(hash);

        // Ollama blob storage format: blobs/{algorithm}-{hash} (single file, not directory)
        let blob_filename = format!("{}-{}", algo, hash);
        let blob_path = models_root.join("blobs").join(&blob_filename);
        if blob_path.exists() && blob_path.is_file() {
            return Some(blob_path);
        }

        // Also try OCI format: blobs/{algorithm}/{hash} for compatibility
        let oci_blob_path = models_root.join("blobs").join(algo).join(hash);
        if oci_blob_path.exists() && oci_blob_path.is_file() {
            return Some(oci_blob_path);
        }

        None
    }

    /// Load model blob from Ollama manifest file
    pub(super) fn load_from_manifest(&self, manifest_path: &std::path::Path) -> Option<PathBuf> {
        if let Ok(content) = std::fs::read_to_string(manifest_path) {
            if let Ok(manifest) = serde_json::from_str::<serde_json::Value>(&content) {
                // The model layer, wherever the manifest lists it: a vision model may list its
                // projector first.
                if let Some(layers) = manifest.get("layers").and_then(|l| l.as_array()) {
                    if let Some(layer) = layers.iter().find(|l| {
                        l.get("mediaType").and_then(|m| m.as_str())
                            == Some("application/vnd.ollama.image.model")
                    }) {
                        if let Some(digest) = layer.get("digest").and_then(|d| d.as_str()) {
                            // Extract models root
                            if let Some(root) = Self::extract_models_root(manifest_path) {
                                debug!("🔍 Looking for blob: {}", digest);
                                if let Some(blob_path) = Self::find_blob_for_digest(&root, digest) {
                                    debug!("📍 Found model blob at: {}", blob_path.display());
                                    return Some(blob_path);
                                }
                            }
                        }
                    }
                }
            }
        }
        None
    }

    /// Resolve the projector blob (if any) for a model: vision models like moondream/llava
    /// ship the vision tower as a separate manifest layer, or as a sibling `mmproj*.gguf` of
    /// a direct-path GGUF. Returns None for text-only models.
    pub(super) fn find_projector_blob_for_model(&self, model_id: &str) -> Option<PathBuf> {
        if let Some(blob) =
            self.find_manifest_layer(model_id, "application/vnd.ollama.image.projector")
        {
            debug!("📍 Found projector blob: {}", blob.display());
            return Some(blob);
        }
        // A native checkpoint that carries a vision tower beside its text model: the tower is
        // read from the checkpoint itself.
        if let Some(dir) = self.find_model_file(model_id) {
            if crate::inference::model::pixtral::checkpoint_has_tower(&dir) {
                return Some(dir);
            }
        }
        // A checkpoint that is a speech tower beside the name of its text model: the tower is
        // read from the checkpoint itself.
        #[cfg(feature = "audio")]
        if let Some(dir) = self.find_model_file(model_id) {
            if dir.is_dir() && crate::inference::model::audio_in::checkpoint_has_tower(&dir) {
                return Some(dir);
            }
        }
        self.find_sibling_projector(model_id)
    }

    /// The sampling the model ships with: the `params` layer of its Ollama manifest, else the
    /// `generation_config.json` of its checkpoint directory.
    pub(super) fn generation_defaults_for(
        &self,
        model_id: &str,
        model_file: &std::path::Path,
    ) -> super::generation_defaults::GenerationDefaults {
        use super::generation_defaults::GenerationDefaults;
        if let Some(json) = self
            .find_manifest_layer(model_id, "application/vnd.ollama.image.params")
            .and_then(|p| std::fs::read_to_string(p).ok())
        {
            return GenerationDefaults::from_ollama_params(&json);
        }
        let dir = if model_file.is_dir() {
            Some(model_file)
        } else {
            model_file.parent()
        };
        dir.map(GenerationDefaults::from_hf_dir).unwrap_or_default()
    }

    /// Every GGUF model in the Ollama stores, as `(tag, weights blob)`: each manifest under
    /// `manifests/{registry}/{namespace}/{name}/{tag}` whose model layer resolves to a blob,
    /// in the configured models directory, then in every configured Ollama directory of the
    /// catalogue it belongs to. A tag held by several is listed once, from the first.
    pub(super) fn store_models(&self) -> Vec<(String, PathBuf)> {
        let Some(models_dir) = self.config.models_dir.as_ref() else {
            return Vec::new();
        };
        let mut roots = vec![models_dir.clone()];
        let configured = crate::config::ollama_models_dirs();
        if configured.contains(models_dir) {
            roots.extend(
                crate::inference::load::model_dirs::read_order(&configured)
                    .into_iter()
                    .filter(|d| d != models_dir),
            );
        }
        let mut out: Vec<(String, PathBuf)> = Vec::new();
        for root in &roots {
            for (tag, blob) in Self::store_models_in(root) {
                if !out.iter().any(|(t, _)| *t == tag) {
                    out.push((tag, blob));
                }
            }
        }
        out
    }

    /// Every GGUF model of one Ollama store, as `(tag, weights blob)`.
    fn store_models_in(root: &std::path::Path) -> Vec<(String, PathBuf)> {
        let mut out = Vec::new();
        let read_dirs = |p: &std::path::Path| -> Vec<PathBuf> {
            std::fs::read_dir(p)
                .map(|it| it.flatten().map(|e| e.path()).collect())
                .unwrap_or_default()
        };
        for registry in read_dirs(&root.join("manifests")) {
            for namespace in read_dirs(&registry) {
                for name in read_dirs(&namespace) {
                    for manifest in read_dirs(&name) {
                        let Some(blob) = std::fs::read_to_string(&manifest)
                            .ok()
                            .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
                            .and_then(|m| {
                                m.get("layers")?.as_array()?.iter().find_map(|l| {
                                    (l.get("mediaType")?.as_str()?
                                        == "application/vnd.ollama.image.model")
                                        .then(|| l.get("digest")?.as_str().map(str::to_string))?
                                })
                            })
                            .and_then(|d| Self::find_blob_for_digest(root, &d))
                        else {
                            continue;
                        };
                        let ns = namespace.file_name().and_then(|n| n.to_str()).unwrap_or("");
                        let (Some(n), Some(t)) = (
                            name.file_name().and_then(|n| n.to_str()),
                            manifest.file_name().and_then(|n| n.to_str()),
                        ) else {
                            continue;
                        };
                        let tag = if ns == "library" {
                            format!("{n}:{t}")
                        } else {
                            format!("{ns}/{n}:{t}")
                        };
                        out.push((tag, blob));
                    }
                }
            }
        }
        out
    }

    /// The blob of the first layer of `media_type` in the model's Ollama manifest. Walks the
    /// same `library/{name}/{tag}` and namespaced `{ns}/{name}/{tag}` layouts as
    /// `find_model_file`, without the full directory scan.
    pub(super) fn find_manifest_layer(&self, model_id: &str, media_type: &str) -> Option<PathBuf> {
        self.find_manifest_layers(model_id, media_type)
            .into_iter()
            .next()
    }

    /// The further files of a model's checkpoint its manifest names, each holding the same
    /// routed experts in another format: the manifest's `application/vnd.loken.image.model.variant`
    /// layers, in their order.
    pub(super) fn find_variant_blobs_for_model(&self, model_id: &str) -> Vec<PathBuf> {
        self.find_manifest_layers(model_id, "application/vnd.loken.image.model.variant")
    }

    /// Every blob of `media_type` in the first manifest of `model_id` that names one, in the
    /// manifest's order.
    fn find_manifest_layers(&self, model_id: &str, media_type: &str) -> Vec<PathBuf> {
        let Some(models_dir) = self.config.models_dir.as_ref() else {
            return Vec::new();
        };
        if !models_dir.is_dir() {
            return Vec::new();
        }
        // Build the canonical Ollama manifest path. This covers the
        // standard `library/{name}/{tag}` and namespaced `{ns}/{name}/{tag}`
        // layouts - same prefixes find_model_file walks but without the
        // full directory scan since we only need to find the projector
        // for an already-loaded model.
        let (model_name, tag) = if model_id.contains(':') {
            let parts: Vec<&str> = model_id.split(':').collect();
            (
                parts[0].to_lowercase(),
                parts.get(1).copied().unwrap_or("latest").to_string(),
            )
        } else {
            (model_id.to_lowercase(), "latest".to_string())
        };
        let manifests = models_dir.join("manifests");
        let mut candidate_manifests: Vec<PathBuf> = Vec::new();
        if let Ok(registry_entries) = std::fs::read_dir(&manifests) {
            for re in registry_entries.flatten() {
                let rp = re.path();
                if !rp.is_dir() {
                    continue;
                }
                if model_name.contains('/') {
                    let parts: Vec<&str> = model_name.splitn(2, '/').collect();
                    candidate_manifests.push(rp.join(parts[0]).join(parts[1]).join(&tag));
                    if tag != "latest" {
                        candidate_manifests.push(rp.join(parts[0]).join(parts[1]).join("latest"));
                    }
                }
                let lib = rp.join("library").join(&model_name);
                candidate_manifests.push(lib.join(&tag));
                if tag != "latest" {
                    candidate_manifests.push(lib.join("latest"));
                }
            }
        }
        for manifest_path in candidate_manifests {
            if !manifest_path.is_file() {
                continue;
            }
            let content = match std::fs::read_to_string(&manifest_path) {
                Ok(c) => c,
                Err(_) => continue,
            };
            let manifest: serde_json::Value = match serde_json::from_str(&content) {
                Ok(v) => v,
                Err(_) => continue,
            };
            let layers = match manifest.get("layers").and_then(|l| l.as_array()) {
                Some(l) => l,
                None => continue,
            };
            let mut found = Vec::new();
            for layer in layers {
                let mtype = layer
                    .get("mediaType")
                    .and_then(|m| m.as_str())
                    .unwrap_or("");
                if mtype != media_type {
                    continue;
                }
                let digest = match layer.get("digest").and_then(|d| d.as_str()) {
                    Some(d) => d,
                    None => continue,
                };
                let root = match Self::extract_models_root(&manifest_path) {
                    Some(r) => r,
                    None => continue,
                };
                if let Some(blob) = Self::find_blob_for_digest(&root, digest) {
                    found.push(blob);
                }
            }
            if !found.is_empty() {
                return found;
            }
        }
        Vec::new()
    }

    fn find_sibling_projector(&self, model_id: &str) -> Option<PathBuf> {
        // Direct-path GGUF (no Ollama manifest): a sibling `mmproj*.gguf` in
        // the model file's directory IS the projector - the llama.cpp/HF
        // convention (model.gguf + mmproj-*.gguf side by side, e.g. Pixtral).
        let model_file = self.find_model_file(model_id)?;
        let dir = model_file.parent()?;
        if let Ok(entries) = std::fs::read_dir(dir) {
            for e in entries.flatten() {
                let p = e.path();
                let Some(name) = p.file_name().map(|n| n.to_string_lossy().to_lowercase()) else {
                    continue;
                };
                if name.starts_with("mmproj") && name.ends_with(".gguf") && p != model_file {
                    debug!("📍 Found sibling mmproj projector: {}", p.display());
                    return Some(p);
                }
            }
        }
        None
    }

    /// Find model file by name
    /// The resolved local file for a model id, for callers outside the loader (a pipeline tail
    /// resolving the model it must load a layer range of). Same resolution `load_model` uses.
    pub fn resolve_model_file(&self, model_id: &str) -> Option<PathBuf> {
        self.find_model_file(model_id)
    }

    /// The directories a hub repository id is looked up in, as [`hub_roots_of`] lists them for
    /// the configured models directory.
    pub(super) fn hub_roots(&self) -> Vec<PathBuf> {
        hub_roots_of(self.config.models_dir.as_deref())
    }

    /// The files a load of this model reads: the image a sleeping model keeps in host memory.
    ///
    /// A GGUF brings every part of its set, the draft head beside it when the engine drafts
    /// with it, its vision projector and the tokenizer files beside it.
    /// A checkpoint directory brings the weight shards of its layout and its JSON files.
    /// `None` when the model resolves to neither.
    pub(crate) fn sleep_files(&self) -> Option<Vec<PathBuf>> {
        use std::io::Read;
        let found = self.find_model_file(&self.config.model_id)?;
        if found.is_dir() {
            return checkpoint_files(&found);
        }
        let mut magic = [0u8; 4];
        let mut open = std::fs::File::open(&found).ok()?;
        if !(open.metadata().ok()?.is_file()
            && open.read_exact(&mut magic).is_ok()
            && &magic == b"GGUF")
        {
            return None;
        }
        let mut files =
            crate::tensor::quantized::gguf_source::set_files(&found, self.config.recorded_drafts)
                .ok()?;
        files.extend(
            self.find_projector_blob_for_model(&self.config.model_id)
                .filter(|p| p.is_file()),
        );
        let beside = found.parent()?;
        files.extend(
            ["tokenizer.json", "tokenizer_config.json"]
                .into_iter()
                .map(|name| beside.join(name))
                .filter(|p| p.is_file()),
        );
        Some(files)
    }

    pub(super) fn find_model_file(&self, model_id: &str) -> Option<PathBuf> {
        // AWQ (HF safetensors) checkpoint: the model reference is a
        // directory whose config.json declares quant_method==awq (a direct
        // snapshot dir or an HF hub dir with snapshots/<hash>). Return the
        // resolved dir; `load_model` detects it and uses the AWQ loader. This
        // only fires for real AWQ dirs, so the Ollama/GGUF path is untouched.
        if let Some(dir) = resolve_awq_dir(model_id) {
            return Some(PathBuf::from(dir));
        }
        {
            // HF repo-id (`org/name`) -> hub dir under the configured models_dir's
            // huggingface/hub cache, plus the configured huggingface_models_dir.
            let roots = self.hub_roots();
            if let Some(md) = &self.config.models_dir {
                if let Some(dir) = resolve_awq_dir(&md.to_string_lossy()) {
                    return Some(PathBuf::from(dir));
                }
            }
            if let Some(dir) = resolve_awq_repo(model_id, &roots) {
                return Some(PathBuf::from(dir));
            }
            if let Some(file) = resolve_hub_gguf(model_id, &roots) {
                return Some(file);
            }
            if let Some(dir) = resolve_hub_checkpoint(model_id, &roots) {
                return Some(dir);
            }
        }
        // Try to find GGUF file in models directory
        if let Some(models_dir) = &self.config.models_dir {
            // If models_dir points directly to a GGUF file, use it
            if models_dir.exists() && models_dir.is_file() {
                if models_dir.extension().is_some_and(|e| e == "gguf") {
                    return Some(models_dir.clone());
                }
                // Otherwise treat as manifest
                return self.load_from_manifest(models_dir);
            }

            // models_dir is the Ollama root - try to find the manifest
            // Ollama structure: ~/.ollama/models/manifests/{registry}/library/{model_name}/{tag}
            if models_dir.is_dir() {
                debug!(
                    "📂 Looking for Ollama manifest in: {}",
                    models_dir.display()
                );

                // Parse model_id to construct manifest path
                // Examples: "tinyllama:latest" or "devstral-small-2:latest"
                let (model_name, tag) = if model_id.contains(':') {
                    let parts: Vec<&str> = model_id.split(':').collect();
                    (
                        parts[0].to_lowercase(),
                        parts.get(1).copied().unwrap_or("latest"),
                    )
                } else {
                    (model_id.to_lowercase(), "latest")
                };

                debug!("🔍 Looking for model: '{}' with tag: '{}'", model_name, tag);

                // Check if manifests directory exists
                let manifests_dir = models_dir.join("manifests");
                debug!("📂 Manifests dir exists: {}", manifests_dir.exists());

                if manifests_dir.exists() {
                    // Scan for all registries in manifests/ and look for the model
                    if let Ok(registry_entries) = std::fs::read_dir(&manifests_dir) {
                        for registry_entry in registry_entries.flatten() {
                            if let Ok(registry_type) = registry_entry.file_type() {
                                if registry_type.is_dir() {
                                    let registry_path = registry_entry.path();
                                    if let Some(registry_name) =
                                        registry_path.file_name().and_then(|n| n.to_str())
                                    {
                                        debug!("📂 Found registry: {}", registry_name);

                                        // For namespaced models (e.g., "x/flux2-klein"),
                                        // try {namespace}/{model}/{tag} directly under registry
                                        if model_name.contains('/') {
                                            let parts: Vec<&str> =
                                                model_name.splitn(2, '/').collect();
                                            let model_dir =
                                                registry_path.join(parts[0]).join(parts[1]);
                                            if model_dir.exists() {
                                                debug!(
                                                    "📂 Found namespaced model dir: {}",
                                                    model_dir.display()
                                                );
                                                let manifest_path = model_dir.join(tag);
                                                if manifest_path.exists() && manifest_path.is_file()
                                                {
                                                    debug!("✅ Found manifest!");
                                                    if let Some(blob) =
                                                        self.load_from_manifest(&manifest_path)
                                                    {
                                                        return Some(blob);
                                                    }
                                                }
                                                if tag != "latest" {
                                                    let manifest_path_latest =
                                                        model_dir.join("latest");
                                                    if manifest_path_latest.exists()
                                                        && manifest_path_latest.is_file()
                                                    {
                                                        debug!("✅ Found manifest (latest)!");
                                                        if let Some(blob) = self.load_from_manifest(
                                                            &manifest_path_latest,
                                                        ) {
                                                            return Some(blob);
                                                        }
                                                    }
                                                }
                                            }
                                        }

                                        // Try library/{model_name}/{tag} (official models)
                                        let library_dir = registry_path.join("library");
                                        if library_dir.exists() {
                                            let model_dir = library_dir.join(&model_name);
                                            if model_dir.exists() {
                                                debug!(
                                                    "📂 Found model dir at registry '{}': {}",
                                                    registry_name,
                                                    model_dir.display()
                                                );

                                                // Try with specified tag
                                                let manifest_path = model_dir.join(tag);
                                                debug!(
                                                    "🔍 Trying manifest: {}",
                                                    manifest_path.display()
                                                );
                                                if manifest_path.exists() && manifest_path.is_file()
                                                {
                                                    debug!("✅ Found manifest!");
                                                    if let Some(blob) =
                                                        self.load_from_manifest(&manifest_path)
                                                    {
                                                        return Some(blob);
                                                    }
                                                }

                                                // Try with "latest" tag
                                                if tag != "latest" {
                                                    let manifest_path_latest =
                                                        model_dir.join("latest");
                                                    debug!(
                                                        "🔍 Trying manifest (latest): {}",
                                                        manifest_path_latest.display()
                                                    );
                                                    if manifest_path_latest.exists()
                                                        && manifest_path_latest.is_file()
                                                    {
                                                        debug!("✅ Found manifest!");
                                                        if let Some(blob) = self.load_from_manifest(
                                                            &manifest_path_latest,
                                                        ) {
                                                            return Some(blob);
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    debug!("❌ Model not found in any registry");
                }
            }

            // Try direct path first
            let direct_path = models_dir.join(model_id);
            if direct_path.exists() && direct_path.is_file() {
                return Some(direct_path);
            }

            // Try with .gguf extension
            let gguf_path = direct_path.with_extension("gguf");
            if gguf_path.exists() && gguf_path.is_file() {
                return Some(gguf_path);
            }

            // Try in subdirectory (Ollama cache style)
            let subdir_path = models_dir.join(model_id).join("model.gguf");
            if subdir_path.exists() && subdir_path.is_file() {
                return Some(subdir_path);
            }

            // Try HuggingFace style
            let hf_path = models_dir.join(model_id).join("snapshots");
            if hf_path.exists() && hf_path.is_dir() {
                if let Ok(entries) = std::fs::read_dir(&hf_path) {
                    for entry in entries.flatten() {
                        if let Ok(file_type) = entry.file_type() {
                            if file_type.is_dir() {
                                if let Ok(snapshot_entries) = std::fs::read_dir(entry.path()) {
                                    for snapshot_entry in snapshot_entries.flatten() {
                                        let path = snapshot_entry.path();
                                        if path.extension().is_some_and(|e| e == "gguf") {
                                            return Some(path);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        None
    }
}

/// The directories a hub repository id is looked up in for the configured models directory
/// `models_dir`: its `huggingface/hub` and itself, then every configured HuggingFace hub root
/// in the order a repository held by several is read.
pub(crate) fn hub_roots_of(models_dir: Option<&std::path::Path>) -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(md) = models_dir {
        roots.push(md.join("huggingface").join("hub"));
        roots.push(md.to_path_buf());
    }
    // The configured HuggingFace hub roots (from config.toml, OS-default fallback).
    let hf = crate::config::hf_models_dirs();
    roots.extend(
        crate::inference::load::model_dirs::read_order(&hf)
            .into_iter()
            .map(hub_root),
    );
    roots
}

/// The hub cache under a Hugging Face models directory, which may name the hub itself.
pub(crate) fn hub_root(hf: PathBuf) -> PathBuf {
    if hf.file_name().is_some_and(|n| n == "hub") {
        hf
    } else {
        hf.join("hub")
    }
}

/// The hub id of the text model a checkpoint's `config.json` names when the checkpoint is a
/// speech tower without one: an `audio_config` beside a `text_model_id`.
pub(crate) fn named_text_model(config: &serde_json::Value) -> Option<&str> {
    config.get("audio_config")?;
    config
        .get("text_model_id")?
        .as_str()
        .filter(|id| !id.trim().is_empty())
}

/// The text model of a checkpoint that is a speech tower and the name of a text model: its
/// `config.json` declares an `audio_config` and a `text_model_id`. The directory of that
/// model in the hub caches `roots` (by its full id, else by its name under any owner), when it
/// is a checkpoint this build reads.
pub(crate) fn composite_text_dir(dir: &std::path::Path, roots: &[PathBuf]) -> Option<PathBuf> {
    let config: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).ok()?).ok()?;
    let id = named_text_model(&config)?;
    if let Some(d) = resolve_awq_repo(id, roots) {
        return Some(PathBuf::from(d));
    }
    let name = id.rsplit('/').next()?.to_lowercase();
    for root in roots {
        let mut repos: Vec<PathBuf> = std::fs::read_dir(root)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name().is_some_and(|n| {
                    let n = n.to_string_lossy().to_lowercase();
                    n.starts_with("models--") && n.ends_with(&format!("--{name}"))
                })
            })
            .collect();
        repos.sort();
        for repo in repos {
            if let Some(d) = resolve_awq_dir(&repo.to_string_lossy()) {
                return Some(PathBuf::from(d));
            }
        }
    }
    None
}

/// Whether `p` is the `mmproj` of a vision or speech tower: a companion of the model file,
/// never the model.
fn is_projector_file(p: &std::path::Path) -> bool {
    p.file_name().is_some_and(|n| {
        let n = n.to_string_lossy().to_lowercase();
        // A draft head sits beside its model and is read with it, not served on its own.
        n.starts_with("mmproj") || n.ends_with(".mtp.gguf")
    })
}

/// The GGUF of a hub repository id `org/name[:selector]` inside the cache roots: any snapshot
/// of the repository, at any depth, since a repository keeps each quantisation in its own
/// directory. The selector, when given, must appear in the path below the snapshot; a split
/// model resolves to its first part. Several candidates left with no selector to tell them
/// apart resolve to none, listed in the log, rather than to an arbitrary one.
pub(crate) fn resolve_hub_gguf(model_id: &str, roots: &[PathBuf]) -> Option<PathBuf> {
    let (base, selector) = match model_id.split_once(':') {
        Some((b, s)) => (b, Some(s)),
        None => (model_id, None),
    };
    let (org, name) = base.split_once('/')?;
    if org.is_empty() || name.is_empty() || name.contains('/') {
        return None;
    }
    let hub = format!("models--{org}--{name}");
    let mut found: Vec<PathBuf> = Vec::new();
    for root in roots {
        let snapshots = root.join(&hub).join("snapshots");
        let Ok(snaps) = std::fs::read_dir(&snapshots) else {
            continue;
        };
        for snap in snaps.flatten().map(|e| e.path()).filter(|p| p.is_dir()) {
            let mut stack = vec![snap.clone()];
            while let Some(dir) = stack.pop() {
                let Ok(entries) = std::fs::read_dir(&dir) else {
                    continue;
                };
                for p in entries.flatten().map(|e| e.path()) {
                    if p.is_dir() {
                        stack.push(p);
                    } else if p.extension().is_some_and(|e| e == "gguf") && !is_projector_file(&p) {
                        let rel = p
                            .strip_prefix(&snap)
                            .unwrap_or(&p)
                            .to_string_lossy()
                            .to_string();
                        let selected = selector.is_none_or(|s| rel.contains(s));
                        if selected && split_part(&p).is_none_or(|n| n == 1) {
                            found.push(p);
                        }
                    }
                }
            }
        }
    }
    found.sort();
    found.dedup();
    match found.as_slice() {
        [one] => Some(one.clone()),
        [] => None,
        many => {
            warn!(
                "{model_id}: {} GGUF files in the cache; name one with {base}:<selector>: {}",
                many.len(),
                many.iter()
                    .map(|p| p.to_string_lossy().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            None
        }
    }
}

/// The snapshot directory of a hub repository id whose checkpoint is a set of safetensors shards
/// with the model's own `config.json`: the loader that serves it is chosen from that config.
pub(super) fn resolve_hub_checkpoint(model_id: &str, roots: &[PathBuf]) -> Option<PathBuf> {
    let (org, name) = model_id.split_once('/')?;
    if org.is_empty() || name.is_empty() || name.contains('/') || name.contains(':') {
        return None;
    }
    let hub = format!("models--{org}--{name}");
    for root in roots {
        let Ok(snaps) = std::fs::read_dir(root.join(&hub).join("snapshots")) else {
            continue;
        };
        let mut dirs: Vec<PathBuf> = snaps
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        dirs.sort();
        for snap in dirs {
            let has_shards = std::fs::read_dir(&snap)
                .map(|rd| {
                    rd.flatten()
                        .any(|e| e.path().extension().is_some_and(|x| x == "safetensors"))
                })
                .unwrap_or(false);
            if has_shards && snap.join("config.json").is_file() {
                return Some(snap);
            }
        }
    }
    None
}

/// The files of the checkpoint directory `dir` that a load reads: the shards of its layout and
/// the JSON files that describe it and its tokenizer. `None` when it has no loadable layout.
fn checkpoint_files(dir: &std::path::Path) -> Option<Vec<PathBuf>> {
    let (_, shards) = crate::inference::load::awq_loader::checkpoint_shards(dir).ok()?;
    let mut files: Vec<PathBuf> = shards.into_iter().map(PathBuf::from).collect();
    let mut described: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|x| x == "json"))
        .collect();
    described.sort();
    files.extend(described);
    Some(files)
}

/// The part number of a split GGUF named `<stem>-NNNNN-of-MMMMM.gguf`, `None` for a whole file.
fn split_part(path: &std::path::Path) -> Option<u32> {
    let stem = path.file_stem()?.to_str()?;
    let (head, tail) = stem.rsplit_once("-of-")?;
    if tail.is_empty() || !tail.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let (_, part) = head.rsplit_once('-')?;
    if part.len() != tail.len() {
        return None;
    }
    part.parse().ok()
}

#[cfg(test)]
mod hub_gguf_tests {
    use super::*;

    fn touch(p: &std::path::Path) {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, b"").unwrap();
    }

    /// A whole file resolves; a split resolves to its first part; two quantisations need the
    /// selector; a name with no slash is not a repository id.
    #[test]
    fn resolves_whole_split_and_selected_files() {
        let root = crate::test_dir("loken-hub-gguf");
        let snap = root.join("models--org--one").join("snapshots").join("abc");
        touch(&snap.join("one-q4.gguf"));
        // The projector beside it is no second candidate.
        touch(&snap.join("mmproj-one-f16.gguf"));
        let snap2 = root.join("models--org--two").join("snapshots").join("def");
        touch(&snap2.join("Q2_K").join("two-Q2_K-00001-of-00003.gguf"));
        touch(&snap2.join("Q2_K").join("two-Q2_K-00002-of-00003.gguf"));
        touch(&snap2.join("Q2_K").join("two-Q2_K-00003-of-00003.gguf"));
        touch(&snap2.join("Q4_K").join("two-Q4_K.gguf"));
        let roots = vec![root.clone()];

        assert_eq!(
            resolve_hub_gguf("org/one", &roots),
            Some(snap.join("one-q4.gguf"))
        );
        assert_eq!(resolve_hub_gguf("org/two", &roots), None);
        assert_eq!(
            resolve_hub_gguf("org/two:Q2_K", &roots),
            Some(snap2.join("Q2_K").join("two-Q2_K-00001-of-00003.gguf"))
        );
        assert_eq!(
            resolve_hub_gguf("org/two:Q4_K", &roots),
            Some(snap2.join("Q4_K").join("two-Q4_K.gguf"))
        );
        assert_eq!(resolve_hub_gguf("org/three", &roots), None);
        assert_eq!(resolve_hub_gguf("one", &roots), None);
        assert_eq!(
            split_part(std::path::Path::new("a-00002-of-00007.gguf")),
            Some(2)
        );
        assert_eq!(split_part(std::path::Path::new("a-of-b.gguf")), None);
        let _ = std::fs::remove_dir_all(&root);
    }
}

#[cfg(test)]
mod manifest_tests {
    use super::*;

    /// The model blob of a manifest is its model layer, though a vision model lists its
    /// projector first.
    #[test]
    fn the_model_layer_is_read_wherever_the_manifest_lists_it() {
        let root = crate::test_dir("loken-manifest");
        let _ = std::fs::remove_dir_all(&root);
        let manifest = root
            .join("manifests")
            .join("registry.ollama.ai")
            .join("library")
            .join("m")
            .join("t");
        std::fs::create_dir_all(manifest.parent().unwrap()).unwrap();
        std::fs::create_dir_all(root.join("blobs")).unwrap();
        for hash in ["aaaa", "bbbb"] {
            std::fs::write(root.join("blobs").join(format!("sha256-{hash}")), b"x").unwrap();
        }
        std::fs::write(
            &manifest,
            r#"{"layers": [
                {"mediaType": "application/vnd.ollama.image.projector", "digest": "sha256:aaaa"},
                {"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:bbbb"}
            ]}"#,
        )
        .unwrap();
        let engine = <LlmEngine as crate::inference::engine::InferenceEngine>::new();
        assert_eq!(
            engine.load_from_manifest(&manifest),
            Some(root.join("blobs").join("sha256-bbbb"))
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}

#[cfg(test)]
mod composite_tests {
    use super::*;

    /// A speech tower names its text model by `text_model_id`; a config without an
    /// `audio_config`, or with an empty id, names none.
    #[test]
    fn a_tower_config_names_its_text_model() {
        let named = |text: &str| {
            let config: serde_json::Value = serde_json::from_str(text).unwrap();
            named_text_model(&config).map(str::to_string)
        };
        assert_eq!(
            named(r#"{"audio_config": {"d_model": 8}, "text_model_id": "someone/Text-1B"}"#),
            Some("someone/Text-1B".to_string())
        );
        assert_eq!(named(r#"{"text_model_id": "someone/Text-1B"}"#), None);
        assert_eq!(named(r#"{"audio_config": {}, "text_model_id": " "}"#), None);
        assert_eq!(
            named(r#"{"audio_config": {}, "text_model_id": null}"#),
            None
        );
        assert_eq!(named(r#"{"audio_config": {}}"#), None);
    }

    /// A checkpoint that is a speech tower beside the name of a text model resolves to that
    /// model's directory, by its id or by its name under another owner; one with no such
    /// model beside it resolves to none.
    #[test]
    fn a_tower_finds_the_text_model_it_names() {
        let root = crate::test_dir("loken-composite");
        let _ = std::fs::remove_dir_all(&root);
        let text = root
            .join("models--someone--Text-Model-1B")
            .join("snapshots")
            .join("abc");
        std::fs::create_dir_all(&text).unwrap();
        std::fs::write(
            text.join("config.json"),
            r#"{"architectures": ["LlamaForCausalLM"]}"#,
        )
        .unwrap();
        std::fs::write(text.join("model.safetensors"), b"").unwrap();
        let tower = root.join("tower");
        std::fs::create_dir_all(&tower).unwrap();
        let declare = |id: &str| {
            std::fs::write(
                tower.join("config.json"),
                format!(r#"{{"model_type": "x", "audio_config": {{}}, "text_model_id": "{id}"}}"#),
            )
            .unwrap();
        };
        let roots = vec![root.clone()];
        declare("someone/Text-Model-1B");
        assert_eq!(composite_text_dir(&tower, &roots), Some(text.clone()));
        declare("other-owner/text-model-1b");
        assert_eq!(composite_text_dir(&tower, &roots), Some(text.clone()));
        declare("other-owner/Missing");
        assert_eq!(composite_text_dir(&tower, &roots), None);
        // Without an audio_config it is not a composite.
        std::fs::write(
            tower.join("config.json"),
            r#"{"text_model_id": "someone/Text-Model-1B"}"#,
        )
        .unwrap();
        assert_eq!(composite_text_dir(&tower, &roots), None);
        let _ = std::fs::remove_dir_all(&root);
    }
}

/// A hash of a GGUF file's ordinary vocabulary, read from its header: every normal piece of
/// `tokenizer.ggml.tokens` with its id. Two models with the same hash give every ordinary
/// piece the same id, which is what lets one draft for the other; control and user-defined
/// tokens (`tokenizer.ggml.token_type` other than normal) may differ between them.
pub(super) fn gguf_vocabulary_hash(path: &std::path::Path) -> Option<u64> {
    use crate::tensor::quantized::gguf_file::Value;
    /// `tokenizer.ggml.token_type` of an ordinary piece.
    const NORMAL: i32 = 1;
    let content = crate::tensor::quantized::gguf_file::open_header(path).ok()?;
    let Value::Array(tokens) = content.metadata.get("tokenizer.ggml.tokens")? else {
        return None;
    };
    let types: Option<Vec<i32>> = match content.metadata.get("tokenizer.ggml.token_type") {
        Some(Value::Array(ts)) => ts.iter().map(|t| t.to_i32().ok()).collect(),
        _ => None,
    };
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for (id, t) in tokens.iter().enumerate() {
        if types
            .as_ref()
            .and_then(|ts| ts.get(id))
            .is_some_and(|&ty| ty != NORMAL)
        {
            continue;
        }
        std::hash::Hash::hash(&(id, t.to_string().ok()?), &mut h);
    }
    Some(std::hash::Hasher::finish(&h))
}
