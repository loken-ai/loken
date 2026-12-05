//! Single files of Hugging Face repositories, read from the hub cache or brought into it.
//!
//! A file the cache holds at the revision is answered from the cache.
//! Any other file is listed by the hub with its size and its sha256, then fetched through the
//! shared download of [`super::fetch`] into `snapshots/<commit>/<file>`.
//! The revision's ref is written once the commit is known, so the cache finds the file next time.

use std::path::PathBuf;

use anyhow::{anyhow, Result};
use serde::Deserialize;

use super::fetch;

/// The client of 1 hub cache.
#[derive(Clone)]
pub struct HubApi {
    cache: hf_hub::Cache,
    endpoint: String,
    token: Option<String>,
}

impl HubApi {
    /// A client on the hub cache at `cache_dir`, or on the default cache of the user.
    /// The token is `HF_TOKEN`, else the token file of the cache.
    pub fn new(cache_dir: Option<PathBuf>) -> HubApi {
        let cache = cache_dir.map_or_else(hf_hub::Cache::default, hf_hub::Cache::new);
        let token = std::env::var("HF_TOKEN").ok().or_else(|| cache.token());
        HubApi {
            cache,
            endpoint: super::huggingface_manager::HUB.to_string(),
            token,
        }
    }

    /// The model repository `model_id` at `revision`, a branch, a tag or a commit.
    pub fn model_at(&self, model_id: &str, revision: &str) -> HubRepo {
        HubRepo {
            api: self.clone(),
            id: model_id.to_string(),
            revision: revision.to_string(),
        }
    }

    /// The model repository `model_id` at its main revision.
    pub fn model(&self, model_id: String) -> HubRepo {
        self.model_at(&model_id, "main")
    }
}

/// 1 model repository at 1 revision.
pub struct HubRepo {
    api: HubApi,
    id: String,
    revision: String,
}

#[derive(Deserialize)]
struct Listing {
    sha: String,
    #[serde(default)]
    siblings: Vec<Sibling>,
}

#[derive(Deserialize)]
struct Sibling {
    rfilename: String,
    #[serde(default)]
    size: Option<u64>,
    #[serde(default)]
    lfs: Option<Lfs>,
}

#[derive(Deserialize)]
struct Lfs {
    #[serde(default)]
    sha256: Option<String>,
}

impl HubRepo {
    /// The path of `file` in the cache, fetched first when the cache lacks it.
    /// The calling thread waits for the download.
    pub fn get(&self, file: &str) -> Result<PathBuf> {
        if let Some(path) = self.api.cache.repo(self.cached()).get(file) {
            return Ok(path);
        }
        let (api, file) = (self.api.clone(), file.to_string());
        let (id, revision) = (self.id.clone(), self.revision.clone());
        std::thread::scope(|s| {
            s.spawn(move || {
                tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()?
                    .block_on(bring(api, id, revision, file))
            })
            .join()
            .map_err(|_| anyhow!("the hub download thread panicked"))?
        })
    }

    /// The repository as the cache names it.
    fn cached(&self) -> hf_hub::Repo {
        hf_hub::Repo::with_revision(
            self.id.clone(),
            hf_hub::RepoType::Model,
            self.revision.clone(),
        )
    }
}

/// Lists the model `id` at `revision`, fetches `file` into its snapshot and writes the ref.
async fn bring(api: HubApi, id: String, revision: String, file: String) -> Result<PathBuf> {
    let client = reqwest::Client::new();
    let mut request = client.get(format!(
        "{}/api/models/{id}/revision/{}?blobs=true",
        api.endpoint,
        revision.replace('/', "%2F")
    ));
    if let Some(token) = &api.token {
        request = request.bearer_auth(token);
    }
    // The listing waits for its answer as long as a download waits for a byte.
    let patience = crate::inference::load::fetch::RATE_WINDOW;
    let answer = tokio::time::timeout(patience, request.send())
        .await
        .map_err(|_| anyhow!("{}: listing not answered within {patience:?}", id))?
        .map_err(|e| anyhow!("{}: listing not fetched: {e}", id))?;
    if !answer.status().is_success() {
        return Err(anyhow!("{}: listing answered {}", id, answer.status()));
    }
    let listing: Listing = tokio::time::timeout(patience, answer.json())
        .await
        .map_err(|_| anyhow!("{}: listing not read within {patience:?}", id))?
        .map_err(|e| anyhow!("{}: listing unreadable: {e}", id))?;
    let sibling = listing
        .siblings
        .iter()
        .find(|s| s.rfilename == file)
        .ok_or_else(|| anyhow!("{} has no file {file} (404)", id))?;
    let dest = api
        .cache
        .path()
        .join(format!("models--{}", id.replace('/', "--")))
        .join("snapshots")
        .join(&listing.sha)
        .join(&file);
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let check = match sibling.lfs.as_ref().and_then(|l| l.sha256.as_deref()) {
        Some(sha) if fetch::is_sha256_hex(sha) => fetch::Check::Sha256(sha.to_ascii_lowercase()),
        _ => fetch::Check::LinkedEtag,
    };
    let source = fetch::Source {
        client,
        url: format!("{}/{}/resolve/{}/{file}", api.endpoint, id, listing.sha),
        bearer: api.token.clone(),
        auth: None,
    };
    let target = fetch::Target {
        dest: dest.clone(),
        size: sibling.size,
        check,
    };
    fetch::fetch(source, target, |_, _| {})
        .await
        .map_err(|e| super::huggingface_manager::gated(&id, e))?;
    let cached = hf_hub::Repo::with_revision(id, hf_hub::RepoType::Model, revision);
    api.cache.repo(cached).create_ref(&listing.sha)?;
    Ok(dest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::load::fetch::tests::{content, fast, respond, served, sha};
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    const COMMIT: &str = "c0ffee";

    /// A stub hub serving the model `o/r` at the branch `main`, commit `COMMIT`, with `files`.
    /// It counts the listings and the requests for each file.
    fn hub(files: Vec<(String, Vec<u8>)>) -> (String, Arc<Mutex<HashMap<String, usize>>>) {
        let siblings: Vec<serde_json::Value> = files
            .iter()
            .map(|(name, bytes)| {
                serde_json::json!({
                    "rfilename": name,
                    "size": bytes.len(),
                    "lfs": { "sha256": sha(bytes), "size": bytes.len() },
                })
            })
            .collect();
        let listing = serde_json::json!({ "sha": COMMIT, "siblings": siblings });
        let asked: Arc<Mutex<HashMap<String, usize>>> = Arc::default();
        let (count, listed, files) = (asked.clone(), asked.clone(), Arc::new(files));
        let file = move |axum::extract::Path((_, _, rev, path)): axum::extract::Path<(
            String,
            String,
            String,
            String,
        )>,
                         request: axum::extract::Request| {
            let (count, files) = (count.clone(), files.clone());
            async move {
                assert_eq!(rev, COMMIT);
                *count.lock().unwrap().entry(path.clone()).or_default() += 1;
                let bytes = &files.iter().find(|(name, _)| *name == path).unwrap().1;
                let range = request
                    .headers()
                    .get(axum::http::header::RANGE)
                    .map(|v| v.to_str().unwrap().to_string());
                let rest = served(bytes, range.as_deref(), true);
                respond(bytes, range.as_deref(), true, fast(rest))
            }
        };
        let app = axum::Router::new()
            .route(
                "/api/models/{owner}/{repo}/revision/{rev}",
                axum::routing::get(move || {
                    let (listing, listed) = (listing.clone(), listed.clone());
                    async move {
                        *listed.lock().unwrap().entry("listing".into()).or_default() += 1;
                        axum::Json(listing)
                    }
                }),
            )
            .route(
                "/{owner}/{repo}/resolve/{rev}/{*path}",
                axum::routing::get(file),
            );
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let runtime = tokio::runtime::Runtime::new().unwrap();
            runtime.block_on(async move {
                let port = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                tx.send(format!("http://{}", port.local_addr().unwrap()))
                    .unwrap();
                axum::serve(port, app).await.unwrap();
            });
        });
        (rx.recv().unwrap(), asked)
    }

    /// A file the cache lacks is listed, fetched into the snapshot of its commit with its
    /// sha256, and found in the cache by the next call without a request.
    #[test]
    fn a_file_is_fetched_once_into_the_cache() {
        let dir = crate::inference::load::model_dirs::tests::scratch("hub-get");
        let weights = content((1 << 20) + 3);
        let (url, asked) = hub(vec![("sub/model.safetensors".into(), weights.clone())]);
        let api = HubApi {
            cache: hf_hub::Cache::new(dir.clone()),
            endpoint: url,
            token: None,
        };
        let repo = api.model("o/r".into());

        let path = repo.get("sub/model.safetensors").unwrap();
        let again = repo.get("sub/model.safetensors").unwrap();

        assert_eq!(path, again);
        assert_eq!(
            path,
            dir.join("models--o--r/snapshots")
                .join(COMMIT)
                .join("sub/model.safetensors")
        );
        assert_eq!(sha(&std::fs::read(&path).unwrap()), sha(&weights));
        let asked = asked.lock().unwrap().clone();
        assert_eq!(asked.get("listing"), Some(&1));
        assert_eq!(asked.get("sub/model.safetensors"), Some(&1));
        assert!(repo
            .get("absent.json")
            .unwrap_err()
            .to_string()
            .contains("404"));
        let _ = std::fs::remove_dir_all(dir);
    }
}
