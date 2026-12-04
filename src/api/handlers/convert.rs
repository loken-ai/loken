//! Calibrating and converting a released checkpoint, as detached work of the daemon.
//!
//! Both jobs take hours and hold the memory and the accelerators while they run, which is why they
//! belong to the daemon rather than to a process beside it: the daemon is what knows the store, and
//! what a client that disconnects must not cancel. Each request starts the work in a detached task
//! and streams its progress as NDJSON, the way `/api/create` does for a requantisation; a client that
//! goes away stops receiving, and the work still finishes.
//!
//! `POST /api/calibrate` serves the checkpoint over the texts the request carries and keeps the
//! record under the store, by name. `POST /api/convert` writes a GGUF from a checkpoint, and names it
//! as a model in the store, servable at once.
//!
//! A block-scaled checkpoint is converted with a calibration record, in llama.cpp's layout.
//! Any other checkpoint the generic route reads is converted in the generic loader's names and
//! keys, with a calibration record when the request names one.

use super::*;
use crate::inference::engine::llm_engine as engine;
use crate::inference::generic_transformer::wide_sparse_complete::{self as complete, Layout};
use crate::inference::generic_transformer::wide_sparse_config::WideSparseMeta;
use crate::inference::generic_transformer::{
    dense_calibrate, dense_convert, wide_sparse_calibrate, wide_sparse_convert,
    BlockScaledCheckpoint,
};
use crate::inference::load::block_scaled_convert::{self, Formats};
use crate::inference::load::calibrated::{Recipe, Records};
use crate::inference::load::{calibration, requantize::parse_dtype};
use crate::tensor::quantized::GgmlDType;
use std::path::PathBuf;
use std::sync::Mutex;

#[derive(Debug, Deserialize)]
pub(crate) struct CalibrateRequest {
    /// The released checkpoint, by its Hugging Face id.
    pub model: String,
    /// The record's name, for `/api/convert` to find it by.
    pub name: String,
    /// The texts to calibrate on; excerpts are taken from each in turn.
    pub texts: Vec<String>,
    /// Tokens per excerpt.
    pub excerpt: Option<usize>,
    /// Tokens in all.
    pub tokens: Option<usize>,
    /// Rows each projection keeps for the error correction; by default every row, while they fit.
    pub rows: Option<usize>,
    #[serde(default = "default_true")]
    pub stream: bool,
}

#[derive(Debug, Deserialize)]
pub(crate) struct ConvertRequest {
    /// The released checkpoint, by its Hugging Face id.
    pub model: String,
    /// The record `/api/calibrate` wrote, by name.
    /// A block-scaled checkpoint needs one, except to complete a file.
    /// Any other checkpoint takes one when it is named.
    #[serde(default)]
    pub calibration: Option<String>,
    /// An existing conversion, `name:tag`, to complete instead of converting again: its tensors
    /// and keys are carried byte for byte, the draft the checkpoint holds is added, and the file
    /// is laid out for the reads a token makes.
    #[serde(default)]
    pub complete: Option<String>,
    /// The model to create, `name:tag`.
    pub name: String,
    pub gate_up: Option<String>,
    pub down: Option<String>,
    /// Every large weight a token always reads: attention, shared expert, embeddings, head.
    pub always_read: Option<String>,
    pub min_rows: Option<usize>,
    pub damping: Option<f32>,
    /// `first:last`, for a partial file that checks a recipe first.
    pub layers: Option<String>,
    #[serde(default = "default_true")]
    pub stream: bool,
}

fn default_true() -> bool {
    true
}

/// Where calibration records live: beside the store's blobs, by name.
fn calibrations_dir(state: &APIServer) -> PathBuf {
    let blobs = state.model_manager.ollama().blobs_dir();
    blobs.parent().unwrap_or(&blobs).join("calibrations")
}

/// The folder of the released checkpoint `model` names in the store.
async fn checkpoint_dir(state: &APIServer, model: &str) -> Result<PathBuf, ApiError> {
    validate_model_id(model)?;
    state
        .model_manager
        .resolve_path(model, "huggingface")
        .await
        .map_err(|_| ApiError::NotFound(format!("no checkpoint {model} in the store")))
}

/// Whether `dir` is a block-scaled checkpoint: it carries the reference converter's arguments
/// in `inference/config.json`.
fn block_scaled(dir: &std::path::Path) -> bool {
    dir.join("inference").join("config.json").is_file()
}

/// Refuses `dir`, the checkpoint `model` names, unless it is block-scaled or a dense checkpoint
/// the generic route serves.
fn readable(model: &str, dir: &std::path::Path) -> Result<(), ApiError> {
    let path = dir.to_string_lossy().to_string();
    if block_scaled(dir)
        || crate::inference::load::awq_loader::find_dense_model_dir(&path).is_some()
    {
        return Ok(());
    }
    Err(ApiError::Validation(format!(
        "{model}: a block-scaled checkpoint or a dense checkpoint the generic route serves is \
         read, and this is neither"
    )))
}

/// The file of the calibration record `name`, refused when the store holds none.
fn calibration_file(state: &APIServer, name: &str) -> Result<PathBuf, ApiError> {
    validate_model_id(name)?;
    let record = calibrations_dir(state).join(format!("{}.gguf", name.replace([':', '/'], "_")));
    if !record.is_file() {
        return Err(ApiError::NotFound(format!("no calibration '{name}'")));
    }
    Ok(record)
}

/// The format `name` names, `default` when it names none.
fn format_or(name: Option<&str>, default: GgmlDType) -> Result<GgmlDType, ApiError> {
    name.map_or(Ok(default), |n| {
        parse_dtype(n).ok_or_else(|| ApiError::Validation(format!("unknown format {n}")))
    })
}

enum Msg {
    Progress(usize, usize, String),
    Done(String),
    Err(String),
}

/// Run `job` detached from the request, streaming what it reports. `job` gets a progress sink and
/// returns the status its last line carries.
fn detached<F>(stream: bool, first: String, job: F) -> Response
where
    F: FnOnce(&(dyn Fn(usize, usize, &str) + Sync)) -> std::result::Result<String, String>
        + Send
        + 'static,
{
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<Msg>();
    tokio::spawn(async move {
        let worker = tx.clone();
        let res = tokio::task::spawn_blocking(move || {
            let sink = Mutex::new(worker.clone());
            let progress = move |done: usize, total: usize, what: &str| {
                let _ = sink
                    .lock()
                    .unwrap()
                    .send(Msg::Progress(done, total, what.to_string()));
            };
            job(&progress)
        })
        .await;
        let _ = tx.send(match res {
            Ok(Ok(status)) => Msg::Done(status),
            Ok(Err(e)) => Msg::Err(e),
            Err(join) => Msg::Err(format!("task: {join}")),
        });
    });
    let line = |v: serde_json::Value| axum::body::Bytes::from(v.to_string() + "\n");
    if stream {
        let body = async_stream::stream! {
            yield Ok::<_, std::io::Error>(line(serde_json::json!({ "status": first })));
            while let Some(m) = rx.recv().await {
                yield Ok(line(match m {
                    Msg::Progress(done, total, what) => serde_json::json!({
                        "status": what, "completed": done, "total": total,
                    }),
                    Msg::Done(status) => serde_json::json!({ "status": status }),
                    Msg::Err(e) => serde_json::json!({ "status": "error", "error": e }),
                }));
            }
        };
        return Response::builder()
            .header("content-type", "application/x-ndjson")
            .body(axum::body::Body::from_stream(body))
            .unwrap();
    }
    let body = async_stream::stream! {
        let mut last = serde_json::json!({ "status": "error", "error": "the task gave no result" });
        while let Some(m) = rx.recv().await {
            match m {
                Msg::Done(status) => last = serde_json::json!({ "status": status }),
                Msg::Err(e) => last = serde_json::json!({ "status": "error", "error": e }),
                Msg::Progress(..) => {}
            }
        }
        yield Ok::<_, std::io::Error>(line(last));
    };
    Response::builder()
        .header("content-type", "application/json")
        .body(axum::body::Body::from_stream(body))
        .unwrap()
}

pub(crate) async fn calibrate_model(
    State(state): State<APIServer>,
    Json(request): Json<CalibrateRequest>,
) -> Result<Response, ApiError> {
    let dir = checkpoint_dir(&state, &request.model).await?;
    readable(&request.model, &dir)?;
    validate_model_id(&request.name)?;
    if request.texts.iter().all(|t| t.trim().is_empty()) {
        return Err(ApiError::Validation(
            "calibrate: no text to calibrate on".into(),
        ));
    }
    let records = calibrations_dir(&state);
    std::fs::create_dir_all(&records)
        .map_err(|e| ApiError::Internal(format!("calibrations dir: {e}")))?;
    let out = records.join(format!("{}.gguf", request.name.replace([':', '/'], "_")));
    let first = format!("calibrating {} as '{}'", request.model, request.name);
    Ok(detached(request.stream, first, move |progress| {
        let asked = wide_sparse_calibrate::Request {
            texts: &request.texts,
            excerpt: request.excerpt.unwrap_or(200),
            tokens: request.tokens.unwrap_or(2200),
            rows: request.rows,
        };
        let layers = |done: usize, total: usize| progress(done, total, "calibrating layers");
        if !block_scaled(&dir) {
            dense_calibrate::calibrate_checkpoint(&dir, &asked, &out, &|done, total| {
                progress(done, total, "calibrating excerpts")
            })
            .map_err(|e| e.to_string())?;
            return Ok("success".to_string());
        }
        // The model is placed by the plan and the ladder, as the engine places it to serve.
        let place = |ckpt: &BlockScaledCheckpoint, meta: &WideSparseMeta, context: usize| {
            let bytes = engine::checkpoint_bytes(&ckpt.dir)
                .map_err(|e| crate::tensor::Error::msg(e.to_string()))?;
            engine::place_wide_checkpoint(
                crate::inference::place::llm::OWNER,
                ckpt,
                meta,
                bytes,
                context,
                engine::KvQuant::Off,
            )
            .map_err(|e| crate::tensor::Error::msg(e.to_string()))
        };
        wide_sparse_calibrate::calibrate_checkpoint(&dir, &asked, &out, place, &layers)
            .map_err(|e| e.to_string())?;
        Ok("success".to_string())
    }))
}

/// A file named by the store's own naming for work in progress, beside its blobs.
fn work_file(blobs: &std::path::Path, what: &str) -> PathBuf {
    blobs.join(format!(
        ".{what}-{}-{}.gguf",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ))
}

/// Complete the existing conversion `existing` into `request.name`: carried byte for byte, the
/// checkpoint's draft added, laid out for the device the existing file is on, and checked against
/// it before it is named.
async fn complete_model(
    state: APIServer,
    request: ConvertRequest,
    dir: PathBuf,
    existing: String,
) -> Result<Response, ApiError> {
    validate_model_id(&existing)?;
    let (model, tag) = existing.split_once(':').unwrap_or((&existing, "latest"));
    let source = state
        .model_manager
        .ollama()
        .weights_blob(model, tag)
        .ok_or_else(|| ApiError::NotFound(format!("no model {existing} in the store")))?;
    let format = match request.always_read.as_deref() {
        None => None,
        Some(n) => Some(
            parse_dtype(n).ok_or_else(|| ApiError::Validation(format!("unknown format {n}")))?,
        ),
    };
    let manager = state.model_manager.clone();
    let blobs = manager.ollama().blobs_dir();
    std::fs::create_dir_all(&blobs).map_err(|e| ApiError::Internal(format!("blobs dir: {e}")))?;
    let work = work_file(&blobs, "complete");
    let first = format!("completing {existing} into '{}'", request.name);
    let name = request.name.clone();
    Ok(detached(request.stream, first, move |progress| {
        let run = || -> std::result::Result<(), String> {
            let ckpt = BlockScaledCheckpoint::open(&dir).map_err(|e| e.to_string())?;
            let src = crate::tensor::quantized::gguf_file::open_mapped_unadvised(&source)
                .map_err(|e| e.to_string())?;
            let layout = Layout::for_paths(&[source.as_path()]);
            tracing::info!(
                "completing {}: tensors on {} bytes, expert units on {}",
                source.display(),
                layout.alignment,
                layout.unit
            );
            let digest = complete::complete(
                &src,
                Some(&ckpt),
                &work,
                layout,
                format,
                &|done, total, _name| progress(done, total, "writing tensors"),
            )
            .map_err(|e| e.to_string())?;
            drop(src);
            let check = complete::verify_carried(&source, &work, &|done, total, _name| {
                progress(done, total, "checking carried tensors")
            })
            .map_err(|e| e.to_string())?;
            tracing::info!(
                "completed {}: {} keys and {} tensors carried ({} stacks as units), {} bytes \
                 equal, sha256 {digest}",
                source.display(),
                check.keys,
                check.whole + check.split,
                check.split,
                check.bytes
            );
            progress(0, 0, "writing manifest");
            ollama::store_gguf_with_digest(manager.ollama(), &work, &digest, &name, [None; 4])
        };
        let outcome = run();
        if outcome.is_err() {
            let _ = std::fs::remove_file(&work);
            let _ = std::fs::remove_file(work.with_extension("gguf.partial"));
        }
        outcome.map(|()| "success".to_string())
    }))
}

pub(crate) async fn convert_model(
    State(state): State<APIServer>,
    Json(request): Json<ConvertRequest>,
) -> Result<Response, ApiError> {
    let dir = checkpoint_dir(&state, &request.model).await?;
    validate_model_id(&request.name)?;
    if !block_scaled(&dir) {
        return convert_dense(state, request, dir);
    }
    if let Some(existing) = request.complete.clone() {
        return complete_model(state, request, dir, existing).await;
    }
    let calibration = request.calibration.clone().ok_or_else(|| {
        ApiError::Validation("convert: a calibration record is needed to convert".into())
    })?;
    let record = calibration_file(&state, &calibration)?;
    let defaults = Formats::default();
    let formats = Formats {
        gate_up: format_or(request.gate_up.as_deref(), defaults.gate_up)?,
        down: format_or(request.down.as_deref(), defaults.down)?,
        always_read: format_or(request.always_read.as_deref(), defaults.always_read)?,
    };
    let recipe = Recipe {
        min_rows: request.min_rows.unwrap_or(8),
        damping: request.damping.unwrap_or(1.0),
    };
    let layers = match request.layers.as_deref() {
        None => None,
        Some(span) => {
            let parsed = span
                .split_once(':')
                .and_then(|(a, b)| Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?)))
                .filter(|(first, last)| first <= last)
                .map(|(first, last)| first..last + 1);
            Some(parsed.ok_or_else(|| ApiError::Validation("layers takes first:last".into()))?)
        }
    };
    let manager = state.model_manager.clone();
    let blobs = manager.ollama().blobs_dir();
    std::fs::create_dir_all(&blobs).map_err(|e| ApiError::Internal(format!("blobs dir: {e}")))?;
    let work = work_file(&blobs, "convert");
    let draft_work = work_file(&blobs, "draft");
    let first = format!("converting {} into '{}'", request.model, request.name);
    let name = request.name.clone();
    let checkpoint_id = request.model.clone();
    Ok(detached(request.stream, first, move |progress| {
        let run = || -> std::result::Result<(), String> {
            let src = BlockScaledCheckpoint::open(&dir).map_err(|e| e.to_string())?;
            let cfg =
                wide_sparse_convert::checkpoint_config(&src, &dir).map_err(|e| e.to_string())?;
            let layers = layers.unwrap_or(0..cfg.n_layers);
            let started = std::time::Instant::now();
            // Only the layers written: a record is named `blk.{layer}.` and the projection.
            let wanted = |name: &str| {
                name.strip_prefix("blk.")
                    .and_then(|rest| rest.split('.').next())
                    .and_then(|l| l.parse::<usize>().ok())
                    .is_some_and(|l| layers.contains(&l))
            };
            let records = calibration::read_where(&record, &wanted).map_err(|e| e.to_string())?;
            tracing::info!(
                "convert: calibration record read in {:.2}s",
                started.elapsed().as_secs_f64()
            );
            let tokenizer =
                wide_sparse_convert::TokenizerFiles::read(&dir).map_err(|e| e.to_string())?;
            // The draft is written after the model, on the same disk: the model's room covers it.
            let layout = Layout::for_paths(&[blobs.as_path()]);
            let with_draft = complete::has_draft(&src);
            let draft_bytes = match with_draft {
                true => {
                    complete::draft_bytes_planned(&src, &draft_work, layout, formats.always_read)
                        .map_err(|e| e.to_string())?
                }
                false => 0,
            };
            let plan = wide_sparse_convert::plan(
                &src,
                &cfg,
                formats,
                layers,
                wide_sparse_convert::model_name(&checkpoint_id),
                Some(&tokenizer),
            )
            .map_err(|e| e.to_string())?;
            let digest = block_scaled_convert::convert(
                &src,
                &plan,
                &records,
                recipe,
                &work,
                draft_bytes,
                &|done, total, _name| progress(done, total, "converting tensors"),
            )
            .map_err(|e| e.to_string())?;
            progress(0, 0, "writing manifest");
            ollama::store_gguf_with_digest(manager.ollama(), &work, &digest, &name, [None; 4])?;
            // The draft is a companion of its own, which the loader finds through the model's tag.
            if with_draft {
                let digest = complete::write_draft(
                    &src,
                    &draft_work,
                    layout,
                    formats.always_read,
                    &|done, total, _name| progress(done, total, "writing the draft"),
                )
                .map_err(|e| e.to_string())?;
                ollama::store_gguf_with_digest(
                    manager.ollama(),
                    &draft_work,
                    &digest,
                    &draft_name(&name),
                    [None; 4],
                )?;
            }
            Ok(())
        };
        let outcome = run();
        if outcome.is_err() {
            for w in [&work, &draft_work] {
                let _ = std::fs::remove_file(w);
                let _ = std::fs::remove_file(w.with_extension("gguf.partial"));
            }
        }
        outcome.map(|()| "success".to_string())
    }))
}

/// Convert the checkpoint in `dir`, which the generic route reads, into `request.name`.
///
/// The file holds the tensors and keys the generic loader reads the checkpoint with.
/// An expert format not asked takes the always-read format.
/// The calibration record the request names fits the formats that take an importance.
fn convert_dense(
    state: APIServer,
    request: ConvertRequest,
    dir: PathBuf,
) -> Result<Response, ApiError> {
    let model = &request.model;
    let refused = if request.complete.is_some() {
        Some("completing a conversion")
    } else if request.layers.is_some() {
        Some("a partial file")
    } else {
        None
    };
    if let Some(what) = refused {
        return Err(ApiError::Validation(format!(
            "{model}: {what} applies to a block-scaled checkpoint, and this is not one"
        )));
    }
    readable(model, &dir)?;
    let record = match request.calibration.as_deref() {
        Some(name) => Some(calibration_file(&state, name)?),
        None => None,
    };
    let always_read = format_or(
        request.always_read.as_deref(),
        Formats::default().always_read,
    )?;
    let formats = Formats {
        gate_up: format_or(request.gate_up.as_deref(), always_read)?,
        down: format_or(request.down.as_deref(), always_read)?,
        always_read,
    };
    let recipe = Recipe {
        min_rows: request.min_rows.unwrap_or(8),
        damping: request.damping.unwrap_or(1.0),
    };
    let manager = state.model_manager.clone();
    let blobs = manager.ollama().blobs_dir();
    std::fs::create_dir_all(&blobs).map_err(|e| ApiError::Internal(format!("blobs dir: {e}")))?;
    let work = work_file(&blobs, "convert");
    let first = format!("converting {model} into '{}'", request.name);
    let name = request.name.clone();
    let checkpoint_id = request.model.clone();
    Ok(detached(request.stream, first, move |progress| {
        let run = || -> std::result::Result<(), String> {
            let src = dense_convert::DenseSource::open(&dir).map_err(|e| e.to_string())?;
            let records = match record.as_deref() {
                Some(path) => calibration::read(path).map_err(|e| e.to_string())?,
                None => Records::new(),
            };
            let plan = dense_convert::plan(
                &src,
                formats,
                wide_sparse_convert::model_name(&checkpoint_id),
                &records,
            )
            .map_err(|e| e.to_string())?;
            let digest = block_scaled_convert::convert(
                &src,
                &plan,
                &records,
                recipe,
                &work,
                0,
                &|done, total, _name| progress(done, total, "converting tensors"),
            )
            .map_err(|e| e.to_string())?;
            progress(0, 0, "writing manifest");
            ollama::store_gguf_with_digest(manager.ollama(), &work, &digest, &name, [None; 4])
        };
        let outcome = run();
        if outcome.is_err() {
            let _ = std::fs::remove_file(&work);
            let _ = std::fs::remove_file(work.with_extension("gguf.partial"));
        }
        outcome.map(|()| "success".to_string())
    }))
}

/// The name a conversion's draft companion is stored under: the model's tag with the companion
/// suffix the loader reads.
fn draft_name(name: &str) -> String {
    let (model, tag) = name.split_once(':').unwrap_or((name, "latest"));
    format!(
        "{model}:{tag}{}",
        crate::inference::generic_transformer::wide_sparse_sibling::COMPANION_TAG_SUFFIX
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A request names what it needs and takes the documented defaults for the rest.
    #[test]
    fn requests_take_their_defaults() {
        let c: CalibrateRequest = serde_json::from_str(
            r#"{"model":"deepseek-ai/DeepSeek-V4.1-Flash","name":"docs","texts":["a text"]}"#,
        )
        .unwrap();
        assert!(c.stream && c.tokens.is_none() && c.rows.is_none());
        let v: ConvertRequest = serde_json::from_str(
            r#"{"model":"deepseek-ai/DeepSeek-V4.1-Flash","calibration":"docs","name":"dsv41:iq2","stream":false}"#,
        )
        .unwrap();
        assert!(!v.stream && v.gate_up.is_none() && v.layers.is_none());
        assert!(v.complete.is_none());
        let c: ConvertRequest = serde_json::from_str(
            r#"{"model":"deepseek-ai/DeepSeek-V4.1-Flash","complete":"dsv41:iq2","name":"dsv41:iq2-dspark"}"#,
        )
        .unwrap();
        assert!(c.calibration.is_none() && c.complete.as_deref() == Some("dsv41:iq2"));
    }

    /// The draft companion takes the model's tag with a suffix, `latest` when it names none.
    #[test]
    fn the_draft_is_named_after_the_model() {
        assert_eq!(draft_name("dsv41:iq2"), "dsv41:iq2-dspark");
        assert_eq!(draft_name("dsv41"), "dsv41:latest-dspark");
    }
}
