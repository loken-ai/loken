//! The calibration record of a safetensors checkpoint the generic route reads.
//!
//! The model is read from the checkpoint as the engine reads it.
//! The hetero plan places its layers with no card offered, so the host runs every layer.
//! Each excerpt of the texts runs through the model from position 0.
//!
//! The record keeps what the large projections of each layer took in.
//! The projections that read 1 input share 1 record, named by [`projection_record`].
//! Each routed expert keeps the rows routed to it and the rows its down projection took.
//! Each layer of routed experts keeps the rows of their input and the importance of every down
//! projection.
//! The routed records take the names a wide sparse model's record gives them.
//!
//! A conversion reads the record to fit each matrix's low-bit format to what it saw.

use super::dense_convert::DenseSource;
use super::projection::{InputObserver, QMatMul};
use super::wide_sparse_calibrate::{rows_within, Request};
use super::wide_sparse_convert::{down_pooled, down_seen, gate_up_seen, moe_input};
use super::{GenericHeteroTransformer, GenericTransformerLayer};
use crate::inference::load::calibration::Calibration;
use crate::tensor::quantized::gguf_file::Content;
use crate::tensor::{Device, Error, Result, Tensor};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, Mutex};

/// The projections of a layer whose input is recorded, by the tensor they hold.
///
/// The first one a layer holds of the projections that share an input is watched.
pub const SITES: [&str; 8] = [
    "attn_qkv",
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
];

/// The routed expert stacks whose experts read the input of the layer's routed experts.
const GATE_UP_STACKS: [&str; 3] = ["ffn_gate_exps", "ffn_up_exps", "ffn_gate_up_exps"];

/// The routed expert stack of the down projections.
const DOWN_STACK: &str = "ffn_down_exps";

/// The record the input of the projection `tensor` of layer `layer` is kept under.
///
/// The attention's query, key and value read 1 input, kept under the query's name.
/// The feed-forward's gate and up read 1 input, kept under the up's name.
/// Every other projection keeps its own.
pub fn projection_record(layer: usize, tensor: &str) -> String {
    let kept = match tensor {
        "attn_qkv" | "attn_k" | "attn_v" => "attn_q",
        "ffn_gate" => "ffn_up",
        t => t,
    };
    format!("blk.{layer}.{kept}")
}

/// The layer and the tensor a weight `blk.{layer}.{tensor}.weight` names.
pub fn layer_tensor(name: &str) -> Option<(usize, &str)> {
    let (layer, tensor) = name.strip_prefix("blk.")?.split_once('.')?;
    Some((layer.parse().ok()?, tensor.strip_suffix(".weight")?))
}

/// Whether `tensor` is a stack of routed experts the record covers, and whether it holds the
/// down projections.
pub fn expert_stack(tensor: &str) -> Option<bool> {
    if tensor == DOWN_STACK {
        Some(true)
    } else if GATE_UP_STACKS.contains(&tensor) {
        Some(false)
    } else {
        None
    }
}

/// The projection holding the tensor `tensor` in `layer`, `None` where the layer has none.
fn site<'a>(layer: &'a mut GenericTransformerLayer, tensor: &str) -> Option<&'a mut QMatMul> {
    match tensor {
        "attn_qkv" => layer.attn_qkv.as_mut(),
        "attn_q" => layer.attn_q.as_mut(),
        "attn_k" => layer.attn_k.as_mut(),
        "attn_v" => layer.attn_v.as_mut(),
        "attn_output" => Some(&mut layer.attn_output),
        "ffn_gate" => layer.ffn_gate.as_mut(),
        "ffn_up" => Some(&mut layer.ffn_up),
        "ffn_down" => Some(&mut layer.ffn_down),
        _ => None,
    }
}

/// The key `{arch}.{key}` of the model `content` describes, `0` when it holds none.
fn arch_count(content: &Content, key: &str) -> usize {
    content
        .metadata
        .get("general.architecture")
        .and_then(|a| a.to_string().ok())
        .and_then(|arch| content.metadata.get(&format!("{arch}.{key}")))
        .and_then(|v| v.to_u32().ok())
        .map_or(0, |v| v as usize)
}

/// The values a record keeps per token of the model `content` describes, whose tokens are each
/// routed to `used` experts.
///
/// Each record of a projection keeps its input width.
/// A layer of routed experts keeps the width of their input, and `used` times the input widths
/// of a gate and up expert and of a down expert.
pub fn floats_per_token(content: &Content, used: usize) -> usize {
    let mut widths: HashMap<String, usize> = HashMap::new();
    for (name, info) in &content.tensor_infos {
        let Some((layer, tensor)) = layer_tensor(name) else {
            continue;
        };
        match (expert_stack(tensor), info.shape.dims()) {
            (Some(true), &[_, _, cols]) => {
                widths.insert(down_pooled(layer), used * cols);
            }
            (Some(false), &[_, _, cols]) => {
                widths.insert(moe_input(layer), cols);
                widths.insert(gate_up_seen(layer, 0), used * cols);
            }
            (None, &[_, cols]) if SITES.contains(&tensor) => {
                widths.insert(projection_record(layer, tensor), cols);
            }
            _ => {}
        }
    }
    widths.values().sum()
}

/// Sets or removes the watchers of every layer of `model`.
///
/// With `sink`, the first projection of [`SITES`] a layer holds for each record, and its routed
/// experts, tell `sink` what they read, at most `rows_kept` rows per record.
/// Without, every watcher is removed.
fn watch(
    model: &mut GenericHeteroTransformer,
    sink: Option<&Arc<Mutex<Calibration>>>,
    rows_kept: usize,
) {
    let first = model.first_layer;
    for (il, layer) in model.layers.iter_mut().enumerate() {
        let at = first + il;
        let mut taken = HashSet::new();
        for tensor in SITES {
            let name = projection_record(at, tensor);
            let Some(p) = site(layer, tensor) else {
                continue;
            };
            let Some(sink) = sink.filter(|_| taken.insert(name.clone())) else {
                p.watch(None);
                continue;
            };
            let sink = sink.clone();
            let observer = move |rows: &[f32], width: usize| {
                if width == 0 {
                    return;
                }
                let mut c = sink.lock().unwrap_or_else(|e| e.into_inner());
                for row in rows.chunks_exact(width) {
                    c.observe(&name, row, rows_kept);
                }
            };
            p.watch(Some(Arc::new(observer) as Arc<InputObserver>));
        }
        let Some(moe) = layer.moe.as_ref() else {
            continue;
        };
        let Some(sink) = sink else {
            moe.watch.set(None);
            continue;
        };
        let sink = sink.clone();
        // The down stack answers in the width the experts read.
        let width = moe.down_exps.shape().dims().get(1).copied().unwrap_or(0);
        let observer = move |expert: Option<usize>, rows: &[f32], down: &[f32]| {
            if width == 0 {
                return;
            }
            let mut c = sink.lock().unwrap_or_else(|e| e.into_inner());
            match expert {
                None => {
                    for row in rows.chunks_exact(width) {
                        c.observe(&moe_input(at), row, rows_kept);
                    }
                }
                Some(e) => {
                    for row in rows.chunks_exact(width) {
                        c.observe(&gate_up_seen(at, e), row, rows_kept);
                    }
                    let n = rows.len() / width;
                    if n > 0 && !down.is_empty() {
                        for row in down.chunks_exact(down.len() / n) {
                            c.observe(&down_seen(at, e), row, rows_kept);
                            // The pooled record lends its importance only: it keeps no rows.
                            c.observe(&down_pooled(at), row, 0);
                        }
                    }
                }
            }
        };
        moe.watch.set(Some(
            Arc::new(observer) as Arc<super::wide_sparse_layer::ExpertObserver>
        ));
    }
}

/// The record of `model` over `prompts`, at most `rows_kept` rows per record.
///
/// Each prompt runs from position 0.
/// `progress` is told the prompts done and the prompts in all.
pub fn record(
    model: &mut GenericHeteroTransformer,
    prompts: &[Vec<u32>],
    rows_kept: usize,
    progress: &dyn Fn(usize, usize),
) -> Result<Calibration> {
    let record = Arc::new(Mutex::new(Calibration::default()));
    watch(model, Some(&record), rows_kept);
    let mut run = Ok(());
    for (i, prompt) in prompts.iter().enumerate() {
        run = Tensor::from_vec(prompt.clone(), (1, prompt.len()), &Device::Cpu)
            .and_then(|ids| model.forward(&ids, 0))
            .map(|_| ());
        if run.is_err() {
            break;
        }
        progress(i + 1, prompts.len());
    }
    watch(model, None, rows_kept);
    run?;
    Arc::try_unwrap(record)
        .map_err(|_| Error::msg("calibration: the record is still shared"))
        .map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner()))
}

/// The model of the checkpoint `src` reads, its layers on the host, for prompts of up to
/// `context` tokens.
pub fn load_on_host(
    src: &DenseSource,
    dir: &Path,
    context: usize,
) -> Result<GenericHeteroTransformer> {
    let ck = src.checkpoint();
    let layers = arch_count(&ck.content, "block_count");
    let bytes = crate::inference::engine::llm_engine::checkpoint_bytes(dir)
        .map_err(|e| Error::msg(e.to_string()))?;
    let plan = crate::inference::place::layer_executor::host_only_plan(layers, bytes);
    GenericHeteroTransformer::from_dense_checkpoint(
        ck,
        &HashMap::new(),
        &plan,
        crate::inference::engine::llm_engine::KvQuant::Off,
        Some(context),
        false,
        false,
    )
}

/// Writes at `out` the calibration record of the checkpoint in `dir` over the excerpts `request`
/// asks for.
///
/// The rows a record keeps are sized once the model is loaded, by [`rows_within`].
/// `progress` is told the excerpts done and the excerpts in all.
pub fn calibrate_checkpoint(
    dir: &Path,
    request: &Request<'_>,
    out: &Path,
    progress: &dyn Fn(usize, usize),
) -> Result<()> {
    let src = DenseSource::open(dir)?;
    let chosen = request.excerpts_of(dir)?;
    let tokens: usize = chosen.iter().map(Vec::len).sum();
    let longest = chosen.iter().map(Vec::len).max().unwrap_or(0);
    let mut model = load_on_host(&src, dir, longest)?;
    let content = &src.checkpoint().content;
    let used = arch_count(content, "expert_used_count");
    let rows = rows_within(floats_per_token(content, used), used, tokens, request.rows);
    let record = record(&mut model, &chosen, rows, progress)?;
    drop(model);
    record.write(out, &request.note(chosen.len()))
}
