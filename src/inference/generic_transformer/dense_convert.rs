//! The plan of a GGUF from a safetensors checkpoint the generic route reads.
//!
//! The checkpoint is read as the generic loader reads it.
//! `DenseCheckpoint` lists its tensors under the loader's names, made as the loader makes them.
//! The configuration gives the header the loader configures the model from.
//! The file holds that header and those tensors, so the loader builds the same model from it.
//!
//! The header also carries the chat template the checkpoint declares and the model's name.
//! The query and key rows are reordered when the file's architecture pairs rotary lanes otherwise
//! than the checkpoint stores them.
//!
//! Routed expert stacks take the expert formats.
//! Every other large matrix takes the always-read format, any other tensor F32.
//!
//! A calibration record fits the matrices whose format takes an importance to what they saw.
//! A routed expert stack is then quantised expert by expert with the records of its layer.
//! A matrix whose input the record holds is quantised with that record.

use super::dense::DenseCheckpoint;
use super::dense_calibrate::{expert_stack, layer_tensor, projection_record, SITES};
use super::wide_sparse_convert::stack_records;
use crate::inference::load::awq_loader as awql;
use crate::inference::load::block_scaled_convert::{
    bytes_per, written_format, ConvertPlan, ConvertSource, Formats, Produce,
};
use crate::inference::load::calibrated::{guided, Records};
use crate::tensor::gguf_write::PlannedEntry;
use crate::tensor::quantized::gguf_file::Value;
use crate::tensor::quantized::GgmlDType;
use crate::tensor::{Error, Result};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// The tensors whose rows are rotated head by head, by the tail of their name.
const ROTATED: [&str; 6] = [
    "attn_q.weight",
    "attn_k.weight",
    "attn_q.bias",
    "attn_k.bias",
    "attn_q_norm.weight",
    "attn_k_norm.weight",
];

/// The tensors that hold rotated rows beside other rows, by the tail of their name.
const ROTATED_AMONG_OTHERS: [&str; 3] =
    ["attn_qkv.weight", "attn_q_b.weight", "attn_kv_a_mqa.weight"];

/// The routed expert stacks a source holds decoded at once, for their experts to be read one at
/// a time: a gate and an up stack quantised side by side.
const HELD_STACKS: usize = 2;

/// A stack of routed experts decoded to F32: its dimensions and its values.
type Stack = Arc<(Vec<usize>, Vec<f32>)>;

/// A checkpoint the generic route reads, as the tensors of a GGUF file.
pub struct DenseSource {
    ck: DenseCheckpoint,
    dir: PathBuf,
    /// Per row of a rotated head, the stored row it holds.
    /// Empty when the file keeps the stored order.
    head_rows: Vec<usize>,
    /// The expert stacks last read by expert, at most [`HELD_STACKS`], by name.
    held: Mutex<Vec<(String, Stack)>>,
}

/// The name a source reads expert `expert` of the stack `stack` by.
pub fn expert_slice(stack: &str, expert: usize) -> String {
    format!("{stack}[{expert}]")
}

/// The stack and the expert an [`expert_slice`] name reads.
fn slice_of(name: &str) -> Option<(&str, usize)> {
    let (stack, expert) = name.strip_suffix(']')?.rsplit_once('[')?;
    Some((stack, expert.parse().ok()?))
}

/// The rows of a head of `head_dim` rows whose first `n_rot` rows rotate, in the order of the
/// other pairing: each row of the result names the stored row it holds.
///
/// `to_adjacent` pairs row `j` with row `j + n_rot / 2` in the stored order, and pairs adjacent
/// rows in the result.
/// Otherwise the stored order pairs adjacent rows and the result pairs rows half the rotation apart.
/// Rows past `n_rot` keep their place.
pub fn head_rows(head_dim: usize, n_rot: usize, to_adjacent: bool) -> Vec<usize> {
    let half = n_rot / 2;
    let mut rows: Vec<usize> = (0..head_dim).collect();
    for j in 0..half {
        if to_adjacent {
            rows[2 * j] = j;
            rows[2 * j + 1] = j + half;
        } else {
            rows[j] = 2 * j;
            rows[j + half] = 2 * j + 1;
        }
    }
    rows
}

/// `values`, laid out as `dims` with its first axis made of heads of `rows.len()` rows, with
/// the rows of each head taken in the order `rows` gives.
fn reorder_heads(values: &[f32], dims: &[usize], rows: &[usize]) -> Result<Vec<f32>> {
    let row_len: usize = dims.iter().skip(1).product();
    let head = rows.len() * row_len;
    if head == 0 || !values.len().is_multiple_of(head) {
        return Err(Error::msg(format!(
            "{dims:?} is not made of heads of {} rows",
            rows.len()
        )));
    }
    let mut out = Vec::with_capacity(values.len());
    for h in values.chunks_exact(head) {
        for &r in rows {
            out.extend_from_slice(&h[r * row_len..(r + 1) * row_len]);
        }
    }
    Ok(out)
}

impl DenseSource {
    /// The checkpoint in `dir`, read as the generic loader reads it.
    ///
    /// A checkpoint whose model the file cannot describe is refused: a class without a head, a
    /// token table or a final norm, or with the error-function GELU.
    pub fn open(dir: &Path) -> Result<Self> {
        let path = dir.to_string_lossy();
        let cfg = awql::parse_config_json(&path).map_err(|e| Error::msg(e.to_string()))?;
        if cfg.quantized {
            return Err(Error::msg(format!(
                "{path}: a quantised checkpoint is converted from its dense weights only"
            )));
        }
        let (header, shards) =
            crate::inference::engine::llm_engine::awq_checkpoint(&path, Default::default())
                .map_err(|e| Error::msg(e.to_string()))?;
        let ck = DenseCheckpoint::open(&header, &shards, &cfg, Default::default())?;
        let refusal = if !ck.has_head {
            Some("its class has no output head")
        } else if !ck.has_token_table {
            Some("its class reads embeddings, not tokens")
        } else if !ck.has_final_norm {
            Some("its class has no final norm")
        } else if ck.erf_gelu {
            Some("its class runs the error-function GELU")
        } else {
            None
        };
        if let Some(why) = refusal {
            return Err(Error::msg(format!(
                "{path}: a GGUF file cannot describe this model: {why}"
            )));
        }
        let arch = &cfg.gguf_arch;
        let adjacent = crate::inference::model_facts::rope_pairing(arch).map_err(Error::msg)?;
        let head_rows = if adjacent == ck.adjacent_rope {
            Vec::new()
        } else {
            let names = ck.content.tensor_infos.keys();
            if let Some(n) = names
                .into_iter()
                .find(|n| ROTATED_AMONG_OTHERS.iter().any(|t| n.ends_with(t)))
            {
                return Err(Error::msg(format!(
                    "{path}: {n} holds rotated rows beside others, and the file pairs rotary \
                     lanes otherwise than the checkpoint"
                )));
            }
            let head_dim = cfg.head_dim.unwrap_or(cfg.hidden_size / cfg.n_head.max(1));
            let n_rot = header
                .metadata
                .get(&format!("{arch}.rope.dimension_count"))
                .and_then(|v| v.to_u32().ok())
                .map_or(head_dim, |v| v as usize);
            let q_rows = (0..cfg.n_layers).find_map(|il| {
                ck.content
                    .tensor_infos
                    .get(&format!("blk.{il}.attn_q.weight"))
                    .map(|t| t.shape.dims()[0])
            });
            if q_rows.is_some_and(|r| r != cfg.n_head * head_dim) {
                return Err(Error::msg(format!(
                    "{path}: the query projection holds more than its {} heads of {head_dim} \
                     rows, which a reorder of its rotary lanes would mix",
                    cfg.n_head
                )));
            }
            head_rows(head_dim, n_rot.min(head_dim), adjacent)
        };
        Ok(Self {
            ck,
            dir: dir.to_path_buf(),
            head_rows,
            held: Mutex::default(),
        })
    }

    /// Whether the file holds the query and key rows in another order than the checkpoint.
    pub fn reorders_rotary_rows(&self) -> bool {
        !self.head_rows.is_empty()
    }

    /// The checkpoint, as the generic loader reads it.
    pub(super) fn checkpoint(&self) -> &DenseCheckpoint {
        &self.ck
    }

    /// The stack `name` decoded, read once while it stays among the [`HELD_STACKS`] last read.
    fn stack(&self, name: &str) -> Result<Stack> {
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, s)) = held.iter().find(|(n, _)| n == name) {
            return Ok(s.clone());
        }
        // The oldest stack goes before the next is decoded.
        if held.len() >= HELD_STACKS {
            held.remove(0);
        }
        // MEMORY: bounded by `HELD_STACKS` expert stacks of 1 layer.
        let (dims, values) = self
            .ck
            .values_of(name)?
            .ok_or_else(|| Error::msg(format!("the checkpoint holds no {name}")))?;
        let stack: Stack = Arc::new((dims, values));
        held.push((name.to_string(), stack.clone()));
        Ok(stack)
    }
}

impl ConvertSource for DenseSource {
    fn values(&self, name: &str) -> Result<Vec<f32>> {
        if let Some((stack, expert)) = slice_of(name) {
            let held = self.stack(stack)?;
            let (dims, values) = (&held.0, &held.1);
            let [n, rows, cols] = dims[..] else {
                return Err(Error::msg(format!("{stack}: a stack of dims {dims:?}")));
            };
            if expert >= n {
                return Err(Error::msg(format!("{stack}: no expert {expert} of {n}")));
            }
            let one = rows * cols;
            // MEMORY: bounded by 1 expert's matrix.
            return Ok(values[expert * one..(expert + 1) * one].to_vec());
        }
        let (dims, values) = self
            .ck
            .values_of(name)?
            .ok_or_else(|| Error::msg(format!("the checkpoint holds no {name}")))?;
        if self.head_rows.is_empty() || !ROTATED.iter().any(|t| name.ends_with(t)) {
            return Ok(values);
        }
        reorder_heads(&values, &dims, &self.head_rows)
            .map_err(|e| Error::msg(format!("{name}: {e}")))
    }
}

/// The format the tensor `name` of `dims` is written in.
///
/// A routed expert stack takes `formats.down` for its down projection, `formats.gate_up` for the
/// others.
/// Any other tensor takes the format `written_format` gives it.
fn format_of(name: &str, dims: &[usize], formats: Formats) -> Result<GgmlDType> {
    let expert = dims.len() == 3 && name.ends_with("_exps.weight");
    if !expert {
        return Ok(written_format(dims, formats.always_read));
    }
    let dtype = if name.ends_with("down_exps.weight") {
        formats.down
    } else {
        formats.gate_up
    };
    if !dims[2].is_multiple_of(dtype.block_size()) {
        return Err(Error::msg(format!(
            "{name}: rows of {} values do not tile into {dtype:?} blocks of {}",
            dims[2],
            dtype.block_size()
        )));
    }
    Ok(dtype)
}

/// The order of a file's tensors: those outside the blocks by name, then each block's by name.
fn file_order(name: &str) -> (usize, String) {
    let layer = name
        .strip_prefix("blk.")
        .and_then(|rest| rest.split('.').next())
        .and_then(|l| l.parse::<usize>().ok());
    (layer.map_or(0, |l| l + 1), name.to_string())
}

/// Where the bytes of the tensor `name` of `dims` in `dtype` come from when `records` hold the
/// calibration of its input, `None` when it is encoded as stored.
///
/// A format that takes no importance ignores the calibration.
/// A routed expert stack is quantised expert by expert with the records of its layer.
/// A matrix of [`SITES`] is quantised with the record of its input.
fn calibrated(
    name: &str,
    dims: &[usize],
    dtype: GgmlDType,
    records: &Records,
) -> Result<Option<Produce>> {
    if records.is_empty() || !guided(dtype) {
        return Ok(None);
    }
    let Some((layer, tensor)) = layer_tensor(name) else {
        return Ok(None);
    };
    let (record, produce) = match (expert_stack(tensor), dims) {
        (Some(down), &[n, _, _]) => {
            let stack = stack_records(layer, n, down);
            let shared = stack.shared.clone();
            let stored = (0..n).map(|e| expert_slice(name, e)).collect();
            (
                shared,
                Produce::Experts {
                    stored,
                    records: stack,
                },
            )
        }
        (None, &[_, _]) if SITES.contains(&tensor) => {
            let record = projection_record(layer, tensor);
            let stored = name.to_string();
            (record.clone(), Produce::Calibrated { stored, record })
        }
        _ => return Ok(None),
    };
    let Some((importance, _, _)) = records.get(&record) else {
        return Ok(None);
    };
    let cols = dims[dims.len() - 1];
    if importance.len() != cols {
        return Err(Error::msg(format!(
            "{name}: the calibration record {record} holds {} columns, the matrix {cols}",
            importance.len()
        )));
    }
    Ok(Some(produce))
}

/// The plan of the file of `src`, under the model name `model_name`, in `formats`.
///
/// The keys are the header the loader reads the checkpoint with, the checkpoint's chat template
/// when it declares one, and the model's name.
/// `records` hold the calibration the matrices are fitted to, empty for none.
pub fn plan(
    src: &DenseSource,
    formats: Formats,
    model_name: &str,
    records: &Records,
) -> Result<ConvertPlan> {
    let mut names: Vec<&String> = src.ck.content.tensor_infos.keys().collect();
    names.sort_by_cached_key(|n| file_order(n));
    let mut tensors = Vec::with_capacity(names.len());
    for name in names {
        let dims = src.ck.content.tensor_infos[name].shape.dims().to_vec();
        let dtype = format_of(name, &dims, formats)?;
        let elems: usize = dims.iter().product();
        let produce = calibrated(name, &dims, dtype, records)?
            .unwrap_or_else(|| Produce::Dense(name.clone()));
        tensors.push((
            PlannedEntry {
                name: name.clone(),
                dims,
                dtype,
                byte_len: bytes_per(dtype, elems),
            },
            produce,
        ));
    }
    let mut metadata: Vec<(String, Value)> = src
        .ck
        .content
        .metadata
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let template = crate::api::handlers::path_chat_format(&src.dir).template;
    if let Some(t) = template {
        metadata.retain(|(k, _)| k != "tokenizer.chat_template");
        metadata.push(("tokenizer.chat_template".to_string(), Value::String(t)));
    }
    metadata.retain(|(k, _)| k != "general.name");
    metadata.push(("general.name".to_string(), Value::String(model_name.into())));
    metadata.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(ConvertPlan { metadata, tensors })
}
