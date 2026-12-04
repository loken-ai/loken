//! An encoder in the BERT layout and its classification head.
//!
//! The token, position and segment rows of the input are summed and normed.
//! Each layer attends over the whole input, then adds its output to the stream and norms the sum.
//! Its feed-forward does the same.
//! The head reads the first row of the last layer's output: a projection with tanh, then the
//! classifier.
//!
//! A checkpoint is claimed by its tensors and its tokenizer.
//! The layers are placed through `HeteroPlan` and the ladder.
//! The head runs on the host, through the classification route.
//!
//! A projection and the token table are held in the dtype the checkpoint stores them in.
//! On a card, at a fidelity level that narrows, an F32 projection is held in half precision.
//! Norms, biases and the position and segment tables are held in F32.
//! The stream between the layers runs in F32.

#[cfg(test)]
mod tests;

use crate::inference::model::encoder_decoder::model::hold;
use crate::inference::model::reranker::head::{self, ClassifierHead, Pool};
use crate::inference::place::ladder;
use crate::inference::place::layer_executor::HeteroPlan;
use crate::tensor::layer::{LayerNorm, Linear};
use crate::tensor::ops::Activation;
use crate::tensor::safetensors_io::SafeTensorsLoader;
use crate::tensor::{DType, Device, Error, Result, Tensor};
use std::path::Path;

/// The token table, under the prefix of the encoder's tensors.
const TOKEN_TABLE: &str = "embeddings.word_embeddings.weight";

/// The tensors that mark the layout, under the same prefix.
const MARKS: [&str; 3] = [
    TOKEN_TABLE,
    "embeddings.position_embeddings.weight",
    "encoder.layer.0.attention.self.query.weight",
];

/// The layers of the head, under the root: the pooler with its tanh, then the classifier.
const HEAD_LAYERS: [(&str, bool); 2] = [("pooler.dense", true), ("classifier", false)];

/// The prefix of the encoder's tensors in a checkpoint whose names `names` lists.
fn prefix_of<'a>(names: impl IntoIterator<Item = &'a str>) -> Option<String> {
    names
        .into_iter()
        .filter_map(|n| n.strip_suffix(TOKEN_TABLE))
        .filter(|p| p.is_empty() || p.ends_with('.'))
        .min_by_key(|p| p.len())
        .map(str::to_string)
}

fn read_json(path: &Path) -> Result<serde_json::Value> {
    let text =
        std::fs::read_to_string(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| Error(format!("{}: {e}", path.display())))
}

fn open(dir: &Path) -> Result<SafeTensorsLoader> {
    let (_, shards) = crate::inference::load::awq_loader::checkpoint_shards(dir)
        .map_err(|e| Error(e.to_string()))?;
    unsafe { SafeTensorsLoader::multi(&shards) }
}

/// Whether `dir` holds an encoder in this layout, with a tokenizer and a classification head.
pub fn claims_checkpoint_dir(dir: &Path) -> bool {
    if !dir.is_dir() || !dir.join("tokenizer.json").is_file() || !dir.join("config.json").is_file()
    {
        return false;
    }
    let Ok(st) = open(dir) else {
        return false;
    };
    let Some(prefix) = prefix_of(st.names()) else {
        return false;
    };
    MARKS.iter().all(|m| st.contains(&format!("{prefix}{m}")))
        && st.contains(&format!("{}.weight", HEAD_LAYERS[1].0))
}

/// The geometry and the variant of an encoder.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// The prefix of the encoder's tensors.
    pub prefix: String,
    pub hidden: usize,
    pub heads: usize,
    pub layers: usize,
    pub ffn: usize,
    pub eps: f32,
    /// The rows of the position table: the longest input.
    pub positions: usize,
    pub activation: Activation,
}

impl Config {
    /// The configuration of a checkpoint whose `config.json` is `cfg` and whose encoder's
    /// tensors sit under `prefix`.
    ///
    /// A key the file leaves out takes the value the reference configuration class gives it.
    pub fn read(cfg: &serde_json::Value, prefix: String) -> Result<Self> {
        let u = |k: &str| -> Result<usize> {
            cfg[k]
                .as_u64()
                .map(|v| v as usize)
                .ok_or_else(|| Error(format!("encoder: config.json has no {k}")))
        };
        let kind = cfg["position_embedding_type"]
            .as_str()
            .unwrap_or("absolute");
        if kind != "absolute" {
            return Err(Error(format!(
                "encoder: positions of the kind {kind} are not read"
            )));
        }
        let act = cfg["hidden_act"].as_str().unwrap_or("gelu");
        let activation = serde_json::from_value(serde_json::json!(act))
            .map_err(|_| Error(format!("encoder: no activation {act}")))?;
        let hidden = u("hidden_size")?;
        Ok(Self {
            prefix,
            hidden,
            heads: u("num_attention_heads")?,
            layers: u("num_hidden_layers")?,
            ffn: u("intermediate_size")?,
            eps: cfg["layer_norm_eps"].as_f64().unwrap_or(1e-12) as f32,
            positions: u("max_position_embeddings")?,
            activation,
        })
    }

    pub fn head_dim(&self) -> usize {
        self.hidden / self.heads.max(1)
    }

    /// The name of the tensor `part` of layer `l`.
    fn layer(&self, l: usize, part: &str) -> String {
        format!("{}encoder.layer.{l}.{part}", self.prefix)
    }

    /// The name of the tensor `part` of the embeddings.
    fn embeddings(&self, part: &str) -> String {
        format!("{}embeddings.{part}", self.prefix)
    }
}

/// One layer: attention, its output norm, the feed-forward and its output norm.
struct Layer {
    device: Device,
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    attn_norm: LayerNorm,
    up: Linear,
    down: Linear,
    ffn_norm: LayerNorm,
}

/// An encoder built on the devices its placement gave each layer.
pub struct Encoder {
    cfg: Config,
    /// `[vocab, hidden]` on the device of the first layer.
    tokens: Tensor,
    /// `[positions, hidden]` in F32 on the same device.
    positions: Tensor,
    /// `[segments, hidden]` in F32 on the same device, when the checkpoint has segments.
    segments: Option<Tensor>,
    embed_norm: LayerNorm,
    layers: Vec<Layer>,
}

/// `[rows, heads * head_dim]` as `[heads, rows, head_dim]`.
fn split_heads(t: &Tensor, heads: usize, head_dim: usize) -> Result<Tensor> {
    let rows = t.dims()[0];
    t.reshape((rows, heads, head_dim))?
        .transpose(0, 1)?
        .contiguous()
}

/// `[heads, rows, head_dim]` as `[rows, heads * head_dim]`.
fn merge_heads(t: &Tensor) -> Result<Tensor> {
    let (heads, rows, head_dim) = (t.dims()[0], t.dims()[1], t.dims()[2]);
    t.transpose(0, 1)?
        .contiguous()?
        .reshape((rows, heads * head_dim))
}

impl Encoder {
    /// The encoder of `cfg` with layer `l` on `devices[l]`.
    ///
    /// `tensor(name)` reads a tensor on the host in its stored dtype, and `None` when the
    /// checkpoint holds no tensor of that name.
    /// `narrows` says whether the fidelity level lets a card hold an F32 projection in half
    /// precision.
    pub fn build(
        cfg: &Config,
        devices: &[Device],
        narrows: bool,
        tensor: &dyn Fn(&str) -> Result<Option<Tensor>>,
    ) -> Result<Self> {
        if devices.len() != cfg.layers {
            return Err(Error(format!(
                "encoder: {} devices for {} layers",
                devices.len(),
                cfg.layers
            )));
        }
        let need = |name: &str| -> Result<Tensor> {
            tensor(name)?.ok_or_else(|| Error(format!("encoder: no tensor {name}")))
        };
        let vector = |name: &str, device: &Device| -> Result<Tensor> {
            need(name)?.to_dtype(DType::F32)?.to_device(device)
        };
        let lin = |base: &str, device: &Device| -> Result<Linear> {
            let w = hold(need(&format!("{base}.weight"))?, device, narrows, false)?;
            let b = tensor(&format!("{base}.bias"))?
                .map(|b| b.to_dtype(DType::F32)?.to_device(device))
                .transpose()?;
            Linear::from_published(w, b)
        };
        let norm = |base: &str, device: &Device| -> Result<LayerNorm> {
            Ok(LayerNorm::new(
                vector(&format!("{base}.weight"), device)?,
                Some(vector(&format!("{base}.bias"), device)?),
                cfg.eps,
            ))
        };
        let layers = devices
            .iter()
            .enumerate()
            .map(|(l, device)| {
                let at = |part: &str| cfg.layer(l, part);
                Ok(Layer {
                    device: device.clone(),
                    q: lin(&at("attention.self.query"), device)?,
                    k: lin(&at("attention.self.key"), device)?,
                    v: lin(&at("attention.self.value"), device)?,
                    o: lin(&at("attention.output.dense"), device)?,
                    attn_norm: norm(&at("attention.output.LayerNorm"), device)?,
                    up: lin(&at("intermediate.dense"), device)?,
                    down: lin(&at("output.dense"), device)?,
                    ffn_norm: norm(&at("output.LayerNorm"), device)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let first = devices.first().cloned().unwrap_or(Device::Cpu);
        let tokens = hold(
            need(&cfg.embeddings("word_embeddings.weight"))?,
            &first,
            narrows,
            false,
        )?;
        let positions = vector(&cfg.embeddings("position_embeddings.weight"), &first)?;
        let segments = tensor(&cfg.embeddings("token_type_embeddings.weight"))?
            .map(|t| t.to_dtype(DType::F32)?.to_device(&first))
            .transpose()?;
        Ok(Self {
            cfg: cfg.clone(),
            tokens,
            positions,
            segments,
            embed_norm: norm(&cfg.embeddings("LayerNorm"), &first)?,
            layers,
        })
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    /// The last layer's output over `ids`, `[ids.len(), hidden]` in F32 on that layer's device.
    ///
    /// Token `i` reads segment `segments[i]`, segment 0 when `segments` is `None`.
    pub fn encode(&self, ids: &[u32], segments: Option<&[u32]>) -> Result<Tensor> {
        let cfg = &self.cfg;
        let n = ids.len();
        if n == 0 {
            return Err(Error("encoder: an empty input".into()));
        }
        if n > cfg.positions {
            return Err(Error(format!(
                "encoder: {n} tokens, past the {} positions the model reads",
                cfg.positions
            )));
        }
        let device = self.tokens.device().clone();
        let t = Tensor::from_vec_u32(ids.to_vec(), (n,))?.to_device(&device)?;
        let x = self.tokens.index_select(&t, 0)?.to_dtype(DType::F32)?;
        let x = x.add(&self.positions.narrow(0, 0, n)?)?;
        let x = match &self.segments {
            Some(table) => {
                let rows = match segments {
                    Some(s) if s.len() == n => s.to_vec(),
                    Some(s) => {
                        return Err(Error(format!(
                            "encoder: {} segments for {n} tokens",
                            s.len()
                        )))
                    }
                    None => vec![0; n],
                };
                let s = Tensor::from_vec_u32(rows, (n,))?.to_device(&device)?;
                x.add(&table.index_select(&s, 0)?)?
            }
            None => x,
        };
        let mut x = self.embed_norm.forward(&x)?;
        let (heads, head_dim) = (cfg.heads, cfg.head_dim());
        let scale = (head_dim as f32).powf(-0.5);
        for layer in &self.layers {
            x = x.to_device(&layer.device)?;
            let q = split_heads(&layer.q.forward(&x)?.affine(scale, 0.0)?, heads, head_dim)?;
            let k = split_heads(&layer.k.forward(&x)?, heads, head_dim)?;
            let v = split_heads(&layer.v.forward(&x)?, heads, head_dim)?;
            let scores = q.matmul(&k.transpose(1, 2)?.contiguous()?)?;
            let ctx = merge_heads(&scores.softmax_last_dim()?.matmul(&v)?)?;
            x = layer.attn_norm.forward(&x.add(&layer.o.forward(&ctx)?)?)?;
            let h = cfg.activation.apply(&layer.up.forward(&x)?)?;
            x = layer.ffn_norm.forward(&x.add(&layer.down.forward(&h)?)?)?;
        }
        Ok(x)
    }

    /// The last layer's output over `ids`, one row of `hidden` values per token, on the host.
    ///
    /// Token `i` reads segment `segments[i]`, segment 0 when `segments` is `None`.
    pub fn hidden_rows(&self, ids: &[u32], segments: Option<&[u32]>) -> Result<Vec<Vec<f32>>> {
        self.encode(ids, segments)?
            .to_device(&Device::Cpu)?
            .to_vec2_f32()
    }
}

/// Bytes tensor `name` of shape `dims`, stored as `stored`, takes once held on a card.
///
/// A projection or the token table takes the width it is held in.
/// A norm, a bias and a position or segment table take F32.
fn held_bytes(name: &str, dims: &[usize], stored: DType, narrows: bool) -> u64 {
    let elems = dims.iter().product::<usize>() as u64;
    let table = name.ends_with("position_embeddings.weight")
        || name.ends_with("token_type_embeddings.weight");
    let matrix = dims.len() == 2 && name.ends_with(".weight") && !table;
    let width = match (matrix, stored) {
        (false, _) => DType::F32,
        (true, DType::BF16 | DType::F16) => stored,
        (true, _) if narrows => DType::BF16,
        (true, _) => DType::F32,
    };
    elems * width.size_in_bytes() as u64
}

/// The dtype a checkpoint stores tensor `name` in, read from its header.
fn stored_dtype(st: &SafeTensorsLoader, name: &str) -> DType {
    match st.stored_format(name).map(|(f, _)| f).as_deref() {
        Some("bf16") => DType::BF16,
        Some("f16") => DType::F16,
        _ => DType::F32,
    }
}

/// What the encoder asks of the cards.
///
/// The blocks are its layers.
/// The head holds the tables and the embedding norm, on the device of the first layer.
/// The classification head stays on the host and is not counted.
/// The encoder keeps no cache between requests.
pub fn demand(cfg: &Config, st: &SafeTensorsLoader, narrows: bool) -> ladder::Demand {
    let layers = format!("{}encoder.layer.", cfg.prefix);
    let embeddings = format!("{}embeddings.", cfg.prefix);
    let (mut blocks, mut rest) = (0u64, 0u64);
    for name in st.names() {
        let dims = st.shape_of(name).unwrap_or_default();
        let bytes = held_bytes(name, &dims, stored_dtype(st, name), narrows);
        if name.starts_with(&layers) {
            blocks += bytes;
        } else if name.starts_with(&embeddings) {
            rest += bytes;
        }
    }
    ladder::Demand {
        layers: cfg.layers,
        block_bytes: blocks,
        head_bytes: rest,
        kv_bytes_per_layer: 0,
        runtime_reserve: crate::inference::place::runtime_demand::transformer_work_reserve(
            blocks + rest,
            cfg.positions,
            cfg.hidden,
            cfg.heads,
            cfg.ffn,
        ),
    }
}

/// The checkpoint at `dir` read for its load: its configuration, its tensors and what it asks
/// of the devices.
fn read_checkpoint(
    dir: &Path,
    narrows: bool,
) -> Result<(Config, SafeTensorsLoader, ladder::Demand)> {
    let st = open(dir)?;
    let prefix = prefix_of(st.names())
        .ok_or_else(|| Error(format!("{}: no {TOKEN_TABLE}", dir.display())))?;
    let cfg = Config::read(&read_json(&dir.join("config.json"))?, prefix)?;
    let demand = demand(&cfg, &st, narrows);
    Ok((cfg, st, demand))
}

/// What the checkpoint at `dir` asks of the devices, and the longest input it reads.
pub fn placement_demand(dir: &Path, narrows: bool) -> Result<(ladder::Demand, usize)> {
    let (cfg, _, demand) = read_checkpoint(dir, narrows)?;
    Ok((demand, cfg.positions))
}

/// The classification head of the checkpoint `st` of `dir`, with the labels its configuration
/// names.
///
/// It reads the first row.
/// `None` when the checkpoint holds no head whose shapes chain.
pub fn classifier(dir: &Path, st: &SafeTensorsLoader, cfg: &Config) -> Option<ClassifierHead> {
    let fetch = |name: &str| -> Option<(Vec<f32>, Vec<usize>)> {
        if !st.contains(name) {
            return None;
        }
        let t = st.load(name).ok()?;
        let dims = t.dims().to_vec();
        // MEMORY: bounded by 1 weight of the classification head.
        // CONVERSION: the head is a few small tensors read to host f32 once at load.
        let values = t
            .to_dtype(DType::F32)
            .ok()?
            .flatten_all()
            .ok()?
            .to_vec1::<f32>()
            .ok()?;
        Some((values, dims))
    };
    let pooler = format!("{}{}", cfg.prefix, HEAD_LAYERS[0].0);
    let names = [(pooler.as_str(), HEAD_LAYERS[0].1), HEAD_LAYERS[1]];
    let layers = head::read_layers(&names, &fetch)?;
    let config = read_json(&dir.join("config.json")).ok();
    let labels = config.as_ref().and_then(head::id2label);
    let activation = config
        .as_ref()
        .map_or_else(Default::default, head::Activation::of_config);
    Some(ClassifierHead::new(layers, labels, Pool::First, None).with_activation(activation))
}

/// An encoder, its tokenizer and its classification head, read from a checkpoint directory.
pub struct Classifier {
    pub encoder: Encoder,
    pub head: ClassifierHead,
    pub tokenizer: tokenizers::Tokenizer,
    /// What the encoder asked of the devices.
    pub demand: ladder::Demand,
    /// The plan the layers were built on.
    pub placed: HeteroPlan,
}

impl Classifier {
    /// The classifier of the checkpoint at `dir`, its layers placed through `HeteroPlan` and the
    /// ladder.
    ///
    /// `narrows` says whether the fidelity level lets a card hold an F32 projection in half
    /// precision.
    pub fn load(dir: &Path, narrows: bool) -> Result<Self> {
        let (cfg, st, demand) = read_checkpoint(dir, narrows)?;
        let head = classifier(dir, &st, &cfg)
            .ok_or_else(|| Error(format!("{}: no classification head", dir.display())))?;
        let tensor = |name: &str| match st.contains(name) {
            true => st.load(name).map(Some),
            false => Ok(None),
        };
        let (encoder, placed) = ladder::load("encoder", &demand, |plan| {
            let devices = ladder::layer_devices(plan, cfg.layers);
            Encoder::build(&cfg, &devices, narrows, &tensor).map(|m| (m, plan.clone()))
        })?;
        let path = dir.join("tokenizer.json");
        let tokenizer = tokenizers::Tokenizer::from_file(&path)
            .map_err(|e| Error(format!("{}: {e}", path.display())))?;
        Ok(Self {
            encoder,
            head,
            tokenizer,
            demand,
            placed,
        })
    }
}
