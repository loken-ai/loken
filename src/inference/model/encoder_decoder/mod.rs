//! Encoder-decoder text generation: an encoder stack read once over the input, and a decoder
//! stack that writes the output a token at a time.
//!
//! A checkpoint is claimed by its `config.json`, which sets `is_encoder_decoder`, and by its
//! tensor layout.
//! 2 layouts are read.
//! The T5 layout has relative position buckets, scale-only norms before each sublayer, a plain
//! or gated feed-forward, and a tied or separate head.
//! The BART layout has learned position tables, LayerNorms with a bias before or after each
//! sublayer, biased projections, scaled scores and a tied head.
//!
//! The layers of both stacks are placed through `HeteroPlan` and the ladder as one stack of
//! layers, the encoder's first.

pub mod config;
pub mod model;
#[cfg(test)]
pub(crate) mod tests;

pub use config::{relative_bucket, Config, Layout};
pub use model::{Decoding, EncoderDecoder};

use crate::inference::place::ladder;
use crate::inference::place::layer_executor::HeteroPlan;
use crate::inference::sample::token_sampling::LogitsProcessor;
use crate::tensor::safetensors_io::SafeTensorsLoader;
#[cfg(test)]
use crate::tensor::Device;
use crate::tensor::{DType, Error, Result, Tensor};
use std::path::Path;

fn read_json(path: &Path) -> Result<serde_json::Value> {
    let text =
        std::fs::read_to_string(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| Error(format!("{}: {e}", path.display())))
}

fn read_config(dir: &Path) -> Result<serde_json::Value> {
    read_json(&dir.join("config.json"))
}

fn shards(dir: &Path) -> Result<Vec<String>> {
    crate::inference::load::awq_loader::checkpoint_shards(dir)
        .map(|(_, shards)| shards)
        .map_err(|e| Error(e.to_string()))
}

/// Whether `dir` holds an encoder-decoder checkpoint in a layout this module reads.
pub fn claims_checkpoint_dir(dir: &Path) -> bool {
    if !dir.is_dir() || !dir.join("tokenizer.json").is_file() {
        return false;
    }
    let declared = read_config(dir).is_ok_and(|c| c["is_encoder_decoder"].as_bool() == Some(true));
    if !declared {
        return false;
    }
    let Ok(shards) = shards(dir) else {
        return false;
    };
    let Ok(st) = (unsafe { SafeTensorsLoader::multi(&shards) }) else {
        return false;
    };
    Layout::detect(&|n| st.contains(n)).is_some()
}

/// Bytes tensor `name` of shape `dims`, stored as `stored`, takes once held on a card.
///
/// A projection or a token table takes the width it is held in (`model::hold`).
/// `narrows` says whether the fidelity level lets a card hold an F32 projection in half
/// precision.
/// A norm, a bias, a position table and a relative bias table take F32.
pub fn held_bytes(layout: Layout, name: &str, dims: &[usize], stored: DType, narrows: bool) -> u64 {
    let elems = dims.iter().product::<usize>() as u64;
    let matrix = dims.len() == 2
        && name.ends_with(".weight")
        && !name.ends_with("embed_positions.weight")
        && !name.ends_with("relative_attention_bias.weight");
    let width = match (matrix, stored) {
        (false, _) => DType::F32,
        (true, DType::F16) if layout.never_f16(name) => DType::F32,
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

/// What the model asks of the cards.
///
/// The blocks are the layers of both stacks.
/// The head holds the token table, the position tables, the final norms and the head.
/// A tied head reads the token table, and a copy of the table is not read.
/// Each decoder layer caches the keys and values of its own tokens and of the encoder's
/// output, both over the context the model was trained on, in F32.
/// The cache is spread evenly over the layers of both stacks.
pub fn demand(cfg: &Config, st: &SafeTensorsLoader, narrows: bool) -> Result<ladder::Demand> {
    let [shared, copy] = model::table_names(cfg.layout);
    let reads = |name: &str| match name {
        n if n == format!("{}.weight", model::HEAD) => cfg.head == config::Head::Own,
        n if model::is_table_copy(n) => n == copy && !st.contains(&shared),
        _ => true,
    };
    let (mut blocks, mut rest) = (0u64, 0u64);
    for name in st.names() {
        if !reads(name) {
            continue;
        }
        let dims = st.shape_of(name).unwrap_or_default();
        let bytes = held_bytes(cfg.layout, name, &dims, stored_dtype(st, name), narrows);
        match cfg.layout.is_block(name) {
            true => blocks += bytes,
            false => rest += bytes,
        }
    }
    let f32_bytes = DType::F32.size_in_bytes() as u64;
    let row = 2 * cfg.decoder.inner() as u64 * f32_bytes;
    let kv = cfg.decoder.layers as u64 * 2 * row * cfg.context as u64;
    Ok(ladder::Demand {
        layers: cfg.layers(),
        block_bytes: blocks,
        head_bytes: rest,
        kv_bytes_per_layer: kv / cfg.layers().max(1) as u64,
        runtime_reserve: crate::inference::place::runtime_demand::transformer_work_reserve(
            blocks + rest,
            cfg.context,
            cfg.hidden,
            cfg.decoder.heads,
            cfg.decoder.ffn,
        ),
    })
}

/// How a generation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum End {
    /// The decoder wrote the end-of-sequence token.
    Eos,
    /// The token cap was reached.
    Length,
    /// The caller stopped it.
    Stopped,
}

impl EncoderDecoder {
    /// The tokens the decoder writes after the encoder reads `ids`, at most `max_tokens`,
    /// each drawn from its logits by `pick`.
    ///
    /// The first token is the one the configuration forces, when it forces one.
    /// A model with a position table writes no more tokens than the table has rows.
    /// The end-of-sequence token ends the generation and is not returned.
    /// `on_token` sees each token written, and the generation stops when it returns false.
    pub fn generate(
        &self,
        ids: &[u32],
        max_tokens: usize,
        pick: &mut dyn FnMut(&Tensor) -> Result<u32>,
        on_token: &mut dyn FnMut(&[u32]) -> bool,
    ) -> Result<(Vec<u32>, End)> {
        let cfg = self.config();
        let encoded = self.encode(ids)?;
        let mut decoding = self.start(&encoded)?;
        let max_tokens = self.positions().map_or(max_tokens, |p| max_tokens.min(p));
        let mut out = Vec::new();
        let mut last = cfg.decoder_start;
        while out.len() < max_tokens {
            let logits = self.step(&mut decoding, last)?;
            let token = match (out.is_empty(), cfg.forced_first) {
                (true, Some(first)) => first,
                _ => pick(&self.suppressed(logits)?)?,
            };
            if token == cfg.eos {
                return Ok((out, End::Eos));
            }
            out.push(token);
            if !on_token(&out) {
                return Ok((out, End::Stopped));
            }
            last = token;
        }
        Ok((out, End::Length))
    }
}

/// The checkpoint at `dir` read for its load: its configuration, its tensors and what it asks
/// of the devices.
///
/// `narrows` says whether the fidelity level lets a card hold an F32 projection in half
/// precision.
fn read_checkpoint(
    dir: &Path,
    narrows: bool,
) -> Result<(Config, SafeTensorsLoader, ladder::Demand)> {
    let generation = dir.join("generation_config.json");
    let generation = generation
        .is_file()
        .then(|| read_json(&generation))
        .transpose()?;
    let shards = shards(dir)?;
    let st = unsafe { SafeTensorsLoader::multi(&shards) }?;
    let cfg = Config::read(&read_config(dir)?, generation.as_ref(), &|n| st.shape_of(n))?;
    let demand = demand(&cfg, &st, narrows)?;
    Ok((cfg, st, demand))
}

/// What the checkpoint at `dir` asks of the devices, and the positions its decoder's cache
/// holds.
/// Its load places it from this demand, on the cards [`ladder::cards`] reads.
pub fn placement_demand(dir: &Path, narrows: bool) -> Result<(ladder::Demand, usize)> {
    let (cfg, _, demand) = read_checkpoint(dir, narrows)?;
    Ok((demand, cfg.context))
}

impl EncoderDecoder {
    /// The model of the checkpoint at `dir`, its layers placed through `HeteroPlan` and the
    /// ladder, what it asked of the cards and the plan it was built on.
    ///
    /// `narrows` says whether the fidelity level lets a card hold an F32 projection in half
    /// precision.
    pub fn load(dir: &Path, narrows: bool) -> Result<(Self, ladder::Demand, HeteroPlan)> {
        let (cfg, st, demand) = read_checkpoint(dir, narrows)?;
        let tensor = |name: &str| match st.contains(name) {
            true => st.load(name).map(Some),
            false => Ok(None),
        };
        let (model, placed) = ladder::load("encoder-decoder", &demand, |plan| {
            tracing::info!(
                "encoder-decoder placement: {}",
                plan.segments
                    .iter()
                    .map(|s| format!("{}:{}-{}", s.kind, s.layer_start, s.layer_end))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
            let devices = ladder::layer_devices(plan, cfg.layers());
            EncoderDecoder::build(&cfg, &devices, narrows, &tensor).map(|m| (m, plan.clone()))
        })?;
        Ok((model, demand, placed))
    }
}

/// An encoder-decoder model and its tokenizer, served as a text-to-text model.
pub struct TextToText {
    model: EncoderDecoder,
    tokenizer: tokenizers::Tokenizer,
    /// Bytes of the weights as held.
    bytes: u64,
    /// The plan the layers were built on.
    placed: HeteroPlan,
}

/// What a text-to-text generation wrote.
#[derive(Debug, Clone)]
pub struct Generated {
    pub input_tokens: usize,
    pub tokens: Vec<u32>,
    pub text: String,
    pub end: End,
}

impl TextToText {
    /// The model and tokenizer of the checkpoint at `dir`, its layers placed through
    /// `HeteroPlan` and the ladder.
    ///
    /// `narrows` says whether the fidelity level lets a card hold an F32 projection in half
    /// precision.
    pub fn load(dir: &Path, narrows: bool) -> Result<Self> {
        let (model, demand, placed) = EncoderDecoder::load(dir, narrows)?;
        let path = dir.join("tokenizer.json");
        let tokenizer = tokenizers::Tokenizer::from_file(&path)
            .map_err(|e| Error(format!("{}: {e}", path.display())))?;
        Ok(Self {
            model,
            tokenizer,
            bytes: demand.block_bytes + demand.head_bytes,
            placed,
        })
    }

    pub fn model(&self) -> &EncoderDecoder {
        &self.model
    }

    /// Bytes of the weights as held.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// The plan the layers were built on.
    pub fn placed(&self) -> &HeteroPlan {
        &self.placed
    }

    /// The encoder's input for `prompt`, with the special tokens the tokenizer adds.
    pub fn input_ids(&self, prompt: &str) -> Result<Vec<u32>> {
        let enc = self
            .tokenizer
            .encode(prompt, true)
            .map_err(|e| Error(format!("encoder-decoder tokenizer: {e}")))?;
        Ok(enc.get_ids().to_vec())
    }

    fn text(&self, tokens: &[u32]) -> Result<String> {
        self.tokenizer
            .decode(tokens, true)
            .map_err(|e| Error(format!("encoder-decoder tokenizer: {e}")))
    }

    /// The answer to `prompt`, at most `max_tokens` tokens drawn by `sampler`.
    ///
    /// `emit` receives each new piece of text, and the generation stops when it returns false.
    /// A piece is held back while the text ends in an incomplete character.
    pub fn generate(
        &self,
        prompt: &str,
        max_tokens: usize,
        sampler: &mut LogitsProcessor,
        emit: &mut dyn FnMut(&str) -> bool,
    ) -> Result<Generated> {
        let ids = self.input_ids(prompt)?;
        let mut sent = 0usize;
        let mut failed: Option<Error> = None;
        let (tokens, end) = self.model.generate(
            &ids,
            max_tokens,
            &mut |logits| sampler.sample(logits),
            &mut |tokens| {
                let text = match self.text(tokens) {
                    Ok(t) => t,
                    Err(e) => {
                        failed = Some(e);
                        return false;
                    }
                };
                if text.ends_with('\u{FFFD}') || text.len() <= sent || !text.is_char_boundary(sent)
                {
                    return true;
                }
                let go_on = emit(&text[sent..]);
                sent = text.len();
                go_on
            },
        )?;
        if let Some(e) = failed {
            return Err(e);
        }
        let text = self.text(&tokens)?;
        if text.len() > sent && text.is_char_boundary(sent) && end != End::Stopped {
            emit(&text[sent..]);
        }
        Ok(Generated {
            input_tokens: ids.len(),
            tokens,
            text,
            end,
        })
    }
}
