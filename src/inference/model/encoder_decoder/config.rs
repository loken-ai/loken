//! What an encoder-decoder checkpoint's `config.json` and tensor names say about its stacks.

use crate::tensor::ops::Activation;
use crate::tensor::{Error, Result};

/// Where a checkpoint keeps each tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// `encoder.block.{l}.layer.{sub}`: numbered sublayers, scale-only norms, relative buckets.
    T5,
    /// `{prefix}encoder.layers.{l}.self_attn`: named sublayers, LayerNorms with a bias, a learned
    /// position table per stack.
    ///
    /// The prefix is `model.` for a checkpoint saved with its head, and empty for one saved as
    /// the bare stacks.
    Bart { prefix: &'static str },
}

/// The tensors that mark the T5 layout: an encoder self attention and a decoder cross
/// attention.
const T5_MARKS: [&str; 2] = [
    "encoder.block.0.layer.0.SelfAttention.q.weight",
    "decoder.block.0.layer.1.EncDecAttention.q.weight",
];

/// The tensors that mark the BART layout under a prefix: an encoder self attention, a decoder
/// cross attention, and a position table.
const BART_MARKS: [&str; 3] = [
    "encoder.layers.0.self_attn.q_proj.weight",
    "decoder.layers.0.encoder_attn.q_proj.weight",
    "encoder.embed_positions.weight",
];

/// The prefixes a BART layout is saved under.
const BART_PREFIXES: [&str; 2] = ["model.", ""];

impl Layout {
    /// The layout whose marks `has` finds, if any.
    ///
    /// A BART layout also needs a token table on the encoder's side.
    /// An audio encoder in the same layout reads frames, not tokens, and holds none.
    pub fn detect(has: &dyn Fn(&str) -> bool) -> Option<Self> {
        if T5_MARKS.iter().all(|n| has(n)) {
            return Some(Self::T5);
        }
        BART_PREFIXES
            .into_iter()
            .find(|p| {
                BART_MARKS.iter().all(|n| has(&format!("{p}{n}")))
                    && (has(&format!("{p}shared.weight"))
                        || has(&format!("{p}encoder.embed_tokens.weight")))
            })
            .map(|prefix| Self::Bart { prefix })
    }

    /// Whether tensor `name` belongs to a layer of either stack.
    pub fn is_block(self, name: &str) -> bool {
        match self {
            Self::T5 => name.starts_with("encoder.block.") || name.starts_with("decoder.block."),
            Self::Bart { prefix } => name.strip_prefix(prefix).is_some_and(|n| {
                n.starts_with("encoder.layers.") || n.starts_with("decoder.layers.")
            }),
        }
    }

    /// Whether the projection `name` is never held in F16.
    ///
    /// The reference keeps the T5 feed-forward's output projection out of F16: the products
    /// it reads overflow F16's range.
    pub fn never_f16(self, name: &str) -> bool {
        self == Self::T5 && name.contains(".DenseReluDense.wo.")
    }
}

/// How a stack tells positions apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Positions {
    /// A learned scalar per head and per bucket of the key's distance to the query, added to
    /// the attention scores.
    ///
    /// Each stack holds one table, in its first layer, and every layer of the stack adds it.
    RelativeBias { buckets: usize, max_distance: usize },
    /// A learned row per position, added to the token rows before the first layer.
    ///
    /// Position `p` reads row `p + offset` of the stack's table.
    Learned { offset: usize },
}

/// The norm of every sublayer and stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormKind {
    /// A scale over the root mean square, without a mean or a bias.
    Rms,
    /// A scale and a bias over the mean and the variance.
    Layer,
}

/// The feed-forward between the two projections of a layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FeedForward {
    /// The activation of the first projection multiplies a second, linear projection.
    pub gated: bool,
    pub activation: Activation,
}

/// How the last hidden state becomes logits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Head {
    /// The embedding table, after the hidden state is scaled by `scale`.
    Tied { scale: f32 },
    /// A projection of its own.
    Own,
}

/// The shape of one stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stack {
    pub layers: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
}

impl Stack {
    /// Width of the attention's inner projections.
    pub fn inner(&self) -> usize {
        self.heads * self.head_dim
    }
}

/// The geometry and the variant of an encoder-decoder model.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub layout: Layout,
    pub hidden: usize,
    pub encoder: Stack,
    pub decoder: Stack,
    pub vocab: usize,
    pub eps: f32,
    pub norm: NormKind,
    /// Each sublayer reads its input through its norm and adds its output to the stream.
    /// Otherwise the norm follows the sum of the stream and the sublayer's output.
    pub pre_norm: bool,
    /// Each stack ends with a norm of its own.
    pub stack_norm: bool,
    /// The sum of the token and position rows goes through a norm before the first layer.
    pub embed_norm: bool,
    /// The factor of the token rows.
    pub embed_scale: f32,
    /// The queries are scaled by the head width to the power of minus one half before their
    /// product with the keys.
    pub scaled_scores: bool,
    pub positions: Positions,
    pub feed_forward: FeedForward,
    pub head: Head,
    /// A vector the checkpoint adds to the logits.
    pub logits_bias: bool,
    /// The token the decoder reads first.
    pub decoder_start: u32,
    /// The token the decoder writes first, whatever its logits say.
    pub forced_first: Option<u32>,
    pub eos: u32,
    /// Tokens the decoder never writes.
    pub suppressed: Vec<u32>,
    /// The positions the model was trained over, which sizes the caches the placement prices.
    pub context: usize,
}

/// A key of `config.json` read as a token id: a number, or the first of a list.
fn token(v: &serde_json::Value) -> Option<u32> {
    match v {
        serde_json::Value::Array(xs) => xs.first().and_then(token),
        v => v.as_u64().map(|t| t as u32),
    }
}

/// The activation `name` spells, in the names of the reference's activation table.
fn activation(name: &str) -> Result<Activation> {
    let name = match name {
        "swish" => "silu",
        n => n,
    };
    serde_json::from_value(serde_json::json!(name))
        .map_err(|_| Error(format!("encoder-decoder: no activation {name}")))
}

impl Config {
    /// The configuration of a checkpoint whose `config.json` is `cfg`, whose
    /// `generation_config.json` is `generation`, and whose tensor shapes `shape` answers.
    ///
    /// A generation key reads `generation` first, then `cfg`.
    /// A key both files leave out takes the value the reference configuration class gives it.
    pub fn read(
        cfg: &serde_json::Value,
        generation: Option<&serde_json::Value>,
        shape: &dyn Fn(&str) -> Option<Vec<usize>>,
    ) -> Result<Self> {
        let layout = Layout::detect(&|n| shape(n).is_some())
            .ok_or_else(|| Error("encoder-decoder: no known tensor layout".into()))?;
        let gen = |k: &str| {
            generation
                .map(|g| &g[k])
                .filter(|v| !v.is_null())
                .unwrap_or(&cfg[k])
        };
        let mut c = match layout {
            Layout::T5 => Self::read_t5(cfg)?,
            Layout::Bart { prefix } => Self::read_bart(cfg, prefix, shape)?,
        };
        let pad = token(&cfg["pad_token_id"]);
        c.decoder_start = token(gen("decoder_start_token_id"))
            .or_else(|| token(gen("bos_token_id")))
            .or(pad)
            .unwrap_or(0);
        c.forced_first = token(gen("forced_bos_token_id"));
        c.eos = token(gen("eos_token_id")).unwrap_or(c.eos);
        c.suppressed = gen("bad_words_ids")
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|w| match w.as_array().map(Vec::as_slice) {
                Some([t]) => token(t),
                _ => None,
            })
            .collect();
        Ok(c)
    }

    /// The keys of a checkpoint in the T5 layout.
    fn read_t5(cfg: &serde_json::Value) -> Result<Self> {
        let need = |k: &str| -> Result<usize> {
            cfg[k]
                .as_u64()
                .map(|v| v as usize)
                .ok_or_else(|| Error(format!("encoder-decoder config.json: missing {k}")))
        };
        let or = |k: &str, default: u64| cfg[k].as_u64().unwrap_or(default);
        let hidden = need("d_model")?;
        let proj = cfg["feed_forward_proj"].as_str().unwrap_or("relu");
        let (gated, act) = match proj.strip_prefix("gated-") {
            Some(act) => (true, act),
            None => (false, proj),
        };
        // `gated-gelu` names the tanh approximation in the reference.
        let act = match (gated, act) {
            (true, "gelu") => "gelu_new",
            (_, act) => act,
        };
        let head = match cfg["tie_word_embeddings"].as_bool().unwrap_or(true) {
            true => Head::Tied {
                scale: (hidden as f32).powf(-0.5),
            },
            false => Head::Own,
        };
        let encoder = Stack {
            layers: need("num_layers")?,
            heads: need("num_heads")?,
            head_dim: need("d_kv")?,
            ffn: need("d_ff")?,
        };
        let decoder = Stack {
            layers: or("num_decoder_layers", encoder.layers as u64) as usize,
            ..encoder
        };
        Ok(Self {
            layout: Layout::T5,
            hidden,
            encoder,
            decoder,
            vocab: need("vocab_size")?,
            eps: cfg["layer_norm_epsilon"].as_f64().unwrap_or(1e-6) as f32,
            norm: NormKind::Rms,
            pre_norm: true,
            stack_norm: true,
            embed_norm: false,
            embed_scale: 1.0,
            scaled_scores: false,
            positions: Positions::RelativeBias {
                buckets: or("relative_attention_num_buckets", 32) as usize,
                max_distance: or("relative_attention_max_distance", 128) as usize,
            },
            feed_forward: FeedForward {
                gated,
                activation: activation(act)?,
            },
            head,
            logits_bias: false,
            decoder_start: 0,
            forced_first: None,
            eos: 1,
            suppressed: Vec::new(),
            context: or("n_positions", 512) as usize,
        })
    }

    /// The keys of a checkpoint in the BART layout under `prefix`.
    ///
    /// The tensors decide what the configuration classes of the layout decide by their code.
    /// A stack ending with a norm reads each sublayer through its norm.
    /// A stack without one normalises each sum.
    /// The position offset is the rows of the table past `max_position_embeddings`.
    fn read_bart(
        cfg: &serde_json::Value,
        prefix: &'static str,
        shape: &dyn Fn(&str) -> Option<Vec<usize>>,
    ) -> Result<Self> {
        let need = |k: &str| -> Result<usize> {
            cfg[k]
                .as_u64()
                .map(|v| v as usize)
                .ok_or_else(|| Error(format!("encoder-decoder config.json: missing {k}")))
        };
        let hidden = need("d_model")?;
        let stack = |side: &str| -> Result<Stack> {
            let heads = need(&format!("{side}_attention_heads"))?;
            if heads == 0 || hidden % heads != 0 {
                return Err(Error(format!(
                    "encoder-decoder: {heads} {side} heads do not divide {hidden}"
                )));
            }
            Ok(Stack {
                layers: need(&format!("{side}_layers"))?,
                heads,
                head_dim: hidden / heads,
                ffn: need(&format!("{side}_ffn_dim"))?,
            })
        };
        let (encoder, decoder) = (stack("encoder")?, stack("decoder")?);
        let context = need("max_position_embeddings")?;
        let rows = |side: &str| {
            shape(&format!("{prefix}{side}.embed_positions.weight"))
                .and_then(|s| s.first().copied())
        };
        let offset = match (rows("encoder"), rows("decoder")) {
            (Some(e), Some(d)) if e == d && e >= context => e - context,
            (e, d) => {
                return Err(Error(format!(
                    "encoder-decoder: position tables of {e:?} and {d:?} rows for {context} \
                     positions"
                )))
            }
        };
        let stack_norm = shape(&format!("{prefix}encoder.layer_norm.weight")).is_some();
        let head = match cfg["tie_word_embeddings"].as_bool().unwrap_or(true) {
            true => Head::Tied { scale: 1.0 },
            false => Head::Own,
        };
        let embed_scale = match cfg["scale_embedding"].as_bool().unwrap_or(false) {
            true => (hidden as f32).sqrt(),
            false => 1.0,
        };
        Ok(Self {
            layout: Layout::Bart { prefix },
            hidden,
            encoder,
            decoder,
            vocab: need("vocab_size")?,
            eps: 1e-5,
            norm: NormKind::Layer,
            pre_norm: stack_norm,
            stack_norm,
            embed_norm: shape(&format!("{prefix}encoder.layernorm_embedding.weight")).is_some(),
            embed_scale,
            scaled_scores: true,
            positions: Positions::Learned { offset },
            feed_forward: FeedForward {
                gated: false,
                activation: activation(cfg["activation_function"].as_str().unwrap_or("gelu"))?,
            },
            head,
            logits_bias: shape("final_logits_bias").is_some(),
            decoder_start: 0,
            forced_first: None,
            eos: 2,
            suppressed: Vec::new(),
            context,
        })
    }

    /// Layers of both stacks, encoder first.
    pub fn layers(&self) -> usize {
        self.encoder.layers + self.decoder.layers
    }
}

/// The bucket of the key at `rel = key - query` positions from its query, over `buckets`
/// buckets reaching `max_distance`.
///
/// A bidirectional stack spends half the buckets on keys after the query.
/// A causal stack sends every key after the query to bucket 0.
/// Half of the buckets on a side hold one distance each.
/// The others grow logarithmically up to `max_distance`, and the last holds every distance
/// past it.
/// The logarithm runs in F32, as the reference computes it.
pub fn relative_bucket(
    rel: i64,
    bidirectional: bool,
    buckets: usize,
    max_distance: usize,
) -> usize {
    let (side, base, n) = match bidirectional {
        true => {
            let side = buckets / 2;
            (
                side,
                if rel > 0 { side } else { 0 },
                rel.unsigned_abs() as usize,
            )
        }
        false => (buckets, 0, (-rel.min(0)) as usize),
    };
    let exact = side / 2;
    if n < exact {
        return base + n;
    }
    let ratio = (n as f32 / exact as f32).ln() / (max_distance as f32 / exact as f32).ln();
    let large = exact + (ratio * (side - exact) as f32) as usize;
    base + large.min(side - 1)
}
