//! The two stacks of an encoder-decoder model, their layers placed one by one.
//!
//! The encoder runs once over the input.
//! The decoder runs one token per step, over its own past and the encoder's output.
//! A decoding holds the decoder's self attention keys and values, which grow by a row per step.
//! It also holds the cross attention keys and values each decoder layer projects from the
//! encoder's output, once per request.
//!
//! A projection and the token table are held in the dtype the checkpoint stores them in.
//! On a card, at a fidelity level that narrows, an F32 projection is held in half precision.
//! Norms, biases and position tables are held in F32.
//! The stream between the layers runs in F32.
//! The hidden state moves to the device of each layer it enters.
//! The token table, the position tables, the final norm of the decoder and the head sit on
//! the device of the last layer.

use super::config::{Config, FeedForward, Head, Layout, NormKind, Positions, Stack};
use crate::tensor::layer::{LayerNorm, Linear, RmsNorm};
use crate::tensor::ops::Activation;
use crate::tensor::{DType, Device, Error, Result, Tensor};

/// A norm of a sublayer or a stack.
enum Norm {
    Rms(RmsNorm),
    Layer(LayerNorm),
}

impl Norm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Rms(n) => n.forward(x),
            Self::Layer(n) => n.forward(x),
        }
    }
}

/// One attention: 4 projections, and the factor of the queries when the scores are scaled.
struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    scale: Option<f32>,
}

/// The feed-forward of a layer.
struct Ffn {
    wi: Linear,
    gate: Option<Linear>,
    wo: Linear,
    activation: Activation,
}

/// A layer of the encoder.
struct EncoderLayer {
    device: Device,
    attn_norm: Norm,
    attn: Attention,
    ffn_norm: Norm,
    ffn: Ffn,
}

/// A layer of the decoder.
struct DecoderLayer {
    device: Device,
    self_norm: Norm,
    self_attn: Attention,
    cross_norm: Norm,
    cross_attn: Attention,
    ffn_norm: Norm,
    ffn: Ffn,
}

/// What a stack holds outside its layers.
struct Ends {
    /// `[rows, hidden]` on the head's device, for learned positions.
    positions: Option<Tensor>,
    /// `[buckets, heads]` on the host, for relative positions.
    bias: Vec<f32>,
    /// The norm of the token and position rows, on the head's device.
    embed_norm: Option<Norm>,
    /// The norm after the last layer, on that layer's device.
    norm: Option<Norm>,
}

/// An encoder-decoder model built on the devices its placement gave each layer.
pub struct EncoderDecoder {
    cfg: Config,
    embed: Tensor,
    encoder: Vec<EncoderLayer>,
    encoder_ends: Ends,
    decoder: Vec<DecoderLayer>,
    decoder_ends: Ends,
    /// The token table when the head is tied.
    head: Linear,
    /// `[vocab]` added to the logits.
    logits_bias: Option<Tensor>,
    /// `[vocab]`: minus infinity at each token the decoder never writes, zero elsewhere.
    suppress: Option<Tensor>,
    head_device: Device,
}

/// What a request's decoder keeps between steps.
pub struct Decoding {
    /// Per decoder layer, the keys and values of the encoder's output, `[heads, input, head_dim]`.
    cross: Vec<(Tensor, Tensor)>,
    /// Per decoder layer, the keys and values of the tokens read so far.
    past: Vec<Option<(Tensor, Tensor)>>,
    /// Tokens the decoder has read.
    step: usize,
}

impl Decoding {
    /// Tokens the decoder has read.
    pub fn steps(&self) -> usize {
        self.step
    }
}

/// `[rows, heads * head_dim]` as `[heads, rows, head_dim]`.
fn split_heads(t: &Tensor, stack: &Stack) -> Result<Tensor> {
    let rows = t.dims()[0];
    t.reshape((rows, stack.heads, stack.head_dim))?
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

/// The attention of queries `q` over keys `k` and values `v`, all `[heads, rows, head_dim]`,
/// with `bias` `[heads, queries, keys]` added to the scores when given.
fn attend(q: &Tensor, k: &Tensor, v: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    let scores = q.matmul(&k.transpose(1, 2)?.contiguous()?)?;
    let scores = match bias {
        Some(b) => scores.add(b)?,
        None => scores,
    };
    scores.softmax_last_dim()?.matmul(v)
}

/// The bias of `table` (`[buckets, heads]`) for `queries` queries at `from..` over `keys` keys
/// at `0..`, as `[heads, queries, keys]` on `device`.
fn position_bias(
    table: &[f32],
    (buckets, max_distance): (usize, usize),
    bidirectional: bool,
    heads: usize,
    (from, queries, keys): (usize, usize, usize),
    device: &Device,
) -> Result<Tensor> {
    let mut bias = vec![0f32; heads * queries * keys];
    for i in 0..queries {
        for j in 0..keys {
            let rel = j as i64 - (from + i) as i64;
            let b = super::config::relative_bucket(rel, bidirectional, buckets, max_distance);
            for h in 0..heads {
                bias[(h * queries + i) * keys + j] = table[b * heads + h];
            }
        }
    }
    Tensor::from_vec_f32(bias, (heads, queries, keys))?.to_device(device)
}

/// The stream `x` after the sublayer `f`, read through `norm` first when `pre_norm` holds, and
/// with `norm` over the sum otherwise.
fn residual(
    pre_norm: bool,
    norm: &Norm,
    x: &Tensor,
    f: impl FnOnce(&Tensor) -> Result<Tensor>,
) -> Result<Tensor> {
    match pre_norm {
        true => x.add(&f(&norm.forward(x)?)?),
        false => norm.forward(&x.add(&f(x)?)?),
    }
}

impl Attention {
    /// The queries of `h`, `[heads, rows, head_dim]`, scaled when the scores are.
    fn queries(&self, h: &Tensor, stack: &Stack) -> Result<Tensor> {
        let q = self.q.forward(h)?;
        let q = match self.scale {
            Some(s) => q.affine(s, 0.0)?,
            None => q,
        };
        split_heads(&q, stack)
    }
}

impl Ffn {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.activation.apply(&self.wi.forward(x)?)?;
        let h = match &self.gate {
            Some(gate) => h.mul(&gate.forward(x)?)?,
            None => h,
        };
        self.wo.forward(&h)
    }
}

/// The dtype a projection or token table is held in.
///
/// A half-precision weight is held as stored.
/// An F16 weight the layout keeps out of F16 is widened to F32.
/// An F32 weight on a card, where the level narrows, is held in half precision: in BF16 when
/// the layout keeps it out of F16, and in the narrowest half its values fit otherwise.
/// Every other weight is held in F32.
pub(crate) fn hold(t: Tensor, device: &Device, narrows: bool, never_f16: bool) -> Result<Tensor> {
    let held = match t.dtype() {
        DType::BF16 => t,
        DType::F16 if never_f16 => t.to_dtype(DType::F32)?,
        DType::F16 => t,
        _ => {
            let t = t.to_dtype(DType::F32)?;
            match (narrows && !device.is_cpu(), never_f16) {
                (false, _) => t,
                (true, true) => t.to_dtype(DType::BF16)?,
                (true, false) => crate::inference::model::half::to_resident(&t)?,
            }
        }
    };
    held.to_device(device)
}

/// The names of the tensors of a checkpoint in each layout.
///
/// A T5 layer is a block of numbered sublayers: self attention, cross attention in the decoder,
/// then the feed-forward.
/// A BART layer names its sublayers.
mod names {
    use super::Layout;

    /// The sublayer of the feed-forward in a T5 layer of `stack`.
    fn t5_ffn(stack: &str) -> usize {
        match stack {
            "encoder" => 1,
            _ => 2,
        }
    }

    /// The projections of the self attention of layer `l` of `stack`.
    pub fn self_attn(layout: Layout, stack: &str, l: usize) -> String {
        match layout {
            Layout::T5 => format!("{stack}.block.{l}.layer.0.SelfAttention"),
            Layout::Bart { prefix } => format!("{prefix}{stack}.layers.{l}.self_attn"),
        }
    }

    /// The projections of the cross attention of decoder layer `l`.
    pub fn cross_attn(layout: Layout, l: usize) -> String {
        match layout {
            Layout::T5 => format!("decoder.block.{l}.layer.1.EncDecAttention"),
            Layout::Bart { prefix } => format!("{prefix}decoder.layers.{l}.encoder_attn"),
        }
    }

    /// The query, key, value and output projections of an attention.
    pub fn projections(layout: Layout) -> [&'static str; 4] {
        match layout {
            Layout::T5 => ["q", "k", "v", "o"],
            Layout::Bart { .. } => ["q_proj", "k_proj", "v_proj", "out_proj"],
        }
    }

    pub fn self_norm(layout: Layout, stack: &str, l: usize) -> String {
        match layout {
            Layout::T5 => format!("{stack}.block.{l}.layer.0.layer_norm"),
            Layout::Bart { prefix } => format!("{prefix}{stack}.layers.{l}.self_attn_layer_norm"),
        }
    }

    pub fn cross_norm(layout: Layout, l: usize) -> String {
        match layout {
            Layout::T5 => format!("decoder.block.{l}.layer.1.layer_norm"),
            Layout::Bart { prefix } => {
                format!("{prefix}decoder.layers.{l}.encoder_attn_layer_norm")
            }
        }
    }

    pub fn ffn_norm(layout: Layout, stack: &str, l: usize) -> String {
        match layout {
            Layout::T5 => format!("{stack}.block.{l}.layer.{}.layer_norm", t5_ffn(stack)),
            Layout::Bart { prefix } => format!("{prefix}{stack}.layers.{l}.final_layer_norm"),
        }
    }

    /// The first projection, the gate when `gated`, and the output projection of the
    /// feed-forward of layer `l` of `stack`.
    pub fn ffn(
        layout: Layout,
        stack: &str,
        l: usize,
        gated: bool,
    ) -> (String, Option<String>, String) {
        match layout {
            Layout::T5 => {
                let p = format!("{stack}.block.{l}.layer.{}.DenseReluDense", t5_ffn(stack));
                match gated {
                    true => (
                        format!("{p}.wi_0"),
                        Some(format!("{p}.wi_1")),
                        format!("{p}.wo"),
                    ),
                    false => (format!("{p}.wi"), None, format!("{p}.wo")),
                }
            }
            Layout::Bart { prefix } => {
                let p = format!("{prefix}{stack}.layers.{l}");
                (format!("{p}.fc1"), None, format!("{p}.fc2"))
            }
        }
    }

    /// The norm after the last layer of `stack`.
    pub fn stack_norm(layout: Layout, stack: &str) -> String {
        match layout {
            Layout::T5 => format!("{stack}.final_layer_norm"),
            Layout::Bart { prefix } => format!("{prefix}{stack}.layer_norm"),
        }
    }

    /// The prefix of the stacks' tensors.
    fn prefix(layout: Layout) -> &'static str {
        match layout {
            Layout::T5 => "",
            Layout::Bart { prefix } => prefix,
        }
    }

    /// The norm of the token and position rows of `stack`.
    pub fn embed_norm(layout: Layout, stack: &str) -> String {
        format!("{}{stack}.layernorm_embedding", prefix(layout))
    }

    /// The learned position table of `stack`.
    pub fn positions(layout: Layout, stack: &str) -> String {
        format!("{}{stack}.embed_positions.weight", prefix(layout))
    }

    /// The relative bias table of `stack`.
    pub fn relative_bias(stack: &str) -> String {
        format!("{stack}.block.0.layer.0.SelfAttention.relative_attention_bias.weight")
    }

    /// The names the token table is stored under, the first present being read.
    pub fn embed(layout: Layout) -> [String; 2] {
        let p = prefix(layout);
        [
            format!("{p}shared.weight"),
            format!("{p}encoder.embed_tokens.weight"),
        ]
    }

    /// The head of its own.
    pub const HEAD: &str = "lm_head";

    /// The vector added to the logits.
    pub const LOGITS_BIAS: &str = "final_logits_bias";

    /// Whether tensor `name` is a copy of the token table the model does not read.
    pub fn is_table_copy(name: &str) -> bool {
        name.ends_with("embed_tokens.weight")
    }
}

pub(super) use names::{embed as table_names, is_table_copy, HEAD, LOGITS_BIAS};

impl EncoderDecoder {
    /// The model of `cfg` with layer `l` on `devices[l]`, encoder layers first.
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
        if devices.len() != cfg.layers() {
            return Err(Error(format!(
                "encoder-decoder: {} devices for {} layers",
                devices.len(),
                cfg.layers()
            )));
        }
        let layout = cfg.layout;
        let need = |name: &str| -> Result<Tensor> {
            tensor(name)?.ok_or_else(|| Error(format!("encoder-decoder: no tensor {name}")))
        };
        let matrix = |name: &str, device: &Device| -> Result<Tensor> {
            hold(need(name)?, device, narrows, layout.never_f16(name))
        };
        let vector = |name: &str, device: &Device| -> Result<Tensor> {
            need(name)?.to_dtype(DType::F32)?.to_device(device)
        };
        let lin = |base: &str, device: &Device| -> Result<Linear> {
            let w = matrix(&format!("{base}.weight"), device)?;
            let b = tensor(&format!("{base}.bias"))?
                .map(|b| b.to_dtype(DType::F32)?.to_device(device))
                .transpose()?;
            Linear::from_published(w, b)
        };
        let norm = |base: &str, device: &Device| -> Result<Norm> {
            let w = vector(&format!("{base}.weight"), device)?;
            Ok(match cfg.norm {
                NormKind::Rms => Norm::Rms(RmsNorm::new(w, cfg.eps)),
                NormKind::Layer => Norm::Layer(LayerNorm::new(
                    w,
                    Some(vector(&format!("{base}.bias"), device)?),
                    cfg.eps,
                )),
            })
        };
        let attention = |base: &str, stack: &Stack, device: &Device| -> Result<Attention> {
            let [q, k, v, o] = names::projections(layout);
            Ok(Attention {
                q: lin(&format!("{base}.{q}"), device)?,
                k: lin(&format!("{base}.{k}"), device)?,
                v: lin(&format!("{base}.{v}"), device)?,
                o: lin(&format!("{base}.{o}"), device)?,
                scale: cfg
                    .scaled_scores
                    .then(|| (stack.head_dim as f32).powf(-0.5)),
            })
        };
        let ffn = |stack: &str, l: usize, device: &Device| -> Result<Ffn> {
            let FeedForward { gated, activation } = cfg.feed_forward;
            let (wi, gate, wo) = names::ffn(layout, stack, l, gated);
            Ok(Ffn {
                wi: lin(&wi, device)?,
                gate: gate.map(|g| lin(&g, device)).transpose()?,
                wo: lin(&wo, device)?,
                activation,
            })
        };
        let (enc_devices, dec_devices) = devices.split_at(cfg.encoder.layers);
        let encoder = enc_devices
            .iter()
            .enumerate()
            .map(|(l, device)| {
                Ok(EncoderLayer {
                    device: device.clone(),
                    attn_norm: norm(&names::self_norm(layout, "encoder", l), device)?,
                    attn: attention(
                        &names::self_attn(layout, "encoder", l),
                        &cfg.encoder,
                        device,
                    )?,
                    ffn_norm: norm(&names::ffn_norm(layout, "encoder", l), device)?,
                    ffn: ffn("encoder", l, device)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let decoder = dec_devices
            .iter()
            .enumerate()
            .map(|(l, device)| {
                Ok(DecoderLayer {
                    device: device.clone(),
                    self_norm: norm(&names::self_norm(layout, "decoder", l), device)?,
                    self_attn: attention(
                        &names::self_attn(layout, "decoder", l),
                        &cfg.decoder,
                        device,
                    )?,
                    cross_norm: norm(&names::cross_norm(layout, l), device)?,
                    cross_attn: attention(&names::cross_attn(layout, l), &cfg.decoder, device)?,
                    ffn_norm: norm(&names::ffn_norm(layout, "decoder", l), device)?,
                    ffn: ffn("decoder", l, device)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let last = |ds: &[Device]| ds.last().cloned().unwrap_or(Device::Cpu);
        let head_device = last(devices);
        let ends = |stack: &str, end: &Device| -> Result<Ends> {
            Ok(Ends {
                positions: match cfg.positions {
                    Positions::Learned { .. } => {
                        Some(vector(&names::positions(layout, stack), &head_device)?)
                    }
                    Positions::RelativeBias { .. } => None,
                },
                bias: match cfg.positions {
                    Positions::RelativeBias { .. } => {
                        need(&names::relative_bias(stack))?.to_vec_f32()
                    }
                    Positions::Learned { .. } => Vec::new(),
                },
                embed_norm: cfg
                    .embed_norm
                    .then(|| norm(&names::embed_norm(layout, stack), &head_device))
                    .transpose()?,
                norm: cfg
                    .stack_norm
                    .then(|| norm(&names::stack_norm(layout, stack), end))
                    .transpose()?,
            })
        };
        let [shared, copy] = names::embed(layout);
        let table = match tensor(&shared)? {
            Some(t) => t,
            None => need(&copy)?,
        };
        let embed = hold(table, &head_device, narrows, false)?;
        let head = match cfg.head {
            Head::Tied { .. } => Linear::from_published(embed.clone(), None)?,
            Head::Own => lin(HEAD, &head_device)?,
        };
        let logits_bias = match cfg.logits_bias {
            true => Some(vector(LOGITS_BIAS, &head_device)?.reshape((cfg.vocab,))?),
            false => None,
        };
        let suppress = match cfg.suppressed.is_empty() {
            true => None,
            false => {
                let mut mask = vec![0f32; cfg.vocab];
                for &t in &cfg.suppressed {
                    if let Some(m) = mask.get_mut(t as usize) {
                        *m = f32::NEG_INFINITY;
                    }
                }
                Some(Tensor::from_vec_f32(mask, (cfg.vocab,))?.to_device(&head_device)?)
            }
        };
        Ok(Self {
            cfg: cfg.clone(),
            embed,
            encoder,
            encoder_ends: ends("encoder", &last(enc_devices))?,
            decoder,
            decoder_ends: ends("decoder", &head_device)?,
            head,
            logits_bias,
            suppress,
            head_device,
        })
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    /// The positions a stack reads before its position table ends, when it has one.
    pub fn positions(&self) -> Option<usize> {
        match self.cfg.positions {
            Positions::Learned { .. } => Some(self.cfg.context),
            Positions::RelativeBias { .. } => None,
        }
    }

    /// The input rows of `ids` at positions `from..` for the stack of `ends`,
    /// `[ids.len(), hidden]` in F32 on the head's device.
    fn rows(&self, ids: &[u32], from: usize, ends: &Ends) -> Result<Tensor> {
        let n = ids.len();
        let t = Tensor::from_vec_u32(ids.to_vec(), (n,))?.to_device(&self.head_device)?;
        let x = self.embed.index_select(&t, 0)?.to_dtype(DType::F32)?;
        let x = match self.cfg.embed_scale {
            1.0 => x,
            s => x.affine(s, 0.0)?,
        };
        let x = match (&ends.positions, self.cfg.positions) {
            (Some(table), Positions::Learned { offset }) => {
                if from + n > self.cfg.context {
                    return Err(Error(format!(
                        "encoder-decoder: position {} is past the {} the model reads",
                        from + n - 1,
                        self.cfg.context
                    )));
                }
                x.add(&table.narrow(0, from + offset, n)?)?
            }
            _ => x,
        };
        match &ends.embed_norm {
            Some(norm) => norm.forward(&x),
            None => Ok(x),
        }
    }

    /// The relative position bias of the stack of `ends`, when the model has one.
    fn bias(
        &self,
        ends: &Ends,
        bidirectional: bool,
        heads: usize,
        span: (usize, usize, usize),
        device: &Device,
    ) -> Result<Option<Tensor>> {
        match self.cfg.positions {
            Positions::RelativeBias {
                buckets,
                max_distance,
            } => position_bias(
                &ends.bias,
                (buckets, max_distance),
                bidirectional,
                heads,
                span,
                device,
            )
            .map(Some),
            Positions::Learned { .. } => Ok(None),
        }
    }

    /// The encoder's output over `ids`, `[ids.len(), hidden]`.
    pub fn encode(&self, ids: &[u32]) -> Result<Tensor> {
        if ids.is_empty() {
            return Err(Error("encoder-decoder: an empty input".into()));
        }
        let stack = &self.cfg.encoder;
        let pre = self.cfg.pre_norm;
        let s = ids.len();
        let mut x = self.rows(ids, 0, &self.encoder_ends)?;
        let mut bias: Option<Tensor> = None;
        for layer in &self.encoder {
            x = x.to_device(&layer.device)?;
            let b = match bias.take() {
                Some(b) => Some(b.to_device(&layer.device)?),
                None => self.bias(
                    &self.encoder_ends,
                    true,
                    stack.heads,
                    (0, s, s),
                    &layer.device,
                )?,
            };
            let a = &layer.attn;
            x = residual(pre, &layer.attn_norm, &x, |h| {
                let q = a.queries(h, stack)?;
                let k = split_heads(&a.k.forward(h)?, stack)?;
                let v = split_heads(&a.v.forward(h)?, stack)?;
                a.o.forward(&merge_heads(&attend(&q, &k, &v, b.as_ref())?)?)
            })?;
            x = residual(pre, &layer.ffn_norm, &x, |h| layer.ffn.forward(h))?;
            bias = b;
        }
        match &self.encoder_ends.norm {
            Some(norm) => {
                let device = self
                    .encoder
                    .last()
                    .map_or(Device::Cpu, |l| l.device.clone());
                norm.forward(&x.to_device(&device)?)
            }
            None => Ok(x),
        }
    }

    /// A decoding over the encoder's output `encoded`: each decoder layer projects its cross
    /// attention keys and values from it.
    pub fn start(&self, encoded: &Tensor) -> Result<Decoding> {
        let stack = &self.cfg.decoder;
        let cross = self
            .decoder
            .iter()
            .map(|layer| {
                let e = encoded.to_device(&layer.device)?;
                let a = &layer.cross_attn;
                Ok((
                    split_heads(&a.k.forward(&e)?, stack)?,
                    split_heads(&a.v.forward(&e)?, stack)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Decoding {
            past: vec![None; cross.len()],
            cross,
            step: 0,
        })
    }

    /// The logits of the token after `token`, `[vocab]` on the head's device, with `token`
    /// read at the decoding's next position.
    pub fn step(&self, decoding: &mut Decoding, token: u32) -> Result<Tensor> {
        let stack = &self.cfg.decoder;
        let pre = self.cfg.pre_norm;
        let t = decoding.step;
        let mut x = self.rows(&[token], t, &self.decoder_ends)?;
        let mut bias: Option<Tensor> = None;
        for (l, layer) in self.decoder.iter().enumerate() {
            x = x.to_device(&layer.device)?;
            let b = match bias.take() {
                Some(b) => Some(b.to_device(&layer.device)?),
                None => self.bias(
                    &self.decoder_ends,
                    false,
                    stack.heads,
                    (t, 1, t + 1),
                    &layer.device,
                )?,
            };
            let a = &layer.self_attn;
            let past = &mut decoding.past[l];
            x = residual(pre, &layer.self_norm, &x, |h| {
                let q = a.queries(h, stack)?;
                let k = split_heads(&a.k.forward(h)?, stack)?;
                let v = split_heads(&a.v.forward(h)?, stack)?;
                // MEMORY: bounded by the decoder's sequence: 1 key and 1 value row a generated
                // position.
                let (k, v) = match past.take() {
                    Some((pk, pv)) => (Tensor::cat(&[&pk, &k], 1)?, Tensor::cat(&[&pv, &v], 1)?),
                    None => (k, v),
                };
                let ctx = merge_heads(&attend(&q, &k, &v, b.as_ref())?)?;
                *past = Some((k, v));
                a.o.forward(&ctx)
            })?;
            let c = &layer.cross_attn;
            let (ck, cv) = &decoding.cross[l];
            x = residual(pre, &layer.cross_norm, &x, |h| {
                let q = c.queries(h, stack)?;
                c.o.forward(&merge_heads(&attend(&q, ck, cv, None)?)?)
            })?;
            x = residual(pre, &layer.ffn_norm, &x, |h| layer.ffn.forward(h))?;
            bias = b;
        }
        decoding.step += 1;
        let x = x.to_device(&self.head_device)?;
        let x = match &self.decoder_ends.norm {
            Some(norm) => norm.forward(&x)?,
            None => x,
        };
        let x = match self.cfg.head {
            Head::Tied { scale } if scale != 1.0 => x.affine(scale, 0.0)?,
            _ => x,
        };
        let logits = self.head.forward(&x)?;
        let vocab = logits.elem_count();
        let logits = logits.reshape((vocab,))?;
        match &self.logits_bias {
            Some(b) => logits.add(b),
            None => Ok(logits),
        }
    }

    /// `logits` with the tokens the decoder never writes out of reach.
    pub fn suppressed(&self, logits: Tensor) -> Result<Tensor> {
        match &self.suppress {
            Some(mask) => logits.add(mask),
            None => Ok(logits),
        }
    }
}
