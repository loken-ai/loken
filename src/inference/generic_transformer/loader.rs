//! Split out of `inference/generic_transformer/` (move-only refactor).

#[allow(unused_imports)]
use super::*;

/// The layers of a model whose residual mixes through Sinkhorn projections around latent
/// attention.
mod wide_sparse;

// ------------------------------------------------------------
// Parallel loading helpers
// ------------------------------------------------------------

/// Raw layer tensors loaded from GGUF in parallel (Phase 1).
/// All weight tensors (QTensor); norm weights always on CPU.
struct RawGenericLayer {
    layer_idx: usize,
    device_kind: DeviceKind,
    /// Q output dim (last GGUF dim of attn_q weight), used to derive per-layer head_dim
    q_out_dim: Option<usize>,
    /// Per-layer K output dim, used to derive per-layer n_kv_head when
    /// the model uses an array-valued head_count_kv (Gemma4 26B SWA=8 /
    /// Global=2). Falls back to config.n_kv_head when None.
    k_out_dim: Option<usize>,
    // Split Q/K/V
    attn_q: Option<QTensor>,
    attn_k: Option<QTensor>,
    attn_v: Option<QTensor>,
    /// Whether `attn_q`, `attn_k` and their biases carry the key scale of `key_scale`.
    key_scaled: bool,
    // Fused QKV (Phi3)
    attn_qkv: Option<QTensor>,
    // Biases (Qwen2) - CPU QTensors, dequantized in Phase 2
    attn_q_bias: Option<QTensor>,
    attn_k_bias: Option<QTensor>,
    attn_v_bias: Option<QTensor>,
    // QK norms (Gemma3) - CPU QTensors
    attn_q_norm_qt: Option<QTensor>,
    attn_k_norm_qt: Option<QTensor>,
    // Always present
    attn_output: QTensor,
    /// Phi2: attn_output has a bias
    attn_output_bias_qt: Option<QTensor>,
    /// Per-head attention-sink logits `[n_head]`.
    attn_sinks_qt: Option<QTensor>,
    /// Scales per channel of the attention and the feed-forward outputs.
    attn_layer_scale_qt: Option<QTensor>,
    ffn_layer_scale_qt: Option<QTensor>,
    // Norm weights - always CPU
    attn_norm_qt: Option<QTensor>, // None for post-norm-only archs (OLMo2) -> Identity pre-norm
    /// Phi2/GPT-NeoX: full LayerNorm - bias on attn_norm
    attn_norm_bias_qt: Option<QTensor>,
    post_attn_norm_qt: Option<QTensor>,
    ffn_norm_qt: Option<QTensor>,
    /// The feed-forward norm's bias: that norm is a full LayerNorm.
    ffn_norm_bias_qt: Option<QTensor>,
    post_ffn_norm_qt: Option<QTensor>,
    // FFN weights
    ffn_gate: Option<QTensor>,
    ffn_up: QTensor,
    /// Phi2: ffn_up has a bias
    ffn_up_bias_qt: Option<QTensor>,
    ffn_down: QTensor,
    /// Phi2: ffn_down has a bias
    ffn_down_bias_qt: Option<QTensor>,
    // PLE (Gemma4)
    ple_inp_gate: Option<QTensor>,
    ple_proj: Option<QTensor>,
    ple_post_norm_qt: Option<QTensor>,
    ple_output_scale_qt: Option<QTensor>,
    // Gemma4-MoE per-layer weights (Some when arch==gemma4 + 26B variant)
    moe_gate_inp: Option<QTensor>,
    moe_gate_inp_scale_qt: Option<QTensor>,
    moe_gate_up_exps: Option<QTensor>,
    moe_down_exps: Option<QTensor>,
    moe_down_exps_scale_qt: Option<QTensor>,
    /// granitemoe/standard MoE: SEPARATE gate/up experts (vs gemma4's fused
    /// `moe_gate_up_exps`). When Some, the build concatenates them into the
    /// fused F32 expert cache and marks the layer as a standard (SiLU,
    /// pre-normed router, no dense shared FFN) MoE.
    moe_gate_exps: Option<QTensor>,
    moe_up_exps: Option<QTensor>,
    /// Router bias `[n_experts]` and per-expert projection biases `[n_experts, width]`.
    moe_gate_inp_bias_qt: Option<QTensor>,
    moe_gate_exps_bias_qt: Option<QTensor>,
    moe_up_exps_bias_qt: Option<QTensor>,
    moe_down_exps_bias_qt: Option<QTensor>,
    pre_ffw_norm_2_qt: Option<QTensor>,
    post_ffw_norm_1_qt: Option<QTensor>,
    post_ffw_norm_2_qt: Option<QTensor>,
    /// Sigmoid router selection bias `[n_experts]`.
    moe_exp_probs_b_qt: Option<QTensor>,
    /// The projections that narrow the routed experts' input and widen their sum back, on a
    /// layer whose experts read a narrower width than the block.
    routed_down_qt: Option<QTensor>,
    routed_up_qt: Option<QTensor>,
    /// The geodesic turns, in the order of `GEODESIC_TENSORS`, on a block that turns its
    /// residual along its sphere.
    geodesic: Option<Vec<QTensor>>,
    /// The recurrent mixer's own tensors; its output projection is `attn_output`.
    mixer: RawMixer,
    /// The block has a feed-forward sublayer.
    has_ffn: bool,
    /// Attention output gate, split from the Q projection.
    attn_gate: Option<QTensor>,
    /// Shared expert: gate (SwiGLU) or none (squared ReLU), up, down, and the scalar gate
    /// `[hidden]` scaling its output.
    shexp_gate: Option<QTensor>,
    shexp_up: Option<QTensor>,
    shexp_down: Option<QTensor>,
    shexp_scalar_gate_qt: Option<QTensor>,
    /// The wide residual's, indexer's and n-gram layer's tensors, when the block has them.
    wide: RawWide,
    /// The weights read in place from the checkpoint's mapping.
    mapped: RawMapped,
}

/// The weights of a layer read in place from the checkpoint's mapping: block-scaled fp8 whose
/// tiles and scales the host's cores read where the shards store them.
/// A projection is read so when the host runs it, routed experts on any layer.
/// The raw layer holds a placeholder in the field of each.
#[derive(Default)]
struct RawMapped {
    /// By the stem of the tensor the loader reads: `attn_output`, `ffn_gate`, `attn_q_a`.
    one: HashMap<&'static str, crate::tensor::blockscaled::projection::Projection>,
    /// The routed experts, numbered as the router numbers them.
    experts: Option<Vec<super::block_scaled_experts::BlockScaledExpert>>,
}

impl RawMapped {
    /// The projection read in place under `stem`, else `qt` as the layer holds it.
    fn or(
        &mut self,
        stem: &str,
        qt: QTensor,
        hold: impl FnOnce(QTensor) -> Result<QMatMul>,
    ) -> Result<QMatMul> {
        match self.one.remove(stem) {
            Some(p) => Ok(QMatMul::from_mapped(p)),
            None => hold(qt),
        }
    }
}

/// The tensors of a wide-residual block beyond a plain one's.
#[derive(Default)]
struct RawWide {
    attn_mixer: Option<RawMixerWeights>,
    ffn_mixer: Option<RawMixerWeights>,
    indexer: Option<RawIndexer>,
    ngram: Option<RawNgram>,
}

struct RawMixerWeights {
    norm: QTensor,
    down: QTensor,
    up: QTensor,
    inject: Option<QTensor>,
}

struct RawIndexer {
    q_proj: QTensor,
    k_proj: QTensor,
    q_norm: QTensor,
    k_norm: QTensor,
}

struct RawNgram {
    key: QTensor,
    value: QTensor,
    norm_key: QTensor,
    norm_query: QTensor,
    norm_conv: QTensor,
    conv: QTensor,
}

/// The tensors of a latent attention layer's sparse indexer.
struct RawSparseIndexer {
    wq_b: QTensor,
    wk: QTensor,
    k_norm_w: QTensor,
    k_norm_b: QTensor,
    proj: QTensor,
    /// Scale and bias of the norm on the query's input, on an indexer that has one.
    q_norm: Option<(QTensor, QTensor)>,
    /// Slope and bias of the position scale of the query's heads, on an indexer that has one.
    q_scale: Option<(QTensor, QTensor)>,
}

/// How a latent attention layer's query is stored.
enum RawMlaQuery {
    Factored {
        q_a: QTensor,
        q_a_norm: QTensor,
        q_b: QTensor,
    },
    Direct(QTensor),
}

/// A block's mixer tensors, as read.
enum RawMixer {
    Attention,
    ShortConv {
        in_proj: QTensor,
        conv: QTensor,
    },
    DeltaNet {
        /// `attn_qkv | attn_gate | ssm_alpha | ssm_beta`, or `attn_qkv | attn_gate | ssm_ba`.
        proj: Vec<QTensor>,
        conv_w: QTensor,
        a: QTensor,
        dt_bias: QTensor,
        norm: QTensor,
    },
    Ssm {
        in_proj: QTensor,
        conv_w: QTensor,
        conv_b: Option<QTensor>,
        a: QTensor,
        d: QTensor,
        dt_bias: QTensor,
        norm: QTensor,
    },
    /// A Mamba-3 MIMO mixer's tensors on the host, each under the name its loader reads.
    Mamba3 {
        tensors: Vec<(&'static str, QTensor)>,
        settings: super::mamba3::Mamba3Settings,
    },
    /// A differential attention's tensors on the host, each under the name its loader reads.
    DiffAttention {
        tensors: Vec<(&'static str, QTensor)>,
        settings: super::diff_tpa::DiffTpaSettings,
        gate: super::diff_tpa::GateSettings,
    },
    /// A Dragon block's tensors on the host, each under the name its loader reads.
    Dragon {
        tensors: Vec<(&'static str, QTensor)>,
        settings: super::dragon::DragonSettings,
    },
    Mla {
        query: RawMlaQuery,
        /// The projection to the latent row and its norm; `None` on a layer that reads
        /// another's latent rows.
        kv_a: Option<(QTensor, QTensor)>,
        kv_b: RawKvB,
        /// Slope and bias of the position scale of the query's heads, on a layer that has one.
        q_scale: Option<(QTensor, QTensor)>,
        /// The indexer, on a layer that runs one.
        indexer: Option<RawSparseIndexer>,
    },
    Absent,
}

/// How a host mixer holds one of its tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Held {
    /// In the format the file stores it: a projection read through the quantised products.
    AsStored,
    /// In F32: a vector the mixer applies element by element.
    F32,
}

/// The tensors of a Mamba-3 MIMO block: the stem the file stores, the name the mixer's loader
/// reads, and how the mixer holds it.
const MAMBA3_TENSORS: [(&str, &str, Held); 11] = [
    ("ssm_in.weight", "in_proj.weight", Held::AsStored),
    ("ssm_in_dyn.weight", "in_proj_dyn.weight", Held::AsStored),
    ("ssm_b_bias", "B_bias", Held::F32),
    ("ssm_c_bias", "C_bias", Held::F32),
    ("ssm_b_norm.weight", "B_norm.norm.weight", Held::F32),
    ("ssm_c_norm.weight", "C_norm.norm.weight", Held::F32),
    ("ssm_dt_bias", "dt_bias", Held::F32),
    ("ssm_d", "D", Held::F32),
    ("ssm_mimo_x", "in_proj_mimo_x", Held::F32),
    ("ssm_mimo_z", "in_proj_mimo_z", Held::F32),
    ("ssm_mimo_o", "out_proj_mimo", Held::F32),
];

/// The tensors of a differential attention block: the stem the file stores, the name the
/// mixer's loader reads, and how the mixer holds it.
///
/// The token shift, the query and key norms, the position scale and the output gate are read
/// when the block holds them.
const DIFF_ATTENTION_TENSORS: [(&str, &str, Held); 12] = [
    ("attn_q.weight", "mixer.c_q.weight", Held::AsStored),
    ("attn_wa_k.weight", "mixer.W_A_k.weight", Held::AsStored),
    ("attn_wa_v.weight", "mixer.W_A_v.weight", Held::AsStored),
    ("attn_wb_k.weight", "mixer.W_B_k.weight", Held::AsStored),
    ("attn_wb_v.weight", "mixer.W_B_v.weight", Held::AsStored),
    (
        "attn_lambda.weight",
        "mixer.lambda_proj.weight",
        Held::AsStored,
    ),
    (
        "attn_shift_k.weight",
        "mixer.shift_proj_k.weight",
        Held::AsStored,
    ),
    (
        "attn_shift_v.weight",
        "mixer.shift_proj_v.weight",
        Held::AsStored,
    ),
    ("attn_q_norm.weight", "mixer.q_norm.norm.weight", Held::F32),
    ("attn_k_norm.weight", "mixer.k_norm.norm.weight", Held::F32),
    ("attn_softmax_scaler", "mixer.softmax_scaler", Held::F32),
    ("attn_gate.weight", "gate_proj.weight", Held::AsStored),
];

/// The tensors of a Dragon block: the stem the loader lists, the name the mixer's loader reads,
/// and how the mixer holds it.
///
/// The key norm is absent from a block that reads the keys of the block before.
/// The differential weights and the position scale are held by a differential block only.
const DRAGON_TENSORS: [(&str, &str, Held); 16] = [
    (
        "attn_linear_qkv.weight",
        "attn.linear_qkv.weight",
        Held::AsStored,
    ),
    ("attn_query_norm.weight", "attn.q_norm.weight", Held::F32),
    ("attn_key_norm.weight", "attn.k_norm.weight", Held::F32),
    ("attn_lambda_q1", "attn.lambda_q1", Held::F32),
    ("attn_lambda_k1", "attn.lambda_k1", Held::F32),
    ("attn_lambda_q2", "attn.lambda_q2", Held::F32),
    ("attn_lambda_k2", "attn.lambda_k2", Held::F32),
    ("attn_softmax_scaler", "attn.softmax_scaler", Held::F32),
    (
        "attn_group_norm.weight",
        "attn_group_norm.weight",
        Held::F32,
    ),
    (
        "lin_attn_in_gate.weight",
        "lin_attn.in_gate_proj.weight",
        Held::AsStored,
    ),
    (
        "lin_attn_q_conv.weight",
        "lin_attn.q_conv1d.weight",
        Held::F32,
    ),
    (
        "lin_attn_k_conv.weight",
        "lin_attn.k_conv1d.weight",
        Held::F32,
    ),
    (
        "lin_attn_v_conv.weight",
        "lin_attn.v_conv1d.weight",
        Held::F32,
    ),
    ("lin_attn_a_log", "lin_attn.A_log", Held::F32),
    ("lin_attn_dt_bias", "lin_attn.dt_bias", Held::F32),
    (
        "lin_attn_group_norm.weight",
        "lin_attn_group_norm.weight",
        Held::F32,
    ),
];

/// The settings of the Dragon block `il` of `config`'s file, read from its header.
fn dragon_settings(
    content: &gguf_file::Content,
    config: &GenericTransformerConfig,
    il: usize,
) -> super::dragon::DragonSettings {
    let arch = config.arch.as_str();
    let window = |key: &str| meta_u32(content, arch, key).map(|w| w as usize);
    let cap = |key: &str| meta_f32(content, arch, key).filter(|c| *c > 0.0);
    super::dragon::DragonSettings {
        layer: il,
        heads: config.n_head,
        kv_heads: config.n_kv_head,
        head_dim: config.head_dim,
        eps: config.rms_norm_eps as f32,
        rope_theta: config.rope_freq_base,
        window: window("attention.local_window"),
        differential_window: window("attention.differential_window"),
        local_softcap: cap("attention.local_softcap"),
        differential_softcap: cap("attention.differential_softcap"),
    }
}

/// The table of the host mixer `kind`, `None` for a mixer the host does not hold this way.
fn host_mixer_table(
    kind: super::mixer::MixerKind,
) -> Option<&'static [(&'static str, &'static str, Held)]> {
    match kind {
        super::mixer::MixerKind::Mamba3 => Some(&MAMBA3_TENSORS),
        super::mixer::MixerKind::DiffAttention => Some(&DIFF_ATTENTION_TENSORS),
        super::mixer::MixerKind::Dragon => Some(&DRAGON_TENSORS),
        _ => None,
    }
}

/// What the host mixer of a block holds of its tensors: `(held, stored)` bytes, the bytes the
/// mixer holds them in and the bytes the file stores them in.
/// `(0, 0)` for a block of another mixer.
pub(crate) fn host_mixer_tensor_bytes(content: &gguf_file::Content, il: usize) -> (u64, u64) {
    let Some(table) = host_mixer_table(super::mixer::layer_mixer_kind(content, il)) else {
        return (0, 0);
    };
    table
        .iter()
        .filter_map(|(stem, _, held)| {
            let info = content.tensor_infos.get(&format!("blk.{il}.{stem}"))?;
            let stored = info.size_in_bytes() as u64;
            let kept = match held {
                Held::AsStored => stored,
                Held::F32 => (info.shape.elem_count() * std::mem::size_of::<f32>()) as u64,
            };
            Some((kept, stored))
        })
        .fold((0, 0), |(h, s), (kh, ks)| (h + kh, s + ks))
}

/// What the host mixers of the blocks of a file hold beyond their tensors' bytes in the file,
/// read from its header.
///
/// A mixer holds an F32 copy of each vector the file stores in a narrower format.
/// A Mamba-3 mixer holds its state, of the same size whatever the tokens read.
/// A differential attention holds its cache of key and value rows, which grows with the tokens
/// up to its window.
pub struct HostMixerBytes {
    /// The F32 copies beyond the stored bytes, and the Mamba-3 and delta rule states.
    fixed: u64,
    /// Each differential attention's settings, and whether it shifts its keys and values.
    caches: Vec<(super::diff_tpa::DiffTpaSettings, bool)>,
    /// Each Dragon block's settings, its attention, and the rows of its delta rule's input.
    dragon: Vec<(
        super::dragon::DragonSettings,
        super::dragon::DragonAttention,
        usize,
    )>,
}

impl HostMixerBytes {
    /// The host mixers of the blocks `layers` of `content`.
    pub fn read(content: &gguf_file::Content, layers: std::ops::Range<usize>) -> Result<Self> {
        use super::mixer::MixerKind;
        let mut fixed = 0u64;
        let mut caches = Vec::new();
        let mut dragon = Vec::new();
        let mut config: Option<GenericTransformerConfig> = None;
        let arch_of = |content: &gguf_file::Content| {
            content
                .metadata
                .get("general.architecture")
                .and_then(|v| v.to_string().ok())
                .cloned()
                .ok_or_else(|| crate::tensor::Error::msg("no general.architecture"))
        };
        for il in layers {
            let (held, stored) = host_mixer_tensor_bytes(content, il);
            fixed += held.saturating_sub(stored);
            let prefix = format!("blk.{il}");
            let shape = |stem: &str| -> Result<(usize, usize, usize)> {
                content
                    .tensor_infos
                    .get(&format!("{prefix}.{stem}"))
                    .ok_or_else(|| {
                        crate::tensor::Error::msg(format!("missing tensor: {prefix}.{stem}"))
                    })?
                    .shape
                    .dims3()
            };
            match super::mixer::layer_mixer_kind(content, il) {
                MixerKind::Mamba3 => {
                    fixed += super::mamba3::Mamba3State::bytes_of(
                        shape("ssm_mimo_x")?,
                        shape("ssm_b_bias")?,
                    );
                }
                MixerKind::Dragon => {
                    if config.is_none() {
                        let arch = arch_of(content)?;
                        config = Some(GenericTransformerConfig::from_gguf(content, &arch)?);
                    }
                    let Some(config) = config.as_ref() else {
                        continue;
                    };
                    let dims = |stem: &str| -> Result<Vec<usize>> {
                        Ok(content
                            .tensor_infos
                            .get(&format!("{prefix}.{stem}"))
                            .ok_or_else(|| {
                                crate::tensor::Error::msg(format!(
                                    "missing tensor: {prefix}.{stem}"
                                ))
                            })?
                            .shape
                            .dims()
                            .to_vec())
                    };
                    let settings = dragon_settings(content, config, il);
                    let q = dims("lin_attn_q_conv.weight")?;
                    let v = dims("lin_attn_v_conv.weight")?;
                    let kernel = *q.last().unwrap_or(&1);
                    let heads = settings.heads.max(1);
                    fixed += super::dragon::Dragon::state_bytes_of(
                        2 * q[0] + v[0],
                        kernel,
                        heads,
                        q[0] / heads,
                        v[0] / heads,
                    );
                    let kind = if content
                        .tensor_infos
                        .contains_key(&format!("{prefix}.attn_lambda_q1"))
                    {
                        super::dragon::DragonAttention::Differential
                    } else if dims("attn_linear_qkv.weight")?[0]
                        == settings.heads * settings.head_dim
                    {
                        super::dragon::DragonAttention::Shared
                    } else {
                        super::dragon::DragonAttention::Local
                    };
                    let delta_rows = dims("lin_attn_in_gate.weight")?[0];
                    dragon.push((settings, kind, delta_rows));
                }
                MixerKind::DiffAttention => {
                    if config.is_none() {
                        let arch = arch_of(content)?;
                        config = Some(GenericTransformerConfig::from_gguf(content, &arch)?);
                    }
                    let Some(config) = config.as_ref() else {
                        continue;
                    };
                    let (settings, _) = diff_attention_settings(content, config, &prefix)?;
                    let shift = content
                        .tensor_infos
                        .contains_key(&format!("{prefix}.attn_shift_k.weight"));
                    caches.push((settings, shift));
                }
                _ => {}
            }
        }
        Ok(Self {
            fixed,
            caches,
            dragon,
        })
    }

    /// The bytes at a sequence of `tokens` positions.
    pub fn at(&self, tokens: usize) -> u64 {
        self.fixed
            + self
                .caches
                .iter()
                .map(|(s, shift)| super::diff_tpa::DiffKv::bytes_at(s, *shift, tokens))
                .sum::<u64>()
            + self
                .dragon
                .iter()
                .map(|(s, kind, _)| super::dragon::Dragon::cache_bytes_at(s, *kind, tokens))
                .sum::<u64>()
    }

    /// The most bytes a forward of `rows` rows takes in a host mixer beyond what [`Self::at`]
    /// counts, at a sequence of `tokens` positions.
    /// The layers run one after the other: the largest layer's counts.
    pub fn forward_at(&self, tokens: usize, rows: usize) -> u64 {
        let tile = super::diff_tpa::query_tile_rows();
        let diff = self
            .caches
            .iter()
            .map(|(s, _)| super::diff_tpa::DiffKv::forward_bytes_at(s, tokens, rows, tile));
        let dragon = self.dragon.iter().map(|(s, kind, delta_rows)| {
            super::dragon::Dragon::forward_bytes_at(s, *kind, *delta_rows, tokens, rows)
        });
        diff.chain(dragon).max().unwrap_or(0)
    }
}

/// The geodesic turns of a block: the mixer's scale and bias, then the feed-forward's.
const GEODESIC_TENSORS: [&str; 4] = [
    "geo_mixer_scale",
    "geo_mixer_bias",
    "geo_mlp_scale",
    "geo_mlp_bias",
];

/// The tensors of a host mixer as the file stores them, by the name its loader reads.
/// The mixer decides which it holds as stored and which it reads as F32 vectors.
fn host_mixer_tensors(
    tensors: Vec<(&'static str, QTensor)>,
) -> HashMap<&'static str, super::diff_tpa::Weight> {
    tensors
        .into_iter()
        .map(|(name, qt)| (name, std::sync::Arc::new(qt)))
        .collect()
}

/// Whether the norm gains the file of `arch` stores are offsets from 1.
fn gains_are_offsets(content: &gguf_file::Content, arch: &str) -> bool {
    let zero_centred = content
        .metadata
        .get(&format!("{arch}.zero_centered_gamma"))
        .and_then(|v| v.to_bool().ok())
        .unwrap_or(false);
    zero_centred && !crate::inference::model_facts::facts_or_default(arch).norm_gains_folded
}

/// The settings of a differential attention block of `config`'s file: its heads and widths from
/// the header and the tensors, its scales from the header and the architecture's facts.
fn diff_attention_settings(
    content: &gguf_file::Content,
    config: &GenericTransformerConfig,
    prefix: &str,
) -> Result<(
    super::diff_tpa::DiffTpaSettings,
    super::diff_tpa::GateSettings,
)> {
    let arch = config.arch.as_str();
    let facts = crate::inference::model_facts::facts_or_default(arch);
    // The noise heads are the key and value heads: 1 per group of signal heads.
    let noise = config.n_kv_head;
    let signal = meta_u32(content, arch, "num_signal_heads")
        .map_or(config.n_head.saturating_sub(noise), |n| n as usize);
    // Each key head is its head factor over the rank: the factor's rows are the key heads
    // times the rank.
    let factor_rows = content
        .tensor_infos
        .get(&format!("{prefix}.attn_wa_k.weight"))
        .and_then(|t| t.shape.dims().first().copied())
        .ok_or_else(|| {
            crate::tensor::Error::msg(format!("missing tensor: {prefix}.attn_wa_k.weight"))
        })?;
    let rotary = match facts.rope {
        crate::inference::model_facts::RopePairing::Unused => None,
        _ => Some(super::diff_tpa::Rotary::Full {
            theta: config.rope_freq_base,
        }),
    };
    let settings = super::diff_tpa::DiffTpaSettings {
        heads: config.n_head,
        signal_heads: signal,
        head_dim: config.head_dim,
        rank: factor_rows / noise.max(1),
        norm_eps: config.rms_norm_eps as f32,
        zero_centered_gamma: gains_are_offsets(content, arch),
        rotary,
        window: config.sliding_window,
        softcap: config.attn_logit_softcapping.map(|c| c as f32),
        completed_p: facts.attention_scale_over_width,
        // No converter writes the flag of the attention that drops each head's own value.
        exclusive: false,
    };
    let gate = super::diff_tpa::GateSettings {
        // No converter writes the gate's activation: the reference's default is SiLU.
        act: super::diff_tpa::GateAct::Silu,
        bias: meta_f32(content, arch, "gate_bias").unwrap_or(0.0),
    };
    Ok((settings, gate))
}

/// The projection of a latent attention layer from its latent to its keys and values.
enum RawKvB {
    /// 1 matrix: per head, the key rows, then the value rows.
    Joined(QTensor),
    /// The key half, transposed per head, and the value half, as 2 tensors.
    Split { k_b: QTensor, v_b: QTensor },
}

/// Where a model's tensors are read from: one mapped file, or the parts of a split set.
///
/// A loader asks by name. A whole file answers from its own directory; a split set answers from
/// the part that holds the tensor, since each part's offsets are relative to its own mapping.
/// Either way the read is a zero-copy view of the mapping - the engine's path pins it - which is
/// what keeps a large model's load off the host heap.
struct TensorSource<'a> {
    parts: Vec<TensorPart<'a>>,
    /// Which part holds a tensor. Empty for one file: every tensor is in it.
    owner: HashMap<String, usize>,
    /// The Q and K rows are in the order the checkpoint's framework wrote them, not the
    /// order a GGUF converter leaves them in.
    hf_rows: bool,
    /// The checkpoint's rows are already in the adjacent-pair order of a GGUF file.
    adjacent_rope: bool,
    /// A card holds the stored 16-bit float weights at F32, as the host does.
    wide_floats: bool,
    /// The split set, which says which tensors are stored one less than they are read.
    split: Option<&'a crate::tensor::quantized::gguf_source::SplitGguf>,
    /// The checkpoint that makes some of the tensors from stored ones.
    dense: Option<&'a super::dense::DenseCheckpoint>,
    /// What the load has read, reported to the reporter published when this was built.
    count: LoadCount,
}

/// The bytes a load has read of the bytes its files list, counted per tensor.
///
/// The reporter is held here, not looked up per read: a pool thread cannot see the
/// thread-scoped one.
/// A tensor read twice (a tied head) counts once.
/// Without a published reporter nothing is counted.
struct LoadCount {
    report: Option<crate::inference::serve::progress::SharedProgressFn>,
    total: usize,
    done: std::sync::atomic::AtomicUsize,
    seen: std::sync::Mutex<std::collections::HashSet<String>>,
}

impl LoadCount {
    /// Counts nothing.
    fn none() -> Self {
        Self {
            report: None,
            total: 0,
            done: std::sync::atomic::AtomicUsize::new(0),
            seen: std::sync::Mutex::new(std::collections::HashSet::new()),
        }
    }

    /// Counts against the sum of the sizes the headers of `parts` list.
    fn of(parts: &[TensorPart<'_>]) -> Self {
        let Some(report) = crate::inference::serve::progress::scoped::current() else {
            return Self::none();
        };
        let total = parts
            .iter()
            .flat_map(|p| p.content.tensor_infos.values())
            .map(|i| i.size_in_bytes())
            .sum();
        Self {
            report: Some(report),
            total,
            ..Self::none()
        }
    }

    /// `info`, the tensor `name`, has been read.
    fn read(&self, name: &str, info: &gguf_file::TensorInfo) {
        let Some(report) = &self.report else { return };
        let first = self
            .seen
            .lock()
            .map(|mut seen| seen.insert(name.to_string()))
            .unwrap_or(false);
        if first {
            let size = info.size_in_bytes();
            let done = self
                .done
                .fetch_add(size, std::sync::atomic::Ordering::Relaxed)
                + size;
            report(
                crate::inference::serve::progress::phase::LOAD_MODEL,
                done.min(self.total),
                self.total,
            );
        }
    }

    /// The load is over: what the model never reads is not left pending.
    fn finish(&self) {
        if let Some(report) = &self.report {
            report(
                crate::inference::serve::progress::phase::LOAD_MODEL,
                self.total,
                self.total,
            );
        }
    }
}

struct TensorPart<'a> {
    content: &'a gguf_file::Content,
    bytes: &'a [u8],
    /// The mapping a view pins, when there is one; `None` copies (dev bins, tests).
    owner: Option<std::sync::Arc<dyn std::any::Any + Send + Sync>>,
}

/// The tensor `info` lists in `part`, quantised to `to` on the host and placed on `device`: its
/// rows are taken from `stored_rows` rows of each leading index of the stored tensor, from the
/// row its offset starts at. Each run of rows is quantised on its own worker.
fn quantised_as_read(
    part: &TensorPart<'_>,
    info: &gguf_file::TensorInfo,
    stored_rows: usize,
    to: crate::tensor::quantized::GgmlDType,
    device: &Device,
) -> crate::tensor::Result<QTensor> {
    use rayon::prelude::*;
    let dims = info.shape.dims().to_vec();
    let cols = dims.last().copied().unwrap_or(1);
    let rows = dims.len().checked_sub(2).map_or(1, |i| dims[i]);
    let leading = info.elem_count() / (rows * cols).max(1);
    let from = info.ggml_dtype;
    let row_bytes = cols / from.block_size() * from.type_size();
    let base = part.content.tensor_data_offset as usize + info.offset as usize;
    // Runs of rows inside one leading index, several for each worker.
    let per_run = (leading * rows)
        .div_ceil(rayon::current_num_threads().max(1) * 4)
        .clamp(1, rows);
    let runs: Vec<(usize, usize)> = (0..leading)
        .flat_map(|l| {
            (0..rows).step_by(per_run).map(move |r| {
                (
                    base + (l * stored_rows + r) * row_bytes,
                    per_run.min(rows - r),
                )
            })
        })
        .collect();
    let quantised = runs
        .par_iter()
        .map(|&(at, n)| {
            let stored = part.bytes.get(at..at + n * row_bytes).ok_or_else(|| {
                crate::tensor::Error::msg(format!("rows past the end of the mapping at {at}"))
            })?;
            let mut values = vec![0f32; n * cols];
            // CONVERSION: a tensor held in another format than stored, quantised as it is read.
            crate::tensor::quant_cpu::to_float_bytes(from, stored, &mut values)
                .and_then(|()| crate::tensor::quant_cpu::from_float_bytes(to, &values))
                .map_err(|e| crate::tensor::Error::msg(e.to_string()))
        })
        .collect::<crate::tensor::Result<Vec<Vec<u8>>>>()?
        .concat();
    crate::tensor::conversion::record_kept(
        "held",
        from.gguf_name(),
        to.gguf_name(),
        (info.elem_count() / from.block_size() * from.type_size()) as u64,
        quantised.len() as u64,
        "a tensor listed held in another format than stored",
    );
    QTensor::from_ggml_bytes(to, &quantised, dims, device)
}

impl<'a> TensorSource<'a> {
    /// One mapped file: every tensor is in it.
    fn one(content: &'a gguf_file::Content, bytes: &'a [u8]) -> Self {
        let parts = vec![TensorPart {
            content,
            bytes,
            owner: content.mmap_owner.clone(),
        }];
        Self {
            hf_rows: false,
            adjacent_rope: false,
            wide_floats: false,
            split: None,
            dense: None,
            owner: HashMap::new(),
            count: LoadCount::of(&parts),
            parts,
        }
    }

    /// The parts of a split set, in order: metadata from the first, tensor bytes from whichever
    /// part carries them.
    fn of_split(split: &'a crate::tensor::quantized::gguf_source::SplitGguf) -> Self {
        let mut owner = HashMap::new();
        let mut parts = Vec::new();
        for part in split.parts() {
            let index = parts.len();
            for name in part.content.tensor_infos.keys() {
                owner.insert(name.clone(), index);
            }
            let mapped: std::sync::Arc<dyn std::any::Any + Send + Sync> = part.mmap.clone();
            parts.push(TensorPart {
                content: &part.content,
                bytes: &part.mmap[..],
                owner: Some(mapped),
            });
        }
        Self {
            count: LoadCount::of(&parts),
            parts,
            owner,
            hf_rows: false,
            adjacent_rope: false,
            wide_floats: false,
            split: Some(split),
            dense: None,
        }
    }

    /// A dense checkpoint's shards, then the tensors computed for it.
    fn of_dense(ck: &'a super::dense::DenseCheckpoint) -> Self {
        let mut owner = HashMap::new();
        let mut parts = Vec::new();
        for part in &ck.parts {
            let index = parts.len();
            for name in part.content.tensor_infos.keys() {
                owner.insert(name.clone(), index);
            }
            let mapped: std::sync::Arc<dyn std::any::Any + Send + Sync> = part.mmap.clone();
            parts.push(TensorPart {
                content: &part.content,
                bytes: &part.mmap[..],
                owner: Some(mapped),
            });
        }
        let index = parts.len();
        for name in ck.computed.0.tensor_infos.keys() {
            owner.insert(name.clone(), index);
        }
        parts.push(TensorPart {
            content: &ck.computed.0,
            bytes: &ck.computed.1[..],
            owner: None,
        });
        Self {
            count: LoadCount::of(&parts),
            parts,
            owner,
            hf_rows: true,
            adjacent_rope: ck.adjacent_rope,
            wide_floats: ck.wide_floats,
            split: None,
            dense: Some(ck),
        }
    }

    /// The part a tensor's bytes are in.
    fn part_of(&self, name: &str) -> Option<&TensorPart<'a>> {
        match self.owner.get(name) {
            Some(&i) => self.parts.get(i),
            None => self.parts.first(),
        }
    }

    /// The header entry of `name`, `None` when no part lists it.
    fn info(&self, name: &str) -> Option<&gguf_file::TensorInfo> {
        self.part_of(name)?.content.tensor_infos.get(name)
    }

    /// The mapping that holds the bytes of `name`, and their offset and length in it.
    ///
    /// `None` when no part lists `name` or its part is not a mapped file.
    fn mapped_range(&self, name: &str) -> Option<(std::sync::Arc<memmap2::Mmap>, usize, usize)> {
        let part = self.part_of(name)?;
        let info = part.content.tensor_infos.get(name)?;
        let map = part.owner.clone()?.downcast::<memmap2::Mmap>().ok()?;
        let start = part.content.tensor_data_offset as usize + info.offset as usize;
        Some((map, start, info.size_in_bytes()))
    }

    /// The first part's header and bytes: what a reader of its own - a family's vision tower -
    /// takes, since it reads by a cursor over one mapping.
    fn first(&self) -> (&'a gguf_file::Content, &'a [u8]) {
        match self.parts.first() {
            Some(p) => (p.content, p.bytes),
            None => unreachable!("a source is built with at least one part"),
        }
    }

    /// The fp8 weights `name` is made of, read in place from the checkpoint's mapping: one for
    /// a matrix, one per expert for a stack. `None` for a tensor not stored as fp8 tiles.
    fn fp8_in_place(
        &self,
        name: &str,
    ) -> crate::tensor::Result<Option<Vec<crate::tensor::blockscaled::fp8::Fp8Weight>>> {
        let Some(weights) = self
            .dense
            .map(|ck| ck.fp8_in_place(name))
            .transpose()?
            .flatten()
        else {
            return Ok(None);
        };
        if let Some(info) = self.info(name) {
            self.count.read(name, info);
        }
        Ok(Some(weights))
    }

    /// `name` on `device`, `None` when no part carries it. A tensor a header lists is counted
    /// once read.
    fn read_opt(&self, name: &str, device: &Device) -> crate::tensor::Result<Option<QTensor>> {
        let read = self.read_unreported(name, device)?;
        if read.is_some() {
            if let Some(info) = self
                .part_of(name)
                .and_then(|p| p.content.tensor_infos.get(name))
            {
                self.count.read(name, info);
            }
        }
        Ok(read)
    }

    /// [`Self::read_opt`] without the count.
    fn read_unreported(
        &self,
        name: &str,
        device: &Device,
    ) -> crate::tensor::Result<Option<QTensor>> {
        // A tensor made of stored ones is built here, one at a time, and read as a stored one.
        if let Some((dtype, dims, bytes)) = self
            .dense
            .map(|ck| ck.assemble(name))
            .transpose()?
            .flatten()
        {
            let content = gguf_file::Content {
                magic: gguf_file::VersionedMagic::GgufV3,
                metadata: HashMap::new(),
                tensor_infos: HashMap::new(),
                tensor_data_offset: 0,
                mmap_owner: None,
            };
            let part = TensorPart {
                content: &content,
                bytes: &bytes,
                owner: None,
            };
            let info = gguf_file::TensorInfo {
                ggml_dtype: dtype,
                shape: crate::tensor::Shape::from(dims),
                offset: 0,
            };
            return self.read_stored(&part, &info, name, device).map(Some);
        }
        let Some(part) = self.part_of(name) else {
            return Ok(None);
        };
        let Some(info) = part.content.tensor_infos.get(name) else {
            return Ok(None);
        };
        if let Some((to, stored_rows)) = self.split.and_then(|s| s.held(name)) {
            let held = quantised_as_read(part, info, stored_rows, to, device)?;
            let scale = self.out_scale_of(name, info.ggml_dtype, held.shape().dims())?;
            return scaled_onto(held, scale, to, device).map(Some);
        }
        if self.split.is_some_and(|s| s.stored_one_less(name)) {
            // CONVERSION: a norm stored as the checkpoint keeps it is read as the model's own
            // file holds it, one more, in F32.
            let stored = info.read_slice_owned(
                part.bytes,
                part.content.tensor_data_offset,
                &Device::Cpu,
                part.owner.as_ref(),
            )?;
            // MEMORY: bounded by 1 norm vector.
            // CONVERSION: widened to F32 on the host, one added (declared above).
            let read = (stored.dequantize(&Device::Cpu)?.to_dtype(DType::F32)? + 1.0)?;
            // CONVERSION: held F32 on the reader's device (declared above).
            return Ok(Some(QTensor::quantize_onto(
                &read,
                crate::tensor::quantized::GgmlDType::F32,
                device,
            )?));
        }
        self.read_stored(part, info, name, device).map(Some)
    }

    /// The tensor `info` lists in `part`, on `device`, in the width the kernels read.
    fn read_stored(
        &self,
        part: &TensorPart<'_>,
        info: &gguf_file::TensorInfo,
        name: &str,
        device: &Device,
    ) -> crate::tensor::Result<QTensor> {
        if self.hf_rows
            && info.shape.dims().len() == 1
            && info.ggml_dtype != crate::tensor::quantized::GgmlDType::F32
        {
            // CONVERSION: a norm scale or a bias is a small vector held F32, whatever the
            // checkpoint stores; the F16 and BF16 decodes of the host come back in their own
            // width, which the norms do not read.
            let stored = info.read_slice_owned(
                part.bytes,
                part.content.tensor_data_offset,
                &Device::Cpu,
                part.owner.as_ref(),
            )?;
            // MEMORY: bounded by 1 norm scale or bias vector.
            // CONVERSION: widened to F32 on the host first (declared below).
            let wide = stored.dequantize(&Device::Cpu)?.to_dtype(DType::F32)?;
            let n = wide.elem_count() as u64;
            crate::tensor::conversion::record_kept(
                "norm",
                info.ggml_dtype.gguf_name(),
                "f32",
                n * info.ggml_dtype.type_size() as u64 / info.ggml_dtype.block_size() as u64,
                n * 4,
                "a norm scale or bias is a small vector held F32",
            );
            // CONVERSION: held F32, declared above.
            return QTensor::quantize_onto(&wide, crate::tensor::quantized::GgmlDType::F32, device);
        }
        // A 16-bit float weight is held as stored, as a GGUF file's is: the host and every card
        // family read F16 and BF16.
        // A class that reads its float weights wide holds them F32 instead.
        let host_f16 =
            device.is_cpu() && info.ggml_dtype == crate::tensor::quantized::GgmlDType::F16;
        if self.hf_rows
            && self.wide_floats
            && (info.ggml_dtype == crate::tensor::quantized::GgmlDType::BF16 || host_f16)
        {
            let stored = info.read_slice_owned(
                part.bytes,
                part.content.tensor_data_offset,
                &Device::Cpu,
                part.owner.as_ref(),
            )?;
            // MEMORY: bounded by 1 weight of 1 layer, planned at F32 for this class.
            // CONVERSION: widened to F32 on the host first (declared below).
            let wide = stored.dequantize(&Device::Cpu)?.to_dtype(DType::F32)?;
            let n = wide.elem_count() as u64;
            crate::tensor::conversion::record_kept(
                "weight",
                info.ggml_dtype.gguf_name(),
                "f32",
                n * 2,
                n * 4,
                "the class reads its float weights at F32",
            );
            // CONVERSION: held F32, declared above.
            return QTensor::quantize_onto(&wide, crate::tensor::quantized::GgmlDType::F32, device);
        }
        let qt = info.read_slice_owned(
            part.bytes,
            part.content.tensor_data_offset,
            device,
            part.owner.as_ref(),
        )?;
        let scale = self.out_scale_of(name, info.ggml_dtype, info.shape.dims())?;
        if device.runs_as_card() && card_requantises(qt.dtype(), name.contains("_exps")) {
            // CONVERSION: no card kernel reads the format: dequantised, then held Q8_0.
            return scaled_onto(qt, scale, crate::tensor::quantized::GgmlDType::Q8_0, device);
        }
        qt.with_out_scale(scale)
    }

    /// The output scales of the weight `name` stored in `dtype`, of `dims`; `None` for none.
    ///
    /// An NVFP4 weight `<stem>.weight` reads them from the F32 tensor `<stem>.scale`.
    /// Its products are the products through its blocks times those scales.
    /// A weight in another format reads none: a family that scales one applies its own.
    fn out_scale_of(
        &self,
        name: &str,
        dtype: crate::tensor::quantized::GgmlDType,
        dims: &[usize],
    ) -> crate::tensor::Result<Option<crate::tensor::quantized::OutScale>> {
        if dtype != crate::tensor::quantized::GgmlDType::NvFp4 {
            return Ok(None);
        }
        let Some(stem) = name.strip_suffix(".weight") else {
            return Ok(None);
        };
        let scale_name = format!("{stem}.scale");
        let Some(part) = self.part_of(&scale_name) else {
            return Ok(None);
        };
        let Some(info) = part.content.tensor_infos.get(&scale_name) else {
            return Ok(None);
        };
        let stored = info.read_slice_owned(
            part.bytes,
            part.content.tensor_data_offset,
            &Device::Cpu,
            None,
        )?;
        // MEMORY: bounded by 1 vector of output scales.
        // CONVERSION: the scales are a small vector, read once as F32 values.
        let values = stored
            .dequantize(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        self.count.read(&scale_name, info);
        crate::tensor::quantized::OutScale::new(values, dims).map(Some)
    }

    /// `name` on `device`; a name no part carries is an error that says so.
    fn read(&self, name: &str, device: &Device) -> crate::tensor::Result<QTensor> {
        self.read_opt(name, device)?
            .ok_or_else(|| crate::tensor::Error::msg(format!("missing tensor: {name}")))
    }

    /// What layer `layer` holds in host memory of its own once loaded on the host, and what it
    /// reads from the mapping: a tensor the engine views in place is the page cache's, one it
    /// has no view for is copied into the process. `(owned, mapped)` in bytes.
    fn host_layer_bytes(&self, layer: usize) -> (u64, u64) {
        self.host_layer_bytes_held(layer, None)
    }

    /// [`Self::host_layer_bytes`] with each float matrix the process owns weighed in `held`, the
    /// format the layer holds its float projections in, when it is given.
    ///
    /// The tensors made of stored ones are listed in a part that maps nothing: they are owned.
    /// A tensor stored as fp8 tiles is weighed as the shards store it, in the mapping.
    fn host_layer_bytes_held(
        &self,
        layer: usize,
        held: Option<crate::tensor::quantized::GgmlDType>,
    ) -> (u64, u64) {
        let prefix = format!("blk.{layer}.");
        let mut owned = 0u64;
        let mut mapped = 0u64;
        for part in &self.parts {
            let viewed = part.owner.is_some();
            for (name, info) in part.content.tensor_infos.iter() {
                if !name.starts_with(&prefix) {
                    continue;
                }
                // An fp8 tensor is counted below, once, from the bytes the shards store.
                if self
                    .dense
                    .is_some_and(|ck| ck.fp8_stored_bytes(name).is_some())
                {
                    continue;
                }
                let bytes = info.size_in_bytes() as u64;
                if viewed && crate::tensor::quant_view::native_view_supported(info.ggml_dtype) {
                    mapped += bytes;
                    continue;
                }
                owned += match held {
                    Some(f) if is_float_format(info.ggml_dtype) && info.shape.dims().len() == 2 => {
                        info.shape.elem_count() as u64 * f.type_size() as u64
                            / f.block_size() as u64
                    }
                    _ => bytes,
                };
            }
        }
        // The fp8 tiles the host reads in place stay in the mapping.
        if let Some(ck) = self.dense {
            mapped += ck.fp8_stored_bytes_under(&prefix);
        }
        (owned, mapped)
    }

    /// Drop layer `layer`'s pages: its weights are on a card now. Per part, since a set's
    /// offsets are relative to the mapping they sit in.
    fn release_layer_pages(&self, layer: usize) {
        for part in &self.parts {
            if let Some(mmap) = part
                .owner
                .as_ref()
                .and_then(|o| o.downcast_ref::<memmap2::Mmap>())
            {
                part.content.release_layer_pages_in(mmap, layer);
            }
        }
    }
}

/// `qt` with the output scales `scale`, on `device`.
///
/// The host holds the scales beside the blocks.
/// A card holds the weight decoded, multiplied by the scales and held in `to`.
fn scaled_onto(
    qt: QTensor,
    scale: Option<crate::tensor::quantized::OutScale>,
    to: crate::tensor::quantized::GgmlDType,
    device: &Device,
) -> crate::tensor::Result<QTensor> {
    if !device.runs_as_card() {
        return qt.with_out_scale(scale);
    }
    if scale.is_none() && qt.dtype() == to {
        return Ok(qt);
    }
    // CONVERSION: decoded on the host, the output scales folded in, held in `to` on the card.
    let host = rebuilt_by_rows(&qt, scale.as_ref(), to)?;
    drop(qt);
    QTensor::from_native(std::sync::Arc::new(host), device)
}

/// The blocks of `qt` in `to` on the host, each row times its factor in `scale`.
///
/// A row is decoded to F32 and encoded in `to` by the worker that takes it.
/// The host holds the blocks of `to` and 1 row of F32 per worker, whatever the size of `qt`.
/// A stack of experts is rebuilt row by row like a matrix: no expert is decoded whole.
fn rebuilt_by_rows(
    qt: &QTensor,
    scale: Option<&crate::tensor::quantized::OutScale>,
    to: crate::tensor::quantized::GgmlDType,
) -> crate::tensor::Result<crate::tensor::quantized::QHostTensor> {
    use rayon::prelude::*;
    let dims = qt.shape().dims().to_vec();
    let from = qt.dtype();
    let last = dims.last().copied().unwrap_or(1).max(1);
    // A row that is not whole blocks of both formats is read as 1 row of all the values.
    let by_rows = last.is_multiple_of(from.block_size()) && last.is_multiple_of(to.block_size());
    let cols = match by_rows {
        true => last,
        false => qt.shape().elem_count().max(1),
    };
    // The rows of 1 expert of a stack, or of the whole matrix.
    let rows = match dims.len() {
        n if n >= 2 => dims[n - 2].max(1),
        _ => 1,
    };
    let stored = qt.data()?;
    let from_row = cols / from.block_size() * from.type_size();
    let to_row = cols / to.block_size() * to.type_size();
    crate::tensor::quantized::QHostTensor::filled(to, dims.clone(), |out| {
        out.par_chunks_mut(to_row)
            .zip(stored.par_chunks(from_row))
            .enumerate()
            .try_for_each(|(i, (dst, src))| {
                // MEMORY: bounded by 1 row of F32 on each worker.
                let mut values = vec![0f32; cols];
                crate::tensor::quant_cpu::to_float_bytes(from, src, &mut values)?;
                match (scale, by_rows) {
                    (Some(s), true) => {
                        let f = s.at(i / rows, i % rows);
                        values.iter_mut().for_each(|v| *v *= f);
                    }
                    (Some(s), false) => s.apply_decoded(&mut values, &dims),
                    (None, _) => {}
                }
                dst.copy_from_slice(&crate::tensor::quant_cpu::from_float_bytes(to, &values)?);
                Ok(())
            })
    })
}

/// Whether `dtype` is one of the formats read from a codebook or of the ternary formats, which
/// the card reads in the experts' kernels only.
fn codebook_format(dtype: crate::tensor::quantized::GgmlDType) -> bool {
    use crate::tensor::quantized::GgmlDType::*;
    matches!(
        dtype,
        Iq4Nl | Iq4Xs | Iq3Xxs | Iq3S | Iq2S | Q2_0 | Iq1S | Iq1M | Tq2_0
    )
}

/// Whether `dtype` is a format only the host reads: TQ1_0 and NVFP4.
fn host_only_format(dtype: crate::tensor::quantized::GgmlDType) -> bool {
    use crate::tensor::quantized::GgmlDType::*;
    matches!(dtype, Tq1_0 | NvFp4)
}

/// Whether a card holds a tensor stored in `dtype` requantised to Q8_0, the widest block format
/// the dense kernels read.
///
/// A format no card kernel reads is requantised, expert stacks included.
/// A format only the experts' kernels read is requantised for a weight that is not an expert
/// stack (`expert` false).
pub(super) fn card_requantises(dtype: crate::tensor::quantized::GgmlDType, expert: bool) -> bool {
    host_only_format(dtype) || (!expert && codebook_format(dtype))
}

/// `qt` requantised to Q8_0 on the device it sits on, for a card to read, when
/// [`card_requantises`] says so for a weight that is not an expert stack.
/// `None` when the card reads the stored format.
pub(super) fn card_requantised(qt: &QTensor) -> crate::tensor::Result<Option<QTensor>> {
    if !card_requantises(qt.dtype(), false) {
        return Ok(None);
    }
    // CONVERSION: no card kernel reads the format: dequantised, then held Q8_0.
    let host = rebuilt_by_rows(
        qt,
        qt.out_scale(),
        crate::tensor::quantized::GgmlDType::Q8_0,
    )?;
    QTensor::from_native(std::sync::Arc::new(host), qt.device()).map(Some)
}

/// `qt` in a format a card reads, on the device it sits on: [`card_requantised`], or `qt` as
/// stored.
fn card_readable(qt: QTensor) -> crate::tensor::Result<QTensor> {
    Ok(card_requantised(&qt)?.unwrap_or(qt))
}

/// A quantised weight built on `device` from its block bytes, `rows` x `cols`.
fn qtensor_from_bytes(
    bytes: &[u8],
    dtype: crate::tensor::quantized::GgmlDType,
    rows: usize,
    cols: usize,
    device: &Device,
) -> crate::tensor::Result<QTensor> {
    // CONVERSION: the q projection is split into its q and gate halves, each a weight of its own.
    // A card receives the bytes with no host copy.
    if let Some(t) = QTensor::rows_onto_card(&[bytes], dtype, rows, cols, device)? {
        return Ok(t);
    }
    // The host holds them once, in aligned storage.
    QTensor::from_ggml_bytes(dtype, bytes, vec![rows, cols], device)
}

/// The rows of `a` in `row_bytes`-sized rows.
fn row_bytes(qt: &QTensor) -> usize {
    let cols = qt.shape().dims()[1];
    cols / qt.dtype().block_size() * qt.dtype().type_size()
}

/// The query, key and value biases of a fused projection's bias, the query's `q_rows` long and
/// the key's and the value's the same, each held F32.
fn split_fused_bias(
    fused: &QTensor,
    q_rows: usize,
) -> crate::tensor::Result<(Option<QTensor>, Option<QTensor>, Option<QTensor>)> {
    // CONVERSION: a bias is a small vector, widened to F32 on the host to be split.
    // MEMORY: bounded by 1 bias vector.
    let all = fused.dequantize(&Device::Cpu)?.to_dtype(DType::F32)?;
    let total = all.elem_count();
    let kv_rows = total.saturating_sub(q_rows) / 2;
    if q_rows + 2 * kv_rows != total {
        crate::tensor::bail!("a fused projection's bias of {total} values is not q, k and v");
    }
    // CONVERSION: a bias is a small vector, held F32 whatever the file stores.
    let part = |at: usize, n: usize| -> crate::tensor::Result<Option<QTensor>> {
        let t = all.narrow(0, at, n)?.contiguous()?;
        Ok(Some(QTensor::quantize_onto(
            &t,
            crate::tensor::quantized::GgmlDType::F32,
            &Device::Cpu,
        )?))
    };
    Ok((
        part(0, q_rows)?,
        part(q_rows, kv_rows)?,
        part(q_rows + kv_rows, kv_rows)?,
    ))
}

/// Splits a Q projection whose rows hold, per head, the head's Q rows followed by as many
/// output-gate rows into the Q projection and the gate projection, each `[n_head *
/// head_dim, hidden]` in the stored format.
fn split_q_gate(
    q: QTensor,
    n_head: usize,
    device: &Device,
) -> crate::tensor::Result<(QTensor, QTensor)> {
    let (rows, cols) = (q.shape().dims()[0], q.shape().dims()[1]);
    if n_head == 0 || rows % (2 * n_head) != 0 {
        return Err(crate::tensor::Error::msg(format!(
            "a Q projection of {rows} rows does not interleave Q and a gate over {n_head} heads"
        )));
    }
    let head_bytes = rows / (2 * n_head) * row_bytes(&q);
    let bytes = q.data()?;
    let (mut qb, mut gb) = (
        Vec::with_capacity(bytes.len() / 2),
        Vec::with_capacity(bytes.len() / 2),
    );
    for h in 0..n_head {
        let at = 2 * h * head_bytes;
        qb.extend_from_slice(&bytes[at..at + head_bytes]);
        gb.extend_from_slice(&bytes[at + head_bytes..at + 2 * head_bytes]);
    }
    let dtype = q.dtype();
    // Each half keeps the output scales of its rows.
    let half_scale = |gate: bool| {
        q.out_scale().map(|s| {
            let head = rows / (2 * n_head);
            let values: Vec<f32> = (0..n_head)
                .flat_map(|h| (0..head).map(move |r| (2 * h + usize::from(gate)) * head + r))
                .map(|row| s.at(0, row))
                .collect();
            crate::tensor::quantized::OutScale::new(values, &[rows / 2, cols])
        })
    };
    let build = |bytes: &[u8], scale: Option<crate::tensor::quantized::OutScale>| {
        let Some(scale) = scale else {
            return qtensor_from_bytes(bytes, dtype, rows / 2, cols, device);
        };
        let half = qtensor_from_bytes(bytes, dtype, rows / 2, cols, &Device::Cpu)?
            .with_out_scale(Some(scale))?;
        // A card reads the half with its scales folded into its blocks.
        match device.runs_as_card() {
            true => card_readable(half)?.to_device(device),
            false => Ok(half),
        }
    };
    Ok((
        build(&qb, half_scale(false).transpose()?)?,
        build(&gb, half_scale(true).transpose()?)?,
    ))
}

/// The weights `parts` stacked by rows into one, when they share a format the device's
/// kernels read and an input width; `None` otherwise.
fn concat_rows(parts: &[QTensor], device: &Device) -> crate::tensor::Result<Option<QTensor>> {
    let Some(first) = parts.first() else {
        return Ok(None);
    };
    let (dtype, cols) = (first.dtype(), first.shape().dims()[1]);
    let same = parts
        .iter()
        .all(|p| p.dtype() == dtype && p.shape().dims().len() == 2 && p.shape().dims()[1] == cols);
    // The joined weight is served by the card's kernels, or by the host engine on the host.
    let served = crate::inference::moe_cuda::gemm::expert_kernels_serve(dtype)
        || device.is_cpu() && crate::tensor::quant_cpu::supports(dtype);
    if !same || !served {
        return Ok(None);
    }
    let rows = parts.iter().map(|p| p.shape().dims()[0]).sum();
    let data = parts
        .iter()
        .map(|p| p.data())
        .collect::<crate::tensor::Result<Vec<_>>>()?;
    let slices: Vec<&[u8]> = data.iter().map(|d| d.as_ref()).collect();
    // A card receives each part at its place in the joined weight.
    if let Some(joined) = QTensor::rows_onto_card(&slices, dtype, rows, cols, device)? {
        return Ok(Some(joined));
    }
    // The host holds the joined rows once.
    let bytes = slices.concat();
    QTensor::from_ggml_bytes(dtype, &bytes, vec![rows, cols], device).map(Some)
}

/// Build a `GenericTransformerLayer` from a raw loaded layer.
/// The rotary tables the layers of one load share: layers with the same rotary width, base
/// and scaling on the same device read one table, built once. A table spans the whole
/// context the model declares, so one per layer is memory the plan never counted.
#[derive(Default)]
pub(crate) struct LayerRopes(
    std::sync::Mutex<HashMap<(String, usize, u32, String, usize), (Tensor, Tensor)>>,
    /// The selection the model's latent attention layers hand to one another.
    Arc<super::dsa::SelectionCell>,
    /// The latent rows a layer leaves for the later layers that attend over them, by the
    /// layer that projects them.
    std::sync::Mutex<HashMap<usize, Arc<super::mla::RowsCell>>>,
);

impl LayerRopes {
    /// The cell the latent attention layers of this build share.
    fn selection(&self) -> Arc<super::dsa::SelectionCell> {
        self.1.clone()
    }

    /// The cell layer `source` leaves its latent rows in.
    fn latent_rows(&self, source: usize) -> Arc<super::mla::RowsCell> {
        self.2
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(source)
            .or_default()
            .clone()
    }

    fn table(
        &self,
        dim: usize,
        base: f32,
        yarn: Option<crate::inference::model::rope::YarnParams>,
        linear: Option<f32>,
        len: usize,
        device: &Device,
    ) -> Result<(Tensor, Tensor)> {
        let key = (
            format!("{:?}", device.location()),
            dim,
            base.to_bits(),
            format!("{yarn:?} {linear:?}"),
            len,
        );
        if let Some(t) = self.0.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
            return Ok(t.clone());
        }
        // Built with no lock held: the build runs on the pool whose workers are the other callers
        // of this function, and a worker waiting for the lock cannot finish the work its holder
        // is waiting for.
        let t = crate::inference::generic_transformer::rope::precomput_freqs_cis_scaled(
            dim, base, yarn, linear, len, device,
        )?;
        let mut tables = self.0.lock().unwrap_or_else(|e| e.into_inner());
        Ok(tables.entry(key).or_insert(t).clone())
    }
}

/// A float projection rebuilt as the block format `target` on `device`, and the ledger entry
/// that says so. The block-quant kernels read it at a fraction of the float bytes and the
/// fused projections need one format across a layer.
/// The ALiBi slope of each of `n_head` heads for a largest bias of `max_bias`: the geometric
/// sequence over the largest power of two of heads, the rest interleaved between its terms.
fn alibi_slopes(n_head: usize, max_bias: f32) -> Vec<f32> {
    let pow2 = 1usize << (usize::BITS - 1 - n_head.max(1).leading_zeros());
    let m0 = 2f32.powf(-max_bias / pow2 as f32);
    let m1 = 2f32.powf(-max_bias / 2.0 / pow2 as f32);
    (0..n_head)
        .map(|h| match h < pow2 {
            true => m0.powi(h as i32 + 1),
            false => m1.powi(2 * (h - pow2) as i32 + 1),
        })
        .collect()
}

pub(super) fn requant_float_weight(
    qt: QTensor,
    target: crate::tensor::quantized::GgmlDType,
    device: &Device,
    class: &'static str,
) -> Result<QTensor> {
    let from = qt.dtype();
    let elems = qt.shape().elem_count() as u64;
    let before = elems * qt.dtype().type_size() as u64 / qt.dtype().block_size() as u64;
    // CONVERSION: the block-quant kernels need a block format; the float weight is rebuilt.
    let host = rebuilt_by_rows(&qt, qt.out_scale(), target)?;
    drop(qt);
    let out = QTensor::from_native(std::sync::Arc::new(host), device)?;
    crate::tensor::conversion::record_kept(
        class,
        from.gguf_name(),
        target.gguf_name(),
        before,
        elems * target.type_size() as u64 / target.block_size() as u64,
        "float projection rebuilt as a block format for the block-quant kernels and fused projections",
    );
    Ok(out)
}

/// The stored tensor `name` in the block format its layer's projection holds.
///
/// A Vulkan or OpenCL device reads a layer's projections from the file.
/// A float projection then takes the format the fidelity level and the placement gave the layer.
/// A tensor that is no float projection, or whose layer holds it as stored, is returned as read.
pub(super) fn in_layer_format(
    layers: &[GenericTransformerLayer],
    name: &str,
    stored: QTensor,
) -> Result<QTensor> {
    if !is_float_format(stored.dtype()) {
        return Ok(stored);
    }
    let held = (|| {
        let (il, rest) = name.strip_prefix("blk.")?.split_once('.')?;
        let l = layers.get(il.parse::<usize>().ok()?)?;
        let qm = match rest.strip_suffix(".weight")? {
            "attn_q" => l.attn_q.as_ref().or(l.attn_qkv.as_ref()),
            "attn_k" => l.attn_k.as_ref().or(l.attn_qkv.as_ref()),
            "attn_v" => l.attn_v.as_ref().or(l.attn_qkv.as_ref()),
            "attn_qkv" => l.attn_qkv.as_ref(),
            "attn_output" | "attn_out" => Some(&l.attn_output),
            "ffn_gate" => l.ffn_gate.as_ref().or(Some(&l.ffn_up)),
            "ffn_up" => Some(&l.ffn_up),
            "ffn_down" => Some(&l.ffn_down),
            _ => None,
        }?;
        qm.qtensor().map(|q| q.dtype())
    })();
    match held {
        Some(format) if !is_float_format(format) => {
            requant_float_weight(stored, format, &Device::Cpu, "projection")
        }
        _ => Ok(stored),
    }
}

/// `stored` in a format the OpenCL mat-vec reads: a float format it does not read is widened to
/// F32, which it reads, and the ledger and the log say so.
fn opencl_float_format(stored: QTensor) -> Result<QTensor> {
    use crate::tensor::quantized::GgmlDType;
    let from = stored.dtype();
    // A build without OpenCL builds no OpenCL layer.
    #[cfg(feature = "opencl")]
    let read = crate::inference::kernel::opencl_stack::runs_format(from);
    #[cfg(not(feature = "opencl"))]
    let read = true;
    if !is_float_format(from) || read {
        return Ok(stored);
    }
    let n = stored.shape().elem_count() as u64;
    crate::tensor::conversion::record_kept(
        "projection",
        from.gguf_name(),
        "f32",
        n * from.type_size() as u64 / from.block_size() as u64,
        n * 4,
        "the OpenCL mat-vec does not read this float format",
    );
    static TOLD: std::sync::Once = std::sync::Once::new();
    TOLD.call_once(|| {
        info!(
            "opencl: {} projections run as f32, which the OpenCL mat-vec reads",
            from.gguf_name()
        )
    });
    // CONVERSION: widened to F32 for the OpenCL mat-vec, declared above.
    let wide = rebuilt_by_rows(&stored, stored.out_scale(), GgmlDType::F32)?;
    QTensor::from_native(std::sync::Arc::new(wide), &Device::Cpu)
}

/// Whether the expert kernels of a device read a stack of `dtype` as the file stores it: the
/// card kernels on a card, the host dot kernels and the dense F32 product on the host. A stack
/// for which this is false is rebuilt in a format they read.
pub(crate) fn moe_stack_served_as_stored(
    dtype: crate::tensor::quantized::GgmlDType,
    on_card: bool,
) -> bool {
    if on_card {
        crate::inference::moe_cuda::gemm::expert_kernels_serve(dtype)
    } else {
        // A host F32 stack is read as stored by the dense expert product: the weights are exact.
        dtype == crate::tensor::quantized::GgmlDType::F32
            || crate::inference::moe_cpu::cpu_qmatmul_supported(dtype)
    }
}

/// The fused Q8_0 stack `[E, 2 * ffn, hidden]` of a gate stack and an up stack `[E, ffn, hidden]`:
/// per expert, its gate rows then its up rows.
///
/// It is built 1 expert at a time: the host holds 1 expert of F32 beside the fused blocks.
pub(super) fn fused_gate_up_q8(
    gate: &std::sync::Arc<crate::tensor::quantized::QTensor>,
    up: &std::sync::Arc<crate::tensor::quantized::QTensor>,
) -> Result<crate::tensor::quantized::QHostTensor> {
    let q8 = crate::tensor::quantized::GgmlDType::Q8_0;
    let dims = gate.shape().dims().to_vec();
    if dims.len() != 3 || up.shape().dims() != dims.as_slice() {
        return Err(crate::tensor::Error::msg(format!(
            "a fused gate and up stack of a gate {:?} and an up {:?}",
            gate.shape().dims(),
            up.shape().dims()
        )));
    }
    let experts = dims[0];
    crate::tensor::quantized::QHostTensor::filled(q8, vec![experts, 2 * dims[1], dims[2]], |out| {
        let per = out.len() / experts;
        let half = per / 2;
        // MEMORY: bounded by 1 expert of the stack.
        // CONVERSION: no expert kernel reads a fused stack in the stored format.
        let blocks = |stack: &std::sync::Arc<crate::tensor::quantized::QTensor>, e: usize| {
            let values = crate::tensor::quant_view::expert_view(stack, e)?
                .dequantize(&Device::Cpu)?
                .flatten_all()?
                .to_vec1_f32()?;
            crate::tensor::quant_cpu::from_float_bytes(q8, &values)
        };
        for e in 0..experts {
            out[e * per..e * per + half].copy_from_slice(&blocks(gate, e)?);
            out[e * per + half..(e + 1) * per].copy_from_slice(&blocks(up, e)?);
        }
        Ok(())
    })
}

/// Why the file `content` of architecture `arch` cannot run tensor-parallel over `ranks` cards,
/// or `None` when every one of its layers can: the per-layer reasons of [`tp_refusal`] read from
/// the file's tensor names and widths before anything is loaded.
/// Why the layers of an AWQ checkpoint of this architecture cannot be split into `ranks` tensor-
/// parallel shares, `None` when they can: heads and feed-forward rows that divide among the ranks
/// on the groups of inputs one row of scales covers. An AWQ stack is dense, with separate q, k
/// and v, which the loader fuses for each share.
pub(crate) fn tp_awq_refusal(
    content: &gguf_file::Content,
    arch: &str,
    ranks: usize,
    group_size: usize,
) -> Option<String> {
    let config = match GenericTransformerConfig::from_gguf(content, arch) {
        Ok(c) => c,
        Err(e) => return Some(e.to_string()),
    };
    tp_layout(
        &config,
        &vec![1.0; ranks],
        group_size,
        Some(group_size),
        None,
    )
    .err()
}

pub(crate) fn tp_file_refusal(
    content: &gguf_file::Content,
    arch: &str,
    ranks: usize,
) -> Option<String> {
    let names: Vec<&String> = content.tensor_infos.keys().collect();
    let has = |part: &str| {
        names
            .iter()
            .any(|n| n.starts_with("blk.") && n.contains(part))
    };
    let refused = [
        ("attn_qkv", "a fused q, k and v projection"),
        ("ssm_", "a recurrent mixer"),
        ("shortconv", "a recurrent mixer"),
        ("attn_gate", "an attention output gate"),
        ("attn_sinks", "attention sinks"),
        ("layer_scale", "a scale per channel on a residual branch"),
        ("ffn_up.bias", "a feed-forward up bias"),
        ("inp_gate", "per-layer inputs"),
        ("hc_", "a wide residual"),
    ];
    // A layout the split refuses is refused before the config is built.
    // A wide residual's config is its own description, not the generic config.
    if super::wide_sparse_config::WideSparseMeta::claims(content) {
        return Some("a wide residual".to_string());
    }
    if let Some((_, why)) = refused.iter().find(|(part, _)| has(part)) {
        return Some((*why).to_string());
    }
    let config = match GenericTransformerConfig::from_gguf(content, arch) {
        Ok(c) => c,
        Err(e) => return Some(e.to_string()),
    };
    let block = |name: &str| {
        content
            .tensor_infos
            .get(name)
            .map(|t| t.ggml_dtype.block_size())
    };
    let holds = |name: String| content.tensor_infos.contains_key(&name);
    let rows = |name: String| {
        content
            .tensor_infos
            .get(&name)
            .and_then(|t| t.shape.dims().first().copied())
    };
    let even = vec![1.0; ranks];
    (0..config.n_layers).find_map(|i| {
        let Some(o) = block(&format!("blk.{i}.attn_output.weight")) else {
            return Some(format!("layer {i}: no attention output"));
        };
        // The shares are cut from the model's heads and widths: a layer of its own shape is not
        // split.
        let widths = [
            ("attn_q", config.n_head * config.head_dim),
            ("attn_k", config.n_kv_head * config.head_dim),
            ("attn_v", config.n_kv_head * config.head_dim),
            ("ffn_gate", config.ffn_dim),
            ("ffn_up", config.ffn_dim),
        ];
        if let Some((part, want)) = widths
            .iter()
            .find(|(part, want)| rows(format!("blk.{i}.{part}.weight")).is_some_and(|r| r != *want))
        {
            return Some(format!("layer {i}: {part} is not {want} rows wide"));
        }
        let routed = holds(format!("blk.{i}.ffn_gate_inp.weight"));
        let dense = block(&format!("blk.{i}.ffn_down.weight"));
        if routed {
            let separate = holds(format!("blk.{i}.ffn_gate_exps.weight"))
                && holds(format!("blk.{i}.ffn_up_exps.weight"));
            if let Some(why) = experts_refusal(&config, separate, dense.is_some()) {
                return Some(format!("layer {i}: {why}"));
            }
        } else if dense.is_none() {
            return Some(format!("layer {i}: no feed-forward down"));
        }
        let experts = routed.then_some((config.flags.n_experts, config.flags.n_experts_used));
        tp_layout(&config, &even, o, dense.filter(|_| !routed), experts)
            .err()
            .map(|why| format!("layer {i}: {why}"))
    })
}

/// Why a mixture layer's experts cannot be split by range across cards, `None` when they can:
/// SiLU experts with separate gate and up stacks, no clamp, and no dense feed-forward beside them.
fn experts_refusal(
    config: &GenericTransformerConfig,
    separate: bool,
    dense: bool,
) -> Option<&'static str> {
    [
        (!separate, "experts with fused gate and up"),
        (config.flags.use_gelu, "GELU experts"),
        (config.expert_swiglu_clamp.is_some(), "clamped experts"),
        (dense, "a mixture beside a dense feed-forward"),
    ]
    .into_iter()
    .find_map(|(refused, why)| refused.then_some(why))
}

/// How many kv heads (each with its query heads), dense feed-forward rows and routed experts each
/// rank of a split takes, in proportion to `weights`: the heads by units whose attention output
/// columns fall on its `output_block`-wide blocks, the rows by the `down_block`-wide blocks of the
/// down projection's columns, the experts whole, at least as many as a row routes to.
pub(super) struct TpLayout {
    pub kv: Vec<usize>,
    pub ffn: Vec<usize>,
    pub experts: Vec<usize>,
    pub group: usize,
}

impl TpLayout {
    /// The kv heads, feed-forward rows and experts before rank `rank`.
    fn offsets(&self, rank: usize) -> (usize, usize, usize) {
        let before = |v: &Vec<usize>| v.get(..rank).map_or(0, |s| s.iter().sum());
        (before(&self.kv), before(&self.ffn), before(&self.experts))
    }
}

fn tp_layout(
    config: &GenericTransformerConfig,
    weights: &[f64],
    output_block: usize,
    down_block: Option<usize>,
    routed: Option<(usize, usize)>,
) -> std::result::Result<TpLayout, String> {
    let (heads, kv, hd) = (config.n_head, config.n_kv_head, config.head_dim);
    if kv == 0 || heads % kv != 0 {
        return Err(format!("{heads} heads over {kv} kv heads"));
    }
    let group = heads / kv;
    let gcd = |mut a: usize, mut b: usize| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let kv_unit = output_block / gcd(group * hd, output_block);
    if kv % kv_unit != 0 {
        return Err(format!(
            "{kv} kv heads do not fall on the attention output's blocks"
        ));
    }
    let share = |units: usize, unit: usize| {
        crate::inference::place::tensor_parallel::shares(weights, units)
            .map(|s| s.into_iter().map(|n| n * unit).collect::<Vec<_>>())
    };
    let cards = weights.len();
    let kv = share(kv / kv_unit, kv_unit)
        .ok_or_else(|| format!("{kv} kv heads do not give every one of {cards} cards a share"))?;
    let ffn = match down_block {
        Some(block) => {
            let rows = config.ffn_dim;
            if !rows.is_multiple_of(block) {
                return Err(format!(
                    "{rows} feed-forward rows do not fall on the down projection's blocks"
                ));
            }
            share(rows / block, block).ok_or_else(|| {
                format!("{rows} rows do not give every one of {cards} cards a share")
            })?
        }
        None => Vec::new(),
    };
    let experts = match routed {
        Some((n, k)) => {
            let e = share(n, 1).filter(|e| e.iter().all(|&c| c >= k)).ok_or_else(|| {
                format!("{n} experts do not give every one of {cards} cards the {k} a row routes to")
            })?;
            e
        }
        None => Vec::new(),
    };
    Ok(TpLayout {
        kv,
        ffn,
        experts,
        group,
    })
}

/// Why the layer `raw` cannot be split into `ranks` tensor-parallel shares, or `None` when it
/// can: an attention layer with separate q, k and v, a dense feed-forward, and heads and widths
/// that divide among the ranks on the blocks of their weights.
fn tp_refusal(
    raw: &RawGenericLayer,
    config: &GenericTransformerConfig,
    ranks: usize,
) -> Option<String> {
    let reasons = [
        (
            !matches!(raw.mixer, RawMixer::Attention),
            "a mixer other than attention",
        ),
        (
            raw.attn_q.is_none() || raw.attn_k.is_none() || raw.attn_v.is_none(),
            "no separate q, k and v",
        ),
        (raw.attn_qkv.is_some(), "a fused q, k and v projection"),
        (raw.ple_proj.is_some(), "per-layer inputs"),
        (
            raw.wide.attn_mixer.is_some() || raw.wide.ffn_mixer.is_some(),
            "a wide residual",
        ),
        (raw.attn_gate.is_some(), "an attention output gate"),
        (raw.attn_sinks_qt.is_some(), "attention sinks"),
        (
            raw.attn_layer_scale_qt.is_some() || raw.ffn_layer_scale_qt.is_some(),
            "a scale per channel on a residual branch",
        ),
        (raw.ffn_up_bias_qt.is_some(), "a feed-forward up bias"),
        (
            raw.mapped.experts.is_some() || !raw.mapped.one.is_empty(),
            "weights read in place from the checkpoint's mapping",
        ),
    ];
    if let Some((_, why)) = reasons.iter().find(|(refused, _)| *refused) {
        return Some((*why).to_string());
    }
    tp_layout_of(raw, config, &vec![1.0; ranks]).err()
}

/// [`tp_layout`] of the layer `raw` at `weights`: its experts by range when it routes, its dense
/// feed-forward by rows otherwise.
fn tp_layout_of(
    raw: &RawGenericLayer,
    config: &GenericTransformerConfig,
    weights: &[f64],
) -> std::result::Result<TpLayout, String> {
    let routed = raw.moe_gate_inp.is_some();
    if routed {
        let separate = raw.moe_gate_exps.is_some()
            && raw.moe_up_exps.is_some()
            && raw.moe_gate_up_exps.is_none();
        if let Some(why) = experts_refusal(config, separate, raw.ffn_gate.is_some()) {
            return Err(why.to_string());
        }
    }
    let experts = raw
        .moe_down_exps
        .as_ref()
        .and_then(|d| d.shape().dims().first().copied())
        .filter(|_| routed)
        .map(|n| (n, config.flags.n_experts_used));
    tp_layout(
        config,
        weights,
        raw.attn_output.dtype().block_size(),
        (!routed).then(|| raw.ffn_down.dtype().block_size()),
        experts,
    )
}

/// The share of rank `rank` of `ranks` of `raw`: q, k, v and the feed-forward's gate and up cut
/// by rows, the attention output and the feed-forward's down cut by columns, the norms whole, the
/// output biases on the first rank alone, the projections on `card`. [`tp_refusal`] said the
/// layer splits.
fn tp_share(
    raw: &RawGenericLayer,
    config: &GenericTransformerConfig,
    layout: &TpLayout,
    rank: usize,
    card: &Device,
) -> Result<RawGenericLayer> {
    let host = |qt: &QTensor| {
        QTensor::from_native(qt.native_qtensor().clone(), &Device::Cpu)?
            .with_out_scale(qt.out_scale().cloned())
    };
    let whole = |qt: &Option<QTensor>| qt.as_ref().map(host).transpose();
    // A share goes to its card in a format the card reads.
    let rows = |qt: &QTensor, (from, per): (usize, usize)| -> Result<QTensor> {
        let view =
            crate::tensor::quant_view::rows_view(&std::sync::Arc::new(host(qt)?), from, per)?;
        card_readable(view)?.to_device(card)
    };
    let rows_opt = |qt: &Option<QTensor>, range: (usize, usize)| {
        qt.as_ref().map(|q| rows(q, range)).transpose()
    };
    let columns = |qt: &QTensor, (from, per): (usize, usize)| {
        card_readable(crate::tensor::quant_view::columns_copy(qt, from, per)?)?.to_device(card)
    };
    let vector = |qt: &Option<QTensor>, (from, per): (usize, usize)| -> Result<Option<QTensor>> {
        qt.as_ref()
            .map(|q| {
                // CONVERSION: a bias is a small vector, read as F32 to take a share's slice of it.
                // MEMORY: bounded by 1 bias vector.
                let v = q.dequantize(&Device::Cpu)?.narrow(0, from, per)?;
                QTensor::quantize_onto(&v, crate::tensor::quantized::GgmlDType::F32, &Device::Cpu)
            })
            .transpose()
    };
    let first = |qt: &Option<QTensor>| if rank == 0 { whole(qt) } else { Ok(None) };
    let on_card = |qt: &QTensor| card_readable(host(qt)?)?.to_device(card);
    let on_card_opt = |qt: &Option<QTensor>| qt.as_ref().map(on_card).transpose();
    let first_on_card = |qt: &Option<QTensor>| if rank == 0 { on_card_opt(qt) } else { Ok(None) };
    let hd = config.head_dim;
    let (kv_from, ffn_from, experts_from) = layout.offsets(rank);
    let routed = raw.moe_gate_inp.is_some();
    let experts = (experts_from, layout.experts.get(rank).copied().unwrap_or(0));
    let expert_range = |qt: &Option<QTensor>| -> Result<Option<QTensor>> {
        #[cfg(feature = "gpu")]
        return qt
            .as_ref()
            .map(|q| {
                super::expert_tier::experts_range(
                    &std::sync::Arc::new(host(q)?),
                    experts.0,
                    experts.1,
                    card,
                )
            })
            .transpose();
        #[cfg(not(feature = "gpu"))]
        match qt {
            Some(_) => crate::tensor::bail!("a mixture's experts split across cards need CUDA"),
            None => Ok(None),
        }
    };
    let expert_rows = |qt: &Option<QTensor>| -> Result<Option<QTensor>> {
        qt.as_ref()
            .map(|q| {
                // MEMORY: bounded by 1 bias row per expert of 1 layer.
                // CONVERSION: an expert bias is a small matrix, read as F32 to take a range of its rows.
                let v = q
                    .dequantize(&Device::Cpu)?
                    .narrow(0, experts.0, experts.1)?;
                QTensor::quantize_onto(&v, crate::tensor::quantized::GgmlDType::F32, &Device::Cpu)
            })
            .transpose()
    };
    let q_rows = (
        kv_from * layout.group * hd,
        layout.kv[rank] * layout.group * hd,
    );
    let kv_rows = (kv_from * hd, layout.kv[rank] * hd);
    let ffn_rows = (ffn_from, layout.ffn.get(rank).copied().unwrap_or(0));
    let (q_per, kv_per, ffn_per) = (q_rows, kv_rows, ffn_rows);
    Ok(RawGenericLayer {
        layer_idx: raw.layer_idx,
        device_kind: raw.device_kind,
        q_out_dim: raw.q_out_dim.map(|_| q_rows.1),
        k_out_dim: raw.k_out_dim.map(|_| kv_rows.1),
        attn_q: rows_opt(&raw.attn_q, q_per)?,
        attn_k: rows_opt(&raw.attn_k, kv_per)?,
        attn_v: rows_opt(&raw.attn_v, kv_per)?,
        key_scaled: raw.key_scaled,
        attn_qkv: None,
        attn_q_bias: vector(&raw.attn_q_bias, q_per)?,
        attn_k_bias: vector(&raw.attn_k_bias, kv_per)?,
        attn_v_bias: vector(&raw.attn_v_bias, kv_per)?,
        attn_q_norm_qt: whole(&raw.attn_q_norm_qt)?,
        attn_k_norm_qt: whole(&raw.attn_k_norm_qt)?,
        attn_output: columns(&raw.attn_output, q_per)?,
        attn_output_bias_qt: first(&raw.attn_output_bias_qt)?,
        attn_sinks_qt: None,
        attn_layer_scale_qt: None,
        ffn_layer_scale_qt: None,
        attn_norm_qt: whole(&raw.attn_norm_qt)?,
        attn_norm_bias_qt: whole(&raw.attn_norm_bias_qt)?,
        post_attn_norm_qt: whole(&raw.post_attn_norm_qt)?,
        ffn_norm_qt: whole(&raw.ffn_norm_qt)?,
        ffn_norm_bias_qt: whole(&raw.ffn_norm_bias_qt)?,
        post_ffn_norm_qt: whole(&raw.post_ffn_norm_qt)?,
        ffn_gate: if routed {
            None
        } else {
            rows_opt(&raw.ffn_gate, ffn_per)?
        },
        // A mixture layer's dense feed-forward is a placeholder its forward never reads.
        ffn_up: if routed {
            on_card(&raw.ffn_up)?
        } else {
            rows(&raw.ffn_up, ffn_per)?
        },
        ffn_up_bias_qt: None,
        ffn_down: if routed {
            on_card(&raw.ffn_down)?
        } else {
            columns(&raw.ffn_down, ffn_per)?
        },
        ffn_down_bias_qt: first(&raw.ffn_down_bias_qt)?,
        ple_inp_gate: None,
        ple_proj: None,
        ple_post_norm_qt: None,
        ple_output_scale_qt: None,
        // The router whole on every card, which routes as the others do; the experts by range.
        moe_gate_inp: on_card_opt(&raw.moe_gate_inp)?,
        moe_gate_inp_scale_qt: whole(&raw.moe_gate_inp_scale_qt)?,
        moe_gate_up_exps: None,
        moe_down_exps: expert_range(&raw.moe_down_exps)?,
        moe_down_exps_scale_qt: whole(&raw.moe_down_exps_scale_qt)?,
        moe_gate_exps: expert_range(&raw.moe_gate_exps)?,
        moe_up_exps: expert_range(&raw.moe_up_exps)?,
        moe_gate_inp_bias_qt: whole(&raw.moe_gate_inp_bias_qt)?,
        moe_gate_exps_bias_qt: expert_rows(&raw.moe_gate_exps_bias_qt)?,
        moe_up_exps_bias_qt: expert_rows(&raw.moe_up_exps_bias_qt)?,
        moe_down_exps_bias_qt: expert_rows(&raw.moe_down_exps_bias_qt)?,
        pre_ffw_norm_2_qt: whole(&raw.pre_ffw_norm_2_qt)?,
        post_ffw_norm_1_qt: whole(&raw.post_ffw_norm_1_qt)?,
        post_ffw_norm_2_qt: whole(&raw.post_ffw_norm_2_qt)?,
        moe_exp_probs_b_qt: whole(&raw.moe_exp_probs_b_qt)?,
        routed_down_qt: None,
        routed_up_qt: None,
        geodesic: None,
        mixer: RawMixer::Attention,
        has_ffn: raw.has_ffn,
        attn_gate: None,
        // The shared expert runs on the first card alone, so the sum carries it once.
        shexp_gate: first_on_card(&raw.shexp_gate)?,
        shexp_up: first_on_card(&raw.shexp_up)?,
        shexp_down: first_on_card(&raw.shexp_down)?,
        shexp_scalar_gate_qt: first(&raw.shexp_scalar_gate_qt)?,
        wide: RawWide::default(),
        mapped: RawMapped::default(),
    })
}

/// The configuration rank `rank`'s share builds with: its heads and feed-forward width.
fn tp_share_config(
    config: &GenericTransformerConfig,
    layout: &TpLayout,
    rank: usize,
) -> GenericTransformerConfig {
    let mut share = config.clone();
    share.n_kv_head = layout.kv[rank];
    share.n_head = layout.kv[rank] * layout.group;
    if let Some(&rows) = layout.ffn.get(rank) {
        share.ffn_dim = rows;
    }
    share
}

/// The weights of a checkpoint as the format rule weighs them: its per-layer float projections
/// apart from everything else.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct CheckpointWeights {
    /// The format the projections are stored in; `None` when one of them is a block format.
    float: Option<crate::tensor::quantized::GgmlDType>,
    /// Bytes of the per-layer projections as stored.
    projection_bytes: u64,
    /// Elements of the per-layer projections, the feed-forward's output projection apart.
    projection_elems: u64,
    /// Elements of the feed-forward's output projections.
    down_elems: u64,
    /// Bytes of every other tensor as stored.
    other_bytes: u64,
}

impl CheckpointWeights {
    /// The weights of the file `content`. A per-layer projection is a matrix under `blk.`.
    fn of(content: &gguf_file::Content) -> Self {
        let mut w = Self::default();
        let mut block = false;
        for (name, info) in &content.tensor_infos {
            // An expert stack of raw bytes runs in place from the mapping: nothing rebuilds it.
            if info.ggml_dtype == crate::tensor::quantized::GgmlDType::I8 && name.contains("_exps.")
            {
                continue;
            }
            let bytes = info.size_in_bytes() as u64;
            let dims = info.shape.dims();
            if !name.starts_with("blk.") || dims.len() != 2 {
                w.other_bytes += bytes;
                continue;
            }
            let dtype = info.ggml_dtype;
            if is_float_format(dtype) {
                // The widest of the stored float formats names the checkpoint's.
                w.float = Some(match w.float {
                    Some(f) if f.type_size() >= dtype.type_size() => f,
                    _ => dtype,
                });
            } else {
                block = true;
            }
            w.projection_bytes += bytes;
            let elems = info.shape.elem_count() as u64;
            if name.contains("ffn_down") {
                w.down_elems += elems;
            } else {
                w.projection_elems += elems;
            }
        }
        if block {
            w.float = None;
        }
        w
    }

    /// Bytes of the checkpoint with its projections in `format`, as stored when `None`.
    fn bytes_in(&self, format: Option<crate::tensor::quantized::GgmlDType>) -> u64 {
        let at = |dtype: crate::tensor::quantized::GgmlDType, elems: u64| {
            elems * dtype.type_size() as u64 / dtype.block_size() as u64
        };
        let projections = match format {
            None => self.projection_bytes,
            Some(f) => at(f, self.projection_elems) + at(ffn_down_format(f), self.down_elems),
        };
        self.other_bytes + projections
    }
}

/// Whether `dtype` is one of the float formats a projection is served in as stored.
fn is_float_format(dtype: crate::tensor::quantized::GgmlDType) -> bool {
    use crate::tensor::quantized::GgmlDType;
    matches!(dtype, GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16)
}

/// The block formats a float checkpoint is rebuilt in when it does not fit as stored, widest
/// first: eight bits keep a small model's answers, four bits halve what a large one takes.
const REQUANT_LADDER: [crate::tensor::quantized::GgmlDType; 2] = [
    crate::tensor::quantized::GgmlDType::Q8_0,
    crate::tensor::quantized::GgmlDType::Q4K,
];

use crate::inference::engine::llm_engine::FloatWeights;

/// The format float projections are held in at the next loads, set from the configuration's
/// fidelity level before each load; by the plan until set.
static FLOAT_WEIGHTS: std::sync::Mutex<FloatWeights> = std::sync::Mutex::new(FloatWeights::ByPlan);

/// Name the format float projections are held in at the next loads.
pub fn set_float_weights(choice: FloatWeights) {
    *FLOAT_WEIGHTS.lock().unwrap_or_else(|e| e.into_inner()) = choice;
}

fn float_weights() -> FloatWeights {
    *FLOAT_WEIGHTS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether the next loads may hold values narrower than the model computes them.
/// It is set from the configuration's fidelity level before each load.
/// It allows them until set.
static NARROWS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Say whether the next loads may hold values narrower than the model computes them.
/// A half matrix over several rows on a card reads the rows in its own format where it does.
pub fn set_narrows(allowed: bool) {
    NARROWS.store(allowed, std::sync::atomic::Ordering::Relaxed);
    crate::tensor::quantized::set_half_rows(allowed);
}

/// Serialises the tests that set the level of the next loads.
/// A test that loads at a level of its own holds it for writing until its load ends.
/// An engine load holds it for reading while it sets the configured level.
#[cfg(test)]
pub(crate) static LEVEL_LOCK: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// Whether the next loads may hold values narrower than the model computes them.
pub(crate) fn narrows() -> bool {
    NARROWS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The float head `qt` held on `dev` in its stored format: F32, F16 or BF16.
fn stored_float_head(
    qt: &crate::tensor::quantized::QTensor,
    dev: &Device,
) -> Result<crate::tensor::quantized::QMatMul> {
    use crate::tensor::quantized::{GgmlDType, QMatMul};
    match qt.dtype() {
        GgmlDType::BF16 => QMatMul::bf16_onto(qt, dev),
        GgmlDType::F16 => QMatMul::f16_onto(qt, dev),
        // CONVERSION: none of value: the decode of F32 blocks is the F32 tensor itself.
        // MEMORY: bounded by the head held as stored: the decode of F32 blocks is the F32 tensor.
        GgmlDType::F32 => Ok(QMatMul::Tensor(qt.dequantize(dev)?)),
        other => crate::tensor::bail!("a float head stored as {other:?}"),
    }
}

/// The float head `w` of a checkpoint held on `dev` in its stored format: F32, F16 or BF16.
fn stored_float_head_tensor(w: &Tensor, dev: &Device) -> Result<crate::tensor::quantized::QMatMul> {
    use crate::tensor::quantized::QMatMul;
    let on = w.to_device(dev)?;
    match w.dtype() {
        DType::BF16 => Ok(QMatMul::Bf16(on)),
        DType::F16 => Ok(QMatMul::TensorF16(on)),
        DType::F32 => Ok(QMatMul::Tensor(on)),
        other => crate::tensor::bail!("a float head stored as {other:?}"),
    }
}

/// The format float projections run in, `None` for their stored format. The fidelity level
/// chooses: `AsStored` keeps every float projection as stored, `FourBit` rebuilds them in four
/// bits wherever they are, and `ByPlan` lets the placement decide. By the plan, a float
/// checkpoint keeps its stored format when the plan fits with it, and is otherwise rebuilt in
/// the widest format of [`REQUANT_LADDER`] that fits, kept as stored when none does. The plan
/// sized every layer at its stored bytes, so the layers it gives cards fit as stored; the
/// layers it keeps on the host are checked against `spare`, the memory the host can give, in
/// proportion to their share of the stack.
///
/// A checkpoint with a block-format projection keeps the rule of block files for its stray
/// float matrices: eight bits where its stack stays on one kind of memory and fits, four where
/// it spills. The rule reads the plan and the file, never the backend.
fn float_projection_format(
    choice: FloatWeights,
    plan: &HeteroPlan,
    weights: &CheckpointWeights,
    spare: u64,
) -> Option<crate::tensor::quantized::GgmlDType> {
    use crate::tensor::quantized::GgmlDType;
    let on_host = |s: &crate::inference::place::layer_executor::HeteroSegment| {
        matches!(s.kind, DeviceKind::Cpu)
    };
    match choice {
        FloatWeights::AsStored => return None,
        FloatWeights::FourBit => return Some(GgmlDType::Q4K),
        FloatWeights::ByPlan => {}
    }
    if weights.float.is_none() {
        let hosted = plan.segments.iter().any(on_host);
        let carded = plan.segments.iter().any(|s| !on_host(s));
        return Some(match (hosted, carded) {
            (true, true) => GgmlDType::Q4K,
            (false, true) => GgmlDType::Q8_0,
            _ if weights.bytes_in(None) <= spare => GgmlDType::Q8_0,
            _ => GgmlDType::Q4K,
        });
    }
    let total = plan.total_layers.max(1) as u128;
    let host_layers: u128 = plan
        .segments
        .iter()
        .filter(|s| on_host(s))
        .map(|s| s.num_layers() as u128)
        .sum();
    let fits = |format: Option<GgmlDType>| {
        weights.bytes_in(format) as u128 * host_layers / total <= spare as u128
    };
    if fits(None) {
        return None;
    }
    // A rebuilt projection is held in the process.
    // A stored one is read from the mapping, whose pages the kernel drops and reads again.
    // When no rebuilt format fits, the stored one runs from the mapping.
    REQUANT_LADDER.into_iter().find(|&f| fits(Some(f)))
}

/// The format the feed-forward's output projection takes when float weights run in `base`. In
/// four bits it stays in six, as the K-quant mixes of llama.cpp do: its error reaches the
/// residual stream directly, and no other weight is fused with it.
fn ffn_down_format(
    base: crate::tensor::quantized::GgmlDType,
) -> crate::tensor::quantized::GgmlDType {
    use crate::tensor::quantized::GgmlDType;
    match base {
        GgmlDType::Q4K => GgmlDType::Q6K,
        other => other,
    }
}

/// The tokens a cache of `per_token` bytes holds on a card with `free` bytes, `weights` of them
/// taken. A tenth of the card, and never less than the work buffers of a step, stays free for
/// them, for the driver and for whatever else holds the card; the cache takes most of the rest,
/// not all of it, because a card that overflows moves its cache into host memory without a word.
#[cfg(feature = "vulkan")]
fn cache_tokens_that_fit(free: u64, weights: u64, per_token: u64) -> usize {
    const MIN_RESERVE: u64 = 512 << 20;
    let reserve = MIN_RESERVE.max(free / 10);
    let room = free.saturating_sub(weights).saturating_sub(reserve) / 20 * 17;
    (room / per_token.max(1)) as usize / 256 * 256
}

/// The tokens of cache every layer a Vulkan device runs can hold beside the weights it runs,
/// the least over the devices of the plan; `None` when the plan gives none a layer. Sixteen bits
/// a key and a value, the work buffers of a step kept free.
#[cfg(feature = "vulkan")]
fn vulkan_context_fit(
    config: &GenericTransformerConfig,
    content: &gguf_file::Content,
    plan: &HeteroPlan,
) -> Option<usize> {
    let per_layer_token = 2 * (config.n_kv_head * config.head_dim) as u64 * 2;
    let mut least: Option<usize> = None;
    for seg in &plan.segments {
        let DeviceKind::Vulkan(index) = seg.kind else {
            continue;
        };
        let weights: u64 = content
            .tensor_infos
            .iter()
            .filter(|(name, _)| {
                name.strip_prefix("blk.")
                    .and_then(|rest| rest.split('.').next())
                    .and_then(|n| n.parse::<usize>().ok())
                    .is_some_and(|n| (seg.layer_start..seg.layer_end).contains(&n))
            })
            .map(|(_, info)| info.size_in_bytes() as u64)
            .sum();
        let free = crate::inference::kernel::vulkan::free_bytes(index);
        let fit = cache_tokens_that_fit(
            free,
            weights,
            per_layer_token * seg.num_layers().max(1) as u64,
        );
        least = Some(least.map_or(fit, |l: usize| l.min(fit)));
    }
    least
}

fn build_generic_layer(
    raw: RawGenericLayer,
    device: &Device,
    config: &GenericTransformerConfig,
    flags: Arc<GenericLayerFlags>,
    cos: &Tensor,
    sin: &Tensor,
    ropes: &LayerRopes,
    rope_freq_factors: Option<&Tensor>,
) -> Result<GenericTransformerLayer> {
    let mut raw = raw;
    let mut mapped = std::mem::take(&mut raw.mapped);
    let eps = config.rms_norm_eps;
    // Which REPRESENTATION the weights take, not whether a card is touched: on a card
    // a norm scale becomes a dense F32 tensor and its quantised blocks are dropped,
    // and every arm below is a dequantise plus a move. A counted run must land on the
    // same representation or it weighs a model that will not be loaded.
    let on_gpu = device.runs_as_card();

    // Helper: build RmsNorm, placing weights on the layer's device
    let build_norm = |qt: QTensor| -> Result<RmsNorm> {
        if on_gpu {
            // MEMORY: bounded by 1 norm vector.
            // CONVERSION: norm scales, biases and gates are small vectors, held F32 whatever the file stores.
            let w = qt.dequantize(&Device::Cpu)?.to_device(device)?;
            Ok(RmsNorm::from_tensor(w, eps))
        } else {
            RmsNorm::from_qtensor(qt, eps)
        }
    };

    let build_norm_opt =
        |qt: Option<QTensor>| -> Result<Option<RmsNorm>> { qt.map(build_norm).transpose() };
    // A norm's scale as an F32 tensor on the layer's device.
    let norm_scale = |qt: QTensor| -> Result<Tensor> {
        match on_gpu {
            // MEMORY: bounded by 1 norm vector.
            // CONVERSION: norm scales, biases and gates are small vectors, held F32 whatever the file stores.
            true => qt.dequantize(&Device::Cpu)?.to_device(device),
            false => qt.dequantize(device),
        }
    };

    // The format float projections run in: the model's choice, unless it is a block format whose
    // blocks a float weight's rows do not fill, in which case the layer's float weights all take
    // Q8_0 so the byte-concat fusions below still see one format. `None` keeps every float
    // projection in its stored format.
    let requant_dtype = flags.float_format.map(|float_format| {
        use crate::tensor::quantized::GgmlDType;
        let is_float = |qt: &QTensor| is_float_format(qt.dtype());
        let whole_q4k_rows = [
            raw.attn_q.as_ref(),
            raw.attn_k.as_ref(),
            raw.attn_v.as_ref(),
            raw.attn_qkv.as_ref(),
            Some(&raw.attn_output),
            raw.ffn_gate.as_ref(),
            Some(&raw.ffn_up),
            Some(&raw.ffn_down),
        ]
        .into_iter()
        .flatten()
        .filter(|qt| is_float(qt))
        .all(|qt| {
            qt.shape()
                .dims()
                .last()
                .is_some_and(|k| k.is_multiple_of(float_format.block_size()))
        });
        if whole_q4k_rows {
            float_format
        } else {
            GgmlDType::Q8_0
        }
    });

    // Attention weights. Some GGUFs store specific weights (e.g. qwen3
    // keeps one per-layer tensor at F16) as non-quantized dtypes. That
    // routes them through the reference F32 cublas gemv, which is memory-bound
    // on a path that our fast `mul_mat_vec_q*_K_q8_1` kernel dominates.
    // Requantize them to Q6_K at load time so every per-layer matmul
    // takes the fast path.
    // A weight read on the host for a fusion the build does not make goes to the layer's card, in
    // a format the card reads.
    let to_card = |qt: QTensor| -> Result<QTensor> {
        match on_gpu && qt.device().is_cpu() {
            true => card_readable(qt)?.to_device(device),
            false => Ok(qt),
        }
    };
    let to_qmatmul_as = |qt: Option<QTensor>,
                         requant_dtype: Option<crate::tensor::quantized::GgmlDType>|
     -> Result<Option<QMatMul>> {
        let Some(qt) = qt else {
            return Ok(None);
        };
        let needs_requant = is_float_format(qt.dtype());
        // A float weight takes the block format the placement chose, on a card and on the host
        // alike, so the QKV and FFN byte-concat fusions see one format. `None` keeps it as
        // stored.
        if let (true, Some(requant_dtype)) = (needs_requant, requant_dtype) {
            // One block format for every per-layer weight, so that the QKV and FFN
            // gate+up fusions apply.
            let qt_q4 = requant_float_weight(qt, requant_dtype, device, "projection")?;
            Ok(Some(QMatMul::from_qtensor(qt_q4)?))
        } else {
            Ok(Some(QMatMul::from_qtensor(to_card(qt)?)?))
        }
    };
    let to_qmatmul = |qt: Option<QTensor>| to_qmatmul_as(qt, requant_dtype);
    // QKV fusion: if Q, K, V all exist with the same quantization type
    // (after requant), concatenate raw bytes into [q_out+k_out+v_out, hidden].
    // Saves 2 matmul launches + 2 q8_1 quantize launches per layer.
    //
    // Helper: requant a QTensor to the block format if it's F16/F32/BF16 (returns QTensor).
    // A weight read on the host for a card layer takes a format the card reads before the fusion.
    let requant_qt = |qt: QTensor| -> Result<QTensor> {
        match requant_dtype {
            Some(requant_dtype) if is_float_format(qt.dtype()) => {
                requant_float_weight(qt, requant_dtype, device, "projection")
            }
            _ if on_gpu && qt.device().is_cpu() => card_readable(qt),
            _ => Ok(qt),
        }
    };
    let (attn_q, attn_k, attn_v, attn_qkv) = if raw.attn_qkv.is_some() || raw.attn_q.is_none() {
        // Already fused in GGUF or missing - pass through
        (
            to_qmatmul(raw.attn_q)?,
            to_qmatmul(raw.attn_k)?,
            to_qmatmul(raw.attn_v)?,
            to_qmatmul(raw.attn_qkv)?,
        )
    } else if raw.attn_v.is_none() || raw.attn_k.is_none() {
        // Gemma4 26B Global layers: attn_v missing (AttentionKEqV); a layer reading another's
        // keys and values may have neither. Skip QKV byte-concat - Q,K projected separately,
        // V reuses K at forward time.
        (
            Some(QMatMul::from_qtensor(to_card(requant_qt(
                raw.attn_q.unwrap(),
            )?)?)?),
            raw.attn_k
                .map(|k| QMatMul::from_qtensor(to_card(requant_qt(k)?)?))
                .transpose()?,
            None,
            None,
        )
    } else {
        let q = requant_qt(raw.attn_q.unwrap())?;
        let k = requant_qt(raw.attn_k.unwrap())?;
        let v = requant_qt(raw.attn_v.unwrap())?;
        // V is often stored at HIGHER precision than Q/K (V=Q6K, Q/K=Q4K in
        // most K-quant blobs) - the quantizer picks that on purpose because the
        // attention output is a weighted sum of V rows and V error passes
        // straight through. Requantizing V down to Q/K's dtype to enable the
        // byte-concat is NOT acceptable: dequant->requant Q6K->Q4K measured a
        // 4x weight-error blowup (rel_rms 2% -> 8% vs the f32 oracle on real
        // checkpoints), enough to flip greedy decoding on error-amplifying
        // arches (granite-moe went fully incoherent on every device). Mixed
        // dtypes therefore keep SEPARATE Q/K/V projections; the fused path
        // below only engages when all three already share one dtype, which
        // keeps the fused bytes bit-identical to the checkpoint.
        // QKV byte-concat: combine Q, K, V into one fused matmul tensor.
        // We can do this even when biases exist (qwen2/phi2) - biases get
        // applied after the fused matmul on the split parts (already
        // implemented in the runtime path at lines ~870-892).
        //
        // For mixed-AttentionKEqV models (gemma4 26B), each layer is
        // independently classified by `raw.attn_v.is_none()` upstream
        // (case 2 catches the Global layers). Layers reaching this
        // branch (case 3) have all three weights, so they can fuse
        // safely - the fused-QKV path for SWA layers unblocks the APQ
        // fast-decode kernel which fuses RMSNorm + RoPE + QKV split.
        // Device-neutral: the fused-QKV runtime split (forward_attn_inner,
        // `attn_q.is_none()` branch) is pure narrows and works identically on
        // CPU and CUDA. On CPU it replaces 3 separate q/k/v GEMVs with one
        // [q;k;v] GEMV per decode token (1 activation-quantize + 1 rayon
        // region instead of 3) - the dispatch-overhead lever.
        // A weight with output scales keeps its own projection, which applies them.
        let can_fuse = q.dtype() == k.dtype()
            && k.dtype() == v.dtype()
            && q.shape().dims().len() == 2
            && q.shape().dims()[1] == k.shape().dims()[1]
            && [&q, &k, &v].iter().all(|t| t.out_scale().is_none())
            && host_copy_fits(on_gpu, &[&q, &k, &v]);
        if can_fuse {
            let dtype = q.dtype();
            let hidden = q.shape().dims()[1];
            let q_out = q.shape().dims()[0];
            let k_out = k.shape().dims()[0];
            let v_out = v.shape().dims()[0];
            // Borrow the block bytes (Cow - zero-copy for mmap-view weights) and copy
            // each ONCE straight into the fused buffer. The old `.into_owned()` cloned
            // every weight first (a wasted copy of q+k+v per layer, ~3.6 GB fleet-wide).
            let q_bytes = q.data()?;
            let k_bytes = k.data()?;
            let v_bytes = v.data()?;
            let total = q_bytes.len() + k_bytes.len() + v_bytes.len();
            let n_u32 = total.div_ceil(4);
            let mut buf = vec![0u32; n_u32];
            let buf_bytes: &mut [u8] =
                unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut u8, n_u32 * 4) };
            buf_bytes[..q_bytes.len()].copy_from_slice(&q_bytes);
            buf_bytes[q_bytes.len()..q_bytes.len() + k_bytes.len()].copy_from_slice(&k_bytes);
            buf_bytes[q_bytes.len() + k_bytes.len()..total].copy_from_slice(&v_bytes);
            let combined_slice: &[u8] =
                unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const u8, total) };
            // CONVERSION: q, k and v are copied into one fused weight, one GEMV per token.
            let fused_storage = crate::tensor::quantized::QStorage::from_data(
                std::borrow::Cow::Borrowed(combined_slice),
                device,
                dtype,
            )?;
            drop(buf);
            // A card holds the fused blocks alone; only a host layer keeps an owned copy.
            if !on_gpu {
                crate::tensor::conversion::record_copy(
                    "projection",
                    dtype.gguf_name(),
                    total as u64,
                    "q, k and v fused into one weight, one GEMV per token",
                );
            }
            let fused_shape = crate::tensor::Shape::from((q_out + k_out + v_out, hidden));
            let fused_qt = QTensor::new(fused_storage, fused_shape)?;
            tracing::debug!(
                "  Fused QKV ({:?}): Q[{}]+K[{}]+V[{}] -> [{}x{}]",
                dtype,
                q_out,
                k_out,
                v_out,
                q_out + k_out + v_out,
                hidden
            );
            (None, None, None, Some(QMatMul::from_qtensor(fused_qt)?))
        } else {
            (
                Some(QMatMul::from_qtensor(to_card(q)?)?),
                Some(QMatMul::from_qtensor(to_card(k)?)?),
                Some(QMatMul::from_qtensor(to_card(v)?)?),
                None,
            )
        }
    };

    // Biases: dequantize to F32 Tensor on the layer device
    let load_bias = |qt: Option<QTensor>| -> Result<Option<Tensor>> {
        qt.map(|q| {
            // MEMORY: bounded by 1 bias vector.
            // CONVERSION: norm scales, biases and gates are small vectors, held F32 whatever the file stores.
            let t = q.dequantize(&Device::Cpu)?;
            if on_gpu {
                t.to_device(device)
            } else {
                Ok(t)
            }
        })
        .transpose()
    };
    let attn_q_bias = load_bias(raw.attn_q_bias)?;
    let attn_k_bias = load_bias(raw.attn_k_bias)?;
    let attn_v_bias = load_bias(raw.attn_v_bias)?;

    // Fused QKV bias: concat of Q||K||V biases for the fused-QKV runtime
    // path (1 broadcast_add per layer instead of 3). All three biases must
    // be present and 1-D for the concat to make sense; fall back to None
    // otherwise (runtime then uses the per-component biases as before).
    let attn_qkv_bias: Option<Tensor> = match (
        attn_q_bias.as_ref(),
        attn_k_bias.as_ref(),
        attn_v_bias.as_ref(),
    ) {
        (Some(bq), Some(bk), Some(bv))
            if bq.dims().len() == 1
                && bk.dims().len() == 1
                && bv.dims().len() == 1
                && bq.dtype() == bk.dtype()
                && bk.dtype() == bv.dtype() =>
        {
            // MEMORY: bounded by the 3 bias vectors of 1 layer.
            Tensor::cat(&[bq, bk, bv], 0).ok()
        }
        _ => None,
    };

    // QK norms
    let attn_q_norm = build_norm_opt(raw.attn_q_norm_qt)?;
    let attn_k_norm = build_norm_opt(raw.attn_k_norm_qt)?;

    let attn_output = mapped.or("attn_output", raw.attn_output, |qt| {
        Ok(to_qmatmul(Some(qt))?.unwrap())
    })?;

    // FFN gate+up fusion: if both are present, share the same quantization,
    // and the activation is SiLU (not GELU), concatenate their raw quantized
    // bytes into a single [2*intermediate, hidden] QTensor. This halves the
    // matmul launch count (and q8_1 activation quantize count) on the FFN
    // path, which together saves ~0.3 ms/tok on qwen3 decode. The fusion is
    // ZERO-copy on the weight data (no re-quantization) so quality is
    // preserved exactly.
    //
    // The runtime fused path is in `forward_ffn` - it checks
    // `self.ffn_gate.is_none()` to pick the fused branch, so we just null
    // out ffn_gate after fusion.
    let mapped_ffn = match (mapped.one.remove("ffn_gate"), mapped.one.remove("ffn_up")) {
        (Some(g), Some(u)) => Some((QMatMul::from_mapped(g), QMatMul::from_mapped(u))),
        (None, None) => None,
        _ => {
            return Err(crate::tensor::Error::msg(
                "a feed-forward reads one of its gate and up in place and not the other",
            ))
        }
    };
    let (ffn_gate_final, ffn_up_final) = if let Some((g, u)) = mapped_ffn {
        (Some(g), u)
    } else {
        let gate_opt = raw.ffn_gate;
        let up = raw.ffn_up;
        // Load-time gate+up byte-concat: sets ffn_gate to None and drives
        // forward_ffn through the concat matmul + narrow + fused_silu_mul
        // (or fused_gelu_mul) path. Always-on when dtypes match - the
        // alternative `moe_gemm_gguf_gate_up_silu_mul` runtime fusion only
        // exists for MoE expert weights, so for the dense FFN path the
        // concat is unconditionally faster.
        // Device-neutral: `forward_ffn`'s fused branch (`ffn_gate.is_none()`)
        // does one [gate;up] GEMV then a narrow + silu/gelu.mul split - works
        // identically on CPU and CUDA. On CPU this halves per-token FFN decode
        // dispatch (1 activation-quantize + 1 rayon region instead of 2), the
        // same dispatch-overhead lever as the fused QKV above.
        let can_fuse = gate_opt.as_ref().is_some_and(|g| {
            host_copy_fits(on_gpu, &[g, &up])
                && g.dtype() == up.dtype()
                && g.out_scale().is_none()
                && up.out_scale().is_none()
                && matches!(
                    g.dtype(),
                    crate::tensor::quantized::GgmlDType::Q4K
                        | crate::tensor::quantized::GgmlDType::Q5K
                        | crate::tensor::quantized::GgmlDType::Q6K
                        | crate::tensor::quantized::GgmlDType::Q8_0
                        | crate::tensor::quantized::GgmlDType::Q4_0
                )
        });
        if can_fuse {
            let gate = gate_opt.unwrap();
            let gate_shape = gate.shape().dims().to_vec();
            let up_shape = up.shape().dims().to_vec();
            if gate_shape == up_shape && gate_shape.len() == 2 {
                let dtype = gate.dtype();
                let hidden = gate_shape[1];
                let inter = gate_shape[0];
                // Concatenate the raw quantized bytes on CPU, then upload
                // to GPU via QStorage::from_data. The data must be aligned
                // to the block struct's alignment (typically 2 for Q4_K).
                // Vec<u8> from data() only guarantees 1-byte alignment, so
                // allocate as Vec<u32> (4-byte aligned) and copy into it.
                // Borrow (zero-copy for mmap-view weights) + copy once into the fused
                // buffer, instead of cloning gate+up first (the FFN is the largest
                // per-layer weight - the extra copy was ~73 MB/layer).
                let gate_bytes = gate.data()?;
                let up_bytes = up.data()?;
                let total = gate_bytes.len() + up_bytes.len();
                let n_u32 = total.div_ceil(4);
                let mut buf = vec![0u32; n_u32];
                let buf_bytes: &mut [u8] = unsafe {
                    std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut u8, n_u32 * 4)
                };
                buf_bytes[..gate_bytes.len()].copy_from_slice(&gate_bytes);
                buf_bytes[gate_bytes.len()..total].copy_from_slice(&up_bytes);
                // from_data reads via as_t_slice which needs alignment;
                // buf's u32 backing guarantees >=2-byte alignment.
                let combined_slice: &[u8] =
                    unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const u8, total) };
                // CONVERSION: gate and up are copied into one fused weight, one GEMV per token.
                let fused_storage = crate::tensor::quantized::QStorage::from_data(
                    std::borrow::Cow::Borrowed(combined_slice),
                    device,
                    dtype,
                )?;
                drop(buf); // safe: from_data already copied to GPU
                           // A card holds the fused blocks alone; only a host layer keeps an owned copy.
                if !on_gpu {
                    crate::tensor::conversion::record_copy(
                        "projection",
                        dtype.gguf_name(),
                        total as u64,
                        "gate and up fused into one weight, one GEMV per token",
                    );
                }
                let fused_shape = crate::tensor::Shape::from((2 * inter, hidden));
                let fused_qt = QTensor::new(fused_storage, fused_shape)?;
                tracing::debug!(
                    "  Fused ffn_gate+ffn_up ({:?}): [{}, {}] -> [{}, {}]",
                    dtype,
                    inter,
                    hidden,
                    2 * inter,
                    hidden
                );
                (None, QMatMul::from_qtensor(fused_qt)?)
            } else {
                // Shape mismatch - fall back to separate.
                (
                    Some(QMatMul::from_qtensor(to_card(gate)?)?),
                    to_qmatmul(Some(up))?.unwrap(),
                )
            }
        } else {
            (to_qmatmul(gate_opt)?, to_qmatmul(Some(up))?.unwrap())
        }
    };
    let ffn_gate = ffn_gate_final;
    let ffn_up = ffn_up_final;
    let ffn_down = mapped.or("ffn_down", raw.ffn_down, |qt| {
        Ok(to_qmatmul_as(Some(qt), requant_dtype.map(ffn_down_format))?.unwrap())
    })?;

    // Build attn_norm - LayerNorm-with-bias for phi2/gpt-neox, RmsNorm
    // for everyone else. Detected via `attn_norm_bias_qt` presence.
    let attn_norm: WeightedNorm = match raw.attn_norm_qt {
        // Post-norm-only arch (OLMo2): no pre-norm tensor -> identity pre-norm; the
        // held ones tensor is only for weight()/device probes (fused pre-norm path
        // disabled below), and post_attn_norm normalises the sub-layer OUTPUT.
        None => WeightedNorm::Identity(crate::tensor::Tensor::ones(
            (1usize,),
            crate::tensor::DType::F32,
            device,
        )?),
        Some(qt) => {
            if let Some(bias_qt) = raw.attn_norm_bias_qt {
                let weight_t = if on_gpu {
                    // MEMORY: bounded by 1 norm vector.
                    // CONVERSION: norm scales, biases and gates are small vectors, held F32 whatever the file stores.
                    qt.dequantize(&Device::Cpu)?.to_device(device)?
                } else {
                    qt.dequantize(device)?
                };
                // MEMORY: bounded by 1 norm bias vector.
                // CONVERSION: a norm bias is a small vector, held F32 whatever the file stores.
                let bias_t = if on_gpu {
                    bias_qt.dequantize(&Device::Cpu)?.to_device(device)?
                } else {
                    bias_qt.dequantize(device)?
                };
                WeightedNorm::Layer(LayerNorm::new(weight_t, Some(bias_t), eps as f32))
            } else if flags.layer_norm {
                WeightedNorm::Layer(LayerNorm::new_no_bias(norm_scale(qt)?, eps))
            } else {
                WeightedNorm::Rms(build_norm(qt)?)
            }
        }
    };
    // Phase B: pre-cast attn_norm weight to F32 so the fused
    // rms_norm_then_qmatmul_bf16 kernel can read it directly without
    // a per-call BF16->F32 cast launch (which would offset the launch
    // saved by the fusion). Only built when the layer is eligible.
    let attn_norm_weight_f32: Option<Tensor> =
        if flags.fused_qkv_norm_eligible && !matches!(attn_norm, WeightedNorm::Identity(_)) {
            let w = attn_norm.weight();
            if w.dtype() == crate::tensor::DType::F32 {
                Some(w.clone())
            } else {
                // CONVERSION: the fused norm kernel reads the scale as F32.
                Some(w.to_dtype(crate::tensor::DType::F32)?)
            }
        } else {
            None
        };
    let post_attn_norm = build_norm_opt(raw.post_attn_norm_qt)?;
    // Phi2 biases on output projections (move to layer device)
    let bias_to_device = |qt: Option<QTensor>| -> Result<Option<Tensor>> {
        match qt {
            Some(b) => Ok(Some(if on_gpu {
                // MEMORY: bounded by 1 bias or scale vector.
                // CONVERSION: norm scales, biases and gates are small vectors, held F32 whatever the file stores.
                b.dequantize(&Device::Cpu)?.to_device(device)?
            } else {
                b.dequantize(device)?
            })),
            None => Ok(None),
        }
    };
    let attn_output_bias = bias_to_device(raw.attn_output_bias_qt)?;
    let attn_sinks_host = raw
        .attn_sinks_qt
        .as_ref()
        // MEMORY: bounded by 1 vector of attention sinks.
        // CONVERSION: norm scales, biases and gates are small vectors, held F32 whatever the file stores.
        .map(|qt| qt.dequantize(&Device::Cpu)?.to_vec1::<f32>())
        .transpose()?;
    let attn_sinks = bias_to_device(raw.attn_sinks_qt)?;
    let attn_layer_scale = bias_to_device(raw.attn_layer_scale_qt)?;
    let ffn_layer_scale = bias_to_device(raw.ffn_layer_scale_qt)?;
    let ffn_up_bias = bias_to_device(raw.ffn_up_bias_qt)?;
    let ffn_down_bias = bias_to_device(raw.ffn_down_bias_qt)?;
    // Extract raw weight for fused add+rmsnorm kernel before build_norm consumes QTensor
    // The fused add+norm kernels normalise by RMS; a LayerNorm takes the unfused path.
    let ffn_norm_weight_for_fused = match &raw.ffn_norm_qt {
        // MEMORY: bounded by 1 norm vector.
        // CONVERSION: norm scales, biases and gates are small vectors, held F32 whatever the file stores.
        Some(qt) if on_gpu && raw.ffn_norm_bias_qt.is_none() && !flags.layer_norm => {
            Some(qt.dequantize(&Device::Cpu)?.to_device(device)?)
        }
        _ => None,
    };
    let ffn_norm = match (raw.ffn_norm_qt, raw.ffn_norm_bias_qt) {
        (Some(qt), Some(bias_qt)) => {
            let place = |t: QTensor| match on_gpu {
                // MEMORY: bounded by 1 norm or bias vector.
                // CONVERSION: norm scales, biases and gates are small vectors, held F32 whatever the file stores.
                true => t.dequantize(&Device::Cpu)?.to_device(device),
                false => t.dequantize(device),
            };
            Some(WeightedNorm::Layer(LayerNorm::new(
                place(qt)?,
                Some(place(bias_qt)?),
                eps as f32,
            )))
        }
        (Some(qt), None) if flags.layer_norm => Some(WeightedNorm::Layer(LayerNorm::new_no_bias(
            norm_scale(qt)?,
            eps,
        ))),
        (Some(qt), None) => Some(WeightedNorm::Rms(build_norm(qt)?)),
        // OLMo2 post-norm-only: no pre-ffn-norm tensor but post_ffw_norm IS present ->
        // identity pre-norm (the FFN sees raw h; post_ffn_norm normalises its output).
        (None, _) if raw.post_ffn_norm_qt.is_some() => Some(WeightedNorm::Identity(
            crate::tensor::Tensor::ones((1usize,), crate::tensor::DType::F32, device)?,
        )),
        // A geodesic block normalises no sublayer input: the turn keeps the residual's length.
        (None, _) if raw.geodesic.is_some() && raw.has_ffn => Some(WeightedNorm::Identity(
            crate::tensor::Tensor::ones((1usize,), crate::tensor::DType::F32, device)?,
        )),
        (None, _) => None,
    };
    let post_ffn_norm = build_norm_opt(raw.post_ffn_norm_qt)?;

    // Ensure cos/sin are on the layer's device (critical for multi-GPU)
    let cos = if cos.device().same_device(device) {
        cos.clone()
    } else {
        tracing::debug!(
            "RoPE device fix: layer {} cos on {:?} -> {:?}",
            raw.layer_idx,
            cos.device(),
            device
        );
        cos.to_device(device)?
    };
    let sin = if sin.device().same_device(device) {
        sin.clone()
    } else {
        tracing::debug!(
            "RoPE device fix: layer {} sin on {:?} -> {:?}",
            raw.layer_idx,
            sin.device(),
            device
        );
        sin.to_device(device)?
    };

    // Per-layer head_dim: derive from Q weight output dim if available.
    // Gemma4 has per-layer varying head_dim (SWA=256, full=512).
    let head_dim = match raw.q_out_dim {
        Some(q_dim) if q_dim > 0 && config.n_head > 0 => q_dim / config.n_head,
        _ => config.head_dim,
    };
    // Per-layer n_kv_head: derive from K weight output dim. Gemma4 26B
    // has [8,8,8,8,8,2,...] head_count_kv arrays - each layer's K
    // projection encodes its actual GQA factor.
    let n_kv_head_layer = match raw.k_out_dim {
        Some(k_dim) if k_dim > 0 && head_dim > 0 => k_dim / head_dim,
        _ => config.n_kv_head,
    };

    // Partial RoPE: e.g., StableLM uses 16 of 64 dims. 0 = full head_dim.
    let rope_dim = config
        .rope_dim
        .filter(|&d| d > 0 && d < head_dim)
        .unwrap_or(0);

    // Recompute RoPE when head_dim or rope_dim differs from the config-level precomputed tables.
    let effective_rope_dim = if rope_dim > 0 { rope_dim } else { head_dim };
    // SWA classification: the explicit per-layer pattern (gemma4 `sliding_window_pattern`)
    // when the file has one, else the architecture's period, else the head_dim heuristic
    // (SWA layers have a smaller head than the global config).
    let is_swa = match config
        .swa_pattern
        .as_ref()
        .and_then(|p| p.get(raw.layer_idx))
    {
        Some(&s) => s,
        None => match config.swa_period {
            Some(period) => windowed_by_period(period, raw.layer_idx),
            None => head_dim < config.head_dim,
        },
    };
    // A sliding-window layer rotates at its own base when the file gives one.
    let rope_base = if is_swa {
        config.rope_freq_base_swa.unwrap_or(config.rope_freq_base)
    } else {
        config.rope_freq_base
    };
    // A linear scaling stretches the whole-context layers; a sliding-window layer keeps the
    // plain table.
    let linear = config.rope_linear.filter(|_| !is_swa);
    let (cos, sin) = if head_dim != config.head_dim
        || rope_dim > 0
        || rope_base != config.rope_freq_base
        || linear != config.rope_linear
    {
        // YaRN applies to full-head-dim layers; SWA/partial layers (head_dim<config)
        // keep plain rope (their lower freq base already shortens their context).
        let yarn = if head_dim < config.head_dim {
            None
        } else {
            config.yarn
        };
        ropes.table(
            effective_rope_dim,
            rope_base,
            yarn,
            linear,
            config
                .effective_max_context()
                .max(crate::inference::generic_transformer::rope::ROPE_TABLE_SEQ_LEN),
            device,
        )?
    } else {
        (cos.clone(), sin.clone())
    };
    // (Tried: baking rope_freq_factors into cos/sin at load time to
    // skip per-call recompute. Math should be equivalent but the baked
    // tables produced wrong output for gemma4 - reverted. Likely
    // dtype/precision difference; investigate later.)
    let _rope_freq_factors_baked = false;

    // Build MoE weights when present (Gemma4 26B). All expert tensors
    // live on the layer's target device; the small per-channel scales
    // dequantize to F32 there too.
    //
    // An expert stack is used in the format the file stores it in whenever a kernel on the
    // device it lives on reads that format.
    // A stack the plan keeps in host memory always stays as stored: the host reads any format,
    // 1 expert at a time.
    // A card stack in a format no card kernel reads is rebuilt as Q8_0, 1 expert at a time,
    // so the host holds 1 expert of F32 beside the rebuilt blocks.
    fn coerce_moe_weight(
        qt: crate::tensor::quantized::QTensor,
        device: &Device,
    ) -> Result<crate::tensor::quantized::QTensor> {
        use crate::tensor::quantized::GgmlDType;
        if !qt.device().runs_as_card()
            || moe_stack_served_as_stored(qt.dtype(), device.runs_as_card())
        {
            return Ok(qt);
        }
        let q8 = GgmlDType::Q8_0;
        let from = qt.dtype();
        let dims = qt.shape().dims().to_vec();
        let before =
            qt.shape().elem_count() as u64 * from.type_size() as u64 / from.block_size() as u64;
        let parent = std::sync::Arc::new(qt);
        let experts = match dims.len() {
            3 => dims[0],
            _ => 1,
        };
        let host = crate::tensor::quantized::QHostTensor::filled(q8, dims.clone(), |out| {
            let per = out.len() / experts;
            for e in 0..experts {
                // MEMORY: bounded by 1 expert of the stack, or by 1 weight when it is a matrix.
                // CONVERSION: no expert kernel on this device reads the stored format.
                let one = match dims.len() {
                    3 => crate::tensor::quant_view::expert_view(&parent, e)?
                        .dequantize(&Device::Cpu)?,
                    _ => parent.dequantize(&Device::Cpu)?,
                };
                let values = one.flatten_all()?.to_vec1_f32()?;
                let blocks = crate::tensor::quant_cpu::from_float_bytes(q8, &values)?;
                out[e * per..(e + 1) * per].copy_from_slice(&blocks);
            }
            Ok(())
        })?;
        let after = host.data().len() as u64;
        let out =
            crate::tensor::quantized::QTensor::from_native(std::sync::Arc::new(host), device)?;
        crate::tensor::conversion::record_kept(
            "experts",
            from.gguf_name(),
            q8.gguf_name(),
            before,
            after,
            "no expert kernel reads the stored format on this device",
        );
        Ok(out)
    }

    let moe = if let (Some(gi), Some(des)) = (raw.moe_gate_inp, raw.moe_down_exps) {
        // gate||up experts: fused (gemma4-MoE `ffn_gate_up_exps`) OR separate
        // gate/up (standard MoE like granitemoe). For separate, concat the
        // dequantized gate then up experts along the output (ffn) dim into the
        // fused [n_exp, 2*ffn, hidden] layout, then requantize to Q8.
        let (gus, router_prenormed, use_silu, gate_sep, up_sep) =
            match (raw.moe_gate_up_exps, raw.moe_gate_exps, raw.moe_up_exps) {
                // Clamped-SwiGLU experts read gate and up apart on every device, so no
                // fused stack or host cache is built for them.
                (None, Some(ge), Some(ue)) if config.expert_swiglu_clamp.is_some() => (
                    None,
                    true,
                    true,
                    Some(std::sync::Arc::new(coerce_moe_weight(ge, device)?)),
                    Some(std::sync::Arc::new(coerce_moe_weight(ue, device)?)),
                ),
                // Gateless experts: the up stack alone, squared ReLU after it.
                (None, None, Some(ue)) => (
                    None,
                    true,
                    false,
                    None,
                    Some(std::sync::Arc::new(coerce_moe_weight(ue, device)?)),
                ),
                (Some(gus_fused), _, _) => (
                    Some(coerce_moe_weight(gus_fused, device)?),
                    false,
                    false,
                    None,
                    None,
                ),
                // A SiLU mixture reads gate and up apart on every path, card and host, in
                // their stored format: nothing else is built for it.
                (None, Some(ge), Some(ue)) if !flags.use_gelu => (
                    None,
                    true,
                    true,
                    Some(std::sync::Arc::new(coerce_moe_weight(ge, device)?)),
                    Some(std::sync::Arc::new(coerce_moe_weight(ue, device)?)),
                ),
                // The GELU expert kernels read a fused gate and up stack beside the stored ones.
                (None, Some(ge), Some(ue)) => {
                    let from = ge.dtype().gguf_name();
                    let gate_q = std::sync::Arc::new(coerce_moe_weight(ge, device)?);
                    let up_q = std::sync::Arc::new(coerce_moe_weight(ue, device)?);
                    let host = fused_gate_up_q8(&gate_q, &up_q)?;
                    let after = host.data().len() as u64;
                    let gus = crate::tensor::quantized::QTensor::from_native(
                        std::sync::Arc::new(host),
                        device,
                    )?;
                    crate::tensor::conversion::record_kept(
                        "experts",
                        from,
                        crate::tensor::quantized::GgmlDType::Q8_0.gguf_name(),
                        0,
                        after,
                        "the GELU expert kernels read a fused gate and up stack",
                    );
                    (Some(gus), true, true, Some(gate_q), Some(up_q))
                }
                _ => {
                    return Err(crate::tensor::Error::msg(
                        "MoE layer has neither fused nor separate gate/up experts",
                    ))
                }
            };
        let gate_inp_scale = match raw.moe_gate_inp_scale_qt {
            Some(qt) => {
                // MEMORY: bounded by 1 scale vector.
                // CONVERSION: norm scales, biases and gates are small vectors, held F32 whatever the file stores.
                let t = qt.dequantize(&Device::Cpu)?;
                if on_gpu {
                    t.to_device(device)?
                } else {
                    t
                }
            }
            // Default scale = 1.0 if missing
            None => Tensor::ones(config.embedding_length, crate::tensor::DType::F32, device)?,
        };
        // Fold 1/sqrt(n_embd) into gate_inp_scale at load time so the
        // per-token MoE router pipeline drops a kernel launch (was a
        // separate broadcast_mul of a scalar). Mathematically identical;
        // saves one launch per layer per token. (Standard MoE routers are
        // pre-normed -> gate_inp_scale unused, but harmless to build.)
        let inv_sqrt_n_embd = 1.0f64 / (config.embedding_length as f64).sqrt();
        let gate_inp_scale = (gate_inp_scale * inv_sqrt_n_embd)?;
        let down_exps_scale = match raw.moe_down_exps_scale_qt {
            Some(qt) => {
                // MEMORY: bounded by 1 scale vector.
                // CONVERSION: norm scales, biases and gates are small vectors, held F32 whatever the file stores.
                let t = qt.dequantize(&Device::Cpu)?;
                Some(if on_gpu { t.to_device(device)? } else { t })
            }
            None => None,
        };
        let decode_slots = if on_gpu {
            let ids: Vec<u32> = (0..flags.n_experts_used as u32).collect();
            Some(Tensor::from_vec(ids, (flags.n_experts_used,), &Device::Cpu)?.to_device(device)?)
        } else {
            None
        };
        // The layer's own count of experts, which the stack's shape gives: a draft head has more
        // than the layers it follows.
        let layer_experts = des
            .shape()
            .dims()
            .first()
            .copied()
            .unwrap_or(flags.n_experts);
        let des = coerce_moe_weight(des, device)?;
        // A stack in host memory is read in place by the host expert loop, which decodes only
        // the experts a call routes to. A stack on a card has no host blocks to slice, and the
        // layer's host prefill reads a BF16 cache built here, declared in the ledger.
        let stacks_on_card =
            gus.as_ref().is_some_and(|g| g.device().runs_as_card()) || des.device().runs_as_card();
        let (gus_f32, des_f32) = if stacks_on_card && use_silu && gus.is_some() {
            // The BF16 cache is built only when the host's room holds it beside the F32 copy of
            // its largest stack.
            let elems = |n: usize| n as u64;
            let gate_up = gus.as_ref().map_or(0, |g| g.shape().elem_count());
            let needed = elems(gate_up + des.shape().elem_count()) * 2
                + elems(gate_up.max(des.shape().elem_count())) * 4;
            if needed > crate::inference::place::layer_executor::host_spill_budget_bytes() {
                (None, None)
            } else {
                // MEMORY: budget `host_spill_budget_bytes`: no cache when the room is short.
                // CONVERSION: a card layer's host prefill reads its experts dense; no host blocks exist to slice.
                let g = gus
                    .as_ref()
                    .unwrap()
                    .dequantize(&Device::Cpu)?
                    .to_dtype(crate::tensor::DType::BF16)?;
                // MEMORY: budget `host_spill_budget_bytes`: no cache when the room is short.
                // CONVERSION: a card layer's host prefill reads its experts dense; no host blocks exist to slice.
                let d = des
                    .dequantize(&Device::Cpu)?
                    .to_dtype(crate::tensor::DType::BF16)?;
                crate::tensor::conversion::record_kept(
                    "experts",
                    des.dtype().gguf_name(),
                    "bf16",
                    (des.shape().elem_count() as u64 * des.dtype().type_size() as u64)
                        / des.dtype().block_size() as u64,
                    (g.elem_count() + d.elem_count()) as u64 * 2,
                    "host prefill of a card layer reads a dense expert cache",
                );
                (Some(std::sync::Arc::new(g)), Some(std::sync::Arc::new(d)))
            }
        } else {
            (None, None)
        };
        let swiglu_clamp = config.expert_swiglu_clamp.filter(|_| gate_sep.is_some());
        let up_only = gus.is_none() && gate_sep.is_none() && up_sep.is_some();
        let shared_expert = match (raw.shexp_up, raw.shexp_down) {
            (Some(up), Some(down)) => Some(SharedExpert {
                gate: match (mapped.one.remove("ffn_gate_shexp"), raw.shexp_gate) {
                    (Some(p), _) => Some(QMatMul::from_mapped(p)),
                    (None, gate) => to_qmatmul(gate)?,
                },
                up: mapped.or("ffn_up_shexp", up, |qt| Ok(to_qmatmul(Some(qt))?.unwrap()))?,
                down: mapped.or("ffn_down_shexp", down, |qt| {
                    Ok(to_qmatmul(Some(qt))?.unwrap())
                })?,
                scalar_gate: load_bias(raw.shexp_scalar_gate_qt)?
                    .map(|w| {
                        let n = w.elem_count();
                        // CONVERSION: norm scales, biases and gates are small vectors, held F32 whatever the file stores.
                        w.to_dtype(crate::tensor::DType::F32)?.reshape((n, 1))
                    })
                    .transpose()?,
                swiglu_limit: None,
            }),
            _ => None,
        };
        let gate_inp_bias = load_bias(raw.moe_gate_inp_bias_qt)?;
        let gate_exps_bias = load_bias(raw.moe_gate_exps_bias_qt)?;
        let up_exps_bias = load_bias(raw.moe_up_exps_bias_qt)?;
        let down_exps_bias = load_bias(raw.moe_down_exps_bias_qt)?;
        let biased = gate_inp_bias.is_some()
            || gate_exps_bias.is_some()
            || up_exps_bias.is_some()
            || down_exps_bias.is_some();
        if biased && (swiglu_clamp.is_none() || !router_prenormed) {
            return Err(crate::tensor::Error::msg(
                "MoE layer carries router or expert biases, which only the pre-normed \
                 clamped-SwiGLU expert block applies",
            ));
        }
        Some(MoeWeights {
            gate_inp: super::wide::dense_router(gi)?,
            gate_inp_scale,
            gate_inp_bias,
            gate_exps_bias,
            up_exps_bias,
            down_exps_bias,
            swiglu_clamp,
            swiglu_limit: None,
            gate_up_exps: gus.map(std::sync::Arc::new),
            down_exps: std::sync::Arc::new(des),
            gate_exps_sep: gate_sep,
            up_exps_sep: up_sep,
            down_exps_scale,
            decode_slots,
            n_experts: layer_experts,
            shards: Vec::new(),
            local: None,
            n_experts_used: flags.n_experts_used,
            expert_ffn_dim: flags.expert_ffn_dim,
            routed_down: to_qmatmul(raw.routed_down_qt.take())?,
            routed_up: to_qmatmul(raw.routed_up_qt.take())?,
            router_prenormed,
            use_silu,
            // Real activation, decoupled from the use_silu layout flag.
            gelu: flags.use_gelu,
            // Whether the chosen experts' softmax weights are rescaled to sum to one.
            norm_topk: config.expert_topk_norm,
            sigmoid_routing: (config.expert_sigmoid_gating
                || config.expert_sqrt_softplus_gating.is_some())
            .then(|| -> Result<SigmoidRouting> {
                Ok(SigmoidRouting {
                    selection_bias: load_bias(raw.moe_exp_probs_b_qt)?
                        // CONVERSION: norm scales, biases and gates are small vectors, held F32 whatever the file stores.
                        .map(|b| b.to_dtype(crate::tensor::DType::F32))
                        .transpose()?,
                    normalize: config.expert_weights_norm,
                    scale: config.expert_weights_scale,
                    score: match config.expert_sqrt_softplus_gating {
                        Some(temperature) => RouterScore::SqrtSoftplus { temperature },
                        None => RouterScore::Sigmoid,
                    },
                })
            })
            .transpose()?,
            up_relu2: up_only,
            shared_expert,
            gate_up_exps_f32: gus_f32,
            tier: None,
            block_scaled: mapped.experts.take().map(|experts| {
                std::sync::Arc::new(super::block_scaled_experts::BlockScaledExperts {
                    experts,
                    swiglu_limit: 0.0,
                })
            }),
            down_exps_f32: des_f32,
            watch: Default::default(),
        })
    } else {
        None
    };
    let pre_ffw_norm_2 = build_norm_opt(raw.pre_ffw_norm_2_qt)?;
    let post_ffw_norm_1 = build_norm_opt(raw.post_ffw_norm_1_qt)?;
    let post_ffw_norm_2 = build_norm_opt(raw.post_ffw_norm_2_qt)?;

    let mixer = match raw.mixer {
        RawMixer::Attention => super::mixer::Mixer::Attention,
        RawMixer::ShortConv { in_proj, conv } => {
            super::mixer::Mixer::ShortConv(super::mixer::ShortConv::new(
                to_qmatmul(Some(in_proj))?.unwrap(),
                // MEMORY: bounded by 1 convolution kernel of 1 layer.
                // CONVERSION: a recurrent mixer holds its small convolution kernel F32 for the host recurrence.
                conv.dequantize(&Device::Cpu)?,
                device,
            )?)
        }
        RawMixer::Ssm {
            in_proj,
            conv_w,
            conv_b,
            a,
            d,
            dt_bias,
            norm,
        } => {
            let meta = config.ssm.ok_or_else(|| {
                crate::tensor::Error::msg("ssm layer in a file without ssm.inner_size")
            })?;
            // MEMORY: bounded by the small vectors and kernel of 1 layer's mixer.
            // CONVERSION: a recurrent mixer holds its small weights F32 for the host recurrence.
            let host = |qt: QTensor| qt.dequantize(&Device::Cpu);
            let a = host(a)?;
            let dims = super::mixer::Mamba2Dims {
                d_inner: meta.inner_size,
                d_state: meta.state_size,
                ngroups: meta.group_count.max(1),
                d_conv: meta.conv_kernel,
                nheads: a.elem_count(),
            };
            let conv_b = match conv_b {
                Some(b) => host(b)?,
                // MEMORY: bounded by 1 bias vector.
                None => Tensor::zeros(dims.d_xbc(), crate::tensor::DType::F32)?,
            };
            super::mixer::Mixer::Ssm(super::mixer::Mamba2::new(
                super::mixer::Mamba2Weights {
                    in_proj: to_qmatmul(Some(in_proj))?.unwrap(),
                    conv_w: host(conv_w)?,
                    conv_b,
                    a,
                    d: host(d)?,
                    dt_bias: host(dt_bias)?,
                    norm_w: host(norm)?,
                },
                dims,
                eps,
                device,
            )?)
        }
        RawMixer::DeltaNet {
            proj,
            conv_w,
            a,
            dt_bias,
            norm,
        } => {
            let meta = config.ssm.ok_or_else(|| {
                crate::tensor::Error::msg("delta-rule layer in a file without ssm.inner_size")
            })?;
            let dims = super::mixer::DeltaDims {
                k_heads: meta.group_count.max(1),
                v_heads: meta.time_step_rank,
                k_dim: meta.state_size,
                v_dim: meta.inner_size / meta.time_step_rank.max(1),
                conv_kernel: meta.conv_kernel,
                v_heads_tiled: meta.v_heads_tiled,
                gate_sigmoid: config.delta_output_gate_sigmoid,
            };
            let packed_ba = proj.len() == 3;
            let proj = match concat_rows(&proj, device)? {
                Some(fused) if !packed_ba => {
                    super::mixer::DeltaProj::Fused(QMatMul::from_qtensor(fused)?)
                }
                _ => {
                    let mut it = proj.into_iter();
                    let mut next = || -> Result<QMatMul> {
                        to_qmatmul(it.next()).and_then(|q| {
                            q.ok_or_else(|| {
                                crate::tensor::Error::msg("delta-rule projection missing")
                            })
                        })
                    };
                    let (qkv, z) = (next()?, next()?);
                    match packed_ba {
                        true => super::mixer::DeltaProj::Ba {
                            qkv,
                            z,
                            ba: next()?,
                        },
                        false => super::mixer::DeltaProj::Split {
                            qkv,
                            z,
                            alpha: next()?,
                            beta: next()?,
                        },
                    }
                }
            };
            // MEMORY: bounded by the small vectors and kernel of 1 layer's mixer.
            // CONVERSION: a recurrent mixer holds its small weights F32 for the host recurrence.
            let host = |qt: QTensor| qt.dequantize(&Device::Cpu);
            super::mixer::Mixer::DeltaNet(super::mixer::GatedDeltaNet::new(
                proj,
                host(conv_w)?,
                host(a)?,
                host(dt_bias)?,
                host(norm)?,
                dims,
                eps,
                device,
            )?)
        }
        RawMixer::Mla {
            query,
            kv_a,
            kv_b,
            q_scale,
            indexer,
        } => {
            let il = raw.layer_idx;
            let model_meta = config.mla.as_ref().ok_or_else(|| {
                crate::tensor::Error::msg("latent attention layer in a file without kv_lora_rank")
            })?;
            let meta = model_meta.of_layer(il);
            // The mixer runs on the host: its projections stay there whatever the layer's card.
            let host_projection = |qt: QTensor| -> Result<QMatMul> {
                let qt = match requant_dtype {
                    Some(d) if is_float_format(qt.dtype()) => {
                        requant_float_weight(qt, d, &Device::Cpu, "projection")?
                    }
                    _ => qt,
                };
                QMatMul::from_qtensor(qt)
            };
            // MEMORY: bounded by the small matrices and norms of 1 layer's mixer.
            // CONVERSION: a latent attention reads its small matrices and norms F32 on the host.
            let floats = |qt: QTensor| -> Result<Vec<f32>> {
                qt.dequantize(&Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()
            };
            let facts = crate::inference::model_facts::facts_or_default(&config.arch);
            let norm_eps = facts.latent_norm_eps.unwrap_or(config.rms_norm_eps) as f32;
            let scale = config
                .attention_scale
                .unwrap_or(1.0 / (meta.qk_dim() as f64).sqrt()) as f32;
            let position_scale = |pair: Option<(QTensor, QTensor)>, heads: usize| {
                pair.map(|(slope, bias)| {
                    super::mla::PositionScale::new(floats(slope)?, floats(bias)?, heads)
                })
                .transpose()
            };
            let pair = |p: Option<(QTensor, QTensor)>| -> Result<Option<(Vec<f32>, Vec<f32>)>> {
                p.map(|(a, b)| Ok((floats(a)?, floats(b)?))).transpose()
            };
            let indexer = indexer
                .zip(meta.index.as_ref())
                .map(|(ix, index)| -> Result<super::dsa::Indexer> {
                    super::dsa::Indexer::new(
                        super::dsa::IndexerWeights {
                            wq_b: mapped.or("indexer.attn_q_b", ix.wq_b, host_projection)?,
                            wk: floats(ix.wk)?,
                            k_norm_w: floats(ix.k_norm_w)?,
                            k_norm_b: floats(ix.k_norm_b)?,
                            proj: floats(ix.proj)?,
                            q_norm: pair(ix.q_norm)?,
                            q_scale: position_scale(ix.q_scale, index.heads)?,
                        },
                        index.heads,
                        index.head_dim,
                        index.top_k,
                        config.embedding_length,
                        meta.q_lora_rank.unwrap_or(0),
                        index.norm_eps.or(facts.indexer_norm_eps).unwrap_or(1e-6) as f32,
                    )
                })
                .transpose()?;
            let sparse = meta.index.is_some();
            // The rotation frequencies of the rope slice: stretched as the header says, then
            // divided by the file's learned factors when it has them.
            let mut inv_freq =
                super::rope::yarn_frequencies(meta.rope_dim, config.rope_freq_base, config.yarn);
            if let (Some(factors), false) = (rope_freq_factors, inv_freq.is_empty()) {
                // MEMORY: bounded by 1 vector of frequency divisors.
                // CONVERSION: the frequency divisors are a small vector read as F32 values.
                let factors = factors
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                if factors.len() != inv_freq.len() {
                    return Err(crate::tensor::Error::msg(format!(
                        "{} rotation frequency factors for {} lane pairs",
                        factors.len(),
                        inv_freq.len()
                    )));
                }
                inv_freq.iter_mut().zip(&factors).for_each(|(f, d)| *f /= d);
            }
            let query = match query {
                RawMlaQuery::Factored { q_a, q_a_norm, q_b } => super::mla::MlaQuery::Factored {
                    q_a: mapped.or("attn_q_a", q_a, host_projection)?,
                    q_a_norm: floats(q_a_norm)?,
                    q_b: mapped.or("attn_q_b", q_b, host_projection)?,
                },
                RawMlaQuery::Direct(q) => {
                    super::mla::MlaQuery::Direct(mapped.or("attn_q", q, host_projection)?)
                }
            };
            let source = model_meta.kv_source_of(il);
            let latent = match kv_a {
                Some((kv_a, kv_a_norm)) if source == il => super::mla::LatentRows::Own {
                    kv_a: mapped.or("attn_kv_a_mqa", kv_a, host_projection)?,
                    kv_a_norm: floats(kv_a_norm)?,
                },
                None if source != il => super::mla::LatentRows::Shared(ropes.latent_rows(source)),
                _ => {
                    return Err(crate::tensor::Error::msg(format!(
                        "layer {il}: the header says it reads the latent rows of layer {source} \
                         and the file {} a projection of its own",
                        if source == il { "lacks" } else { "has" }
                    )))
                }
            };
            let kv_b = match kv_b {
                RawKvB::Joined(kv_b) => floats(kv_b)?,
                RawKvB::Split { k_b, v_b } => {
                    super::mla::joined_kv_b(&floats(k_b)?, &floats(v_b)?, &meta, config.n_head)?
                }
            };
            let mla = super::mla::Mla::new(
                meta,
                config.n_head,
                super::mla::MlaWeights {
                    query,
                    latent,
                    kv_b,
                    q_scale: position_scale(q_scale, config.n_head)?,
                },
                inv_freq,
                scale,
                norm_eps,
            )?;
            let mla = match model_meta.rows_read_by_others(il) {
                true => mla.with_published_rows(ropes.latent_rows(il)),
                false => mla,
            };
            super::mixer::Mixer::Mla(match sparse {
                true => mla.with_selection(indexer, ropes.selection()),
                false => mla,
            })
        }
        RawMixer::Mamba3 { tensors, settings } => {
            let held = host_mixer_tensors(tensors);
            super::mixer::Mixer::Mamba3(super::mamba3::Mamba3Mimo::load(settings, |name| {
                held.get(name).cloned()
            })?)
        }
        RawMixer::DiffAttention {
            tensors,
            settings,
            gate,
        } => {
            let held = host_mixer_tensors(tensors);
            super::mixer::Mixer::DiffAttention(super::diff_tpa::DiffAttention::load(
                settings,
                gate,
                |name| held.get(name).cloned(),
            )?)
        }
        RawMixer::Dragon { tensors, settings } => {
            let held = host_mixer_tensors(tensors);
            super::mixer::Mixer::Dragon(super::dragon::Dragon::load(
                settings,
                |name| held.get(name).cloned(),
                Default::default(),
            )?)
        }
        RawMixer::Absent => super::mixer::Mixer::Absent,
    };
    let attends = matches!(mixer, super::mixer::Mixer::Attention);
    let geodesic = match raw.geodesic.take() {
        Some(turns) => {
            // CONVERSION: a turn's scale and bias are single values, read as F32.
            // MEMORY: bounded 1 value per turn.
            let value = |qt: &QTensor| -> Result<f32> {
                qt.dequantize(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<f32>()?
                    .first()
                    .copied()
                    .ok_or_else(|| crate::tensor::Error::msg("a geodesic turn holds no value"))
            };
            let [mixer_scale, mixer_bias, mlp_scale, mlp_bias] = turns.as_slice() else {
                return Err(crate::tensor::Error::msg(format!(
                    "{} geodesic turns where a block holds {}",
                    turns.len(),
                    GEODESIC_TENSORS.len()
                )));
            };
            Some(super::geodesic::GeodesicResidual {
                mixer: (value(mixer_scale)?, value(mixer_bias)?),
                mlp: (value(mlp_scale)?, value(mlp_bias)?),
                layer: raw.layer_idx,
            })
        }
        None => None,
    };

    // gemma4: pre-allocate the unit-weight tensor used by the V-RMS-norm
    // pass (head_dim ones, F32). Built on the LAYER's device - CPU or GPU.
    // The V-norm is part of the gemma4 arch and the forward applies it via
    // `crate::tensor::ops::rms_norm` which runs on CPU too, so this must NOT be
    // gated on `on_gpu`: a gemma4 layer placed on CPU (multi-GPU+CPU hybrid
    // OR pure-CPU fallback) would otherwise have `attn_v_norm_ones = None`,
    // silently SKIP the V-norm, and produce garbage attention on that layer
    // (the multi-device incoherence - single-GPU was fine because every
    // layer had it).
    let attn_v_norm_ones = if flags.value_rms_norm {
        Some(Tensor::ones(head_dim, crate::tensor::DType::F32, device)?)
    } else {
        None
    };

    let layer_window = config.sliding_window.filter(|_| is_swa);
    let has_sinks = attn_sinks.is_some();

    let (hyper, sparse, ngram) = {
        let wide = raw.wide;
        let dim = config.embedding_length;
        let build_mixer =
            |w: RawMixerWeights, streams: usize| -> Result<super::hyper::HyperMixer> {
                // MEMORY: bounded by 1 norm vector.
                // CONVERSION: a mixer's norm scale is a small vector held dense on the layer's device, whatever the file stores.
                let gamma = w.norm.dequantize(&Device::Cpu)?.to_device(device)?;
                super::hyper::HyperMixer::new(gamma, w.down, w.up, w.inject, streams, dim, eps)
            };
        let hyper = match (config.hyper, wide.attn_mixer, wide.ffn_mixer) {
            (Some(h), Some(a), Some(f)) => Some(super::hyper::WideBlock {
                attn: build_mixer(a, h.streams)?,
                ffn: build_mixer(f, h.streams)?,
            }),
            _ => None,
        };
        // MEMORY: bounded by 1 norm vector.
        // CONVERSION: the indexer's norm vectors are read to host F32, whatever the file stores.
        let host = |qt: QTensor| -> Result<Vec<f32>> {
            qt.dequantize(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1()
        };
        let sparse = match (config.indexer, wide.indexer) {
            (Some(meta), Some(ix)) => Some(super::qsa::SparseAttention::new(
                meta,
                super::wide::load_matrix(ix.q_proj, device)?,
                super::wide::load_matrix(ix.k_proj, device)?,
                host(ix.q_norm)?,
                host(ix.k_norm)?,
                eps as f32,
                config.rope_dim.filter(|&d| d > 0).unwrap_or(meta.head_dim),
                config.rope_freq_base,
            )),
            _ => None,
        };
        let ngram = match (&config.ngram, config.hyper, wide.ngram) {
            (Some(meta), Some(h), Some(n)) => {
                // MEMORY: bounded by the norm vectors and kernel of 1 layer's block.
                // CONVERSION: the n-gram block's norm vectors are small and held dense, whatever the file stores.
                let dense = |qt: QTensor| -> Result<Tensor> { qt.dequantize(&Device::Cpu) };
                Some(super::ngram::PleBlock::new(
                    super::wide::load_matrix(n.key, device)?,
                    super::wide::load_matrix(n.value, device)?,
                    dense(n.norm_key)?,
                    dense(n.norm_query)?,
                    dense(n.norm_conv)?,
                    dense(n.conv)?,
                    meta,
                    h.streams,
                    dim,
                    eps,
                    device,
                )?)
            }
            _ => None,
        };
        (hyper, sparse, ngram)
    };

    let mut layer = GenericTransformerLayer {
        tp_shards: Vec::new(),
        tp_comms: None,
        mixer,
        has_ffn: raw.has_ffn,
        geodesic,
        attn_gate: to_qmatmul(raw.attn_gate)?,
        attn_q,
        attn_k,
        attn_v,
        attn_qkv,
        attn_q_bias,
        attn_k_bias,
        attn_v_bias,
        attn_qkv_bias,
        attn_q_norm,
        attn_k_norm,
        attn_v_norm_ones,
        attn_output,
        attn_output_bias,
        attn_sinks,
        attn_sinks_host,
        attn_layer_scale,
        ffn_layer_scale,
        // Positions come from learned embeddings or an ALiBi bias, or the layer skips them.
        no_rope: config.learned_positions
            || config.max_alibi_bias.is_some()
            || crate::inference::model_facts::no_rope_layer_period(&config.arch)
                .is_some_and(|period| (raw.layer_idx + 1).is_multiple_of(period)),
        attn_norm,
        attn_norm_weight_f32,
        post_attn_norm,
        ffn_gate,
        ffn_up,
        ffn_up_bias,
        ffn_down,
        ffn_down_bias,
        moe,
        pre_ffw_norm_2,
        post_ffw_norm_1,
        post_ffw_norm_2,
        embedding_length_for_moe: config.embedding_length,
        ffn_norm,
        ffn_norm_weight: ffn_norm_weight_for_fused,
        ffn_norm_eps: eps as f32,
        post_ffn_norm,
        ple_inp_gate: raw.ple_inp_gate.map(QMatMul::from_qtensor).transpose()?,
        ple_proj: raw.ple_proj.map(QMatMul::from_qtensor).transpose()?,
        ple_post_norm: build_norm_opt(raw.ple_post_norm_qt)?,
        ple_output_scale: raw
            .ple_output_scale_qt
            .map(|qt| {
                // MEMORY: bounded by 1 gate vector.
                // CONVERSION: a per-layer gate vector is held F32.
                let t = qt.dequantize(&Device::Cpu)?;
                if on_gpu {
                    t.to_device(device)
                } else {
                    Ok(t)
                }
            })
            .transpose()?,
        // KV cache initial sizing: the working window, doubled on demand up to the model's
        // context. The dense cache is filled by F-dtype layers and by the fused attention of
        // quantised layers alike, so allocating the whole context up front puts gigabytes
        // per layer on the card for a window nobody has used. A captured graph bound to the
        // old width is dropped and recorded again when the cache grows, and a growth that
        // runs out of card memory is recovered by the placement ladder.
        context: None,
        kv_tier: None,
        kv_cache: {
            use crate::inference::cache::KV_WORKING_WINDOW_TOKENS as LAZY_KV_INITIAL_CAP;
            // Every layer's cache starts at the working window and grows as a request needs:
            // a cache made whole at the declared context takes the card's room for a window
            // nobody has opened, which the expert cache would otherwise hold.
            let init_cap = config
                .effective_max_context()
                .max(512)
                .min(LAZY_KV_INITIAL_CAP);
            // A host layer's cache starts at the positions its share of the host's room holds
            // now, F32 keys and values, 512 at the least.
            let init_cap = if on_gpu {
                init_cap
            } else {
                let per_position = (2 * n_kv_head_layer * head_dim * 4) as u64;
                let share = crate::inference::place::layer_executor::host_spill_budget_bytes()
                    / config.n_layers.max(1) as u64;
                let held = usize::try_from(share / per_position.max(1)).unwrap_or(usize::MAX);
                init_cap.min(held.max(512))
            };
            let mut c = SpecKvCache::new(init_cap);
            // gemma4 bounded sliding-window attention: SWA layers only attend within
            // `sliding_window`, so the cache need keep only the last
            // `window + prefill_chunk` keys - bounding it lets the F16 KV path
            // stay VRAM-cheap at long context (where Q8/Q4 KV degenerated for
            // gemma4's tiny K-norm). Exact: the bounded prefill mask matches.
            // (set_window overrides max_seq_len; init_cap above governs the
            // GLOBAL, non-windowed layers.) Same SWA classification as the
            // per-layer `sliding_window` below.
            // A period-classified model keeps every position: its layers window at
            // attention time.
            if layer_window.is_some() && config.swa_period.is_none() {
                if let Some(w) = config.sliding_window {
                    c.set_window(
                        w,
                        crate::inference::engine::llm_engine::PREFILL_CHUNK_TOKENS,
                    );
                }
            }
            c
        },
        cpu_q8_kv: None,
        host_q8_kv: !matches!(
            config.kv_quant,
            crate::inference::engine::llm_engine::KvQuant::Off
        ),
        // A load that keeps values at the model's width keeps no F16 store on the host.
        host_f16_kv: narrows(),
        cpu_f16_kv: None,
        cpu_decode_arena: None,
        cpu_norm_cache: None,
        // The quantised kernels have no sink term: a sink layer keeps its history in the
        // F-dtype cache. The cache is sized with the per-layer key head count.
        #[cfg(feature = "gpu")]
        quant_kv: quantised_kv_cache(
            config,
            device,
            n_kv_head_layer,
            head_dim,
            !has_sinks && attends,
        ),
        // Donor layer flag: true when this layer is in the non-shared
        // range and the model has shared_kv_layers > 0. Donors must
        // populate F-dtype kv_cache alongside Q8 so shared layers
        // downstream can read their K/V via the standard path.
        populate_dual_kv: {
            let first_kv_shared = if config.shared_kv_layers > 0 {
                config.n_layers.saturating_sub(config.shared_kv_layers)
            } else {
                config.n_layers
            };
            config.shared_kv_layers > 0 && raw.layer_idx < first_kv_shared
        },
        key_scaled: raw.key_scaled,
        // An unquantised cache on a card stores F16 when the architecture keeps its cache
        // unquantised: the half-width read stands in for the quantised one it cannot take.
        // A sink layer stores F16 too: its card decode attention reads F16 K/V.
        // A load that keeps values at the model's width stores the cache in the model's width.
        kv_f16: {
            use crate::inference::engine::llm_engine::KvQuant;
            (crate::inference::model_facts::facts_or_default(&config.arch).quantized_kv_degrades
                || has_sinks)
                && matches!(config.kv_quant, KvQuant::Off)
                && device.is_cuda()
                && narrows()
        },
        padded_mask: None,
        graph_q_buffer: None,
        graph_rope_cos: None,
        graph_rope_sin: None,
        graph_kv_pos: None,
        graph_pos_i32: None,
        graph_attn_qk_buffer: None,
        graph_attn_out_buffer: None,
        graph_attn_proj_buffer: None,
        graph_ffn_up_buffer: None,
        graph_ffn_activated_buffer: None,
        graph_ffn_down_buffer: None,
        graph_phi2_merge_buffer: None,
        graph_ffn_up_concat_buffer: None,
        graph_post_ffn_norm_buffer: None,
        graph_ple_gate_buffer: None,
        graph_ple_gelu_buffer: None,
        graph_ple_proj_buffer: None,
        graph_ple_final_buffer: None,
        graph_post_attn_norm_buffer: None,
        graph_x_norm_ffn_buffer: None,
        graph_x_norm_attn_buffer: None,
        graph_ple_input_buffer: None,
        graph_ngram_rows: None,
        spec: None,
        spec_record: false,
        donor_rows: None,
        kv_only: false,
        graph_kv_cap: None,
        verify_pos_i32: None,
        verify_rope_cos: None,
        verify_rope_sin: None,
        verify_ngram_rows: None,
        verify_keep: None,
        graph_attn_mask_added_buffer: None,
        graph_attn_softmax_buffer: None,
        // Path B schema - 3 NEW buffer fields for gemma4
        // graph-mode unblock. The other 6 buffers are reused from existing
        // graph_post_attn_norm_buffer / graph_x_norm_ffn_buffer /
        // graph_post_ffn_norm_buffer / graph_ffn_up_buffer /
        // graph_ffn_activated_buffer / graph_ffn_down_buffer.
        graph_ffn_gate_out: None,
        graph_x_out_scaled: None,
        graph_attn_scaled_buffer: None,
        graph_alive_tensors: Vec::new(),
        cos,
        sin,
        // Proportional RoPE: only for global layers (head_dim matches config).
        rope_freq_factors: if head_dim == config.head_dim {
            rope_freq_factors.map(|t| t.to_device(device)).transpose()?
        } else {
            None
        },
        // Precompute the factored inverse-frequency table for Global
        // layers. Skips a chain of small launches every token.
        rope_factored_freqs: if head_dim == config.head_dim && rope_freq_factors.is_some() {
            let factors = rope_freq_factors.as_ref().unwrap().to_device(device)?;
            let half_dim = effective_rope_dim / 2;
            if factors.elem_count() == half_dim {
                let factors_f32 = if factors.dtype() == crate::tensor::DType::F32 {
                    factors.clone()
                } else {
                    // CONVERSION: rope factors are held F32, one table per layer kind.
                    factors.to_dtype(crate::tensor::DType::F32)?
                };
                let inv_factors = factors_f32.recip()?.unsqueeze(0)?;
                let freqs = crate::inference::model::rope::inverse_frequencies(
                    effective_rope_dim,
                    rope_base,
                );
                let freqs = Tensor::new(freqs, device)?.unsqueeze(0)?;
                Some(freqs.broadcast_mul(&inv_factors)?)
            } else {
                None
            }
        } else {
            None
        },
        n_head: config.n_head,
        n_kv_head: n_kv_head_layer,
        head_dim,
        sliding_window: layer_window,
        prefill_mask_window: if config.swa_period.is_some() || config.swa_pattern.is_some() {
            layer_window
        } else {
            config.sliding_window
        },
        rope_dim,
        rope_rows: None,
        rope_base,
        attention_scale: config.attention_scale,
        attn_softcap: config.attn_logit_softcapping.map(|c| c as f32),
        alibi_slopes: config
            .max_alibi_bias
            .map(|b| alibi_slopes(config.n_head, b)),
        residual_scale: config.residual_scale,
        flags,
        hyper,
        sparse,
        ngram,
        sinkhorn: None,
    };
    // A layer that selects tokens reads its history from the one cache the selection reads.
    #[cfg(feature = "gpu")]
    if layer.sparse.is_some() {
        layer.quant_kv = None;
        // Its one cache is unquantised, and on a card that cache holds half-width values.
        layer.kv_f16 = device.is_cuda();
        // Where the card's kernels serve it, the indexer keeps its pooled keys on the card too,
        // and the half-width cache is allocated at its starting size.
        if layer.indexed_on_card() {
            layer.kv_cache.preallocate(
                layer.n_kv_head,
                layer.head_dim,
                crate::tensor::DType::F16,
                device,
            )?;
            if let Some(sparse) = layer.sparse.as_mut() {
                sparse.attach_card(device, layer.kv_cache.max_seq_len_padded())?;
            }
        }
    }
    // A layer of a model whose layers share their keys keeps its norm weights.
    layer.fold_key_scale(config.shared_kv_layers > 0)?;
    Ok(layer)
}

/// The part of an AWQ projection a tensor-parallel rank holds. The weights and zero points pack
/// eight outputs to a word, so a share of the outputs starts and ends on a multiple of eight; a
/// share of the inputs starts and ends on a multiple of the group size, which is what one row of
/// scales and zero points covers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum AwqSlice {
    Whole,
    /// `(first, count)` outputs.
    Outputs(usize, usize),
    /// `(first, count)` inputs.
    Inputs(usize, usize),
}

/// The packed weights, zero points and scales of one AWQ projection, on the host, cut to `slice`.
/// `qweight` is `[k, n / 8]`, `qzeros` `[k / group, n / 8]` and `scales` `[k / group, n]`.
pub(super) fn awq_slice(
    qweight: &Tensor,
    qzeros: &Tensor,
    scales: &Tensor,
    group_size: usize,
    slice: AwqSlice,
) -> Result<(Tensor, Tensor, Tensor)> {
    let aligned = |what: &str, (first, count): (usize, usize), unit: usize| {
        if first % unit != 0 || count % unit != 0 {
            crate::tensor::bail!("{what} {first}+{count} do not fall on blocks of {unit}");
        }
        Ok(())
    };
    match slice {
        AwqSlice::Whole => Ok((qweight.clone(), qzeros.clone(), scales.clone())),
        AwqSlice::Outputs(first, count) => {
            aligned("outputs", (first, count), 8)?;
            Ok((
                qweight.narrow(1, first / 8, count / 8)?.contiguous()?,
                qzeros.narrow(1, first / 8, count / 8)?.contiguous()?,
                scales.narrow(1, first, count)?.contiguous()?,
            ))
        }
        AwqSlice::Inputs(first, count) => {
            aligned("inputs", (first, count), group_size)?;
            Ok((
                qweight.narrow(0, first, count)?.contiguous()?,
                qzeros
                    .narrow(0, first / group_size, count / group_size)?
                    .contiguous()?,
                scales
                    .narrow(0, first / group_size, count / group_size)?
                    .contiguous()?,
            ))
        }
    }
}

/// What rank `rank` of a tensor-parallel group holds of one AWQ layer: its query heads, its
/// key and value heads and its rows of the feed-forward, as `(first, count)` of the full
/// projections' outputs.
#[derive(Clone, Copy, Debug)]
pub(super) struct AwqShare {
    pub q: (usize, usize),
    pub kv: (usize, usize),
    pub ffn: (usize, usize),
}

impl AwqShare {
    fn of(layout: &TpLayout, rank: usize, head_dim: usize) -> Self {
        let (kv_from, ffn_from, _) = layout.offsets(rank);
        Self {
            q: (
                kv_from * layout.group * head_dim,
                layout.kv[rank] * layout.group * head_dim,
            ),
            kv: (kv_from * head_dim, layout.kv[rank] * head_dim),
            ffn: (ffn_from, layout.ffn.get(rank).copied().unwrap_or(0)),
        }
    }
}

/// What AWQ layer `layer` holds in host memory of its own once built on the host: its packed
/// projections as `format` blocks, every other tensor held F32.
fn awq_host_layer_bytes(
    st: &crate::tensor::safetensors::MmapedSafetensors,
    layer: usize,
    format: crate::tensor::quantized::GgmlDType,
) -> u64 {
    let prefix = format!("model.layers.{layer}.");
    let blocks = |values: usize| (values / format.block_size() * format.type_size()) as u64;
    st.names()
        .into_iter()
        .filter(|name| name.starts_with(&prefix))
        .map(|name| {
            let values: usize = st.shape_of(name).map_or(0, |d| d.iter().product());
            if name.ends_with(".qweight") {
                // Each stored word packs the codes of 8 outputs.
                blocks(values * crate::inference::load::awq::PACK)
            } else if name.ends_with(".qzeros") || name.ends_with(".scales") {
                0
            } else {
                (values * DType::F32.size_in_bytes()) as u64
            }
        })
        .sum()
}

/// The bytes of the copies AWQ layer `layer`'s projections, held as `format` blocks on the host,
/// build for their host GEMMs.
fn awq_host_copy_bytes(
    st: &crate::tensor::safetensors::MmapedSafetensors,
    layer: usize,
    format: crate::tensor::quantized::GgmlDType,
) -> u64 {
    let prefix = format!("model.layers.{layer}.");
    st.names()
        .into_iter()
        .filter(|name| name.starts_with(&prefix) && name.ends_with(".qweight"))
        .map(|name| {
            let words: usize = st.shape_of(name).map_or(0, |d| d.iter().product());
            // Each stored word packs the codes of 8 outputs.
            crate::tensor::quantized::QKernelMatMul::host_copy_bytes(
                format,
                words * crate::inference::load::awq::PACK,
            )
        })
        .sum()
}

/// The AWQ projections `projs` of block `prefix`, fused along their outputs into one host
/// weight of `format` blocks, one of `host_block_format`'s.
///
/// The packed codes are read from the mapping and written once into the blocks.
/// The host holds no other copy of them.
fn host_awq_blocks(
    st: &crate::tensor::safetensors::MmapedSafetensors,
    prefix: &str,
    projs: &[&str],
    group_size: usize,
    format: crate::tensor::quantized::GgmlDType,
) -> Result<QMatMul> {
    use crate::inference::load::awq::{write_block_rows, StoredAwq};
    let mut parts = Vec::with_capacity(projs.len());
    let mut inputs = None;
    let mut stored = 0u64;
    for proj in projs {
        let name = |what: &str| format!("{prefix}.{proj}.{what}");
        let (qweight, dims, wtype) = st.stored_bytes(&name("qweight"))?;
        let (qzeros, _, ztype) = st.stored_bytes(&name("qzeros"))?;
        let (scales, sdims, stype) = st.stored_bytes(&name("scales"))?;
        if wtype != DType::I32 || ztype != DType::I32 || dims.len() != 2 || sdims.len() != 2 {
            crate::tensor::bail!("{prefix}.{proj} is not packed as AWQ stores it");
        }
        // CONVERSION: AWQ scales are held F16, the width the AWQ kernels read.
        let scales: Vec<half::f16> = match stype {
            DType::F16 => scales
                .chunks_exact(2)
                .map(|c| half::f16::from_le_bytes([c[0], c[1]]))
                .collect(),
            DType::BF16 => scales
                .chunks_exact(2)
                .map(|c| half::f16::from_f32(half::bf16::from_le_bytes([c[0], c[1]]).to_f32()))
                .collect(),
            DType::F32 => scales
                .chunks_exact(4)
                .map(|c| half::f16::from_f32(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                .collect(),
            other => crate::tensor::bail!("{prefix}.{proj}: AWQ scales in {other}"),
        };
        stored += (qweight.len() + qzeros.len() + scales.len() * stype.size_in_bytes()) as u64;
        match inputs {
            Some(k) if k != dims[0] => {
                crate::tensor::bail!(
                    "{prefix}: fused projections read {k} and {} inputs",
                    dims[0]
                )
            }
            _ => inputs = Some(dims[0]),
        }
        parts.push(StoredAwq {
            qweight,
            qzeros,
            scales,
            n: sdims[1],
        });
    }
    let k = inputs.ok_or_else(|| crate::tensor::Error::msg("no projection to read"))?;
    let rows: usize = parts.iter().map(|part| part.n).sum();
    // CONVERSION: AWQ codes into host blocks the host kernels read.
    let blocks = QTensor::host_filled(format, vec![rows, k], |out| {
        write_block_rows(&parts, k, group_size, format, out).map_err(crate::tensor::Error::msg)
    })?;
    let class = if projs.iter().all(|proj| proj.starts_with("mlp.")) {
        "ffn"
    } else {
        "attention"
    };
    crate::tensor::conversion::record_kept(
        class,
        "awq_int4",
        format.gguf_name(),
        stored,
        (rows * k / format.block_size() * format.type_size()) as u64,
        "AWQ codes held as host blocks",
    );
    QMatMul::from_qtensor(blocks)
}

/// The quantised cache a card layer holds its keys and values in, in the configured format.
///
/// `None` on the host, for the `Off` format, for a layer that `eligible` excludes, and for a head
/// shape the quantised kernels are not instantiated for.
/// A failed allocation is `None` too: the layer then decodes from its F-dtype cache.
#[cfg(feature = "gpu")]
fn quantised_kv_cache(
    config: &GenericTransformerConfig,
    device: &Device,
    n_kv_head: usize,
    head_dim: usize,
    eligible: bool,
) -> Option<crate::inference::cache::quant_kv::QuantKv> {
    use crate::inference::cache::quant_kv::QuantKv;
    use crate::inference::engine::llm_engine::KvQuant;
    let shape_supported = crate::inference::cache::kv_core::kv_shape_supported(
        head_dim,
        config.n_head / n_kv_head.max(1),
    );
    if !(device.is_cuda() && shape_supported && eligible) {
        return None;
    }
    let max_seq = config.effective_max_context();
    let built = match config.kv_quant {
        KvQuant::Q8 => {
            crate::inference::cache::q8_kv::Q8KvCache::new(max_seq, n_kv_head, head_dim, device)
                .map(QuantKv::Q8)
        }
        KvQuant::Q4 => {
            crate::inference::cache::q4_kv::Q4KvCache::new(max_seq, n_kv_head, head_dim, device)
                .map(QuantKv::Q4)
        }
        KvQuant::Off => return None,
    };
    match built {
        Ok(c) => Some(c),
        Err(e) => {
            tracing::warn!(
                "{:?} KV cache alloc failed for layer (device={:?}): {e}; \
                 decoding will fall back to the F-dtype KV cache",
                config.kv_quant,
                device
            );
            None
        }
    }
}

/// Build one `GenericTransformerLayer` from an AWQ checkpoint. Dense
/// Qwen2/Qwen3/Mistral: separate q/k/v (so the GGUF-byte APQ fast path gates off
/// and `standard_attention` - which works with any `QMatMul` - runs), f16 norms,
/// F32 biases. All CUDA-graph buffers None; KV cache is F16 SpecKvCache
/// (kv_quant=Off for this first cut).
fn build_awq_layer(
    st: &crate::tensor::safetensors::MmapedSafetensors,
    layer_idx: usize,
    device: &Device,
    config: &GenericTransformerConfig,
    flags: Arc<GenericLayerFlags>,
    cos: &Tensor,
    sin: &Tensor,
    group_size: usize,
    keep_free: usize,
    share: Option<&AwqShare>,
    host_form: crate::tensor::quantized::GgmlDType,
) -> Result<GenericTransformerLayer> {
    use crate::inference::generic_transformer::projection::AwqWeight;
    let eps = config.rms_norm_eps;
    let p = format!("model.layers.{layer_idx}");

    // One AWQ projection -> QMatMul::Awq. k = in (qweight rows), n = out (scales cols). A
    // tensor-parallel share cuts the projection to `slice` on the host first.
    // A host layer holds its projections in host blocks, read from the mapping.
    let on_host = matches!(device, Device::Cpu) && share.is_none();
    let load_awq = |proj: &str, slice: AwqSlice| -> Result<QMatMul> {
        if on_host {
            return host_awq_blocks(st, &p, &[proj], group_size, host_form);
        }
        // Force contiguous, offset-0 device buffers - the AWQ kernels take raw
        // `as_cuda_slice`s and assume a packed layout from the buffer start.
        let (qweight, qzeros, scales) = if slice == AwqSlice::Whole {
            (
                st.load(&format!("{p}.{proj}.qweight"), device)?
                    .contiguous()?,
                st.load(&format!("{p}.{proj}.qzeros"), device)?
                    .contiguous()?,
                st.load(&format!("{p}.{proj}.scales"), device)?
                    // CONVERSION: AWQ scales are held F16, the width the AWQ kernels read.
                    .to_dtype(DType::F16)?
                    .contiguous()?,
            )
        } else {
            let host = Device::Cpu;
            let (w, z, s) = awq_slice(
                &st.load(&format!("{p}.{proj}.qweight"), &host)?,
                &st.load(&format!("{p}.{proj}.qzeros"), &host)?,
                // CONVERSION: AWQ scales are held F16, the width the AWQ kernels read.
                &st.load(&format!("{p}.{proj}.scales"), &host)?
                    .to_dtype(DType::F16)?,
                group_size,
                slice,
            )?;
            (
                w.to_device(device)?,
                z.to_device(device)?,
                s.to_device(device)?,
            )
        };
        let k = qweight.dim(0)?;
        let n = scales.dim(1)?;
        Ok(QMatMul::from_awq(
            AwqWeight {
                qweight,
                qzeros,
                scales,
                bias: None,
                k,
                n,
                group_size,
                repacked: std::sync::OnceLock::new(),
                marlin: std::sync::OnceLock::new(),
                host: std::sync::OnceLock::new(),
            },
            keep_free,
        ))
    };
    // Raw AWQ tensors (for fusion via cat along the output dim).
    let load_raw = |proj: &str| -> Result<(Tensor, Tensor, Tensor)> {
        let qweight = st
            .load(&format!("{p}.{proj}.qweight"), device)?
            .contiguous()?;
        let qzeros = st
            .load(&format!("{p}.{proj}.qzeros"), device)?
            .contiguous()?;
        let scales = st
            .load(&format!("{p}.{proj}.scales"), device)?
            // CONVERSION: AWQ scales are held F16, the width the AWQ kernels read.
            .to_dtype(DType::F16)?
            .contiguous()?;
        Ok((qweight, qzeros, scales))
    };
    // Fuse several projections (same K, same group_size) along the output dim
    // into ONE AwqWeight - qweight/qzeros are [K|K/gs, N/8] (cat dim 1), scales
    // [K/gs, N] (cat dim 1). One GEMV + one launch instead of N.
    let fuse_awq = |projs: &[(&str, AwqSlice)]| -> Result<QMatMul> {
        if on_host {
            let names: Vec<&str> = projs.iter().map(|(proj, _)| *proj).collect();
            return host_awq_blocks(st, &p, &names, group_size, host_form);
        }
        // Concatenate on the host: there is no i32 concat CUDA kernel (cat on i32
        // device tensors -> "named symbol not found"). Load each shard to CPU, cat,
        // then move the fused tensor to the device once.
        let load_cpu = |proj: &str, slice: AwqSlice| -> Result<(Tensor, Tensor, Tensor)> {
            let w = st.load(&format!("{p}.{proj}.qweight"), &Device::Cpu)?;
            let z = st.load(&format!("{p}.{proj}.qzeros"), &Device::Cpu)?;
            let s = st
                .load(&format!("{p}.{proj}.scales"), &Device::Cpu)?
                // CONVERSION: AWQ scales are held F16, the width the AWQ kernels read.
                .to_dtype(DType::F16)?;
            awq_slice(&w, &z, &s, group_size, slice)
        };
        let mut qws = Vec::new();
        let mut qzs = Vec::new();
        let mut scs = Vec::new();
        for (pr, slice) in projs {
            let (w, z, s) = load_cpu(pr, *slice)?;
            qws.push(w);
            qzs.push(z);
            scs.push(s);
        }
        // MEMORY: bounded by the fused projection of 1 layer.
        let qweight = Tensor::cat(&qws.iter().collect::<Vec<_>>(), 1)?
            .contiguous()?
            .to_device(device)?;
        let qzeros = Tensor::cat(&qzs.iter().collect::<Vec<_>>(), 1)?
            .contiguous()?
            .to_device(device)?;
        let scales = Tensor::cat(&scs.iter().collect::<Vec<_>>(), 1)?
            .contiguous()?
            .to_device(device)?;
        let k = qweight.dim(0)?;
        let n = scales.dim(1)?;
        Ok(QMatMul::from_awq(
            AwqWeight {
                qweight,
                qzeros,
                scales,
                bias: None,
                k,
                n,
                group_size,
                repacked: std::sync::OnceLock::new(),
                marlin: std::sync::OnceLock::new(),
                host: std::sync::OnceLock::new(),
            },
            keep_free,
        ))
    };
    let _ = &load_raw;
    // Optional bias -> F32 on device.
    let load_bias = |proj: &str, range: Option<(usize, usize)>| -> Result<Option<Tensor>> {
        match st.load(&format!("{p}.{proj}.bias"), device) {
            // CONVERSION: a bias is a small vector held F32.
            Ok(t) => {
                let t = t.to_dtype(DType::F32)?;
                match range {
                    Some((first, count)) => Ok(Some(t.narrow(0, first, count)?.contiguous()?)),
                    None => Ok(Some(t)),
                }
            }
            Err(_) => Ok(None),
        }
    };
    // The outputs of q, of k and v, of the feed-forward, and the inputs of the projections that
    // read them back, for this rank of a tensor-parallel group, or the whole of each.
    let out_slice = |range: Option<(usize, usize)>| match range {
        Some((first, count)) => AwqSlice::Outputs(first, count),
        None => AwqSlice::Whole,
    };
    let in_slice = |range: Option<(usize, usize)>| match range {
        Some((first, count)) => AwqSlice::Inputs(first, count),
        None => AwqSlice::Whole,
    };
    let (q_range, kv_range, ffn_range) = (
        share.map(|s| s.q),
        share.map(|s| s.kv),
        share.map(|s| s.ffn),
    );
    let load_norm = |name: &str| -> Result<RmsNorm> {
        let w = st
            .load(&format!("{p}.{name}"), device)?
            // CONVERSION: a norm scale is a small vector held F32.
            .to_dtype(DType::F32)?;
        Ok(RmsNorm::from_tensor(w, eps))
    };

    // -- Fused QKV -> routes decode through the APQ fast path (fused norm+RoPE+cast
    //    + Q8 attention), eliminating 2 GEMV launches/layer. The per-head q/k norms are
    //    applied to the fused projection by that path, so a model with them fuses too.
    let fuse_qkv = true;
    let (attn_q, attn_k, attn_v, attn_qkv, attn_q_bias, attn_k_bias, attn_v_bias, attn_qkv_bias);
    if fuse_qkv {
        attn_qkv = Some(fuse_awq(&[
            ("self_attn.q_proj", out_slice(q_range)),
            ("self_attn.k_proj", out_slice(kv_range)),
            ("self_attn.v_proj", out_slice(kv_range)),
        ])?);
        (attn_q, attn_k, attn_v) = (None, None, None);
        // Fused bias = q||k||v (or None if absent).
        let qb = load_bias("self_attn.q_proj", q_range)?;
        attn_qkv_bias = match (
            &qb,
            load_bias("self_attn.k_proj", kv_range)?,
            load_bias("self_attn.v_proj", kv_range)?,
        ) {
            // MEMORY: bounded by the 3 bias vectors of 1 layer.
            (Some(q), Some(k), Some(v)) => Some(Tensor::cat(&[q, &k, &v], 0)?.contiguous()?),
            _ => None,
        };
        (attn_q_bias, attn_k_bias, attn_v_bias) = (None, None, None);
    } else {
        attn_q = Some(load_awq("self_attn.q_proj", out_slice(q_range))?);
        attn_k = Some(load_awq("self_attn.k_proj", out_slice(kv_range))?);
        attn_v = Some(load_awq("self_attn.v_proj", out_slice(kv_range))?);
        attn_qkv = None;
        attn_qkv_bias = None;
        attn_q_bias = load_bias("self_attn.q_proj", q_range)?;
        attn_k_bias = load_bias("self_attn.k_proj", kv_range)?;
        attn_v_bias = load_bias("self_attn.v_proj", kv_range)?;
    }
    let attn_output = load_awq("self_attn.o_proj", in_slice(q_range))?;
    let (attn_q_norm, attn_k_norm) = if flags.has_qk_norm {
        (
            Some(load_norm("self_attn.q_norm.weight")?),
            Some(load_norm("self_attn.k_norm.weight")?),
        )
    } else {
        (None, None)
    };
    let ffn_gate: Option<QMatMul> = None;
    let ffn_up = fuse_awq(&[
        ("mlp.gate_proj", out_slice(ffn_range)),
        ("mlp.up_proj", out_slice(ffn_range)),
    ])?;
    let ffn_down = load_awq("mlp.down_proj", in_slice(ffn_range))?;
    let attn_norm = WeightedNorm::Rms(load_norm("input_layernorm.weight")?);
    let ffn_norm = Some(WeightedNorm::Rms(load_norm(
        "post_attention_layernorm.weight",
    )?));

    let head_dim = config.head_dim;
    let cos = if cos.device().same_device(device) {
        cos.clone()
    } else {
        cos.to_device(device)?
    };
    let sin = if sin.device().same_device(device) {
        sin.clone()
    } else {
        sin.to_device(device)?
    };

    let mut layer = GenericTransformerLayer {
        tp_shards: Vec::new(),
        tp_comms: None,
        mixer: super::mixer::Mixer::Attention,
        has_ffn: true,
        geodesic: None,
        attn_gate: None,
        attn_q,
        attn_k,
        attn_v,
        attn_qkv,
        attn_q_bias,
        attn_k_bias,
        attn_v_bias,
        attn_qkv_bias,
        attn_q_norm,
        attn_k_norm,
        attn_v_norm_ones: None,
        attn_output,
        attn_output_bias: None,
        attn_sinks: None,
        attn_sinks_host: None,
        attn_layer_scale: None,
        ffn_layer_scale: None,
        attn_norm,
        attn_norm_weight_f32: None,
        post_attn_norm: None,
        ffn_gate,
        ffn_up,
        ffn_up_bias: None,
        ffn_down,
        ffn_down_bias: None,
        moe: None,
        pre_ffw_norm_2: None,
        post_ffw_norm_1: None,
        post_ffw_norm_2: None,
        embedding_length_for_moe: config.embedding_length,
        ffn_norm,
        ffn_norm_weight: None,
        ffn_norm_eps: eps as f32,
        post_ffn_norm: None,
        ple_inp_gate: None,
        ple_proj: None,
        ple_post_norm: None,
        ple_output_scale: None,
        context: None,
        kv_tier: None,
        kv_cache: SpecKvCache::new(
            config
                .effective_max_context()
                .max(512)
                .min(crate::inference::cache::KV_WORKING_WINDOW_TOKENS),
        ),
        cpu_q8_kv: None,
        host_q8_kv: !matches!(
            config.kv_quant,
            crate::inference::engine::llm_engine::KvQuant::Off
        ),
        // A load that keeps values at the model's width keeps no F16 store on the host.
        host_f16_kv: narrows(),
        cpu_f16_kv: None,
        cpu_decode_arena: None,
        cpu_norm_cache: None,
        #[cfg(feature = "gpu")]
        quant_kv: quantised_kv_cache(config, device, config.n_kv_head, head_dim, true),
        populate_dual_kv: false,
        key_scaled: false,
        kv_f16: false,
        padded_mask: None,
        graph_q_buffer: None,
        graph_rope_cos: None,
        graph_rope_sin: None,
        graph_kv_pos: None,
        graph_pos_i32: None,
        graph_attn_qk_buffer: None,
        graph_attn_out_buffer: None,
        graph_attn_proj_buffer: None,
        graph_ffn_up_buffer: None,
        graph_ffn_activated_buffer: None,
        graph_ffn_down_buffer: None,
        graph_phi2_merge_buffer: None,
        graph_ffn_up_concat_buffer: None,
        graph_post_ffn_norm_buffer: None,
        graph_ple_gate_buffer: None,
        graph_ple_gelu_buffer: None,
        graph_ple_proj_buffer: None,
        graph_ple_final_buffer: None,
        graph_post_attn_norm_buffer: None,
        graph_x_norm_ffn_buffer: None,
        graph_x_norm_attn_buffer: None,
        graph_ple_input_buffer: None,
        graph_ngram_rows: None,
        spec: None,
        spec_record: false,
        donor_rows: None,
        kv_only: false,
        graph_kv_cap: None,
        verify_pos_i32: None,
        verify_rope_cos: None,
        verify_rope_sin: None,
        verify_ngram_rows: None,
        verify_keep: None,
        graph_attn_mask_added_buffer: None,
        graph_attn_softmax_buffer: None,
        graph_ffn_gate_out: None,
        graph_x_out_scaled: None,
        graph_attn_scaled_buffer: None,
        graph_alive_tensors: Vec::new(),
        cos,
        sin,
        rope_freq_factors: None,
        rope_factored_freqs: None,
        n_head: config.n_head,
        n_kv_head: config.n_kv_head,
        head_dim,
        sliding_window: None,
        prefill_mask_window: config.sliding_window,
        rope_dim: 0,
        rope_rows: None,
        rope_base: config.rope_freq_base,
        no_rope: false,
        attention_scale: config.attention_scale,
        attn_softcap: config.attn_logit_softcapping.map(|c| c as f32),
        alibi_slopes: config
            .max_alibi_bias
            .map(|b| alibi_slopes(config.n_head, b)),
        residual_scale: config.residual_scale,
        flags,
        hyper: None,
        sparse: None,
        ngram: None,
        sinkhorn: None,
    };
    layer.fold_key_scale(false)?;
    Ok(layer)
}
impl GenericHeteroTransformer {
    /// Load from GGUF with per-layer device assignment driven by `plan`.
    pub fn from_gguf(
        content: gguf_file::Content,
        mmap_bytes: &[u8],
        cuda_devices: &HashMap<usize, Device>,
        plan: &HeteroPlan,
    ) -> Result<Self> {
        Self::from_gguf_with_kv_quant(
            content,
            mmap_bytes,
            cuda_devices,
            plan,
            crate::inference::engine::llm_engine::KvQuant::Off,
            None,
        )
    }

    /// [`Self::from_gguf_placed`] with the embedding table on the plan's card when the plan
    /// runs on one card, else on the host.
    pub fn from_gguf_with_kv_quant(
        content: gguf_file::Content,
        mmap_bytes: &[u8],
        cuda_devices: &HashMap<usize, Device>,
        plan: &HeteroPlan,
        kv_quant: crate::inference::engine::llm_engine::KvQuant,
        max_kv_seq_len: Option<usize>,
    ) -> Result<Self> {
        Self::from_gguf_placed(
            content,
            mmap_bytes,
            cuda_devices,
            plan,
            kv_quant,
            max_kv_seq_len,
            crate::inference::place::ladder::on_one_card(plan),
            false,
        )
    }

    /// Load from GGUF with every layer on the device `plan` gives it, the output head on the
    /// last card a layer runs on, and the embedding table on the first layer's card when
    /// `stem_on_card` says the plan holds room for it there, else on the host. Nothing is
    /// placed by reading the cards: a card that runs out of memory fails the load, and the
    /// caller's ladder places it again.
    pub fn from_gguf_placed(
        content: gguf_file::Content,
        mmap_bytes: &[u8],
        cuda_devices: &HashMap<usize, Device>,
        plan: &HeteroPlan,
        kv_quant: crate::inference::engine::llm_engine::KvQuant,
        max_kv_seq_len: Option<usize>,
        stem_on_card: bool,
        draft_resident: bool,
    ) -> Result<Self> {
        // One file: a part of a set is refused rather than built from the blocks this file
        // happens to carry. A set is read as one model through `from_split_gguf`.
        super::config::refuse_a_split_part(&content)?;
        let mut content = content;
        super::merged::list_merged_matrices(&mut content)?;
        let source = TensorSource::one(&content, mmap_bytes);
        Self::from_gguf_source(
            &content,
            source,
            cuda_devices,
            plan,
            kv_quant,
            max_kv_seq_len,
            stem_on_card,
            draft_resident,
        )
    }

    /// A split set read as one model: the header is the union of the parts and every tensor is
    /// read from the part that carries it, so a set loads as the merged file would.
    pub fn from_split_gguf(
        split: &crate::tensor::quantized::gguf_source::SplitGguf,
        cuda_devices: &HashMap<usize, Device>,
        plan: &HeteroPlan,
        kv_quant: crate::inference::engine::llm_engine::KvQuant,
        max_kv_seq_len: Option<usize>,
        stem_on_card: bool,
        draft_resident: bool,
    ) -> Result<Self> {
        let content = split.merged_content();
        let source = TensorSource::of_split(split);
        Self::from_gguf_source(
            &content,
            source,
            cuda_devices,
            plan,
            kv_quant,
            max_kv_seq_len,
            stem_on_card,
            draft_resident,
        )
    }

    /// A dense safetensors checkpoint read as one model, its tensors in their stored width.
    pub fn from_dense_checkpoint(
        ck: &super::dense::DenseCheckpoint,
        cuda_devices: &HashMap<usize, Device>,
        plan: &HeteroPlan,
        kv_quant: crate::inference::engine::llm_engine::KvQuant,
        max_kv_seq_len: Option<usize>,
        stem_on_card: bool,
        draft_resident: bool,
    ) -> Result<Self> {
        Self::from_gguf_source(
            &ck.content,
            TensorSource::of_dense(ck),
            cuda_devices,
            plan,
            kv_quant,
            max_kv_seq_len,
            stem_on_card,
            draft_resident,
        )
    }

    /// The load itself: `content` is the header the model is read from - one file's, or a set's
    /// union - and `source` says where each tensor's bytes are.
    /// The draft head around its built `layer`: the projections that fuse an embedding with a
    /// hidden state and the mixer that collapses the layer's streams, read from the source.
    fn load_draft_head(
        source: &TensorSource<'_>,
        mut layer: GenericTransformerLayer,
        layer_dev: LayerDevice,
        cuda_devices: &HashMap<usize, Device>,
        config: &GenericTransformerConfig,
    ) -> Result<super::draft_head::DraftHead> {
        // The head attends to every token of its cache, not to the blocks its indexer would keep:
        // its guess reads the whole context the model's own layers selected from.
        #[cfg(feature = "gpu")]
        {
            let (tokens, head_dim) = (layer.kv_cache.max_seq_len_padded(), layer.head_dim);
            let served = crate::inference::moe_cuda::grouped_attention_serves(
                head_dim,
                layer.n_head,
                layer.n_kv_head,
            );
            if let Some(sparse) = layer.sparse.as_mut().filter(|_| served) {
                sparse.keep_every_token(tokens, head_dim)?;
            }
        }
        let dev = match &layer_dev {
            LayerDevice::Cuda(i) => cuda_devices.get(i).cloned().unwrap_or(Device::Cpu),
            LayerDevice::Cpu => Device::Cpu,
        };
        // MEMORY: bounded by 1 norm vector.
        // CONVERSION: norm scales are small vectors held F32 on the head's device.
        let dense = |name: &str| -> Result<Tensor> {
            source
                .read(name, &Device::Cpu)?
                .dequantize(&Device::Cpu)?
                .to_device(&dev)
        };
        let matrix = |name: &str| -> Result<QMatMul> {
            super::wide::load_matrix(source.read(name, &Device::Cpu)?, &dev)
        };
        let dim = config.embedding_length;
        let eps = config.rms_norm_eps;
        // A next-token layer: one projection of the normed embedding and hidden state side by
        // side, cut here into its two halves.
        let nextn = format!("blk.{}.nextn", config.n_layers);
        if source.info(&format!("{nextn}.eh_proj.weight")).is_some() {
            // MEMORY: bounded by 1 weight of the draft layer.
            // CONVERSION: the joint projection is read F32 on the host and cut by columns.
            let joint = source
                .read(&format!("{nextn}.eh_proj.weight"), &Device::Cpu)?
                .dequantize(&Device::Cpu)?
                .to_dtype(crate::tensor::DType::F32)?;
            if joint.dims() != [dim, 2 * dim] {
                crate::tensor::bail!(
                    "{nextn}.eh_proj.weight is {:?}, [{dim}, {}] wanted",
                    joint.dims(),
                    2 * dim
                );
            }
            // CONVERSION: each half is held F32, as the joint projection was read.
            let half = |from: usize| -> Result<QMatMul> {
                let w = joint.narrow(1, from, dim)?.contiguous()?;
                super::wide::load_matrix(
                    QTensor::quantize_onto(
                        &w,
                        crate::tensor::quantized::GgmlDType::F32,
                        &Device::Cpu,
                    )?,
                    &dev,
                )
            };
            // CONVERSION: the norm scales are held F32.
            let norm = |name: &str| -> Result<RmsNorm> {
                Ok(RmsNorm::from_tensor(
                    dense(name)?.to_dtype(crate::tensor::DType::F32)?,
                    eps,
                ))
            };
            return Ok(super::draft_head::DraftHead {
                layer,
                layer_dev,
                norm_embedding: norm(&format!("{nextn}.enorm.weight"))?,
                // CONVERSION: the scale of the hidden state's norm is held F32.
                hidden_gamma: dense(&format!("{nextn}.hnorm.weight"))?
                    .to_dtype(crate::tensor::DType::F32)?,
                fc_embedding: half(0)?,
                fc_hidden: half(dim)?,
                mixer: None,
                next_token: Some(super::draft_head::NextTokenNorms {
                    model: norm("output_norm.weight")?,
                    own: norm(&format!("{nextn}.shared_head_norm.weight"))?,
                }),
                streams: 1,
                dim,
                eps,
                len: 0,
                committed: 0,
                carried: None,
                fit: (0, 0),
                indexer_mark: None,
                vocab: None,
                #[cfg(feature = "gpu")]
                step: None,
            });
        }
        let hyper = config.hyper.ok_or_else(|| {
            crate::tensor::Error::msg("a draft head needs a wide residual".to_string())
        })?;
        Ok(super::draft_head::DraftHead {
            layer,
            layer_dev,
            norm_embedding: RmsNorm::from_tensor(dense("mtp.pre_fc_norm_embedding.weight")?, eps),
            // CONVERSION: the scale of the hidden state's norm is held F32, as the wide residual is.
            hidden_gamma: dense("mtp.pre_fc_norm_hidden.weight")?
                .to_dtype(crate::tensor::DType::F32)?,
            fc_embedding: matrix("mtp.fc_embedding.weight")?,
            fc_hidden: matrix("mtp.fc_hidden.weight")?,
            mixer: Some(super::hyper::HyperMixer::new(
                dense("mtp.out_hc_norm.weight")?,
                source.read("mtp.out_hc_down.weight", &Device::Cpu)?,
                source.read("mtp.out_hc_up.weight", &Device::Cpu)?,
                None,
                hyper.streams,
                dim,
                eps,
            )?),
            next_token: None,
            streams: hyper.streams,
            dim,
            eps,
            len: 0,
            committed: 0,
            carried: None,
            fit: (0, 0),
            indexer_mark: None,
            vocab: None,
            #[cfg(feature = "gpu")]
            step: None,
        })
    }

    fn from_gguf_source(
        content: &gguf_file::Content,
        source: TensorSource<'_>,
        cuda_devices: &HashMap<usize, Device>,
        plan: &HeteroPlan,
        kv_quant: crate::inference::engine::llm_engine::KvQuant,
        max_kv_seq_len: Option<usize>,
        _stem_on_card: bool,
        draft_resident: bool,
    ) -> Result<Self> {
        let arch = content
            .metadata
            .get("general.architecture")
            .and_then(|v| v.to_string().ok().map(std::string::ToString::to_string))
            .unwrap_or_else(|| "unknown".to_string());

        info!(
            "GenericHeteroTransformer::from_gguf arch={arch}, plan={} segments, kv_quant={:?}",
            plan.segments.len(),
            kv_quant
        );
        // A file whose residual mixes through Sinkhorn projections is built by its own layer
        // reader.
        // Its blocks hold no dense attention and no dense feed-forward for the loop below.
        if super::wide_sparse_config::WideSparseMeta::claims(content) {
            return Self::from_wide_sparse(content, &source, plan, kv_quant, max_kv_seq_len);
        }
        let free_before: HashMap<usize, u64> = cuda_devices
            .iter()
            .map(|(&i, d)| (i, crate::inference::place::expert_cache::free_now(d)))
            .collect();
        let _ldt = std::time::Instant::now();
        macro_rules! ldt { ($($a:tt)*) => { info!("[load] {:>7.2}s  {}", _ldt.elapsed().as_secs_f32(), format!($($a)*)); } }

        let mut cfg = GenericTransformerConfig::from_gguf(content, &arch)?;
        cfg.kv_quant = kv_quant;
        // The rows of a dense checkpoint pair each rotary lane with the one half a head away;
        // adjacent pairing belongs to GGUF files, whose converter reorders the rows of the
        // architectures that use it.
        if source.hf_rows {
            cfg.flags.use_rope_i = source.adjacent_rope;
        }
        // The class of a dense checkpoint says the GELU of its ungated feed-forward.
        cfg.flags.erf_gelu = source.dense.is_some_and(|ck| ck.erf_gelu);
        // Cap the per-layer Q8/Q4 KV allocation at the user's configured
        // context_length when supplied - otherwise GGUF's native
        // (often 128K/256K) eagerly allocates gigabytes that may OOM.
        if let Some(n) = max_kv_seq_len {
            cfg.max_q8_seq_len = n;
        }
        // The caches of the layers a Vulkan device runs are allocated at the window the model
        // may reach; a window that does not fit beside the weights spills the cache into host
        // memory, and every token then reads it across the bus.
        #[cfg(feature = "vulkan")]
        if let Some(fit) = vulkan_context_fit(&cfg, content, plan) {
            if fit < cfg.max_q8_seq_len {
                info!(
                    "vulkan: the cache window is cut from {} to {fit} tokens to fit beside the weights",
                    cfg.max_q8_seq_len
                );
                cfg.max_q8_seq_len = fit;
            }
        }
        let weights = CheckpointWeights::of(content);
        cfg.flags.float_format = float_projection_format(
            float_weights(),
            plan,
            &weights,
            crate::inference::place::layer_executor::host_spill_budget_bytes(),
        );
        // A float checkpoint kept as stored names the format its built layers run in, once built.
        let kept_float = weights.float.filter(|_| cfg.flags.float_format.is_none());
        if let Some(stored) = weights.float {
            match (cfg.flags.float_format, float_weights()) {
                (None, _) => {}
                (Some(run), choice) => info!(
                    "float projections run as {} (feed-forward output {}): stored {} {}",
                    run.gguf_name(),
                    ffn_down_format(run).gguf_name(),
                    stored.gguf_name(),
                    match choice {
                        FloatWeights::FourBit => "is rebuilt in four bits by the fidelity level",
                        _ => "does not fit",
                    }
                ),
            }
        }
        let config = Arc::new(cfg);
        let flags = Arc::new(config.flags.clone());
        let n_layers = config.n_layers;

        // -- 1. Load embeddings --------------------------
        // The table sits on the first layer's card when the plan made room for it there:
        // every token's lookup then stays on the card instead of crossing from the host.
        // The embed-lookup callsites read `embeddings.device()` and cast the
        // ids to it, so this is the only switch.
        let first_card = plan.segments.first().and_then(|seg| match seg.kind {
            DeviceKind::Cuda(idx) => cuda_devices.get(&idx).cloned(),
            _ => None,
        });
        // A dense checkpoint whose layout reads no token table is fed by embeddings alone.
        // It gets a table of 1 zero row, which no lookup reads.
        let emb_qt = match source.dense.is_some_and(|ck| !ck.has_token_table) {
            true => QTensor::from_ggml_bytes(
                crate::tensor::quantized::GgmlDType::F32,
                &vec![0u8; config.embedding_length * std::mem::size_of::<f32>()],
                vec![1, config.embedding_length],
                &Device::Cpu,
            )?,
            false => source.read("token_embd.weight", &Device::Cpu)?,
        };
        // The table stays in the file's format and each lookup decodes the rows it needs:
        // resident cost is the mapping, and the residual stream is still F32.
        let emb_table_bytes = emb_qt.shape().elem_count() as u64
            * emb_qt.dtype().type_size() as u64
            / emb_qt.dtype().block_size() as u64;
        let emb_device = Device::Cpu;
        // A table in a format the card decodes also goes to every card of the plan, where a token's row is decoded
        // by one launch: the lookup of a decoded token and of a draft leaves the host.
        let emb_qt = Arc::new(emb_qt);
        let mut embed_cards = Vec::new();
        #[cfg(feature = "gpu")]
        let decodes = crate::inference::moe_cuda::embed_rows_decodes(emb_qt.dtype());
        #[cfg(not(feature = "gpu"))]
        let decodes = false;
        if decodes {
            let mut seen = std::collections::HashSet::new();
            for seg in &plan.segments {
                let DeviceKind::Cuda(idx) = seg.kind else {
                    continue;
                };
                let Some(card) = cuda_devices.get(&idx) else {
                    continue;
                };
                if !seen.insert(idx) {
                    continue;
                }
                // A float table is large: it goes to a card that keeps at least as much
                // room as the table takes.
                #[cfg(feature = "gpu")]
                if !crate::inference::moe_cuda::embed_table_fits(idx, emb_table_bytes) {
                    continue;
                }
                let host = emb_qt.native_qtensor().clone();
                match crate::tensor::quantized::QTensor::from_native(host, card) {
                    Ok(on_card) => embed_cards.push(Arc::new(on_card)),
                    Err(e) => warn!("the embedding table stays off card {idx}: {e}"),
                }
            }
        }
        let embeddings = Embedding::from_stored(emb_qt)?;
        // The learned table of absolute positions, F32 on the host.
        let position_embd = match config.learned_positions {
            true => Some(
                source
                    .read("position_embd.weight", &Device::Cpu)?
                    // MEMORY: bounded by 1 weight, the table of positions.
                    // CONVERSION: the table is added to the F32 residual stream.
                    .dequantize(&Device::Cpu)?
                    .to_dtype(DType::F32)?,
            ),
            false => None,
        };
        info!(
            "✅ Loaded embeddings: vocab={}, dim={} ({} MB stored, decoded per lookup on {:?})",
            config.vocab_size,
            config.embedding_length,
            emb_table_bytes / (1024 * 1024),
            emb_device
        );
        ldt!(
            "embeddings loaded ({} MB, {:?})",
            emb_table_bytes / (1024 * 1024),
            emb_device
        );

        // -- 2. Load output norm + output projection on CPU ----------------
        // LFM2 files name the final norm `token_embd_norm`; it is read under that name only
        // when the file carries no `output_norm`.
        // A wide-residual file has none: its final mixer is the output norm, so the plain one
        // is a placeholder the forward never reads.
        // A dense checkpoint whose layout reads no final norm has none: its output is its last
        // block's.
        // A file whose header sets `final_norm` false has none either.
        let header_final_norm = content
            .metadata
            .get(&format!("{}.final_norm", config.arch))
            .and_then(|v| v.to_bool().ok());
        let no_final_norm =
            source.dense.is_some_and(|ck| !ck.has_final_norm) || header_final_norm == Some(false);
        let norm_weight_cpu = if (config.hyper.is_some() || no_final_norm)
            && !content.tensor_infos.contains_key("output_norm.weight")
        {
            Tensor::ones(
                config.embedding_length,
                crate::tensor::DType::F32,
                &Device::Cpu,
            )?
        } else {
            let norm_qt = match source.read("output_norm.weight", &Device::Cpu) {
                Ok(qt) => qt,
                Err(e) => match content.tensor_infos.contains_key("token_embd_norm.weight") {
                    true => source.read("token_embd_norm.weight", &Device::Cpu)?,
                    false => return Err(e),
                },
            };
            // MEMORY: bounded by 1 norm vector.
            // CONVERSION: norm scales, biases and gates are small vectors, held F32 whatever the file stores.
            norm_qt.dequantize(&Device::Cpu)?
        };
        // Phi2/GPT-NeoX use full LayerNorm: `output_norm.bias` exists.
        let output_norm_bias_cpu = source
            .read_opt("output_norm.bias", &Device::Cpu)
            .ok()
            .flatten()
            // MEMORY: bounded by 1 norm bias vector.
            // CONVERSION: a norm bias is a small vector, held F32 whatever the file stores.
            .and_then(|qt| qt.dequantize(&Device::Cpu).ok());
        let output_norm = match &output_norm_bias_cpu {
            None if no_final_norm => WeightedNorm::Identity(norm_weight_cpu.clone()),
            Some(bias) => WeightedNorm::Layer(LayerNorm::new(
                norm_weight_cpu.clone(),
                Some(bias.clone()),
                config.rms_norm_eps as f32,
            )),
            None if flags.layer_norm => WeightedNorm::Layer(LayerNorm::new_no_bias(
                norm_weight_cpu.clone(),
                config.rms_norm_eps,
            )),
            None => WeightedNorm::Rms(RmsNorm::from_tensor(
                norm_weight_cpu.clone(),
                config.rms_norm_eps,
            )),
        };

        // Per-vocabulary logit bias. The reference adds it as the last step of the
        // phi2 graph; without it the residual stream stays exact and the top of the
        // distribution is still reordered, which reads as a coherent answer to a
        // different question.
        let output_bias = source
            .read_opt("output.bias", &Device::Cpu)
            .ok()
            .flatten()
            // MEMORY: bounded by 1 bias vector of the vocabulary.
            // CONVERSION: norm scales, biases and gates are small vectors, held F32 whatever the file stores.
            .and_then(|qt| qt.dequantize(&Device::Cpu).ok());
        // A checkpoint whose layout reads no head gives the model none.
        // Its forward gives the normed rows and no logits.
        let headless = source.dense.is_some_and(|ck| !ck.has_head);
        // A file without `output.weight` ties its head to the embedding table.
        // The head is read once the card copy is decided, and the host copy only if needed.
        let output_weight_name = match (headless, source.info("output.weight").is_some()) {
            (true, _) => None,
            (false, true) => Some("output.weight"),
            (false, false) => Some("token_embd.weight"),
        };
        info!("✅ Loaded output norm on CPU");

        // -- 2b. Load PLE globals (Gemma4) - optional ---------------------
        // Per-layer input embeddings are a model-wide table plus a projection. A file whose
        // `per_layer_token_embd` is a hashed gather table has no projection, and is read by
        // row elsewhere: it must not be expanded here.
        let ple_dim = if content
            .tensor_infos
            .contains_key("per_layer_model_proj.weight")
        {
            meta_u32(content, &config.arch, "embedding_length_per_layer_input").unwrap_or(0)
                as usize
        } else {
            0
        };
        // The per-layer token table is `vocab x (layers * ple_dim)`: the largest tensor of a
        // model that has one. It stays in the file's format and each lookup decodes its rows.
        let ple_token_embd: Option<Embedding> = if ple_dim > 0 {
            match source.read_opt("per_layer_token_embd.weight", &Device::Cpu) {
                Ok(None) => None,
                Ok(Some(qt)) => match Embedding::from_stored(Arc::new(qt)) {
                    Ok(e) => {
                        tracing::info!("PLE: per-layer token table kept in the stored format");
                        Some(e)
                    }
                    Err(e) => {
                        warn!("PLE token table unusable: {e}");
                        None
                    }
                },
                Err(e) => {
                    warn!("PLE tensor read failed: {e}");
                    None
                }
            }
        } else {
            None
        };
        // Load PLE projection on the first layer's card when there is one - every prefill runs
        // a [batch*seq, hidden] @ [hidden, n_layers*ple_dim] matmul through
        // `ple_model_proj.forward(hidden_2d)`. On a CPU device that becomes
        // a 28+ GFLOPS dequantize-then-matmul at 1k-token prefill, dominating
        // the whole forward and forcing a synchronous device->host copy of
        // the residual stream every prompt. Loading on CUDA flips it to the
        // tensor-core fast_mmq path. Fall back to CPU only when no GPU.
        let ple_dev = first_card.clone().unwrap_or(Device::Cpu);
        let ple_model_proj = if ple_dim > 0 {
            source
                .read_opt("per_layer_model_proj.weight", &ple_dev)
                .ok()
                .flatten()
                .map(crate::tensor::quantized::QMatMul::from_qtensor)
                .transpose()?
        } else {
            None
        };
        let ple_proj_norm = if ple_dim > 0 {
            source
                .read_opt("per_layer_proj_norm.weight", &ple_dev)
                .ok()
                .flatten()
                .map(|qt| RmsNorm::from_qtensor(qt, config.rms_norm_eps))
                .transpose()?
        } else {
            None
        };
        if ple_dim > 0 {
            info!(
                "✅ Loaded PLE globals: ple_dim={}, token_embd={}, model_proj={}, norm={}",
                ple_dim,
                ple_token_embd.is_some(),
                ple_model_proj.is_some(),
                ple_proj_norm.is_some()
            );
        }

        // -- 2c. Load rope_freqs (Gemma4 proportional RoPE for global layers) --
        let rope_freq_factors = source
            .read_opt("rope_freqs.weight", &Device::Cpu)
            .ok()
            .flatten()
            // MEMORY: bounded by 1 vector of frequency factors.
            // CONVERSION: norm scales, biases and gates are small vectors, held F32 whatever the file stores.
            .and_then(|qt| qt.dequantize(&Device::Cpu).ok());
        if rope_freq_factors.is_some() {
            info!("✅ Loaded rope_freqs.weight for proportional RoPE");
        }

        // -- 3. Precompute RoPE tables per device --------------------------
        // Use rope_dim for partial RoPE models; else full head_dim
        let rope_precompute_dim = config
            .rope_dim
            .filter(|&d| d > 0 && d < config.head_dim)
            .unwrap_or(config.head_dim);
        // Size the RoPE table to the model's KV window (never smaller than the default
        // 16384) so a prompt filling the whole context can't overflow it at prefill.
        let rope_table_len = config
            .effective_max_context()
            .max(crate::inference::generic_transformer::rope::ROPE_TABLE_SEQ_LEN);
        let (cos_cpu, sin_cpu) =
            crate::inference::generic_transformer::rope::precomput_freqs_cis_scaled(
                rope_precompute_dim,
                config.rope_freq_base,
                config.yarn,
                config.rope_linear,
                rope_table_len,
                &Device::Cpu,
            )?;
        let mut rope_cache: HashMap<String, (Tensor, Tensor)> = HashMap::new();
        rope_cache.insert("cpu".into(), (cos_cpu.clone(), sin_cpu.clone()));

        // A RoPE table on each card the plan runs a layer on, and on no other: a cached
        // table pins its card's context.
        let planned_cuda: std::collections::HashSet<usize> = plan
            .segments
            .iter()
            .filter_map(|seg| match seg.kind {
                DeviceKind::Cuda(i) => Some(i),
                _ => None,
            })
            .chain(plan.tp_cards.iter().flatten().map(|c| c.index))
            .collect();
        for (&idx, dev) in cuda_devices.iter() {
            if !planned_cuda.contains(&idx) {
                continue;
            }
            // Vacant-slot form: the body uses ?, so or_insert_with can't propagate it.
            if let std::collections::hash_map::Entry::Vacant(slot) =
                rope_cache.entry(format!("cuda_{idx}"))
            {
                let cos = cos_cpu.to_device(dev)?;
                let sin = sin_cpu.to_device(dev)?;
                slot.insert((cos, sin));
            }
        }

        // Wait for those uploads before anything reads them.
        //
        // The host-to-device copy is issued on the stream and returns before it lands, while
        // `cos_cpu`/`sin_cpu` are ordinary host buffers that die at the end of this function.
        // Nothing here forced the copy to finish first, so the table a layer reads could be
        // whatever the allocator had already handed to someone else - and every layer's
        // attention reads it, which is why the damage showed as a hidden state that was NaN
        // from the first block rather than as an error.
        //
        // A machine that copies faster than it loads never loses that race, which is why this
        // stayed invisible where it was developed and appeared on a slower one. Paid once per
        // load, not on any hot path.
        #[cfg(feature = "gpu")]
        for dev in cuda_devices.values() {
            if let Ok(cd) = dev.as_cuda_device() {
                cd.synchronize()?;
            }
        }

        crate::inference::place::device_probe::debug_vram_by_card("after RoPE precompute");
        // -- 4. Flatten plan to per-layer device assignment ----------------
        let layer_devices: Vec<(usize, DeviceKind)> = plan
            .segments
            .iter()
            .flat_map(|seg| (seg.layer_start..seg.layer_end).map(move |i| (i, seg.kind)))
            .collect();
        // The plan places the whole stack, or one node's share of it: the layers it names are
        // the only ones read, and the output head is read only by the share that ends the stack.
        let (share_start, share_end) = plan.range();
        assert!(
            share_end <= n_layers && layer_devices.len() == share_end - share_start,
            "plan covers {} layers but model has {}",
            layer_devices.len(),
            n_layers
        );

        // Host-RAM admission. The planner already measures MemAvailable, subtracts
        // its safety headroom and carries the result in the CPU segment's
        // `free_memory_bytes` - and nothing read it. The field had three writers
        // and no reader, so a spill was bounded by nothing: a model too large for
        // the cards planned as much host memory as it liked and the machine went
        // to swap, which is the failure this was written to prevent.
        //
        // Refusing here is the point. A load that cannot fit must fail while it is
        // still a load; once the pages are dirtied the box is already unusable and
        // no later cascade can take them back.
        {
            let cpu_layers = layer_devices
                .iter()
                .filter(|(_, k)| matches!(k, DeviceKind::Cpu))
                .count();
            if cpu_layers > 0 {
                // What must be resident is what the process owns; the tensors it views stay in
                // the page cache, which the kernel reclaims, and are read from the file when
                // they are not there.
                let (want, mapped) = layer_devices
                    .iter()
                    .enumerate()
                    .filter(|(_, (_, k))| matches!(k, DeviceKind::Cpu))
                    .map(|(l, _)| source.host_layer_bytes_held(l, config.flags.float_format))
                    .fold((0u64, 0u64), |a, b| (a.0 + b.0, a.1 + b.1));
                let budget = plan
                    .segments
                    .iter()
                    .find(|s| matches!(s.kind, DeviceKind::Cpu))
                    .map(|s| s.free_memory_bytes)
                    .unwrap_or(0);
                if !host_spill_fits(want, budget) {
                    return Err(crate::tensor::Error::msg(format!(
                        "host memory: this placement spills {} layers to the host, about {:.1} GB, \
                         and only {:.1} GB is available after the safety margin. Refusing rather \
                         than swapping the machine.",
                        cpu_layers, want as f64 / 1e9, budget as f64 / 1e9)));
                }
                info!(
                    "🧠 host spill admitted: {} layers, {:.1} GB owned of {:.1} GB available, {:.1} GB read from the mapping",
                    cpu_layers,
                    want as f64 / 1e9,
                    budget as f64 / 1e9,
                    mapped as f64 / 1e9
                );
                if budget > 0 && mapped > budget {
                    warn!(
                        "host layers read {:.1} GB from the mapping and the host has {:.1} GB: \
                         the pages the decode touches are read back from the file",
                        mapped as f64 / 1e9,
                        budget as f64 / 1e9
                    );
                }
            }
        }

        // A draft head the model ships beside its layers stands as one more layer after the last,
        // on the device the output head runs on. The loops below build it like any other; it is
        // set apart once built.
        //
        // A next-token block stored in the file is read as a head of 1 stream.
        // A model with a wide residual leaves it unread.
        let draft_kind = (plan.holds_head()
            && (content.tensor_infos.contains_key("mtp.fc_embedding.weight")
                || (config.hyper.is_none()
                    && content
                        .tensor_infos
                        .contains_key(&format!("blk.{n_layers}.nextn.eh_proj.weight")))))
        .then(|| layer_devices.last().map(|&(_, kind)| kind))
        .flatten();
        let mut layer_devices = layer_devices;
        if let Some(kind) = draft_kind {
            layer_devices.push((n_layers, kind));
        }

        // -- 5. Phase 1: GGUF tensor loading -----------------------------
        // Multi-GPU: sequential loading (CUDA contexts require one GPU per thread)
        // Single-GPU: parallel via rayon (safe with one CUDA context)
        let multi_gpu = cuda_devices.len() > 1;
        info!(
            "📋 Loading {} layers {} (multi_gpu={})",
            n_layers,
            if multi_gpu {
                "sequentially"
            } else {
                "in parallel"
            },
            multi_gpu
        );
        let f = &flags;
        let ti = &content.tensor_infos;

        // A layer split across cards is read on the host and each share goes to its own card;
        // the whole layer is never on one card.
        let split_plan = plan.tp_cards.as_ref().is_some_and(|c| c.len() > 1);
        let load_layer = |idx: usize,
                          dk: DeviceKind,
                          on_host: bool|
         -> crate::tensor::Result<RawGenericLayer> {
            let prefix = format!("blk.{idx}");
            let weight_dev = match dk {
                DeviceKind::Cuda(gpu_idx) if !on_host => {
                    cuda_devices.get(&gpu_idx).unwrap_or(&Device::Cpu)
                }
                _ => &Device::Cpu,
            };

            macro_rules! req {
                ($name:expr) => {
                    source.read($name, weight_dev)
                };
            }
            // The weights the layer build fuses into one buffer are read on the host, where the
            // fusion reads them, so the card receives the fused buffer alone. Read onto the
            // card, each would be read back, fused and freed, leaving holes in the pool between
            // the buffers that stay, which the driver then counts as taken.
            use crate::tensor::quantized::GgmlDType;
            let fused_on_host = |names: &[String], formats: &dyn Fn(GgmlDType) -> bool| -> bool {
                weight_dev.is_cuda()
                    && names.iter().all(|n| ti.contains_key(n))
                    && names.windows(2).all(|w| {
                        let (a, b) = (&ti[&w[0]], &ti[&w[1]]);
                        a.ggml_dtype == b.ggml_dtype
                            && a.shape.dims().get(1) == b.shape.dims().get(1)
                    })
                    && formats(ti[&names[0]].ggml_dtype)
            };
            let attn_names: Vec<String> = ["attn_q", "attn_k", "attn_v"]
                .iter()
                .map(|t| format!("{prefix}.{t}.weight"))
                .collect();
            let qkv_dev = match !config.attn_output_gate
                && fused_on_host(&attn_names, &|d| {
                    !matches!(d, GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16)
                }) {
                true => &Device::Cpu,
                false => weight_dev,
            };
            let ffn_names: Vec<String> = ["ffn_gate", "ffn_up"]
                .iter()
                .map(|t| format!("{prefix}.{t}.weight"))
                .collect();
            let ffn_dev = match fused_on_host(&ffn_names, &|d| {
                matches!(
                    d,
                    GgmlDType::Q4K
                        | GgmlDType::Q5K
                        | GgmlDType::Q6K
                        | GgmlDType::Q8_0
                        | GgmlDType::Q4_0
                )
            }) && ti[&ffn_names[0]].shape.dims()
                == ti[&ffn_names[1]].shape.dims()
            {
                true => &Device::Cpu,
                false => weight_dev,
            };
            // Biases and norms always on CPU
            macro_rules! opt_cpu {
                ($name:expr) => {
                    source.read_opt($name, &Device::Cpu)
                };
            }
            macro_rules! req_cpu {
                ($name:expr) => {
                    source.read($name, &Device::Cpu)
                };
            }
            // A tiny Q8 weight for a projection field the layer never runs.
            let placeholder = || -> crate::tensor::Result<QTensor> {
                // MEMORY: bounded by 1 placeholder of 32 by 32 values.
                let z =
                    Tensor::zeros_on((32usize, 32usize), crate::tensor::DType::F32, weight_dev)?;
                // CONVERSION: a 32 by 32 placeholder for a projection field the layer never runs.
                QTensor::quantize_onto(&z, crate::tensor::quantized::GgmlDType::Q8_0, weight_dev)
            };
            // A weight the host reads is read in place when the checkpoint stores it as fp8
            // tiles: the raw layer holds a placeholder, and the weight stands in `mapped`.
            let mut mapped = RawMapped::default();
            let in_place = |name: &str,
                            dev: &Device|
             -> crate::tensor::Result<
                Option<Vec<crate::tensor::blockscaled::fp8::Fp8Weight>>,
            > {
                match dev.runs_as_card() {
                    true => Ok(None),
                    false => source.fp8_in_place(name),
                }
            };
            macro_rules! mapped_or {
                ($stem:expr, $name:expr, $dev:expr, $read:expr) => {{
                    let name: String = $name;
                    match in_place(&name, $dev)? {
                        Some(mut w) if w.len() == 1 => {
                            mapped.one.insert(
                                $stem,
                                crate::tensor::blockscaled::projection::Projection::Fp8(
                                    std::sync::Arc::new(w.remove(0)),
                                ),
                            );
                            placeholder()
                        }
                        _ => $read(&name),
                    }
                }};
            }

            let mixer_kind = super::mixer::layer_mixer_kind(content, idx);
            let attends = mixer_kind == super::mixer::MixerKind::Attention;
            // A card layer that stores its keys quantised and has no K norm folds the key scale
            // into its Q and K projections.
            // It reads them on the host to fold them.
            let card_layer = matches!(dk, DeviceKind::Cuda(i) if cuda_devices.contains_key(&i));
            let computing_card = matches!(dk, DeviceKind::Cuda(i) if cuda_devices.get(&i).is_some_and(Device::is_cuda));
            let fold_keys = card_layer
                && attends
                && !f.fused_qkv
                && !f.has_attn_sinks
                && !config.attn_output_gate
                && config.shared_kv_layers == 0
                && config.kv_quant != crate::inference::engine::llm_engine::KvQuant::Off
                && !ti.contains_key(&format!("{prefix}.attn_k_norm.weight"));
            let qk_dev = match fold_keys {
                true => &Device::Cpu,
                false => qkv_dev,
            };
            let has_ffn = super::mixer::layer_has_ffn(content, idx);
            // A block that holds the tail of a mixer and not its head is incomplete, not a block
            // without a mixer.
            if mixer_kind == super::mixer::MixerKind::Absent {
                const TAILS: [&str; 5] = [
                    "attn_output.weight",
                    "attn_out.weight",
                    "attn_q_norm.weight",
                    "ssm_out.weight",
                    "shortconv.out_proj.weight",
                ];
                if let Some(tail) = TAILS
                    .iter()
                    .find(|t| ti.contains_key(&format!("{prefix}.{t}")))
                {
                    return Err(crate::tensor::Error::msg(format!(
                        "{prefix} holds {tail} and no projection to feed it: the block's mixer is incomplete"
                    )));
                }
            }
            // A block that turns its residual along its sphere holds the 4 turns and no norm
            // ahead of its sublayers.
            let geodesic = match ti.contains_key(&format!("{prefix}.{}", GEODESIC_TENSORS[0])) {
                true => {
                    let mut turns = Vec::with_capacity(GEODESIC_TENSORS.len());
                    for stem in GEODESIC_TENSORS {
                        turns.push(source.read(&format!("{prefix}.{stem}"), &Device::Cpu)?);
                    }
                    Some(turns)
                }
                false => None,
            };
            // Attention
            let mut attn_gate = None;
            let (attn_q, attn_k, attn_v, attn_qkv) = if !attends {
                (None, None, None, None)
            } else if f.fused_qkv {
                let qkv = req!(&format!("{prefix}.attn_qkv.weight"))?;
                (None, None, None, Some(qkv))
            } else {
                let q = source.read(&format!("{prefix}.attn_q.weight"), qk_dev)?;
                let q = match config.attn_output_gate {
                    true => {
                        let (q, gate) = split_q_gate(q, config.n_head, weight_dev)?;
                        attn_gate = Some(gate);
                        q
                    }
                    false => q,
                };
                // A layer that reads another's keys and values may carry no projection of
                // its own.
                let shared = config.shared_kv_layers > 0
                    && idx >= config.n_layers.saturating_sub(config.shared_kv_layers);
                let k = match shared {
                    true => source.read_opt(&format!("{prefix}.attn_k.weight"), weight_dev)?,
                    false => Some(source.read(&format!("{prefix}.attn_k.weight"), qk_dev)?),
                };
                // Gemma4 26B Global layers omit attn_v and reuse attn_k
                // as V (AttentionKEqV pattern). Use opt-load for V.
                let v = source.read_opt(&format!("{prefix}.attn_v.weight"), qkv_dev)?;
                (Some(q), k, v, None)
            };

            // Detect per-layer Q output dim from GGUF tensor shape.
            // In GGUF, QMatMul output dim = last dim of stored shape.
            // Gemma4 has per-layer head_dim (SWA=256, full=512).
            // Q output dim: the loader reverses GGUF dims, so the FIRST dim
            // in the reference Shape is the output dim (last GGUF dim).
            let q_out_dim = if attends && !f.fused_qkv {
                ti.get(&format!("{prefix}.attn_q.weight"))
                    .map(|info| info.shape.dims()[0] / if attn_gate.is_some() { 2 } else { 1 })
            } else {
                None // fused QKV uses config head_dim
            };
            let k_out_dim = if attends && !f.fused_qkv {
                ti.get(&format!("{prefix}.attn_k.weight"))
                    .map(|info| info.shape.dims()[0])
            } else {
                None
            };

            let attn_output_stem = attn_output_name(content);
            let (attn_output, mixer) = match mixer_kind {
                super::mixer::MixerKind::Attention => (
                    mapped_or!(
                        "attn_output",
                        format!("{prefix}.{attn_output_stem}.weight"),
                        weight_dev,
                        |n: &str| source.read(n, weight_dev)
                    )?,
                    RawMixer::Attention,
                ),
                super::mixer::MixerKind::ShortConv => (
                    req!(&format!("{prefix}.shortconv.out_proj.weight"))?,
                    RawMixer::ShortConv {
                        in_proj: req!(&format!("{prefix}.shortconv.in_proj.weight"))?,
                        conv: req_cpu!(&format!("{prefix}.shortconv.conv.weight"))?,
                    },
                ),
                super::mixer::MixerKind::DeltaNet => {
                    let tail = match ti.contains_key(&format!("{prefix}.ssm_ba.weight")) {
                        true => vec!["ssm_ba"],
                        false => vec!["ssm_alpha", "ssm_beta"],
                    };
                    let mut proj = Vec::with_capacity(4);
                    for stem in ["attn_qkv", "attn_gate"].into_iter().chain(tail) {
                        proj.push(req!(&format!("{prefix}.{stem}.weight"))?);
                    }
                    // The dt bias is stored bare or as a `.bias`.
                    let dt_bias = match ti.contains_key(&format!("{prefix}.ssm_dt")) {
                        true => req_cpu!(&format!("{prefix}.ssm_dt"))?,
                        false => req_cpu!(&format!("{prefix}.ssm_dt.bias"))?,
                    };
                    (
                        req!(&format!("{prefix}.ssm_out.weight"))?,
                        RawMixer::DeltaNet {
                            proj,
                            conv_w: req_cpu!(&format!("{prefix}.ssm_conv1d.weight"))?,
                            a: req_cpu!(&format!("{prefix}.ssm_a"))?,
                            dt_bias,
                            norm: req_cpu!(&format!("{prefix}.ssm_norm.weight"))?,
                        },
                    )
                }
                super::mixer::MixerKind::Ssm => (
                    req!(&format!("{prefix}.ssm_out.weight"))?,
                    RawMixer::Ssm {
                        in_proj: req!(&format!("{prefix}.ssm_in.weight"))?,
                        conv_w: req_cpu!(&format!("{prefix}.ssm_conv1d.weight"))?,
                        conv_b: opt_cpu!(&format!("{prefix}.ssm_conv1d.bias"))?,
                        a: req_cpu!(&format!("{prefix}.ssm_a"))?,
                        d: req_cpu!(&format!("{prefix}.ssm_d"))?,
                        dt_bias: req_cpu!(&format!("{prefix}.ssm_dt.bias"))?,
                        norm: req_cpu!(&format!("{prefix}.ssm_norm.weight"))?,
                    },
                ),
                // A feed-forward block alone: its output projection is never read, so a tiny
                // placeholder stands in for the non-optional field.
                super::mixer::MixerKind::Mla => {
                    // A layer runs an indexer when its file lists the tensors, and the header
                    // says which layers do.
                    let runs_indexer =
                        ti.contains_key(&format!("{prefix}.indexer.attn_q_b.weight"));
                    // The draft layer after the model's own lies past the header's list.
                    if let Some(index) = config
                        .mla
                        .as_ref()
                        .and_then(|m| m.index.as_ref())
                        .filter(|i| idx < i.full.len())
                    {
                        if index.full.get(idx).copied() != Some(runs_indexer) {
                            return Err(crate::tensor::Error::msg(format!(
                                "{prefix}: the header says the layer {} an indexer and the file {}",
                                if index.full.get(idx).copied() == Some(true) {
                                    "runs"
                                } else {
                                    "reuses"
                                },
                                if runs_indexer {
                                    "has its tensors"
                                } else {
                                    "has none"
                                },
                            )));
                        }
                    }
                    // A weight and its bias, both present or both absent.
                    let opt_pair = |stem: &str| -> crate::tensor::Result<Option<(QTensor, QTensor)>> {
                        match opt_cpu!(&format!("{prefix}.{stem}.weight"))? {
                            Some(w) => Ok(Some((w, req_cpu!(&format!("{prefix}.{stem}.bias"))?))),
                            None => Ok(None),
                        }
                    };
                    // The mixer runs on the host: its projections are read there, in place when
                    // the checkpoint stores them as fp8 tiles.
                    macro_rules! host_mapped_or {
                        ($stem:literal) => {
                            mapped_or!(
                                $stem,
                                format!("{prefix}.{}.weight", $stem),
                                &Device::Cpu,
                                |n: &str| source.read(n, &Device::Cpu)
                            )
                        };
                    }
                    let indexer = match runs_indexer {
                        true => Some(RawSparseIndexer {
                            wq_b: host_mapped_or!("indexer.attn_q_b")?,
                            wk: req_cpu!(&format!("{prefix}.indexer.attn_k.weight"))?,
                            k_norm_w: req_cpu!(&format!("{prefix}.indexer.k_norm.weight"))?,
                            k_norm_b: req_cpu!(&format!("{prefix}.indexer.k_norm.bias"))?,
                            proj: req_cpu!(&format!("{prefix}.indexer.proj.weight"))?,
                            q_norm: opt_pair("indexer.q_norm")?,
                            q_scale: opt_pair("indexer.ssmax")?,
                        }),
                        false => None,
                    };
                    let lists = |tail: &str| ti.contains_key(&format!("{prefix}.{tail}.weight"));
                    // The query in 1 step, or through a normalised low-rank factor.
                    let query = match lists("attn_q") {
                        true => RawMlaQuery::Direct(host_mapped_or!("attn_q")?),
                        false => RawMlaQuery::Factored {
                            q_a: host_mapped_or!("attn_q_a")?,
                            q_a_norm: req_cpu!(&format!("{prefix}.attn_q_a_norm.weight"))?,
                            q_b: host_mapped_or!("attn_q_b")?,
                        },
                    };
                    // A layer that reads another's latent rows projects none of its own.
                    let kv_a = match lists("attn_kv_a_mqa") {
                        true => Some((
                            host_mapped_or!("attn_kv_a_mqa")?,
                            req_cpu!(&format!("{prefix}.attn_kv_a_norm.weight"))?,
                        )),
                        false => None,
                    };
                    (
                        mapped_or!(
                            "attn_output",
                            format!("{prefix}.{attn_output_stem}.weight"),
                            weight_dev,
                            |n: &str| source.read(n, weight_dev)
                        )?,
                        RawMixer::Mla {
                            query,
                            kv_a,
                            kv_b: match lists("attn_kv_b") {
                                true => {
                                    RawKvB::Joined(req_cpu!(&format!("{prefix}.attn_kv_b.weight"))?)
                                }
                                false => RawKvB::Split {
                                    k_b: req_cpu!(&format!("{prefix}.attn_k_b.weight"))?,
                                    v_b: req_cpu!(&format!("{prefix}.attn_v_b.weight"))?,
                                },
                            },
                            q_scale: opt_pair("attn_ssmax")?,
                            indexer,
                        },
                    )
                }
                super::mixer::MixerKind::Absent => (placeholder()?, RawMixer::Absent),
                // The family of these layers builds them with its Sinkhorn residual, before
                // this loop.
                super::mixer::MixerKind::LatentMqa => {
                    return Err(crate::tensor::Error::msg(format!(
                        "{prefix}: a latent attention over 1 key head is built with its wide residual"
                    )))
                }
                // The mixer runs on the host: its tensors are read there.
                super::mixer::MixerKind::Mamba3 => {
                    let mut tensors = Vec::with_capacity(MAMBA3_TENSORS.len());
                    for (stem, name, _) in MAMBA3_TENSORS {
                        tensors.push((name, req_cpu!(&format!("{prefix}.{stem}"))?));
                    }
                    (
                        req!(&format!("{prefix}.{attn_output_stem}.weight"))?,
                        RawMixer::Mamba3 {
                            tensors,
                            settings: super::mamba3::Mamba3Settings {
                                norm_eps: config.rms_norm_eps as f32,
                                zero_centered_gamma: gains_are_offsets(content, &config.arch),
                            },
                        },
                    )
                }
                super::mixer::MixerKind::Dragon => {
                    let mut tensors = Vec::with_capacity(DRAGON_TENSORS.len());
                    for (stem, name, _) in DRAGON_TENSORS {
                        if let Some(t) = opt_cpu!(&format!("{prefix}.{stem}"))? {
                            tensors.push((name, t));
                        }
                    }
                    (
                        req!(&format!("{prefix}.{attn_output_stem}.weight"))?,
                        RawMixer::Dragon {
                            tensors,
                            settings: dragon_settings(content, &config, idx),
                        },
                    )
                }
                super::mixer::MixerKind::DiffAttention => {
                    let mut tensors = Vec::with_capacity(DIFF_ATTENTION_TENSORS.len());
                    for (stem, name, _) in DIFF_ATTENTION_TENSORS {
                        if let Some(t) = opt_cpu!(&format!("{prefix}.{stem}"))? {
                            tensors.push((name, t));
                        }
                    }
                    let (settings, gate) = diff_attention_settings(content, &config, &prefix)?;
                    (
                        req!(&format!("{prefix}.{attn_output_stem}.weight"))?,
                        RawMixer::DiffAttention {
                            tensors,
                            settings,
                            gate,
                        },
                    )
                }
            };
            // Phi2: attn_output bias
            let attn_output_bias_qt = if attends && f.has_attn_output_bias {
                opt_cpu!(&format!("{prefix}.{attn_output_stem}.bias"))?
            } else {
                None
            };
            let attn_layer_scale_qt = opt_cpu!(&format!("{prefix}.attn_layer_scale.weight"))?;
            let ffn_layer_scale_qt = opt_cpu!(&format!("{prefix}.ffn_layer_scale.weight"))?;
            let attn_sinks_qt = if attends && f.has_attn_sinks {
                let name = attn_sinks_name(content, idx).ok_or_else(|| {
                    crate::tensor::Error::msg(format!("missing tensor: {prefix}.attn_sinks"))
                })?;
                Some(req_cpu!(&name)?)
            } else {
                None
            };

            // Optional biases (Qwen2) - always CPU (small tensors)
            let (attn_q_bias, attn_k_bias, attn_v_bias) = if attends && f.has_qkv_bias {
                let bq = opt_cpu!(&format!("{prefix}.attn_q.bias"))?;
                let bk = opt_cpu!(&format!("{prefix}.attn_k.bias"))?;
                let bv = opt_cpu!(&format!("{prefix}.attn_v.bias"))?;
                match (bq, opt_cpu!(&format!("{prefix}.attn_qkv.bias"))?) {
                    // A fused projection carries one bias: the query's, the key's and the
                    // value's in turn.
                    (None, Some(fused)) => {
                        split_fused_bias(&fused, config.n_head * config.head_dim)?
                    }
                    (bq, _) => (bq, bk, bv),
                }
            } else {
                (None, None, None)
            };

            // QK norms (Gemma3) - always CPU
            let (attn_q_norm_qt, attn_k_norm_qt) = if attends && f.has_qk_norm {
                let qn = opt_cpu!(&format!("{prefix}.attn_q_norm.weight"))?;
                let kn = opt_cpu!(&format!("{prefix}.attn_k_norm.weight"))?;
                (qn, kn)
            } else {
                (None, None)
            };

            // Norms - always CPU. attn_norm is OPTIONAL: post-norm-only archs
            // (OLMo2) have no pre-norm -> None here -> Identity pre-norm at build.
            let attn_norm_qt = opt_cpu!(&format!("{prefix}.attn_norm.weight"))?;
            let attn_norm_bias_qt = if f.layer_norm_with_bias {
                opt_cpu!(&format!("{prefix}.attn_norm.bias"))?
            } else {
                None
            };
            let post_attn_norm_qt = if f.has_post_attn_norm {
                opt_cpu!(&format!("{prefix}.post_attention_norm.weight"))?
            } else {
                None
            };
            let ffn_norm_qt = if !has_ffn || geodesic.is_some() {
                None
            } else if mixer_kind == super::mixer::MixerKind::Absent {
                // A block that is a feed-forward alone normalises its input with its one norm.
                Some(req_cpu!(&format!("{prefix}.attn_norm.weight"))?)
            } else if config.hyper.is_some() {
                None
            } else if f.parallel_attn {
                // A block that runs attention and the feed-forward side by side may norm the
                // feed-forward's input on its own.
                opt_cpu!(&format!("{prefix}.{}.weight", config.ffn_norm_stem))?
            } else if f.has_post_ffn_norm {
                // OLMo2 post-norm-only: pre-ffn-norm absent -> Identity at build.
                opt_cpu!(&format!("{prefix}.ffn_norm.weight"))?
            } else {
                Some(req_cpu!(&format!(
                    "{prefix}.{}.weight",
                    config.ffn_norm_stem
                ))?)
            };
            // A feed-forward norm read under the stem the file names carries a bias when it is a
            // full LayerNorm.
            let ffn_norm_bias_qt = match (&ffn_norm_qt, f.layer_norm_with_bias) {
                (Some(_), true) if mixer_kind != super::mixer::MixerKind::Absent => {
                    opt_cpu!(&format!("{prefix}.{}.bias", config.ffn_norm_stem))?
                }
                _ => None,
            };
            let post_ffn_norm_qt = if f.has_post_ffn_norm {
                opt_cpu!(&format!("{prefix}.post_ffw_norm.weight"))?
            } else {
                None
            };

            // FFN
            let (ffn_gate, ffn_up, ffn_down) = if !has_ffn {
                (None, placeholder()?, placeholder()?)
            } else if f.is_moe && !ti.contains_key(&format!("{prefix}.ffn_up.weight")) {
                // Standard MoE (granitemoe): the experts ARE the FFN - there is
                // no dense/shared FFN (unlike gemma4-MoE). ffn_up/ffn_down are
                // never forwarded (layer-forward branches to MoE-only), so load
                // tiny Q8 placeholders to satisfy the non-Option struct fields.
                (None, placeholder()?, placeholder()?)
            } else if f.fused_ffn_gate_up {
                // Phi3: no separate gate
                let up = req!(&format!("{prefix}.ffn_up.weight"))?;
                let down = req!(&format!("{prefix}.ffn_down.weight"))?;
                (None, up, down)
            } else {
                let gate = mapped_or!(
                    "ffn_gate",
                    format!("{prefix}.ffn_gate.weight"),
                    ffn_dev,
                    |n: &str| source.read(n, ffn_dev)
                )?;
                let up = mapped_or!(
                    "ffn_up",
                    format!("{prefix}.ffn_up.weight"),
                    ffn_dev,
                    |n: &str| source.read(n, ffn_dev)
                )?;
                let down = mapped_or!(
                    "ffn_down",
                    format!("{prefix}.ffn_down.weight"),
                    weight_dev,
                    |n: &str| source.read(n, weight_dev)
                )?;
                (Some(gate), up, down)
            };
            // Phi2: ffn biases
            let (ffn_up_bias_qt, ffn_down_bias_qt) = if f.has_ffn_bias {
                let up_b = opt_cpu!(&format!("{prefix}.ffn_up.bias"))?;
                let down_b = opt_cpu!(&format!("{prefix}.ffn_down.bias"))?;
                (up_b, down_b)
            } else {
                (None, None)
            };

            // PLE tensors (Gemma4) - on layer's target device
            macro_rules! opt_dev {
                ($name:expr) => {
                    source.read_opt($name, weight_dev)
                };
            }
            // Routed expert stacks: in host memory for a layer the plan keeps its experts
            // there, else with the layer.
            let expert_dev = match plan.host_experts_from {
                Some(from) if idx >= from => &Device::Cpu,
                _ => weight_dev,
            };
            macro_rules! opt_exp {
                ($name:expr) => {
                    source.read_opt($name, expert_dev)
                };
            }
            let ple_inp_gate = opt_dev!(&format!("{prefix}.inp_gate.weight"))?;
            let ple_proj = opt_dev!(&format!("{prefix}.proj.weight"))?;
            let ple_post_norm_qt = opt_cpu!(&format!("{prefix}.post_norm.weight"))?;
            let ple_output_scale_qt = opt_cpu!(&format!("{prefix}.layer_output_scale.weight"))?;

            // A block that holds routed experts holds their router and their down projection too:
            // the experts of a block with either missing would be read as a pass-through.
            let routed_here = ["ffn_gate_exps", "ffn_up_exps", "ffn_gate_up_exps"]
                .iter()
                .any(|t| ti.contains_key(&format!("{prefix}.{t}.weight")));
            if routed_here {
                for need in ["ffn_gate_inp", "ffn_down_exps"] {
                    if !ti.contains_key(&format!("{prefix}.{need}.weight")) {
                        return Err(crate::tensor::Error::msg(format!(
                            "missing tensor: {prefix}.{need}.weight"
                        )));
                    }
                }
            }

            // Gemma4-MoE per-layer weights
            let moe_gate_inp = if f.is_moe {
                opt_dev!(&format!("{prefix}.ffn_gate_inp.weight"))?
            } else {
                None
            };
            let moe_gate_inp_scale_qt = if f.is_moe {
                opt_cpu!(&format!("{prefix}.ffn_gate_inp.scale"))?
            } else {
                None
            };
            // Routed experts stored as fp8 tiles are read in place and run on the host's cores,
            // whatever device the layer is on.
            if f.is_moe {
                let stack = |t: &str| source.fp8_in_place(&format!("{prefix}.{t}.weight"));
                match (
                    stack("ffn_gate_exps")?,
                    stack("ffn_up_exps")?,
                    stack("ffn_down_exps")?,
                ) {
                    (Some(g), Some(u), Some(d)) if g.len() == u.len() && g.len() == d.len() => {
                        use crate::tensor::blockscaled::projection::Projection;
                        let fp8 = |w| Projection::Fp8(std::sync::Arc::new(w));
                        mapped.experts = Some(
                            g.into_iter()
                                .zip(u)
                                .zip(d)
                                .map(
                                    |((g, u), d)| super::block_scaled_experts::BlockScaledExpert {
                                        gate: fp8(g),
                                        up: fp8(u),
                                        down: fp8(d),
                                    },
                                )
                                .collect(),
                        );
                    }
                    (None, None, None) => {}
                    _ => {
                        return Err(crate::tensor::Error::msg(format!(
                            "{prefix}: the gate, up and down expert stacks are not all fp8 tiles \
                             of the same expert count"
                        )))
                    }
                }
            }
            let moe_gate_up_exps = if f.is_moe {
                opt_exp!(&format!("{prefix}.ffn_gate_up_exps.weight"))?
            } else {
                None
            };
            // The stacks of experts read in place are placeholders no kernel reads: 1 row of 1
            // block per expert, in the format every expert kernel reads.
            let expert_stack = |name: &str| -> crate::tensor::Result<Option<QTensor>> {
                use crate::tensor::quantized::GgmlDType;
                match &mapped.experts {
                    // MEMORY: bounded by 1 block per expert.
                    Some(experts) => {
                        let z = Tensor::zeros_on(
                            (experts.len(), 1usize, GgmlDType::Q8_0.block_size()),
                            crate::tensor::DType::F32,
                            &Device::Cpu,
                        )?;
                        // CONVERSION: a placeholder stack for experts that run in place.
                        QTensor::quantize_onto(&z, GgmlDType::Q8_0, expert_dev).map(Some)
                    }
                    None => opt_exp!(name),
                }
            };
            let moe_down_exps = if f.is_moe {
                expert_stack(&format!("{prefix}.ffn_down_exps.weight"))?
            } else {
                None
            };
            // An NVFP4 down stack carries its scales itself: the stack applies them.
            let down_carries_scale = source
                .info(&format!("{prefix}.ffn_down_exps.weight"))
                .is_some_and(|i| i.ggml_dtype == crate::tensor::quantized::GgmlDType::NvFp4);
            let moe_down_exps_scale_qt = if f.is_moe && !down_carries_scale {
                opt_cpu!(&format!("{prefix}.ffn_down_exps.scale"))?
            } else {
                None
            };
            // granitemoe/standard MoE: SEPARATE gate & up experts (gemma4 fuses
            // them into ffn_gate_up_exps, read above -> None here).
            let moe_gate_exps = if f.is_moe {
                expert_stack(&format!("{prefix}.ffn_gate_exps.weight"))?
            } else {
                None
            };
            let moe_up_exps = if f.is_moe {
                expert_stack(&format!("{prefix}.ffn_up_exps.weight"))?
            } else {
                None
            };
            // Experts that read a narrower width than the block: the projection to their width
            // and the one back.
            let (routed_down_qt, routed_up_qt) = if f.is_moe {
                (
                    opt_dev!(&format!("{prefix}.ffn_latent_down.weight"))?,
                    opt_dev!(&format!("{prefix}.ffn_latent_up.weight"))?,
                )
            } else {
                (None, None)
            };
            // The selection bias is stored bare or as a `.bias`.
            let moe_exp_probs_b_qt = if f.is_moe {
                match opt_cpu!(&format!("{prefix}.exp_probs_b.bias"))? {
                    Some(b) => Some(b),
                    None => opt_cpu!(&format!("{prefix}.exp_probs_b"))?,
                }
            } else {
                None
            };
            let (
                moe_gate_inp_bias_qt,
                moe_gate_exps_bias_qt,
                moe_up_exps_bias_qt,
                moe_down_exps_bias_qt,
            ) = if f.is_moe {
                (
                    opt_cpu!(&format!("{prefix}.ffn_gate_inp.bias"))?,
                    opt_cpu!(&format!("{prefix}.ffn_gate_exps.bias"))?,
                    opt_cpu!(&format!("{prefix}.ffn_up_exps.bias"))?,
                    opt_cpu!(&format!("{prefix}.ffn_down_exps.bias"))?,
                )
            } else {
                (None, None, None, None)
            };
            let pre_ffw_norm_2_qt = if f.has_pre_ffw_norm_2 {
                opt_cpu!(&format!("{prefix}.pre_ffw_norm_2.weight"))?
            } else {
                None
            };
            let post_ffw_norm_1_qt = if f.has_post_ffw_norm_split {
                opt_cpu!(&format!("{prefix}.post_ffw_norm_1.weight"))?
            } else {
                None
            };
            let post_ffw_norm_2_qt = if f.has_post_ffw_norm_split {
                opt_cpu!(&format!("{prefix}.post_ffw_norm_2.weight"))?
            } else {
                None
            };

            let wide = match config.hyper {
                None => RawWide::default(),
                Some(_) => {
                    let mixer_weights =
                        |stem: &str, inject: bool| -> crate::tensor::Result<RawMixerWeights> {
                            Ok(RawMixerWeights {
                                norm: req_cpu!(&format!("{prefix}.{stem}_norm.weight"))?,
                                down: req_cpu!(&format!("{prefix}.{stem}_down.weight"))?,
                                up: req_cpu!(&format!("{prefix}.{stem}_up.weight"))?,
                                inject: if inject {
                                    Some(req_cpu!(&format!("{prefix}.{stem}_inject.weight"))?)
                                } else {
                                    None
                                },
                            })
                        };
                    let indexer = match (attends, config.indexer) {
                        (true, Some(_)) => Some(RawIndexer {
                            q_proj: req_cpu!(&format!("{prefix}.indexer.q_proj.weight"))?,
                            k_proj: req_cpu!(&format!("{prefix}.indexer.k_proj.weight"))?,
                            q_norm: req_cpu!(&format!("{prefix}.indexer.q_norm.weight"))?,
                            k_norm: req_cpu!(&format!("{prefix}.indexer.k_norm.weight"))?,
                        }),
                        _ => None,
                    };
                    let ngram = match &config.ngram {
                        Some(n) if n.layer == idx => Some(RawNgram {
                            key: req_cpu!(&format!("{prefix}.ple_key.weight"))?,
                            value: req_cpu!(&format!("{prefix}.ple_value.weight"))?,
                            norm_key: req_cpu!(&format!("{prefix}.ple_norm_key.weight"))?,
                            norm_query: req_cpu!(&format!("{prefix}.ple_norm_query.weight"))?,
                            norm_conv: req_cpu!(&format!("{prefix}.ple_norm_conv.weight"))?,
                            conv: req_cpu!(&format!("{prefix}.ple_conv1d.weight"))?,
                        }),
                        _ => None,
                    };
                    RawWide {
                        attn_mixer: Some(mixer_weights("hc_attn", true)?),
                        ffn_mixer: Some(mixer_weights("hc_ffn", true)?),
                        indexer,
                        ngram,
                    }
                }
            };
            // The fold runs for a card that computes.
            // A counted load keeps the file's values, which take the same room.
            let folded = match (&attn_q, &attn_k) {
                (Some(q), Some(k)) if fold_keys && computing_card => {
                    let no_rope = config.learned_positions
                        || config.max_alibi_bias.is_some()
                        || crate::inference::model_facts::no_rope_layer_period(&config.arch)
                            .is_some_and(|period| (idx + 1).is_multiple_of(period));
                    super::key_scale::fold_projections(
                        q,
                        k,
                        (attn_q_bias.as_ref(), attn_k_bias.as_ref()),
                        attn_norm_qt.as_ref(),
                        config.n_head,
                        (config.rope_dim, no_rope, f.use_rope_i),
                    )?
                }
                _ => None,
            };
            let key_scaled = folded.is_some();
            let shexp_name = |t: &str| format!("{prefix}.{t}_shexp.weight");
            let mut shexp = |stem: &'static str,
                             t: &str|
             -> crate::tensor::Result<Option<QTensor>> {
                let name = shexp_name(t);
                if !ti.contains_key(&name) && source.info(&name).is_none() {
                    return Ok(None);
                }
                mapped_or!(stem, name, weight_dev, |n: &str| source.read(n, weight_dev)).map(Some)
            };
            let shexp_gate = shexp("ffn_gate_shexp", "ffn_gate")?;
            let shexp_up = shexp("ffn_up_shexp", "ffn_up")?;
            let shexp_down = shexp("ffn_down_shexp", "ffn_down")?;
            let (attn_q, attn_k, attn_q_bias, attn_k_bias) = match folded {
                Some(p) => (Some(p.q), Some(p.k), p.q_bias, p.k_bias),
                None => (attn_q, attn_k, attn_q_bias, attn_k_bias),
            };
            Ok(RawGenericLayer {
                layer_idx: idx,
                device_kind: dk,
                q_out_dim,
                k_out_dim,
                attn_q,
                attn_k,
                attn_v,
                key_scaled,
                attn_qkv,
                attn_q_bias,
                attn_k_bias,
                attn_v_bias,
                attn_q_norm_qt,
                attn_k_norm_qt,
                attn_output,
                attn_output_bias_qt,
                attn_sinks_qt,
                attn_layer_scale_qt,
                ffn_layer_scale_qt,
                attn_norm_qt,
                attn_norm_bias_qt,
                post_attn_norm_qt,
                ffn_norm_qt,
                ffn_norm_bias_qt,
                post_ffn_norm_qt,
                ffn_gate,
                ffn_up,
                ffn_up_bias_qt,
                ffn_down,
                ffn_down_bias_qt,
                ple_inp_gate,
                ple_proj,
                ple_post_norm_qt,
                ple_output_scale_qt,
                moe_gate_inp,
                moe_gate_inp_scale_qt,
                moe_gate_up_exps,
                moe_down_exps,
                moe_down_exps_scale_qt,
                moe_gate_exps,
                moe_up_exps,
                moe_gate_inp_bias_qt,
                moe_gate_exps_bias_qt,
                moe_up_exps_bias_qt,
                moe_down_exps_bias_qt,
                pre_ffw_norm_2_qt,
                post_ffw_norm_1_qt,
                post_ffw_norm_2_qt,
                moe_exp_probs_b_qt,
                routed_down_qt,
                routed_up_qt,
                geodesic,
                mixer,
                has_ffn,
                attn_gate,
                shexp_gate,
                shexp_up,
                shexp_down,
                shexp_scalar_gate_qt: opt_cpu!(&format!("{prefix}.ffn_gate_inp_shexp.weight"))?,
                wide,
                mapped,
            })
        };

        // Every layer goes to the device the plan gives it. A plan that spans more than one
        // card loads sequentially, one context at a time; a plan on one card, or on the host,
        // loads in parallel over one context.
        let distinct_gpus: std::collections::HashSet<usize> = layer_devices
            .iter()
            .filter_map(|(_, dk)| {
                if let DeviceKind::Cuda(i) = dk {
                    Some(*i)
                } else {
                    None
                }
            })
            .collect();
        // A source that builds tensors from stored ones holds each in the process once read, so
        // its layers are read and built one at a time; a mapped source reads every layer first.
        let streamed = source.dense.is_some_and(|ck| !ck.assembled.is_empty());
        let streamed_layers = streamed.then(|| layer_devices.clone());
        let raw_layers: Vec<RawGenericLayer> = if streamed {
            Vec::new()
        } else if distinct_gpus.len() > 1 {
            layer_devices
                .into_iter()
                .map(|(idx, dk)| load_layer(idx, dk, split_plan))
                .collect::<Result<Vec<_>>>()?
        } else {
            // A worker may hold a host copy of every tensor of its layer: the ones the mapping
            // cannot view, and the ones it splits, joins or converts.
            // The host's room, read now, bounds the workers by the widest layer.
            let per_worker = layer_devices
                .iter()
                .map(|&(idx, _)| {
                    let (owned, mapped) = source.host_layer_bytes(idx);
                    owned.saturating_add(mapped)
                })
                .max()
                .unwrap_or(0);
            let host_room = crate::inference::place::layer_executor::host_spill_budget_bytes();
            let workers = phase2_workers(host_room, per_worker, rayon::current_num_threads());
            if workers < rayon::current_num_threads() {
                info!(
                    "  Phase 1: {} worker(s) (host {:.0} MB / {:.0} MB per worker)",
                    workers,
                    host_room as f64 / 1e6,
                    per_worker as f64 / 1e6
                );
            }
            let pool = crate::cpu::worker_pool_builder()
                .num_threads(workers)
                .build()
                .map_err(|e| crate::tensor::Error::msg(format!("Phase 1 pool: {e}")))?;
            pool.install(|| {
                layer_devices
                    .into_par_iter()
                    .map(|(idx, dk)| {
                        let raw = load_layer(idx, dk, split_plan);
                        // The buffers a layer freed go back to the kernel past the burst headroom.
                        crate::inference::place::heap::release_retained();
                        raw
                    })
                    .collect::<Result<Vec<_>>>()
            })?
        };

        info!("✅ Phase 1: {} layers loaded", raw_layers.len());
        ldt!(
            "Phase 1 (raw GGUF tensor load -> device) done: {} layers",
            raw_layers.len()
        );
        // Tightest room left on a card this model builds on once the raw weights are
        // resident; cards the plan does not use are not this model's constraint.
        let post_phase1_free = distinct_gpus
            .iter()
            .filter_map(|idx| cuda_devices.get(idx))
            .filter_map(crate::inference::place::room::free_now)
            .min()
            .unwrap_or(u64::MAX);
        crate::inference::place::device_probe::debug_vram_by_card("after Phase1 raw-weight load");

        // -- 6. Phase 2: Build per-device layers ----------------------------
        // build_generic_layer's per-layer dequant->Q4K requant is independent and
        // touches only its layer's tensors on that layer's GPU context. When all
        // layers share ONE GPU context (single-target, the common case) this is the
        // same safety profile as the parallel Phase 1 -> build them in parallel (this
        // was the dominant load cost). For a genuine multi-GPU split (mixed contexts)
        // a rayon worker could stripe across both devices, so build sequentially.
        let layer_ropes = LayerRopes::default();
        // One set of communicators for the group, shared by every split layer.
        #[cfg(feature = "gpu")]
        let tp_comms = plan
            .tp_cards
            .as_ref()
            .filter(|c| c.len() > 1)
            .and_then(|cards| {
                let devices = cards
                    .iter()
                    .map(|c| cuda_devices.get(&c.index).cloned())
                    .collect::<Option<Vec<_>>>()?;
                super::TpComms::new(&devices).map(Arc::new)
            });
        #[cfg(not(feature = "gpu"))]
        let tp_comms: Option<Arc<super::TpComms>> = None;
        let build_one = |raw: RawGenericLayer| -> Result<(GenericTransformerLayer, LayerDevice)> {
            let (device, dev_enum) = match raw.device_kind {
                DeviceKind::Cuda(idx) => (
                    cuda_devices.get(&idx).unwrap_or(&Device::Cpu),
                    LayerDevice::Cuda(idx),
                ),
                _ => (&Device::Cpu, LayerDevice::Cpu),
            };
            let rope_key = match raw.device_kind {
                DeviceKind::Cuda(idx) => format!("cuda_{idx}"),
                _ => "cpu".to_string(),
            };
            let (cos, sin) = rope_cache
                .get(&rope_key)
                .ok_or_else(|| crate::tensor::Error::msg(format!("RoPE cache miss: {rope_key}")))?;
            let layer_idx = raw.layer_idx;
            // A tensor-parallel plan splits each layer that can be split among its cards, the
            // first holding the layer; one that cannot runs whole where its segment puts it.
            let mut raw = raw;
            if let Some(cards) = plan.tp_cards.as_ref().filter(|c| c.len() > 1) {
                match tp_refusal(&raw, &config, cards.len()) {
                    Some(why) => {
                        tracing::info!("layer {layer_idx} runs whole: {why}");
                        raw = load_layer(layer_idx, raw.device_kind, false)?;
                    }
                    None => {
                        let ranks = cards.len();
                        let weights: Vec<f64> = cards.iter().map(|c| c.weight).collect();
                        let layout = tp_layout_of(&raw, &config, &weights)
                            .map_err(crate::tensor::Error::msg)?;
                        let mut shares = Vec::with_capacity(ranks);
                        for (rank, card) in cards.iter().enumerate() {
                            let card = card.index;
                            let share_config = tp_share_config(&config, &layout, rank);
                            let share_flags = Arc::new(GenericLayerFlags {
                                intermediate_size: layout
                                    .ffn
                                    .get(rank)
                                    .copied()
                                    .unwrap_or(flags.intermediate_size),
                                ..(*flags).clone()
                            });
                            let dev = cuda_devices.get(&card).ok_or_else(|| {
                                crate::tensor::Error::msg(format!(
                                    "card {card} of the tensor-parallel group is not open"
                                ))
                            })?;
                            let (cos, sin) =
                                rope_cache.get(&format!("cuda_{card}")).ok_or_else(|| {
                                    crate::tensor::Error::msg(format!(
                                        "RoPE cache miss: cuda_{card}"
                                    ))
                                })?;
                            let experts_from = layout.offsets(rank).2;
                            shares.push(build_generic_layer(
                                tp_share(&raw, &config, &layout, rank, dev)?,
                                dev,
                                &share_config,
                                share_flags,
                                cos,
                                sin,
                                &layer_ropes,
                                rope_freq_factors.as_ref(),
                            )?);
                            if let Some(moe) = shares.last_mut().and_then(|l| l.moe.as_mut()) {
                                moe.local = Some(super::moe_weights::LocalExperts {
                                    first: experts_from,
                                    total: layout.experts.iter().sum(),
                                });
                            }
                        }
                        let mut owner = shares.remove(0);
                        owner.tp_shards = shares;
                        owner.tp_comms = tp_comms.clone();
                        source.release_layer_pages(layer_idx);
                        return Ok((owner, LayerDevice::Cuda(cards[0].index)));
                    }
                }
            }
            let layer = build_generic_layer(
                raw,
                device,
                &config,
                flags.clone(),
                cos,
                sin,
                &layer_ropes,
                rope_freq_factors.as_ref(),
            )?;
            // The layer's bytes are on the card now; the file pages that carried them are
            // dead weight, and on a spilled model they are what pushes the host layers'
            // working set into swap before decode even starts.
            if matches!(dev_enum, LayerDevice::Cuda(_)) {
                source.release_layer_pages(layer_idx);
            }
            // The buffers the build freed go back to the kernel past the burst headroom.
            crate::inference::place::heap::release_retained();
            Ok((layer, dev_enum))
        };
        let built: Vec<(GenericTransformerLayer, LayerDevice)> =
            if let Some(order) = streamed_layers {
                order
                    .into_iter()
                    .map(|(idx, dk)| load_layer(idx, dk, split_plan).and_then(&build_one))
                    .collect::<Result<Vec<_>>>()?
            } else if distinct_gpus.len() <= 1 {
                // Each worker dequantizes a weight to F32 before requantizing it, so
                // its transient peak is set by the widest 2-D weight in a layer. The
                // raw weights are still resident here, so on a card sized to hold the
                // whole model the remaining headroom fits only a few of those F32
                // buffers - running one worker per core overflows it and the load
                // falls back to a split across cards it did not need. Derive the
                // worker count from the headroom actually measured above.
                // A worker holds the F32 dequant AND the requantized result it
                // writes, while the raw source stays resident until the layer is
                // done - so budget for both, and keep one worker's slack free so
                // the last allocation of a round still has somewhere to land.
                let per_worker = (config.embedding_length as u64)
                    .saturating_mul(config.ffn_dim as u64)
                    .saturating_mul(std::mem::size_of::<f32>() as u64 + 1);
                // The dequantised copy a worker rebuilds from lives in host memory.
                // The host's room, read now, bounds the workers as the card's does.
                let host_room = crate::inference::place::layer_executor::host_spill_budget_bytes();
                let room = post_phase1_free.min(host_room);
                let workers = phase2_workers(room, per_worker, rayon::current_num_threads());
                info!(
                "  Phase 2: {} worker(s) (headroom {:.0} MB, host {:.0} MB / {:.0} MB per worker)",
                workers,
                post_phase1_free as f64 / 1e6,
                host_room as f64 / 1e6,
                per_worker as f64 / 1e6
            );
                let pool = crate::cpu::worker_pool_builder()
                    .num_threads(workers)
                    .build()
                    .map_err(|e| crate::tensor::Error::msg(format!("Phase 2 pool: {e}")))?;
                pool.install(|| {
                    raw_layers
                        .into_par_iter()
                        .map(build_one)
                        .collect::<Result<Vec<_>>>()
                })?
            } else {
                raw_layers
                    .into_iter()
                    .map(build_one)
                    .collect::<Result<Vec<_>>>()?
            };
        let (mut layers, mut layer_devs): (Vec<GenericTransformerLayer>, Vec<LayerDevice>) =
            built.into_iter().unzip();
        super::dragon::lend_caches(layers.iter_mut().map(|l| &mut l.mixer))?;
        let draft_built = draft_kind.map(|_| {
            (
                layers.pop().expect("the draft head's layer was built"),
                layer_devs
                    .pop()
                    .expect("the draft head's layer has a device"),
            )
        });

        info!(
            "✅ Phase 2: {} layers built, cuda_devices={}",
            layers.len(),
            cuda_devices.len()
        );
        ldt!("Phase 2 (build per-device layers) done");

        // Sync CUDA streams after parallel loading (non-default stream requires explicit sync)
        for dev in cuda_devices.values() {
            #[cfg(feature = "gpu")]
            if let Ok(cd) = dev.as_cuda_device() {
                let _ = cd.cuda_stream().synchronize();
            }
            #[cfg(not(feature = "gpu"))]
            let _ = dev;
        }
        crate::inference::place::device_probe::debug_vram_by_card("after Phase2 layer-build");

        let sliding_window = config.sliding_window;

        // The output projection sits on the last card a layer runs on, in its stored format:
        // the plan counted it there. A card that runs out of memory fails the load, so the
        // ladder places the model again; any other failure leaves the head on the host.
        let last_cuda_idx = layer_devs
            .iter()
            .rev()
            .find_map(|d| {
                if let LayerDevice::Cuda(idx) = d {
                    Some(*idx)
                } else {
                    None
                }
            })
            .filter(|_| plan.holds_head());
        let mut output_proj_cuda: Option<Tensor> = None;
        let mut output_norm_cuda_weight: Option<Tensor> = None;
        let mut output_proj_cuda_qmm: Option<crate::tensor::quantized::QMatMul> = None;
        let mut output_proj_dev: Option<Device> = None;
        if let Some((idx, cuda_dev, output_weight_name)) =
            last_cuda_idx.and_then(|idx| Some((idx, cuda_devices.get(&idx)?, output_weight_name?)))
        {
            let t_q = std::time::Instant::now();
            // A quantised head runs as a quantised matmul; a float head (F32, F16, BF16) is
            // held once, in F16, for the dense matmul the card paths take without one. The
            // float head is widened on the host, so the card receives only the F16 copy.
            // A load that keeps values at the model's width holds a float head as stored, and
            // its product sums in F32.
            let placed = norm_weight_cpu.to_device(cuda_dev).and_then(|norm_w| {
                let dense = content
                    .tensor_infos
                    .get(output_weight_name)
                    .is_some_and(|info| {
                        matches!(
                            info.ggml_dtype,
                            crate::tensor::quantized::GgmlDType::F32
                                | crate::tensor::quantized::GgmlDType::F16
                                | crate::tensor::quantized::GgmlDType::BF16
                        )
                    });
                // An output mixer's float head is held on the card as stored.
                // The eager decode and the recorded step take the same product from it, no
                // farther from the exact one than the host copy.
                let head = if dense && (!narrows() || config.hyper.is_some()) {
                    let qt = source.read(output_weight_name, &Device::Cpu)?;
                    info!(
                        "  Output projection runs as stored on the card: {}",
                        qt.dtype().gguf_name()
                    );
                    (Some(stored_float_head(&qt, cuda_dev)?), None)
                } else if dense {
                    let qt = source.read(output_weight_name, &Device::Cpu)?;
                    let from = qt.dtype();
                    if from != crate::tensor::quantized::GgmlDType::F16 {
                        let n = qt.shape().elem_count() as u64;
                        crate::tensor::conversion::record_kept(
                            "output",
                            from.gguf_name(),
                            "f16",
                            n * from.type_size() as u64 / from.block_size() as u64,
                            n * 2,
                            "the card paths read a float output head as F16",
                        );
                        info!(
                            "  Output projection stored {} runs as f16 on the card",
                            from.gguf_name()
                        );
                    }
                    // CONVERSION: a float head is held once, in F16, for the dense matmul the card paths take.
                    // The host stages it by pieces that fit the memory kept free for a burst.
                    let piece =
                        crate::inference::place::layer_executor::host_burst_headroom_bytes();
                    (
                        None,
                        Some(qt.dequantize_f16_in_pieces(
                            cuda_dev,
                            usize::try_from(piece).unwrap_or(usize::MAX),
                        )?),
                    )
                } else {
                    let qt = source.read(output_weight_name, cuda_dev)?;
                    (
                        Some(crate::tensor::quantized::QMatMul::from_qtensor(qt)?),
                        None,
                    )
                };
                Ok((norm_w, head))
            });
            match placed {
                Ok((norm_w, (qmm, dense))) => {
                    info!(
                        "  Output projection on CUDA:{idx} ({:.0}ms)",
                        t_q.elapsed().as_secs_f64() * 1000.0
                    );
                    output_norm_cuda_weight = Some(norm_w);
                    output_proj_cuda_qmm = qmm;
                    output_proj_cuda = dense;
                    output_proj_dev = Some(cuda_dev.clone());
                }
                Err(e) if crate::inference::place::ladder::is_out_of_memory(&e) => return Err(e),
                Err(e) => warn!("  Output projection on CUDA:{idx} failed ({e}); using the host"),
            }
        }
        // The host copy of the head, built only where the card copy does not serve every row.
        let card_head = card_serves_head(
            output_proj_cuda.is_some() || output_proj_cuda_qmm.is_some(),
            matches!(layer_devs.last(), Some(LayerDevice::Cuda(_))),
        );
        let output_proj = match output_weight_name {
            Some(name)
                if host_head_needed(card_head, config.hyper.is_some(), draft_built.is_some()) =>
            {
                let qt = source.read(name, &Device::Cpu)?;
                info!("✅ Loaded output projection on CPU");
                Some(crate::tensor::quantized::QMatMul::from_qtensor(qt)?)
            }
            _ => None,
        };

        // The output projection's share of the bytes a decoded token reads: every tensor but
        // the row-gathered embedding tables, the routed experts in the share a token routes to.
        let head_share = {
            let (mut head, mut dense, mut experts) = (0u64, 0u64, 0u64);
            for (name, info) in content.tensor_infos.iter() {
                let bytes = info.size_in_bytes() as u64;
                if Some(name.as_str()) == output_weight_name {
                    head = bytes;
                }
                if name.contains("_exps") {
                    experts += bytes;
                } else if !name.contains("embd") {
                    dense += bytes;
                }
            }
            let routed = match config.flags.n_experts {
                0 => 0.0,
                n => experts as f64 * config.flags.n_experts_used as f64 / n as f64,
            };
            (head as f64 / (dense as f64 + routed).max(1.0)) as f32
        };
        // Pre-allocate graph_logits_buffer at model load. CRITICAL for the
        // split-path graph mode (phi2/moondream) and a small safety win
        // for working arches: this alloc happens BEFORE the first
        // update_graph_state call that flips the cudaMallocAsync pool into
        // graph-tracked mode. By pre-allocating in the standard pool, the
        // address can't be pool-reorganized when captured free_async nodes
        // execute on replay - that reorganization is the root cause.
        let graph_logits_buffer = if let Some(cuda_dev) = output_proj_dev.as_ref() {
            let vocab = config.vocab_size;
            // Shape (1, vocab) - matches what `last.matmul(proj.t())` and
            // `qmm.forward(normed)` produce in both forward_from_hidden
            // and compute_all_from_kv. Wrong shape would silently fall
            // through to the lazy alloc path at warmup.
            // MEMORY: bounded by 1 vector of logits.
            match Tensor::zeros_on((1, vocab), crate::tensor::DType::F32, cuda_dev) {
                Ok(t) => Some(t),
                Err(e) => {
                    warn!(
                        "Pre-alloc graph_logits_buffer failed ({}): {e}",
                        config.arch
                    );
                    None
                }
            }
        } else {
            None
        };
        ldt!("output projection (lm_head) + norm done - model ready");

        // Keep a handle only for the cards this model landed on. A caller may hand in
        // handles for cards the plan does not use; they buy nothing and are not free - a
        // handle holds the card's CUDA context alive, with its allocator workspace, and
        // keeps the card out of its idle power state.
        //
        // It also removes an arbitrary choice: several fallbacks reach for
        // `cuda_devices.values().next()`, and a map ordered by nothing could
        // hand them the card holding none of the model.
        let retained: HashMap<usize, Device> = {
            let mut keep: std::collections::HashSet<usize> = layer_devs
                .iter()
                .filter_map(|d| match d {
                    LayerDevice::Cuda(i) => Some(*i),
                    _ => None,
                })
                .collect();
            let emb_dev = embeddings.device();
            for d in [output_proj_dev.as_ref(), Some(&emb_dev)]
                .into_iter()
                .flatten()
            {
                #[cfg(feature = "gpu")]
                if let Device::Cuda(cd) = d {
                    keep.insert(cd.ordinal());
                }
                #[cfg(not(feature = "gpu"))]
                let _ = d;
            }
            cuda_devices
                .iter()
                .filter(|(idx, _)| keep.contains(idx))
                .map(|(idx, d)| (*idx, d.clone()))
                .collect()
        };
        for (idx, d) in cuda_devices
            .iter()
            .filter(|(i, _)| !retained.contains_key(i))
        {
            #[cfg(not(feature = "gpu"))]
            let _ = (idx, d);
            #[cfg(feature = "gpu")]
            if let Device::Cuda(cd) = d {
                tracing::debug!(
                    "cuda ctx: dropping idle gpu{idx} handle, strong_count={} (>1 means another \
                     holder keeps its context alive)",
                    std::sync::Arc::strong_count(cd)
                );
            }
        }
        if retained.len() < cuda_devices.len() {
            // The sentence names the model because placement is its subject, not because any
            // of it is read. PRIVACY-OK: device ordinals and a count of them.
            info!(
                "  Placement: releasing {} idle CUDA context(s) - the model occupies GPU {:?}",
                cuda_devices.len() - retained.len(),
                {
                    let mut v: Vec<_> = retained.keys().copied().collect();
                    v.sort_unstable();
                    v
                }
            );
        }

        // The vision tower of a family whose images splice into the text stream, on the card
        // of the first layer; the tower runs on a card only.
        let spliced_vision = match (
            splices_vision_tower(content, &config.arch),
            content.tensor_infos.contains_key("v.patch_embed.weight"),
            layer_devs.first(),
        ) {
            (true, true, Some(LayerDevice::Cuda(idx))) => {
                let token = meta_u32(content, &config.arch, "vision.image_token_id")
                    .or_else(|| meta_u32(content, &config.arch, "image_token_id"));
                match (token, cuda_devices.get(idx)) {
                    (Some(image_token), Some(card)) => {
                        // The tower reads through a cursor over one mapping, so it takes the
                        // first part's header and bytes. A set whose `v.*` tensors live in
                        // another part fails here and is served as text only.
                        let (tower_content, tower_bytes) = source.first();
                        let mut cursor = std::io::Cursor::new(tower_bytes);
                        let tower =
                            crate::inference::model::qwen35::vision::Qwen35Vision::from_gguf(
                                tower_content,
                                &mut cursor,
                                config.embedding_length,
                                card,
                            );
                        match tower {
                            Ok(tower) => Some(super::splice::SplicedVision { tower, image_token }),
                            Err(e) => {
                                warn!("vision tower not loaded ({e}); text only");
                                None
                            }
                        }
                    }
                    _ => {
                        warn!(
                            "the file names no image token or card for its vision tower; text only"
                        );
                        None
                    }
                }
            }
            _ => None,
        };

        // A wide-residual model has no output norm: its final mixer does that work, on the
        // device the head runs on.
        let output_hyper = match config.hyper {
            Some(h) => {
                let dev = output_proj_dev.clone().unwrap_or(Device::Cpu);
                // MEMORY: bounded by 1 norm vector.
                // CONVERSION: the output mixer's norm scale is a small vector held dense on the head's device.
                let gamma = source
                    .read("output_hc_norm.weight", &Device::Cpu)?
                    .dequantize(&Device::Cpu)?
                    .to_device(&dev)?;
                let down = source.read("output_hc_down.weight", &Device::Cpu)?;
                let up = source.read("output_hc_up.weight", &Device::Cpu)?;
                Some(super::hyper::HyperMixer::new(
                    gamma,
                    down,
                    up,
                    None,
                    h.streams,
                    config.embedding_length,
                    config.rms_norm_eps,
                )?)
            }
            None => None,
        };
        // Only the share that holds the n-gram layer keeps the table its rows are gathered from.
        let ngram_model = match &config.ngram {
            Some(meta)
                if config.hyper.is_some() && (share_start..share_end).contains(&meta.layer) =>
            {
                let table = source.read("per_layer_token_embd.weight", &Device::Cpu)?;
                Some(NgramModel {
                    table: super::ngram::NgramTable::new(table, meta)?,
                    meta: meta.clone(),
                    pending: None,
                    before: None,
                })
            }
            _ => None,
        };
        let draft = match draft_built {
            Some((layer, dev)) => Some(Self::load_draft_head(
                &source,
                layer,
                dev,
                cuda_devices,
                &config,
            )?),
            None => None,
        };
        let mut model = Self {
            adapters: Vec::new(),
            adapter_library: Default::default(),
            config,
            embeddings,
            position_embd,
            embed_cards,
            layers,
            first_layer: share_start,
            layer_devs,
            vulkan: Default::default(),
            opencl: Default::default(),
            output_norm,
            output_proj,
            output_bias,
            capture_feature: false,
            tier_workers: Vec::new(),
            routing_pending: None,
            #[cfg(feature = "gpu")]
            hot_locks: None,
            kept_graphs_at: None,
            #[cfg(feature = "gpu")]
            demand_owner: None,
            #[cfg(feature = "gpu")]
            step_states: None,
            #[cfg(test)]
            failing_checkpoints: Default::default(),
            #[cfg(feature = "gpu")]
            parked_pool: Default::default(),
            verify: Default::default(),
            graph_feature: None,
            last_feature: None,
            spec_window: None,
            spec_recording: false,
            output_proj_cuda,
            output_norm_cuda_weight,
            output_proj_cuda_qmm,
            head_share,
            output_proj_dev,
            cuda_devices: retained,
            sliding_window,
            mask_cache: HashMap::new(),
            ple_token_embd,
            ple_model_proj,
            ple_proj_norm,
            ple_dim,
            graph_hidden_buffer: None,
            graph_work_buffer: None,
            #[cfg(feature = "gpu")]
            graph_hops: Vec::new(),
            graph_logits_buffer,
            graph_alive_tensors_model: Vec::new(),
            graph_proven: 0,
            graph_generation: 0,
            graph_instance: super::graph::next_graph_instance(),
            graph_state_groups: None,
            workspace_pre_grown: false,
            #[cfg(feature = "gpu")]
            blas_leases: Vec::new(),
            graph_pos: 0,
            kv_snapshots: Vec::new(),
            cache_scope: Default::default(),
            kv_snapshot_tick: 0,
            kv_lease: None,
            prefix_boundary: None,
            prefix_covered: 0,
            decode_reserve: 0,
            prefill_row_bytes: Default::default(),
            layer_major_rows: Default::default(),
            layer_major_estimate: Default::default(),
            held_graphs: Default::default(),
            answer_tokens: 0,
            ahead_refused: usize::MAX,
            context_need: 0,
            prefill_fit: Default::default(),
            hybrid_cache: None,
            spliced_vision,
            #[cfg(feature = "audio")]
            spliced_audio: None,
            host_experts_hot: None,
            output_hyper,
            ngram: ngram_model,
            draft,
            wide_sparse: None,
        };
        // The layers the plan gives a Vulkan device go there from the file's blocks.
        if plan
            .segments
            .iter()
            .any(|s| matches!(s.kind, DeviceKind::Vulkan(_)))
        {
            let read = |name: &str| -> crate::tensor::Result<
                Option<(crate::tensor::quantized::GgmlDType, usize, usize, Vec<u8>)>,
            > {
                let Some(t) = source.read_opt(name, &Device::Cpu)? else {
                    return Ok(None);
                };
                let t = in_layer_format(&model.layers, name, t)?;
                // A stack of experts is read as the rows of one after the other.
                let dims = t.shape().dims().to_vec();
                let cols = dims.last().copied().unwrap_or(1);
                let rows = dims[..dims.len().saturating_sub(1)].iter().product();
                let bytes = t.data()?.into_owned();
                Ok(Some((t.dtype(), rows, cols, bytes)))
            };
            model.vulkan = super::vulkan_layers::VulkanLayers::build(
                plan,
                &model.config,
                &model.layers,
                share_start,
                &read,
                &cos_cpu,
                &sin_cpu,
                match (&model.output_norm, model.output_hyper.is_none()) {
                    (super::config::WeightedNorm::Rms(n), true) => Some(n.weight()),
                    _ => None,
                },
            )?;
            model.vulkan.lend_states(&mut model.layers)?;
        }

        // The layers the plan gives an OpenCL device go there likewise.
        if plan
            .segments
            .iter()
            .any(|s| matches!(s.kind, DeviceKind::OpenCL(_)))
        {
            let read = |name: &str| -> crate::tensor::Result<
                Option<(crate::tensor::quantized::GgmlDType, usize, usize, Vec<u8>)>,
            > {
                let Some(t) = source.read_opt(name, &Device::Cpu)? else {
                    return Ok(None);
                };
                let t = in_layer_format(&model.layers, name, t)?;
                let t = opencl_float_format(t)?;
                let (rows, cols) = t.shape().dims2()?;
                let bytes = t.data()?.into_owned();
                Ok(Some((t.dtype(), rows, cols, bytes)))
            };
            model.opencl = super::opencl_layers::OpenClLayers::build(
                plan,
                &model.config,
                &model.layers,
                share_start,
                &read,
                &cos_cpu,
                &sin_cpu,
                match (&model.output_norm, model.output_hyper.is_none()) {
                    (super::config::WeightedNorm::Rms(n), true) => Some(n.weight()),
                    _ => None,
                },
            )?;
        }

        // A SiLU MoE layer on the host runs its experts through a repacked layout derived
        // from the stacks rather than stored with them. It is built on first use, which is
        // inside the first request - for a 16-layer, 64-expert model, seconds of it. Build it
        // here instead, on a thread of its own: the load does not wait for it, so a model
        // answers exactly as early as before, and a request that arrives while it is still
        // running waits on the stack being built and is handed that result rather than
        // repacking the same stack beside it. A layer on a card never reads that layout.
        // A layer on a card whose routed experts the plan left in host memory reads them in
        // place: the host holds them because it has no room for a repacked second copy.
        {
            #[cfg(feature = "gpu")]
            use crate::inference::moe_cpu as host_moe;
            #[cfg(not(feature = "gpu"))]
            use crate::inference::moe_cuda as host_moe;
            for (layer, dev) in model.layers.iter().zip(model.layer_devs.iter()) {
                let Some(moe) = layer.moe.as_ref().filter(|m| m.experts_on_host()) else {
                    continue;
                };
                if matches!(dev, LayerDevice::Cuda(_)) {
                    for stack in moe.host_prefill_stacks() {
                        host_moe::read_in_place(&stack);
                    }
                }
            }
        }
        model.attach_expert_tiers(cuda_devices, plan, &free_before, draft_resident)?;
        model.host_experts_hot = model
            .layers
            .iter()
            .any(|l| l.moe.as_ref().is_some_and(|m| m.experts_on_host()))
            .then(crate::tensor::quant_cpu::gemv_pool::hold_workers_hot);
        let host_prefill_stacks: Vec<_> = model
            .layers
            .iter()
            .zip(model.layer_devs.iter())
            .filter(|(_, dev)| matches!(dev, LayerDevice::Cpu))
            .filter_map(|(layer, _)| layer.moe.as_ref())
            .flat_map(|moe| moe.host_prefill_stacks())
            .collect();
        if !host_prefill_stacks.is_empty() {
            #[cfg(feature = "gpu")]
            use crate::inference::moe_cpu as host_moe;
            #[cfg(not(feature = "gpu"))]
            use crate::inference::moe_cuda as host_moe;
            std::thread::spawn(move || {
                use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
                let started = std::time::Instant::now();
                let count = host_prefill_stacks.len();
                // The stacks are independent of each other, and repacking them one after
                // another takes longer than the rest of the load has left to run - long
                // enough that a question asked the moment the model reports ready still waits
                // on the tail of it. Spread them so the warm finishes inside the load it
                // overlaps rather than past the end of it.
                let workers = std::thread::available_parallelism()
                    .map(|n| n.get().min(8))
                    .unwrap_or(4);
                let next = AtomicUsize::new(0);
                let failed = AtomicBool::new(false);
                std::thread::scope(|scope| {
                    for _ in 0..workers {
                        scope.spawn(|| {
                            while let Some(stack) =
                                host_prefill_stacks.get(next.fetch_add(1, Ordering::Relaxed))
                            {
                                if let Err(e) = host_moe::prewarm_expert_repack(stack) {
                                    // The first prefill builds whatever is missing, so a failure
                                    // here costs time and never an answer - said once for the
                                    // warm, not once per worker and not once per stack.
                                    if !failed.swap(true, Ordering::Relaxed) {
                                        tracing::warn!("expert repack warm stopped: {e}");
                                    }
                                    break;
                                }
                            }
                        });
                    }
                });
                if !failed.load(Ordering::Relaxed) {
                    tracing::info!(
                        "  Expert repack warm: {count} stacks on {workers} threads in {:.2}s - \
                         off the request path",
                        started.elapsed().as_secs_f64()
                    );
                }
            });
        }
        source.count.finish();
        if let Some(stored) = kept_float {
            info!(
                "float projections run as {}: stored {}",
                model.running_format().as_deref().unwrap_or("none"),
                stored.gguf_name()
            );
        }
        Ok(model)
    }

    /// Build a `GenericHeteroTransformer` from an HF AutoAWQ checkpoint.
    /// Dense Qwen2/Qwen3/Mistral only, each layer on the device `plan` gives it. The
    /// projection `QMatMul`s
    /// become `QMatMul::Awq` (the 483 GB/s GEMV at decode, dequant->cuBLAS at
    /// prefill); everything else (attention, RoPE, KV, forward) is the generic
    /// path unchanged.
    pub fn from_awq_safetensors(
        dir: &str,
        shards: &[String],
        cuda_devices: &HashMap<usize, Device>,
        plan: &HeteroPlan,
        kv_quant: crate::inference::engine::llm_engine::KvQuant,
        max_kv_seq_len: Option<usize>,
    ) -> Result<Self> {
        use crate::inference::load::awq_loader as awql;

        let merr = |e: anyhow::Error| crate::tensor::Error::msg(e.to_string());

        let cfgj = awql::parse_config_json(dir).map_err(merr)?;
        let st = unsafe { crate::tensor::safetensors::MmapedSafetensors::multi(shards)? };

        // Detect optional tensors from the real checkpoint so flag detection matches.
        let has_q_bias = st
            .load("model.layers.0.self_attn.q_proj.bias", &Device::Cpu)
            .is_ok();
        let has_qk_norm = st
            .load("model.layers.0.self_attn.q_norm.weight", &Device::Cpu)
            .is_ok();
        let present = awql::AwqTensorPresence {
            has_q_bias,
            has_qk_norm,
        };
        let content = awql::synth_gguf_content(&cfgj, present);
        let arch = cfgj.gguf_arch.clone();
        let mut config = GenericTransformerConfig::from_gguf(&content, &arch)?;
        config.kv_quant = kv_quant;
        if let Some(m) = max_kv_seq_len {
            config.max_q8_seq_len = m;
        }
        // The checkpoint's Q and K rows are in their original order, which pairs each rotary
        // lane with the one half a head away. Adjacent pairing belongs to GGUF files, whose
        // converter reorders the rows of the architectures that use it.
        config.flags.use_rope_i = false;
        let config = Arc::new(config);
        let group_size = cfgj.group_size;

        // Layer sizes as stored: what each layer puts on its device.
        let mut layer_bytes = vec![0u64; config.n_layers];
        for (name, bytes) in st.byte_sizes() {
            if let Some(li) = name
                .strip_prefix("model.layers.")
                .and_then(|r| r.split('.').next())
                .and_then(|i| i.parse::<usize>().ok())
            {
                if let Some(b) = layer_bytes.get_mut(li) {
                    *b += bytes as u64;
                }
            }
        }
        let head_name = if st.get("lm_head.weight").is_ok() {
            "lm_head.weight"
        } else {
            "model.embed_tokens.weight"
        };
        if plan
            .segments
            .iter()
            .any(|s| matches!(s.kind, DeviceKind::Vulkan(_)))
        {
            return Err(crate::tensor::Error::msg(
                "the Vulkan layers read GGUF files only".to_string(),
            ));
        }
        if plan
            .segments
            .iter()
            .any(|s| matches!(s.kind, DeviceKind::OpenCL(_)))
        {
            return Err(crate::tensor::Error::msg(
                "the OpenCL layers read GGUF files only".to_string(),
            ));
        }
        // Each layer on the device its plan segment names.
        let layer_card: Vec<Option<usize>> = plan
            .segments
            .iter()
            .flat_map(|seg| {
                let card = match seg.kind {
                    DeviceKind::Cuda(idx) if cuda_devices.contains_key(&idx) => Some(idx),
                    _ => None,
                };
                (seg.layer_start..seg.layer_end).map(move |_| card)
            })
            .collect();
        if layer_card.len() != config.n_layers {
            return Err(crate::tensor::Error::msg(format!(
                "the plan covers {} layers and the checkpoint has {}",
                layer_card.len(),
                config.n_layers
            )));
        }
        let device_of = |card: Option<usize>| match card {
            Some(idx) => (cuda_devices[&idx].clone(), LayerDevice::Cuda(idx)),
            None => (Device::Cpu, LayerDevice::Cpu),
        };
        // The head goes with the last layer.
        let (device, _) = device_of(layer_card.last().copied().flatten());
        let mut used: Vec<usize> = layer_card.iter().flatten().copied().collect();
        used.dedup();
        info!(
            "AWQ load: {} arch={} layers={} (gs={})",
            cfgj.hf_arch, arch, config.n_layers, group_size
        );
        // The host layers hold their values exactly when the host budget the plan carries holds
        // the exact blocks, and in the 4-bit blocks otherwise.
        let host_layers: Vec<usize> = (0..config.n_layers)
            .filter(|&l| layer_card[l].is_none())
            .collect();
        let budget = plan
            .segments
            .iter()
            .find(|s| matches!(s.kind, DeviceKind::Cpu))
            .map_or(0, |s| s.free_memory_bytes);
        let owned_in = |format| -> u64 {
            host_layers
                .iter()
                .map(|&l| awq_host_layer_bytes(&st, l, format))
                .sum()
        };
        let exact = crate::inference::load::awq::host_block_format(true);
        let host_form = match host_spill_fits(owned_in(exact), budget) {
            true => exact,
            false => crate::inference::load::awq::host_block_format(false),
        };
        if !host_layers.is_empty() {
            let owned = owned_in(host_form);
            // The copies are built at the first prompt, each while the measured budget holds it.
            let copies: u64 = host_layers
                .iter()
                .map(|&l| awq_host_copy_bytes(&st, l, host_form))
                .sum();
            if host_spill_fits(owned, budget) {
                info!(
                    "🧠 host spill admitted: {} layers in {}, {:.1} GB owned of {:.1} GB available, 0.0 GB read from the mapping, up to {:.1} GB more of GEMM copies while the host budget holds them",
                    host_layers.len(),
                    host_form.gguf_name(),
                    owned as f64 / 1e9,
                    budget as f64 / 1e9,
                    copies as f64 / 1e9,
                );
            } else {
                warn!(
                    "host memory: {} AWQ layers hold {:.1} GB on the host in {} and {:.1} GB is available after the safety margin",
                    host_layers.len(),
                    owned as f64 / 1e9,
                    host_form.gguf_name(),
                    budget as f64 / 1e9,
                );
            }
        }

        // Prewarm the fused decode kernels onto a CLEAN device - BEFORE loading
        // the ~336 AWQ weight tensors. Lazily loading the "loken_fused" module
        // after the AWQ weights are resident fails with CUDA "named symbol not
        // found" (a facade module-cache quirk after many custom-module loads);
        // prewarming first sidesteps it.
        #[cfg(feature = "gpu")]
        for idx in used
            .iter()
            .copied()
            .chain(plan.tp_cards.iter().flatten().map(|c| c.index))
        {
            if let Ok(cd) = cuda_devices[&idx].as_cuda_device() {
                let _ = crate::inference::kernel::fused::prewarm_fused_kernels(&cd);
            }
        }

        // A tensor-parallel group splits every layer's heads and feed-forward among its cards,
        // each holding the packed weights of its share.
        let tp = plan.tp_cards.as_ref().filter(|c| c.len() > 1);
        let tp_layout_of_group = match tp {
            Some(cards) => {
                let weights: Vec<f64> = cards.iter().map(|c| c.weight).collect();
                Some(
                    tp_layout(&config, &weights, group_size, Some(group_size), None)
                        .map_err(crate::tensor::Error::msg)?,
                )
            }
            None => None,
        };
        #[cfg(feature = "gpu")]
        let tp_comms = tp.and_then(|cards| {
            let devices = cards
                .iter()
                .map(|c| cuda_devices.get(&c.index).cloned())
                .collect::<Option<Vec<_>>>()?;
            TpComms::new(&devices).map(Arc::new)
        });
        #[cfg(not(feature = "gpu"))]
        let tp_comms: Option<Arc<TpComms>> = None;

        // RoPE tables (full head_dim, YaRN if configured), sized to the KV window, one per
        // device a layer runs on.
        let mut rope: HashMap<Option<usize>, (Tensor, Tensor)> = HashMap::new();
        let group_cards = tp
            .into_iter()
            .flat_map(|cards| cards.iter().map(|c| Some(c.index)));
        for card in layer_card.iter().copied().chain(group_cards) {
            if let std::collections::hash_map::Entry::Vacant(slot) = rope.entry(card) {
                let (dev, _) = device_of(card);
                slot.insert(
                    crate::inference::generic_transformer::rope::precomput_freqs_cis_scaled(
                        config.head_dim,
                        config.rope_freq_base,
                        config.yarn,
                        config.rope_linear,
                        config
                            .effective_max_context()
                            .max(crate::inference::generic_transformer::rope::ROPE_TABLE_SEQ_LEN),
                        &dev,
                    )?,
                );
            }
        }

        // LM head: lm_head.weight, or embed_tokens if tied. F16 on the last layer's card for
        // the cutlass path. A Q8_0 copy on the host, `output_proj`, only where no card copy
        // serves the head. Placed before the layers, so the room each layer's second Marlin
        // layout keeps free need not count it.
        let head_stored = st.load(head_name, &Device::Cpu)?;
        let card_head = device.runs_as_card();
        // This load builds neither an output mixer nor a draft head.
        let output_proj = if host_head_needed(card_head, false, false) {
            Some(crate::tensor::quantized::QMatMul::from_qtensor(
                crate::tensor::quantized::QTensor::quantize(
                    &head_stored.to_dtype(DType::F32)?,
                    crate::tensor::quantized::GgmlDType::Q8_0,
                )?,
            )?)
        } else {
            None
        };
        // A load that keeps values at the model's width holds the head as stored on the card.
        let (output_proj_cuda, output_proj_cuda_qmm, output_proj_dev) = match card_head {
            true if !narrows() => (
                None,
                Some(stored_float_head_tensor(&head_stored, &device)?),
                Some(device.clone()),
            ),
            true => (
                Some(head_stored.to_dtype(DType::F16)?.to_device(&device)?),
                None,
                Some(device.clone()),
            ),
            false => (None, None, None),
        };

        let flags = Arc::new(config.flags.clone());
        // What each layer's cache takes at the size it starts at, K and V in f16, and what a
        // request's work keeps free on a card.
        let kv_per_layer = (2 * config.n_kv_head * config.head_dim * 2) as u64
            * config
                .effective_max_context()
                .min(crate::inference::cache::KV_WORKING_WINDOW_TOKENS) as u64;
        let work = crate::inference::place::runtime_demand::llm_work_reserve(
            config.embedding_length.max(config.ffn_dim),
            crate::inference::engine::llm_engine::PREFILL_CHUNK_TOKENS,
        );
        let mut layers = Vec::with_capacity(config.n_layers);
        let mut layer_devs = Vec::with_capacity(config.n_layers);
        for li in 0..config.n_layers {
            let card = layer_card[li];
            let (dev, dev_enum) = device_of(card);
            let (cos, sin) = &rope[&card];
            if let (Some(cards), Some(layout)) = (tp, tp_layout_of_group.as_ref()) {
                // Every card keeps its share of the layers still to load, of the caches and
                // of the work beside the layer it builds now.
                let ranks = cards.len() as u64;
                let still_to_load: u64 = (li + 1..config.n_layers).map(|l| layer_bytes[l]).sum();
                let keep_free =
                    (still_to_load + kv_per_layer * config.n_layers as u64) / ranks + work;
                let mut shares = Vec::with_capacity(cards.len());
                for (rank, tp_card) in cards.iter().enumerate() {
                    let rank_dev = cuda_devices.get(&tp_card.index).ok_or_else(|| {
                        crate::tensor::Error::msg(format!(
                            "card {} of the tensor-parallel group is not open",
                            tp_card.index
                        ))
                    })?;
                    let (rank_cos, rank_sin) = &rope[&Some(tp_card.index)];
                    let share_config = tp_share_config(&config, layout, rank);
                    let share_flags = Arc::new(GenericLayerFlags {
                        intermediate_size: layout.ffn.get(rank).copied().unwrap_or(0),
                        ..(*flags).clone()
                    });
                    shares.push(build_awq_layer(
                        &st,
                        li,
                        rank_dev,
                        &share_config,
                        share_flags,
                        rank_cos,
                        rank_sin,
                        group_size,
                        keep_free as usize,
                        Some(&AwqShare::of(layout, rank, config.head_dim)),
                        host_form,
                    )?);
                }
                let mut owner = shares.remove(0);
                owner.tp_shards = shares;
                owner.tp_comms = tp_comms.clone();
                layers.push(owner);
                layer_devs.push(LayerDevice::Cuda(cards[0].index));
                continue;
            }
            // What the card must keep beside this layer's second Marlin layout: the layers
            // after it, the caches of all its layers and the work.
            let still_to_load: u64 = (li + 1..config.n_layers)
                .filter(|&l| layer_card[l] == card)
                .map(|l| layer_bytes[l])
                .sum();
            let caches = kv_per_layer * layer_card.iter().filter(|&&c| c == card).count() as u64;
            let keep_free = still_to_load + caches + work;
            layers.push(build_awq_layer(
                &st,
                li,
                &dev,
                &config,
                flags.clone(),
                cos,
                sin,
                group_size,
                keep_free as usize,
                None,
                host_form,
            )?);
            layer_devs.push(dev_enum);
        }

        // Embeddings (CPU - large vocab table), in the dtype the checkpoint stores.
        // A lookup widens the rows it returns to F32.
        let emb = st.load("model.embed_tokens.weight", &Device::Cpu)?;
        // The table also goes to each card that holds layers, as F16, when the card keeps as much
        // room as the table takes: a decoded token's row is then read there by one launch.
        #[cfg(feature = "gpu")]
        let embed_cards = {
            let mut cards = Vec::new();
            // CONVERSION: the card's copy of the table is half precision, whatever the checkpoint stores.
            let half = emb.to_dtype(DType::F16)?;
            let bytes = (half.elem_count() * 2) as u64;
            let mut seen = std::collections::HashSet::new();
            for idx in layer_card.iter().flatten().copied() {
                if !seen.insert(idx) {
                    continue;
                }
                let Some(card) = cuda_devices.get(&idx) else {
                    continue;
                };
                if !crate::inference::moe_cuda::embed_table_fits(idx, bytes) {
                    continue;
                }
                // CONVERSION: the half precision table is stored as it is, for the gather on the card.
                match crate::tensor::quantized::QTensor::quantize_onto(
                    &half,
                    crate::tensor::quantized::GgmlDType::F16,
                    card,
                ) {
                    Ok(on_card) => cards.push(Arc::new(on_card)),
                    Err(e) => warn!("the embedding table stays off card {idx}: {e}"),
                }
            }
            cards
        };
        #[cfg(not(feature = "gpu"))]
        let embed_cards = Vec::new();
        let embeddings = Embedding::new_widening_rows(emb);

        // Final norm - CPU RmsNorm + a GPU copy for the GPU final-norm path.
        let norm_w = st
            .load("model.norm.weight", &Device::Cpu)?
            .to_dtype(DType::F32)?;
        let output_norm =
            WeightedNorm::Rms(RmsNorm::from_tensor(norm_w.clone(), config.rms_norm_eps));
        let output_norm_cuda_weight = if device.runs_as_card() {
            Some(norm_w.to_device(&device)?)
        } else {
            None
        };

        let sliding_window = config.sliding_window;
        Ok(Self {
            adapters: Vec::new(),
            adapter_library: Default::default(),
            config,
            embeddings,
            position_embd: None,
            embed_cards,
            layers,
            first_layer: 0,
            layer_devs,
            vulkan: Default::default(),
            opencl: Default::default(),
            output_norm,
            output_proj,
            // The AWQ safetensors path does not read a logit bias today; the
            // checkpoints wired through it carry none. A phi2-family AWQ model
            // would need it read here, exactly as the GGUF path does.
            output_bias: None,
            capture_feature: false,
            tier_workers: Vec::new(),
            routing_pending: None,
            #[cfg(feature = "gpu")]
            hot_locks: None,
            kept_graphs_at: None,
            #[cfg(feature = "gpu")]
            demand_owner: None,
            #[cfg(feature = "gpu")]
            step_states: None,
            #[cfg(test)]
            failing_checkpoints: Default::default(),
            #[cfg(feature = "gpu")]
            parked_pool: Default::default(),
            verify: Default::default(),
            graph_feature: None,
            last_feature: None,
            spec_window: None,
            spec_recording: false,
            output_proj_cuda,
            output_norm_cuda_weight,
            output_proj_cuda_qmm,
            head_share: 0.0,
            output_proj_dev,
            cuda_devices: cuda_devices.clone(),
            sliding_window,
            mask_cache: HashMap::new(),
            ple_token_embd: None,
            ple_model_proj: None,
            ple_proj_norm: None,
            ple_dim: 0,
            graph_hidden_buffer: None,
            graph_work_buffer: None,
            #[cfg(feature = "gpu")]
            graph_hops: Vec::new(),
            graph_logits_buffer: None,
            graph_alive_tensors_model: Vec::new(),
            graph_proven: 0,
            graph_generation: 0,
            graph_instance: super::graph::next_graph_instance(),
            graph_state_groups: None,
            workspace_pre_grown: false,
            #[cfg(feature = "gpu")]
            blas_leases: Vec::new(),
            graph_pos: 0,
            kv_snapshots: Vec::new(),
            cache_scope: Default::default(),
            kv_snapshot_tick: 0,
            kv_lease: None,
            prefix_boundary: None,
            prefix_covered: 0,
            decode_reserve: 0,
            prefill_row_bytes: Default::default(),
            layer_major_rows: Default::default(),
            layer_major_estimate: Default::default(),
            held_graphs: Default::default(),
            answer_tokens: 0,
            ahead_refused: usize::MAX,
            context_need: 0,
            prefill_fit: Default::default(),
            hybrid_cache: None,
            spliced_vision: None,
            #[cfg(feature = "audio")]
            spliced_audio: None,
            host_experts_hot: None,
            output_hyper: None,
            ngram: None,
            draft: None,
            wide_sparse: None,
        })
    }
}

/// Whether the host Q8_0 copy of the output head has to be built.
///
/// The card copy serves every token when it exists.
/// An output mixer and a draft head read the head through a quantised card matmul only,
/// so with a dense card copy they read the host copy.
/// The logit bias is added to the logits after the head and never reads it.
fn host_head_needed(card_copy: bool, output_mixer: bool, draft_head: bool) -> bool {
    !card_copy || output_mixer || draft_head
}

/// Whether a card copy of the output head serves every row the head reads.
///
/// The forward takes the card copy only for rows that leave the last layer on a card.
/// Rows that leave it on the host read the host copy.
fn card_serves_head(card_copy: bool, last_layer_on_card: bool) -> bool {
    card_copy && last_layer_on_card
}

/// Whether a host spill of `want` bytes fits the budget the planner measured.
///
/// Separated from the loader so the REFUSING side can be tested: exercising it
/// for real means filling host RAM, which is the failure this prevents. A guard
/// nobody has seen say no is a guard nobody knows anything about - this one sat
/// unread for months while the machine swapped.
///
/// A budget of zero means the planner supplied none (a plan with no CPU segment,
/// or one predating this field being carried); admit rather than block a load on
/// a number that was never measured.
fn host_spill_fits(want: u64, budget: u64) -> bool {
    budget == 0 || want <= budget
}

/// Whether a fused copy of `parts` may be built: a card holds the fused blocks alone, and a host
/// layer keeps the copy beside the views of the file, so it is built when the host has the
/// room for it now.
fn host_copy_fits(on_card: bool, parts: &[&QTensor]) -> bool {
    on_card || {
        let bytes: u64 = parts
            .iter()
            .map(|p| {
                let d = p.dtype();
                (p.shape().elem_count() / d.block_size() * d.type_size()) as u64
            })
            .sum();
        bytes <= crate::inference::place::layer_executor::host_spill_budget_bytes()
    }
}

/// The Phase 2 workers that fit in `room` bytes, each taking `per_worker`, with one worker's
/// slack kept free.
/// At least 1 and at most `threads`.
/// Every thread when the room is unbounded or a worker takes nothing.
fn phase2_workers(room: u64, per_worker: u64, threads: usize) -> usize {
    let threads = threads.max(1);
    if per_worker == 0 || room == u64::MAX {
        return threads;
    }
    ((room.saturating_sub(per_worker) / per_worker) as usize).clamp(1, threads)
}

#[cfg(test)]
mod host_head_tests {
    use super::host_head_needed;

    #[test]
    fn a_head_on_the_host_builds_the_host_copy() {
        assert!(host_head_needed(false, false, false));
    }

    #[test]
    fn a_card_copy_alone_skips_the_host_copy() {
        assert!(!host_head_needed(true, false, false));
    }

    #[test]
    fn an_output_mixer_keeps_the_host_copy_beside_the_card_copy() {
        assert!(host_head_needed(true, true, false));
    }

    #[test]
    fn a_draft_head_keeps_the_host_copy_beside_the_card_copy() {
        assert!(host_head_needed(true, false, true));
    }

    #[test]
    fn a_host_head_stays_built_whatever_else_is_present() {
        assert!(host_head_needed(false, true, true));
    }

    #[test]
    fn a_card_copy_serves_the_head_when_the_last_layer_runs_on_a_card() {
        assert!(super::card_serves_head(true, true));
    }

    #[test]
    fn rows_that_leave_the_last_layer_on_the_host_read_the_host_copy() {
        assert!(!super::card_serves_head(true, false));
        assert!(!super::card_serves_head(false, true));
    }
}

#[cfg(test)]
mod host_spill_admission_tests {
    use super::host_spill_fits;

    #[test]
    fn refuses_a_spill_larger_than_the_budget() {
        assert!(!host_spill_fits(30_000_000_000, 12_000_000_000));
    }

    #[test]
    fn admits_a_spill_that_fits() {
        // The real figures measured for deepseek-r1:70b on this box.
        assert!(host_spill_fits(13_800_000_000, 55_700_000_000));
    }

    #[test]
    fn admits_when_the_planner_supplied_no_budget() {
        // Zero means unmeasured, not "no room": blocking on it would refuse every
        // plan built without a CPU segment.
        assert!(host_spill_fits(99_000_000_000, 0));
    }

    #[test]
    fn the_boundary_admits_and_one_byte_past_it_refuses() {
        assert!(host_spill_fits(1_000, 1_000));
        assert!(!host_spill_fits(1_001, 1_000));
    }

    /// The host's room bounds the Phase 2 workers, 1 worker at the least.
    #[test]
    fn phase2_workers_fit_the_room_they_are_given() {
        use super::phase2_workers;
        // 10 workers of 100 bytes fit in 1100 with 1 worker's slack.
        assert_eq!(phase2_workers(1_100, 100, 20), 10);
        // A room smaller than 1 worker still builds, 1 layer at a time.
        assert_eq!(phase2_workers(50, 100, 20), 1);
        assert_eq!(phase2_workers(0, 100, 20), 1);
        // The threads cap the count.
        assert_eq!(phase2_workers(u64::MAX - 1, 100, 8), 8);
        // An unbounded room or a worker that takes nothing uses every thread.
        assert_eq!(phase2_workers(u64::MAX, 100, 8), 8);
        assert_eq!(phase2_workers(1_000, 0, 8), 8);
    }
}

#[cfg(test)]
mod split_tests {
    use super::*;

    /// A cache window is cut to what the card holds beside the weights, with room left over.
    #[cfg(feature = "vulkan")]
    #[test]
    fn the_cache_window_leaves_the_card_room() {
        let gib = 1u64 << 30;
        // Sixteen GiB, three of weights, a 136 KiB token over the whole stack.
        let fit = cache_tokens_that_fit(16 * gib, 3 * gib, 136 * 1024);
        assert!(fit.is_multiple_of(256));
        let held = fit as u64 * 136 * 1024 + 3 * gib;
        assert!(
            held < 14 * gib,
            "the cache and weights take {held} of 16 GiB"
        );
        assert!(
            fit > 60_000,
            "the cache is not cut more than it needs: {fit}"
        );
        // Weights alone fill the card: no cache.
        assert_eq!(cache_tokens_that_fit(4 * gib, 4 * gib, 136 * 1024), 0);
    }

    /// Four-bit float weights keep the feed-forward's output projection in six bits.
    #[test]
    fn the_output_projection_of_the_feed_forward_keeps_six_bits_in_a_four_bit_stack() {
        use crate::tensor::quantized::GgmlDType;
        assert_eq!(ffn_down_format(GgmlDType::Q4K), GgmlDType::Q6K);
        assert_eq!(ffn_down_format(GgmlDType::Q8_0), GgmlDType::Q8_0);
    }

    /// A float checkpoint keeps its stored format where the plan fits it, and is rebuilt in the
    /// widest block format that fits where it does not. A checkpoint with block projections
    /// keeps the rule of block files.
    #[test]
    fn a_float_checkpoint_runs_as_stored_where_it_fits() {
        use crate::inference::place::layer_executor::HeteroSegment;
        use crate::tensor::quantized::GgmlDType;
        let seg = |kind, start, end| HeteroSegment {
            kind,
            layer_start: start,
            layer_end: end,
            free_memory_bytes: 0,
        };
        let plan = |segments| HeteroPlan {
            segments,
            tp_cards: None,
            total_layers: 4,
            host_experts_from: None,
        };
        let cards = plan(vec![seg(DeviceKind::Cuda(0), 0, 4)]);
        let split = plan(vec![
            seg(DeviceKind::Cuda(0), 0, 2),
            seg(DeviceKind::Cpu, 2, 4),
        ]);
        let host = plan(vec![seg(DeviceKind::Cpu, 0, 4)]);
        let by_plan = |p: &HeteroPlan, w: &CheckpointWeights, spare| {
            float_projection_format(FloatWeights::ByPlan, p, w, spare)
        };
        // 1024 elements of projections, 256 of them the feed-forward's output: 2 KiB in BF16.
        let bf16 = CheckpointWeights {
            float: Some(GgmlDType::BF16),
            projection_bytes: 2048,
            projection_elems: 768,
            down_elems: 256,
            other_bytes: 0,
        };
        let q8 = bf16.bytes_in(Some(GgmlDType::Q8_0));
        let q4 = bf16.bytes_in(Some(GgmlDType::Q4K));
        assert_eq!(bf16.bytes_in(None), 2048);
        assert_eq!(q8, 1024 / 32 * 34);
        assert_eq!(q4, 768 / 256 * 144 + 256 / 256 * 210);
        // Cards hold what the plan gave them as stored.
        assert_eq!(by_plan(&cards, &bf16, 0), None);
        // The host holds its share of the stack, half of it in the split plan.
        assert_eq!(by_plan(&host, &bf16, 2048), None);
        assert_eq!(by_plan(&split, &bf16, 1024), None);
        assert_eq!(by_plan(&host, &bf16, q8), Some(GgmlDType::Q8_0));
        assert_eq!(by_plan(&split, &bf16, q8 / 2), Some(GgmlDType::Q8_0));
        assert_eq!(by_plan(&host, &bf16, q4), Some(GgmlDType::Q4K));
        // Nothing fits: the stored format, read from the mapping.
        assert_eq!(by_plan(&host, &bf16, 1), None);
        assert_eq!(by_plan(&split, &bf16, 1), None);
        // A block checkpoint's stray float matrices.
        let block = CheckpointWeights {
            float: None,
            other_bytes: 100,
            ..bf16
        };
        assert_eq!(by_plan(&cards, &block, 0), Some(GgmlDType::Q8_0));
        assert_eq!(by_plan(&split, &block, u64::MAX), Some(GgmlDType::Q4K));
        assert_eq!(by_plan(&host, &block, 1 << 20), Some(GgmlDType::Q8_0));
        assert_eq!(by_plan(&host, &block, 2000), Some(GgmlDType::Q4K));
    }

    /// `reference` keeps a float checkpoint as stored whether or not it fits, `fast` rebuilds it
    /// in four bits whether or not it fits, and `balanced` is the ladder.
    #[test]
    fn the_fidelity_level_maps_onto_the_ladder() {
        use crate::inference::place::layer_executor::HeteroSegment;
        use crate::tensor::quantized::GgmlDType;
        let host = HeteroPlan {
            segments: vec![HeteroSegment {
                kind: DeviceKind::Cpu,
                layer_start: 0,
                layer_end: 4,
                free_memory_bytes: 0,
            }],
            tp_cards: None,
            total_layers: 4,
            host_experts_from: None,
        };
        let bf16 = CheckpointWeights {
            float: Some(GgmlDType::BF16),
            projection_bytes: 2048,
            projection_elems: 768,
            down_elems: 256,
            other_bytes: 0,
        };
        let block = CheckpointWeights {
            float: None,
            other_bytes: 100,
            ..bf16
        };
        for w in [&bf16, &block] {
            for spare in [1, 2048] {
                assert_eq!(
                    float_projection_format(FloatWeights::AsStored, &host, w, spare),
                    None
                );
                assert_eq!(
                    float_projection_format(FloatWeights::FourBit, &host, w, spare),
                    Some(GgmlDType::Q4K)
                );
            }
        }
        assert_eq!(
            float_projection_format(FloatWeights::ByPlan, &host, &bf16, 2048),
            None
        );
        assert_eq!(
            float_projection_format(FloatWeights::ByPlan, &host, &bf16, 1),
            None
        );
    }

    /// The legacy rule for block files, kept for their stray float matrices.
    #[test]
    fn stray_float_matrices_of_a_block_file_take_eight_bits_where_the_file_fits() {
        use crate::inference::place::layer_executor::HeteroSegment;
        use crate::tensor::quantized::GgmlDType;
        let seg = |kind, start, end| HeteroSegment {
            kind,
            layer_start: start,
            layer_end: end,
            free_memory_bytes: 0,
        };
        let plan = |segments| HeteroPlan {
            segments,
            tp_cards: None,
            total_layers: 4,
            host_experts_from: None,
        };
        let cards = plan(vec![seg(DeviceKind::Cuda(0), 0, 4)]);
        let split = plan(vec![
            seg(DeviceKind::Cuda(0), 0, 2),
            seg(DeviceKind::Cpu, 2, 4),
        ]);
        let host = plan(vec![seg(DeviceKind::Cpu, 0, 4)]);
        let file = |bytes| CheckpointWeights {
            other_bytes: bytes,
            ..CheckpointWeights::default()
        };
        let by_plan = |p: &HeteroPlan, w: &CheckpointWeights, spare| {
            float_projection_format(FloatWeights::ByPlan, p, w, spare)
        };
        assert_eq!(by_plan(&cards, &file(1 << 40), 0), Some(GgmlDType::Q8_0));
        assert_eq!(by_plan(&split, &file(1), 1 << 40), Some(GgmlDType::Q4K));
        assert_eq!(by_plan(&host, &file(100), 200), Some(GgmlDType::Q8_0));
        assert_eq!(by_plan(&host, &file(300), 200), Some(GgmlDType::Q4K));
    }

    #[test]
    fn a_q_projection_splits_into_q_and_gate_per_head() {
        let (heads, hd, hidden) = (3usize, 2usize, 4usize);
        let rows = 2 * heads * hd;
        // Row r holds the value r in every column.
        let data: Vec<f32> = (0..rows).flat_map(|r| vec![r as f32; hidden]).collect();
        let w = Tensor::from_vec(data, (rows, hidden), &Device::Cpu).unwrap();
        let qt = QTensor::quantize_onto(&w, crate::tensor::quantized::GgmlDType::F32, &Device::Cpu)
            .unwrap();
        let (q, gate) = split_q_gate(qt, heads, &Device::Cpu).unwrap();
        let first_col = |t: QTensor| -> Vec<f32> {
            let d = t.dequantize(&Device::Cpu).unwrap();
            assert_eq!(d.dims(), [heads * hd, hidden]);
            d.to_vec2::<f32>().unwrap().iter().map(|r| r[0]).collect()
        };
        assert_eq!(first_col(q), vec![0., 1., 4., 5., 8., 9.]);
        assert_eq!(first_col(gate), vec![2., 3., 6., 7., 10., 11.]);
    }
}

#[cfg(test)]
mod source_tests {
    use super::*;
    use crate::tensor::gguf_write::{write_gguf_with_metadata, GgufEntry};
    use crate::tensor::quantized::gguf_file::Value;
    use crate::tensor::quantized::gguf_source::SplitGguf;

    const LAYERS: usize = 2;

    fn entries() -> Vec<GgufEntry> {
        super::super::tiny_model::entries(LAYERS)
    }

    fn metadata() -> Vec<(String, Value)> {
        super::super::tiny_model::metadata(LAYERS)
    }

    fn logits(mut model: GenericHeteroTransformer) -> Vec<f32> {
        let ids = Tensor::from_vec(vec![1u32, 4, 2, 9], (1usize, 4usize), &Device::Cpu).unwrap();
        model
            .forward(&ids, 0)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    }

    /// Embeddings that are the model's own rows for some tokens, spliced over a placeholder,
    /// give the logits of those tokens read as text, and the next decode position is the
    /// length of the sequence they make.
    #[test]
    fn spliced_embeddings_stand_for_the_tokens_they_replace() {
        let dir = crate::test_dir("loken-splice");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.gguf");
        write_gguf_with_metadata(&path, &metadata(), &entries()).unwrap();
        let plan = HeteroPlan::calculate_with_kv(LAYERS, 1 << 20, &[], &[], 1.0, 0);
        let none = HashMap::new();
        let load = || {
            let g = crate::tensor::quantized::gguf_file::open_mapped(&path).unwrap();
            let bytes = g.mmap.clone();
            GenericHeteroTransformer::from_gguf(g.content, &bytes[..], &none, &plan).unwrap()
        };
        let want = logits(load());

        let mut model = load();
        let rows = model
            .embeddings
            .forward(&Tensor::from_vec(vec![4u32, 2], (1usize, 2usize), &Device::Cpu).unwrap())
            .unwrap();
        // 1, [placeholder], 9 with the placeholder standing for 4, 2.
        let prompt = [1u32, 0, 9];
        let (got, next) = model.forward_spliced_audio(&prompt, 1, &rows).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let got = got.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(
            next, 4,
            "the sequence is the prompt less the placeholder plus the rows"
        );
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(worst < 1e-5, "spliced logits differ by {worst}");
    }

    /// A model written as two parts, blocks divided between them, loads to the logits of the
    /// same model in one file: which part a tensor sits in does not matter. A part opened alone
    /// is refused.
    #[test]
    fn a_split_set_loads_like_one_file() {
        let dir = crate::test_dir("loken-source");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let plan = HeteroPlan::calculate_with_kv(LAYERS, 1 << 20, &[], &[], 1.0, 0);
        let none = HashMap::new();

        let single = dir.join("one.gguf");
        write_gguf_with_metadata(&single, &metadata(), &entries()).unwrap();
        let g = crate::tensor::quantized::gguf_file::open_mapped(&single).unwrap();
        let bytes = g.mmap.clone();
        let want = logits(
            GenericHeteroTransformer::from_gguf(g.content, &bytes[..], &none, &plan).unwrap(),
        );

        let (first, second): (Vec<_>, Vec<_>) = entries()
            .into_iter()
            .partition(|e| !e.name.starts_with("blk.1."));
        let with = |no: u32| {
            let mut m = metadata();
            m.push(("split.count".to_string(), Value::U32(2)));
            m.push(("split.no".to_string(), Value::U32(no)));
            m
        };
        let (p1, p2) = (
            dir.join("set-00001-of-00002.gguf"),
            dir.join("set-00002-of-00002.gguf"),
        );
        write_gguf_with_metadata(&p1, &with(0), &first).unwrap();
        write_gguf_with_metadata(&p2, &with(1), &second).unwrap();

        let part = crate::tensor::quantized::gguf_file::open_mapped(&p1).unwrap();
        let part_bytes = part.mmap.clone();
        let refused =
            GenericHeteroTransformer::from_gguf(part.content, &part_bytes[..], &none, &plan);
        assert!(
            refused
                .err()
                .is_some_and(|e| e.to_string().contains("part 1 of a 2-part")),
            "a part alone must not build an incomplete model"
        );

        let set = SplitGguf::open(&p1).unwrap();
        let got = logits(
            GenericHeteroTransformer::from_split_gguf(
                &set,
                &none,
                &plan,
                crate::inference::engine::llm_engine::KvQuant::Off,
                None,
                false,
                false,
            )
            .unwrap(),
        );
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(got, want, "the split set changed the logits");
    }

    /// A part listed under other names reads each tensor over the stored one: the rows it
    /// takes, the dimensions of one dropped, a norm stored one less read one more. The stored
    /// names leave the set.
    #[test]
    fn a_relisted_part_reads_its_tensors_as_listed() {
        use crate::tensor::quantized::gguf_source::Relisted;
        use crate::tensor::quantized::GgmlDType;
        let dir = crate::test_dir("loken-relist");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("m.gguf");
        write_gguf_with_metadata(&model, &metadata(), &entries()).unwrap();
        let cols = 32;
        let values = |n: usize, at: f32| -> Vec<f32> { (0..n).map(|i| at + i as f32).collect() };
        let f32_entry = |name: &str, dims: Vec<usize>, v: &[f32]| GgufEntry {
            name: name.to_string(),
            dims,
            dtype: GgmlDType::F32,
            data: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        };
        let (w, n, g) = (values(4 * cols, 0.0), values(cols, 0.5), values(cols, 7.0));
        let stack = values(2 * 4 * cols, -100.0);
        let head = dir.join("m.mtp.gguf");
        write_gguf_with_metadata(
            &head,
            &[],
            &[
                f32_entry("w", vec![4, cols], &w),
                f32_entry("n", vec![cols], &n),
                f32_entry("g", vec![1, cols], &g),
                f32_entry("s", vec![2, 4, cols], &stack),
            ],
        )
        .unwrap();
        let mut set = SplitGguf::open_with(&model, std::slice::from_ref(&head)).unwrap();
        let listed = |name: &str, source: &str, rows, plus_one| Relisted {
            name: name.to_string(),
            source: source.to_string(),
            rows,
            plus_one,
            held: None,
        };
        let q8 = GgmlDType::Q8_0;
        set.relist(
            1,
            &[
                listed("rows", "w", Some((1, 2)), false),
                listed("norm", "n", None, true),
                listed("gate", "g", None, false),
                Relisted {
                    held: Some(q8),
                    ..listed("halves", "s", Some((2, 2)), false)
                },
            ],
        )
        .unwrap();
        assert_eq!(set.merged_content().tensor_infos["halves"].ggml_dtype, q8);
        let source = TensorSource::of_split(&set);
        let read = |name: &str| -> (Vec<usize>, Vec<f32>) {
            let t = source
                .read(name, &Device::Cpu)
                .unwrap()
                .dequantize(&Device::Cpu)
                .unwrap();
            (
                t.dims().to_vec(),
                t.flatten_all().unwrap().to_vec1().unwrap(),
            )
        };
        assert_eq!(read("rows"), (vec![2, cols], w[cols..3 * cols].to_vec()));
        let plus: Vec<f32> = n.iter().map(|v| v + 1.0).collect();
        assert_eq!(read("norm"), (vec![cols], plus));
        assert_eq!(read("gate"), (vec![cols], g.clone()));
        assert!(source.read_opt("w", &Device::Cpu).unwrap().is_none());
        // The last two rows of each matrix of the stack, quantised as they are read.
        let picked: Vec<f32> = (0..2)
            .flat_map(|l| stack[(l * 4 + 2) * cols..(l * 4 + 4) * cols].to_vec())
            .collect();
        let want = QTensor::quantize(
            &Tensor::from_vec(picked, (2, 2, cols), &Device::Cpu).unwrap(),
            q8,
        )
        .unwrap()
        .dequantize(&Device::Cpu)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
        assert_eq!(read("halves"), (vec![2, 2, cols], want));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod host_layer_bytes_tests {
    use super::*;

    /// A layer's bytes split into what the process owns and what it reads from the mapping, and
    /// a source that is not mapped owns all of them.
    #[test]
    fn a_layer_is_owned_or_mapped_and_a_copied_source_owns_it_all() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/vectors/qwen4exp");
        let bytes = std::fs::read(dir.join("toy.gguf")).unwrap();
        let content = gguf_file::Content::read(&mut std::io::Cursor::new(&bytes)).unwrap();
        let total: u64 = content
            .tensor_infos
            .iter()
            .filter(|(n, _)| n.starts_with("blk.1."))
            .map(|(_, t)| t.size_in_bytes() as u64)
            .sum();
        assert!(total > 0);
        let part = |owner| TensorSource {
            parts: vec![TensorPart {
                content: &content,
                bytes: &bytes,
                owner,
            }],
            owner: HashMap::new(),
            hf_rows: false,
            adjacent_rope: false,
            wide_floats: false,
            split: None,
            dense: None,
            count: LoadCount::none(),
        };
        let (owned, mapped) = part(None).host_layer_bytes(1);
        assert_eq!((owned, mapped), (total, 0));
        let pinned: std::sync::Arc<dyn std::any::Any + Send + Sync> = std::sync::Arc::new(());
        let (owned, mapped) = part(Some(pinned)).host_layer_bytes(1);
        assert_eq!(owned + mapped, total);
    }
}

#[cfg(test)]
mod load_progress_tests {
    use super::*;
    use crate::inference::serve::progress::{phase, scoped, SharedProgressFn};
    use std::sync::{Arc, Mutex};

    type Records = Arc<Mutex<Vec<(String, usize, usize)>>>;

    fn recorder() -> (Records, SharedProgressFn) {
        let got: Records = Arc::new(Mutex::new(Vec::new()));
        let sink = got.clone();
        let report: SharedProgressFn = Arc::new(move |p: &str, d: usize, t: usize| {
            sink.lock().unwrap().push((p.to_string(), d, t));
        });
        (got, report)
    }

    /// A load inside a published reporter counts bytes against the sum of the sizes the file
    /// lists, never past it, and ends on it.
    #[test]
    fn a_gguf_load_counts_its_bytes_up_to_the_file_total() {
        let path = super::super::tiny_model::write("progress", 2);
        let file_total: usize = {
            let g = crate::tensor::quantized::gguf_file::open_mapped(&path).unwrap();
            g.content
                .tensor_infos
                .values()
                .map(|i| i.size_in_bytes())
                .sum()
        };
        let (got, report) = recorder();
        let model = scoped::with(report, || super::super::tiny_model::load(&path, 2));
        drop(model);
        super::super::tiny_model::remove(&path);
        let got = got.lock().unwrap();
        assert!(
            got.len() > 2,
            "counted per tensor, got {} records",
            got.len()
        );
        assert!(got
            .iter()
            .all(|(p, _, t)| p == phase::LOAD_MODEL && *t == file_total));
        assert!(got.iter().all(|(_, d, t)| d <= t));
        assert_eq!(got.last().map(|(_, d, _)| *d), Some(file_total));
    }

    /// Outside a published reporter a source holds none and counts nothing.
    #[test]
    fn a_gguf_source_built_without_a_reporter_counts_nothing() {
        let path = super::super::tiny_model::write("progress-none", 1);
        let g = crate::tensor::quantized::gguf_file::open_mapped(&path).unwrap();
        let bytes = g.mmap.clone();
        let source = TensorSource::one(&g.content, &bytes[..]);
        source.read("token_embd.weight", &Device::Cpu).unwrap();
        assert!(source.count.report.is_none());
        assert_eq!(
            source.count.done.load(std::sync::atomic::Ordering::Relaxed),
            0
        );
        super::super::tiny_model::remove(&path);
    }
}

#[cfg(test)]
mod card_format_tests {
    use super::*;
    use crate::tensor::quantized::GgmlDType;

    fn values(n: usize) -> Tensor {
        let v: Vec<f32> = (0..n)
            .map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0)
            .collect();
        Tensor::from_vec(v, (2usize, n / 2), &Device::Cpu).unwrap()
    }

    /// A weight read on the host for a card takes the format the read onto the card gives it.
    /// A format no card kernel reads is requantised to Q8_0 from its own values.
    /// A format the card reads stays as stored.
    /// An expert stack keeps a format the experts' kernels read.
    #[test]
    #[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]
    fn a_weight_bound_for_a_card_takes_a_format_the_card_reads() {
        let w = values(1024);
        let ternary = QTensor::quantize(&w, GgmlDType::Tq2_0).unwrap();
        let held = card_requantised(&ternary)
            .unwrap()
            .expect("no card kernel reads TQ2_0");
        assert_eq!(held.dtype(), GgmlDType::Q8_0);
        assert_eq!(held.shape().dims(), ternary.shape().dims());
        let want = ternary.dequantize(&Device::Cpu).unwrap();
        let again = QTensor::quantize(&want, GgmlDType::Q8_0).unwrap();
        let bits = |q: &QTensor| q.data().unwrap().into_owned();
        assert_eq!(bits(&held), bits(&again), "the stored values requantised");

        let k_quant = QTensor::quantize(&w, GgmlDType::Q4K).unwrap();
        assert!(card_requantised(&k_quant).unwrap().is_none());
        assert_eq!(card_readable(k_quant).unwrap().dtype(), GgmlDType::Q4K);

        assert!(card_requantises(GgmlDType::Iq4Nl, false));
        assert!(!card_requantises(GgmlDType::Iq4Nl, true));
        assert!(card_requantises(GgmlDType::Iq1S, false));
        assert!(!card_requantises(GgmlDType::Iq1S, true));
        assert!(card_requantises(GgmlDType::Tq1_0, true));
        assert!(card_requantises(GgmlDType::NvFp4, true));
        assert!(!card_requantises(GgmlDType::Q8_0, false));
    }

    /// A stack rebuilt row by row, its factors folded in, holds the blocks the whole decode
    /// of the stack gives.
    #[test]
    fn a_stack_rebuilt_by_rows_equals_its_whole_decode() {
        let (experts, rows, cols) = (3usize, 4usize, 256usize);
        let v: Vec<f32> = (0..experts * rows * cols)
            .map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0)
            .collect();
        let t = Tensor::from_vec(v, (experts, rows, cols), &Device::Cpu).unwrap();
        let stack = QTensor::quantize(&t, GgmlDType::Q4K).unwrap();
        let factors: Vec<f32> = (0..experts * rows).map(|i| 0.5 + i as f32 / 8.0).collect();
        let scale =
            crate::tensor::quantized::OutScale::new(factors, &[experts, rows, cols]).unwrap();
        let scaled = QTensor::quantize(&t, GgmlDType::Q4K)
            .unwrap()
            .with_out_scale(Some(scale.clone()))
            .unwrap();
        let whole =
            QTensor::quantize(&scaled.dequantize(&Device::Cpu).unwrap(), GgmlDType::Q8_0).unwrap();
        let by_rows = rebuilt_by_rows(&stack, Some(&scale), GgmlDType::Q8_0).unwrap();
        assert_eq!(by_rows.dims, vec![experts, rows, cols]);
        assert_eq!(by_rows.data(), &whole.data().unwrap()[..]);
        let unscaled =
            QTensor::quantize(&stack.dequantize(&Device::Cpu).unwrap(), GgmlDType::F32).unwrap();
        let wide = rebuilt_by_rows(&stack, None, GgmlDType::F32).unwrap();
        assert_eq!(wide.data(), &unscaled.data().unwrap()[..]);
    }
}
