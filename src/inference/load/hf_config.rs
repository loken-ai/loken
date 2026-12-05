//! What a Hugging Face `config.json` says, as the header keys the loader reads.
//!
//! A checkpoint's `architectures[0]` selects a row of [`CLASSES`]: the tag of the architecture
//! its tensors are read as, the layout that names them (`generic_transformer/dense_layouts.rs`),
//! and the few conventions the class fixes. Everything else is a key of the configuration, read
//! under the names the publishers use for it.

use super::awq_loader::AwqConfigJson;
use crate::tensor::quantized::gguf_file::Value;
use serde_json::Value as Json;

/// The tensor layouts the classes share; `dense_layouts.rs` says what each names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutKind {
    Llama,
    Native,
    Mixtral,
    QwenMoe,
    GraniteMoe,
    Yi,
    InternLm2,
    BigCode,
    Starcoder2,
    Phi,
    Phi3,
    ChatGlm,
    Glm4,
    Olmo2,
    Falcon,
    GptNeoX,
    Dbrx,
    Mpt,
    Gemma,
    Gemma2,
    Gemma4,
    GptOss,
    Lfm2,
    Lfm2Moe,
    Qwen3Next,
    Qwen35,
    Qwen35Moe,
    NemotronH,
    Dragon,
    GlmMoeDsa,
    NativeLatent,
    Qwen3Tts,
    Qwen3TtsCodePredictor,
    Qwen3TtsCodec,
    Mimi,
    FlowLm,
}

/// The route that serves a class's checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Route {
    /// The text route: chat and completion requests.
    Text,
    /// A component of a speech model, served by the speech route.
    Speech,
}

impl Route {
    /// The kind of model the route serves.
    pub fn kind(self) -> &'static str {
        match self {
            Route::Text => "text",
            Route::Speech => "speech",
        }
    }

    /// The endpoint of the route.
    pub fn endpoint(self) -> &'static str {
        match self {
            Route::Text => "/v1/chat/completions",
            Route::Speech => "/v1/audio/speech",
        }
    }
}

/// One class a checkpoint's configuration can name.
#[derive(Debug, Clone, Copy)]
pub struct HfClass {
    pub class: &'static str,
    /// The architecture tag the model is built as.
    pub arch: &'static str,
    /// The tensor layout of the class.
    pub layout: LayoutKind,
    /// The class rotates adjacent lanes of a head, which the loader's pairing then follows
    /// whatever the tag's GGUF files hold.
    pub adjacent_rope: bool,
    /// The ungated feed-forward runs the error-function GELU, which the tag's GGUF files run
    /// in its tanh form.
    pub erf_gelu: bool,
    /// An AWQ checkpoint of the class is read.
    pub awq: bool,
    /// The share of a head the class rotates when its configuration does not say.
    pub partial_rotary: Option<f32>,
    /// Period of the sliding-window layers when the configuration gives a window and no list.
    pub window_period: Option<usize>,
    /// Every layer is windowed when the configuration gives a window and no list.
    pub window_every_layer: bool,
    /// The router scores experts by sigmoid, which the configuration does not say.
    pub sigmoid_router: bool,
    /// Attention and the feed-forward read the same block input when the configuration does
    /// not say `use_parallel_residual`.
    pub parallel_residual: bool,
    /// The dotted path of the object that holds the text model's fields.
    pub text_config: &'static str,
    /// The route that serves a checkpoint of the class.
    pub route: Route,
}

const fn class(class: &'static str, arch: &'static str, layout: LayoutKind) -> HfClass {
    HfClass {
        class,
        arch,
        layout,
        adjacent_rope: false,
        erf_gelu: false,
        awq: false,
        partial_rotary: None,
        window_period: None,
        window_every_layer: false,
        sigmoid_router: false,
        parallel_residual: false,
        text_config: "text_config",
        route: Route::Text,
    }
}

const fn awq(c: HfClass) -> HfClass {
    HfClass { awq: true, ..c }
}

const fn adjacent(c: HfClass) -> HfClass {
    HfClass {
        adjacent_rope: true,
        ..c
    }
}

const fn erf_gelu(c: HfClass) -> HfClass {
    HfClass {
        erf_gelu: true,
        ..c
    }
}

const fn windowed(c: HfClass, period: usize) -> HfClass {
    HfClass {
        window_period: Some(period),
        ..c
    }
}

const fn windowed_everywhere(c: HfClass) -> HfClass {
    HfClass {
        window_every_layer: true,
        ..c
    }
}

const fn sigmoid(c: HfClass) -> HfClass {
    HfClass {
        sigmoid_router: true,
        ..c
    }
}

const fn parallel_residual(c: HfClass) -> HfClass {
    HfClass {
        parallel_residual: true,
        ..c
    }
}

const fn partial(c: HfClass, share: f32) -> HfClass {
    HfClass {
        partial_rotary: Some(share),
        ..c
    }
}

const fn fields_under(c: HfClass, text_config: &'static str) -> HfClass {
    HfClass { text_config, ..c }
}

const fn speech(c: HfClass) -> HfClass {
    HfClass {
        route: Route::Speech,
        ..c
    }
}

/// The classes a checkpoint can name, and what each is read as.
// ARCH-NAME-EXEMPT: the `architectures` classes a checkpoint's configuration declares, and
// the tags they are translated to.
pub const CLASSES: &[HfClass] = &[
    awq(class("LlamaForCausalLM", "llama", LayoutKind::Llama)),
    awq(class("MistralForCausalLM", "llama", LayoutKind::Llama)),
    awq(class("Mistral3ForCausalLM", "llama", LayoutKind::Llama)),
    awq(class(
        "MistralForConditionalGeneration",
        "llama",
        LayoutKind::Llama,
    )),
    awq(class(
        "Mistral3ForConditionalGeneration",
        "llama",
        LayoutKind::Llama,
    )),
    awq(class(
        "VoxtralForConditionalGeneration",
        "llama",
        LayoutKind::Llama,
    )),
    class("MixtralForCausalLM", "llama", LayoutKind::Mixtral),
    awq(class("Qwen2ForCausalLM", "qwen2", LayoutKind::Llama)),
    awq(class("Qwen3ForCausalLM", "qwen3", LayoutKind::Llama)),
    class("Qwen3MoeForCausalLM", "qwen3moe", LayoutKind::QwenMoe),
    class("Qwen3NextForCausalLM", "qwen3next", LayoutKind::Qwen3Next),
    class("Qwen3_5ForCausalLM", "qwen35", LayoutKind::Qwen35),
    class(
        "Qwen3_5ForConditionalGeneration",
        "qwen35",
        LayoutKind::Qwen35,
    ),
    class("Qwen3_5MoeForCausalLM", "qwen35moe", LayoutKind::Qwen35Moe),
    class(
        "Qwen3_5MoeForConditionalGeneration",
        "qwen35moe",
        LayoutKind::Qwen35Moe,
    ),
    class("SmolLM3ForCausalLM", "smollm3", LayoutKind::Llama),
    adjacent(class("Ernie4_5ForCausalLM", "ernie4_5", LayoutKind::Llama)),
    class("GraniteForCausalLM", "granite", LayoutKind::Llama),
    class(
        "GraniteMoeForCausalLM",
        "granitemoe",
        LayoutKind::GraniteMoe,
    ),
    class("YiForCausalLM", "yi", LayoutKind::Yi),
    class("InternLM2ForCausalLM", "internlm2", LayoutKind::InternLm2),
    adjacent(class(
        "GPTBigCodeForCausalLM",
        "starcoder",
        LayoutKind::BigCode,
    )),
    class(
        "Starcoder2ForCausalLM",
        "starcoder2",
        LayoutKind::Starcoder2,
    ),
    class("PhiForCausalLM", "phi2", LayoutKind::Phi),
    class("Phi3ForCausalLM", "phi3", LayoutKind::Phi3),
    partial(
        adjacent(class("ChatGLMModel", "chatglm", LayoutKind::ChatGlm)),
        0.5,
    ),
    partial(
        adjacent(class(
            "ChatGLMForConditionalGeneration",
            "chatglm",
            LayoutKind::ChatGlm,
        )),
        0.5,
    ),
    adjacent(class("Glm4ForCausalLM", "glm4", LayoutKind::Glm4)),
    class("StableLmForCausalLM", "stablelm", LayoutKind::Llama),
    class("Olmo2ForCausalLM", "olmo2", LayoutKind::Olmo2),
    class("OlmoeForCausalLM", "olmoe", LayoutKind::QwenMoe),
    class("FalconForCausalLM", "falcon", LayoutKind::Falcon),
    parallel_residual(partial(
        erf_gelu(class("GPTNeoXForCausalLM", "gptneox", LayoutKind::GptNeoX)),
        0.25,
    )),
    class("DbrxForCausalLM", "dbrx", LayoutKind::Dbrx),
    class("OrionForCausalLM", "orion", LayoutKind::Llama),
    class("MPTForCausalLM", "mpt", LayoutKind::Mpt),
    class("MptForCausalLM", "mpt", LayoutKind::Mpt),
    class("GemmaForCausalLM", "gemma", LayoutKind::Gemma),
    windowed(class("Gemma2ForCausalLM", "gemma2", LayoutKind::Gemma2), 2),
    windowed(class("Gemma3ForCausalLM", "gemma3", LayoutKind::Gemma2), 6),
    windowed(
        class(
            "Gemma3ForConditionalGeneration",
            "gemma3",
            LayoutKind::Gemma2,
        ),
        6,
    ),
    class("Gemma4ForCausalLM", "gemma4", LayoutKind::Gemma4),
    class(
        "Gemma4ForConditionalGeneration",
        "gemma4",
        LayoutKind::Gemma4,
    ),
    class("GptOssForCausalLM", "gptoss", LayoutKind::GptOss),
    class("Lfm2ForCausalLM", "lfm2", LayoutKind::Lfm2),
    sigmoid(class("Lfm2MoeForCausalLM", "lfm2moe", LayoutKind::Lfm2Moe)),
    class(
        "NemotronHForCausalLM",
        "nemotron_h_moe",
        LayoutKind::NemotronH,
    ),
    class("DragonForCausalLM", "dragon", LayoutKind::Dragon),
    sigmoid(class(
        "GlmMoeDsaForCausalLM",
        "glm_moe_dsa",
        LayoutKind::GlmMoeDsa,
    )),
    adjacent(class(
        "MistralLarge4ForConditionalGeneration",
        "mistral_large4",
        LayoutKind::NativeLatent,
    )),
    speech(fields_under(
        class(
            "Qwen3TTSForConditionalGeneration",
            "qwen3",
            LayoutKind::Qwen3Tts,
        ),
        "talker_config",
    )),
    speech(fields_under(
        class(
            "Qwen3TTSTalkerCodePredictorModelForConditionalGeneration",
            "qwen3",
            LayoutKind::Qwen3TtsCodePredictor,
        ),
        "talker_config.code_predictor_config",
    )),
    speech(windowed_everywhere(fields_under(
        class(
            "Qwen3TTSTokenizerV2DecoderTransformerModel",
            "llama",
            LayoutKind::Qwen3TtsCodec,
        ),
        "decoder_config",
    ))),
    speech(windowed_everywhere(erf_gelu(adjacent(class(
        "ProjectedTransformer",
        "llama",
        LayoutKind::Mimi,
    ))))),
    speech(erf_gelu(adjacent(class(
        "FlowLMModel",
        "llama",
        LayoutKind::FlowLm,
    )))),
];

/// The row of `name`, `None` for a class the loader does not read.
///
/// A `{base}ForSequenceClassification` class reads as `{base}ForCausalLM`.
/// Its blocks are the same, and its classification head is read beside them.
pub fn hf_class(name: &str) -> Option<&'static HfClass> {
    let causal = name
        .strip_suffix("ForSequenceClassification")
        .map(|base| format!("{base}ForCausalLM"));
    let name = causal.as_deref().unwrap_or(name);
    CLASSES.iter().find(|c| c.class == name)
}

/// The architectures a checkpoint of some class is read as.
pub fn hf_architectures() -> impl Iterator<Item = &'static str> {
    CLASSES.iter().map(|c| c.arch)
}

/// A value of the configuration under a dotted path, `None` for an absent or null one.
fn path<'a>(v: &'a Json, key: &str) -> Option<&'a Json> {
    key.split('.')
        .try_fold(v, |v, k| v.get(k))
        .filter(|x| !x.is_null())
}

/// The object of the text model's fields: under the key the class of `architectures[0]`
/// names, `text_config` for a class the table does not hold.
fn text_fields(root: &Json) -> Option<&Json> {
    let class = root
        .get("architectures")
        .and_then(|a| a.get(0))
        .and_then(Json::as_str)
        .and_then(hf_class);
    let key = class.map_or("text_config", |c| c.text_config);
    path(root, key).filter(|t| t.is_object())
}

/// The first of `keys` the configuration holds: the text model's fields of a composite
/// checkpoint first, then the file's own.
pub fn lookup<'a>(root: &'a Json, keys: &[&str]) -> Option<&'a Json> {
    let text = text_fields(root);
    keys.iter()
        .find_map(|k| text.and_then(|t| path(t, k)).or_else(|| path(root, k)))
}

/// The configuration of a model nested in a checkpoint, read as a checkpoint of `class`: the
/// checkpoint's own, its `architectures` naming `class`.
pub fn nested_config(root: &Json, class: &str) -> Json {
    let mut v = root.clone();
    if let Some(o) = v.as_object_mut() {
        o.insert("architectures".into(), Json::from(vec![class]));
    }
    v
}

pub fn lookup_u(root: &Json, keys: &[&str]) -> Option<usize> {
    lookup(root, keys)
        .and_then(Json::as_u64)
        .map(|x| x as usize)
}

pub fn lookup_f(root: &Json, keys: &[&str]) -> Option<f32> {
    lookup(root, keys).and_then(Json::as_f64).map(|x| x as f32)
}

pub fn lookup_b(root: &Json, keys: &[&str]) -> Option<bool> {
    lookup(root, keys).and_then(Json::as_bool)
}

/// The configuration's rope block: `rope_scaling`, or `rope_parameters` of a newer one; of a
/// block per layer kind, the global layers'.
pub fn rope_block(root: &Json) -> Option<&Json> {
    lookup(root, &["rope_scaling", "rope_parameters"])
        .filter(|b| b.is_object())
        .map(|b| {
            b.get("full_attention")
                .filter(|g| g.is_object())
                .unwrap_or(b)
        })
}

/// The head width of the global layers when it differs from the configuration's `head_dim`:
/// `global_head_dim`, or the widest of a per-layer configuration.
pub fn global_head_dim(root: &Json) -> Option<usize> {
    lookup_u(root, &["global_head_dim"]).or_else(|| {
        lookup(root, &["per_layer_config"])
            .and_then(Json::as_object)
            .and_then(|layers| {
                layers
                    .values()
                    .filter_map(|l| l.get("head_dim").and_then(Json::as_u64))
                    .max()
            })
            .map(|d| d as usize)
    })
}

/// The rotary frequency factors of a proportional rotation: the first `share` of a head's
/// frequencies turn at the base frequencies over `factor`, the rest stand still. `None` for
/// another rotation.
pub fn proportional_factors(root: &Json, head_dim: usize) -> Option<Vec<f32>> {
    let block = rope_block(root)?;
    if block.get("rope_type").and_then(Json::as_str) != Some("proportional") {
        return None;
    }
    let share = block
        .get("partial_rotary_factor")
        .and_then(Json::as_f64)
        .unwrap_or(1.0);
    let factor = block.get("factor").and_then(Json::as_f64).unwrap_or(1.0) as f32;
    let turning = (share * head_dim as f64) as usize / 2;
    Some(
        (0..head_dim / 2)
            .map(|i| if i < turning { factor } else { f32::INFINITY })
            .collect(),
    )
}

/// The scale of a YaRN rotation's cos and sin tables: `attention_factor`, else the ratio of
/// `0.1 * m * ln(factor) + 1` at `mscale` over the same at `mscale_all_dim` when both are given
/// and not zero, else the same at one. One for a factor of at most one.
fn yarn_attention_factor(block: &Json) -> Option<f32> {
    let get = |k: &str| block.get(k).and_then(Json::as_f64);
    if let Some(f) = get("attention_factor") {
        return Some(f as f32);
    }
    let factor = get("factor")?;
    let scale = |m: f64| {
        if factor <= 1.0 {
            1.0
        } else {
            0.1 * m * factor.ln() + 1.0
        }
    };
    let f = match (get("mscale"), get("mscale_all_dim")) {
        (Some(m), Some(all)) if m != 0.0 && all != 0.0 => scale(m) / scale(all),
        _ => scale(1.0),
    };
    Some(f as f32)
}

/// The sliding-window layers of a model, `true` for a windowed one: its own list of layer
/// types, else every layer for a class windowed everywhere, else the class's period.
/// `None` when no layer is windowed.
fn window_pattern(cfg: &AwqConfigJson, class: Option<&HfClass>) -> Option<Vec<bool>> {
    let root = &cfg.root;
    let types = lookup(root, &["layer_types"]).and_then(Json::as_array);
    let pattern: Vec<bool> = match types {
        Some(types) => types
            .iter()
            .map(|t| t.as_str().is_some_and(|s| s.starts_with("sliding")))
            .collect(),
        None if class.is_some_and(|c| c.window_every_layer) => vec![true; cfg.n_layers],
        None => {
            let period = lookup_u(root, &["sliding_window_pattern"])
                .or(class.and_then(|c| c.window_period))?;
            (0..cfg.n_layers)
                .map(|i| i % period < period.saturating_sub(1))
                .collect()
        }
    };
    pattern.iter().any(|w| *w).then_some(pattern)
}

/// The window of a model windowed in every layer, `None` when a layer sees its whole past.
pub fn every_layer_window(cfg: &AwqConfigJson) -> Option<usize> {
    let pattern = window_pattern(cfg, hf_class(&cfg.hf_arch))?;
    match pattern.iter().all(|w| *w) {
        true => lookup_u(&cfg.root, &["sliding_window"]),
        false => None,
    }
}

/// The header keys the configuration gives beyond the core ones, under `{arch}.`.
pub fn hf_metadata(cfg: &AwqConfigJson) -> Vec<(String, Value)> {
    let a = &cfg.gguf_arch;
    let root = &cfg.root;
    let class = hf_class(&cfg.hf_arch);
    let mut out: Vec<(String, Value)> = Vec::new();
    let mut put = |k: &str, v: Value| out.push((format!("{a}.{k}"), v));
    let head_dim = cfg.head_dim.unwrap_or(cfg.hidden_size / cfg.n_head.max(1));

    let share = lookup_f(
        root,
        &[
            "partial_rotary_factor",
            "rope_parameters.partial_rotary_factor",
            "rope_scaling.partial_rotary_factor",
            "rotary_pct",
            "rope_pct",
        ],
    )
    .or(class.and_then(|c| c.partial_rotary));
    if let Some(share) = share.filter(|s| *s < 1.0) {
        let dims = ((head_dim as f32 * share) as usize) & !1;
        put("rope.dimension_count", Value::U32(dims as u32));
    }

    // Attention and the feed-forward of a block read its input side by side, each through its
    // own norm.
    let parallel = lookup_b(root, &["use_parallel_residual"])
        .unwrap_or(class.is_some_and(|c| c.parallel_residual));
    if parallel {
        put("use_parallel_residual", Value::Bool(true));
    }

    if let Some(n) = lookup_u(
        root,
        &[
            "num_experts",
            "num_local_experts",
            "n_routed_experts",
            "moe_num_experts",
            "ffn_config.moe_num_experts",
            "moe.num_experts",
        ],
    )
    .filter(|n| *n > 0)
    {
        put("expert_count", Value::U32(n as u32));
        let used = lookup_u(
            root,
            &[
                "num_experts_per_tok",
                "top_k_experts",
                "experts_per_token",
                "moe_top_k",
                "ffn_config.moe_top_k",
                "num_experts_per_token",
                "moe.num_experts_per_tok",
            ],
        );
        put("expert_used_count", Value::U32(used.unwrap_or(2) as u32));
        let gating = lookup(root, &["scoring_func"]).and_then(Json::as_str);
        match gating {
            Some("sigmoid") => put("expert_gating_func", Value::U32(2)),
            Some("softmax") => put("expert_gating_func", Value::U32(1)),
            _ if class.is_some_and(|c| c.sigmoid_router) => {
                put("expert_gating_func", Value::U32(2));
            }
            _ => {}
        }
        let normalised = lookup_b(root, &["norm_topk_prob"]).or_else(|| {
            lookup_f(root, &["ffn_config.moe_normalize_expert_weights"]).map(|p| p != 0.0)
        });
        if let Some(norm) = normalised {
            put("norm_top_k_prob", Value::Bool(norm));
        }
        if let Some(s) = lookup_f(root, &["routed_scaling_factor"]) {
            put("expert_weights_scale", Value::F32(s));
        }
    }

    let window = lookup_u(root, &["sliding_window"]);
    if let (Some(window), Some(pattern)) = (window, window_pattern(cfg, class)) {
        put("attention.sliding_window", Value::U32(window as u32));
        put(
            "attention.sliding_window_pattern",
            Value::Array(pattern.into_iter().map(Value::Bool).collect()),
        );
        if let Some(local) = lookup_f(
            root,
            &[
                "rope_local_base_freq",
                "rope_parameters.sliding_attention.rope_theta",
            ],
        ) {
            put("rope.freq_base_swa", Value::F32(local));
        }
    }

    for (key, names) in [
        ("embedding_scale", &["embedding_multiplier"][..]),
        ("residual_scale", &["residual_multiplier"]),
        ("attention.scale", &["attention_multiplier"]),
        ("logit_scale", &["logits_scaling"]),
        ("attn_logit_softcapping", &["attn_logit_softcapping"]),
        ("final_logit_softcapping", &["final_logit_softcapping"]),
    ] {
        if let Some(v) = lookup_f(root, names).filter(|v| *v != 0.0) {
            put(key, Value::F32(v));
        }
    }
    if lookup_b(root, &["attn_config.alibi", "alibi"]) == Some(true) {
        let bias = lookup_f(root, &["attn_config.alibi_bias_max", "alibi_bias_max"]);
        put("attention.max_alibi_bias", Value::F32(bias.unwrap_or(8.0)));
    }
    if let Some(q) = lookup_f(root, &["query_pre_attn_scalar"]).filter(|q| *q > 0.0) {
        put("attention.scale", Value::F32(1.0 / q.sqrt()));
    }

    // The query scale `1 + beta * ln(1 + floor(position / length))` of the rope block.
    if let Some(block) = rope_block(root) {
        // ARCH-NAME-EXEMPT: the keys of the library's query scale.
        let beta = block.get("llama_4_scaling_beta").and_then(Json::as_f64);
        // ARCH-NAME-EXEMPT: the keys of the library's query scale.
        let length = ["llama_4_scaling_length", "original_max_position_embeddings"]
            .iter()
            .find_map(|k| block.get(*k).and_then(Json::as_f64));
        if let (Some(beta), Some(length)) = (beta.filter(|b| *b > 0.0), length) {
            put("attention.temperature_scale", Value::F32(beta as f32));
            put("attention.temperature_length", Value::U32(length as u32));
        }
    }

    if cfg.yarn.is_some() {
        if let Some(block) = rope_block(root) {
            for (key, name) in [
                ("rope.scaling.beta_fast", "beta_fast"),
                ("rope.scaling.beta_slow", "beta_slow"),
            ] {
                if let Some(v) = block.get(name).and_then(Json::as_f64) {
                    put(key, Value::F32(v as f32));
                }
            }
            if let Some(f) = yarn_attention_factor(block) {
                put("rope.scaling.attn_factor", Value::F32(f));
            }
        }
    }

    if let Some(kv_rank) = lookup_u(root, &["kv_lora_rank"]) {
        latent_attention_metadata(cfg, kv_rank, &mut put);
    }

    // The global layers' head width, the layers that read another's keys and values, and the
    // width of the per-layer inputs.
    if let Some(global) = global_head_dim(root).filter(|g| *g != head_dim) {
        put("attention.key_length", Value::U32(global as u32));
        put("attention.value_length", Value::U32(global as u32));
    }
    if let Some(n) = lookup_u(root, &["num_kv_shared_layers"]).filter(|n| *n > 0) {
        put("attention.shared_kv_layers", Value::U32(n as u32));
    }
    if let Some(w) = lookup_u(root, &["hidden_size_per_layer_input"]).filter(|w| *w > 0) {
        put("embedding_length_per_layer_input", Value::U32(w as u32));
    }

    // The recurrent mixers' shapes: the delta rule's, then the state-space model's.
    let conv = lookup_u(root, &["linear_conv_kernel_dim", "conv_kernel", "d_conv"]);
    let delta_values = lookup_u(root, &["linear_num_value_heads"]);
    // ARCH-NAME-EXEMPT: the keys of a state-space model's configuration.
    let ssm_heads = lookup_u(root, &["mamba_num_heads"]);
    if let Some(heads) = delta_values.or(ssm_heads) {
        let inner = match (delta_values, ssm_heads) {
            (Some(h), _) => h * lookup_u(root, &["linear_value_head_dim"]).unwrap_or(0),
            // ARCH-NAME-EXEMPT: a key of a state-space model's configuration.
            (None, Some(h)) => h * lookup_u(root, &["mamba_head_dim"]).unwrap_or(0),
            _ => 0,
        };
        put("ssm.inner_size", Value::U32(inner as u32));
        put("ssm.time_step_rank", Value::U32(heads as u32));
        put("ssm.conv_kernel", Value::U32(conv.unwrap_or(4) as u32));
        let state = lookup_u(
            root,
            &["linear_key_head_dim", "ssm_state_size", "state_size"],
        );
        put("ssm.state_size", Value::U32(state.unwrap_or(0) as u32));
        // ARCH-NAME-EXEMPT: the keys of a configuration that name the delta rule's or the
        // state-space model's groups.
        let groups = lookup_u(
            root,
            &["linear_num_key_heads", "n_groups", "mamba_n_groups"],
        );
        put("ssm.group_count", Value::U32(groups.unwrap_or(1) as u32));
    }

    // The Dragon block's attention: its head width, the windows of its local and differential
    // attentions, and the caps of their scores.
    // The local window is bounded by the differential one when both are set.
    if class.is_some_and(|c| c.layout == LayoutKind::Dragon) {
        let expand = lookup_u(root, &["expand_factor"]).unwrap_or(1);
        let width = (cfg.hidden_size * expand / cfg.n_head.max(1)) as u32;
        put("attention.key_length", Value::U32(width));
        put("attention.value_length", Value::U32(width));
        let differential = lookup_u(root, &["slw_wsize"]).filter(|w| *w > 0);
        let local = lookup_u(root, &["sliding_window_size"]).map(|w| match differential {
            Some(d) => w.min(d),
            None => w,
        });
        if let Some(w) = local {
            put("attention.local_window", Value::U32(w as u32));
        }
        if let Some(w) = differential {
            put("attention.differential_window", Value::U32(w as u32));
        }
        for (key, name) in [
            ("attention.local_softcap", "softcap_local_attn"),
            ("attention.differential_softcap", "softcap_global_attn"),
        ] {
            if let Some(c) = lookup_f(root, &[name]).filter(|c| *c > 0.0) {
                put(key, Value::F32(c));
            }
        }
    }
    out
}

/// The header keys of a latent attention: its ranks and widths, the rotated slice of a head,
/// and the sparse indexer with the layers that run it.
fn latent_attention_metadata(
    cfg: &AwqConfigJson,
    kv_rank: usize,
    put: &mut dyn FnMut(&str, Value),
) {
    let root = &cfg.root;
    let nope = lookup_u(root, &["qk_nope_head_dim"]).unwrap_or(0);
    let rope = lookup_u(root, &["qk_rope_head_dim"]).unwrap_or(0);
    let v_dim = lookup_u(root, &["v_head_dim"]).unwrap_or(nope + rope);
    put("attention.kv_lora_rank", Value::U32(kv_rank as u32));
    if let Some(rank) = lookup_u(root, &["q_lora_rank"]) {
        put("attention.q_lora_rank", Value::U32(rank as u32));
    }
    put("attention.key_length_mla", Value::U32((nope + rope) as u32));
    put("attention.value_length_mla", Value::U32(v_dim as u32));
    put("attention.key_length", Value::U32((nope + rope) as u32));
    put("attention.value_length", Value::U32(v_dim as u32));
    put("rope.dimension_count", Value::U32(rope as u32));
    // The layers that rotate their rope slice, 1 for a layer that does, and the layer whose
    // latent rows each layer attends over.
    let list = |key: &str| -> Option<Vec<u64>> {
        lookup(root, &[key])?
            .as_array()?
            .iter()
            .map(Json::as_u64)
            .collect()
    };
    if let Some(rotates) = list("no_rope_layers") {
        put(
            "attention.rope_pattern",
            Value::Array(rotates.into_iter().map(|r| Value::Bool(r != 0)).collect()),
        );
    }
    if let Some(sources) = list("kv_source_layers") {
        put(
            "attention.kv_source_map",
            Value::Array(sources.into_iter().map(|s| Value::U32(s as u32)).collect()),
        );
    }
    if let Some(width) = lookup_u(root, &["moe_intermediate_size"]) {
        put("expert_feed_forward_length", Value::U32(width as u32));
    }
    let (Some(heads), Some(head_dim), Some(top_k)) = (
        lookup_u(root, &["index_n_heads"]),
        lookup_u(root, &["index_head_dim"]),
        lookup_u(root, &["index_topk"]),
    ) else {
        return;
    };
    put("attention.indexer.head_count", Value::U32(heads as u32));
    put("attention.indexer.key_length", Value::U32(head_dim as u32));
    put("attention.indexer.top_k", Value::U32(top_k as u32));
    // The epsilon of the indexer's layer norms, which a vendor's own parameters state.
    if let Some(eps) = lookup_f(root, &["params.dsa.norm_eps"]) {
        put("attention.layer_norm_epsilon", Value::F32(eps));
    }
    let listed: Option<Vec<String>> = lookup(root, &["indexer_types"])
        .and_then(Json::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|t| t.as_str().map(str::to_string))
                .collect()
        });
    let pattern = lookup(root, &["index_topk_pattern"]).and_then(Json::as_str);
    // The schedule's defaults are the configuration class's.
    let freq = lookup_u(root, &["index_topk_freq"]).unwrap_or(1);
    let offset = lookup_u(root, &["index_skip_topk_offset"]).unwrap_or(2);
    let full = crate::inference::generic_transformer::mla_config::indexer_layers(
        cfg.n_layers,
        listed.as_deref(),
        pattern,
        freq,
        offset,
    );
    put(
        "attention.indexer.types",
        Value::Array(full.into_iter().map(Value::Bool).collect()),
    );
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::inference::load::awq_loader::{config_from_value, parse_config_json, AwqConfigJson};

    /// The class a speech checkpoint's configuration declares.
    pub(crate) const SPEECH_CLASS: &str = "Qwen3TTSForConditionalGeneration";
    /// The class of the code predictor nested in that checkpoint.
    pub(crate) const PREDICTOR_CLASS: &str =
        "Qwen3TTSTalkerCodePredictorModelForConditionalGeneration";

    /// A configuration of the published checkpoint's structure at small widths: the talker's
    /// fields under `talker_config`, the code predictor's under its `code_predictor_config`.
    pub(crate) fn speech_config() -> Json {
        serde_json::json!({
            "architectures": [SPEECH_CLASS],
            "model_type": "qwen3_tts",
            "tts_model_type": "voice_design",
            "talker_config": {
                "code_predictor_config": {
                    "architectures": null,
                    "head_dim": 16,
                    "hidden_size": 32,
                    "intermediate_size": 48,
                    "layer_types": ["full_attention", "full_attention"],
                    "num_attention_heads": 4,
                    "num_hidden_layers": 2,
                    "num_key_value_heads": 2,
                    "rms_norm_eps": 1e-6,
                    "rope_scaling": null,
                    "rope_theta": 1000000,
                    "sliding_window": null,
                    "tie_word_embeddings": false,
                    "use_sliding_window": false,
                    "vocab_size": 24
                },
                "head_dim": 32,
                "hidden_size": 64,
                "intermediate_size": 96,
                "num_attention_heads": 4,
                "num_code_groups": 3,
                "num_hidden_layers": 3,
                "num_key_value_heads": 2,
                "rms_norm_eps": 1e-6,
                "rope_scaling": {
                    "interleaved": true,
                    "mrope_section": [8, 4, 4],
                    "rope_type": "default",
                    "type": "default"
                },
                "rope_theta": 1000000,
                "sliding_window": null,
                "use_sliding_window": false,
                "vocab_size": 40
            }
        })
    }

    /// The snapshot of the published checkpoint in the test store, `None` when the store lacks
    /// it.
    pub(crate) fn speech_snapshot() -> Option<std::path::PathBuf> {
        speech_snapshot_of("models--Qwen--Qwen3-TTS-12Hz-1.7B-VoiceDesign")
    }

    /// The snapshot of the published repository `repo` in the test store, `None` when the
    /// store lacks it.
    pub(crate) fn speech_snapshot_of(repo: &str) -> Option<std::path::PathBuf> {
        let store = crate::config::Config::load_test().get_hf_models_dir();
        let snapshots = store.join("hub").join(repo).join("snapshots");
        std::fs::read_dir(snapshots)
            .ok()?
            .flatten()
            .map(|e| e.path())
            .find(|p| p.join("config.json").is_file())
    }

    /// The talker read from `root`, and the code predictor read from the same configuration.
    fn talker_and_predictor(root: Json) -> (AwqConfigJson, AwqConfigJson) {
        let predictor = config_from_value(
            nested_config(&root, PREDICTOR_CLASS),
            PREDICTOR_CLASS.into(),
            "qwen3".into(),
        )
        .unwrap();
        let talker = config_from_value(root, SPEECH_CLASS.into(), "qwen3".into()).unwrap();
        (talker, predictor)
    }

    /// Hidden size, layers, heads, key-value heads, head width, feed-forward width, vocabulary.
    fn geometry(c: &AwqConfigJson) -> [usize; 7] {
        [
            c.hidden_size,
            c.n_layers,
            c.n_head,
            c.n_kv_head,
            c.head_dim.unwrap_or(0),
            c.intermediate_size,
            c.vocab_size,
        ]
    }

    /// The conventions both transformers of the checkpoint share.
    fn plain_rope_and_no_extra_keys(c: &AwqConfigJson) {
        assert_eq!(c.rope_theta, 1e6);
        assert_eq!(c.rms_norm_eps, 1e-6);
        assert!(c.yarn.is_none() && c.frequency_scaling.is_none());
        assert!(!c.tie_word_embeddings && !c.quantized);
        assert!(c.sliding_window.is_none());
        assert!(hf_metadata(c).is_empty(), "{:?}", hf_metadata(c));
    }

    /// A sequence classification class takes the row of its causal class.
    #[test]
    fn a_sequence_classifier_reads_as_its_causal_class() {
        for base in ["Llama", "Qwen2", "Qwen3"] {
            let causal = hf_class(&format!("{base}ForCausalLM")).map(|c| c.class);
            let classifier = hf_class(&format!("{base}ForSequenceClassification")).map(|c| c.class);
            assert!(causal.is_some(), "{base}");
            assert_eq!(classifier, causal, "{base}");
        }
        assert!(hf_class("UnknownForSequenceClassification").is_none());
    }

    #[test]
    fn a_class_reads_its_text_model_under_its_own_key() {
        let (talker, predictor) = talker_and_predictor(speech_config());
        assert_eq!(geometry(&talker), [64, 3, 4, 2, 32, 96, 40]);
        assert_eq!(geometry(&predictor), [32, 2, 4, 2, 16, 48, 24]);
        plain_rope_and_no_extra_keys(&talker);
        plain_rope_and_no_extra_keys(&predictor);
        assert_eq!(
            hf_class(SPEECH_CLASS).map(|c| c.text_config),
            Some("talker_config")
        );
    }

    #[test]
    fn a_class_without_its_own_key_reads_text_config() {
        let root = serde_json::json!({
            "architectures": ["Qwen3ForCausalLM"],
            "hidden_size": 8,
            "text_config": {"hidden_size": 16},
            "talker_config": {"hidden_size": 32}
        });
        assert_eq!(lookup_u(&root, &["hidden_size"]), Some(16));
        let unknown = serde_json::json!({
            "architectures": ["NoSuchClass"],
            "text_config": {"hidden_size": 16}
        });
        assert_eq!(lookup_u(&unknown, &["hidden_size"]), Some(16));
    }

    #[test]
    #[cfg_attr(
        not(feature = "model-tests"),
        ignore = "needs a checkpoint in the model store"
    )]
    fn the_published_configuration_gives_both_transformers_geometry() {
        let Some(dir) = speech_snapshot() else {
            eprintln!("the published checkpoint is not in the test store");
            return;
        };
        let read = parse_config_json(dir.to_str().unwrap()).unwrap();
        assert_eq!(read.gguf_arch, "qwen3");
        let (talker, predictor) = talker_and_predictor(read.root);
        assert_eq!(geometry(&talker), [2048, 28, 16, 8, 128, 6144, 3072]);
        assert_eq!(geometry(&predictor), [1024, 5, 16, 8, 128, 3072, 2048]);
        plain_rope_and_no_extra_keys(&talker);
        plain_rope_and_no_extra_keys(&predictor);
    }
}
