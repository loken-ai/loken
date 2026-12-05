#!/usr/bin/env python3
"""Tiny random checkpoints and their reference logits, one folder per architecture.

Each model is built from its `transformers` configuration class with random weights, saved with
`save_pretrained` as float32 safetensors, and run in float32 on the CPU over a fixed prompt. The
folder holds `config.json`, `model.safetensors` and `reference.json`: the logits of the last
position of the prompt, the greedy ids of the next tokens with the logits each was chosen from
and the gap between their two top values.

A composite checkpoint whose vendor also releases a native layout gets that layout beside it,
`params.json` and `consolidated.safetensors`, written from the same weights: the library's own
converter of the native layout is run on it and must give back the composite's text model.

Usage: hf_vectors.py OUT_DIR [ARCH ...]
"""

import json
import copy
import importlib
import math
import re
import shutil
import sys
import tempfile
from pathlib import Path

import torch
import transformers as tf
from safetensors.torch import load_file, save_file

PROMPT = [1, 17, 42, 99, 5, 73]
# A model whose attention selects a few tokens per query needs a prompt longer than that budget.
LONG_PROMPT = [1, 17, 42, 99, 5, 73, 8, 61, 30, 12]
PROMPTS = {name: LONG_PROMPT for name in ("glm_moe_dsa", "glm_moe_dsa_dense", "glm_moe_dsa_sparse", "glm_moe_dsa_fp8")}
# The models whose reference also records every decoder layer's output over the prompt.
PER_LAYER = set(PROMPTS)
# The models whose checkpoint stores its projections in fp8.
FP8 = {"glm_moe_dsa_fp8", "llama_fp8", "qwen3_fp8"}
STEPS = 4
VOCAB = 128
HIDDEN = 32

BASE = dict(
    vocab_size=VOCAB,
    hidden_size=HIDDEN,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=32,
    max_position_embeddings=256,
)


def base(**kw):
    out = dict(BASE)
    out.update(kw)
    return out


def legacy(**kw):
    """A configuration whose head width is the hidden size over the heads."""
    out = base(num_attention_heads=4, num_key_value_heads=2, **kw)
    del out["head_dim"]
    return out


# A dense model wide enough that its projections span several fp8 tiles.
FP8_DENSE = base(hidden_size=256, intermediate_size=384, num_attention_heads=4, num_key_value_heads=2, head_dim=64)

MOE = dict(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=HIDDEN)

DELTA = dict(
    num_hidden_layers=4,
    linear_conv_kernel_dim=4,
    linear_key_head_dim=8,
    linear_value_head_dim=8,
    linear_num_key_heads=2,
    linear_num_value_heads=4,
)

# The text model of a composite release beside a tower too small to matter.
VISION = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, head_dim=16, image_size=32, patch_size=16)
AUDIO = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, head_dim=16, num_mel_bins=16, max_source_positions=8)

# A rotation stretched by YaRN with its tables scaled (`apply_scale`), and the query scale that
# grows past the original context.
YARN = dict(
    rope_type="yarn",
    rope_theta=1000000.0,
    factor=4.0,
    original_max_position_embeddings=64,
    beta_fast=32.0,
    beta_slow=1.0,
    mscale=1.0,
    mscale_all_dim=0.0,
    llama_4_scaling_beta=0.1,
)

# A latent attention with a sparse indexer, widths that fill the 8-bit blocks the loader rounds
# to: 4 layers, the first 2 dense; the indexer runs on layers 0 and 2 and the others reuse the
# selection of the one before; `index_topk` leaves 4 of the 10 prompt tokens to each query.
GLM = dict(
    vocab_size=VOCAB,
    hidden_size=HIDDEN,
    intermediate_size=64,
    moe_intermediate_size=HIDDEN,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=4,
    n_shared_experts=1,
    n_routed_experts=4,
    num_experts_per_tok=2,
    kv_lora_rank=32,
    q_lora_rank=32,
    qk_rope_head_dim=8,
    qk_nope_head_dim=16,
    v_head_dim=16,
    index_topk=4,
    index_head_dim=16,
    index_n_heads=4,
    first_k_dense_replace=2,
    indexer_types=["full", "shared", "full", "shared"],
    rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
    max_position_embeddings=256,
    pad_token_id=0,
    eos_token_id=1,
)

# Folder name: (config class, model class, configuration keys).
ARCHS = {
    "glm_moe_dsa": ("GlmMoeDsaConfig", "GlmMoeDsaForCausalLM", dict(GLM)),
    # Every layer dense and the budget above the prompt: the latent attention alone.
    "glm_moe_dsa_dense": (
        "GlmMoeDsaConfig",
        "GlmMoeDsaForCausalLM",
        dict(GLM, first_k_dense_replace=4, index_topk=64),
    ),
    # The budget below the prompt, every layer dense: the indexer and the sparse attention.
    "glm_moe_dsa_sparse": (
        "GlmMoeDsaConfig",
        "GlmMoeDsaForCausalLM",
        dict(GLM, first_k_dense_replace=4),
    ),
    # The first model with every weight a projection stores in fp8 held as its dequantised
    # value, so that the reference runs on what the checkpoint says.
    "glm_moe_dsa_fp8": ("GlmMoeDsaConfig", "GlmMoeDsaForCausalLM", dict(GLM)),
    "llama": ("LlamaConfig", "LlamaForCausalLM", base()),
    # A dense model whose every projection is stored in fp8 tiles, several tiles to a matrix.
    "llama_fp8": ("LlamaConfig", "LlamaForCausalLM", dict(FP8_DENSE)),
    "mistral": ("MistralConfig", "MistralForCausalLM", base(sliding_window=None)),
    "mixtral": (
        "MixtralConfig",
        "MixtralForCausalLM",
        base(intermediate_size=HIDDEN, num_local_experts=4, num_experts_per_tok=2, sliding_window=None),
    ),
    "qwen2": ("Qwen2Config", "Qwen2ForCausalLM", base()),
    "qwen3": ("Qwen3Config", "Qwen3ForCausalLM", base()),
    "qwen3_fp8": ("Qwen3Config", "Qwen3ForCausalLM", dict(FP8_DENSE)),
    "qwen3moe": (
        "Qwen3MoeConfig",
        "Qwen3MoeForCausalLM",
        base(norm_topk_prob=True, **MOE),
    ),
    "qwen3next": (
        "Qwen3NextConfig",
        "Qwen3NextForCausalLM",
        base(**DELTA, **MOE, shared_expert_intermediate_size=HIDDEN, norm_topk_prob=True),
    ),
    "qwen35": ("Qwen3_5TextConfig", "Qwen3_5ForCausalLM", base(**DELTA)),
    "qwen35moe": (
        "Qwen3_5MoeTextConfig",
        "Qwen3_5MoeForCausalLM",
        base(**DELTA, **MOE, shared_expert_intermediate_size=HIDDEN),
    ),
    "smollm3": ("SmolLM3Config", "SmolLM3ForCausalLM", base(num_hidden_layers=4, pad_token_id=0)),
    "ernie4_5": ("Ernie4_5Config", "Ernie4_5ForCausalLM", base()),
    "granite": (
        "GraniteConfig",
        "GraniteForCausalLM",
        base(embedding_multiplier=12.0, residual_multiplier=0.22, attention_multiplier=0.0625, logits_scaling=8.0),
    ),
    "granitemoe": (
        "GraniteMoeConfig",
        "GraniteMoeForCausalLM",
        base(
            intermediate_size=HIDDEN,
            num_local_experts=4,
            num_experts_per_tok=2,
            embedding_multiplier=12.0,
            residual_multiplier=0.22,
            attention_multiplier=0.0625,
            logits_scaling=8.0,
        ),
    ),
    "starcoder": (
        "GPTBigCodeConfig",
        "GPTBigCodeForCausalLM",
        dict(vocab_size=VOCAB, n_embd=HIDDEN, n_layer=2, n_head=4, n_inner=64, n_positions=64, multi_query=True),
    ),
    "starcoder2": ("Starcoder2Config", "Starcoder2ForCausalLM", base(sliding_window=None)),
    "phi2": ("PhiConfig", "PhiForCausalLM", base(partial_rotary_factor=0.5)),
    "phi3": ("Phi3Config", "Phi3ForCausalLM", base(pad_token_id=0)),
    "glm4": ("Glm4Config", "Glm4ForCausalLM", base(pad_token_id=0)),
    "stablelm": ("StableLmConfig", "StableLmForCausalLM", legacy(use_qkv_bias=True, partial_rotary_factor=0.5)),
    "olmo2": ("Olmo2Config", "Olmo2ForCausalLM", base()),
    "olmoe": ("OlmoeConfig", "OlmoeForCausalLM", legacy(intermediate_size=HIDDEN, num_experts=4, num_experts_per_tok=2)),
    "falcon": (
        "FalconConfig",
        "FalconForCausalLM",
        dict(
            vocab_size=VOCAB,
            hidden_size=HIDDEN,
            num_hidden_layers=2,
            num_attention_heads=4,
            multi_query=True,
            parallel_attn=True,
            new_decoder_architecture=False,
            bias=False,
        ),
    ),
    "gpt_neox": (
        "GPTNeoXConfig",
        "GPTNeoXForCausalLM",
        dict(
            vocab_size=VOCAB,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=2,
            max_position_embeddings=256,
            rotary_pct=0.25,
        ),
    ),
    "gpt_neox_serial": (
        "GPTNeoXConfig",
        "GPTNeoXForCausalLM",
        dict(
            vocab_size=VOCAB,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=2,
            max_position_embeddings=256,
            rotary_pct=0.25,
            use_parallel_residual=False,
        ),
    ),
    "dbrx": (
        "DbrxConfig",
        "DbrxForCausalLM",
        dict(
            vocab_size=VOCAB,
            d_model=HIDDEN,
            n_heads=4,
            n_layers=2,
            max_seq_len=256,
            attn_config=dict(kv_n_heads=2, rope_theta=10000.0, clip_qkv=8.0),
            ffn_config=dict(ffn_hidden_size=HIDDEN, moe_num_experts=4, moe_top_k=2),
        ),
    ),
    "mpt": (
        "MptConfig",
        "MptForCausalLM",
        dict(vocab_size=VOCAB, d_model=HIDDEN, n_heads=4, n_layers=2, expansion_ratio=2, max_seq_len=64),
    ),
    "gemma": ("GemmaConfig", "GemmaForCausalLM", base()),
    "gemma2": (
        "Gemma2Config",
        "Gemma2ForCausalLM",
        base(sliding_window=4, query_pre_attn_scalar=8, layer_types=["sliding_attention", "full_attention"]),
    ),
    "gemma3": (
        "Gemma3TextConfig",
        "Gemma3ForCausalLM",
        base(sliding_window=4, query_pre_attn_scalar=8, layer_types=["sliding_attention", "full_attention"]),
    ),
    "gemma4": (
        "Gemma4TextConfig",
        "Gemma4ForCausalLM",
        base(
            num_hidden_layers=4,
            
            global_head_dim=64,
            sliding_window=4,
            layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
            vocab_size_per_layer_input=VOCAB,
            hidden_size_per_layer_input=32,
            num_kv_shared_layers=2,
            use_double_wide_mlp=True,
            final_logit_softcapping=30.0,
        ),
    ),
    "gemma4_keqv": (
        "Gemma4TextConfig",
        "Gemma4ForCausalLM",
        base(
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            global_head_dim=64,
            num_global_key_value_heads=1,
            attention_k_eq_v=True,
            sliding_window=4,
            layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
            hidden_size_per_layer_input=0,
            final_logit_softcapping=30.0,
        ),
    ),
    "mistral3": (
        "Mistral3Config",
        "Mistral3ForConditionalGeneration",
        dict(
            text_config=dict(model_type="ministral3", **base(rope_parameters=YARN)),
            vision_config=VISION,
            tie_word_embeddings=False,
        ),
    ),
    "voxtral": (
        "VoxtralConfig",
        "VoxtralForConditionalGeneration",
        dict(
            text_config=dict(model_type="llama", **base(rope_theta=1000000.0)),
            audio_config=AUDIO,
            tie_word_embeddings=False,
        ),
    ),
    "gemma4_moe": (
        "Gemma4TextConfig",
        "Gemma4ForCausalLM",
        base(
            num_attention_heads=4,
            num_key_value_heads=2,
            global_head_dim=64,
            num_global_key_value_heads=1,
            attention_k_eq_v=True,
            sliding_window=4,
            layer_types=["sliding_attention", "full_attention"],
            hidden_size_per_layer_input=0,
            enable_moe_block=True,
            num_experts=4,
            top_k_experts=2,
            moe_intermediate_size=HIDDEN,
            final_logit_softcapping=30.0,
        ),
    ),
    "gptoss": (
        "GptOssConfig",
        "GptOssForCausalLM",
        base(
            intermediate_size=HIDDEN,
            
            num_local_experts=4,
            num_experts_per_tok=2,
            sliding_window=4,
            layer_types=["sliding_attention", "full_attention"],
        ),
    ),
    "lfm2": (
        "Lfm2Config",
        "Lfm2ForCausalLM",
        base(
            num_hidden_layers=4,
            block_auto_adjust_ff_dim=False,
            layer_types=["conv", "full_attention", "conv", "full_attention"],
        ),
    ),
    "lfm2moe": (
        "Lfm2MoeConfig",
        "Lfm2MoeForCausalLM",
        base(
            num_hidden_layers=4,
            num_dense_layers=1,
            layer_types=["conv", "full_attention", "conv", "full_attention"],
            **MOE,
        ),
    ),
    "nemotron_h_moe": (
        "NemotronHConfig",
        "NemotronHForCausalLM",
        base(
            num_hidden_layers=4,
            layers_block_type=["mamba", "moe", "attention", "moe"],
            n_routed_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=HIDDEN,
            moe_shared_expert_intermediate_size=HIDDEN,
            mamba_num_heads=4,
            mamba_head_dim=8,
            ssm_state_size=8,
            n_groups=2,
            expand=1,
            chunk_size=8,
            use_mamba_kernels=False,
        ),
    ),
}


def unpermute(t, heads):
    """The rows of a query or key projection in the native layout's order: each head's halves
    interleaved, the inverse of the converter's `permute_for_rope`."""
    rows, cols = t.shape
    return t.view(heads, 2, rows // heads // 2, cols).transpose(1, 2).reshape(rows, cols)


NATIVE_BLOCK = {
    "input_layernorm.weight": "attention_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "self_attn.q_proj.weight": "attention.wq.weight",
    "self_attn.k_proj.weight": "attention.wk.weight",
    "self_attn.v_proj.weight": "attention.wv.weight",
    "self_attn.o_proj.weight": "attention.wo.weight",
    "mlp.gate_proj.weight": "feed_forward.w1.weight",
    "mlp.down_proj.weight": "feed_forward.w2.weight",
    "mlp.up_proj.weight": "feed_forward.w3.weight",
}


def native_text(state, text, model, head, table):
    """The text model of `state` under the native layout's names: `model` is the prefix of its
    blocks, `head` the name of its output head, `table` the native name of its embedding."""
    out = {}
    for key, t in state.items():
        if key == head:
            # A head tied to the table is the table.
            if not text.tie_word_embeddings:
                out["output.weight"] = t
        elif key == f"{model}.norm.weight":
            out["norm.weight"] = t
        elif key == f"{model}.embed_tokens.weight":
            out[table] = t
        else:
            m = re.fullmatch(re.escape(model) + r"\.layers\.(\d+)\.(.+)", key)
            if m is None or m.group(2) not in NATIVE_BLOCK:
                continue
            part = m.group(2)
            if part == "self_attn.q_proj.weight":
                t = unpermute(t, text.num_attention_heads)
            elif part == "self_attn.k_proj.weight":
                t = unpermute(t, text.num_key_value_heads)
            out[f"layers.{m.group(1)}.{NATIVE_BLOCK[part]}"] = t
    return {k: v.contiguous() for k, v in out.items()}


def native_params(text):
    """The text model's `params.json` keys."""
    out = dict(
        dim=text.hidden_size,
        n_layers=text.num_hidden_layers,
        head_dim=text.head_dim,
        hidden_dim=text.intermediate_size,
        n_heads=text.num_attention_heads,
        n_kv_heads=text.num_key_value_heads,
        norm_eps=text.rms_norm_eps,
        vocab_size=text.vocab_size,
        rope_theta=text.rope_parameters["rope_theta"],
        tied_embeddings=bool(text.tie_word_embeddings),
        max_position_embeddings=text.max_position_embeddings,
    )
    rope = text.rope_parameters
    if rope.get("rope_type") == "yarn":
        orig = rope["original_max_position_embeddings"]
        out["yarn"] = dict(
            original_max_position_embeddings=orig,
            factor=rope["factor"],
            apply_scale=rope.get("mscale_all_dim") == 0.0,
            beta=rope["beta_fast"],
            alpha=rope["beta_slow"],
        )
        if rope.get("llama_4_scaling_beta"):
            out["llama_4_scaling"] = dict(original_max_position_embeddings=orig, beta=rope["llama_4_scaling_beta"])
    return out


def mistral3_native(model, config):
    text = config.text_config
    params = native_params(text)
    params["vision_encoder"] = dict(hidden_size=config.vision_config.hidden_size)
    state = native_text(model.state_dict(), text, "model.language_model", "lm_head.weight", "tok_embeddings.weight")
    convert = importlib.import_module("transformers.models.ministral3.convert_ministral3_weights_to_hf")
    back = convert.convert_state_dict(state, config)
    library = convert.convert_config(json.loads(json.dumps({k: v for k, v in params.items() if k != "vision_encoder"})), is_vision=False)
    return params, state, back, library


def voxtral_native(model, config):
    text = config.text_config
    audio = config.audio_config
    params = native_params(text)
    params["multimodal"] = dict(
        whisper_model_args=dict(
            encoder_args=dict(
                dim=audio.hidden_size,
                n_layers=audio.num_hidden_layers,
                hidden_dim=audio.intermediate_size,
                n_heads=audio.num_attention_heads,
                head_dim=audio.head_dim,
                vocab_size=audio.vocab_size,
            )
        )
    )
    # The release keeps the embedding table in the audio tower's namespace.
    state = native_text(
        model.state_dict(), text, "model.language_model", "lm_head.weight", "mm_whisper_embeddings.tok_embeddings.weight"
    )
    convert = importlib.import_module("transformers.models.voxtral.convert_voxtral_weights_to_hf")
    back = convert.convert_state_dict(state, text)
    library = convert.convert_config(json.loads(json.dumps(params))).text_config
    return params, state, back, library


# Folder name: (what the library writes, what the vendor's releases name it), for a prefix the
# library writes otherwise than the published checkpoints.
RELEASED_PREFIX = {"voxtral": ("language_model.model.model.", "language_model.model.")}


def released_names(name, path):
    """The checkpoint at `path` with its tensors under the names the releases use."""
    if name not in RELEASED_PREFIX:
        return
    wrote, released = RELEASED_PREFIX[name]
    tensors = load_file(str(path))
    save_file({(released + k[len(wrote):] if k.startswith(wrote) else k): v for k, v in tensors.items()}, str(path), metadata={"format": "pt"})


# Folder name: the native layout of the same weights, with the composite's tensors and text
# configuration the library's converter gives back from it.
NATIVE = {"mistral3": mistral3_native, "voxtral": voxtral_native}


def text_key(key):
    """A tensor of the text model under one name whichever prefix the library or a release
    puts it under."""
    key = re.sub(r"^(model\.language_model|language_model\.model)\.", "text.", key)
    return re.sub(r"^(language_model\.)?lm_head\.", "head.", key)


def write_native(name, model, config, out):
    params, state, back, library = NATIVE[name](model, config)
    want = {text_key(k): v for k, v in model.state_dict().items()}
    back = {text_key(k): v for k, v in back.items()}
    assert len(back) == len(state), f"{name}: the converter merges tensors"
    assert back.keys() <= want.keys(), f"{name}: the converter names {sorted(back.keys() - want.keys())}"
    for key, t in back.items():
        assert torch.equal(t, want[key]), f"{name}: the converter gives another {key}"
    text = config.text_config
    for key in ("hidden_size", "num_hidden_layers", "intermediate_size", "num_attention_heads", "num_key_value_heads", "head_dim", "vocab_size"):
        assert getattr(library, key) == getattr(text, key), f"{name}: params.json gives another {key}"
    for key in ("rope_type", "rope_theta", "factor", "original_max_position_embeddings", "beta_fast", "beta_slow", "llama_4_scaling_beta"):
        got, wanted = library.rope_parameters.get(key), text.rope_parameters.get(key)
        assert got == wanted or (key == "rope_type" and wanted == "default"), f"{name}: params.json gives {key} {got}, not {wanted}"
    (out / "params.json").write_text(json.dumps(params, indent=1) + "\n")
    save_file(state, str(out / "consolidated.safetensors"))


def seed_of(name):
    return sum((i + 1) * ord(c) for i, c in enumerate(name))


def randomise(model, seed):
    """Weights large enough that the logits spread: projections scaled by their fan-in, norm
    scales and biases perturbed, other scales drawn positive. Convolutions and the state-space
    parameters keep their init."""
    g = torch.Generator().manual_seed(seed)

    def normal(t, std):
        return torch.randn(t.shape, generator=g, dtype=t.dtype) * std

    with torch.no_grad():
        for path, module in model.named_modules():
            kind = type(module).__name__
            if isinstance(module, torch.nn.Conv1d):
                continue
            for name, p in module.named_parameters(recurse=False):
                if path.endswith(".router.proj") and name == "weight":
                    # The router scales its input to unit norm before this projection.
                    p.copy_(normal(p, 1.0))
                elif isinstance(module, (torch.nn.Linear, torch.nn.Embedding)) and name == "weight":
                    p.copy_(normal(p, 1.0 / math.sqrt(p.shape[-1])))
                elif "Norm" in kind and name == "weight":
                    p.add_(normal(p, 0.1))
                elif p.ndim == 1 and "scale" in name:
                    # Positive scales spread wide enough that reading them as one is seen.
                    p.copy_(torch.exp(normal(p, 0.5)))
                elif "bias" in name:
                    p.copy_(normal(p, 0.1))
                elif p.ndim >= 2:
                    p.copy_(normal(p, 1.0 / math.sqrt(p.shape[-1])))
        # A router's selection bias is a buffer; nonzero, it changes which experts are chosen.
        for name, buf in model.named_buffers():
            if name.endswith("e_score_correction_bias"):
                buf.copy_(normal(buf, 0.1))


def margin(logits):
    top = torch.topk(logits, 2).values
    return float(top[0] - top[1])


def experts_used(config):
    """The number of experts a token is routed to, `None` for a dense model."""
    for key in ("num_experts_per_tok", "top_k_experts"):
        if getattr(config, key, None):
            return getattr(config, key)
    ffn = getattr(config, "ffn_config", None)
    return getattr(ffn, "moe_top_k", None) if ffn is not None else None


def route_gap(model, ids, used):
    """The smallest gap, over every token and router, between the score of the last expert a
    token is routed to and the next one: under the rounding of the weights to 8 bits, a gap
    near zero can pick another expert."""
    gaps = []

    def hook(module, args):
        x = args[0].reshape(-1, args[0].shape[-1]).float()
        scores = x @ module.weight.float().T
        if getattr(module, "bias", None) is not None:
            scores = scores + module.bias.float()
        top = torch.sort(scores, dim=-1, descending=True).values
        if top.shape[-1] > used:
            gaps.append(float((top[:, used - 1] - top[:, used]).min()))

    handles = [
        m.register_forward_pre_hook(hook)
        for n, m in model.named_modules()
        if n.endswith((".gate", ".router", ".router.layer", ".router.proj"))
        and getattr(m, "weight", None) is not None
        and m.weight.ndim == 2
    ]
    with torch.no_grad():
        model(torch.tensor([ids]))
    for h in handles:
        h.remove()
    return min(gaps) if gaps else math.inf


# The modules whose weights a fp8 release stores as e4m3 bytes with a scale per 128 x 128 tile.
FP8_FRAGMENTS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "q_a_proj",
    "q_b_proj",
    "kv_a_proj_with_mqa",
    "kv_b_proj",
    "o_proj",
    "indexer.wq_b",
    "indexer.wk",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
    "experts.",
)
FP8_TILE = 128
FP8_MAX = 448.0


def fp8_tiles(w):
    """`w` as e4m3 bytes and the f32 scale of each tile: the tile's largest value over the
    format's, so a tile fills the range."""
    rows, cols = w.shape
    tiles = ((rows + FP8_TILE - 1) // FP8_TILE, (cols + FP8_TILE - 1) // FP8_TILE)
    scale = torch.ones(tiles)
    for i in range(tiles[0]):
        for j in range(tiles[1]):
            block = w[i * FP8_TILE : (i + 1) * FP8_TILE, j * FP8_TILE : (j + 1) * FP8_TILE]
            scale[i, j] = max(float(block.abs().max()), 1e-12) / FP8_MAX
    expand = scale.repeat_interleave(FP8_TILE, 0)[:rows].repeat_interleave(FP8_TILE, 1)[:, :cols]
    q = (w / expand).to(torch.float8_e4m3fn)
    return q, scale, q.to(torch.float32) * expand


def stored_as_fp8(key, t):
    return key.endswith(".weight") and t.ndim == 2 and any(f in key for f in FP8_FRAGMENTS)


def fp8_round_trip(model):
    """Every weight a fp8 release stores in fp8 replaced by the value its bytes and scales give.
    The bytes and scales are kept on the model under the names the checkpoint gives the weights,
    each routed expert's matrices apart as the checkpoint stores them."""
    stored = {}
    with torch.no_grad():
        for key, p in model.named_parameters():
            if key.endswith("experts.gate_up_proj"):
                half = p.shape[1] // 2
                for e in range(p.shape[0]):
                    for name, rows in (("gate_proj", slice(0, half)), ("up_proj", slice(half, None))):
                        q, scale, back = fp8_tiles(p[e, rows])
                        p[e, rows].copy_(back)
                        stored[key.removesuffix("gate_up_proj") + f"{e}.{name}.weight"] = (q, scale, back)
            elif key.endswith("experts.down_proj"):
                for e in range(p.shape[0]):
                    q, scale, back = fp8_tiles(p[e])
                    p[e].copy_(back)
                    stored[key.removesuffix("down_proj") + f"{e}.down_proj.weight"] = (q, scale, back)
            elif stored_as_fp8(key, p):
                q, scale, back = fp8_tiles(p)
                p.copy_(back)
                stored[key] = (q, scale, back)
    model.fp8_stored = stored


def write_fp8(path, model):
    """The checkpoint saved at `path` rewritten as a fp8 release writes it: the bytes of each
    weight it stores in fp8 and its tile scales beside them, the other tensors as they are."""
    state = load_file(str(path))
    out = {}
    for key, t in state.items():
        if key in model.fp8_stored:
            q, scale, back = model.fp8_stored[key]
            assert torch.equal(back, t), f"{key}: the weight is not its own fp8 value"
            out[key] = q.contiguous()
            out[key + "_scale_inv"] = scale.contiguous()
        else:
            assert not stored_as_fp8(key, t), f"{key}: a weight left out of fp8"
            out[key] = t
    save_file(out, str(path), metadata={"format": "pt"})


def topk_gap(model, ids):
    """The smallest gap, over every call of `Tensor.topk` of the model, between the last value
    kept and the first dropped: a router's choice and an indexer's selection both go through
    it. A row with no unmasked value past the cut is not counted."""
    gaps = []
    original = torch.Tensor.topk

    def patched(self, k, *args, **kw):
        if self.shape[-1] > k:
            top = original(self, k + 1, dim=-1).values
            kept, dropped = top[..., k - 1], top[..., k]
            # A masked score is the type's lowest value, or minus infinity.
            ok = (kept > -1e30) & (dropped > -1e30)
            if ok.any():
                gaps.append(float((kept - dropped)[ok].min()))
        return original(self, k, *args, **kw)

    torch.Tensor.topk = patched
    try:
        with torch.no_grad():
            model(torch.tensor([ids]))
    finally:
        torch.Tensor.topk = original
    return min(gaps) if gaps else math.inf


def layer_record(model, ids):
    """Every decoder layer's output over `ids`, and the tokens each query of a layer selects
    when the layer returns them, in the order the layers run."""
    outputs = []

    def hook(module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        picked = output[1] if isinstance(output, tuple) and len(output) > 1 else None
        outputs.append((hidden.detach()[0], None if picked is None else picked.detach()[0]))

    handles = [layer.register_forward_hook(hook) for layer in model.model.layers]
    with torch.no_grad():
        model(torch.tensor([ids]))
    for h in handles:
        h.remove()
    return [
        {
            "hidden": [float(x) for x in hidden.flatten()],
            "selected": None if picked is None else [[int(i) for i in row] for row in picked],
        }
        for hidden, picked in outputs
    ]


def q8(t):
    """`t` rounded as 8-bit blocks of 32 along its last axis, each with its own scale."""
    if t.ndim < 1 or t.shape[-1] % 32:
        return t
    blocks = t.reshape(-1, 32)
    scale = blocks.abs().amax(-1, keepdim=True) / 127
    scale[scale == 0] = 1
    return (torch.round(blocks / scale) * scale).reshape(t.shape)


def rounding_cosine(model, ids, steps, prompt_len):
    """The smallest cosine, over the steps, between the logits of each step and those of a copy
    of the model whose projections, and the inputs of its linear layers, are rounded to 8 bits
    as the loader's block format rounds them."""
    rounded = copy.deepcopy(model)
    # An output head tied to the embedding table is read in full, as the table is.
    tables = {id(m.weight) for m in rounded.modules() if isinstance(m, torch.nn.Embedding)}
    with torch.no_grad():
        for module in rounded.modules():
            if isinstance(module, (torch.nn.Embedding, torch.nn.Conv1d)) or "Norm" in type(module).__name__:
                continue
            if id(getattr(module, "weight", None)) in tables:
                continue
            for _, p in module.named_parameters(recurse=False):
                if p.ndim >= 2:
                    p.copy_(q8(p))
            if isinstance(module, torch.nn.Linear):
                forward = module.forward
                module.forward = lambda x, forward=forward: forward(q8(x))
        cosines = []
        for i, want in enumerate(steps):
            got = rounded(torch.tensor([ids[: prompt_len + i]])).logits[0, -1].float()
            cosines.append(float(torch.nn.functional.cosine_similarity(got, want, dim=0)))
    return min(cosines)


# A seed is kept when every routing decision is clear of a tie by this much, and when the
# logits of the model rounded to 8 bits keep this cosine with its own.
ROUTE_GAP = 0.05
ROUNDING_COSINE = 0.9995
ATTEMPTS = 64
# A model with a choice at every layer, over few tokens, cannot clear all of them by as much.
ROUTE_GAP_OF = {name: 0.003 for name in PER_LAYER}


def run(name, attempt):
    config_class, model_class, keys = ARCHS[name]
    seed = seed_of(name) + 7919 * attempt
    torch.manual_seed(seed)
    config = getattr(tf, config_class)(**keys)
    config._attn_implementation = "eager"
    model = getattr(tf, model_class)(config).to(torch.float32).eval()
    randomise(model, seed)
    if name in FP8:
        fp8_round_trip(model)
    ids = list(PROMPTS.get(name, PROMPT))
    steps = []
    nexts, margins = [], []
    with torch.no_grad():
        for _ in range(STEPS):
            logits = model(torch.tensor([ids])).logits[0, -1].float()
            steps.append(logits)
            nexts.append(int(torch.argmax(logits)))
            margins.append(margin(logits))
            ids.append(nexts[-1])
    used = experts_used(config)
    if getattr(config, "index_topk", None):
        gap = topk_gap(model, ids)
    else:
        gap = route_gap(model, ids, used) if used else math.inf
    rounding = rounding_cosine(model, ids, steps, len(PROMPTS.get(name, PROMPT)))
    return model, steps, nexts, margins, gap, rounding


def score(got, name):
    """How far a seed stays from both limits, in units of each: at least one when both hold."""
    gap, rounding = got[4], got[5]
    limit = ROUTE_GAP_OF.get(name, ROUTE_GAP)
    return min(gap / limit, (1 - ROUNDING_COSINE) / max(1 - rounding, 1e-9))


def build(name, out_root):
    """The first seed that holds both limits, else the best of `ATTEMPTS`."""
    best = None
    # A model that selects tokens and experts at several places needs more seeds to find one
    # whose every choice is clear of a tie.
    for attempt in range(ATTEMPTS * 10 if name in PER_LAYER else ATTEMPTS):
        got = run(name, attempt)
        if best is None or score(got, name) > score(best, name):
            best = got
        if score(got, name) >= 1:
            break
    model, steps, nexts, margins, gap, rounding = best
    out = out_root / name
    with tempfile.TemporaryDirectory() as tmp:
        model.save_pretrained(tmp, safe_serialization=True)
        out.mkdir(parents=True, exist_ok=True)
        for f in ("config.json", "model.safetensors"):
            shutil.copy(Path(tmp) / f, out / f)
    released_names(name, out / "model.safetensors")
    if name in FP8:
        write_fp8(out / "model.safetensors", model)
        config = json.loads((out / "config.json").read_text())
        config["quantization_config"] = {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "activation_scheme": "dynamic",
            "weight_block_size": [FP8_TILE, FP8_TILE],
        }
        (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    prompt = PROMPTS.get(name, PROMPT)
    reference = {
        "class": ARCHS[name][1],
        "prompt": prompt,
        "logits": [float(x) for x in steps[0]],
        "next_ids": nexts,
        "step_logits": [[float(x) for x in step] for step in steps],
        "next_margins": margins,
    }
    if name in PER_LAYER:
        reference["layers"] = layer_record(model, prompt)
    if gap != math.inf:
        reference["route_gap"] = gap
    reference["rounding_cosine"] = rounding
    (out / "reference.json").write_text(json.dumps(reference, indent=1) + "\n")
    if name in NATIVE:
        write_native(name, model, model.config, out)
    size = sum(f.stat().st_size for f in out.iterdir())
    print(f"{name}: {size} bytes, next {nexts}, margins {[round(m, 3) for m in margins]}, route gap {gap:.3f}, rounding {rounding:.5f}")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    out_root = Path(sys.argv[1])
    names = sys.argv[2:] or list(ARCHS)
    for name in names:
        build(name, out_root)


if __name__ == "__main__":
    main()
