#!/usr/bin/env python3
"""Mistral Large 4 vision tower outputs from the transformers classes, in float32 on the CPU.

The tower is `PixtralVisionModel`, the projector `MistralLarge4MultiModalProjector`, the pixels
those of `PixtralImageProcessorPil` at the patch side times the merge, as `PixtralProcessor`
asks. The native tensors are renamed and their Q and K rows permuted by the operation
transformers applies when it loads the release (`PermuteForRope`).

The image is computed, never read: pixel (x, y) is
((7x + 3y) % 256, (x * y) % 256, (5x + 10y) % 256).

Usage:
  mistral_large4_vision_vectors.py tiny OUT_DIR
      A tiny random tower stored as the release stores it: params.json, processor_config.json,
      consolidated.safetensors in bfloat16 with the token table, and reference.json with the
      pixels, the tower's last hidden state, the projected rows and their grid, over a 90 x 50
      image the processor scales down.
  mistral_large4_vision_vectors.py released SNAPSHOT OUT_FILE
      The same outputs of the released tower over a 150 x 100 image the processor scales up,
      with the configuration the release's config.json gives transformers.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file

from transformers import AutoConfig
from transformers.core_model_loading import PermuteForRope
from transformers.models.mistral_large4.modeling_mistral_large4 import (
    MistralLarge4MultiModalProjector,
)
from transformers.models.pixtral.configuration_pixtral import PixtralVisionConfig
from transformers.models.pixtral.image_processing_pil_pixtral import PixtralImageProcessorPil
from transformers.models.pixtral.modeling_pixtral import PixtralVisionModel

TOWER = ("vision_encoder.", "vision_language_adapter.", "patch_merger.", "pre_mm_projector_norm.")
TABLE = "tok_embeddings.weight"


def image(width, height):
    x = np.arange(width)[None, :]
    y = np.arange(height)[:, None]
    rgb = np.stack(
        [(7 * x + 3 * y) % 256, (x * y) % 256, (5 * x + 10 * y) % 256], axis=-1
    ).astype(np.uint8)
    return Image.fromarray(rgb, "RGB")


def hf_name(native):
    """The transformers name of a native tower tensor, and whether its rows are permuted."""
    name = native
    for src, dst in [
        ("vision_encoder.", "tower."),
        ("pre_mm_projector_norm.", "projector.norm."),
        ("patch_merger.", "projector.patch_merger."),
        ("vision_language_adapter.w_in.", "projector.linear_1."),
        ("vision_language_adapter.w_out.", "projector.linear_2."),
    ]:
        if name.startswith(src):
            name = dst + name[len(src):]
    permuted = ".attention.wq." in name or ".attention.wk." in name
    for src, dst in [
        (".attention.wq.", ".attention.q_proj."),
        (".attention.wk.", ".attention.k_proj."),
        (".attention.wv.", ".attention.v_proj."),
        (".attention.wo.", ".attention.o_proj."),
        (".feed_forward.w1.", ".feed_forward.gate_proj."),
        (".feed_forward.w2.", ".feed_forward.down_proj."),
        (".feed_forward.w3.", ".feed_forward.up_proj."),
    ]:
        name = name.replace(src, dst)
    return name, permuted


def build(config, tensors):
    """The tower and the projector in float32 from the native tensors `tensors`."""
    tower = PixtralVisionModel(config.vision_config).float().eval()
    projector = MistralLarge4MultiModalProjector(config).float().eval()
    permute = PermuteForRope(subconfig_key="vision_config")
    state = {"tower": {}, "projector": {}}
    for native, t in tensors.items():
        name, permuted = hf_name(native)
        t = t.float()
        if permuted:
            t = permute._permute_for_rope(t, config)
        part, rest = name.split(".", 1)
        state[part][rest] = t
    tower.load_state_dict(state["tower"], strict=True)
    projector.load_state_dict(state["projector"], strict=True)
    return tower, projector


def outputs(config, tower, projector, processor_config, img, merge):
    ip = processor_config["image_processor"]
    side = ip["patch_size"] * merge
    proc = PixtralImageProcessorPil(
        size={"longest_edge": ip["size"]["longest_edge"]},
        patch_size={"height": side, "width": side},
        image_mean=ip["image_mean"],
        image_std=ip["image_std"],
    )
    batch = proc(images=[img], return_tensors="pt")
    pixels = batch["pixel_values"].float()
    sizes = batch["image_sizes"]
    h, w = int(sizes[0][0]), int(sizes[0][1])
    pixels = pixels[..., :h, :w]
    with torch.no_grad():
        hidden = tower(pixels, image_sizes=sizes).last_hidden_state
        rows = projector(hidden.squeeze(0), sizes)
    patch = config.vision_config.patch_size
    grid = [h // patch // merge, w // patch // merge]
    assert rows.shape[0] == grid[0] * grid[1], (rows.shape, grid)
    return {
        "image": [img.width, img.height],
        "pixels_shape": list(pixels.shape),
        "pixels": pixels.flatten().tolist(),
        "hidden_shape": list(hidden.squeeze(0).shape),
        "hidden": hidden.flatten().tolist(),
        "rows_shape": list(rows.shape),
        "rows": rows.flatten().tolist(),
        "grid": grid,
    }


def config_of(params):
    """The configuration the tower and the projector read, from a native `params.json`."""
    ve = params["vision_encoder"]
    vision = PixtralVisionConfig(
        hidden_size=ve["hidden_size"],
        intermediate_size=ve["intermediate_size"],
        num_hidden_layers=ve["num_hidden_layers"],
        num_attention_heads=ve["num_attention_heads"],
        num_channels=ve["num_channels"],
        image_size=ve["image_size"],
        patch_size=ve["patch_size"],
        hidden_act="silu",
        rope_parameters={"rope_theta": ve["rope_theta"], "rope_type": "axial"},
    )
    vision._attn_implementation = "eager"
    text = SimpleNamespace(hidden_size=params["dim"], rms_norm_eps=params["norm_eps"])
    return SimpleNamespace(
        vision_config=vision,
        text_config=text,
        spatial_merge_size=ve["spatial_merge_size"],
        vision_feature_layer=-1,
        multimodal_projector_bias=ve["adapter_bias"],
        projector_hidden_act="gelu",
    )


def tiny(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    width, heads, layers, ffn, patch, merge, text, vocab = 32, 2, 2, 48, 4, 2, 24, 16
    params = {
        "dim": text,
        "norm_eps": 1e-5,
        "vocab_size": vocab,
        "vision_encoder": {
            "image_token_id": 10,
            "image_break_token_id": 12,
            "image_end_token_id": 13,
            "intermediate_size": ffn,
            "num_hidden_layers": layers,
            "num_attention_heads": heads,
            "mm_projector_id": "patch_merge",
            "spatial_merge_size": merge,
            "hidden_size": width,
            "num_channels": 3,
            "image_size": 64,
            "max_image_size": 64,
            "patch_size": patch,
            "rope_theta": 10000.0,
            "add_pre_mm_projector_layer_norm": True,
            "adapter_bias": False,
        },
    }
    processor_config = {
        "image_processor": {
            "image_mean": [0.48145466, 0.4578275, 0.40821073],
            "image_std": [0.26862954, 0.26130258, 0.27577711],
            "patch_size": patch,
            "size": {"longest_edge": 64},
        },
        "patch_size": patch,
        "spatial_merge_size": merge,
    }

    def mat(rows, cols):
        return torch.randn(rows, cols) / cols**0.5

    def norm(n):
        return 1.0 + 0.1 * torch.randn(n)

    tensors = {
        "vision_encoder.patch_conv.weight": torch.randn(width, 3, patch, patch) / (3 * patch * patch) ** 0.5,
        "vision_encoder.ln_pre.weight": norm(width),
        "pre_mm_projector_norm.weight": norm(width),
        "patch_merger.merging_layer.weight": mat(width, width * merge * merge),
        "vision_language_adapter.w_in.weight": mat(text, width),
        "vision_language_adapter.w_out.weight": mat(text, text),
        TABLE: torch.randn(vocab, text),
    }
    for i in range(layers):
        p = f"vision_encoder.transformer.layers.{i}"
        for w in ["wq", "wk", "wv", "wo"]:
            tensors[f"{p}.attention.{w}.weight"] = mat(width, width)
        tensors[f"{p}.attention_norm.weight"] = norm(width)
        tensors[f"{p}.ffn_norm.weight"] = norm(width)
        tensors[f"{p}.feed_forward.w1.weight"] = mat(ffn, width)
        tensors[f"{p}.feed_forward.w3.weight"] = mat(ffn, width)
        tensors[f"{p}.feed_forward.w2.weight"] = mat(width, ffn)
    stored = {k: v.to(torch.bfloat16).contiguous() for k, v in tensors.items()}
    save_file(stored, str(out / "consolidated.safetensors"))
    (out / "params.json").write_text(json.dumps(params, indent=2) + "\n")
    (out / "processor_config.json").write_text(json.dumps(processor_config, indent=2) + "\n")

    config = config_of(params)
    tower, projector = build(config, {k: v for k, v in stored.items() if k.startswith(TOWER)})
    ref = outputs(config, tower, projector, processor_config, image(90, 50), merge)
    ref["break"] = stored[TABLE][params["vision_encoder"]["image_break_token_id"]].float().tolist()
    (out / "reference.json").write_text(json.dumps(ref) + "\n")
    print("tiny:", ref["pixels_shape"], ref["rows_shape"], ref["grid"])


def released(snapshot, out_file):
    snap = Path(snapshot)
    params = json.loads((snap / "params.json").read_text())
    processor_config = json.loads((snap / "processor_config.json").read_text())
    processor_config["image_processor"].setdefault("patch_size", params["vision_encoder"]["patch_size"])
    index = json.loads((snap / "consolidated.safetensors.index.json").read_text())["weight_map"]
    names = [n for n in index if n.startswith(TOWER)]
    tensors = {}
    for shard in sorted({index[n] for n in names}):
        with safe_open(str(snap / shard), framework="pt") as f:
            for n in names:
                if index[n] == shard:
                    tensors[n] = f.get_tensor(n)
    with safe_open(str(snap / index[TABLE]), framework="pt") as f:
        brk = f.get_slice(TABLE)[params["vision_encoder"]["image_break_token_id"]]
    config = AutoConfig.from_pretrained(str(snap))
    config.vision_config._attn_implementation = "eager"
    tower, projector = build(config, tensors)
    del tensors
    merge = params["vision_encoder"]["spatial_merge_size"]
    ref = outputs(config, tower, projector, processor_config, image(150, 100), merge)
    ref["break"] = brk.float().flatten().tolist()
    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    Path(out_file).write_text(json.dumps(ref) + "\n")
    print("released:", ref["pixels_shape"], ref["rows_shape"], ref["grid"])


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    if sys.argv[1] == "tiny":
        tiny(sys.argv[2])
    elif sys.argv[1] == "released":
        released(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
