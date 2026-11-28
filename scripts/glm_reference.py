#!/usr/bin/env python3
"""The released GLM-5.3 checkpoint run by the reference library in float32 on the CPU.

The layers are the library's own `GlmMoeDsaDecoderLayer`, built one at a time from the shards,
the fp8 weights dequantised as torch does (byte value times the scale of its 128 x 128 tile).
The routed experts are read from the shards when the router picks them, so that no layer holds
its 256 experts at once. Their product is the library's expert loop over those weights.

The output file holds, as float32 safetensors:

- `tokens`: the prompt's ids, the tokenizer's encoding of PROMPT;
- `hidden.L`: the output of layer L over the prompt, for L in LAYERS;
- `ids`: the prompt followed by the greedy ids, one pass of the whole model per id, as many as
  `hf_vectors.py` records for a model;
- `logits.S`: the logits of the last position at step S.

The fp8 tiles are as wide as the configuration's `weight_block_size` says.

Each call runs one pass of the whole model and adds one greedy id: a call on an existing
OUT_FILE continues it, until STEPS ids follow the prompt.

Usage: glm_reference.py CHECKPOINT_DIR OUT_FILE
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from hf_vectors import STEPS  # noqa: E402

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoTokenizer
from transformers.models.glm_moe_dsa import modeling_glm_moe_dsa as M

PROMPT = "[gMASK]<sop>The capital of France is"
# Dense with its own indexer, routed reusing a selection, routed with its own indexer, and
# another that reuses.
LAYERS = [0, 3, 4, 6]

torch.set_grad_enabled(False)


class Shards:
    """The checkpoint's tensors by name, dequantised to float32 when stored as fp8 tiles."""

    def __init__(self, root, block):
        self.root = Path(root)
        self.block = block
        index = json.loads((self.root / "model.safetensors.index.json").read_text())
        self.where = index["weight_map"]
        self.open = {}

    def raw(self, name):
        part = self.where[name]
        if part not in self.open:
            self.open[part] = safe_open(self.root / part, "pt")
        return self.open[part].get_tensor(name)

    def get(self, name):
        t = self.raw(name)
        if t.dtype != torch.float8_e4m3fn:
            return t.float()
        scale = self.raw(name + "_scale_inv").float()
        rows, cols = t.shape
        (br, bc) = self.block
        if rows % br == 0 and cols % bc == 0:
            tiles = t.float().view(rows // br, br, cols // bc, bc)
            return (tiles * scale[:, None, :, None]).view(rows, cols)
        expand = scale.repeat_interleave(br, 0)[:rows].repeat_interleave(bc, 1)[:, :cols]
        return t.float() * expand


class ShardExperts(torch.nn.Module):
    """`GlmMoeDsaExperts.forward` over the experts of layer `layer`, each read when routed to."""

    def __init__(self, shards, layer, config):
        super().__init__()
        self.shards = shards
        self.prefix = f"model.layers.{layer}.mlp.experts"
        self.num_experts = config.n_routed_experts
        self.act_fn = M.ACT2FN[config.hidden_act]

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states)
        mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1)
        mask = mask.permute(2, 1, 0)
        hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for e in hit:
            e = int(e[0])
            if e == self.num_experts:
                continue
            pos, tok = torch.where(mask[e])
            w = lambda p: self.shards.get(f"{self.prefix}.{e}.{p}.weight")
            gate_up = torch.cat([w("gate_proj"), w("up_proj")], dim=0)
            gate, up = torch.nn.functional.linear(hidden_states[tok], gate_up).chunk(2, dim=-1)
            h = torch.nn.functional.linear(self.act_fn(gate) * up, w("down_proj"))
            h = h * top_k_weights[tok, pos, None]
            final.index_add_(0, tok, h.to(final.dtype))
        return final


def layer_of(shards, config, i):
    """Layer `i` of the checkpoint, every weight but the routed experts loaded."""
    with torch.device("meta"):
        layer = M.GlmMoeDsaDecoderLayer(config, i)
    prefix = f"model.layers.{i}."
    state = {}
    for name, p in list(layer.named_parameters()) + list(layer.named_buffers()):
        if name.startswith("mlp.experts."):
            continue
        state[name] = shards.get(prefix + name).reshape(p.shape)
    if hasattr(layer.mlp, "experts"):
        layer.mlp.experts = ShardExperts(shards, i, config)
    layer.load_state_dict(state, strict=False, assign=True)
    return layer.float().eval()


def run(shards, config, ids, keep):
    """The logits of the last position of `ids`, and the outputs of the layers in `keep`."""
    n = len(ids)
    embed = shards.get("model.embed_tokens.weight")
    hidden = embed[torch.tensor(ids)].unsqueeze(0)
    del embed
    positions = torch.arange(n).unsqueeze(0)
    rope = M.GlmMoeDsaRotaryEmbedding(config)
    cos_sin = rope(hidden, positions)
    low = torch.finfo(torch.float32).min
    mask = torch.full((n, n), low).triu(1).view(1, 1, n, n)
    kept = {}
    topk = None
    for i in range(config.num_hidden_layers):
        t = time.time()
        layer = layer_of(shards, config, i)
        hidden, topk = layer(
            hidden,
            attention_mask=mask,
            position_ids=positions,
            position_embeddings=cos_sin,
            prev_topk_indices=topk,
        )
        del layer
        if i in keep:
            kept[i] = hidden[0].clone()
        print(f"layer {i}: {time.time() - t:.1f} s", flush=True)
    norm = shards.get("model.norm.weight")
    last = hidden[0, -1]
    last = last * torch.rsqrt(last.pow(2).mean() + config.rms_norm_eps) * norm
    head = shards.get("lm_head.weight")
    return head @ last, kept


def main():
    root, out = sys.argv[1], sys.argv[2]
    config = AutoConfig.from_pretrained(root)
    config._attn_implementation = "eager"
    tokenizer = AutoTokenizer.from_pretrained(root)
    prompt = tokenizer.encode(PROMPT, add_special_tokens=False)
    shards = Shards(root, tuple(config.quantization_config["weight_block_size"]))
    if Path(out).exists():
        tensors = load_file(out)
        ids = [int(x) for x in tensors["ids"]]
    else:
        tensors = {"tokens": torch.tensor(prompt, dtype=torch.float32)}
        ids = list(prompt)
    step = len(ids) - len(prompt)
    if step >= STEPS:
        print(f"{out} holds its {STEPS} steps")
        return
    logits, kept = run(shards, config, ids, LAYERS if step == 0 else [])
    for i, h in kept.items():
        tensors[f"hidden.{i}"] = h.contiguous()
    tensors[f"logits.{step}"] = logits.contiguous()
    ids.append(int(logits.argmax()))
    print(f"step {step}: {ids[-1]} {tokenizer.decode([ids[-1]])!r}", flush=True)
    tensors["ids"] = torch.tensor(ids, dtype=torch.float32)
    save_file(tensors, out)


if __name__ == "__main__":
    main()
