#!/usr/bin/env python3
"""Mistral Large 4 text outputs from the transformers classes, in float32 on the CPU.

Each decoder layer is a `MistralLarge4TextDecoderLayer` built on the meta device and filled from
the consolidated checkpoint just before it runs, then emptied. The fp8 tiles are widened with
their scales. The routed experts are read one at a time, when routing hits them. The loop over
the layers is `MistralLarge4TextModel.forward`: causal mask, rotary embedding, shared latent
rows, top-k indices handed to the next layer.

Usage:
  mistral_large4_transformers.py layers SNAPSHOT OUT_FILE LAYERS
      The output of the first LAYERS layers over a fixed prompt, in the format
      `the_released_layers_match_the_reference` reads.
  mistral_large4_transformers.py logits SNAPSHOT OUT_FILE IDS_JSON
      The whole model over each prompt of IDS_JSON, a list of id lists: the ids and the values
      of the last row's 10 largest logits, in the format
      `the_released_model_gives_the_reference_next_tokens` reads.
  mistral_large4_transformers.py image SNAPSHOT VISION_JSON OUT_FILE IDS_JSON
      The same over each chat prompt of IDS_JSON with the image of VISION_JSON (written by
      `mistral_large4_vision_vectors.py released`) right after the prompt's last `[INST]`: its
      `[IMG]`, `[IMG_BREAK]` and `[IMG_END]` tokens as `PixtralProcessor` lays them out, the
      tower's rows over the `[IMG]` rows.
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from transformers import AutoConfig
from transformers.cache_utils import KVSharingDict
from transformers.masking_utils import create_causal_mask
from transformers.models.mistral_large4 import modeling_mistral_large4 as M

PROMPT = [1, 17, 42, 99, 5, 73, 8, 61, 30, 12, 44, 7]
TOP = 10
# The tekken ids of `[INST]` and `[IMG]`.
INST = 3
IMAGE_TOKEN = 10


class Weights:
    """Checkpoint tensors widened to float32, kept for the current layer only."""

    def __init__(self, path):
        self.path = Path(path)
        self.where = json.loads((self.path / "consolidated.safetensors.index.json").read_text())[
            "weight_map"
        ]
        self.block = json.loads((self.path / "config.json").read_text())["quantization_config"][
            "weight_block_size"
        ]
        self.files = {}
        self.cache = {}

    def raw(self, name):
        f = self.where[name]
        if f not in self.files:
            self.files[f] = safe_open(str(self.path / f), framework="pt")
        return self.files[f].get_tensor(name)

    def __call__(self, name):
        if name not in self.cache:
            t = self.raw(name)
            if t.dtype == torch.float8_e4m3fn:
                scale = self.raw(name.removesuffix(".weight") + ".qscale_weight").float()
                rows, cols = t.shape
                br, bc = self.block
                tiles = scale.repeat_interleave(br, 0)[:rows].repeat_interleave(bc, 1)[:, :cols]
                t = t.float() * tiles
            self.cache[name] = t.float()
        return self.cache[name]

    def rows(self, name, ids):
        return self.raw(name)[torch.tensor(ids)].float()

    def drop_layer(self):
        self.cache = {k: v for k, v in self.cache.items() if not k.startswith("layers.")}


def ckpt_name(il, tf):
    """The checkpoint name of a parameter of decoder layer `il`: transformers' renames inverted."""
    rules = [
        ("self_attn.indexer.softmax_scaling.scale", "attention.indexer.ssmax_scaling.s"),
        ("self_attn.indexer.softmax_scaling.bias", "attention.indexer.ssmax_scaling.b"),
        ("self_attn.indexer.", "attention.indexer."),
        ("self_attn.softmax_scaling.scale", "attention.ssmax_scaling.s"),
        ("self_attn.softmax_scaling.bias", "attention.ssmax_scaling.b"),
        ("self_attn.q_proj.", "attention.wq."),
        ("self_attn.kv_a_proj_with_mqa.", "attention.wkv_a_with_mqa."),
        ("self_attn.kv_a_layernorm.", "attention.kv_a_norm."),
        ("self_attn.kv_b_proj.", "attention.wkv_b."),
        ("self_attn.o_proj.", "attention.wo."),
        ("input_layernorm.", "attention_norm."),
        ("post_attention_layernorm.", "ffn_norm."),
        ("mlp.gate.weight", "gate.weight"),
        ("mlp.shared_experts.gate_proj.", "shared_experts.w1."),
        ("mlp.shared_experts.up_proj.", "shared_experts.w3."),
        ("mlp.shared_experts.down_proj.", "shared_experts.w2."),
        ("mlp.gate_proj.", "feed_forward.w1."),
        ("mlp.up_proj.", "feed_forward.w3."),
        ("mlp.down_proj.", "feed_forward.w2."),
    ]
    for a, b in rules:
        if tf.startswith(a):
            return f"layers.{il}." + b + tf[len(a):]
    raise KeyError(tf)


class LazyExperts(torch.nn.Module):
    """`MistralLarge4TextExperts.forward` with each expert read when routing hits it."""

    def __init__(self, w, il, num_experts):
        super().__init__()
        self.w, self.il, self.num_experts = w, il, num_experts

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states)
        mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        p = f"layers.{self.il}.experts."
        for e in hit:
            e = int(e[0])
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(mask[e])
            cur = hidden_states[token_idx]
            gate_up = torch.cat([self.w(p + f"{e}.w1.weight"), self.w(p + f"{e}.w3.weight")], 0)
            gate, up = F.linear(cur, gate_up).chunk(2, dim=-1)
            out = F.linear(F.silu(gate) * up, self.w(p + f"{e}.w2.weight"))
            out = out * top_k_weights[token_idx, top_k_pos, None]
            final.index_add_(0, token_idx, out.to(final.dtype))
            for n in ("w1", "w2", "w3"):
                self.w.cache.pop(p + f"{e}.{n}.weight", None)
        return final


def text_config(snapshot, layers):
    """The release's text configuration cut to its first `layers` layers."""
    cfg = AutoConfig.from_pretrained(str(snapshot))
    d = cfg.text_config.to_dict()
    d["num_hidden_layers"] = layers
    for k, v in list(d.items()):
        if isinstance(v, list) and len(v) > layers and k != "eos_token_id":
            d[k] = v[:layers]
    d.pop("qk_head_dim", None)
    tc = type(cfg.text_config)(**{k: v for k, v in d.items() if k != "transformers_version"})
    tc._attn_implementation = "eager"
    return tc


def build_layer(config, il, w):
    with torch.device("meta"):
        layer = M.MistralLarge4TextDecoderLayer(config, il)
    if isinstance(layer.mlp, M.MistralLarge4TextMoE):
        layer.mlp.experts = LazyExperts(w, il, config.n_routed_experts)
    for name, _ in list(layer.named_parameters()):
        mod = layer
        *path, leaf = name.split(".")
        for part in path:
            mod = getattr(mod, part)
        mod._parameters[leaf] = torch.nn.Parameter(w(ckpt_name(il, name)), requires_grad=False)
    return layer


def run(snapshot, layers, prompts, images=None):
    """Each prompt through the first `layers` layers: every layer's output, and the last state.

    `images[i]`, when given, holds the rows that replace the `[IMG]` rows of prompt `i`, in
    order, as `MistralLarge4Model.forward` scatters them.
    """
    config = text_config(snapshot, layers)
    w = Weights(snapshot)
    rotary = M.MistralLarge4TextRotaryEmbedding(config)
    with torch.no_grad():
        rotary.alpha.copy_(w("lerope.alpha"))
    states = []
    for i, ids in enumerate(prompts):
        x = w.rows("tok_embeddings.weight", ids)[None]
        if images is not None and images[i] is not None:
            mask = (torch.tensor(ids) == IMAGE_TOKEN)[None, :, None].expand_as(x)
            x = x.masked_scatter(mask, images[i].to(x.dtype))
        pos = torch.arange(len(ids))[None]
        mask = create_causal_mask(
            config=config,
            inputs_embeds=x,
            attention_mask=None,
            cache=None,
            position_ids=pos,
            allow_is_causal_skip=False,
        )
        states.append(
            dict(ids=ids, x=x, pos=pos, mask=mask, pe=rotary(x, position_ids=pos),
                 shared=KVSharingDict(), prev=None, out=[])
        )
    for il in range(layers):
        with torch.no_grad():
            layer = build_layer(config, il, w)
            for s in states:
                s["x"], s["prev"] = layer(
                    s["x"],
                    shared_kv_states=s["shared"],
                    attention_mask=s["mask"],
                    position_ids=s["pos"],
                    position_embeddings=s["pe"],
                    prev_topk_indices=s["prev"],
                )
                s["out"].append(s["x"][0].clone())
        del layer
        w.drop_layer()
        print(f"layer {il}", flush=True)
    return config, w, states


def logits_of(config, w, h):
    """The capped logits of the last row `h`."""
    norm = w("norm.weight")
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + config.rms_norm_eps) * norm
    out_w = w.raw("output.weight")
    logits = torch.cat(
        [out_w[i : i + 16384].float() @ h for i in range(0, out_w.shape[0], 16384)]
    )
    cap = config.final_logit_softcapping
    return cap * torch.tanh(logits / cap)


def main():
    torch.set_grad_enabled(False)
    mode = sys.argv[1]
    if mode == "layers":
        snapshot, out, layers = sys.argv[2], sys.argv[3], int(sys.argv[4])
        config, _, states = run(snapshot, layers, [PROMPT])
        Path(out).write_text(
            json.dumps(
                {
                    "prompt": PROMPT,
                    "index_topk": config.index_topk,
                    "layers": [{"hidden": h.flatten().tolist()} for h in states[0]["out"]],
                }
            )
            + "\n"
        )
    elif mode == "logits":
        snapshot, out, ids_file = sys.argv[2], sys.argv[3], sys.argv[4]
        prompts = json.loads(Path(ids_file).read_text())
        n = json.loads((Path(snapshot) / "config.json").read_text())["text_config"][
            "num_hidden_layers"
        ]
        config, w, states = run(snapshot, n, prompts)
        result = []
        for s in states:
            top = logits_of(config, w, s["x"][0, -1]).topk(TOP)
            result.append(
                {"ids": s["ids"], "top_ids": top.indices.tolist(), "top_logits": top.values.tolist()}
            )
        Path(out).write_text(json.dumps(result) + "\n")
    elif mode == "image":
        snapshot, vision_file, out, ids_file = sys.argv[2:6]
        vision = json.loads(Path(vision_file).read_text())
        params = json.loads((Path(snapshot) / "params.json").read_text())["vision_encoder"]
        down, across = vision["grid"]
        layout = ([IMAGE_TOKEN] * across + [params["image_break_token_id"]]) * down
        layout[-1] = params["image_end_token_id"]
        rows = torch.tensor(vision["rows"]).reshape(vision["rows_shape"])
        prompts, images = [], []
        for ids in json.loads(Path(ids_file).read_text()):
            at = len(ids) - 1 - ids[::-1].index(INST)
            prompts.append(ids[: at + 1] + layout + ids[at + 1 :])
            images.append(rows)
        n = json.loads((Path(snapshot) / "config.json").read_text())["text_config"][
            "num_hidden_layers"
        ]
        config, w, states = run(snapshot, n, prompts, images)
        result = []
        for s, ids in zip(states, json.loads(Path(ids_file).read_text())):
            top = logits_of(config, w, s["x"][0, -1]).topk(TOP)
            result.append(
                {
                    "text_ids": ids,
                    "ids": s["ids"],
                    "top_ids": top.indices.tolist(),
                    "top_logits": top.values.tolist(),
                }
            )
        Path(out).write_text(json.dumps(result) + "\n")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
