#!/usr/bin/env python3
"""Mistral Large 4 checkpoints and the outputs of the architecture written out in torch.

No released library holds a class of the architecture, so the model is written here in float32
on the CPU, in the expanded form a reader checks by eye: every cached latent row goes through
`wkv_b` to a key and a value per head.

The architecture, per decoder layer:
- RMS norm, then latent attention: the query projected in 1 step, 1 latent row per token
  normalised, beside a position key on the layers that rotate.
- Every fourth layer rotates nothing: its key is the whole head, unrotated.
- A layer listed with another layer's index in `kv_source_layers` attends over that layer's
  latent rows with its own `wkv_b`.
- Each query head is multiplied by `s * ln(position + 1) + b`, its own slope and bias.
- A sparse indexer on the layers listed `full` keeps the `index_topk` best tokens of each query;
  a layer listed `shared` keeps those of the nearest earlier `full` layer.
  Its query reads the layer norm of the normed input, its heads scaled by position as well.
- Rotation pairs adjacent lanes, at YaRN frequencies multiplied by the learned `exp(alpha)`.
- The first layer feeds forward densely, the others through a softmax router over the experts,
  the chosen weights renormalised, beside a shared expert.
- The logits are capped by `30 * tanh(logits / 30)`.

Usage:
  mistral_large4_vectors.py tiny OUT_DIR
      A tiny random model of the release's structure, stored as the release stores it: config.json,
      params.json, consolidated.safetensors with fp8 projections and tile scales, and
      reference.json with the logits over a prompt, the greedy next ids and the output of every
      layer.
  mistral_large4_vectors.py layers SNAPSHOT OUT_FILE LAYERS
      The output of the first LAYERS layers of the released checkpoint over a fixed prompt.
"""

import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

PROMPT = [1, 17, 42, 99, 5, 73, 8, 61, 30, 12, 44, 7]
STEPS = 4
# The tiny model's fp8 tile side and indexer epsilon: the release's.
TINY_BLOCK = 128
TINY_INDEXER_EPS = 1e-6


def rms(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def yarn_inv_freq(dim, base, rope):
    """The rotation frequency of each lane pair of a `dim` wide slice, stretched by YaRN."""
    pos_freqs = base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    extrapolation = 1.0 / pos_freqs
    interpolation = 1.0 / (rope["factor"] * pos_freqs)
    orig = rope["original_max_position_embeddings"]

    def correction_dim(rotations):
        return (dim * math.log(orig / (rotations * 2 * math.pi))) / (2 * math.log(base))

    low = max(math.floor(correction_dim(rope["beta_fast"])), 0)
    high = min(math.ceil(correction_dim(rope["beta_slow"])), dim // 2 - 1)
    ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
    return interpolation * ramp + extrapolation * (1 - ramp)


def rotate(x, positions, inv_freq):
    """Lane pair (2j, 2j + 1) of the last axis rotated by position times frequency j."""
    angles = positions[:, None].float() * inv_freq[None, :]
    shape = [x.shape[0]] + [1] * (x.dim() - 2) + [inv_freq.numel()]
    cos, sin = angles.cos().reshape(shape), angles.sin().reshape(shape)
    a, b = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = a * cos - b * sin
    out[..., 1::2] = b * cos + a * sin
    return out


def position_scale(s, b, positions):
    """`[tokens, heads]`: `s * ln(position + 1) + b`."""
    return s[None, :] * torch.log(positions.float() + 1.0)[:, None] + b[None, :]


def top_k_lower_first(scores, k):
    """The `k` best positions of `scores`, a tie going to the lower position, ascending."""
    order = sorted(range(len(scores)), key=lambda j: (-scores[j], j))
    return sorted(order[:k])


class Model:
    """The decoder over a getter of float32 weights by stored name."""

    def __init__(self, text, weight, indexer_eps):
        self.t = text
        self.w = weight
        self.indexer_eps = indexer_eps
        n = text["num_hidden_layers"]
        self.rotates = [r != 0 for r in text["no_rope_layers"]]
        self.full = [t == "full" for t in text["indexer_types"]]
        self.source = text["kv_source_layers"]
        rope = text["rope_parameters"]
        self.inv_freq = yarn_inv_freq(text["qk_rope_head_dim"], rope["rope_theta"], rope)
        self.inv_freq = self.inv_freq * torch.exp(weight("lerope.alpha"))
        self.n = n

    def layer(self, il, x, positions, rows, picks):
        t, w = self.t, self.w
        p = f"layers.{il}."
        heads, rope_dim = t["num_attention_heads"], t["qk_rope_head_dim"]
        kv_rank, v_dim = t["kv_lora_rank"], t["v_head_dim"]
        qk = t["qk_nope_head_dim"] + rope_dim
        rotates = self.rotates[il]
        nope = qk - (rope_dim if rotates else 0)
        seq = x.shape[0]
        h = rms(x, w(p + "attention_norm.weight"), t["rms_norm_eps"])

        # The tokens each row attends to.
        if self.full[il]:
            ip = p + "attention.indexer."
            ih, idim = t["index_n_heads"], t["index_head_dim"]
            qn = F.layer_norm(h, (h.shape[-1],), w(ip + "q_input_norm.weight"),
                              w(ip + "q_input_norm.bias"), self.indexer_eps)
            qi = (qn @ w(ip + "wq_b.weight").T).reshape(seq, ih, idim)
            qi = qi * position_scale(w(ip + "ssmax_scaling.s"), w(ip + "ssmax_scaling.b"),
                                     positions)[:, :, None]
            ki = F.layer_norm(h @ w(ip + "wk.weight").T, (idim,), w(ip + "k_norm.weight"),
                              w(ip + "k_norm.bias"), self.indexer_eps)
            if rotates:
                qi = torch.cat([rotate(qi[..., :rope_dim], positions, self.inv_freq),
                                qi[..., rope_dim:]], -1)
                ki = torch.cat([rotate(ki[..., :rope_dim], positions, self.inv_freq),
                                ki[..., rope_dim:]], -1)
            weights = (h @ w(ip + "weights_proj.weight").T) * ih ** -0.5
            keys = torch.cat([picks["keys"].get(il, ki[:0]), ki])
            picks["keys"][il] = keys
            rows_kept = []
            for r in range(seq):
                pos = int(positions[r])
                if pos + 1 <= t["index_topk"]:
                    rows_kept.append(list(range(pos + 1)))
                    continue
                dots = torch.einsum("hd,sd->hs", qi[r], keys[: pos + 1]) * idim ** -0.5
                score = (weights[r][:, None] * dots.clamp(min=0)).sum(0)
                rows_kept.append(top_k_lower_first(score.tolist(), t["index_topk"]))
            picks["rows"] = rows_kept
        kept = picks["rows"]

        # The query, rotated and scaled by position.
        q = (h @ w(p + "attention.wq.weight").T).reshape(seq, heads, qk)
        if rotates:
            q = torch.cat([q[..., :nope], rotate(q[..., nope:], positions, self.inv_freq)], -1)
        q = q * position_scale(w(p + "attention.ssmax_scaling.s"),
                               w(p + "attention.ssmax_scaling.b"), positions)[:, :, None]

        # The latent rows: this layer's, or the ones its source layer projected.
        src = self.source[il]
        if src == il:
            kv = h @ w(p + "attention.wkv_a_with_mqa.weight").T
            c = rms(kv[:, :kv_rank], w(p + "attention.kv_a_norm.weight"), t["rms_norm_eps"])
            kpe = kv[:, kv_rank:]
            if rotates:
                kpe = rotate(kpe, positions, self.inv_freq)
            new = torch.cat([c, kpe], -1)
            rows[il] = torch.cat([rows[il], new]) if il in rows and positions[0] > 0 else new
        latent = rows[src]
        c, kpe = latent[:, :kv_rank], latent[:, kv_rank:]

        kv_b = w(p + "attention.wkv_b.weight").reshape(heads, nope + v_dim, kv_rank)
        k_nope = torch.einsum("hdr,sr->shd", kv_b[:, :nope], c)
        value = torch.einsum("hdr,sr->shd", kv_b[:, nope:], c)
        key = torch.cat([k_nope, kpe[:, None, :].expand(-1, heads, -1)], -1)
        scores = torch.einsum("thd,shd->ths", q, key) / math.sqrt(qk)
        mask = torch.full((seq, latent.shape[0]), float("-inf"))
        for r in range(seq):
            pos = int(positions[r])
            visible = [j for j in kept[r] if j <= pos]
            mask[r, visible] = 0.0
        probs = torch.softmax(scores + mask[:, None, :], -1)
        out = torch.einsum("ths,shd->thd", probs, value).reshape(seq, heads * v_dim)
        x = x + out @ w(p + "attention.wo.weight").T

        h = rms(x, w(p + "ffn_norm.weight"), t["rms_norm_eps"])
        if t["mlp_layer_types"][il] == "dense":
            ffn = self.mlp(h, p + "feed_forward.")
        else:
            probs = torch.softmax(h @ w(p + "gate.weight").T, -1)
            top, ids = probs.topk(t["num_experts_per_tok"], -1)
            top = top / top.sum(-1, keepdim=True) * t["routed_scaling_factor"]
            ffn = self.mlp(h, p + "shared_experts.")
            for r in range(seq):
                for weight, e in zip(top[r], ids[r]):
                    ffn[r] += weight * self.mlp(h[r : r + 1], p + f"experts.{int(e)}.")[0]
        return x + ffn, kept

    def mlp(self, h, p):
        w = self.w
        return (F.silu(h @ w(p + "w1.weight").T) * (h @ w(p + "w3.weight").T)) @ w(p + "w2.weight").T

    def logits(self, x):
        x = rms(x, self.w("norm.weight"), self.t["rms_norm_eps"])
        cap = self.t["final_logit_softcapping"]
        return cap * torch.tanh((x @ self.w("output.weight").T) / cap)


def run(model, ids, first, state, layers=None):
    """The hidden state after every layer and the logits of the last row, `ids` standing at
    `first..`, `state` carrying the cache between calls."""
    positions = torch.arange(first, first + len(ids))
    if first == 0:
        state["rows"].clear()
        state["picks"].clear()
        state["picks"]["keys"] = {}
    rows = getattr(model.w, "rows", None)
    if rows is not None:
        x = rows("tok_embeddings.weight", ids)
    else:
        x = model.w("tok_embeddings.weight")[torch.tensor(ids)]
    per_layer = []
    for il in range(layers or model.n):
        x, kept = model.layer(il, x, positions, state["rows"], state["picks"])
        per_layer.append((x.clone(), [list(k) for k in kept]))
    return per_layer, x


# A tiny model of the release's structure: a dense first layer, a layer in four without rotation,
# indexers full and shared, the last layer reading the latent rows of a layer before it.
TINY = dict(
    hidden_size=64,
    num_hidden_layers=8,
    num_attention_heads=4,
    num_key_value_heads=4,
    qk_nope_head_dim=16,
    qk_rope_head_dim=16,
    v_head_dim=32,
    kv_lora_rank=32,
    intermediate_size=96,
    moe_intermediate_size=32,
    n_routed_experts=8,
    num_experts_per_tok=2,
    n_shared_experts=1,
    index_n_heads=4,
    index_head_dim=32,
    index_topk=4,
    vocab_size=256,
)


def tiny_text_config():
    n = TINY["num_hidden_layers"]
    rotates = [0 if (i + 1) % 4 == 0 else 1 for i in range(n)]
    source = list(range(n))
    source[7] = 3
    return dict(
        TINY,
        attention_bias=False,
        attention_dropout=0.0,
        bos_token_id=1,
        eos_token_id=2,
        final_logit_softcapping=30.0,
        first_k_dense_replace=1,
        head_dim=TINY["qk_rope_head_dim"],
        hidden_act="silu",
        indexer_types=["full", "full", "shared", "full", "shared", "full", "full", "shared"],
        kv_source_layers=source,
        layer_types=["indexed_attention"] * n,
        max_position_embeddings=1048576,
        mlp_layer_types=["dense"] + ["sparse"] * (n - 1),
        model_type="mistral_large4_text",
        n_group=1,
        no_rope_layer_interval=4,
        no_rope_layers=rotates,
        qk_head_dim=TINY["qk_nope_head_dim"] + TINY["qk_rope_head_dim"],
        rms_norm_eps=1e-5,
        rope_parameters=dict(attention_factor=1.0, beta_fast=32, beta_slow=1, factor=2048,
                             original_max_position_embeddings=512, rope_theta=10000.0,
                             rope_type="yarn"),
        routed_scaling_factor=1.0,
        tie_word_embeddings=False,
        topk_group=1,
    )


def tiny_config(text):
    return {
        "architectures": ["MistralLarge4ForConditionalGeneration"],
        "dtype": "bfloat16",
        "model_type": "mistral_large4",
        "quantization_config": {
            "activation_scheme": "dynamic",
            "modules_to_not_convert": ["lm_head", "kv_b_proj", "indexer.wk",
                                       "indexer.weights_proj", "kv_a_proj_with_mqa"],
            "quant_method": "fp8",
            "weight_block_size": [TINY_BLOCK, TINY_BLOCK],
        },
        "text_config": text,
        "tie_word_embeddings": False,
        "transformers_weights": "consolidated.safetensors.index.json",
    }


def tiny_params(text):
    n = text["num_hidden_layers"]
    return {
        "dim": text["hidden_size"], "n_layers": n, "head_dim": text["qk_head_dim"],
        "hidden_dim": text["intermediate_size"], "n_heads": text["num_attention_heads"],
        "n_kv_heads": text["num_key_value_heads"], "rope_theta": 10000.0, "norm_eps": 1e-5,
        "vocab_size": text["vocab_size"], "tied_embeddings": False,
        "nope": "rope,rope,rope,nope", "softmax_tanh_gating": 30.0, "q_lora_rank": None,
        "qk_rope_head_dim": text["qk_rope_head_dim"], "qk_nope_head_dim": text["qk_nope_head_dim"],
        "kv_lora_rank": text["kv_lora_rank"], "v_head_dim": text["v_head_dim"],
        "ssmax_scaling": True, "lerope": True,
        "dsa": {"topk": text["index_topk"], "n_heads": text["index_n_heads"],
                "head_dim": text["index_head_dim"], "rope_head_dim": text["qk_rope_head_dim"],
                "match_nope": True, "ssmax_scaling": True, "norm_eps": TINY_INDEXER_EPS,
                "sharing": ",".join(text["indexer_types"])},
        "quantization": {"qscheme_act": "BLOCK", "qformat_weight": "fp8_e4m3",
                         "qdynamic_act": True, "qscheme_weight": "BLOCK",
                         "use_ue8m0_for_qscales": True, "block_size_out": TINY_BLOCK,
                         "block_size_in": TINY_BLOCK, "quantize_kv_a": False},
        "yarn": {"original_max_position_embeddings": 512, "factor": 2048, "apply_scale": False,
                 "beta": 32, "alpha": 1},
        "kv_sharing": {"source_layers_str": ",".join(map(str, text["kv_source_layers"]))},
        "moe": {"first_k_dense_replace": 1, "num_experts": text["n_routed_experts"],
                "num_experts_per_tok": text["num_experts_per_tok"], "num_expert_groups": 1,
                "num_expert_groups_per_tok": 1, "routed_scale": 1.0,
                "expert_hidden_dim": text["moe_intermediate_size"], "num_shared_experts": 1},
    }


def fp8_tiles(w, block):
    """`w` as fp8 e4m3 bytes and a power-of-two f32 scale per `block` square tile, and the values
    they hold."""
    rows, cols = w.shape
    tiles = ((rows + block - 1) // block, (cols + block - 1) // block)
    amax = torch.zeros(tiles)
    for i in range(tiles[0]):
        for j in range(tiles[1]):
            amax[i, j] = w[i * block:(i + 1) * block, j * block:(j + 1) * block].abs().max()
    top = torch.finfo(torch.float8_e4m3fn).max
    scale = torch.exp2(torch.ceil(torch.log2(amax.clamp(min=torch.finfo(torch.float32).tiny) / top)))
    expand = scale.repeat_interleave(block, 0)[:rows].repeat_interleave(block, 1)[:, :cols]
    q = (w / expand).to(torch.float8_e4m3fn)
    return q.contiguous(), scale.contiguous(), q.to(torch.float32) * expand


def tiny_weights(text, seed=7):
    g = torch.Generator().manual_seed(seed)
    d = text["hidden_size"]
    heads, rope, nope = text["num_attention_heads"], text["qk_rope_head_dim"], text["qk_nope_head_dim"]
    kv_rank, v = text["kv_lora_rank"], text["v_head_dim"]
    ih, idim = text["index_n_heads"], text["index_head_dim"]
    stored, values = {}, {}

    def mat(rows, cols, amp=None):
        return torch.randn(rows, cols, generator=g) * (amp or cols ** -0.5)

    def vec(n, centre, amp):
        return centre + torch.randn(n, generator=g) * amp

    def put(name, t, fp8=False):
        if fp8:
            q, scale, held = fp8_tiles(t, TINY_BLOCK)
            stored[name] = q
            stored[name.removesuffix(".weight") + ".qscale_weight"] = scale
            values[name] = held
        else:
            stored[name] = t.to(torch.bfloat16).contiguous()
            values[name] = stored[name].to(torch.float32)

    put("tok_embeddings.weight", mat(text["vocab_size"], d, 1.0))
    put("norm.weight", vec(d, 1.0, 0.1))
    put("output.weight", mat(text["vocab_size"], d))
    put("lerope.alpha", vec(rope // 2, 0.0, 0.2))
    for il in range(text["num_hidden_layers"]):
        p = f"layers.{il}."
        rotates = text["no_rope_layers"][il] != 0
        lane_nope = nope + (0 if rotates else rope)
        lane_rope = rope if rotates else 0
        put(p + "attention_norm.weight", vec(d, 1.0, 0.1))
        put(p + "ffn_norm.weight", vec(d, 1.0, 0.1))
        put(p + "attention.wq.weight", mat(heads * (nope + rope), d), fp8=True)
        if text["kv_source_layers"][il] == il:
            put(p + "attention.wkv_a_with_mqa.weight", mat(kv_rank + lane_rope, d))
            put(p + "attention.kv_a_norm.weight", vec(kv_rank, 1.0, 0.1))
        put(p + "attention.wkv_b.weight", mat(heads * (lane_nope + v), kv_rank))
        put(p + "attention.wo.weight", mat(d, heads * v), fp8=True)
        put(p + "attention.ssmax_scaling.s", vec(heads, 0.0, 0.2))
        put(p + "attention.ssmax_scaling.b", vec(heads, 1.0, 0.2))
        if text["indexer_types"][il] == "full":
            ip = p + "attention.indexer."
            put(ip + "q_input_norm.weight", vec(d, 1.0, 0.1))
            put(ip + "q_input_norm.bias", vec(d, 0.0, 0.1))
            put(ip + "wq_b.weight", mat(ih * idim, d), fp8=True)
            put(ip + "wk.weight", mat(idim, d))
            put(ip + "k_norm.weight", vec(idim, 1.0, 0.1))
            put(ip + "k_norm.bias", vec(idim, 0.0, 0.1))
            put(ip + "weights_proj.weight", mat(ih, d))
            put(ip + "ssmax_scaling.s", vec(ih, 0.0, 0.2))
            put(ip + "ssmax_scaling.b", vec(ih, 1.0, 0.2))
        if text["mlp_layer_types"][il] == "dense":
            f = text["intermediate_size"]
            put(p + "feed_forward.w1.weight", mat(f, d), fp8=True)
            put(p + "feed_forward.w3.weight", mat(f, d), fp8=True)
            put(p + "feed_forward.w2.weight", mat(d, f), fp8=True)
        else:
            f = text["moe_intermediate_size"]
            put(p + "gate.weight", mat(text["n_routed_experts"], d, 1.0))
            for e in ["shared_experts."] + [f"experts.{e}." for e in range(text["n_routed_experts"])]:
                put(p + e + "w1.weight", mat(f, d), fp8=True)
                put(p + e + "w3.weight", mat(f, d), fp8=True)
                put(p + e + "w2.weight", mat(d, f), fp8=True)
    return stored, values


def tiny(out):
    text = tiny_text_config()
    stored, values = tiny_weights(text)
    out.mkdir(parents=True, exist_ok=True)
    save_file(stored, str(out / "consolidated.safetensors"), metadata={"format": "pt"})
    (out / "config.json").write_text(json.dumps(tiny_config(text), indent=2) + "\n")
    (out / "params.json").write_text(json.dumps(tiny_params(text), indent=2) + "\n")

    model = Model(text, lambda n: values[n], TINY_INDEXER_EPS)
    state = {"rows": {}, "picks": {}}
    with torch.no_grad():
        per_layer, x = run(model, PROMPT, 0, state)
        logits = model.logits(x[-1:])[0]
        steps, ids, margins = [], [], []
        pos = len(PROMPT)
        for _ in range(STEPS):
            top2 = logits.topk(2).values
            steps.append(logits.tolist())
            ids.append(int(logits.argmax()))
            margins.append(float(top2[0] - top2[1]))
            _, x = run(model, [ids[-1]], pos, state)
            logits = model.logits(x)[0]
            pos += 1
    layers = []
    for il, (hidden, kept) in enumerate(per_layer):
        entry = {"hidden": hidden.flatten().tolist()}
        if text["indexer_types"][il] == "full":
            entry["selected"] = kept
        layers.append(entry)
    reference = {
        "class": "MistralLarge4ForConditionalGeneration",
        "prompt": PROMPT,
        "logits": steps[0],
        "next_ids": ids,
        "step_logits": steps,
        "next_margins": margins,
        "layers": layers,
    }
    (out / "reference.json").write_text(json.dumps(reference) + "\n")
    print(f"next ids {ids}, margins {[round(m, 4) for m in margins]}")


class Snapshot:
    """The tensors of a released checkpoint, read one at a time and widened to float32."""

    def __init__(self, path, block):
        self.path = Path(path)
        self.block = block
        index = json.loads((self.path / "consolidated.safetensors.index.json").read_text())
        self.where = index["weight_map"]
        self.files = {}
        self.cache = {}

    def raw(self, name):
        f = self.where[name]
        if f not in self.files:
            self.files[f] = safe_open(str(self.path / f), framework="pt")
        return self.files[f].get_tensor(name)

    def rows(self, name, ids):
        """Rows `ids` of the stored table `name`, widened to float32."""
        return self.raw(name)[torch.tensor(ids)].float()

    def __call__(self, name):
        if name in self.cache:
            return self.cache[name]
        t = self.raw(name)
        if t.dtype == torch.float8_e4m3fn:
            scale = self.raw(name.removesuffix(".weight") + ".qscale_weight").float()
            rows, cols = t.shape
            b = self.block
            expand = scale.repeat_interleave(b, 0)[:rows].repeat_interleave(b, 1)[:, :cols]
            t = t.float() * expand
        else:
            t = t.float()
        if ".experts." not in name:
            self.cache[name] = t
        return t


def released_layers(snapshot, out, layers):
    config = json.loads((Path(snapshot) / "config.json").read_text())
    params = json.loads((Path(snapshot) / "params.json").read_text())
    text = config["text_config"]
    rows, cols = config["quantization_config"]["weight_block_size"]
    assert rows == cols, "square tiles"
    model = Model(text, Snapshot(snapshot, rows), params["dsa"]["norm_eps"])
    state = {"rows": {}, "picks": {}}
    with torch.no_grad():
        per_layer, _ = run(model, PROMPT, 0, state, layers)
    result = {
        "prompt": PROMPT,
        "layers": [{"hidden": h.flatten().tolist()} for h, _ in per_layer],
    }
    Path(out).write_text(json.dumps(result) + "\n")
    print(f"{layers} layers over {len(PROMPT)} tokens written to {out}")


def main():
    torch.set_num_threads(max(1, torch.get_num_threads()))
    if len(sys.argv) == 3 and sys.argv[1] == "tiny":
        tiny(Path(sys.argv[2]))
    elif len(sys.argv) == 5 and sys.argv[1] == "layers":
        released_layers(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
