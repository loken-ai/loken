#!/usr/bin/env python3
"""A tiny GLM MoE DSA checkpoint with its next-token layer, and what that layer guesses.

The model is the latent attention mixture of `hf_vectors.py`, weights drawn as that script draws
them, saved with `save_pretrained`. One more decoder layer is stored after the last one with the
tensors of a next-token layer: `eh_proj`, `enorm`, `hnorm` and `shared_head.norm`.

The reference library runs the model and has no next-token layer, so the guesses are computed
here from the library's own decoder layer, as the serving engines define them:

- the layer reads the pairs `(token at p + 1, hidden state at p)` at positions `p`, the hidden
  state being the model's output after its final norm;
- its input is `eh_proj(cat(enorm(embedding), hnorm(hidden)))`;
- its output goes through `shared_head.norm` and the model's head;
- a guess after the first reads that normed output as its hidden state.

`reference.json` holds what `hf_vectors.py` records for a model, and `guesses`: one guess per
greedy step after the first, each with its logits, its id and the gap between its two top
logits. The first seed whose every router
and indexer choice, the next-token layer's included, clears the tie gap is kept.

Usage: glm_mtp_vectors.py OUT_DIR
"""

import copy
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import torch
import transformers as tf
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).parent))
import hf_vectors as hv  # noqa: E402

NAME = "glm_moe_dsa_mtp"
M = tf.models.glm_moe_dsa.modeling_glm_moe_dsa

torch.set_grad_enabled(False)


def smallest_topk_gap(run):
    """`run()` and the smallest gap of its `Tensor.topk` calls between the last value kept and
    the first dropped, as `hf_vectors.topk_gap` measures it."""
    gaps = []
    original = torch.Tensor.topk

    def patched(self, k, *args, **kw):
        if self.shape[-1] > k:
            top = original(self, k + 1, dim=-1).values
            kept, dropped = top[..., k - 1], top[..., k]
            ok = (kept > -1e30) & (dropped > -1e30)
            if ok.any():
                gaps.append(float((kept - dropped)[ok].min()))
        return original(self, k, *args, **kw)

    torch.Tensor.topk = patched
    try:
        out = run()
    finally:
        torch.Tensor.topk = original
    return out, (min(gaps) if gaps else math.inf)


def attempt(seed):
    torch.manual_seed(seed)
    config = tf.GlmMoeDsaConfig(**hv.GLM)
    config._attn_implementation = "eager"
    model = tf.GlmMoeDsaForCausalLM(config).float().eval()
    hv.randomise(model, seed)
    n_layers = config.num_hidden_layers

    # The next-token layer: a decoder layer of its own index, which runs its own indexer.
    head_config = copy.deepcopy(config)
    head_config.num_hidden_layers = n_layers + 1
    head_config.indexer_types = list(config.indexer_types) + ["full"]
    head_config.mlp_layer_types = list(config.mlp_layer_types) + ["sparse"]
    head = torch.nn.Module()
    head.layer = M.GlmMoeDsaDecoderLayer(head_config, n_layers)
    dim = config.hidden_size
    for n in ("enorm", "hnorm", "shared"):
        setattr(head, n, M.GlmMoeDsaRMSNorm(dim, config.rms_norm_eps))
    head.eh_proj = torch.nn.Linear(2 * dim, dim, bias=False)
    head = head.float().eval()
    hv.randomise(head, seed + 1)

    prompt = list(hv.LONG_PROMPT)
    rope = M.GlmMoeDsaRotaryEmbedding(head_config)
    embed = model.model.embed_tokens.weight
    low = torch.finfo(torch.float32).min

    def head_rows(tokens, rows):
        """The layer's output over the pairs `(tokens[p], rows[p])` at positions `p`."""
        n = len(tokens)
        x = head.eh_proj(torch.cat([head.enorm(embed[torch.tensor(tokens)]), head.hnorm(rows)], dim=-1))
        x = x.unsqueeze(0)
        positions = torch.arange(n).unsqueeze(0)
        mask = torch.full((n, n), low).triu(1).view(1, 1, n, n)
        out, _ = head.layer(x, attention_mask=mask, position_ids=positions, position_embeddings=rope(x, positions))
        return out[0]

    def everything():
        ids = list(prompt)
        steps, nexts, margins = [], [], []
        for _ in range(hv.STEPS):
            logits = model(torch.tensor([ids])).logits[0, -1].float()
            steps.append(logits)
            nexts.append(int(torch.argmax(logits)))
            margins.append(hv.margin(logits))
            ids.append(nexts[-1])
        hidden = model.model(input_ids=torch.tensor([prompt])).last_hidden_state[0]
        tokens = prompt[1:] + [nexts[0]]
        rows = hidden
        guesses = []
        for _ in range(len(nexts) - 1):
            out = head_rows(tokens, rows)
            normed = head.shared(out[-1])
            logits = model.lm_head(normed)
            g = int(logits.argmax())
            guesses.append({"id": g, "gap": hv.margin(logits), "logits": [float(x) for x in logits]})
            tokens = tokens + [g]
            rows = torch.cat([rows, normed.unsqueeze(0)], dim=0)
        return steps, nexts, margins, guesses

    (steps, nexts, margins, guesses), gap = smallest_topk_gap(everything)
    return model, head, (steps, nexts, margins, guesses), gap


def main():
    out = Path(sys.argv[1]) / NAME
    best = None
    limit = hv.ROUTE_GAP_OF.get("glm_moe_dsa", hv.ROUTE_GAP)
    for a in range(hv.ATTEMPTS * 10):
        got = attempt(hv.seed_of(NAME) + 7919 * a)
        if best is None or got[3] > best[3]:
            best = got
        if got[3] >= limit:
            break
    model, head, (steps, nexts, margins, guesses), gap = best
    n_layers = model.config.num_hidden_layers

    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        model.save_pretrained(tmp, safe_serialization=True)
        for f in ("config.json", "model.safetensors"):
            shutil.copy(Path(tmp) / f, out / f)
    weights = load_file(str(out / "model.safetensors"))
    prefix = f"model.layers.{n_layers}."
    inter = model.config.moe_intermediate_size
    for key, t in head.layer.state_dict().items():
        if key == "mlp.experts.gate_up_proj":
            for e in range(t.shape[0]):
                gate, up = t[e].split(inter, dim=0)
                weights[f"{prefix}mlp.experts.{e}.gate_proj.weight"] = gate.contiguous()
                weights[f"{prefix}mlp.experts.{e}.up_proj.weight"] = up.contiguous()
        elif key == "mlp.experts.down_proj":
            for e in range(t.shape[0]):
                weights[f"{prefix}mlp.experts.{e}.down_proj.weight"] = t[e].contiguous()
        else:
            weights[prefix + key] = t.contiguous()
    weights[prefix + "eh_proj.weight"] = head.eh_proj.weight.detach().clone()
    weights[prefix + "enorm.weight"] = head.enorm.weight.detach().clone()
    weights[prefix + "hnorm.weight"] = head.hnorm.weight.detach().clone()
    weights[prefix + "shared_head.norm.weight"] = head.shared.weight.detach().clone()
    save_file(weights, str(out / "model.safetensors"), metadata={"format": "pt"})
    config = json.loads((out / "config.json").read_text())
    config["num_nextn_predict_layers"] = 1
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    reference = {
        "class": "GlmMoeDsaForCausalLM",
        "prompt": list(hv.LONG_PROMPT),
        "logits": [float(x) for x in steps[0]],
        "next_ids": nexts,
        "step_logits": [[float(x) for x in step] for step in steps],
        "next_margins": margins,
        "route_gap": gap,
        "guesses": guesses,
    }
    (out / "reference.json").write_text(json.dumps(reference, indent=1) + "\n")
    size = sum(f.stat().st_size for f in out.iterdir())
    print(f"{NAME}: {size} bytes, next {nexts}, guesses {[g['id'] for g in guesses]}, gaps {[round(g['gap'], 3) for g in guesses]}, route gap {gap:.4f}")


if __name__ == "__main__":
    main()
