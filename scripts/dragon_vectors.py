#!/usr/bin/env python3
"""Reference logits of the Dragon model, from the modeling code its checkpoint ships.

The code is read from a directory holding `configuration_dragon.py` and `modeling_dragon.py`.
It is run on the CPU with 3 replacements, each giving the result the code gives on a card:

- the gated delta rule runs as the recurrence the card kernels compute, in float32;
- an attention softcap of 0 turns the cap off, as the card attention reads it;
- the decay rates are drawn on the CPU.

`tiny CODE_DIR OUT_DIR`: a small model of every layer kind with random weights, saved as float32
safetensors with its `config.json`, and `reference.json` with the logits of the last position of
a fixed prompt, the greedy ids of the next tokens with the logits each was chosen from and the
gap between their two top values. The layout is the one `hf_vectors.py` writes.

`real CODE_DIR CHECKPOINT_DIR OUT_FILE PROMPT_IDS STEPS`: the checkpoint in the dtype it is
stored in, its greedy ids after the prompt and, at each step, the ids and log-probabilities of
the 20 most likely tokens.
"""

import importlib
import json
import math
import shutil
import sys
from pathlib import Path

import torch

PROMPT = [1, 17, 42, 99, 5, 73]
STEPS = 4
TOP = 20


def load_code(code_dir, work):
    """The reference's modules, imported as one package copied under `work`."""
    pkg = Path(work) / "dragon_reference"
    pkg.mkdir(parents=True, exist_ok=True)
    for f in ("configuration_dragon.py", "modeling_dragon.py"):
        shutil.copy(Path(code_dir) / f, pkg / f)
    (pkg / "__init__.py").write_text("")
    sys.path.insert(0, str(work))
    torch.cuda.current_device = lambda: "cpu"
    md = importlib.import_module("dragon_reference.modeling_dragon")
    cd = importlib.import_module("dragon_reference.configuration_dragon")
    md.chunk_gated_delta_rule = gated_delta_rule
    md.fused_recurrent_gated_delta_rule = gated_delta_rule
    eager = md.eager_attention_forward

    def capped(module, q, k, v, causal=True, window_size=None, softcap=None, softmax_scale=None, **kw):
        if softcap is not None and softcap <= 0:
            softcap = None
        return eager(module, q, k, v, causal=causal, window_size=window_size, softcap=softcap,
                     softmax_scale=softmax_scale, **kw)

    md.eager_attention_forward = capped
    return md, cd


def gated_delta_rule(q, k, v, g, beta, scale=None, initial_state=None, output_final_state=False,
                     use_qk_l2norm_in_kernel=False, **_):
    """The recurrence of the card kernels: `q`, `k` `[B, T, H, K]`, `v` `[B, T, H, V]`, the log
    decay `g` and the step `beta` `[B, T, H]`, computed in float32. The output takes the dtype of
    `q`, the state stays float32 `[B, H, K, V]`."""
    b, t, h, kd = q.shape
    q32, k32, v32 = q.float(), k.float(), v.float()
    if use_qk_l2norm_in_kernel:
        q32 = q32 / torch.sqrt((q32 * q32).sum(-1, keepdim=True) + 1e-6)
        k32 = k32 / torch.sqrt((k32 * k32).sum(-1, keepdim=True) + 1e-6)
    q32 = q32 * (kd ** -0.5 if scale is None else scale)
    state = (torch.zeros(b, h, kd, v.shape[-1]) if initial_state is None
             else initial_state.float().clone())
    out = torch.empty(b, t, h, v.shape[-1])
    for i in range(t):
        state = state * g[:, i].float().exp()[..., None, None]
        read = (state * k32[:, i, :, :, None]).sum(-2)
        delta = (v32[:, i] - read) * beta[:, i].float()[..., None]
        state = state + k32[:, i, :, :, None] * delta[:, :, None, :]
        out[:, i] = (state * q32[:, i, :, :, None]).sum(-2)
    return out.to(q.dtype), (state if output_final_state else None)


# Every layer kind: local, reusing the previous layer's keys and values, differential.
TINY = dict(
    vocab_size=128,
    hidden_size=64,
    intermediate_size=128,
    expand_factor=2,
    layers_config="lrdlr",
    num_attention_heads=4,
    num_key_value_heads=2,
    use_uscaling=False,
    old_lns=True,
    # Windows shorter than the prompt and its steps, so that both are crossed.
    sliding_window_size=3,
    slw_wsize=8,
    softcap_global_attn=5.0,
    softcap_local_attn=0.0,
    max_position_embeddings=64,
    bos_token_id=0,
    eos_token_id=0,
    pad_token_id=0,
)


def randomise(model, seed):
    """Weights large enough that the logits spread: projections and convolutions scaled by
    their fan-in, norm scales perturbed around 1. The decay rates keep their init."""
    g = torch.Generator().manual_seed(seed)

    def normal(t, std):
        return torch.randn(t.shape, generator=g, dtype=t.dtype) * std

    with torch.no_grad():
        for path, module in model.named_modules():
            kind = type(module).__name__
            for name, p in module.named_parameters(recurse=False):
                if isinstance(module, torch.nn.Conv1d) and name == "weight":
                    p.copy_(normal(p, 1.0 / math.sqrt(p.shape[-1])))
                elif isinstance(module, (torch.nn.Linear, torch.nn.Embedding)) and name == "weight":
                    p.copy_(normal(p, 1.0 / math.sqrt(p.shape[-1])))
                elif "Norm" in kind and name == "weight":
                    p.add_(normal(p, 0.1))
                elif name == "softmax_scaler":
                    p.add_(normal(p, 0.1))


def margin(logits):
    top = torch.topk(logits, 2).values
    return float(top[0] - top[1])


def tiny(code_dir, out):
    out = Path(out)
    work = out.parent / (out.name + ".work")
    md, cd = load_code(code_dir, work)
    best = None
    for attempt in range(64):
        seed = 20251 + 7919 * attempt
        torch.manual_seed(seed)
        config = cd.DragonConfig(**TINY)
        model = md.DragonForCausalLM(config).to(torch.float32).eval()
        randomise(model, seed)
        ids = list(PROMPT)
        steps, nexts, margins = [], [], []
        with torch.no_grad():
            for _ in range(STEPS):
                logits = model(torch.tensor([ids]), use_cache=False).logits[0, -1].float()
                steps.append(logits)
                nexts.append(int(torch.argmax(logits)))
                margins.append(margin(logits))
                ids.append(nexts[-1])
        if best is None or min(margins) > min(best[3]):
            best = (model, steps, nexts, margins)
        if min(margins) >= 0.05:
            break
    model, steps, nexts, margins = best
    saved = work / "saved"
    model.save_pretrained(saved, safe_serialization=True)
    out.mkdir(parents=True, exist_ok=True)
    for f in ("config.json", "model.safetensors"):
        shutil.copy(saved / f, out / f)
    reference = {
        "class": "DragonForCausalLM",
        "prompt": PROMPT,
        "logits": [float(x) for x in steps[0]],
        "next_ids": nexts,
        "step_logits": [[float(x) for x in s] for s in steps],
        "next_margins": margins,
    }
    (out / "reference.json").write_text(json.dumps(reference, indent=1) + "\n")
    shutil.rmtree(work)
    print(f"dragon: next {nexts}, margins {[round(m, 3) for m in margins]}")


def real(code_dir, checkpoint, out_file, prompt, steps):
    out_file = Path(out_file)
    work = out_file.parent / (out_file.name + ".work")
    md, cd = load_code(code_dir, work)
    config = cd.DragonConfig.from_pretrained(checkpoint)
    model = md.DragonForCausalLM.from_pretrained(checkpoint, config=config, dtype="auto").eval()
    ids = list(prompt)
    rows = []
    with torch.no_grad():
        for _ in range(steps):
            logits = model(torch.tensor([ids]), use_cache=False).logits[0, -1].float()
            logprobs = torch.log_softmax(logits, -1)
            top = torch.topk(logprobs, TOP)
            rows.append({
                "ids": [int(i) for i in top.indices],
                "logprobs": [float(x) for x in top.values],
            })
            ids.append(int(top.indices[0]))
    dump = {
        "dtype": str(next(model.parameters()).dtype).removeprefix("torch."),
        "prompt": list(prompt),
        "next_ids": ids[len(prompt):],
        "steps": rows,
    }
    out_file.write_text(json.dumps(dump, indent=1) + "\n")
    shutil.rmtree(work)
    print(f"dragon: greedy {dump['next_ids']}")


def main():
    if len(sys.argv) >= 4 and sys.argv[1] == "tiny":
        tiny(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 7 and sys.argv[1] == "real":
        prompt = [int(x) for x in sys.argv[5].split(",")]
        real(sys.argv[2], sys.argv[3], sys.argv[4], prompt, int(sys.argv[6]))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
