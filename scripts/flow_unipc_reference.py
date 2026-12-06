#!/usr/bin/env python3
"""The reference trajectory of the flow-matching UniPC sampler, for `inference/sample/flow_unipc.rs`.

The sampler is the `UniPCMultistepScheduler` of diffusers, set as the Wan pipelines ship it:
flow prediction, flow sigmas with a shift of 5, order 2, predict-x0, bh2, a final sigma of 0.
The sigmas are those of Wan's `FlowUniPCMultistepScheduler`, passed as custom sigmas:
`linspace(1 - 1/T, 0, STEPS + 1)` without its last value, then shifted by the scheduler.
It denoises a synthetic latent of N values over STEPS steps.
The velocity at step k is `(0.3 + 0.05 k) x + w_k`, with x the current sample.
The latent and every `w_k` are drawn from a seeded generator.

Files written to TREE/tests/references/flow_unipc/, each little-endian f32 with no header:

| file | content |
|---|---|
| `unipc_sigmas.f32` | the STEPS + 1 sigmas of the schedule, the last one 0 |
| `unipc_x0_init.f32` | the initial latent, N values |
| `unipc_w{k}.f32` | the offset of the velocity at step k, N values |
| `unipc_steps_ref.f32` | the sample after each step, STEPS x N values |

Usage: flow_unipc_reference.py TREE
"""

import sys
from pathlib import Path

import numpy as np
import torch
from diffusers import UniPCMultistepScheduler

STEPS = 10
N = 256
SHIFT = 5.0
TRAIN_STEPS = 1000
SEED = 20251206


def write(path, tensor):
    path.write_bytes(tensor.detach().to(torch.float32).contiguous().numpy().astype("<f4").tobytes())


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1]) / "tests" / "references" / "flow_unipc"
    out.mkdir(parents=True, exist_ok=True)
    sched = UniPCMultistepScheduler(
        num_train_timesteps=TRAIN_STEPS,
        prediction_type="flow_prediction",
        use_flow_sigmas=True,
        flow_shift=SHIFT,
        solver_order=2,
        predict_x0=True,
        solver_type="bh2",
        lower_order_final=True,
        final_sigmas_type="zero",
    )
    unshifted = np.linspace(1.0 - 1.0 / TRAIN_STEPS, 0.0, STEPS + 1)[:-1]
    sched.set_timesteps(sigmas=unshifted)
    assert len(sched.sigmas) == STEPS + 1
    write(out / "unipc_sigmas.f32", sched.sigmas)

    gen = torch.Generator().manual_seed(SEED)
    x = torch.randn(N, generator=gen, dtype=torch.float32)
    write(out / "unipc_x0_init.f32", x)
    ws = [torch.randn(N, generator=gen, dtype=torch.float32) * 0.5 for _ in range(STEPS)]
    for k, w in enumerate(ws):
        write(out / f"unipc_w{k}.f32", w)

    steps = []
    for k, t in enumerate(sched.timesteps):
        a = np.float32(0.3) + np.float32(0.05) * np.float32(k)
        v = float(a) * x + ws[k]
        # The scheduler takes a batched latent, `[batch, channels, ...]`.
        x = sched.step(v.view(1, 1, N), t, x.view(1, 1, N)).prev_sample.view(N)
        steps.append(x.clone())
    write(out / "unipc_steps_ref.f32", torch.cat(steps))
    print(f"flow_unipc: {STEPS} steps of {N} values, sigmas {np.round(sched.sigmas.numpy(), 4)}")


if __name__ == "__main__":
    main()
