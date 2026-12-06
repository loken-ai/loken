#!/usr/bin/env python3
"""The reference dumps of the Wan 2.1 1.3B text-to-video DiT, for `wan_dit_ref_diff`.

  wan_reference.py TREE

The inputs are drawn from a standard normal distribution with a fixed seed:

  in_lat_16x5x32x32.f32   the latent, 16 channels x 5 frames x 32 x 32, channel-major
  in_ctx_11x4096.f32      the text context, 11 tokens x 4096

The reference is `WanTransformer3DModel` of diffusers, built with the 1.3B configuration and
loaded from the original checkpoint `Wan-AI/Wan2.1-T2V-1.3B` of the Hugging Face cache. It runs
in float32 on the CPU. The context is padded with zero rows to the 512 tokens of the model's
text length, as the original pipeline pads it. It writes:

  ref_out_t500.f32        the velocity at timestep 500, in the layout of the latent

The test writes loken's output for the same inputs as `rust_out_t500.f32` in its test
directory. Every file is little-endian float32, written under `tests/references/wan/` of TREE,
which git ignores.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from diffusers import WanTransformer3DModel
from diffusers.loaders.single_file_utils import convert_wan_transformer_to_diffusers
from huggingface_hub import try_to_load_from_cache
from safetensors.torch import load_file

REPO = "Wan-AI/Wan2.1-T2V-1.3B"
SEED = 20261206
CHANNELS, FRAMES, HEIGHT, WIDTH = 16, 5, 32, 32
TEXT_TOKENS, TEXT_DIM = 11, 4096
TIMESTEP = 500.0

# The configuration of the 1.3B checkpoint, from its `config.json`.
CONFIG = dict(
    patch_size=(1, 2, 2),
    num_attention_heads=12,
    attention_head_dim=128,
    in_channels=16,
    out_channels=16,
    text_dim=4096,
    freq_dim=256,
    ffn_dim=8960,
    num_layers=30,
    cross_attn_norm=True,
    qk_norm="rms_norm_across_heads",
    eps=1e-6,
)
TEXT_LEN = 512


def write(path, tensor):
    path.write_bytes(tensor.detach().to(torch.float32).contiguous().numpy().astype("<f4").tobytes())
    print(f"wrote {path} {tuple(tensor.shape)}")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1]) / "tests" / "references" / "wan"
    out.mkdir(parents=True, exist_ok=True)

    gen = torch.Generator().manual_seed(SEED)
    lat = torch.randn((CHANNELS, FRAMES, HEIGHT, WIDTH), generator=gen)
    ctx = torch.randn((TEXT_TOKENS, TEXT_DIM), generator=gen)
    write(out / f"in_lat_{CHANNELS}x{FRAMES}x{HEIGHT}x{WIDTH}.f32", lat)
    write(out / f"in_ctx_{TEXT_TOKENS}x{TEXT_DIM}.f32", ctx)

    ckpt = try_to_load_from_cache(REPO, "diffusion_pytorch_model.safetensors")
    if not isinstance(ckpt, str):
        sys.exit(f"{REPO} is not in the Hugging Face cache: pull it with loken")
    model = WanTransformer3DModel(**CONFIG)
    state = convert_wan_transformer_to_diffusers(load_file(ckpt))
    model.load_state_dict(state, strict=True)
    del state
    model.eval()

    padded = torch.zeros((TEXT_LEN, TEXT_DIM))
    padded[:TEXT_TOKENS] = ctx
    with torch.no_grad():
        vel = model(
            hidden_states=lat[None],
            timestep=torch.tensor([TIMESTEP]),
            encoder_hidden_states=padded[None],
            return_dict=False,
        )[0][0]
    print(f"reference out: mean={vel.mean().item():.5f} std={vel.std(unbiased=False).item():.5f}")
    write(out / f"ref_out_t{int(TIMESTEP)}.f32", vel)


if __name__ == "__main__":
    main()
