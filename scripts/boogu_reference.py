#!/usr/bin/env python3
"""The reference dumps of the Boogu-Image DiT, for `boogu_dit_ref_diff` and `boogu_dit_stage_diff`.

  boogu_reference.py TREE COMFYUI

The inputs are drawn from a standard normal distribution with a fixed seed:

  in_latent_16x16x16.f32      the latent, 16 channels x 16 x 16, channel-major
  in_context_32x4096.f32      the text context, 32 tokens x 4096

The reference is `BooguTransformer2DModel` of ComfyUI, the implementation loken's port follows,
imported from the ComfyUI checkout COMFYUI. It loads
`boogu/diffusion_models/boogu_image_turbo_fp8_scaled.safetensors` under the Hugging Face models
directory of `config.test.toml` in TREE, and runs on the CPU. ComfyUI's model takes the noise
level and embeds 1 minus it, and returns the negated prediction. The script passes 1 minus each
timestep of the tests and negates the result, so the dump is the prediction that loken's
`forward` returns for that timestep:

  ref_out_sigma0p001.f32      the prediction at timestep 0.001, in the layout of the latent
  ref_out_sigma0p5.f32        the prediction at timestep 0.5

The tests write loken's outputs for the same inputs as `rust_out_sigma*.f32` in their test
directories. Every file is little-endian float32, written under `tests/references/boogu/` of
TREE, which git ignores.
"""

import sys
import tomllib
from pathlib import Path

import torch

SEED = 20261206
CHANNELS, HEIGHT, WIDTH = 16, 16, 16
TEXT_TOKENS, TEXT_DIM = 32, 4096
TIMESTEPS = (0.001, 0.5)
CHECKPOINT = "boogu/diffusion_models/boogu_image_turbo_fp8_scaled.safetensors"


def write(path, tensor):
    path.write_bytes(tensor.detach().to(torch.float32).contiguous().numpy().astype("<f4").tobytes())
    print(f"wrote {path} {tuple(tensor.shape)}")


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    tree, comfyui = Path(sys.argv[1]), Path(sys.argv[2])
    out = tree / "tests" / "references" / "boogu"
    out.mkdir(parents=True, exist_ok=True)

    gen = torch.Generator().manual_seed(SEED)
    lat = torch.randn((CHANNELS, HEIGHT, WIDTH), generator=gen)
    ctx = torch.randn((TEXT_TOKENS, TEXT_DIM), generator=gen)
    write(out / f"in_latent_{CHANNELS}x{HEIGHT}x{WIDTH}.f32", lat)
    write(out / f"in_context_{TEXT_TOKENS}x{TEXT_DIM}.f32", ctx)

    config = tomllib.loads((tree / "config.test.toml").read_text())
    ckpt = Path(config["huggingface_models_dir"]) / CHECKPOINT
    if not ckpt.is_file():
        sys.exit(f"{ckpt} is missing: pull the Boogu image model with loken")

    sys.path.insert(0, str(comfyui))
    import comfy.cli_args

    comfy.cli_args.args.cpu = True
    import comfy.sd

    patcher = comfy.sd.load_diffusion_model(str(ckpt))
    model = patcher.model
    dit = model.diffusion_model.eval()
    dtype = model.get_dtype()
    print(f"ComfyUI model {type(dit).__name__}, compute dtype {dtype}")

    x = lat[None].to(dtype)
    context = ctx[None].to(dtype)
    for t in TIMESTEPS:
        with torch.no_grad():
            pred = -dit(x, torch.tensor([1.0 - t], dtype=dtype), context, TEXT_TOKENS)[0]
        pred = pred.float()
        mean, std = pred.mean().item(), pred.std(unbiased=False).item()
        tag = f"{t}".replace(".", "p")
        print(f"timestep {t}: mean={mean:.5f} std={std:.5f}")
        write(out / f"ref_out_sigma{tag}.f32", pred)


if __name__ == "__main__":
    main()
