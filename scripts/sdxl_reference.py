#!/usr/bin/env python3
"""The reference dumps of the SDXL autoencoder, for
`round_trips_a_real_image_through_a_real_checkpoint`.

  sdxl_reference.py TREE

The input image is a landscape drawn from seeded noise: a sky gradient with clouds and a sun,
a mountain ridge, textured ground, a lake, trees and a house with sharp edges. Its width
differs from its height, so a swapped axis changes the latent's shape.

The reference is `AutoencoderKL` of diffusers, built with the SDXL configuration and loaded from
the first SDXL checkpoint, in name order, under the Hugging Face models directory of
`config.test.toml` in TREE. It runs in float32 on the CPU, encodes the mean of the latent
distribution and decodes it. The script prints the Pearson correlation of the reconstruction
with the input, the measure the test bounds.

It writes under `tests/references/sdxl/` of TREE, which git ignores:

  vae_input.png               the input image
  vae_recon_reference.png     the reference reconstruction
"""

import sys
import tomllib
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL
from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint
from PIL import Image
from safetensors import safe_open

SEED = 20261206
WIDTH, HEIGHT = 512, 384
VAE_PREFIX = "first_stage_model."
SDXL_KEY = "conditioner.embedders.1."

# The autoencoder configuration of SDXL.
CONFIG = dict(
    in_channels=3,
    out_channels=3,
    down_block_types=["DownEncoderBlock2D"] * 4,
    up_block_types=["UpDecoderBlock2D"] * 4,
    block_out_channels=[128, 256, 512, 512],
    layers_per_block=2,
    latent_channels=4,
    norm_num_groups=32,
    sample_size=1024,
    scaling_factor=0.13025,
)


def smooth_noise(rng, width, height, cells):
    """Noise in [0, 1] with features of about `width / cells` pixels."""
    grid = rng.random((max(2, cells * height // width), cells)).astype(np.float32)
    img = Image.fromarray(grid, mode="F").resize((width, height), Image.BICUBIC)
    return np.asarray(img)


def fractal(rng, width, height, octaves):
    total, weight = np.zeros((height, width), np.float32), 0.0
    for o in range(octaves):
        amp = 0.5**o
        total += amp * smooth_noise(rng, width, height, 4 * 2**o)
        weight += amp
    return total / weight


def landscape(seed, width, height):
    """An RGB uint8 landscape, the same for a given seed and size."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    yn, xn = y / height, x / width
    img = np.zeros((height, width, 3), np.float32)

    horizon = 0.55
    sky_top, sky_low = np.array([0.20, 0.40, 0.78]), np.array([0.86, 0.88, 0.94])
    t = np.clip(yn / horizon, 0, 1)[..., None]
    img[:] = sky_top * (1 - t) + sky_low * t
    clouds = np.clip((fractal(rng, width, height, 5) - 0.5) * 3.0, 0, 1)[..., None]
    img = img * (1 - 0.8 * clouds) + 0.97 * 0.8 * clouds
    d2 = ((xn - 0.78) * width / height) ** 2 + (yn - 0.18) ** 2
    img += np.array([1.0, 0.85, 0.55]) * (0.6 * np.exp(-d2 / 0.004))[..., None]
    img[d2 < 0.0025] = [1.0, 0.97, 0.88]

    ridge_noise = fractal(rng, width, 8, 6)[4]
    ridge = horizon - 0.08 - 0.22 * ridge_noise
    rock = fractal(rng, width, height, 6)[..., None]
    mountain = (yn > ridge[None, :])[..., None]
    img = np.where(mountain, np.array([0.33, 0.36, 0.45]) * (0.6 + 0.8 * rock), img)

    grass = fractal(rng, width, height, 7)[..., None]
    ground = (yn > horizon)[..., None]
    img = np.where(ground, np.array([0.28, 0.45, 0.18]) * (0.5 + grass), img)

    lake = ((xn - 0.3) / 0.22) ** 2 + ((yn - 0.75) / 0.08) ** 2 < 1
    ripples = 0.06 * np.sin(y * 1.3 + 4 * smooth_noise(rng, width, height, 16))
    img[lake] = (np.array([0.30, 0.48, 0.70]) + ripples[lake][:, None]).clip(0, 1)

    for cx in rng.uniform(0.55, 0.95, 6):
        base, top, half = 0.62 + 0.1 * rng.random(), 0.42 + 0.06 * rng.random(), 0.04
        cone = (yn > top) & (yn < base) & (np.abs(xn - cx) < half * (yn - top) / (base - top))
        img[cone] = np.array([0.08, 0.24, 0.10]) * (0.7 + 0.6 * grass[cone])
        trunk = (yn >= base) & (yn < base + 0.04) & (np.abs(xn - cx) < 0.006)
        img[trunk] = [0.30, 0.20, 0.10]

    wall = (xn > 0.08) & (xn < 0.24) & (yn > 0.50) & (yn < 0.64)
    img[wall] = [0.85, 0.80, 0.70]
    roof = (yn > 0.42) & (yn <= 0.50) & (np.abs(xn - 0.16) < 0.09 * (yn - 0.42) / 0.08)
    img[roof] = [0.62, 0.15, 0.10]
    window = (xn > 0.12) & (xn < 0.15) & (yn > 0.53) & (yn < 0.57)
    img[window] = [0.15, 0.20, 0.30]

    img += rng.normal(0, 2 / 255, img.shape)
    return (img.clip(0, 1) * 255 + 0.5).astype(np.uint8)


def sdxl_checkpoint(tree):
    config = tomllib.loads((tree / "config.test.toml").read_text())
    models = Path(config["huggingface_models_dir"])
    for path in sorted(models.glob("*/*.safetensors")):
        with safe_open(path, "pt") as f:
            if any(k.startswith(SDXL_KEY) for k in f.keys()):
                return path
    sys.exit(f"no SDXL checkpoint under {models}")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    tree = Path(sys.argv[1])
    out = tree / "tests" / "references" / "sdxl"
    out.mkdir(parents=True, exist_ok=True)

    rgb = landscape(SEED, WIDTH, HEIGHT)
    Image.fromarray(rgb).save(out / "vae_input.png")
    print(f"wrote {out / 'vae_input.png'} {WIDTH}x{HEIGHT}")

    ckpt = sdxl_checkpoint(tree)
    with safe_open(ckpt, "pt") as f:
        ldm = {k: f.get_tensor(k).float() for k in f.keys() if k.startswith(VAE_PREFIX)}
    vae = AutoencoderKL(**CONFIG)
    vae.load_state_dict(convert_ldm_vae_checkpoint(ldm, CONFIG), strict=True)
    vae = vae.float().eval()

    x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 127.5 - 1.0
    with torch.no_grad():
        z = vae.encode(x).latent_dist.mode()
        r = vae.decode(z).sample
    a, b = x.flatten().double(), r.flatten().double()
    corr = torch.corrcoef(torch.stack([a, b]))[0, 1].item()
    print(f"reference round trip with {ckpt.name}: latent {tuple(z.shape)}, corr {corr:.4f}")
    recon = ((r[0].permute(1, 2, 0) + 1.0) * 127.5).clamp(0, 255).to(torch.uint8).numpy()
    Image.fromarray(recon).save(out / "vae_recon_reference.png")
    print(f"wrote {out / 'vae_recon_reference.png'}")


if __name__ == "__main__":
    main()
