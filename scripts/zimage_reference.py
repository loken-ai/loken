#!/usr/bin/env python3
"""The reference dumps of the Z-Image autoencoder, for
`tiling_a_real_latent_does_not_shift_tiles_against_each_other`.

  zimage_reference.py TREE

The image is a landscape drawn from seeded noise: a sky gradient with clouds and a sun, a
mountain ridge, textured ground, a lake, trees and a house with sharp edges. It holds the
structure across the frame that a tiled decode can break, and flat areas where a per-tile bias
shows.

The reference is `AutoencoderKL` of diffusers, built with the Z-Image configuration and loaded
from `vae/diffusion_pytorch_model.safetensors` of `Tongyi-MAI/Z-Image-Turbo` in the Hugging
Face cache. It runs in float32 on the CPU. The image is resized to the side of the test with a
Lanczos filter, encoded to the mean of the latent distribution and decoded whole. The script
prints the Pearson correlation of the decode with the resized image.

It writes under `tests/references/zimage/` of TREE, which git ignores:

  real.png                    the image
  real_decoded_reference.png  the reference whole decode at the side of the test
"""

import sys
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL
from huggingface_hub import try_to_load_from_cache
from PIL import Image
from safetensors.torch import load_file

REPO = "Tongyi-MAI/Z-Image-Turbo"
SEED = 20261207
WIDTH, HEIGHT = 768, 512
# The side the test resizes the image to.
SIDE = 512

# The autoencoder configuration of Z-Image, the defaults of loken's `VaeConfig`.
CONFIG = dict(
    in_channels=3,
    out_channels=3,
    down_block_types=["DownEncoderBlock2D"] * 4,
    up_block_types=["UpDecoderBlock2D"] * 4,
    block_out_channels=[128, 256, 512, 512],
    layers_per_block=2,
    latent_channels=16,
    norm_num_groups=32,
    scaling_factor=0.3611,
    shift_factor=0.1159,
    use_quant_conv=False,
    use_post_quant_conv=False,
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


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1]) / "tests" / "references" / "zimage"
    out.mkdir(parents=True, exist_ok=True)

    rgb = Image.fromarray(landscape(SEED, WIDTH, HEIGHT))
    rgb.save(out / "real.png")
    print(f"wrote {out / 'real.png'} {WIDTH}x{HEIGHT}")

    weights = try_to_load_from_cache(REPO, "vae/diffusion_pytorch_model.safetensors")
    if not isinstance(weights, str):
        sys.exit(f"{REPO} is not in the Hugging Face cache: pull it with loken")
    vae = AutoencoderKL(**CONFIG)
    vae.load_state_dict({k: v.float() for k, v in load_file(weights).items()}, strict=True)
    vae.eval()

    side = np.array(rgb.resize((SIDE, SIDE), Image.LANCZOS))
    x = torch.from_numpy(side).permute(2, 0, 1)[None].float() / 127.5 - 1.0
    with torch.no_grad():
        z = vae.encode(x).latent_dist.mode()
        r = vae.decode(z).sample
    a, b = x.flatten().double(), r.flatten().double()
    corr = torch.corrcoef(torch.stack([a, b]))[0, 1].item()
    print(f"reference whole decode: latent {tuple(z.shape)}, corr {corr:.4f}")
    recon = ((r[0].permute(1, 2, 0) + 1.0) * 127.5).clamp(0, 255).to(torch.uint8).numpy()
    Image.fromarray(recon).save(out / "real_decoded_reference.png")
    print(f"wrote {out / 'real_decoded_reference.png'}")


if __name__ == "__main__":
    main()
