#!/usr/bin/env python3
"""The reference dumps of the Stable Audio tests, for `inference/model/stable_audio/tests.rs`.

Every stage runs in f32 on the CPU, from the modules of stable-audio-tools, with the weights of
the release checkpoint.
The T5 conditioner runs from the transformers `T5EncoderModel`, as stable-audio-tools builds it.
The sampler is the k-diffusion code stable-audio-tools ships: `VDenoiser` around the DiT,
`get_sigmas_polyexponential` and `sample_dpmpp_2m`.
Every input is synthetic and drawn from seeded generators.

MODELS_DIR is the models directory loken reads, which holds `stable-audio/model.safetensors`,
`stable-audio/model_config.json` and `stable-audio/t5-base/`.

Files written to TREE/tests/references/stable_audio/.
Each is little-endian with no header.
A `[C, T]` dump is channel-major.

| file | dtype | shape | content |
|---|---|---|---|
| `t5_ids.i32` | i32 | `[S]` | the T5 token ids of PROMPT, closed by `</s>` |
| `t5_ref_out.f32` | f32 | `[S, 768]` | the last hidden state of the T5 encoder over those ids |
| `dit_sec_start.f32` | f32 | `[1, 768]` | the `seconds_start` number conditioner at 0 |
| `dit_sec_total.f32` | f32 | `[1, 768]` | the `seconds_total` number conditioner at 30 |
| `dit_cross.f32` | f32 | `[S + 2, 768]` | the cross tokens: the T5 output, then the 2 number embeddings |
| `dit_global.f32` | f32 | `[1, 1536]` | the global condition: the 2 number embeddings side by side |
| `dit_in_64x64.f32` | f32 | `[64, 64]` | a noisy latent |
| `dit_ref_out.f32` | f32 | `[64, 64]` | the DiT output over that latent at t = 0.5 |
| `smp_noise_64x64.f32` | f32 | `[64, 64]` | unit noise |
| `smp_sigmas.f32` | f32 | `[9]` | the polyexponential schedule: 8 steps from 500 to 0.3, then 0 |
| `smp_ref_out.f32` | f32 | `[64, 64]` | DPM++(2M) over the schedule from the noise scaled by the first sigma |
| `enc_in_2x65536.f32` | f32 | `[2, 65536]` | a smooth stereo clip |
| `enc_ref_out.f32` | f32 | `[128, 32]` | the Oobleck encoder output before the bottleneck: mean, then scale |
| `dec_in_64x32.f32` | f32 | `[64, 32]` | the latent mean of that clip |
| `dec_stage0.f32` | f32 | `[2048, 32]` | the decoder after its input convolution |
| `dec_stage{1,3,5}.f32` | f32 | `[C, T]` | the decoder after its blocks 1, 3 and 5 |
| `dec_stage6.f32` | f32 | `[128, 65536]` | the decoder after its last SnakeBeta |
| `dec_ref_out.f32` | f32 | `[2, 65536]` | the decoded audio |
| `head_w_ref.f32` | f32 | `[2048, 64, 7]` | the weight-normed kernel of the decoder input convolution, folded |
| `head_b_ref.f32` | f32 | `[2048]` | the bias of that convolution |

Usage: stable_audio_reference.py MODELS_DIR TREE
"""

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from stable_audio_tools.inference.k_diffusion import external as kd_external
from stable_audio_tools.inference.k_diffusion import sampling as kd_sampling
from stable_audio_tools.models.conditioners import NumberConditioner
from stable_audio_tools.models.dit import DiffusionTransformer
from stable_audio_tools.models.factory import create_pretransform_from_config
from transformers import AutoTokenizer, T5EncoderModel

PROMPT = "128 BPM tech house drum loop with deep bass and crisp hats"
SECONDS_START = 0.0
SECONDS_TOTAL = 30.0
DIT_T = 0.5
LATENT_FRAMES = 64
SAMPLER_STEPS = 8
SIGMA_MIN = 0.3
SIGMA_MAX = 500.0
RHO = 1.0
ENC_SAMPLES = 32 * 2048
SEED = 20251206


def write(path, tensor):
    path.write_bytes(tensor.detach().to(torch.float32).contiguous().numpy().astype("<f4").tobytes())


def subdict(state, prefix):
    return {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}


def smooth_stereo(n, sample_rate, gen):
    """A few decaying partials per channel, with a slow tremolo: audio-like and band-limited."""
    t = torch.arange(n, dtype=torch.float64) / sample_rate
    channels = []
    for _ in range(2):
        freqs = 80.0 + 900.0 * torch.rand(4, generator=gen, dtype=torch.float64)
        phases = 2 * math.pi * torch.rand(4, generator=gen, dtype=torch.float64)
        x = sum(
            torch.sin(2 * math.pi * f * t + p) / (i + 1)
            for i, (f, p) in enumerate(zip(freqs, phases))
        )
        x = x * (0.6 + 0.4 * torch.sin(2 * math.pi * 1.5 * t)) * torch.exp(-0.8 * t)
        channels.append(x)
    x = torch.stack(channels)
    return (0.5 * x / x.abs().max()).to(torch.float32)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    models, tree = Path(sys.argv[1]), Path(sys.argv[2])
    out = tree / "tests" / "references" / "stable_audio"
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    torch.set_grad_enabled(False)
    gen = torch.Generator().manual_seed(SEED)

    root = models / "stable-audio"
    config = json.loads((root / "model_config.json").read_text())
    model_config = config["model"]
    state = load_file(str(root / "model.safetensors"))

    # T5: the transformers encoder over the prompt's ids, unpadded.
    t5_dir = root / "t5-base"
    tokenizer = AutoTokenizer.from_pretrained(str(t5_dir))
    ids = tokenizer(PROMPT, return_tensors="pt").input_ids
    t5 = T5EncoderModel.from_pretrained(str(t5_dir), torch_dtype=torch.float32).eval()
    t5_out = t5(input_ids=ids).last_hidden_state[0]
    (out / "t5_ids.i32").write_bytes(ids[0].numpy().astype("<i4").tobytes())
    write(out / "t5_ref_out.f32", t5_out)
    del t5

    # Number conditioners.
    conds = {c["id"]: c for c in model_config["conditioning"]["configs"]}
    cond_dim = model_config["conditioning"]["cond_dim"]
    embeds = []
    for which, value, file in [
        ("seconds_start", SECONDS_START, "dit_sec_start.f32"),
        ("seconds_total", SECONDS_TOTAL, "dit_sec_total.f32"),
    ]:
        nc = NumberConditioner(cond_dim, **conds[which]["config"])
        nc.load_state_dict(subdict(state, f"conditioner.conditioners.{which}."))
        emb, _mask = nc([value], device="cpu")
        emb = emb.reshape(1, cond_dim)
        write(out / file, emb)
        embeds.append(emb)
    cross = torch.cat([t5_out, *embeds], dim=0)
    glob = torch.cat(embeds, dim=1)
    write(out / "dit_cross.f32", cross)
    write(out / "dit_global.f32", glob)

    # DiT.
    diffusion = model_config["diffusion"]
    dit = DiffusionTransformer(
        diffusion_objective=model_config.get("diffusion_objective", "v"), **diffusion["config"]
    )
    dit.load_state_dict(subdict(state, "model.model."))
    dit.eval()
    io = diffusion["config"]["io_channels"]

    def run_dit(x, t):
        return dit(x, t, cross_attn_cond=cross[None], global_embed=glob)

    x = torch.randn(1, io, LATENT_FRAMES, generator=gen)
    write(out / "dit_in_64x64.f32", x[0])
    write(out / "dit_ref_out.f32", run_dit(x, torch.tensor([DIT_T]))[0])

    # Sampler.
    noise = torch.randn(1, io, LATENT_FRAMES, generator=gen)
    sigmas = kd_sampling.get_sigmas_polyexponential(SAMPLER_STEPS, SIGMA_MIN, SIGMA_MAX, RHO)
    write(out / "smp_noise_64x64.f32", noise[0])
    write(out / "smp_sigmas.f32", sigmas)
    denoiser = kd_external.VDenoiser(run_dit)
    sampled = kd_sampling.sample_dpmpp_2m(denoiser, noise * sigmas[0], sigmas, disable=True)
    write(out / "smp_ref_out.f32", sampled[0])
    del dit

    # Oobleck encoder and decoder.
    pretransform = create_pretransform_from_config(model_config["pretransform"], config["sample_rate"])
    pretransform.load_state_dict(subdict(state, "pretransform.model."))
    pretransform.eval()
    encoder, decoder = pretransform.model.encoder, pretransform.model.decoder

    audio = smooth_stereo(ENC_SAMPLES, config["sample_rate"], gen)
    write(out / f"enc_in_2x{ENC_SAMPLES}.f32", audio)
    enc = encoder(audio[None])[0]
    write(out / "enc_ref_out.f32", enc)

    latent = enc[: enc.shape[0] // 2]
    write(out / "dec_in_64x32.f32", latent)
    h = latent[None]
    layers = list(decoder.layers)
    blocks = len(layers) - 4
    for i, layer in enumerate(layers):
        h = layer(h)
        if i == 0 or i in (1, 3, 5) or i == blocks + 1:
            write(out / f"dec_stage{i}.f32", h[0])
    write(out / "dec_ref_out.f32", h[0])

    head = layers[0]
    write(out / "head_w_ref.f32", torch._weight_norm(head.weight_v, head.weight_g, 0))
    write(out / "head_b_ref.f32", head.bias)
    print(f"stable_audio: {len(list(out.iterdir()))} files in {out}")


if __name__ == "__main__":
    main()
