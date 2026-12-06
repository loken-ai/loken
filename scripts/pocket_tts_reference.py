#!/usr/bin/env python3
"""The reference dumps of the pocket-tts tests, for `inference/model/pocket_tts/`.

Every stage runs in f32 on the CPU, from the modules of the kyutai `pocket_tts` package.
The model is built from the package's `english_2026-01` config, the one whose signature names
the checkpoint loken loads, with the weights of CHECKPOINT.
The text conditioner reads the sentencepiece TOKENIZER beside it.

The voice clip is synthetic: a dog barking 4 times, made deterministically.
The dumps follow the inputs the tests give loken:

- the voice is the first 3 s of the clip, through the Mimi encoder and `speaker_proj_weight`
- the text is the ids 10, 42, 7, 100, 3, 55, 8
- the conditioning `c` is the last row of the flow transformer over the voice, the text and the
  start frame, after `out_norm`
- the velocity is the flow net at `c`, s = 0, t = 1 and x = 0
- the Mimi latent is the first 2 s of the clip through the encoder, and the round trip decodes it

Files written to TREE/tests/references/pocket_tts/:

| file | content |
|---|---|
| `a_dog_barking.wav` | 16-bit PCM WAV, 24000 Hz, mono, canonical 44-byte header, 4 s |
| `ref_voice.bin` | the voice rows, `[T, 1024]` |
| `ref_textemb.bin` | the text rows, `[7, 1024]` |
| `ref_inp.bin` | the start frame's row, `input_linear(bos_emb)`, `[1, 1024]` |
| `ref_seq.bin` | the voice, text and start rows, concatenated |
| `ref_c.bin` | the conditioning, `[1, 1024]` |
| `ref_velocity.bin` | the velocity, `[1, 32]` |
| `ref_latent.bin` | the Mimi encoder output, `[512, 25]` |
| `ref_roundtrip.bin` | the Mimi decoder output from that latent, `[N]` |

A `.bin` file is little-endian: the i32 rank, the i32 dimensions, then the f32 values.

Usage: pocket_tts_reference.py CHECKPOINT TOKENIZER TREE
"""

import struct
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from pocket_tts.models.tts_model import TTSModel
from pocket_tts.modules.stateful_module import init_states
from pocket_tts.utils.config import CONFIGS_DIR, load_config

CONFIG = "english_2026-01"
SAMPLE_RATE = 24000
CLIP_SECONDS = 4.0
VOICE_SAMPLES = 72000
LATENT_SAMPLES = 48000
TEXT_IDS = [10, 42, 7, 100, 3, 55, 8]
SEED = 20251206


def write_bin(path, tensor):
    a = tensor.detach().to(torch.float32).contiguous().numpy()
    head = struct.pack(f"<i{a.ndim}i", a.ndim, *a.shape)
    path.write_bytes(head + a.astype("<f4").tobytes())


def write_wav(path, samples):
    pcm = np.round(np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
    header = b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVE"
    header += b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, SAMPLE_RATE, SAMPLE_RATE * 2, 2, 16)
    header += b"data" + struct.pack("<I", len(pcm))
    path.write_bytes(header + pcm)


def read_wav16(path):
    """The samples as loken's test reads them: past the 44-byte header, i16 over 32768."""
    return np.frombuffer(path.read_bytes()[44:], dtype="<i2").astype(np.float32) / 32768.0


def dog_barking(rng):
    """4 barks: a harmonic burst whose pitch falls, with breath noise, on a quiet floor."""
    n = int(CLIP_SECONDS * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    out = 0.003 * rng.standard_normal(n)
    for start in (0.25, 1.15, 2.0, 2.95):
        length = 0.28 + 0.04 * rng.random()
        i0, i1 = int(start * SAMPLE_RATE), int((start + length) * SAMPLE_RATE)
        tb = t[i0:i1] - start
        f0 = (520 + 80 * rng.random()) * np.exp(-1.6 * tb)
        phase = 2 * np.pi * np.cumsum(f0) / SAMPLE_RATE
        burst = sum(np.sin(h * phase) * np.exp(-0.25 * (h - 3) ** 2) for h in range(1, 9))
        burst += 0.4 * rng.standard_normal(len(tb))
        env = np.minimum(tb / 0.012, 1.0) * np.exp(-9.0 * tb)
        out[i0:i1] += burst * env
    return 0.7 * out / np.abs(out).max()


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    checkpoint, tokenizer, tree = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    out = tree / "tests" / "references" / "pocket_tts"
    out.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)

    wav = out / "a_dog_barking.wav"
    write_wav(wav, dog_barking(np.random.default_rng(SEED)))
    clip = torch.from_numpy(read_wav16(wav))

    config = load_config(CONFIGS_DIR / f"{CONFIG}.yaml")
    config.weights_path = checkpoint
    config.weights_path_without_voice_cloning = None
    config.flow_lm.lookup_table.tokenizer = "sentencepiece"
    config.flow_lm.lookup_table.tokenizer_path = tokenizer
    model = TTSModel._from_pydantic_config_with_weights(
        config, temp=0.3, sampler_decode_steps=1, noise_clamp=None, eos_threshold=-4.0
    ).eval()
    flow_lm, mimi = model.flow_lm, model.mimi

    # Voice: the Mimi latent of the clip through the speaker projection.
    latents = mimi.encode_to_latent(clip[:VOICE_SAMPLES].reshape(1, 1, -1))
    voice = F.linear(latents.to(torch.float32), flow_lm.speaker_proj_weight)[0]
    write_bin(out / "ref_voice.bin", voice)

    text = flow_lm.conditioner(torch.tensor([TEXT_IDS]))[0]
    write_bin(out / "ref_textemb.bin", text)
    bos = flow_lm.input_linear(flow_lm.bos_emb.reshape(1, -1))
    write_bin(out / "ref_inp.bin", bos)
    seq = torch.cat([voice, text, bos], dim=0)
    write_bin(out / "ref_seq.bin", seq)

    state = init_states(flow_lm, batch_size=1, sequence_length=seq.shape[0])
    hidden = flow_lm.out_norm(flow_lm.transformer(seq[None], state))
    c = hidden[:, -1]
    write_bin(out / "ref_c.bin", c)
    x0 = torch.zeros(1, flow_lm.ldim)
    velocity = flow_lm.flow_net(c, torch.zeros(1, 1), torch.ones(1, 1), x0)
    write_bin(out / "ref_velocity.bin", velocity)

    # Mimi: the encoder latent of the first 2 s, then the decoder back from it.
    latent = mimi.encode_to_latent(clip[:LATENT_SAMPLES].reshape(1, 1, -1))
    write_bin(out / "ref_latent.bin", latent[0].transpose(0, 1))
    mimi_state = init_states(mimi, batch_size=1, sequence_length=latent.shape[1] * 16)
    emb = mimi._to_encoder_framerate(latent.transpose(1, 2), mimi_state)
    (emb,) = mimi.decoder_transformer(emb, mimi_state)
    audio = mimi.decoder(emb, mimi_state)
    write_bin(out / "ref_roundtrip.bin", audio.reshape(-1))
    print(
        f"pocket_tts: voice {tuple(voice.shape)}, seq {tuple(seq.shape)}, "
        f"latent {tuple(latent.shape)}, round trip {audio.numel()} samples"
    )


if __name__ == "__main__":
    main()
