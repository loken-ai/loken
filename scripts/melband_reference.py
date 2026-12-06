#!/usr/bin/env python3
"""The input mix of the separation test, for `api/handlers/separate.rs`.

The Mel-Band RoFormer vocal model takes 44.1 kHz stereo.
The script synthesises a mix of SECONDS seconds at that rate, deterministically:

| part | content | stereo placement |
|---|---|---|
| voice | a glottal pulse train gliding around 200 Hz with vibrato, shaped by 3 vowel formants, sung in syllables | centred |
| bass | a sine with its octave, one note per beat | centred |
| pad | a 3-note chord of detuned saws, low-passed | spread left and right |
| drums | a kick on each beat, a noise hat between beats | the hat panned right |

The voice is centred and the pad is spread, as in a produced song.
A model that separates must then return a vocal stem weaker than the mix.

File written to TREE/tests/references/melband/:

| file | content |
|---|---|
| `mix.wav` | 16-bit PCM WAV, 44100 Hz, 2 channels, SECONDS seconds, peak at 0.8 of full scale |

Usage: melband_reference.py TREE
"""

import struct
import sys
from pathlib import Path

import numpy as np
from scipy import signal

SAMPLE_RATE = 44100
SECONDS = 10.0
BPM = 100.0
SEED = 20251206
PEAK = 0.8

# The (frequency, bandwidth) pairs of the formants of each vowel, in Hz.
VOWELS = [
    [(730, 90), (1090, 110), (2440, 160)],
    [(270, 60), (2290, 100), (3010, 120)],
    [(570, 80), (840, 100), (2410, 160)],
    [(300, 65), (870, 100), (2240, 140)],
]


def resonator(x, freq, bandwidth):
    """A 2-pole resonator at `freq`, with unit gain at its peak."""
    r = np.exp(-np.pi * bandwidth / SAMPLE_RATE)
    theta = 2 * np.pi * freq / SAMPLE_RATE
    a = [1.0, -2 * r * np.cos(theta), r * r]
    return signal.lfilter([1.0 - r], a, x)


def voice(t, rng):
    n = len(t)
    syllable = 60.0 / BPM / 2
    count = int(np.ceil(t[-1] / syllable))
    # One pitch per syllable, on a pentatonic scale around 200 Hz.
    scale = 200.0 * 2 ** (np.array([0, 2, 4, 7, 9, 12]) / 12)
    pitches = scale[rng.integers(0, len(scale), count)]
    index = np.minimum((t / syllable).astype(int), count - 1)
    f0 = pitches[index] * (1 + 0.012 * np.sin(2 * np.pi * 5.5 * t))
    f0 = signal.lfilter([0.002], [1, -0.998], f0 - f0[0]) + f0[0]
    phase = np.cumsum(f0) / SAMPLE_RATE
    # A glottal pulse train: one sharp pulse per period, with a little breath noise.
    source = (np.diff(np.floor(phase), prepend=0.0) > 0).astype(np.float64)
    source = signal.lfilter([1.0], [1.0, -0.95], source)
    source += 0.02 * rng.standard_normal(n)
    out = np.zeros(n)
    for s in range(count):
        lo, hi = int(s * syllable * SAMPLE_RATE), min(int((s + 1) * syllable * SAMPLE_RATE), n)
        if lo >= n:
            break
        seg = source[max(lo - 2048, 0):hi]
        vowel = VOWELS[s % len(VOWELS)]
        shaped = sum(resonator(seg, f, b) * g for (f, b), g in zip(vowel, (1.0, 0.6, 0.3)))
        out[lo:hi] = shaped[-(hi - lo):]
    # Syllable envelope: attack, sustain, release, and a rest every 4th syllable.
    pos = (t % syllable) / syllable
    env = np.clip(pos / 0.08, 0, 1) * np.clip((1 - pos) / 0.25, 0, 1)
    env *= (index % 4 != 3)
    return out * env


def bass(t):
    beat = 60.0 / BPM
    notes = 55.0 * 2 ** (np.array([0, 0, 5, 3]) / 12)
    f = notes[(t / beat).astype(int) % len(notes)]
    phase = 2 * np.pi * np.cumsum(f) / SAMPLE_RATE
    env = np.exp(-3.0 * (t % beat))
    return (np.sin(phase) + 0.3 * np.sin(2 * phase)) * env


def pad(t, detune):
    chord = 110.0 * 2 ** (np.array([0, 4, 7]) / 12 + 1)
    x = sum(signal.sawtooth(2 * np.pi * f * (1 + detune) * t) for f in chord)
    b, a = signal.butter(2, 1200 / (SAMPLE_RATE / 2))
    return signal.lfilter(b, a, x) / len(chord)


def drums(t, rng):
    beat = 60.0 / BPM
    tb = t % beat
    kick = np.sin(2 * np.pi * (50 + 80 * np.exp(-30 * tb)) * tb) * np.exp(-12 * tb)
    th = (t + beat / 2) % beat
    b, a = signal.butter(2, 7000 / (SAMPLE_RATE / 2), "high")
    hat = signal.lfilter(b, a, rng.standard_normal(len(t))) * np.exp(-60 * th)
    return kick, hat


def write_wav(path, left, right):
    frames = np.stack([left, right], axis=1)
    pcm = np.round(frames * 32767).astype("<i2").tobytes()
    header = b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVE"
    header += b"fmt " + struct.pack("<IHHIIHH", 16, 1, 2, SAMPLE_RATE, SAMPLE_RATE * 4, 4, 16)
    header += b"data" + struct.pack("<I", len(pcm))
    path.write_bytes(header + pcm)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1]) / "tests" / "references" / "melband"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    t = np.arange(int(SECONDS * SAMPLE_RATE)) / SAMPLE_RATE
    v = voice(t, rng)
    v /= np.abs(v).max()
    bs = bass(t)
    kick, hat = drums(t, rng)
    pad_l, pad_r = pad(t, -0.004), pad(t, 0.004)
    left = 0.9 * v + 0.5 * bs + 0.35 * pad_l + 0.6 * kick + 0.05 * hat
    right = 0.9 * v + 0.5 * bs + 0.35 * pad_r + 0.6 * kick + 0.15 * hat
    scale = PEAK / max(np.abs(left).max(), np.abs(right).max())
    write_wav(out / "mix.wav", left * scale, right * scale)
    print(f"melband: {SECONDS} s stereo mix at {SAMPLE_RATE} Hz in {out / 'mix.wav'}")


if __name__ == "__main__":
    main()
