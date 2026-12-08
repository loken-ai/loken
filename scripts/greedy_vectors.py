#!/usr/bin/env python3
"""Records the greedy reference runs that card_host_parity.rs reads from tests/vectors/.

The reference engine is an Ollama server reading the same model store.
It decodes the prompt the tests use greedily, in raw mode, on the host.
Every penalty on past tokens is turned off, the model's own parameters and the server's
defaults included, so each token is the argmax of the model's logits.
Each generated token must be the top token of the logprobs the reference reports.
Its answer gives each generated token's bytes, not its id, so each token is found by its
bytes in the vocabulary of the model's GGUF file.
The prompt's ids come from loken's `/tokenize` route, and their count must equal the count
the reference reports.
The file written is `{"prompt_tokens": [..], "greedy_tokens": [..], "reference_top": [[..]]}`,
the form the tests read: `reference_top` holds the reference's TOP candidates at each step.

Usage: greedy_vectors.py --reference URL [--loken URL] --store DIR [--cards] [TAG=FILE ...]
--reference is the Ollama server, --loken a lokend serving the same store (without it, the
prompt's ids of the file being rewritten are kept), --store the
Ollama models directory. --cards lets the reference place layers on its cards, for a model
the host cannot hold alone. Without TAG=FILE, it records the 5 runs the parity tests name.
"""
import json
import struct
import sys
import urllib.request
from pathlib import Path

PROMPT = "The capital of France is"
STEPS = 32
# The candidates kept per step: a divergence is accepted when each engine's token is among
# the other's candidates, as vLLM's `check_logprobs_close` accepts it.
TOP = 5
RUNS = {
    "gpt-oss:20b": "gptoss_20b_greedy.json",
    "lfm2:latest": "lfm2_latest_greedy.json",
    "nemotron-3-nano:latest": "nemotron_3_nano_greedy.json",
    "qwen3.5:latest": "qwen35_latest_greedy.json",
    "qwen3next:latest": "qwen3next_latest_greedy.json",
}


def post(url, body, timeout=1800):
    request = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as answer:
        return json.load(answer)


def model_file(store, tag):
    """The GGUF blob the manifest of `tag` names as its model layer."""
    name, version = tag.split(":", 1)
    manifest = Path(store) / "manifests" / "registry.ollama.ai" / "library" / name / version
    layers = json.loads(manifest.read_text())["layers"]
    digest = next(l["digest"] for l in layers if l["mediaType"].endswith(".model"))
    return Path(store) / "blobs" / digest.replace(":", "-")


def gguf_vocab(path):
    """The tokenizer model name and the token strings of a GGUF file's metadata."""
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    with open(path, "rb") as f:
        def u32():
            return struct.unpack("<I", f.read(4))[0]

        def u64():
            return struct.unpack("<Q", f.read(8))[0]

        def string():
            return f.read(u64()).decode("utf-8", "replace")

        def skip(kind):
            if kind == 8:
                f.seek(u64(), 1)
            elif kind == 9:
                inner, n = u32(), u64()
                for _ in range(n):
                    skip(inner)
            else:
                f.seek(sizes[kind], 1)

        if f.read(4) != b"GGUF":
            sys.exit(f"{path}: not a GGUF file")
        u32()
        u64()
        count = u64()
        model, tokens = None, None
        for _ in range(count):
            key, kind = string(), u32()
            if key == "tokenizer.ggml.model" and kind == 8:
                model = string()
            elif key == "tokenizer.ggml.tokens" and kind == 9:
                u32()
                tokens = [string() for _ in range(u64())]
            else:
                skip(kind)
            if model and tokens:
                return model, tokens
    sys.exit(f"{path}: no tokenizer vocabulary")


def byte_level_table():
    """The GPT-2 byte-level map from a token's characters back to its bytes."""
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    chars = printable[:]
    extra = 0
    for b in range(256):
        if b not in printable:
            printable.append(b)
            chars.append(256 + extra)
            extra += 1
    return {chr(c): b for b, c in zip(printable, chars)}


def ids_by_bytes(model, tokens):
    """Each token's id, keyed by the bytes it stands for."""
    table = byte_level_table()
    out = {}
    for i, t in enumerate(tokens):
        if model == "gpt2":
            if not all(c in table for c in t):
                continue
            raw = bytes(table[c] for c in t)
        elif t.startswith("<0x") and t.endswith(">") and len(t) == 6:
            raw = bytes([int(t[3:5], 16)])
        else:
            raw = t.replace("▁", " ").encode("utf-8")
        out.setdefault(raw, i)
    return out


def generate(reference, tag, cards, steps):
    """The reference's raw greedy run of `steps` tokens after the prompt, no penalty applied."""
    return post(
        f"{reference}/api/generate",
        {
            "model": tag,
            "prompt": PROMPT,
            "raw": True,
            "stream": False,
            "logprobs": True,
            "top_logprobs": TOP,
            # The model leaves the reference's memory once the run ends.
            "keep_alive": 0,
            "options": dict(
                {
                    "temperature": 0,
                    "top_k": 1,
                    "num_predict": steps,
                    "repeat_penalty": 1.0,
                    "presence_penalty": 0.0,
                    "frequency_penalty": 0.0,
                },
                **({} if cards else {"num_gpu": 0}),
            ),
        },
    )


def token_bytes(entry):
    """A logprob entry's bytes, or its text's bytes when the reference gives no bytes."""
    if entry.get("bytes") is not None:
        return bytes(entry["bytes"])
    return entry["token"].encode("utf-8")


def record(reference, loken, store, tag, cards, kept):
    reply = generate(reference, tag, cards, STEPS)
    n_prompt = reply.get("prompt_eval_count")
    if not reply.get("done"):
        # The reference ends a run whose last tokens repeat one token, without its counts.
        # The tokens it gave are kept, and a run of 1 token gives the prompt's count.
        if not reply.get("logprobs"):
            sys.exit(f"{tag}: the reference gave no token")
        n_prompt = generate(reference, tag, cards, 1)["prompt_eval_count"]
    model, tokens = gguf_vocab(model_file(store, tag))
    by_bytes = ids_by_bytes(model, tokens)
    greedy, candidates = [], []
    for step, entry in enumerate(reply["logprobs"]):
        top = entry["top_logprobs"][0]
        if top["logprob"] > entry["logprob"]:
            sys.exit(
                f"{tag}: step {step} sampled {entry['token']!r}, "
                f"not the top token {top['token']!r}"
            )
        raw = bytes(entry["bytes"])
        if raw not in by_bytes:
            sys.exit(f"{tag}: no token of the vocabulary is {raw!r}")
        greedy.append(by_bytes[raw])
        candidates.append(
            [by_bytes[b] for b in map(token_bytes, entry["top_logprobs"]) if b in by_bytes]
        )
    if loken:
        prompt = post(f"{loken}/tokenize", {"model": tag, "prompt": PROMPT})["tokens"]
    elif kept is not None:
        prompt = kept
    else:
        sys.exit(f"{tag}: no --loken to read the prompt's ids and no earlier file holding them")
    if len(prompt) != n_prompt:
        sys.exit(f"{tag}: loken reads {len(prompt)} prompt tokens, the reference {n_prompt}")
    return prompt, greedy, candidates, reply["response"]


def main(args):
    reference = loken = store = None
    cards = False
    runs = {}
    it = iter(args)
    for a in it:
        if a == "--reference":
            reference = next(it)
        elif a == "--loken":
            loken = next(it)
        elif a == "--store":
            store = next(it)
        elif a == "--cards":
            cards = True
        else:
            tag, file = a.split("=", 1)
            runs[tag] = file
    if not (reference and store):
        sys.exit(__doc__)
    out = Path(__file__).resolve().parent.parent / "tests" / "vectors"
    out.mkdir(parents=True, exist_ok=True)
    for tag, file in (runs or RUNS).items():
        earlier = out / file
        kept = json.loads(earlier.read_text())["prompt_tokens"] if earlier.exists() else None
        prompt, greedy, candidates, text = record(reference, loken, store, tag, cards, kept)
        (out / file).write_text(
            json.dumps(
                {
                    "model": tag,
                    "prompt_tokens": prompt,
                    "greedy_tokens": greedy,
                    "reference_top": candidates,
                }
            )
            + "\n"
        )
        print(f"{tag}: {len(prompt)} + {len(greedy)} ids -> {file}: {text!r}")


if __name__ == "__main__":
    main(sys.argv[1:])
