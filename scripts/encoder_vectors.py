#!/usr/bin/env python3
"""Tiny encoder classifiers and their reference outputs, one folder per head.

Each model is built from the `transformers` BERT configuration class with random weights, saved
with `save_pretrained` as float32 safetensors beside a word-level tokenizer that adds the
classifier's start and separator tokens, and run in float32 on the CPU over fixed texts. The
folder holds `config.json`, `model.safetensors`, `tokenizer.json` and `reference.json`: per text,
the ids the tokenizer gives, the logits of the head, and the scores vLLM answers for them, and
the same per pair of texts, with the segment of each token.

Usage: encoder_vectors.py OUT_DIR
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path

import torch
import transformers as tf
from tokenizers import Tokenizer, models, pre_tokenizers, processors

VOCAB = 64
SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]
TEXTS = ["t5 t9 t13", "t40 t7 t22 t31 t8", "t60"]
PAIRS = [("t5 t9", "t40 t7 t22")]

BASE = dict(
    vocab_size=VOCAB,
    hidden_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    intermediate_size=128,
    max_position_embeddings=32,
    type_vocab_size=2,
)

# Folder name: the head's configuration.
HEADS = {
    "regression": dict(num_labels=1, problem_type="regression"),
    "labels": dict(id2label={0: "low", 1: "mid", 2: "high"}, label2id={"low": 0, "mid": 1, "high": 2}),
}


def tokenizer():
    vocab = {t: i for i, t in enumerate(SPECIAL)}
    for i in range(len(SPECIAL), VOCAB):
        vocab[f"t{i}"] = i
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])],
    )
    return tok


def scores(logits, config):
    """The scores vLLM answers for `logits`: the logits of a regression, else the sigmoid of a
    single logit and the softmax of several."""
    if config.problem_type == "regression":
        return logits
    if logits.shape[-1] == 1:
        return torch.sigmoid(logits)
    return torch.softmax(logits, dim=-1)


def build(name, out_root):
    torch.manual_seed(1)
    config = tf.BertConfig(**BASE, **HEADS[name])
    model = tf.BertForSequenceClassification(config).eval()
    # A head drawn at the initialiser's scale gives logits too close to tell apart.
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() == 2:
                p.normal_(0.0, 0.2)
    tok = tokenizer()
    out = out_root / name
    with tempfile.TemporaryDirectory() as tmp:
        model.save_pretrained(tmp, safe_serialization=True)
        out.mkdir(parents=True, exist_ok=True)
        for f in ("config.json", "model.safetensors"):
            shutil.copy(Path(tmp) / f, out / f)
    tok.save(str(out / "tokenizer.json"))
    records = []
    for text in TEXTS:
        ids = tok.encode(text).ids
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([ids])).logits[0]
        records.append(
            {
                "text": text,
                "ids": ids,
                "logits": [float(x) for x in logits],
                "scores": [float(x) for x in scores(logits, config)],
            }
        )
    pairs = []
    for a, b in PAIRS:
        enc = tok.encode(a, b)
        with torch.no_grad():
            logits = model(
                input_ids=torch.tensor([enc.ids]), token_type_ids=torch.tensor([enc.type_ids])
            ).logits[0]
        pairs.append(
            {
                "pair": [a, b],
                "ids": enc.ids,
                "segments": enc.type_ids,
                "logits": [float(x) for x in logits],
                "scores": [float(x) for x in scores(logits, config)],
            }
        )
    reference = {"inputs": records, "pairs": pairs}
    (out / "reference.json").write_text(json.dumps(reference, indent=1) + "\n")
    print(f"{name}: {[r['scores'] for r in records]}")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    for name in HEADS:
        build(name, Path(sys.argv[1]))


if __name__ == "__main__":
    main()
