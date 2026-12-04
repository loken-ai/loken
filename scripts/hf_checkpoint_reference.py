#!/usr/bin/env python3
"""The reference outputs of a published checkpoint, for the tests that compare a loaded model
with them.

  hf_checkpoint_reference.py generate SNAPSHOT OUT TEXT [TEXT ...]
  hf_checkpoint_reference.py classify SNAPSHOT OUT TEXT [TEXT ...]

The checkpoint is read with `transformers` and run in float32 on the CPU. Each text is
tokenized as the checkpoint's card calls its tokenizer.

`generate` writes, per text: the prompt ids, the greedy ids of the next tokens, the logits each
was chosen from, the gap between their 2 top values and the top log-probabilities of each step.
`classify` writes, per text: the ids, the head's logits and the scores vLLM answers for them.

OUT is a JSON file, under `tests/references/` of the repository, which git ignores.
"""

import json
import sys
from pathlib import Path

import torch
import transformers as tf

STEPS = 8
TOP = 10


def generate(snapshot, texts):
    tok = tf.AutoTokenizer.from_pretrained(snapshot)
    model = tf.AutoModelForCausalLM.from_pretrained(snapshot, dtype=torch.float32).eval()
    records = []
    for text in texts:
        prompt = tok(text, return_token_type_ids=False)["input_ids"]
        ids = list(prompt)
        nexts, steps, margins, tops = [], [], [], []
        with torch.no_grad():
            for _ in range(STEPS):
                logits = model(input_ids=torch.tensor([ids])).logits[0, -1].float()
                top2 = torch.topk(logits, 2).values
                logprobs = torch.log_softmax(logits, dim=-1)
                best = torch.topk(logprobs, TOP)
                nxt = int(torch.argmax(logits))
                steps.append([float(x) for x in logits])
                margins.append(float(top2[0] - top2[1]))
                tops.append([[int(i), float(v)] for v, i in zip(best.values, best.indices)])
                nexts.append(nxt)
                ids.append(nxt)
        records.append(
            {
                "text": text,
                "prompt": prompt,
                "next_ids": nexts,
                "step_logits": steps,
                "next_margins": margins,
                "top_logprobs": tops,
                "answer": tok.decode(nexts, skip_special_tokens=True),
            }
        )
        print(f"{text!r} -> {records[-1]['answer']!r}")
    return {"inputs": records}


def scores(logits, config):
    """The scores vLLM answers for `logits`, as the configuration's `problem_type` says."""
    kind = getattr(config, "problem_type", None)
    if kind == "regression":
        return logits
    if kind == "multi_label_classification" or logits.shape[-1] == 1:
        return torch.sigmoid(logits)
    return torch.softmax(logits, dim=-1)


def classify(snapshot, texts):
    tok = tf.AutoTokenizer.from_pretrained(snapshot)
    model = tf.AutoModelForSequenceClassification.from_pretrained(snapshot, dtype=torch.float32).eval()
    records = []
    for text in texts:
        ids = tok(text)["input_ids"]
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([ids])).logits[0].float()
        records.append(
            {
                "text": text,
                "ids": ids,
                "logits": [float(x) for x in logits],
                "scores": [float(x) for x in scores(logits, model.config)],
            }
        )
        print(f"{text!r} -> {records[-1]['scores']}")
    return {"inputs": records}


def main():
    if len(sys.argv) < 5 or sys.argv[1] not in ("generate", "classify"):
        sys.exit(__doc__)
    mode, snapshot, out, texts = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4:]
    run = generate if mode == "generate" else classify
    result = run(snapshot, texts)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
