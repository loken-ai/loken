#!/usr/bin/env python3
"""The outputs of the first layers of a released checkpoint, run by the reference library.

The checkpoint's configuration is cut to its first LAYERS layers and the model is built from the
library's class for it, its weights in the dtype they are stored in.
A checkpoint stored as fp8 tiles is run with its weights dequantised, on the CPU.
The output of every decoder layer over the prompt is written to OUT_FILE, with the prompt, as the
`layers` of `hf_vectors.py` are written.

Usage: layers_reference.py CHECKPOINT_DIR OUT_FILE LAYERS PROMPT_IDS
"""

import json
import sys
from pathlib import Path

import torch
import transformers as tf


def main():
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    checkpoint, out_file, layers = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
    prompt = [int(x) for x in sys.argv[4].split(",")]
    config = tf.AutoConfig.from_pretrained(checkpoint)
    config.num_hidden_layers = layers
    for key in ("layer_types",):
        if isinstance(getattr(config, key, None), list):
            setattr(config, key, getattr(config, key)[:layers])
    kw = {}
    quant = getattr(config, "quantization_config", None)
    if quant is not None:
        kw["quantization_config"] = tf.FineGrainedFP8Config(dequantize=True)
    model = tf.AutoModelForCausalLM.from_pretrained(
        checkpoint, config=config, dtype="auto", **kw
    ).eval()
    outputs = []

    def hook(module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        outputs.append(hidden.detach()[0].float())

    handles = [layer.register_forward_hook(hook) for layer in model.model.layers]
    with torch.no_grad():
        model(torch.tensor([prompt]))
    for h in handles:
        h.remove()
    dump = {
        "dtype": str(next(model.parameters()).dtype).removeprefix("torch."),
        "prompt": prompt,
        "layers": [{"hidden": [float(x) for x in o.flatten()]} for o in outputs],
    }
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(dump) + "\n")
    print(f"{len(outputs)} layers over {len(prompt)} tokens")


if __name__ == "__main__":
    main()
