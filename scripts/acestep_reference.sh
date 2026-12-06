#!/usr/bin/env bash
# The reference dumps of the ACE-Step tests, written by acestep.cpp on the CPU.
#
# acestep.cpp is the implementation loken's ACE-Step port follows.
# The script builds it at REF_COMMIT with acestep_reference.patch, then runs 1 request:
#
# - ace-lm on lm_req.json: the 5 Hz LM prompt, its prefill logits and the audio codes
# - ace-synth on the request ace-lm writes back, its codes cut to an even count:
#   the turbo DiT over those codes, then the VAE.
#
# The request fixes every field of the chain of thought, so the LM writes no metadata.
# It fixes both seeds, so a second run writes the same codes and the same noise.
#
# Files written under OUT_DIR, as the tests read them:
#
# - lm/lm_req.json: the request given to ace-lm
# - lm/lm_tokens.csv: the ids of the LM prompt built from it
# - lm/lm_logits.bin: the logits of the last prompt position, raw float32 over the vocabulary
# - detok/detok_codes.csv: the audio codes the detokenizer reads
# - detok/*.bin: text ids, text encoder output, lyric embedding, lyric encoder stages, timbre
#   input, packed condition, detokenizer output, DiT context, condition embedding, noise and
#   DiT output
# - dit/*.bin: the DiT tensors of step 0, the DiT output and the VAE audio.
#
# A .bin holds int32 ndims, int32 shape[ndims], then float32 data, as acestep.cpp dumps it.
# dit/dit_step0_xt.bin is the latent the DiT reads at step 0.
#
# The patch adds what acestep.cpp does not dump by itself:
#
# - text_ids: the caption's token ids, as float32
# - timbre_feats: the timbre encoder's input
# - detok_codes.csv: the codes of the first request
# - dit_step0_xt_in: the latent of step 0 before the update
# - lyric_stage_*: the lyric encoder's embedding and the output of each of its layers.
#
# Usage: acestep_reference.sh CLONE MODELS_DIR WORK_DIR [OUT_DIR]
#
# - CLONE: a clone of acestep.cpp holding REF_COMMIT, its ggml submodule checked out
# - MODELS_DIR: the snapshot of Serveurperso/ACE-Step-1.5-GGUF that `loken pull` writes
# - WORK_DIR: where the worktree, the build and the run go
# - OUT_DIR: defaults to tests/references/acestep of this repository.
set -euo pipefail

REF_COMMIT=973517b
LM_MODEL=acestep-5Hz-lm-4B-Q8_0.gguf
DIT_MODEL=acestep-v15-turbo-Q8_0.gguf

if [ $# -lt 3 ]; then
    sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
clone=$(cd "$1" && pwd)
models=$(cd "$2" && pwd)
mkdir -p "$3"
work=$(cd "$3" && pwd)
out=${4:-$(git -C "$here" rev-parse --show-toplevel)/tests/references/acestep}
src=$work/src
build=$work/build-cpu
run=$work/run

for m in "$LM_MODEL" "$DIT_MODEL"; do
    [ -f "$models/$m" ] || { echo "$models/$m is missing: pull it with loken pull" >&2; exit 1; }
done

# Worktree of the clone at REF_COMMIT, ggml cloned from the clone's own submodule.
if [ ! -d "$src" ]; then
    git -C "$clone" worktree add --detach "$src" "$REF_COMMIT"
    sub=$(git -C "$src" ls-tree HEAD ggml | awk '{print $3}')
    git clone --quiet --no-checkout --shared "$clone/ggml" "$src/ggml"
    git -C "$src/ggml" checkout --quiet --detach "$sub"
fi
if git -C "$src" apply --check "$here/acestep_reference.patch" 2>/dev/null; then
    git -C "$src" apply "$here/acestep_reference.patch"
elif ! git -C "$src" apply --check --reverse "$here/acestep_reference.patch" 2>/dev/null; then
    echo "$src holds changes that are not acestep_reference.patch" >&2
    exit 1
fi

# CPU build, so the dumps do not depend on a card.
cmake -S "$src" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$build" --target ace-lm ace-synth

rm -rf "$run"
mkdir -p "$run/dump"
cat >"$run/lm_req.json" <<EOF
{
    "lm_model": "$LM_MODEL",
    "synth_model": "$DIT_MODEL",
    "caption": "energetic EDM, four-on-the-floor kick, bright synth leads, side-chained pads, 120 BPM",
    "lyrics": "[Verse]\nWe run all night\nthe city lights\n\n[Chorus]\nHold on, hold on\nuntil the dawn",
    "duration": 10,
    "bpm": 120,
    "keyscale": "A minor",
    "timesignature": "4",
    "vocal_language": "en",
    "seed": 42,
    "lm_seed": 42,
    "inference_steps": 8,
    "guidance_scale": 1.0,
    "shift": 3.0,
    "output_format": "wav32"
}
EOF

"$build/ace-lm" --models "$models" --request "$run/lm_req.json" \
    --dump-tokens "$run/lm_tokens.csv" --dump-logits "$run/lm_logits.bin"
# The synth request keeps an even count of codes.
# 5 frames a code then give an even latent length, which the DiT patches into whole pairs.
python3 -I - "$run/lm_req0.json" "$run/synth_req.json" <<'EOF'
import json, sys
req = json.load(open(sys.argv[1]))
codes = req["audio_codes"].split(",")
req["audio_codes"] = ",".join(codes[: len(codes) - len(codes) % 2])
json.dump(req, open(sys.argv[2], "w"), indent=4)
EOF
"$build/ace-synth" --models "$models" --request "$run/synth_req.json" --dump "$run/dump"

install_files() {
    local dir=$1 from=$2
    shift 2
    mkdir -p "$out/$dir"
    for f in "$@"; do
        local src_name=${f%%=*} dst_name=${f#*=}
        [ -f "$from/$src_name" ] || { echo "$from/$src_name was not written" >&2; exit 1; }
        cp "$from/$src_name" "$out/$dir/$dst_name"
    done
}

install_files lm "$run" lm_req.json=lm_req.json lm_tokens.csv=lm_tokens.csv lm_logits.bin=lm_logits.bin
install_files detok "$run/dump" \
    detok_codes.csv=detok_codes.csv text_ids.bin=text_ids.bin text_hidden.bin=text_hidden.bin \
    lyric_embed.bin=lyric_embed.bin timbre_feats.bin=timbre_feats.bin enc_hidden.bin=enc_hidden.bin \
    detok_output.bin=detok_output.bin context.bin=context.bin noise.bin=noise.bin \
    enc_after_cond_emb.bin=enc_after_cond_emb.bin dit_output.bin=dit_output.bin
lyric_stages=$(find "$run/dump" -name "lyric_stage_*.bin" -printf "%f=%f\n" | sort)
[ -n "$lyric_stages" ] || { echo "the lyric encoder stages were not written" >&2; exit 1; }
# shellcheck disable=SC2086
install_files detok "$run/dump" $lyric_stages
n_layers=$(find "$run/dump" -name "hidden_after_layer*.bin" -printf "%f\n" | sed -n 's/^hidden_after_layer\([0-9]*\)\.bin$/\1/p' | sort -n | tail -1)
install_files dit "$run/dump" \
    context.bin=context.bin dit_step0_xt_in.bin=dit_step0_xt.bin dit_step0_vt.bin=dit_step0_vt.bin \
    tproj.bin=tproj.bin temb.bin=temb.bin enc_after_cond_emb.bin=enc_after_cond_emb.bin \
    hidden_after_proj_in.bin=hidden_after_proj_in.bin layer0_sa_input.bin=layer0_sa_input.bin \
    layer0_q_after_rope.bin=layer0_q_after_rope.bin layer0_sa_output.bin=layer0_sa_output.bin \
    hidden_after_layer0.bin=hidden_after_layer0.bin hidden_after_layer6.bin=hidden_after_layer6.bin \
    hidden_after_layer12.bin=hidden_after_layer12.bin hidden_after_layer18.bin=hidden_after_layer18.bin \
    "hidden_after_layer$n_layers.bin=hidden_after_layer$n_layers.bin" \
    dit_output.bin=dit_output.bin vae_audio.bin=vae_audio.bin
echo "wrote $out"
