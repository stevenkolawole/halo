#!/bin/bash
# Score one model on the 727 public FORM-bench tasks (rakab/FORM-bench), one attempt with the long FORM guide, 3 sampled tries per task
# (seeds 0, 1, 2 through --first-try), FORM 5.0.2 as the checker. Run from the repo root inside the vLLM image.
# Usage: bash competition/ft_form/eval.sh <model name in runs/form_data/code/local_model.py> <weights: Hub ID or folder> [<LoRA adapter Hub ID or folder>]
#   base:  bash competition/ft_form/eval.sh muse-glimmer-30b meta-models/Muse-Glimmer-30B
#   ours:  bash competition/ft_form/eval.sh muse-glimmer-30b meta-models/Muse-Glimmer-30B stevenkolawole/halo-form-muse-glimmer-30b-lora
set -euo pipefail
NAME="$1"; WEIGHTS="$2"; ADAPTER="${3:-}"
OUT="${OUT:-out/form_eval_$(basename "$WEIGHTS")${ADAPTER:+_$(basename "$ADAPTER")}}"
mkdir -p "$OUT"
[ -d runs/form_test/tools/form-5.0.2 ] || { mkdir -p runs/form_test/tools && curl -sL https://github.com/form-dev/form/releases/download/v5.0.2/form-5.0.2-x86_64-linux.tar.gz | tar -xz -C runs/form_test/tools; }
fetch() { [ -d "$1" ] && echo "$1" || python -c "import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))" "$1"; }
BASE=$(fetch "$WEIGHTS")
if [ -n "$ADAPTER" ]; then
  python runs/form_guide/lora_merge.py "$BASE" "$(fetch "$ADAPTER")" "$OUT/merged"
  BASE="$OUT/merged"
fi
for SEED in 0 1 2; do
  python runs/form_data/code/ask_tasks.py --tasks runs/form_test/tasks.jsonl --model "$NAME" --path "$BASE" --guide long \
    --tries 1 --first-try "$SEED" --repairs 1 --checkers 16 --out "$OUT/seed$SEED"
done
python runs/form_guide/readout.py "$OUT" || true
