#!/usr/bin/env bash
# Checks every shared speed-up on a tiny model of each of the 37 families, on CPU in Halo's public image (about 15 minutes).
# Bailing's tests download its model code from Hugging Face, so they need internet access.
set -euo pipefail
cd "$(dirname "$0")/.."
docker run --rm --cpus 8 -v "$PWD":/work -w /work public.ecr.aws/whitecircle/halo:blackwell-1.3.0 \
  python -m pytest -n 4 -q \
  tests/cpu/models/test_tree_attention_oracle.py \
  tests/cpu/models/test_answer_logits_every_family.py \
  tests/cpu/optimizers/test_adamw_bf16_fused_launch.py \
  tests/cpu/trainers/test_single_device_clip_hand_off.py
