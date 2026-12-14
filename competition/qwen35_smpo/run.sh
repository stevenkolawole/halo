#!/bin/bash
# One launch of the Qwen3.5-0.8B SMPO benchmark on one GPU, recorded by the kit's recording.py: 100 steps, batch 4,
# 4,096 tokens, seed 42. Usage: bash competition/qwen35_smpo/run.sh [Halo checkout to measure, default this one].
# To measure the base commit, pass a checkout of base_commit: this checkout builds the rows and holds the config, the
# given checkout's Halo trains. The rows are built once into /tmp/qwen35_smpo and reused; the recording, with tokens per
# second, step times, batch digests and the logps signals, is /tmp/qwen35_smpo/recording.json.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
tree=$(cd "${1:-$repo}" && pwd)
work=/tmp/qwen35_smpo
if [ ! -f "$work/rows/canonical.jsonl" ]; then
  rm -rf "$work/build" "$work/rows"
  (cd "$repo" && PYTHONPATH="$repo" python competition/qwen35_smpo/build_rows.py "$work")
fi
cd "$tree"
PYTHONPATH="$tree" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True REF_OUT="$work/recording.json" \
  REF_SIGNALS=logps/chosen,logps/rejected REF_CANON="$work/rows/canonical.jsonl" \
  python -m torch.distributed.run --nproc_per_node=1 --master_addr=127.0.0.1 --master_port=29511 \
  scripts/benchmarks/reference/recording.py scripts/training/preference/smpo.py "$here/smpo-qwen3_5-0.8b.yaml"
