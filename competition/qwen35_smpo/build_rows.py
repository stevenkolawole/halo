"""Builds the 400 SMPO pairs of the Qwen3.5-0.8B benchmark with the kit's own builder: the pinned Tulu-3 file and pair
rules of the gpt-oss-20b-smpo-ep8 row, tokenized by the model and settings of smpo-qwen3_5-0.8b.yaml, one rank, batch 4,
4,096 tokens, 100 steps. Usage, from a Halo checkout with PYTHONPATH=.:
python competition/qwen35_smpo/build_rows.py <output folder>. The rows land in <output folder>/rows."""

import shutil
import sys
from pathlib import Path

import yaml

from scripts.benchmarks.reference.data import build_row, load_rows

CONFIG = Path(__file__).resolve().with_name("smpo-qwen3_5-0.8b.yaml")

out = Path(sys.argv[1]).resolve()
model = yaml.safe_load(CONFIG.read_text())
row = load_rows()["gpt-oss-20b-smpo-ep8"]
row |= {
    "id": "row",
    "config": str(CONFIG),
    "model": {"id": model["model_name_or_path"], "revision": model["model_revision"]},
    "points": [{"seq": model["max_length"], "batch": model["per_device_train_batch_size"]}],
    "steps": model["max_steps"],
    "nproc": 1,
    "dp": 1,
}
build_row(row, out / "build")  # prints the sha256 of the rows
shutil.move(next((out / "build").rglob("canonical.jsonl")).parent, out / "rows")
shutil.rmtree(out / "build")
