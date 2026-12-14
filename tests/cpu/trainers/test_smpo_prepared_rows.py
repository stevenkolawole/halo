#!/usr/bin/env python
"""Worker rows: the graphed row a dataloader worker builds for SMPO, carried through pinning-free collation in
worker processes, equals the row SMPO built on the step (masks read on the host, the pairs flattened, the tail padded
to the bucket) tensor for tensor, with the varlen set one tensor again and the same replay signature."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "PREPARED_ROW_GAPS:"
_PROBE = f"""
import dataclasses
import torch
from torch.utils.data import DataLoader
from halo.data.collators.smpo import DataCollatorForSMPO, concatenate_pairs
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.attention.layout import has_gated_delta_net_layers
from halo.trainers.preference.pair_rows import flat_row_markers, flatten_pairs, mask_layout
from halo.trainers.preference.prepared_rows import (
    PREPARED_ROW_KEY, GraphedRowPlan, PreparedRowCollator, build_graphed_row, received_row,
)
from halo.trainers.preference.reference_graphs import (
    call_signature, distinct_tensors, pad_flat_row, resolve_bucket_granularity, resolve_graphed_tokens,
    resolve_row_bucket,
)
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

found = []
config = tiny_family_model(TINY_DENSE_FAMILIES["qwen3_5"]).config
markers = dataclasses.replace(flat_row_markers(config), chunk_indices=has_gated_delta_net_layers(config))
plan = GraphedRowPlan(0, config, markers)
if not markers.chunk_indices:
    found.append("tiny qwen3_5 has no gated delta layers")

generator = torch.Generator().manual_seed(0)
def ids(low, high):
    return torch.randint(5, 90, (int(torch.randint(low, high, (1,), generator=generator)),), generator=generator).tolist()
examples = [
    {{"prompt_input_ids": ids(3, 40), "chosen_input_ids": ids(1, 70), "rejected_input_ids": ids(1, 70)}}
    for _ in range(12)
]

def on_step_row(batch):
    # SMPO's on-step build before the worker rows existed (smpo.py, graphed branch).
    concat = concatenate_pairs(batch, 0)
    input_ids, attention_mask, labels = concat["input_ids"], concat["attention_mask"], concat["labels"]
    masks = torch.stack([attention_mask.bool(), labels != LABEL_IGNORE_INDEX]).cpu()
    host_layout = mask_layout(masks[0], masks[1], markers)
    host_bounds = host_layout.markers["cu_seq_lens_q"]
    row = flatten_pairs(input_ids, attention_mask, labels, None, config=config, markers=markers, scored_only=True,
                        layout=host_layout.to(input_ids.device))
    forward_kwargs = row.forward_kwargs
    if int(host_bounds[-1]) <= resolve_graphed_tokens():
        bucket = resolve_row_bucket(int(host_bounds[-1]), len(host_bounds) - 1, resolve_bucket_granularity())
        forward_kwargs = pad_flat_row(forward_kwargs, host_bounds, bucket)
    return row._replace(forward_kwargs=forward_kwargs)

def compare(label, got, want):
    if sorted(got.forward_kwargs) != sorted(want.forward_kwargs):
        found.append(f"{{label}} keys {{sorted(got.forward_kwargs)}}")
        return
    for key, value in want.forward_kwargs.items():
        other = got.forward_kwargs[key]
        if isinstance(value, torch.Tensor):
            if not (isinstance(other, torch.Tensor) and other.dtype == value.dtype and torch.equal(other, value)):
                found.append(f"{{label}} {{key}}")
        elif other != value:
            found.append(f"{{label}} {{key}} {{other}} != {{value}}")
    for name in ("targets", "sequence", "column"):
        if name == "column" and got.column is None:  # a worker's row carries no column
            continue
        if not torch.equal(getattr(got, name), getattr(want, name)):
            found.append(f"{{label}} {{name}}")
    if got.forward_kwargs.get("cu_seq_lens_k") is not got.forward_kwargs.get("cu_seq_lens_q"):
        found.append(f"{{label}} varlen set not one tensor")
    if call_signature((), got.forward_kwargs) != call_signature((), want.forward_kwargs):
        found.append(f"{{label}} replay signature")
    if len(distinct_tensors((), got.forward_kwargs)) != len(distinct_tensors((), want.forward_kwargs)):
        found.append(f"{{label}} distinct tensor count")

collator = DataCollatorForSMPO(pad_token_id=0)
loader = DataLoader(examples, batch_size=4, num_workers=2, collate_fn=PreparedRowCollator(collator, plan))
batches = 0
for index, batch in enumerate(loader):
    batches += 1
    raw = {{key: value for key, value in batch.items() if key != PREPARED_ROW_KEY}}
    want = on_step_row(raw)
    if "chunk_indices" not in want.forward_kwargs:
        found.append(f"batch {{index}} has no chunk indices")
    compare(f"worker batch {{index}}", received_row(batch[PREPARED_ROW_KEY]), want)
    concat = concatenate_pairs(raw, 0)
    compare(f"on-step batch {{index}}",
            build_graphed_row(concat["input_ids"], concat["attention_mask"], concat["labels"], plan), want)
if batches != 3:
    found.append(f"{{batches}} batches")
print({_MARKER!r} + "|".join(found))
"""


def test_worker_rows_equal_the_on_step_rows():
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
