"""SMPO's flattened ``[chosen ⧺ rejected]`` row padded to its graph bucket, built on the host where the batch is: in a
dataloader worker by :class:`PreparedRowCollator`, so a step whose policy replays from graphs reads no mask off the
device and builds no segment marker on the main thread. The trainer's on-step path builds the same row with
:func:`build_graphed_row`, so the two cannot drift."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from halo.data.collators.smpo import concatenate_pairs
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.segment_markers import SegmentMarkers
from halo.trainers.preference.pair_rows import FlatRow, flatten_pairs, mask_layout
from halo.trainers.preference.reference_graphs import (
    pad_flat_row,
    resolve_bucket_granularity,
    resolve_graphed_tokens,
    resolve_row_bucket,
)

PREPARED_ROW_KEY = "smpo_prepared_row"


@dataclass(frozen=True)
class GraphedRowPlan:
    """What a graphed row depends on beyond its batch: the model's config, its row markers and whether the model is
    asked for logits at the scored positions only."""

    pad_token_id: int
    config: Any
    markers: SegmentMarkers
    scored_only: bool


def build_graphed_row(
    input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor, plan: GraphedRowPlan
) -> FlatRow:
    """The ``concatenate_pairs`` rows as one flattened row, its layout read off one host copy of the masks, padded to
    its bucket when its real tokens fit the graphed tokens. On host tensors nothing reads the device."""
    masks = torch.stack([attention_mask.bool(), labels != LABEL_IGNORE_INDEX]).cpu()
    host_layout = mask_layout(masks[0], masks[1], plan.markers)
    host_bounds = host_layout.markers["cu_seq_lens_q"]
    row = flatten_pairs(
        input_ids,
        attention_mask,
        labels,
        None,
        config=plan.config,
        markers=plan.markers,
        scored_only=plan.scored_only,
        layout=host_layout.to(input_ids.device),
    )
    if int(host_bounds[-1]) > resolve_graphed_tokens():
        return row
    bucket = resolve_row_bucket(int(host_bounds[-1]), len(host_bounds) - 1, resolve_bucket_granularity())
    return row._replace(forward_kwargs=pad_flat_row(row.forward_kwargs, host_bounds, bucket))


def received_row(prepared: dict) -> FlatRow:
    """The worker's row after the batch's move to the device. The move copies each entry on its own, so the varlen
    key set, one tensor on the on-step path, is made one tensor again: a replay matches its inputs by identity."""
    forward_kwargs = dict(prepared["forward_kwargs"])
    if "cu_seq_lens_q" in forward_kwargs:
        forward_kwargs["cu_seq_lens_k"] = forward_kwargs["cu_seq_lens_q"]
    return FlatRow(forward_kwargs, prepared["targets"], prepared["sequence"], prepared["column"], None)


@dataclass
class PreparedRowCollator:
    """``collator``'s batch plus its graphed row under :data:`PREPARED_ROW_KEY`, as a dict of host tensors and ints that
    pinning and the device move carry. The batch keeps its own keys for evaluation and the step's counters."""

    collator: Callable[[list[dict[str, Any]]], dict[str, Any]]
    plan: GraphedRowPlan

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        batch = self.collator(examples)
        concat = concatenate_pairs(batch, self.plan.pad_token_id)
        row = build_graphed_row(concat["input_ids"], concat["attention_mask"], concat["labels"], self.plan)
        forward_kwargs = {key: value for key, value in row.forward_kwargs.items() if key != "cu_seq_lens_k"}
        batch[PREPARED_ROW_KEY] = {
            "forward_kwargs": forward_kwargs,
            "targets": row.targets,
            "sequence": row.sequence,
            "column": row.column,
        }
        return batch
