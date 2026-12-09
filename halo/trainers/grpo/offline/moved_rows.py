"""Offline GRPO rows forwarded on the rank with room. Under expert parallelism the ranks meet in every MoE layer, so the
rank holding the most tokens holds up the rest. Only the forward moves: each row's log-probs go back to the rank that
owns it, which computes its own loss, so the step's loss and gradients are those of the rows forwarded at home."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn

from halo.runtime.collectives import all_gather_cat
from halo.trainers.preference.moved_pairs import plan_pairs


class MovedRows:
    """The packed rows this rank forwards under one step's plan, and the way back for their log-probs."""

    def __init__(self, rows: torch.Tensor, spans: list[int], widths: list[int], plan: list[list[int]], batch: int):
        """``rows`` ``[ranks * batch, 2, width]``: every rank's row tokens flushed left, then the targets of the row's
        last ``widths`` positions; ``spans`` and ``widths`` every rank's, numbered across ranks in rank order."""
        self.ranks, self.rank, self.batch = len(plan), dist.get_rank(), batch
        self.width = rows.size(-1)
        mine = plan[self.rank]
        self._rows = torch.tensor(mine, device=rows.device)
        self.tokens = rows[self._rows, 0]
        self.spans = [(0, spans[row]) for row in mine]
        self.widths = [widths[row] for row in mine]
        self.targets = torch.cat([rows[row, 1, : widths[row]] for row in mine])
        self._home_widths = widths[self.rank * batch : (self.rank + 1) * batch]

    def return_home(self, logps: torch.Tensor) -> list[torch.Tensor]:
        """COLLECTIVE, in the backward too. Log-probs of the forwarded rows in, row after row; this rank's own rows'
        out, one tensor per row. Every rank joins with a graph, as the plan gives each one a row."""
        columns = torch.cat([torch.arange(width) for width in self.widths]).to(logps.device)
        slots_of = torch.repeat_interleave(self._rows, torch.tensor(self.widths, device=logps.device))
        slots = logps.new_zeros(self.ranks * self.batch * self.width, dtype=torch.float32)
        # Every slot has one writer, so the sum is a copy; its backward hands the writer the owner's gradient.
        slots = dist_nn.all_reduce(slots.index_copy(0, slots_of * self.width + columns, logps.float()))
        home = slots.view(self.ranks, self.batch, self.width)[self.rank]
        return [home[row, :width].to(logps.dtype) for row, width in enumerate(self._home_widths) if width]


def move_rows(
    input_ids: torch.Tensor, spans: list[tuple[int, int]], widths: list[int], targets: torch.Tensor, batch: int
) -> MovedRows | None:
    """COLLECTIVE over the default group. ``spans`` and ``widths`` are this rank's rows' real tokens and scored
    positions, ``targets`` their scored tokens row after row. ``None`` keeps every row at home: too little to save, or
    a short batch."""
    ranks = dist.get_world_size()
    lengths = torch.zeros(batch, 2, dtype=torch.long)
    lengths[: len(spans)] = torch.tensor([[hi - lo, width] for (lo, hi), width in zip(spans, widths, strict=True)])
    everyone = all_gather_cat(lengths.to(input_ids.device), 0, None, ranks).tolist()
    costs = [span for span, _ in everyone]
    plan = plan_pairs(costs, ranks)
    if plan is None:
        return None
    width = max(costs)
    rows = input_ids.new_zeros(batch, 2, width)
    for row, ((lo, hi), scored) in enumerate(zip(spans, targets.split(widths), strict=True)):
        rows[row, 0, : hi - lo] = input_ids[row, lo:hi]
        rows[row, 1, : scored.numel()] = scored
    return MovedRows(all_gather_cat(rows, 0, None, ranks), costs, [scored for _, scored in everyone], plan, batch)
