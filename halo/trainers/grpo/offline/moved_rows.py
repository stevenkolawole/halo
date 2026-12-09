"""Offline GRPO rows forwarded on the rank with room. Under expert parallelism the ranks meet in every MoE layer, so the
rank holding the most tokens holds up the rest. Rows that share a prompt move together. Only the forward moves: each
row's log-probs go back to the rank that owns it, which computes its own loss."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn

from halo.runtime.collectives import all_gather_cat

# A plan that takes a smaller share off the slowest rank's tokens is not worth its collectives.
MIN_SHARE_SAVED = 0.05


def plan_units(costs: list[int], homes: list[int], ranks: int) -> list[list[int]] | None:
    """Per rank, the units it forwards: longest first, each to the least loaded rank. ``None`` keeps every unit at
    home: fewer units than ranks, or too little to save."""
    if len(costs) < ranks:
        return None
    load, plan = [0] * ranks, [[] for _ in range(ranks)]
    for unit in sorted(range(len(costs)), key=lambda unit: -costs[unit]):
        rank = load.index(min(load))
        load[rank] += costs[unit]
        plan[rank].append(unit)
    home_load = [0] * ranks
    for cost, home in zip(costs, homes, strict=True):
        home_load[home] += cost
    return None if max(load) > (1 - MIN_SHARE_SAVED) * max(home_load) else plan


class MovedRows:
    """The rows this rank forwards under one step's plan, and the way back for their log-probs. ``tokens``,
    ``widths``, ``prompts`` and ``targets`` follow the forwarded rows' order; ``groups`` index into it."""

    def __init__(self, rows: torch.Tensor, table: list[list[int]], units: list[list[int]], plan, batch: int):
        self.ranks, self.rank, self.batch = len(plan), dist.get_rank(), batch
        self.width = rows.size(-1)
        mine = [units[index] for index in plan[self.rank]]
        order = [row for unit in mine for row in unit]
        self._rows = torch.tensor(order, device=rows.device)
        self.tokens = [rows[row, 0, : table[row][0]] for row in order]
        self.widths = [table[row][1] for row in order]
        self.prompts = [table[row][2] for row in order]
        self.targets = torch.cat([rows[row, 1, : table[row][1]] for row in order])
        place = {row: index for index, row in enumerate(order)}
        self.groups = [[place[row] for row in unit] for unit in mine]
        self._home_widths = [table[row][1] for row in range(self.rank * batch, (self.rank + 1) * batch)]

    def return_home(self, logps: torch.Tensor) -> list[torch.Tensor]:
        """COLLECTIVE, in the backward too. Log-probs of the forwarded rows in, row after row; this rank's own rows'
        out, one tensor per row. Every rank joins with a graph, as the plan gives each one a unit."""
        columns = torch.cat([torch.arange(width) for width in self.widths]).to(logps.device)
        slots_of = torch.repeat_interleave(self._rows, torch.tensor(self.widths, device=logps.device))
        slots = logps.new_zeros(self.ranks * self.batch * self.width, dtype=torch.float32)
        # Every slot has one writer, so the sum is a copy; its backward hands the writer the owner's gradient.
        slots = dist_nn.all_reduce(slots.index_copy(0, slots_of * self.width + columns, logps.float()))
        home = slots.view(self.ranks, self.batch, self.width)[self.rank]
        return [home[row, :width].to(logps.dtype) for row, width in enumerate(self._home_widths) if width]


def move_rows(
    input_ids: torch.Tensor,
    spans: list[tuple[int, int]],
    widths: list[int],
    prompts: list[int],
    targets: torch.Tensor,
    groups: list[list[int]],
    batch: int,
) -> MovedRows | None:
    """COLLECTIVE over the default group. This rank's rows: real tokens (``spans``), scored positions (``widths``),
    prompt lengths, scored tokens row after row, and the groups that share a prompt (one row each where none do).
    ``None`` keeps every row at home."""
    ranks = dist.get_world_size()
    leader = {row: group[0] for group in groups for row in group}
    table = torch.zeros(batch, 4, dtype=torch.long)
    if spans:
        table[: len(spans)] = torch.tensor(
            [
                [hi - lo, width, prompt, leader[row] + 1]
                for row, ((lo, hi), width, prompt) in enumerate(zip(spans, widths, prompts, strict=True))
            ]
        )
    everyone = all_gather_cat(table.to(input_ids.device), 0, None, ranks).tolist()
    units: dict[int, list[int]] = {}
    for row, (span, _, _, first) in enumerate(everyone):
        if span:
            units.setdefault(row // batch * batch + first - 1, []).append(row)
    units = [units[first] for first in sorted(units)]
    # A row after its group's first forwards only its own part, from its prompt's last token on.
    costs = [sum(everyone[row][0] - (everyone[row][2] - 1) * (row != unit[0]) for row in unit) for unit in units]
    plan = plan_units(costs, [unit[0] // batch for unit in units], ranks)
    if plan is None:
        return None
    width = max(span for span, *_ in everyone)
    rows = input_ids.new_zeros(batch, 2, width)
    for row, ((lo, hi), scored) in enumerate(zip(spans, targets.split(widths), strict=True)):
        rows[row, 0, : hi - lo] = input_ids[row, lo:hi]
        rows[row, 1, : scored.numel()] = scored
    return MovedRows(all_gather_cat(rows, 0, None, ranks), everyone, units, plan, batch)
