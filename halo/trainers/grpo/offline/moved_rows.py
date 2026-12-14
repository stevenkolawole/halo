"""Offline GRPO rows dealt across the ranks by length, in one of two ways. :func:`moved_rows` moves whole rows: the
ranks meet in every gradient average, so the one with the longest rows holds up the rest, and a row's loss reads its
own tokens and the step's denominator alone, so it can run anywhere. :func:`move_row_forwards` moves only the forward,
under expert parallelism, where the ranks meet in every MoE layer: rows that share a prompt move together, and each
row's log-probs go back to the rank that owns it, which computes its own loss."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn
import torch.nn.functional as F

from halo.runtime.collectives import all_gather_cat
from halo.trainers.grpo.packed_forward import to_device_without_sync
from halo.trainers.preference.moved_pairs import MIN_SHARE_SAVED, plan_pairs

_PROMPT_PREFIX = "prompt_"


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


def slot_index(order: list[int], widths: list[int], width: int) -> torch.Tensor:
    """Host int64: the flat ``[rows, width]`` slot of each scored position of the rows ``order`` names, row after row,
    row ``order[i]`` holding ``widths[i]`` positions from its first column."""
    columns = torch.cat([torch.arange(row_width) for row_width in widths])
    return torch.repeat_interleave(torch.tensor(order), torch.tensor(widths)) * width + columns


class MovedRowForwards:
    """The rows this rank forwards under one step's plan, and the way back for their log-probs. ``tokens``,
    ``widths``, ``prompts`` and ``targets`` follow the forwarded rows' order; ``groups`` index into it."""

    def __init__(self, rows: torch.Tensor, table: list[list[int]], units: list[list[int]], plan, batch: int):
        self.ranks, self.rank, self.batch = len(plan), dist.get_rank(), batch
        self.width = rows.size(-1)
        mine = [units[index] for index in plan[self.rank]]
        order = [row for unit in mine for row in unit]
        self.tokens = [rows[row, 0, : table[row][0]] for row in order]
        self.widths = [table[row][1] for row in order]
        self.prompts = [table[row][2] for row in order]
        self.targets = torch.cat([rows[row, 1, : table[row][1]] for row in order])
        place = {row: index for index, row in enumerate(order)}
        self.groups = [[place[row] for row in unit] for unit in mine]
        self._home_widths = [table[row][1] for row in range(self.rank * batch, (self.rank + 1) * batch)]
        self._slots = to_device_without_sync(slot_index(order, self.widths, self.width), rows.device)

    def return_home(self, logps: torch.Tensor) -> list[torch.Tensor]:
        """COLLECTIVE, in the backward too. Log-probs of the forwarded rows in, row after row; this rank's own rows'
        out, one tensor per row. Every rank joins with a graph, as the plan gives each one a unit."""
        slots = logps.new_zeros(self.ranks * self.batch * self.width, dtype=torch.float32)
        # Every slot has one writer, so the sum is a copy; its backward hands the writer the owner's gradient.
        slots = dist_nn.all_reduce(slots.index_copy(0, self._slots, logps.float()))
        home = slots.view(self.ranks, self.batch, self.width)[self.rank]
        return [home[row, :width].to(logps.dtype) for row, width in enumerate(self._home_widths) if width]


def move_row_forwards(
    input_ids: torch.Tensor,
    spans: list[tuple[int, int]],
    widths: list[int],
    prompts: list[int],
    targets: torch.Tensor,
    groups: list[list[int]],
    batch: int,
) -> MovedRowForwards | None:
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
    everyone = all_gather_cat(to_device_without_sync(table, input_ids.device), 0, None, ranks).tolist()
    by_first: dict[int, list[int]] = {}
    for row, (span, _, _, first) in enumerate(everyone):
        if span:
            by_first.setdefault(row // batch * batch + first - 1, []).append(row)
    units = [by_first[first] for first in sorted(by_first)]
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
    return MovedRowForwards(all_gather_cat(rows, 0, None, ranks), everyone, units, plan, batch)


def moved_rows(batch: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], list[tuple[int, int]]]:
    """COLLECTIVE over the default group, whose ranks hold equally many rows. The collated ``batch`` with the rows this
    rank trains in place of its own, or ``batch`` itself where moving saves too little, and each of its rows' real
    ``(prompt, completion)`` token counts on the host. One host read."""
    ranks = dist.get_world_size()
    masks = batch["prompt_attention_mask"], batch["completion_attention_mask"]
    lengths = all_gather_cat(torch.stack([mask.sum(dim=1) for mask in masks], dim=1), 0, None, ranks).tolist()
    plan = plan_pairs([prompt + completion for prompt, completion in lengths], ranks)
    if plan is None:
        own = masks[0].size(0)
        start = dist.get_rank() * own
        return batch, [tuple(row) for row in lengths[start : start + own]]
    mine = plan[dist.get_rank()]
    # An empty completion is collated as one masked token.
    prompt_width, completion_width = (max(1, *column) for column in zip(*lengths, strict=True))
    kept_prompt, kept_completion = (max(1, *(lengths[row][side] for row in mine)) for side in (0, 1))
    rows = torch.tensor(mine, device=masks[0].device)
    moved = {}
    for name, value in batch.items():
        is_prompt = name.startswith(_PROMPT_PREFIX)
        if value.dim() == 2:
            missing = (prompt_width if is_prompt else completion_width) - value.size(1)
            value = F.pad(value, (missing, 0) if is_prompt else (0, missing))
        value = all_gather_cat(value, 0, None, ranks)[rows]
        if value.dim() == 2:
            value = value[:, prompt_width - kept_prompt :] if is_prompt else value[:, :kept_completion]
        moved[name] = value
    return moved, [tuple(lengths[row]) for row in mine]
