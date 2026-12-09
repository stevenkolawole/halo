"""Offline GRPO rows trained on the rank with room. The ranks meet in every gradient average, so the one with the longest
rows holds up the rest. A row's loss reads its own tokens and the step's denominator alone, so it can run anywhere."""

import torch
import torch.distributed as dist
import torch.nn.functional as F

from halo.runtime.collectives import all_gather_cat
from halo.trainers.preference.moved_pairs import plan_pairs

_PROMPT_PREFIX = "prompt_"


def move_rows(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """COLLECTIVE. :func:`moved_rows` without the lengths."""
    return moved_rows(batch)[0]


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
