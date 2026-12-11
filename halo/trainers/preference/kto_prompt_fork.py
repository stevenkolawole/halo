"""KTO's prompt fork. KL row j holds prompt j with answer j-1, and prompt j is answer row j's, so neither model needs to
forward it twice: the reference runs answer row j and KL row j from one copy of the prompt, on a tree of two levels, and
the policy's KL rows, which take no gradient, resume from the prompt states its answer forward records. Rows are read
off the host copy of the step's layout. Off by default; ``HALO_KTO_PROMPT_FORK`` turns it on."""

from __future__ import annotations

from typing import Literal, NamedTuple, cast, get_args

import numpy as np
import torch
import torch.nn.functional as F
from accelerate.utils import send_to_device

from halo.env import env_str
from halo.models.attention.prompt_states import PromptStates
from halo.models.attention.tree_plan import (
    TREE_ATTENTION_KEY,
    NodeTable,
    build_tree_attention_plan,
    prefix_tree_tokens,
)

PROMPT_FORK_ENV = "HALO_KTO_PROMPT_FORK"
PromptForkMode = Literal["off", "reference", "both"]


def resolve_prompt_fork_mode() -> PromptForkMode:
    """Unset or ``0`` means ``off``; ``1`` means ``both``. ``reference`` forks the reference's prompts only."""
    given = env_str(PROMPT_FORK_ENV)
    mode = {None: "off", "": "off", "0": "off", "1": "both"}.get(given, given)
    if mode not in get_args(PromptForkMode):
        raise ValueError(f"{PROMPT_FORK_ENV}={mode!r} is none of {(*get_args(PromptForkMode), '0', '1')}.")
    return cast(PromptForkMode, mode)


class RowSet(NamedTuple):
    """One set of rows flushed left, read on the host: each row's tokens, where its cut answer row starts (its prompt
    but the last token), and the flat index (``row * width + column``) of each scored position in TRL's order."""

    lengths: list[int]
    starts: list[int]
    scored: np.ndarray
    width: int


def resolve_kl_prompts(answers: RowSet, kl: RowSet, same: list[bool]) -> list[int]:
    """Per KL row, the answer row whose prompt it continues, or -1. TRL builds KL row j from prompt j, but a row cut at
    ``max_length`` may lose another part of it; ``same`` is the device's verdict that both hold the same prompt."""
    return [row if same[row] and core and core == kl.starts[row] else -1 for row, core in enumerate(answers.starts)]


def fork_row_prompts(
    cores: list[int], lengths: list[int], width: int, parents: list[int], *, plan_options: dict
) -> tuple[torch.Tensor, dict]:
    """A tree of two levels over rows flushed left, ``width`` wide: each prompt once and each row that continues it
    under it. Row ``r`` holds its prompt and then its answer; ``cores[r]`` is its prompt but the last token, and
    ``parents[r]`` the row whose prompt it continues (``r`` itself when it runs its own). The caller vouches that a row
    and its parent hold the same core. Returns the forwarded tokens, as indices into the flattened rows, and the plan."""
    starts, sizes, links, node_of = [], [], [], {}
    for row in sorted(range(len(cores)), key=lambda row: (parents[row], row != parents[row], row)):
        owner = parents[row]
        if owner == row and cores[row]:
            node_of[row] = len(starts)
            starts.append(row * width)
            sizes.append(cores[row])
            links.append(-1)
        if lengths[row] > cores[row]:
            starts.append(row * width + cores[row])
            sizes.append(lengths[row] - cores[row])
            links.append(node_of.get(owner, -1))
    table = NodeTable(*(np.asarray(column, dtype=np.int64) for column in (starts, sizes, links)))
    tokens, table = prefix_tree_tokens(table)
    return tokens, build_tree_attention_plan(table, full_form="gather", **plan_options)


def build_forked_reference_row(
    answers: RowSet,
    kl: RowSet,
    prompts: list[int],
    input_ids: tuple[torch.Tensor, torch.Tensor],
    *,
    plan_options: dict,
) -> tuple[dict, int]:
    """The reference's one forward over both sets: answer row j, then KL row j from the same prompt where ``prompts[j]``
    is set. Its logits come at the answers' scored positions, then the KL rows'; returns the forward's kwargs and the
    answers' count of them."""
    rows, width = len(answers.lengths), max(answers.width, kl.width)
    cores = answers.starts + kl.starts
    parents = [*range(rows), *(prompt if prompt >= 0 else rows + row for row, prompt in enumerate(prompts))]
    tokens, plan = fork_row_prompts(cores, answers.lengths + kl.lengths, width, parents, plan_options=plan_options)
    place = np.full(2 * rows * width, -1, dtype=np.int64)
    place[tokens.numpy()] = np.arange(len(tokens))
    scored = [
        place[(offset + one.scored // one.width) * width + one.scored % one.width]
        for offset, one in ((0, answers), (rows, kl))
    ]
    if any((positions < 0).any() for positions in scored):
        raise RuntimeError("The forked reference row leaves out a scored position: a row's prompt core ran past it.")
    device = input_ids[0].device
    stacked = torch.cat([F.pad(ids, (0, width - ids.size(1))) for ids in input_ids])
    tokens = tokens.to(device, non_blocking=True)
    row = {
        "input_ids": stacked.flatten()[tokens].unsqueeze(0),
        "position_ids": (tokens % width).unsqueeze(0),
        "logits_to_keep": torch.from_numpy(np.concatenate(scored)).to(device, non_blocking=True),
        TREE_ATTENTION_KEY: send_to_device(plan, device, non_blocking=True),
    }
    return row, len(scored[0])


def build_prompt_states(answers: RowSet, *, conv_kernel: int | None, device: torch.device) -> PromptStates:
    """What the policy's answer forward records: its flattened row holds each row's tokens in order."""
    row_starts = np.concatenate([[0], np.cumsum(answers.lengths)[:-1]]).astype(np.int64).tolist()
    return PromptStates(answers.starts, row_starts, conv_kernel=conv_kernel, device=device)


def build_kl_resume_row(
    states: PromptStates, kl: RowSet, prompts: list[int], input_ids: torch.Tensor, *, sliding_window: int | None
) -> dict:
    """The policy's KL forward: each KL row from the end of its prompt, which ``states`` recorded, or whole where it
    continues none. Its logits come at the KL rows' scored positions in TRL's order."""
    begins = [kl.starts[row] if prompt >= 0 else 0 for row, prompt in enumerate(prompts)]
    lengths = [length - begin for length, begin in zip(kl.lengths, begins, strict=True)]
    offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)
    tokens = torch.from_numpy(
        np.concatenate(
            [
                row * kl.width + np.arange(begin, begin + n)
                for row, (begin, n) in enumerate(zip(begins, lengths, strict=True))
            ]
        )
    )
    rows, columns = kl.scored // kl.width, kl.scored % kl.width
    scored = offsets[rows] + columns - np.asarray(begins, dtype=np.int64)[rows]
    device = input_ids.device
    plan = states.resume_plan(prompts, lengths, sliding_window=sliding_window)
    tokens = tokens.to(device, non_blocking=True)
    return {
        "input_ids": input_ids.flatten()[tokens].unsqueeze(0),
        "position_ids": (tokens % kl.width).unsqueeze(0),
        "logits_to_keep": torch.from_numpy(scored).to(device, non_blocking=True),
        TREE_ATTENTION_KEY: send_to_device(plan, device, non_blocking=True),
    }
