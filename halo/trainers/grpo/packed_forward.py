"""The flattened varlen input of a packed GRPO micro-batch: its rows concatenated into one ``[1, N]`` sequence whose
positions restart per row, the document markers the family's mixers read, and the hidden positions each row scores."""

from typing import NamedTuple

import torch
from accelerate.utils import recursively_apply

from halo.models.attention.tree_plan import TREE_ATTENTION_KEY, build_prefix_attention_plan
from halo.models.segment_markers import SegmentMarkers, packed_row_segment_kwargs


class PackedRows(NamedTuple):
    """``input_ids`` and ``position_ids`` are ``[1, N]``; ``kwargs`` the markers to forward beside them (empty for one
    document, which runs as the per-row path does); ``hidden_index`` the flat positions whose hidden states predict each
    row's real completion tokens, row after row."""

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    kwargs: dict
    hidden_index: torch.Tensor


def to_device_without_sync(data, device: torch.device):
    """``data``'s host tensors, nested in dicts, lists and tuples, on ``device``, each tensor copied once however often it
    appears. To a GPU they go through pinned memory without blocking: a blocking copy, or one from pageable memory, waits
    for every kernel queued before it."""
    moved: dict[int, torch.Tensor] = {}

    def move(tensor: torch.Tensor) -> torch.Tensor:
        if id(tensor) not in moved:
            pinned = device.type == "cuda" and tensor.device.type == "cpu"
            moved[id(tensor)] = (tensor.pin_memory() if pinned else tensor).to(device, non_blocking=pinned)
        return moved[id(tensor)]

    return recursively_apply(move, data)


def build_packed_rows(
    input_ids: torch.Tensor,
    spans: list[tuple[int, int]],
    widths: list[int],
    markers: SegmentMarkers,
) -> PackedRows:
    """Rows ``input_ids[i, lo:hi]`` for ``(lo, hi)`` in ``spans``, flattened. ``widths[i]`` is how many trailing
    positions row ``i`` scores (the per-row path's ``hidden[:, :-1][:, -width:]``), so its hidden positions are the
    ``width`` before its last token."""
    row_width = input_ids.size(1)
    lengths = [hi - lo for lo, hi in spans]
    ends = torch.tensor(lengths).cumsum(0).tolist()
    source = torch.cat([torch.arange(i * row_width + lo, i * row_width + hi) for i, (lo, hi) in enumerate(spans)])
    positions = torch.cat([torch.arange(length) for length in lengths]).unsqueeze(0)
    hidden_index = torch.cat([torch.arange(end - 1 - width, end - 1) for end, width in zip(ends, widths, strict=True)])
    kwargs = packed_row_segment_kwargs(positions, markers)
    source, positions, kwargs, hidden_index = to_device_without_sync(
        (source, positions, kwargs, hidden_index), input_ids.device
    )
    return PackedRows(input_ids.reshape(-1)[source].unsqueeze(0), positions, kwargs, hidden_index)


class SharedPromptRows(NamedTuple):
    """:class:`PackedRows` of rows whose groups read one copy of their prompt, with ``prompt_weights``, the number of
    rows each forwarded token serves, for the expert load."""

    rows: PackedRows
    prompt_weights: torch.Tensor


def group_shared_prompts(
    input_ids: torch.Tensor, spans: list[tuple[int, int]], completions: list[int]
) -> list[list[int]]:
    """Rows of ``input_ids`` grouped by identical prompt, each group in row order. A row shares only with a prompt of at
    least 2 tokens and a completion of at least 1, so its own part starts at its prompt's last token. One host read."""
    rows = input_ids.cpu()
    groups: dict[tuple, list[int]] = {}
    for row, ((lo, hi), completion) in enumerate(zip(spans, completions, strict=True)):
        prompt = hi - lo - completion
        key = tuple(rows[row, lo : lo + prompt].tolist()) if prompt >= 2 and completion >= 1 else (row,)
        groups.setdefault(key, []).append(row)
    return sorted(groups.values())


def build_shared_prompt_rows(
    tokens: list[torch.Tensor],
    widths: list[int],
    prompts: list[int],
    groups: list[list[int]],
    *,
    sliding_window: int | None,
) -> SharedPromptRows:
    """Rows ``tokens`` (each row's real tokens, prompt first) flattened so each of ``groups`` forwards its prompt once:
    its first row runs whole, every other one from its prompt's last token on, reading the rest of the prompt in the
    first row through tree attention. Positions are each token's place in its own row, so a row scores as alone.
    ``widths`` as in :func:`build_packed_rows`; the hidden positions follow row order."""
    pieces, positions, lengths, prefixes, hidden = [], [], [], [], [None] * len(tokens)
    start = 0
    for group in groups:
        first = start
        for row in group:
            shared = prompts[row] - 1 if row != group[0] else 0
            piece = tokens[row][shared:]
            pieces.append(piece)
            positions.append(torch.arange(shared, shared + piece.numel()))
            lengths.append(piece.numel())
            prefixes.append((first, shared))
            hidden[row] = torch.arange(start + piece.numel() - 1 - widths[row], start + piece.numel() - 1)
            start += piece.numel()
    plan, positions, hidden = to_device_without_sync(
        (
            build_prefix_attention_plan(lengths, prefixes, sliding_window=sliding_window),
            torch.cat(positions).unsqueeze(0),
            torch.cat(hidden),
        ),
        tokens[0].device,
    )
    return SharedPromptRows(
        PackedRows(torch.cat(pieces).unsqueeze(0), positions, {TREE_ATTENTION_KEY: plan}, hidden), plan["leaf_count"]
    )
