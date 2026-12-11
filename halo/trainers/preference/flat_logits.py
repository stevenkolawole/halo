"""Log-probs and entropies of a flattened row's logits, scored where TRL reads them, without the padded plane.

A flattened forward returns logits only at the positions it scores, ``[N, V]``. TRL's preference losses read a padded
``[rows, width, V]`` plane: building one zero-fills it and scatters the ``N`` rows in, and TRL's log-softmax and entropy
then run over every padded position too. In its place the forward hands TRL a stand-in of shape ``[rows, width, 1]``
holding each position's mean logit (what TRL's ``logits/chosen`` and ``logits/rejected`` metrics read, as the mean of a
single value is that value). TRL's log-prob functions, rebound by ``TRLPreferenceMixin``, find the real logits behind the
stand-in here and score the ``N`` rows alone, then scatter the per-position results to ``[rows, width]``. Positions no
flattened row covers hold no answer token (the row mask zeroes them), so every value TRL sums is the one the padded plane
gives, from the same per-row arithmetic."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import NamedTuple

import torch

# data_ptr of a live stand-in -> the flattened logits behind it. Filled and cleared by ``scoring_flat_logits``.
_BEHIND: dict[int, _FlatLogits] = {}
_ACTIVE = [0]


class _FlatLogits(NamedTuple):
    logits: torch.Tensor  # [N, V], the forward's own output (with its graph)
    sequence: torch.Tensor  # [N] row of each position in TRL's padded plane
    column: torch.Tensor  # [N] column of each position
    last_column: int  # the largest of ``column``, read on the host; -1 with no position
    stand_in: torch.Tensor  # kept alive so its address is not reused while registered


@contextmanager
def scoring_flat_logits() -> Iterator[None]:
    """Stand-ins made inside the block resolve to their logits; all are forgotten when the outermost block exits."""
    _ACTIVE[0] += 1
    try:
        yield
    finally:
        _ACTIVE[0] -= 1
        if not _ACTIVE[0]:
            _BEHIND.clear()


def stand_in(
    logits: torch.Tensor, place: tuple[torch.Tensor, torch.Tensor], shape: tuple[int, int], last_column: int
) -> torch.Tensor:
    """``[rows, width, 1]`` holding each scored position's mean logit (detached), zero elsewhere. ``last_column`` is the
    largest column of ``place`` (-1 when it is empty), as the host knows it."""
    if not _ACTIVE[0]:
        raise RuntimeError("stand_in outside scoring_flat_logits: nothing would resolve or forget it.")
    sequence, column = place
    with torch.no_grad():
        means = logits.detach().mean(-1, keepdim=True)
        plane = means.new_zeros(*shape, 1).index_put_((sequence, column), means)
    _BEHIND[plane.data_ptr()] = _FlatLogits(logits, sequence, column, last_column, plane)
    return plane


def behind(logits: torch.Tensor) -> _FlatLogits | None:
    """The flattened logits behind a stand-in, or a view of one starting at its first position (TRL's
    ``logits[:, :-1, :]``); None for real logits."""
    if not _BEHIND or logits.dim() != 3 or logits.size(-1) != 1:
        return None
    return _BEHIND.get(logits.data_ptr())


def _scored(flat: _FlatLogits, width: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Logits, rows and columns of the positions inside TRL's ``width`` columns. The flattened row scores only positions
    followed by an answer token, so in practice all of them are inside, and no copy is made."""
    if flat.last_column < width:
        return flat.logits, flat.sequence, flat.column
    inside = flat.column < width
    return flat.logits[inside], flat.sequence[inside], flat.column[inside]


def _to_plane(values: torch.Tensor, sequence, column, rows: int, width: int, row_mask) -> torch.Tensor:
    plane = values.new_zeros(rows, width).index_put((sequence, column), values)
    return plane if row_mask is None else plane.masked_fill(row_mask == 0, 0.0)


def flat_logprobs(
    flat: _FlatLogits,
    index: torch.Tensor,
    row_mask: torch.Tensor | None,
    logprobs: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """``logprobs`` (TRL's ``[rows, width, V]`` form, here one row of the ``N`` scored positions) laid out as ``index``
    ``[rows, width]``."""
    rows, width = index.shape
    logits, sequence, column = _scored(flat, width)
    values = logprobs(logits.unsqueeze(0), index[sequence, column].unsqueeze(0)).squeeze(0)
    return _to_plane(values, sequence, column, rows, width, row_mask)


def flat_entropy(
    flat: _FlatLogits,
    shape: tuple[int, int],
    row_mask: torch.Tensor | None,
    entropy: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    rows, width = shape
    logits, sequence, column = _scored(flat, width)
    return _to_plane(entropy(logits), sequence, column, rows, width, row_mask)
