"""Chunked log-probs and cross-entropy sums over a logits plane, in at least fp32, and their next-token label math.
Whole, the fp32 upcast and the ``log_softmax`` output saved for backward are two fp32 planes, ~26 GB at ``V=201088``,
``S=8192``. The hidden-state form is :mod:`halo.kernels.head_logprobs`."""

import functools
from collections.abc import Callable, Iterator
from enum import Enum

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from halo.kernels.fused_logprobs import fused_logprobs, fused_logprobs_apply

# fp32 elements per chunk of a [tokens, V] plane, as a fixed row count would scale the held state with the vocabulary.
# 128M elements = 512 MB fp32, i.e. 4096 rows at V=32k.
LOGIT_CHUNK_ELEMENTS = 128 * 1024 * 1024

LABEL_IGNORE_INDEX = -100


def logit_chunk_rows(vocab_size: int) -> int:
    return max(1, LOGIT_CHUNK_ELEMENTS // max(vocab_size, 1))


def at_least_fp32(logits: torch.Tensor) -> torch.Tensor:
    return logits.to(torch.promote_types(logits.dtype, torch.float32))


def checkpointed_chunks(
    fn: Callable[..., torch.Tensor], *tensors: torch.Tensor, chunk_rows: int
) -> Iterator[torch.Tensor]:
    """Each chunk under a non-reentrant checkpoint, so backward holds no chunk's fp32 state. One ``split`` per input,
    as its backward concatenates gradients once; a slice per chunk zero-fills a whole-input gradient each time."""
    for chunk in zip(*(tensor.split(chunk_rows) for tensor in tensors), strict=True):
        yield checkpoint(fn, *chunk, use_reentrant=False)


def map_token_chunks(fn: Callable[..., torch.Tensor], *tensors: torch.Tensor) -> torch.Tensor:
    """``fn`` over aligned ``[T, ...]`` or ``[B, T, ...]`` tensors, the first a logits plane whose width sizes the
    chunks. Rows go one sequence at a time, so a non-contiguous ``logits[..., :-1, :]`` is never copied whole."""
    first = tensors[0]
    if first.dim() == 2:
        chunk_rows = logit_chunk_rows(first.size(-1))
        return torch.cat(list(checkpointed_chunks(fn, *tensors, chunk_rows=chunk_rows)))
    if first.size(0) == 0:
        # One empty chunk keeps the result's dtype.
        return map_token_chunks(fn, *(tensor.flatten(0, 1) for tensor in tensors)).view(first.shape[:2])
    return torch.stack([map_token_chunks(fn, *row) for row in zip(*tensors, strict=True)])


def chunked_token_sum(
    fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    rows: torch.Tensor,
    flat_labels: torch.Tensor,
    chunk_rows: int,
) -> torch.Tensor:
    """Accumulated in at least fp32 (an fp64 chunk result widens the sum). A single chunk needs no checkpoint."""
    total = rows.new_zeros((), dtype=torch.float32)
    if flat_labels.numel() <= chunk_rows:
        return total + fn(rows, flat_labels)
    for value in checkpointed_chunks(fn, rows, flat_labels, chunk_rows=chunk_rows):
        total = total + value
    return total


def cross_entropy_sum(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(at_least_fp32(logits), labels, ignore_index=LABEL_IGNORE_INDEX, reduction="sum")


def _logprob_chunk(chunk_logits: torch.Tensor, chunk_labels: torch.Tensor) -> torch.Tensor:
    logps = torch.log_softmax(at_least_fp32(chunk_logits), dim=-1)
    return logps.gather(-1, chunk_labels.unsqueeze(-1)).squeeze(-1)


_QUACK_OFF: list[bool] = []  # set once quack's kernel failed to build on an sm_120 card


@functools.cache
def _quack_cross_entropy() -> Callable[..., torch.Tensor] | None:
    """quack's CuTe DSL cross-entropy (quack-kernels, in both Halo images), or None where it cannot run."""
    # Hopper and Blackwell: on one B200 (sm_100) and one B300 (sm_103) in halo:blackwell-1.3.0 the kernel built and matched
    # float32 torch at Gemma 4's and Qwen3.5's vocabularies (log-probs within 2e-6, logits' gradient within 0.3%). On the RTX
    # PRO 6000 (sm_120) a kernel that does not build falls back to torch's path (_quack_logprobs).
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (9, 10, 12):
        return None
    try:
        from quack.cross_entropy import cross_entropy  # noqa: PLC0415 (optional, CUDA only)
    except ImportError:
        return None
    return cross_entropy


def _quack_logprobs(logits: torch.Tensor, index: torch.Tensor) -> torch.Tensor | None:
    """Log-probs from quack's fused cross-entropy, one ``[T, V]`` row at a time: forward reads the bf16 logits once and
    saves only their log-sum-exp, and backward writes the logits' gradient in one pass, so no fp32 plane is built or
    recomputed. None when the logits are off a Hopper or Blackwell GPU, not 16-bit floats (a float32 reference keeps torch's
    path), or not unit-stride."""
    cross_entropy = _quack_cross_entropy() if logits.is_cuda and not _QUACK_OFF else None
    if (
        cross_entropy is None
        or logits.dtype not in (torch.bfloat16, torch.float16)
        or logits.stride(-1) != 1
        or logits.size(-1) % 8
        or logits.numel() == 0
    ):
        return None
    rows = [logits] if logits.dim() == 2 else list(logits)
    targets = [index] if logits.dim() == 2 else list(index)
    try:
        logps = [
            -cross_entropy(row, target.long(), reduction="none") for row, target in zip(rows, targets, strict=True)
        ]
    except Exception:  # noqa: BLE001 (a kernel that does not build here: torch's path, from now on)
        if torch.cuda.get_device_capability()[0] != 12:
            raise
        _quack_cross_entropy.cache_clear()
        _QUACK_OFF.append(True)
        return None
    return logps[0] if logits.dim() == 2 else torch.stack(logps)


class LogprobKernel(Enum):
    """The kernel :func:`selective_logprobs` reads a 16-bit CUDA logits plane with; each falls back to ``CHUNKED``
    where it cannot run. ``QUACK``: quack's fused cross-entropy, one row at a time. ``TRITON``: the two passes of
    :mod:`halo.kernels.fused_logprobs`. ``CHUNKED``: the fp32 ``log_softmax`` of :func:`map_token_chunks`."""

    CHUNKED = "chunked"
    QUACK = "quack"
    TRITON = "triton"


def _fused_kernel_logprobs(logits: torch.Tensor, index: torch.Tensor, kernel: LogprobKernel) -> torch.Tensor | None:
    if kernel is LogprobKernel.QUACK:
        return _quack_logprobs(logits, index)
    if kernel is LogprobKernel.TRITON and fused_logprobs_apply(logits):
        batch, length, vocab = logits.shape
        return fused_logprobs(logits.view(batch * length, vocab), index.reshape(-1)).view(batch, length)
    return None


def selective_logprobs(
    logits: torch.Tensor,
    index: torch.Tensor,
    row_mask: torch.Tensor | None = None,
    *,
    kernel: LogprobKernel = LogprobKernel.CHUNKED,
) -> torch.Tensor:
    """``[B, T]`` log-probs of ``index`` under aligned ``[B, T, V]`` logits. TRL's ``selective_log_softmax`` contract
    minus its bf16 branch, which returns bf16 log-probs; a ``row_mask`` zero yields a zero log-prob. ``kernel`` is the
    family's (``ModelCapabilities.answer_logprob_kernel``)."""
    if logits.dim() != 3 or index.shape != logits.shape[:-1]:
        raise ValueError(
            f"selective_logprobs takes [B, T, V] logits and one index per position ([B, T]), got "
            f"logits {tuple(logits.shape)} and index {tuple(index.shape)}."
        )
    if row_mask is not None and row_mask.shape != index.shape:
        raise ValueError(f"row_mask {tuple(row_mask.shape)} must match index {tuple(index.shape)}.")
    logps = _fused_kernel_logprobs(logits, index, kernel)
    if logps is None:
        logps = map_token_chunks(_logprob_chunk, logits, index)
    return logps if row_mask is None else logps.masked_fill(row_mask == 0, 0.0)


def warm_selective_logprobs(kernel: LogprobKernel, device: torch.device, vocab: int) -> None:
    """Compile ``kernel``'s forward and backward at the model's vocabulary before the first step, rank-local."""
    if kernel is LogprobKernel.CHUNKED or device.type != "cuda":
        return
    logits = torch.zeros((1, 2, vocab), device=device, dtype=torch.bfloat16, requires_grad=True)
    index = torch.zeros((1, 2), device=device, dtype=torch.long)
    with torch.enable_grad():
        torch.autograd.grad(selective_logprobs(logits, index, kernel=kernel).sum(), logits)


def shift_labels_left(labels: torch.Tensor) -> torch.Tensor:
    """Slicing the logits instead would turn the caller's ``reshape`` view into a ``[B, S, V]`` copy."""
    shifted = torch.full_like(labels, LABEL_IGNORE_INDEX)
    shifted[:, :-1] = labels[:, 1:]
    return shifted


def next_token_targets(labels: torch.Tensor, start: int = 0, length: int | None = None) -> torch.Tensor:
    return shift_labels_left(labels)[:, start : None if length is None else start + length]


def next_token_logprobs(
    logits: torch.Tensor, labels: torch.Tensor, start: int = 0, *, kernel: LogprobKernel = LogprobKernel.CHUNKED
) -> tuple[torch.Tensor, torch.Tensor]:
    """Log-prob each position of ``logits`` gives its next token in ``labels``, plus the non-ignored mask. ``logits``
    starts at ``start`` of the full labels, so a CP rank's last position scores against the next chunk's first token.
    Ignored positions carry the finite log-prob of label 0, so clamp or reweight before masking."""
    if logits.size(0) != labels.size(0) or start < 0 or start + logits.size(1) > labels.size(1):
        raise ValueError(
            f"logits {tuple(logits.shape[:2])} at start={start} do not lie inside labels "
            f"{tuple(labels.shape)}: the rows must match and positions [start, start + "
            f"{logits.size(1)}) must fall within the labels' {labels.size(1)}."
        )
    targets = next_token_targets(labels, start, logits.size(1))
    mask = targets != LABEL_IGNORE_INDEX
    return selective_logprobs(logits, targets.masked_fill(~mask, 0), kernel=kernel), mask


def token_logprobs(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The final position is dropped here, as slicing it off the logits would rebuild a full plane in backward."""
    logps, mask = next_token_logprobs(logits, labels)
    return logps[:, :-1], mask[:, :-1]


def sequence_logprobs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    logps, mask = token_logprobs(logits, labels)
    return (logps * mask).sum(dim=-1)


def loss_token_counts_per_row(labels: torch.Tensor) -> torch.Tensor:
    """Raw labels lose position 0 to the next-token shift, so an unshifted count mis-scales a token-normalized loss."""
    return (labels[:, 1:] != LABEL_IGNORE_INDEX).sum(dim=-1)
