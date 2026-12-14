"""The ``sdpa_flex_sliding`` attention: masked causal layers on compiled FlexAttention, wide-head global layers on
matmul attention or, on packed rows past its budget, mem-efficient attention per document; the rest on ``sdpa``. A tree
row's calls read the keys its plan gathers for each query's path, on the same kernels."""

from __future__ import annotations

import functools
import logging

import torch
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag
from halo.kernels.fp32_matmul import bmm_fp32, to_autocast_dtype
from halo.kernels.wide_tree_attention import every_key_tile, folded_tree_attention, key_ranges
from halo.log import warn_once
from halo.models.attention.backend_setup import register_tree_kernel_warmup
from halo.models.attention.gpt_oss_sinks import uses_gpt_oss_sinks
from halo.models.attention.layout import AttentionCall, attention_call, attention_calls, has_sliding_window_layers
from halo.models.attention.selection import (
    FLASH_MAX_HEAD_DIM,
    declared_model_class,
    effective_attn_implementation,
    has_attention_logit_softcap,
    has_head_dim_beyond_flash,
)
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY, GatherTokens, build_prefix_attention_plan

logger = logging.getLogger(__name__)

SDPA_FLEX_SLIDING = "sdpa_flex_sliding"

# A call carrying any of these keeps SDPA.
_SDPA_ONLY_KWARGS = ("s_aux", "softcap", "position_bias")

# Saved for backward per score: the fp32 softmax output and the 16-bit weights.
_SAVED_BYTES_PER_SCORE = 6
# 16 heads at 4,096 tokens per row; past it a global layer moves to mem-efficient SDPA.
MATMUL_GLOBAL_BUDGET_BYTES = 2 * 2**30
# Keys per row of the matmul path's scores, a multiple of which keeps every operand's row stride 16-byte aligned: an
# unaligned stride sends cuBLAS to its align1 kernels (on B200 the SM75 CUTLASS fallback, 60 ms a Gemma 4 step).
_SCORE_KEY_ALIGNMENT = 8

# Tuned on Gemma 4's head_dim-256 sliding layers on SM100 (compute capability 10.x). A length-dependent choice would be
# a guard the compiled kernel recompiles on.
_SM100_SLIDING_KERNEL_OPTIONS = {
    "BLOCK_M": 128,
    "BLOCK_N": 64,
    "BLOCK_M1": 32,
    "BLOCK_N1": 64,
    "BLOCK_M2": 64,
    "BLOCK_N2": 32,
    "num_warps": 8,
    "num_stages": 2,
}
# The 99 KiB of shared memory per block of compute capability 8.6, 8.9 and 12.x, which neither SM100's tiles nor
# FlexAttention's defaults fit at head_dim 256; these do: torch's own SM120 forward tiles and a 32-wide backward.
_COMPACT_SHARED_MEMORY_BYTES = 99 * 1024
_COMPACT_SLIDING_KERNEL_OPTIONS = {
    "BLOCK_M": 32,
    "BLOCK_N": 64,
    "fwd_num_warps": 4,
    "fwd_num_stages": 2,
    "BLOCK_M1": 32,
    "BLOCK_N1": 32,
    "BLOCK_M2": 32,
    "BLOCK_N2": 32,
    "bwd_num_warps": 8,
    "bwd_num_stages": 2,
}
_TUNED_HEAD_DIM = 256
# Gemma 4's 512-wide global heads on a tree row on SM90: the fastest of four tilings that fit 227 KiB per block, 1.71
# times the matmul path and 1.48 times mem-efficient SDPA per layer on one H200 (docs: Gemma 4 page).
_WIDE_HEAD_DIM = 512
_SM90_WIDE_KERNEL_OPTIONS = {
    "BLOCK_M": 64,
    "BLOCK_N": 64,
    "BLOCK_M1": 32,
    "BLOCK_N1": 32,
    "BLOCK_M2": 32,
    "BLOCK_N2": 32,
    "num_warps": 8,
    "num_stages": 1,
}

# GPUs whose global tree calls run the wide tiles: SM90 only (measured). On a B200 the compiled kernel failed with
# "misaligned address" at 3,500 tokens, a sticky CUDA error no fallback survives (Modal B200, 10 December), so SM100
# and SM103 keep the matmul path with keys padded to a multiple of 8. A capability added here is warmed first, and a
# failed compile sends its calls back to matmul.
_WIDE_TREE_CAPABILITIES = (9,)
_wide_tree_failed = False

# FlexAttention's block-sparsity tile.
_TILE = 128
# The narrowest query/key or value head Inductor's FlexAttention kernel takes (``tl.dot``'s minimum); a narrower
# one keeps SDPA, as a head wider than FLASH_MAX_HEAD_DIM does.
FLEX_MIN_HEAD_DIM = 16
# Query rows of a dense mask reduced to key runs per pass, to bound the temporaries.
_INTERVAL_ROWS = 256

# On the dense mask (empty for a mask SDPA serves), so every layer of a forward shares them and they are freed with it.
_BLOCK_MASKS_ATTR = "_flex_sliding_block_masks"
_DOCUMENTS_ATTR = "_flex_sliding_documents"
# On a tree plan part's key index, keyed by window, for the same reason.
_TREE_MASKS_ATTR = "_flex_sliding_tree_masks"
# ``custom_mask_type`` of the mem-efficient kernel: causal from each document's first query and key, or with each
# sequence's last query aligned to its last key, as a tree row's queries follow the path keys gathered in front of them.
_CAUSAL_FROM_TOP_LEFT = 1
_CAUSAL_FROM_BOTTOM_RIGHT = 2

# Every call has one shape family per attention signature (one padded row, a block mask, autocast off, all
# inputs requiring grad or none), so it compiles twice, a training and a forward-only graph, both at warm-up.
_compiled_flex = torch.compile(flex_attention, dynamic=True)

# The deterministic-algorithms mode the warm-up compiled under, ``None`` in a process that ran none.
_warmed_deterministic: bool | None = None

_warned_unwarmed_calls: set[tuple] = set()


def _pad_to_tile(length: int) -> int:
    return -length % _TILE


def key_intervals(allowed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Per query, the first and last key of a boolean ``[Q, K]`` mask as int32 ``[Q]`` tensors (an empty row gets
    ``first = K``, ``last = -1``), or ``None`` when some query's keys are not one contiguous run."""
    q_len, kv_len = allowed.shape
    first = torch.empty(q_len, dtype=torch.int32, device=allowed.device)
    last = torch.empty_like(first)
    contiguous = torch.ones((), dtype=torch.bool, device=allowed.device)
    for start in range(0, q_len, _INTERVAL_ROWS):
        rows = allowed[start : start + _INTERVAL_ROWS]
        count = rows.sum(dim=-1, dtype=torch.int32)
        lo = rows.view(torch.uint8).argmax(dim=-1)  # the first allowed key (0 for an empty row)
        runs = rows[:, 0].to(torch.int32) + (rows[:, 1:] & ~rows[:, :-1]).sum(dim=-1, dtype=torch.int32)
        contiguous &= (runs <= 1).all()
        empty = count == 0
        first[start : start + rows.shape[0]] = torch.where(empty, kv_len, lo)
        last[start : start + rows.shape[0]] = torch.where(empty, -1, lo + count - 1)
    if not contiguous.item():  # one host sync per mask, which every sliding layer of a forward shares
        return None
    return first, last


def interval_block_mask(first: torch.Tensor, last: torch.Tensor, kv_len: int) -> BlockMask:
    """Both sides padded to whole tiles. The mask function compares against the two ``[Q]`` bounds, as a ``[Q, K]``
    grid's flattened offset outgrows int32 past about 46k tokens."""
    q_len = first.shape[0]
    q_pad, kv_pad = q_len + _pad_to_tile(q_len), kv_len + _pad_to_tile(kv_len)
    first = torch.nn.functional.pad(first, (0, q_pad - q_len), value=kv_pad)
    last = torch.nn.functional.pad(last, (0, q_pad - q_len), value=-1)
    tile_first, tile_last = first.view(-1, _TILE), last.view(-1, _TILE)
    starts = torch.arange(0, kv_pad, _TILE, device=first.device, dtype=torch.int32)
    ends = starts + _TILE - 1
    full = (tile_first.amax(dim=1)[:, None] <= starts) & (tile_last.amin(dim=1)[:, None] >= ends)
    reached = (tile_first.amin(dim=1)[:, None] <= ends) & (tile_last.amax(dim=1)[:, None] >= starts)
    partial = reached & ~full

    def blocks(selected: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        counts = selected.sum(dim=-1, dtype=torch.int32)
        indices = torch.argsort(selected.to(torch.int8), dim=-1, descending=True, stable=True).to(torch.int32)
        return counts[None, None], indices[None, None]

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx >= first[q_idx]) & (kv_idx <= last[q_idx])

    return BlockMask.from_kv_blocks(
        *blocks(partial), *blocks(full), BLOCK_SIZE=_TILE, mask_mod=mask_mod, seq_lengths=(q_pad, kv_pad)
    )


def row_block_masks(attention_mask: torch.Tensor) -> list[BlockMask] | None:
    """``None`` when a row allows some query a non-contiguous set of keys, left to SDPA. Built once per mask."""
    masks = getattr(attention_mask, _BLOCK_MASKS_ATTR, None)
    if masks is not None:
        return masks or None
    kv_len = attention_mask.shape[-1]
    masks = []
    for row in attention_mask.to(torch.bool):
        intervals = key_intervals(row[0])
        if intervals is None:
            masks = []
            break
        masks.append(interval_block_mask(*intervals, kv_len))
    setattr(attention_mask, _BLOCK_MASKS_ATTR, masks)
    return masks or None


def causal_documents(attention_mask: torch.Tensor) -> tuple[torch.Tensor, int] | None:
    """``(cu_seqlens, max_len)`` when each query attends exactly its own document, from the document's first token up
    to itself; ``None`` for any other mask, which SDPA then serves. Built once per mask tensor."""
    if hasattr(attention_mask, _DOCUMENTS_ATTR):
        return getattr(attention_mask, _DOCUMENTS_ATTR)
    batch, _, seq, _ = attention_mask.shape
    positions = torch.arange(seq, dtype=torch.int32, device=attention_mask.device)
    causal = torch.ones((), dtype=torch.bool, device=attention_mask.device)
    starts, documents = [], None
    for row in attention_mask:
        intervals = key_intervals(row[0])
        if intervals is None:
            break
        first, last = intervals
        begins = first == positions
        document_start = torch.where(begins, positions, 0).cummax(dim=0).values
        causal &= ((last == positions) & (first == document_start)).all()
        starts.append(positions[begins] + len(starts) * seq)
    else:
        if causal.item():
            cu_seqlens = torch.cat([*starts, positions.new_tensor([batch * seq])])
            documents = cu_seqlens, int(cu_seqlens.diff().max())
    setattr(attention_mask, _DOCUMENTS_ATTR, documents)
    return documents


def _padded_rows(tensor: torch.Tensor) -> list[torch.Tensor]:
    """Each batch row of ``[B, H, S, D]`` as a contiguous ``[1, H, S', D]``, ``S'`` padded to whole tiles."""
    padding = _pad_to_tile(tensor.shape[-2])
    return [
        torch.nn.functional.pad(row, (0, 0, 0, padding)) if padding else row.contiguous() for row in tensor.split(1)
    ]


def _resolve_sliding_kernel_options(query: torch.Tensor) -> dict | None:
    """The tiles of a 16-bit head_dim-256 call on this process's GPU, ``None`` for FlexAttention's defaults, which fit
    above 99 KiB of shared memory per block (SM80, SM90); a head_dim-512 call (only :func:`_wide_tree_call` makes one,
    on SM90 and SM100) takes its own. Raises ``RuntimeError`` on a GPU with less than 99 KiB."""
    if query.dtype not in (torch.bfloat16, torch.float16) or not torch.cuda.is_available():
        return None
    if query.shape[-1] == _WIDE_HEAD_DIM:
        return _SM90_WIDE_KERNEL_OPTIONS
    if query.shape[-1] != _TUNED_HEAD_DIM:
        return None
    if torch.cuda.get_device_capability()[0] == 10:
        return _SM100_SLIDING_KERNEL_OPTIONS
    shared_memory = torch.cuda.get_device_properties().shared_memory_per_block_optin
    if shared_memory > _COMPACT_SHARED_MEMORY_BYTES:
        return None
    if shared_memory < _COMPACT_SHARED_MEMORY_BYTES:
        raise RuntimeError(
            f"{SDPA_FLEX_SLIDING}: this GPU allows {shared_memory} B of shared memory per block, under the "
            f"{_COMPACT_SHARED_MEMORY_BYTES} B its smallest FlexAttention tiles at head_dim {_TUNED_HEAD_DIM} are "
            "sized for. Set HALO_FLEX_SLIDING=0 to run these layers on plain SDPA."
        )
    return _COMPACT_SLIDING_KERNEL_OPTIONS


def _block_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_masks: list[BlockMask],
    scaling: float | None,
) -> torch.Tensor:
    """Returns ``[B, S, H, D]``."""
    q_len = query.shape[-2]
    # fp32 rotary output beside 16-bit values would otherwise be a graph the warm-up never compiled.
    query, key, value = to_autocast_dtype(query, key, value)
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value))
    if records_grad:
        # A frozen input joins as a detached leaf, so the graph never depends on which projections train.
        query, key, value = (t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value))
    kernel_options = _resolve_sliding_kernel_options(query)
    rows = zip(_padded_rows(query), _padded_rows(key), _padded_rows(value), block_masks, strict=True)
    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        out = torch.cat(
            [
                _compiled_flex(
                    q,
                    k,
                    v,
                    block_mask=block_mask,
                    scale=scaling,
                    enable_gqa=query.shape[1] != key.shape[1],
                    kernel_options=kernel_options,
                )
                for q, k, v, block_mask in rows
            ]
        )
    return out[:, :, :q_len].transpose(1, 2).contiguous()


class _Fp32ScoreMatmul(torch.autograd.Function):
    """In at least fp32 at 16-bit GEMM speed (upcast inputs would run an fp32 GEMM, ~18x slower at Gemma 4's shapes).
    :func:`bmm_fp32` has no derivative on that path, hence the explicit backward."""

    @staticmethod
    def forward(ctx, query: torch.Tensor, key_t: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(query, key_t)
        return bmm_fp32(query, key_t)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        query, key_t = ctx.saved_tensors
        grad = grad.to(query.dtype)
        grad_query = torch.bmm(grad, key_t.transpose(1, 2)) if ctx.needs_input_grad[0] else None
        grad_key_t = torch.bmm(query.transpose(1, 2), grad) if ctx.needs_input_grad[1] else None
        return grad_query, grad_key_t


def _matmul_global_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    is_causal: bool,
) -> torch.Tensor:
    """Two matmuls and a softmax over fp32 logits, as mem-efficient SDPA keeps them. Each KV group's query heads stack
    on the sequence axis, so no KV copy is made; masked scores take the dtype minimum, so no row softmaxes to NaN."""
    batch, heads, q_len, dim = query.shape
    kv_heads = key.shape[1]
    group = heads // kv_heads
    causal = attention_mask is None and is_causal and q_len > 1
    if causal:
        key, value = key[:, :, :q_len], value[:, :, :q_len]
    kv_len = key.shape[-2]
    # Zero keys past the row's last one, never allowed below: their weights are exactly 0.
    pad = -kv_len % _SCORE_KEY_ALIGNMENT
    if pad:
        key, value = (torch.nn.functional.pad(states, (0, 0, 0, pad)) for states in (key, value))
    q = query.reshape(batch * kv_heads, group * q_len, dim)
    k = key.reshape(batch * kv_heads, kv_len + pad, dim)
    q, k = to_autocast_dtype(q, k)  # bmm's out_dtype form falls through autocast
    scores = _Fp32ScoreMatmul.apply(q, k.transpose(1, 2))
    if scaling != 1.0:
        scores.mul_(scaling)
    scores = scores.view(batch, kv_heads, group, q_len, kv_len + pad)
    if causal:
        allowed = torch.ones(q_len, kv_len, dtype=torch.bool, device=query.device).tril()
    elif attention_mask is not None:
        allowed = (
            attention_mask[:, :, None]
            if attention_mask.shape[1] == 1
            else attention_mask.view(batch, kv_heads, group, q_len, kv_len)
        )
    else:
        allowed = torch.ones(q_len, kv_len, dtype=torch.bool, device=query.device) if pad else None
    if allowed is not None and pad:
        allowed = torch.nn.functional.pad(allowed, (0, pad), value=False)
    if allowed is not None:
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
    # Rebound, so the fp32 logits are freed before the 16-bit copy of the weights is made.
    scores = torch.softmax(scores, dim=-1)
    out = torch.matmul(scores.to(query.dtype).view(batch, kv_heads, group * q_len, kv_len + pad), value)
    return out.view(batch, heads, q_len, dim).transpose(1, 2).contiguous()


class _VarlenCausalAttention(torch.autograd.Function):
    """The kernel SDPA runs these heads on, causal within each sequence of ``cu_seqlens_q`` / ``cu_seqlens_k`` as
    ``mask_type`` aligns it, over their own tiles."""

    @staticmethod
    def forward(
        ctx,
        query,
        key,
        value,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_q: int,
        max_k: int,
        mask_type: int,
        scale: float,
    ) -> torch.Tensor:
        records_grad = any(ctx.needs_input_grad[:3])
        out, logsumexp, seed, offset, *_ = torch.ops.aten._efficient_attention_forward(
            query,
            key,
            value,
            None,
            cu_seqlens_q,
            cu_seqlens_k,
            max_q,
            max_k,
            0.0,
            mask_type,
            compute_log_sumexp=records_grad,
            scale=scale,
        )
        if records_grad:
            ctx.save_for_backward(query, key, value, out, logsumexp, cu_seqlens_q, cu_seqlens_k, seed, offset)
            ctx.max_q, ctx.max_k, ctx.mask_type, ctx.scale = max_q, max_k, mask_type, scale
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        query, key, value, out, logsumexp, cu_seqlens_q, cu_seqlens_k, seed, offset = ctx.saved_tensors
        grad_query, grad_key, grad_value, _ = torch.ops.aten._efficient_attention_backward(
            grad.contiguous(),
            query,
            key,
            value,
            None,
            out,
            cu_seqlens_q,
            cu_seqlens_k,
            ctx.max_q,
            ctx.max_k,
            logsumexp,
            0.0,
            seed,
            offset,
            ctx.mask_type,
            False,
            scale=ctx.scale,
        )
        return grad_query, grad_key, grad_value, None, None, None, None, None, None


def _varlen_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sequences: tuple[torch.Tensor, torch.Tensor, int, int],
    mask_type: int,
    scaling: float,
) -> torch.Tensor:
    """``sequences`` is ``(cu_seqlens_q, cu_seqlens_k, max_q, max_k)``. The KV heads repeat per query group as SDPA
    repeats them. Returns ``[B, S, H, D]``."""
    batch, heads, seq, dim = query.shape
    query, key, value = to_autocast_dtype(query, key, value)

    def tokens(tensor: torch.Tensor) -> torch.Tensor:
        tokens_first, group = tensor.transpose(1, 2), heads // tensor.shape[1]
        if group > 1:
            tokens_first = tokens_first.repeat_interleave(group, dim=2)
        return tokens_first.reshape(1, batch * tensor.shape[-2], heads, dim)

    with torch.autocast(query.device.type, enabled=False):
        out = _VarlenCausalAttention.apply(tokens(query), tokens(key), tokens(value), *sequences, mask_type, scaling)
    return out.view(batch, seq, heads, dim)


def _flex_widths(head_dim: int, v_head_dim: int) -> bool:
    return min(head_dim, v_head_dim) >= FLEX_MIN_HEAD_DIM and head_dim <= FLASH_MAX_HEAD_DIM


def _flex_runs(call: AttentionCall) -> bool:
    return _flex_widths(call.head_dim, call.v_head_dim) and call.softcap is None


def _flex_call(module: torch.nn.Module) -> AttentionCall | None:
    call = attention_call(module)
    return call if call is not None and _flex_runs(call) else None


def _flex_serves(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    window: int | None,
    scaling: float | None,
) -> bool:
    """Whether FlexAttention takes a masked call: more queries than the window and one tile (a single-tile row gives
    the block mask size-1 dims, which Dynamo specializes on), and the call the warm-up compiles for the module."""
    return (
        attention_mask is not None
        and attention_mask.shape == (query.shape[0], 1, query.shape[-2], key.shape[-2])
        and _flex_widths(query.shape[-1], value.shape[-1])
        and query.shape[-2] > max(window or 0, _TILE)
        and _is_warmed_call(module, query, key, value, scaling)
    )


def _is_warmed_call(
    module: torch.nn.Module, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scaling: float | None
) -> bool:
    """Whether the heads, widths and scaling are the call the warm-up compiles for the module, so no call compiles
    mid-run."""
    call = _flex_call(module)
    expected = None if call is None else (call.heads, call.kv_heads, call.head_dim, call.v_head_dim, call.scaling)
    made = (query.shape[1], key.shape[1], query.shape[-1], value.shape[-1], scaling)
    if made == expected:
        return True
    warn_once(
        logger,
        _warned_unwarmed_calls,
        (type(module).__name__, made),
        "%s: a %s call (query / KV heads, query / value widths, scaling) %s is not the call the FlexAttention "
        "warm-up compiles for its module, %s, so it runs SDPA",
        SDPA_FLEX_SLIDING,
        type(module).__name__,
        made,
        expected,
    )
    return False


def wide_tree_flex_enabled() -> bool:
    return env_flag("HALO_FLEX_WIDE_TREE", True)


def _wide_tree_runs(call: AttentionCall) -> bool:
    """A global call on 512-wide heads that a tree row runs on FlexAttention: SM90 and SM100 (on Blackwell the matmul
    path's unaligned scores ran cuBLAS's SM75 fallback, 60 ms a Gemma 4 step), equal widths, no window or softcap, and a
    warm-up that compiled."""
    return (
        wide_tree_flex_enabled()
        and not _wide_tree_failed
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] in _WIDE_TREE_CAPABILITIES
        and call.head_dim == call.v_head_dim == _WIDE_HEAD_DIM
        and call.window is None
        and call.softcap is None
    )


def _folded_tree_runs(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> bool:
    """A 512-wide global tree call on the folded tiled kernel (:mod:`halo.kernels.wide_tree_attention`): on SM90, where
    it ran 4.90 ms against FlexAttention's 6.40 at kit size and 10.38 against 18.77 at 7,305 tokens, forward and
    backward, with FlexAttention's errors against fp64 (runs/gemma_wide_folded). Untimed on Blackwell."""
    return (
        query.shape[-1] == value.shape[-1] == _WIDE_HEAD_DIM
        and query.shape[1] % key.shape[1] == 0
        and query.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and query.device.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability(query.device)[0] == 9
    )


def _wide_tree_call(
    module: torch.nn.Module, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scaling: float | None
) -> bool:
    """Whether a tree call is the 512-wide global call the tree warm-up compiled for ``module``."""
    call = attention_call(module)
    if call is None or query.device.type != "cuda" or not _wide_tree_runs(call):
        return False
    made = (query.shape[1], key.shape[1], query.shape[-1], value.shape[-1], scaling)
    return (
        made == (call.heads, call.kv_heads, call.head_dim, call.v_head_dim, call.scaling)
        and min(query.shape[-2], key.shape[-2]) > _TILE
    )


def _is_mem_efficient_only_call(query: torch.Tensor, value: torch.Tensor, sliding_window: int | None) -> bool:
    """A global call SDPA would run on its mem-efficient kernel alone."""
    return (
        sliding_window is None
        and query.shape[-1] == value.shape[-1]
        and (query.shape[-1] > FLASH_MAX_HEAD_DIM or not torch.backends.cuda.flash_sdp_enabled())
    )


def _fits_matmul_budget(query: torch.Tensor, key: torch.Tensor) -> bool:
    return query.shape[:-1].numel() * key.shape[-2] * _SAVED_BYTES_PER_SCORE <= MATMUL_GLOBAL_BUDGET_BYTES


def _varlen_serves(query: torch.Tensor, key: torch.Tensor, attention_mask: torch.Tensor | None) -> bool:
    return (
        attention_mask is not None
        and query.shape[-2] == key.shape[-2]
        and attention_mask.shape == (query.shape[0], 1, query.shape[-2], key.shape[-2])
        and query.shape[-1] > FLASH_MAX_HEAD_DIM
    )


def flex_sliding_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    sliding_window: int | None = None,
    is_causal: bool | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """Mem-efficient-only causal global calls within the budget on matmul attention, masked causal calls on
    FlexAttention, wide-head ones past the budget on mem-efficient attention per document, the rest on ``sdpa``. A call
    carrying a tree plan reads it instead of ``attention_mask`` (:func:`_tree_attention`)."""
    plan = kwargs.pop(TREE_ATTENTION_KEY, None)
    plain_call = (
        not dropout
        and not kwargs.get("output_attentions", False)
        and getattr(module, "is_causal", False)
        and all(kwargs.get(name) is None for name in _SDPA_ONLY_KWARGS)
    )
    if plan is not None:
        if not plain_call:
            raise ValueError(
                f"{SDPA_FLEX_SLIDING} cannot read a tree plan for a {type(module).__name__} call that is not causal "
                f"or carries dropout, attention weights or one of {list(_SDPA_ONLY_KWARGS)}."
            )
        return _tree_attention(module, query, key, value, plan, scaling, sliding_window, **kwargs), None
    boolean_mask = attention_mask is None or attention_mask.dtype == torch.bool
    eligible = query.is_cuda and plain_call and boolean_mask
    mem_efficient_only = eligible and _is_mem_efficient_only_call(query, value, sliding_window)
    scale = query.shape[-1] ** -0.5 if scaling is None else scaling
    if mem_efficient_only and _fits_matmul_budget(query, key):
        causal = module.is_causal if is_causal is None else is_causal
        return _matmul_global_attention(query, key, value, attention_mask, scale, causal), None
    if eligible and _flex_serves(module, query, key, value, attention_mask, sliding_window, scaling):
        block_masks = row_block_masks(attention_mask)
        if block_masks is not None:
            return _block_sparse_attention(query, key, value, block_masks, scaling), None
    if mem_efficient_only and _varlen_serves(query, key, attention_mask):
        documents = causal_documents(attention_mask)
        if documents is not None:
            cu_seqlens, max_len = documents
            sequences = (cu_seqlens, cu_seqlens, max_len, max_len)
            return _varlen_causal_attention(query, key, value, sequences, _CAUSAL_FROM_TOP_LEFT, scale), None
    return ALL_ATTENTION_FUNCTIONS["sdpa"](
        module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs
    )


@functools.cache
def _flash_varlen_kernel(capability: tuple[int, int]):
    """FlashAttention's varlen kernel for windowed tree calls: FA3's interface on Hopper (compute capability 9.x), else
    FA2's there and on Blackwell datacenter cards (10.x), where FA4's head_dim-256 backward refuses a window. ``None``
    elsewhere: the 99 KiB cards (12.x) keep their tuned FlexAttention tiles."""
    if capability[0] not in (9, 10):
        return None
    if capability[0] == 9:
        try:
            from flash_attn_interface import flash_attn_varlen_func  # noqa: PLC0415  (FA3, the Hopper image)
        except ImportError:
            pass
        else:
            return flash_attn_varlen_func
    try:
        from flash_attn import flash_attn_varlen_func  # noqa: PLC0415  (FA2)
    except ImportError:
        return None
    return flash_attn_varlen_func


def _flash_sliding_kernel(query: torch.Tensor, value: torch.Tensor, sliding_window: int | None):
    """The varlen kernel a sliding tree call runs on, or ``None`` for FlexAttention: one row, equal head widths
    flash takes, 16-bit inputs after autocast."""
    if (
        sliding_window is None
        or query.device.type != "cuda"  # a CUDA-like stand-in has no capability to read
        or query.shape[0] != 1
        or query.shape[-1] != value.shape[-1]
        or query.shape[-1] > FLASH_MAX_HEAD_DIM
    ):
        return None
    return _flash_varlen_kernel(torch.cuda.get_device_capability(query.device))


def _flash_sliding_attention(kernel, query, key, value, plan: dict, part: dict, window: int, scale: float):
    """A windowed tree call on FlashAttention's varlen kernel: each sequence's queries are its own run, aligned
    bottom-right to the keys gathered for its path, and see the ``window`` keys up to themselves, the bounds of
    :func:`tree_key_bounds`. Grouped KV heads are read as they are. Returns ``[1, S, H, D]``."""
    query, key, value = to_autocast_dtype(query, key, value)
    q, k, v = (states[0].transpose(0, 1) for states in (query, key, value))
    with torch.autocast(query.device.type, enabled=False):
        out = kernel(
            q,
            k,
            v,
            cu_seqlens_q=plan["cu_seqlens_q"],
            cu_seqlens_k=part["cu_seqlens_k"],
            max_seqlen_q=int(plan["max_seqlen_q"]),
            max_seqlen_k=int(part["max_seqlen_k"]),
            softmax_scale=scale,
            causal=True,
            window_size=(window - 1, 0),
        )
    out = out[0] if isinstance(out, tuple) else out  # FA3 builds differ on returning the log-sum-exp
    return out.unsqueeze(0)


def tree_key_bounds(plan: dict, part: dict, window: int | None, q_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per query of a tree row ``q_len`` tokens long, the first and last of the keys ``part`` of ``plan`` gathers for
    its sequence (its path above, then its own run), as int32 ``[Q]``: from the sequence's first key, or ``window``
    positions back, to the query itself."""
    cu_q, cu_k = plan["cu_seqlens_q"].long(), part["cu_seqlens_k"].long()
    q_lengths = cu_q.diff()
    sequence = torch.repeat_interleave(
        torch.arange(q_lengths.numel(), device=cu_q.device), q_lengths, output_size=q_len
    )
    own = torch.arange(q_len, device=cu_q.device) - cu_q[sequence]
    last = cu_k[sequence + 1] - q_lengths[sequence] + own
    first = cu_k[sequence] if window is None else torch.maximum(cu_k[sequence], last - (window - 1))
    return first.to(torch.int32), last.to(torch.int32)


def _tree_masks(plan: dict, part: dict, window: int | None, q_len: int) -> dict:
    """The bounds of :func:`tree_key_bounds` and the masks built from them, filled as calls need them and shared by
    every layer of a forward. A fixed-shape plan's tensors are refilled in place each step, so its masks are built per
    call: a cache would hand a captured graph the bounds of the row it was captured on."""
    if plan.get("fixed_shape"):
        return dict(zip(("first", "last"), tree_key_bounds(plan, part, window, q_len), strict=True))
    by_window = getattr(part["k_index"], _TREE_MASKS_ATTR, None)
    if by_window is None:
        by_window = {}
        setattr(part["k_index"], _TREE_MASKS_ATTR, by_window)
    if window not in by_window:
        by_window[window] = dict(zip(("first", "last"), tree_key_bounds(plan, part, window, q_len), strict=True))
    return by_window[window]


def _tree_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    plan: dict,
    scaling: float | None,
    sliding_window: int | None,
    **kwargs,
) -> torch.Tensor:
    """A tree row's call on the keys its plan gathers per sequence: windowed calls on FlashAttention's varlen kernel on
    Hopper and Blackwell (:func:`_flash_sliding_kernel`), 512-wide global calls on FlexAttention on Hopper
    (:func:`_wide_tree_call`), mem-efficient-only heads past the matmul budget on mem-efficient attention
    per sequence, FlexAttention where :func:`_flex_serves` would take the call, and every other
    call under the dense mask of :func:`tree_key_bounds`. Raises ``ValueError`` on a plan it cannot read."""
    if "full" not in plan or "q_index" in plan["full"] or "sparse" in plan:
        raise ValueError(
            f"{SDPA_FLEX_SLIDING} reads a tree plan's gather form only; this plan holds "
            f"{sorted(name for name in ('full', 'sparse') if name in plan)} (the split form or key selection). "
            "Install tree attention with full_form='gather'."
        )
    part = plan["sliding" if sliding_window is not None else "full"]
    key, value = (GatherTokens.apply(states, part["k_index"], 2, part.get("k_live")) for states in (key, value))
    q_len = query.shape[-2]
    scale = query.shape[-1] ** -0.5 if scaling is None else scaling
    flash = _flash_sliding_kernel(query, value, sliding_window)
    if flash is not None and sliding_window is not None:
        return _flash_sliding_attention(flash, query, key, value, plan, part, sliding_window, scale)
    if sliding_window is None and _folded_tree_runs(query, key, value):
        masks = _tree_masks(plan, part, None, q_len)
        if "folded_ranges" not in masks:
            masks["folded_ranges"] = (
                every_key_tile(q_len, key.shape[-2])
                if plan.get("fixed_shape")
                else key_ranges(masks["first"], masks["last"], q_len)
            )
        query, key, value = to_autocast_dtype(query, key, value)
        return folded_tree_attention(query, key, value, masks["first"], masks["last"], scale, masks["folded_ranges"])
    if sliding_window is None and _wide_tree_call(module, query, key, value, scaling):
        masks = _tree_masks(plan, part, None, q_len)
        if "block" not in masks:
            masks["block"] = interval_block_mask(masks["first"], masks["last"], key.shape[-2])
        return _block_sparse_attention(query, key, value, [masks["block"]], scaling)
    mem_efficient_only = query.is_cuda and _is_mem_efficient_only_call(query, value, sliding_window)
    if mem_efficient_only and not _fits_matmul_budget(query, key):
        sequences = (plan["cu_seqlens_q"], part["cu_seqlens_k"], plan["max_seqlen_q"], part["max_seqlen_k"])
        return _varlen_causal_attention(query, key, value, sequences, _CAUSAL_FROM_BOTTOM_RIGHT, scale)
    masks = _tree_masks(plan, part, sliding_window, q_len)
    if (
        query.is_cuda
        and _flex_widths(query.shape[-1], value.shape[-1])
        and min(q_len, key.shape[-2]) > _TILE
        and _is_warmed_call(module, query, key, value, scaling)
    ):
        if "block" not in masks:
            masks["block"] = interval_block_mask(masks["first"], masks["last"], key.shape[-2])
        return _block_sparse_attention(query, key, value, [masks["block"]], scaling)
    if "dense" not in masks:
        keys = torch.arange(key.shape[-2], device=query.device, dtype=torch.int32)
        masks["dense"] = ((keys >= masks["first"][:, None]) & (keys <= masks["last"][:, None]))[None, None]
    if mem_efficient_only:
        return _matmul_global_attention(query, key, value, masks["dense"], scale, False)
    out, _ = ALL_ATTENTION_FUNCTIONS["sdpa"](module, query, key, value, masks["dense"], scaling=scaling, **kwargs)
    return out


def register_flex_sliding_attention() -> str:
    if SDPA_FLEX_SLIDING not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(SDPA_FLEX_SLIDING, flex_sliding_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(SDPA_FLEX_SLIDING, sdpa_mask)
        logger.info(
            f"Registered attention '{SDPA_FLEX_SLIDING}': masked causal layers (sliding windows, packed "
            "documents) on compiled block-sparse FlexAttention, mem-efficient-only global layers on matmul "
            "attention or, on packed rows past its budget, per-document mem-efficient attention, the rest on SDPA."
        )
    return SDPA_FLEX_SLIDING


def flex_sliding_enabled() -> bool:
    return env_flag("HALO_FLEX_SLIDING", True)


def resolve_flex_sliding_attn_implementation(model_config, attn_implementation: str) -> str:
    """Taken where the run resolved to ``sdpa`` on CUDA for a model with sliding-window layers or a head wider than
    flash runs. Plain SDPA stays for a model whose every call carries what these kernels are not given (GptOss's sinks,
    Gemma 2's softcap), a class transformers does not declare backend-compatible (Inkling, whose calls carry a dense
    relative bias) and remote code, whose attention need not dispatch through the registry."""
    if (
        attn_implementation != "sdpa"
        or not torch.cuda.is_available()
        or not flex_sliding_enabled()
        or uses_gpt_oss_sinks(model_config)
        or has_attention_logit_softcap(model_config)
    ):
        return attn_implementation
    model_class = declared_model_class(model_config)
    if (
        model_class is None
        or not model_class.is_backend_compatible()
        or not (has_sliding_window_layers(model_config) or has_head_dim_beyond_flash(model_config))
    ):
        return attn_implementation
    return register_flex_sliding_attention()


def flex_attention_calls(model: torch.nn.Module) -> set[AttentionCall]:
    """The call arguments the compiled kernel's guards key on."""
    return {call for call in attention_calls(model) if _flex_runs(call)}


def _warm_call(
    call: AttentionCall, block_mask: BlockMask, q_len: int, kv_len: int, *, dtype: torch.dtype, device: torch.device
) -> None:
    """The training and the forward-only graph of ``call`` at these lengths."""
    q_shape, k_shape = (1, call.heads, q_len, call.head_dim), (1, call.kv_heads, kv_len, call.head_dim)
    v_shape = (1, call.kv_heads, kv_len, call.v_head_dim)
    for records_grad in (True, False):
        q, k, v = (
            torch.zeros(shape, device=device, dtype=dtype, requires_grad=records_grad)
            for shape in (q_shape, k_shape, v_shape)
        )
        out = _block_sparse_attention(q, k, v, [block_mask], call.scaling)
        if records_grad:
            out.sum().backward()


def warm_flex_sliding_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile the training and forward-only graphs of each masked call, so no rank compiles one mid-run, and record
    the deterministic mode they compiled under. Rank-local; the caller fences it."""
    global _warmed_deterministic
    if effective_attn_implementation(model.config) != SDPA_FLEX_SLIDING:
        return
    calls = flex_attention_calls(model)
    if not calls:  # no graph for a later mode to miss
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    for call in sorted(calls, key=str):
        span = max(call.window or 0, _TILE)
        seq = 2 * span + 3  # past the window and a tile, off the tile edge (the padded path)
        positions = torch.arange(seq, device=device)
        document = positions >= span  # two documents
        mask = (positions[None] <= positions[:, None]) & (document[None] == document[:, None])
        if call.window:
            mask &= positions[:, None] - positions[None] < call.window
        block_masks = row_block_masks(mask[None, None])
        assert block_masks is not None  # the mask is causal and document-blocked, so each row's keys are contiguous
        _warm_call(call, block_masks[0], seq, seq, dtype=dtype, device=device)
    _warmed_deterministic = torch.are_deterministic_algorithms_enabled()
    logger.info(
        f"Compiled the {SDPA_FLEX_SLIDING} FlexAttention kernels of {len(calls)} call(s) (training and forward-only)"
    )


def warm_flex_tree_kernels(model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None) -> None:
    """Compile the graphs of each masked call on a tree row, whose gathered keys outnumber its queries, as
    :func:`warm_flex_sliding_kernels` does for rows of documents. Rank-local; the caller fences it."""
    global _warmed_deterministic
    if effective_attn_implementation(model.config) != SDPA_FLEX_SLIDING:
        return
    calls = flex_attention_calls(model) | {call for call in attention_calls(model) if _wide_tree_runs(call)}
    if not calls:
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    global _wide_tree_failed
    for call in sorted(calls, key=str):
        span = max(call.window or 0, _TILE)
        # The second sequence continues the first's first ``span`` tokens, as a rejected answer reads its prompt.
        plan = build_prefix_attention_plan([span + 3, span], [(0, 0), (0, span)], sliding_window=call.window)
        part = plan["sliding" if call.window else "full"]
        q_len, kv_len = 2 * span + 3, int(part["cu_seqlens_k"][-1])
        first, last = (bound.to(device) for bound in tree_key_bounds(plan, part, call.window, q_len))
        block_mask = interval_block_mask(first, last, kv_len)
        if call.head_dim != _WIDE_HEAD_DIM or torch.cuda.get_device_capability(device)[0] == 9:
            _warm_call(call, block_mask, q_len, kv_len, dtype=dtype, device=device)
            continue
        try:  # the wide tiles off SM90: a compile that fails here leaves the global calls on the matmul path
            _warm_call(call, block_mask, q_len, kv_len, dtype=dtype, device=device)
        except Exception as error:  # noqa: BLE001  (Inductor raises several types for a kernel that does not fit)
            _wide_tree_failed = True
            logger.warning(
                f"{SDPA_FLEX_SLIDING}: the 512-wide FlexAttention tiles did not compile on this GPU "
                f"({type(error).__name__}: {str(error)[:200]}); global tree calls stay on the matmul path"
            )
    _warmed_deterministic = torch.are_deterministic_algorithms_enabled()
    logger.info(f"Compiled the {SDPA_FLEX_SLIDING} FlexAttention kernels of {len(calls)} call(s) on tree rows")


def reject_full_determinism_after_warmup(full_determinism: bool) -> None:
    """Call before ``Trainer.__init__`` turns it on. Dynamo guards on the mode, so each rank would recompile at its own
    first long masked call while its peers wait in the next collective."""
    if full_determinism and _warmed_deterministic is False:
        raise ValueError(
            f"full_determinism: true cannot run with the {SDPA_FLEX_SLIDING} attention this model was built with: "
            "its FlexAttention graphs were compiled at load without deterministic mode, which full_determinism "
            "turns on afterwards, so each rank would recompile them at its own first long masked call while its "
            "peers wait in the next collective (a DeepEP dispatch times out). Set HALO_FLEX_SLIDING=0 to build "
            "the model on plain SDPA, or drop full_determinism."
        )


register_tree_kernel_warmup(SDPA_FLEX_SLIDING, warm_flex_tree_kernels)
