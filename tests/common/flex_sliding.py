"""``sdpa_flex_sliding`` test helpers: warm-up rows, FlexAttention layer counts, and what a CPU run needs. On a packed
row every layer gets the document mask, so full layers run FlexAttention too; on one document only windowed sliding
layers do."""

from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import patch

import torch
from torch.nn.attention import flex_attention as flex_attention_module
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.layout import attention_call
from halo.models.attention.sdpa_flex_sliding import (
    SDPA_FLEX_SLIDING,
    flex_attention_calls,
    register_flex_sliding_attention,
)
from tests.common.fake_cuda import CudaLike

# (documents, train) per step: a packed row, then one document trained and forward-only, each past the window.
FLEX_ROWS = (([300, 150, 40], True), ([600], True), ([400], False))


def no_device_check(*tensors) -> None:
    """FlexAttention's ``_validate_device`` lifted, since it refuses a CPU backward. One object for every patch, as
    Dynamo guards on it."""


def flex_layers(model: torch.nn.Module, lengths: list[int]) -> int:
    """The attention modules a row of ``lengths`` documents runs on FlexAttention."""
    served = flex_attention_calls(model)
    calls = [call for call in map(attention_call, model.modules()) if call in served]
    assert all(sum(lengths) > (call.window or 0) for call in calls), "premise: the row is past every window"
    return sum(1 for call in calls if len(lengths) > 1 or call.window)


def train_row(model: torch.nn.Module, lengths: list[int], *, train: bool = True) -> None:
    """A forward over one row of ``lengths`` packed documents, and its backward when ``train``."""
    device = next(model.parameters()).device
    generator = torch.Generator().manual_seed(sum(lengths))
    vocab = model.config.get_text_config().vocab_size
    ids = torch.randint(3, vocab, (1, sum(lengths)), generator=generator).to(device)
    position_ids = torch.cat([torch.arange(n) for n in lengths]).unsqueeze(0).to(device)
    with torch.set_grad_enabled(train):
        out = model(input_ids=ids, position_ids=position_ids, use_cache=False)
    if train:
        hidden = out.logits if hasattr(out, "logits") else out.last_hidden_state
        hidden.float().pow(2).mean().backward()


def flex_sliding_on_cpu(module, query, key, value, attention_mask, **kwargs):
    """The registered function as it serves a CUDA call; its kernel receives :class:`~tests.common.fake_cuda.CudaLike`
    inputs."""
    out, weights = sdpa_flex_sliding.flex_sliding_attention(
        module, *(t.as_subclass(CudaLike) for t in (query, key, value)), attention_mask, **kwargs
    )
    return out.as_subclass(torch.Tensor), weights


def dense_blocks(counts: torch.Tensor, indices: torch.Tensor, kv_blocks: int) -> torch.Tensor:
    """A block mask's tile list as a dense ``[query tiles, key tiles]`` grid."""
    dense = torch.zeros(counts.shape[-1], kv_blocks, dtype=torch.bool)
    for row, (count, order) in enumerate(zip(counts[0, 0], indices[0, 0], strict=True)):
        dense[row, order[:count]] = True
    return dense


def _as_the_kernel_reads(block_mask: BlockMask) -> BlockMask:
    """As the compiled kernel reads: a full tile whole, a partial tile through the function, any other tile not at all.
    Uncompiled FlexAttention evaluates the function alone, which would hide a wrong tile list."""
    tile = sdpa_flex_sliding._TILE
    kv_blocks = block_mask.kv_indices.shape[-1]
    partial = dense_blocks(block_mask.kv_num_blocks, block_mask.kv_indices, kv_blocks)
    full = dense_blocks(block_mask.full_kv_num_blocks, block_mask.full_kv_indices, kv_blocks)
    mask_mod = block_mask.mask_mod

    def read(b, h, q_idx, kv_idx):
        q_tile, kv_tile = q_idx // tile, kv_idx // tile
        return full[q_tile, kv_tile] | (partial[q_tile, kv_tile] & mask_mod(b, h, q_idx, kv_idx))

    return BlockMask.from_kv_blocks(
        block_mask.kv_num_blocks,
        block_mask.kv_indices,
        block_mask.full_kv_num_blocks,
        block_mask.full_kv_indices,
        BLOCK_SIZE=tile,
        mask_mod=read,
        seq_lengths=block_mask.seq_lengths,
    )


def uncompiled_flex_kernel(calls: list):
    """The compiled kernel's stand-in. Appends to ``calls`` as proof the path ran, since a fallback to SDPA would
    reproduce the SDPA model exactly."""

    def kernel(query, key, value, *, block_mask, **kwargs):
        calls.append(1)
        query, key, value = (t.as_subclass(torch.Tensor) for t in (query, key, value))
        return flex_attention(query, key, value, block_mask=_as_the_kernel_reads(block_mask), **kwargs)

    return kernel


@contextmanager
def flex_sliding_kernels_on_cpu() -> Iterator[list]:
    """``sdpa_flex_sliding`` as it serves CUDA calls, on CPU: yields the list each FlexAttention call appends to."""
    register_flex_sliding_attention()
    calls: list = []
    with (
        patch.object(flex_attention_module, "_validate_device", no_device_check),
        patch.object(sdpa_flex_sliding, "_compiled_flex", uncompiled_flex_kernel(calls)),
        patch.dict(ALL_ATTENTION_FUNCTIONS._global_mapping, {SDPA_FLEX_SLIDING: flex_sliding_on_cpu}),
    ):
        yield calls
