"""Triton kernels for a token gather and its backward. The backward sums every source token's copies in fp32, one program
per source token and column block, in the copies' order, with no atomic and no fp32 buffer of the source's size; a key
and value pair shares one launch each way, and the copies' order is built once per index. Sizes are runtime arguments
left unspecialized, so one compile per dtype serves every step."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# One program's columns, a power of two as ``tl.arange`` takes.
_BLOCK = 1024


@triton.jit(do_not_specialize=["copies", "sources", "columns"])
def _segment_sum_kernel(grad_ptr, order_ptr, offsets_ptr, out_ptr, copies, sources, columns, BLOCK: tl.constexpr):
    source = tl.program_id(0).to(tl.int64)
    outer = tl.program_id(1).to(tl.int64)
    cols = tl.program_id(2).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_col = cols < columns
    start = tl.load(offsets_ptr + source)
    end = tl.load(offsets_ptr + source + 1)
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for slot in range(start, end):
        row = tl.load(order_ptr + slot).to(tl.int64)
        total += tl.load(grad_ptr + (outer * copies + row) * columns + cols, mask=in_col, other=0.0).to(tl.float32)
    tl.store(
        out_ptr + (outer * sources + source) * columns + cols,
        total.to(out_ptr.dtype.element_ty, fp_downcast_rounding="rtne"),
        mask=in_col,
    )


def token_segments(index: torch.Tensor, sources: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(order, offsets)`` int32: the positions of ``index`` sorted stably by source, and each source's first slot in
    ``order``, so source ``s`` owns ``order[offsets[s]:offsets[s + 1]]``. One index's segments serve every layer."""
    order = torch.argsort(index, stable=True).to(torch.int32)
    offsets = torch.zeros(sources + 1, dtype=torch.int32, device=index.device)
    offsets[1:] = torch.bincount(index, minlength=sources).cumsum(0)
    return order, offsets


def sum_gathered_tokens(grad: torch.Tensor, index: torch.Tensor, shape: torch.Size, dim: int) -> torch.Tensor:
    """The gradient of ``states.index_select(dim, index)`` for ``states`` of ``shape``: each position along ``dim``
    sums, in fp32 and in the order of ``index``, the rows of ``grad`` gathered from it, and is returned in ``grad``'s
    dtype. A position nothing gathered is zero."""
    dim = dim % grad.dim()
    sources, copies = shape[dim], index.numel()
    if grad.shape[dim] != copies:
        raise ValueError(f"the gradient holds {grad.shape[dim]} gathered rows along dim {dim}, the index {copies}")
    outer, columns = shape[:dim].numel(), shape[dim + 1 :].numel()
    out = torch.empty(shape, dtype=grad.dtype, device=grad.device)
    if out.numel() == 0:
        return out.zero_()
    order, offsets = token_segments(index, sources)
    grid = (sources, outer, triton.cdiv(columns, _BLOCK))
    _segment_sum_kernel[grid](grad.contiguous(), order, offsets, out, copies, sources, columns, BLOCK=_BLOCK)
    return out


@triton.jit(
    do_not_specialize=[
        "copies",
        "mid",
        "k_width",
        "v_width",
        "k_outer",
        "k_token",
        "k_mid",
        "v_outer",
        "v_token",
        "v_mid",
    ]
)
def _gather_pair_kernel(
    k_ptr, v_ptr, index_ptr, k_out_ptr, v_out_ptr, copies, mid, k_width, v_width, k_outer, k_token, k_mid, v_outer,
    v_token, v_mid, BLOCK: tl.constexpr
):  # fmt: skip
    copy = tl.program_id(0).to(tl.int64)
    om = tl.program_id(1).to(tl.int64)
    outer, inner = om // mid, om % mid
    cols = tl.program_id(2).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    token = tl.load(index_ptr + copy).to(tl.int64)
    rows = (outer * copies + copy) * mid + inner
    in_k = cols < k_width
    k = tl.load(k_ptr + outer * k_outer + token * k_token + inner * k_mid + cols, mask=in_k)
    tl.store(k_out_ptr + rows * k_width + cols, k, mask=in_k)
    in_v = cols < v_width
    v = tl.load(v_ptr + outer * v_outer + token * v_token + inner * v_mid + cols, mask=in_v)
    tl.store(v_out_ptr + rows * v_width + cols, v, mask=in_v)


@triton.jit(do_not_specialize=["copies", "sources", "k_columns", "v_columns"])
def _segment_sum_pair_kernel(
    gk_ptr, gv_ptr, order_ptr, offsets_ptr, k_out_ptr, v_out_ptr, copies, sources, k_columns, v_columns,
    BLOCK: tl.constexpr
):  # fmt: skip
    source = tl.program_id(0).to(tl.int64)
    outer = tl.program_id(1).to(tl.int64)
    cols = tl.program_id(2).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    in_k, in_v = cols < k_columns, cols < v_columns
    start = tl.load(offsets_ptr + source)
    end = tl.load(offsets_ptr + source + 1)
    k_total = tl.zeros((BLOCK,), dtype=tl.float32)
    v_total = tl.zeros((BLOCK,), dtype=tl.float32)
    for slot in range(start, end):
        row = tl.load(order_ptr + slot).to(tl.int64)
        k_total += tl.load(gk_ptr + (outer * copies + row) * k_columns + cols, mask=in_k, other=0.0).to(tl.float32)
        v_total += tl.load(gv_ptr + (outer * copies + row) * v_columns + cols, mask=in_v, other=0.0).to(tl.float32)
    k_rows, v_rows = (outer * sources + source) * k_columns, (outer * sources + source) * v_columns
    tl.store(k_out_ptr + k_rows + cols, k_total.to(k_out_ptr.dtype.element_ty, fp_downcast_rounding="rtne"), mask=in_k)
    tl.store(v_out_ptr + v_rows + cols, v_total.to(v_out_ptr.dtype.element_ty, fp_downcast_rounding="rtne"), mask=in_v)


def _token_layout(states: torch.Tensor, dim: int) -> tuple[int, int, int, int, int] | None:
    """``(outer, mid, outer_stride, token_stride, mid_stride)`` of ``states`` read as ``[outer, token, mid, width]``
    with unit-stride rows of ``width``, or None when its dims around ``dim`` do not collapse to single strides."""
    if states.stride(-1) != 1 or dim == states.dim() - 1:
        return None

    def collapse(dims):
        size, stride = 1, 0
        for d in reversed(dims):
            if states.shape[d] == 1:
                continue
            if size > 1 and states.stride(d) != stride * size:
                return None
            stride = states.stride(d) if size == 1 else stride
            size *= states.shape[d]
        return size, stride

    outer, mid = collapse(range(dim)), collapse(range(dim + 1, states.dim() - 1))
    if outer is None or mid is None:
        return None
    return outer[0], mid[0], outer[1], states.stride(dim), mid[1]


def select_token_pair(
    key: torch.Tensor, value: torch.Tensor, index: torch.Tensor, dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``key.index_select(dim, index)`` and the same of ``value`` in one launch, reading both in place where their
    rows have unit stride (a value sliced off a wider projection does), else through one contiguous copy each. The
    pair shares every dim but the last."""
    dim = dim % key.dim()
    if key.shape[:-1] != value.shape[:-1] or key.dtype != value.dtype:
        raise ValueError(f"a gathered pair shares every dim but the last and a dtype: {key.shape}, {value.shape}")
    copies = index.numel()
    k_out = torch.empty((*key.shape[:dim], copies, *key.shape[dim + 1 :]), dtype=key.dtype, device=key.device)
    v_out = torch.empty((*value.shape[:dim], copies, *value.shape[dim + 1 :]), dtype=value.dtype, device=value.device)
    if k_out.numel() == 0 and v_out.numel() == 0:
        return k_out, v_out
    k_layout, v_layout = _token_layout(key, dim), _token_layout(value, dim)
    if k_layout is None:
        key = key.contiguous()
        k_layout = _token_layout(key, dim)
    if v_layout is None:
        value = value.contiguous()
        v_layout = _token_layout(value, dim)
    if k_layout is None or v_layout is None or k_layout[:2] != v_layout[:2]:
        raise ValueError(f"select_token_pair reads [outer, token, heads, width] rows; got {key.shape} at dim {dim}")
    outer, mid = k_layout[:2]
    widths = key.shape[-1], value.shape[-1]
    grid = (copies, outer * mid, triton.cdiv(max(widths), _BLOCK))
    _gather_pair_kernel[grid](
        key, value, index, k_out, v_out, copies, mid, *widths, *k_layout[2:], *v_layout[2:], BLOCK=_BLOCK
    )
    return k_out, v_out


def sum_gathered_token_pair(
    k_grad: torch.Tensor,
    v_grad: torch.Tensor,
    segments: tuple[torch.Tensor, torch.Tensor],
    k_shape: torch.Size,
    v_shape: torch.Size,
    dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`sum_gathered_tokens` of a key and value gathered by one index, in one launch, from that index's
    :func:`token_segments`; each sum equals the single one bit for bit."""
    dim = dim % k_grad.dim()
    order, offsets = segments
    sources, copies = k_shape[dim], order.numel()
    if k_grad.shape[dim] != copies or v_grad.shape[dim] != copies or offsets.numel() != sources + 1:
        raise ValueError(
            f"segments of {copies} copies over {offsets.numel() - 1} sources do not fit {k_shape} at {dim}"
        )
    k_out = torch.empty(k_shape, dtype=k_grad.dtype, device=k_grad.device)
    v_out = torch.empty(v_shape, dtype=v_grad.dtype, device=v_grad.device)
    if k_out.numel() == 0:
        return k_out.zero_(), v_out.zero_()
    outer = k_shape[:dim].numel()
    k_columns, v_columns = k_shape[dim + 1 :].numel(), v_shape[dim + 1 :].numel()
    grid = (sources, outer, triton.cdiv(max(k_columns, v_columns), _BLOCK))
    _segment_sum_pair_kernel[grid](
        k_grad.contiguous(), v_grad.contiguous(), order, offsets, k_out, v_out, copies, sources, k_columns, v_columns,
        BLOCK=_BLOCK,
    )  # fmt: skip
    return k_out, v_out


def warm_token_gather_kernels(device: torch.device, dtype: torch.dtype) -> None:
    """Compiles the gather and segment sums for ``dtype`` on ``device`` once; every later shape reuses the binaries."""
    grad = torch.zeros(2, 3, 4, dtype=dtype, device=device)
    index = torch.tensor([0, 1, 0], device=device)
    sum_gathered_tokens(grad, index, torch.Size((2, 2, 4)), 1)
    states = torch.zeros(2, 2, 4, dtype=dtype, device=device)
    select_token_pair(states, states, index, 1)
    sum_gathered_token_pair(grad, grad, token_segments(index, 2), states.shape, states.shape, 1)
