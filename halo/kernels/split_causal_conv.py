"""A depthwise causal conv1d with SiLU over a channel-last input, one launch per direction: the forward writes each
consecutive channel group (query, key, value) to its own contiguous output, and the backward reads one gradient per
group and adds the weight gradient in place, so neither direction copies or concatenates. Documents of a flattened row
stay apart through ``cu_seqlens``; the document starts are found on the device, so no call reads the host."""

import torch
import triton
import triton.language as tl

_TOKENS = 32


@triton.jit
def _group_pointer(g, p0, p1, p2):
    if g == 0:
        return p0
    if g == 1:
        return p1
    return p2


@triton.jit
def _conv_fwd(
    x,
    w,
    start,
    y0,
    y1,
    y2,
    n_tokens,
    channels,
    width_0,
    width_1,
    WIDTH: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    rows, cols = t < n_tokens, c < channels
    first = tl.load(start + t, mask=rows, other=0)
    acc = tl.zeros((BT, BC), dtype=tl.float32)
    for k in tl.static_range(WIDTH):
        source = t - (WIDTH - 1) + k
        keep = (rows & (source >= first))[:, None] & cols[None, :]
        xv = tl.load(x + source[:, None] * channels + c[None, :], mask=keep, other=0.0).to(tl.float32)
        acc += xv * tl.load(w + c * WIDTH + k, mask=cols, other=0.0).to(tl.float32)[None, :]
    out = acc * tl.sigmoid(acc)
    g = (tl.program_id(1) * BC) // width_0
    g = tl.where((tl.program_id(1) * BC) >= width_0 + width_1, 2, tl.minimum(g, 1))
    offset = tl.where(g == 0, 0, tl.where(g == 1, width_0, width_0 + width_1))
    group_width = tl.where(g == 0, width_0, tl.where(g == 1, width_1, channels - width_0 - width_1))
    y = _group_pointer(g, y0, y1, y2)
    local = c - offset
    tl.store(
        y + t[:, None] * group_width + local[None, :], out.to(y.dtype.element_ty), mask=rows[:, None] & cols[None, :]
    )


@triton.jit
def _conv_bwd(
    x,
    w,
    start,
    end,
    d0,
    d1,
    d2,
    dx,
    dw,
    n_tokens,
    channels,
    width_0,
    width_1,
    WIDTH: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    rows, cols = t < n_tokens, c < channels
    first = tl.load(start + t, mask=rows, other=0)
    last = tl.load(end + t, mask=rows, other=0)
    g = (tl.program_id(1) * BC) // width_0
    g = tl.where((tl.program_id(1) * BC) >= width_0 + width_1, 2, tl.minimum(g, 1))
    offset = tl.where(g == 0, 0, tl.where(g == 1, width_0, width_0 + width_1))
    group_width = tl.where(g == 0, width_0, tl.where(g == 1, width_1, channels - width_0 - width_1))
    dy = _group_pointer(g, d0, d1, d2)
    local = c - offset
    grad_x = tl.zeros((BT, BC), dtype=tl.float32)
    for j in tl.static_range(WIDTH):
        # The pre-activation gradient at s = t + j, recomputed from x; s shares t's document or adds nothing.
        s = t + j
        live = rows & (s < last)
        pre = tl.zeros((BT, BC), dtype=tl.float32)
        for k in tl.static_range(WIDTH):
            source = s - (WIDTH - 1) + k
            keep = (live & (source >= first))[:, None] & cols[None, :]
            xv = tl.load(x + source[:, None] * channels + c[None, :], mask=keep, other=0.0).to(tl.float32)
            pre += xv * tl.load(w + c * WIDTH + k, mask=cols, other=0.0).to(tl.float32)[None, :]
        grad = tl.load(dy + s[:, None] * group_width + local[None, :], mask=live[:, None] & cols[None, :], other=0.0)
        sig = tl.sigmoid(pre)
        grad_pre = grad.to(tl.float32) * sig * (1.0 + pre * (1.0 - sig))
        grad_x += grad_pre * tl.load(w + c * WIDTH + (WIDTH - 1 - j), mask=cols, other=0.0).to(tl.float32)[None, :]
        if j == 0:
            for k in tl.static_range(WIDTH):
                source = t - (WIDTH - 1) + k
                keep = (rows & (source >= first))[:, None] & cols[None, :]
                xv = tl.load(x + source[:, None] * channels + c[None, :], mask=keep, other=0.0).to(tl.float32)
                tl.atomic_add(dw + c * WIDTH + k, tl.sum(grad_pre * xv, axis=0), mask=cols)
    tl.store(
        dx + t[:, None] * channels + c[None, :], grad_x.to(dx.dtype.element_ty), mask=rows[:, None] & cols[None, :]
    )


def _channel_block(widths):
    """The widest power-of-two channel block, at most 128, that divides every width, so no block straddles two outputs."""
    block = 128
    while block > 1 and any(width % block for width in widths):
        block //= 2
    return block


def _bounds(batch, length, cu_seqlens, device):
    """Each token's document start and end in the flattened row; without ``cu_seqlens`` each batch row is a document."""
    tokens = torch.arange(batch * length, device=device, dtype=torch.int32)
    if cu_seqlens is None:
        first = tokens - tokens % length
        return first, first + length
    bounds = cu_seqlens.to(device=device, dtype=torch.int32)
    document = torch.searchsorted(bounds[1:], tokens, right=True)
    return bounds[document], bounds[document + 1]


class SplitCausalConv1d(torch.autograd.Function):
    """``x`` ``[B, T, C]``, ``weight`` ``[C, W]``, three ``widths`` summing to ``C``; one contiguous output per width. The backward takes one gradient per output and returns ``x``'s as one ``[B, T, C]``
    tensor. ``chunk_indices`` is accepted for the caller's signature and not needed."""

    @staticmethod
    def forward(ctx, x, weight, widths, activation, cu_seqlens, chunk_indices):
        channels = x.shape[-1]
        if sum(widths) != channels or weight.shape[0] != channels or len(widths) != 3:
            raise ValueError(f"three widths {widths} must sum to the channels of x {tuple(x.shape)} and weight")
        if activation not in ("silu", "swish"):
            raise ValueError(f"activation {activation!r}: the kernel applies SiLU only")
        batch, length = x.shape[:2]
        x, weight = x.contiguous(), weight.contiguous()
        first, last = _bounds(batch, length, cu_seqlens, x.device)
        outputs = [x.new_empty(batch, length, width) for width in widths]
        block = _channel_block(widths)
        grid = (triton.cdiv(batch * length, _TOKENS), channels // block)
        _conv_fwd[grid](
            x,
            weight,
            first,
            *outputs,
            batch * length,
            channels,
            widths[0],
            widths[1],
            WIDTH=weight.shape[1],
            BT=_TOKENS,
            BC=block,
        )
        ctx.save_for_backward(x, weight, first, last)
        ctx.widths = widths
        return tuple(outputs)

    @staticmethod
    def backward(ctx, *grads):
        x, weight, first, last = ctx.saved_tensors
        widths, (batch, length, channels) = ctx.widths, x.shape
        grads = [grad.contiguous() for grad in grads]
        dx = torch.empty_like(x)
        dw = torch.zeros(weight.shape, dtype=torch.float32, device=x.device)
        block = _channel_block(widths)
        grid = (triton.cdiv(batch * length, _TOKENS), channels // block)
        _conv_bwd[grid](
            x,
            weight,
            first,
            last,
            *grads,
            dx,
            dw,
            batch * length,
            channels,
            widths[0],
            widths[1],
            WIDTH=weight.shape[1],
            BT=_TOKENS,
            BC=block,
        )
        return dx, dw.to(weight.dtype), None, None, None, None
