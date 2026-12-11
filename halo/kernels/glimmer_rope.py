"""Fused Triton kernels for Muse Glimmer's attention glue: the query scale and the rotary embedding in one launch per
direction, and the sigmoid output gate in one launch per direction. Each kernel rounds where eager rounds, so in
bfloat16 the outputs and gradients are bitwise equal to the eager chain, and in float32 they agree to float32 rounding."""

# Upstream runs these as a chain of element-wise ops (``q * qk_scale_factor``, ``q * cos``, ``rotate_half``'s slice,
# negation and concatenation, ``* sin``, the sum; ``sigmoid(gate)`` and the product), about 45 ms of each batch's GPU
# time on H200 and B200 in the Glimmer entry's profiles, in about 1,800 launches.

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


# Every launch passes enable_fp_fusion=False. Triton folds each float32 round trip into a native bf16 op (mul.rn.bf16,
# add.rn.bf16), which rounds as eager does, but with FP fusion on it contracts a product and the add after it into one
# fma.rn.bf16, so the product is never rounded: about 23% of rotary outputs and gradients then differ from eager by one
# or two ulps (glimmer_rope_probe on an H200, 10 December; PTX read with triton.compile for sm_90).
@triton.jit
def _round(x, DTYPE: tl.constexpr):
    """Round a float32 value to the activation dtype and back, as an eager op on that dtype would."""
    return x.to(DTYPE).to(tl.float32)


@triton.jit
def _rope(
    X,
    COS,
    SIN,
    Y,
    rows,
    heads,
    scale,
    half: tl.constexpr,
    SCALED: tl.constexpr,
    BACKWARD: tl.constexpr,
    DTYPE: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Rows are (token, head) pairs of a contiguous [tokens, heads, 2 * half] tensor; cos and sin are [tokens, 2 * half].

    Forward: s = x * scale (rounded, only when SCALED), y = s * cos + rotate_half(s) * sin, each product and the sum
    rounded. Backward of the same: ds = g * cos + rotate_half^T(g * sin), each product and the sum rounded, then
    dx = ds * scale (rounded, only when SCALED)."""
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, BLOCK)
    mask = (row[:, None] < rows) & (col[None, :] < half)
    width = 2 * half
    at = row[:, None] * width + col[None, :]
    token = row // heads
    trig = token[:, None] * width + col[None, :]
    c1 = tl.load(COS + trig, mask, 0).to(tl.float32)
    c2 = tl.load(COS + trig + half, mask, 0).to(tl.float32)
    s1 = tl.load(SIN + trig, mask, 0).to(tl.float32)
    s2 = tl.load(SIN + trig + half, mask, 0).to(tl.float32)
    a = tl.load(X + at, mask, 0).to(tl.float32)
    b = tl.load(X + at + half, mask, 0).to(tl.float32)
    if BACKWARD:
        # rotate_half(s) = cat(-s[half:], s[:half]): its first half reads -b, its second half reads a.
        r1 = _round(a * s1, DTYPE)
        r2 = _round(b * s2, DTYPE)
        da = _round(_round(a * c1, DTYPE) + r2, DTYPE)
        db = _round(_round(b * c2, DTYPE) - r1, DTYPE)
        if SCALED:
            da = _round(da * scale, DTYPE)
            db = _round(db * scale, DTYPE)
        tl.store(Y + at, da, mask)
        tl.store(Y + at + half, db, mask)
    else:
        if SCALED:
            a = _round(a * scale, DTYPE)
            b = _round(b * scale, DTYPE)
        y1 = _round(_round(a * c1, DTYPE) + _round(-b * s1, DTYPE), DTYPE)
        y2 = _round(_round(b * c2, DTYPE) + _round(a * s2, DTYPE), DTYPE)
        tl.store(Y + at, y1, mask)
        tl.store(Y + at + half, y2, mask)


_TRITON_DTYPE = {torch.bfloat16: tl.bfloat16, torch.float32: tl.float32, torch.float16: tl.float16}


def _launch(x, cos, sin, scale, backward):
    tokens, heads, width = x.shape
    rows, half = tokens * heads, width // 2
    out = torch.empty_like(x)
    tile = 16
    grid = (triton.cdiv(rows, tile),)
    _rope[grid](
        x,
        cos,
        sin,
        out,
        rows,
        heads,
        float(scale),
        half,
        scale != 1.0,
        backward,
        _TRITON_DTYPE[x.dtype],
        tile,
        triton.next_power_of_2(half),
        enable_fp_fusion=False,
    )
    return out


class _ScaledRope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin, scale):
        ctx.scale = scale
        ctx.save_for_backward(cos, sin)
        return _launch(x, cos, sin, scale, False)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        cos, sin = ctx.saved_tensors
        return _launch(grad.contiguous(), cos, sin, ctx.scale, True), None, None, None


def scaled_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """``apply_rotary_pos_emb`` of ``x * scale`` for one of query or key, in eager rounding.

    ``x`` is [batch, tokens, heads, head_dim] with tokens and heads in physical order (the projection's own layout);
    ``cos`` and ``sin`` are [batch, tokens, head_dim]. Returns the same layout as ``x``."""
    batch, tokens, heads, width = x.shape
    flat = x.contiguous().view(batch * tokens, heads, width)
    cos = cos.to(x.dtype).expand(batch, tokens, width).contiguous().view(batch * tokens, width)
    sin = sin.to(x.dtype).expand(batch, tokens, width).contiguous().view(batch * tokens, width)
    return _ScaledRope.apply(flat, cos, sin, float(scale)).view(batch, tokens, heads, width)


@triton.jit
def _gate(A, G, Y, DY, DA, DG, n, BACKWARD: tl.constexpr, DTYPE: tl.constexpr, BLOCK: tl.constexpr):
    """y = a * sigmoid(g), each op rounded as eager does; backward da = dy * s, dg = (dy * a) * (1 - s) * s."""
    at = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = at < n
    a = tl.load(A + at, mask, 0).to(tl.float32)
    g = tl.load(G + at, mask, 0).to(tl.float32)
    s = _round(1.0 / (1.0 + tl.exp(-g)), DTYPE)
    if BACKWARD:
        dy = tl.load(DY + at, mask, 0).to(tl.float32)
        tl.store(DA + at, _round(dy * s, DTYPE), mask)
        ds = _round(dy * a, DTYPE)
        # ATen's CUDA sigmoid_backward is `a * (scalar_t(1.) - b) * b` in the tensor's own dtype, so in bfloat16 each of
        # its three ops is rounded (its CPU kernel computes in float32 instead; the CPU test runs in float32).
        one_minus = _round(1.0 - s, DTYPE)
        tl.store(DG + at, _round(_round(ds * one_minus, DTYPE) * s, DTYPE), mask)
    else:
        tl.store(Y + at, _round(a * s, DTYPE), mask)


class _SigmoidGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, g):
        a, g = a.contiguous(), g.contiguous()
        ctx.save_for_backward(a, g)
        out = torch.empty_like(a)
        n = a.numel()
        _gate[(triton.cdiv(n, 2048),)](
            a, g, out, None, None, None, n, False, _TRITON_DTYPE[a.dtype], 2048, enable_fp_fusion=False
        )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        a, g = ctx.saved_tensors
        da, dg = torch.empty_like(a), torch.empty_like(g)
        n = a.numel()
        _gate[(triton.cdiv(n, 2048),)](
            a, g, None, grad.contiguous(), da, dg, n, True, _TRITON_DTYPE[a.dtype], 2048, enable_fp_fusion=False
        )
        return da, dg


def sigmoid_gate(a: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """``a * torch.sigmoid(g)`` in eager rounding, for tensors of the same shape."""
    return _SigmoidGate.apply(a, g)
