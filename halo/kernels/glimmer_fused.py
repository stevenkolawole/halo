"""Fused Triton kernels for the Muse Glimmer text decoder: the centered RMSNorm (``(1 + w)`` scale), the residual add
after it, the pre-MLP norm of the sum, the weightless query and key norm, and the SiLU gate product.

Each kernel keeps the stock layer's rounding: a norm computes in float32 and rounds its output to the activation dtype,
a residual add rounds once, and the backward rounds each norm's input gradient before two gradients are summed, as
autograd does on the eager path.

Source: adapted from Microck's ``halo/kernels/muse_glimmer_ops.py`` (https://github.com/Microck/halo, branch
``opt/meta-glimmer-fused-kernels``, commit 9fbbff38cc12deb5717082c3cdbf7d5592557057, 5 December 2026, a fork of
Halo under Apache-2.0). Changed here: the norm weights get their gradients, so full fine-tuning can use the kernels
(the source returns none and falls back to stock code when a norm weight trains); the backward kernels walk a block
of rows per program and sum the weight gradient in float32 per program; the patch binds per-instance forwards instead
of swapping classes, so FSDP2's wrapped layer classes and activation checkpointing keep working."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# Programs per backward launch that also sums a weight gradient: enough to fill an H200 (132 SMs) several times over,
# few enough that the float32 partial sums stay small (programs x width x 4 bytes, 14 MB at width 6,656).
_WEIGHT_GRAD_PROGRAMS = 528


def _programs(rows: int) -> tuple[int, int]:
    """(programs, rows per program) for a backward that sums a weight gradient over rows."""
    programs = max(1, min(rows, _WEIGHT_GRAD_PROGRAMS))
    per = triton.cdiv(rows, programs)
    return triton.cdiv(rows, per), per


@triton.jit
def _rms(x, width, eps):
    return tl.rsqrt(tl.sum(x * x, 0) / width + eps)


@triton.jit
def _norm_dx(x, grad, scale, rstd, width):
    weighted = grad * scale
    dot = tl.sum(x * weighted, 0)
    return weighted * rstd - x * ((dot / width) * (rstd * rstd * rstd))


@triton.jit
def _junction_fwd(
    X,
    R,
    W,
    V,
    Z,
    Y,
    S,
    T,
    width: tl.constexpr,
    eps: tl.constexpr,
    pre_eps: tl.constexpr,
    PRE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """z = residual + norm_w(x), and with PRE also y = norm_v(z)."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    idx = row * width + cols
    mask = cols < width
    x = tl.load(X + idx, mask, 0).to(tl.float32)
    scale = 1.0 + tl.load(W + cols, mask, 0).to(tl.float32)
    s = _rms(x, width, eps)
    tl.store(S + row, s)
    post = ((x * s) * scale).to(X.dtype.element_ty)
    residual = tl.load(R + idx, mask, 0)
    z = (residual.to(tl.float32) + post.to(tl.float32)).to(X.dtype.element_ty)
    tl.store(Z + idx, z, mask)
    if PRE:
        z32 = z.to(tl.float32)
        t = _rms(z32, width, pre_eps)
        pre_scale = 1.0 + tl.load(V + cols, mask, 0).to(tl.float32)
        tl.store(T + row, t)
        tl.store(Y + idx, (z32 * t) * pre_scale, mask)


@triton.jit
def _junction_bwd(
    X,
    W,
    V,
    Z,
    S,
    T,
    DZ,
    DY,
    DX,
    DR,
    DW,
    DV,
    rows,
    per,
    width: tl.constexpr,
    PRE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Rows [pid * per, (pid + 1) * per): dx, d(residual), and this program's float32 sums of dw and dv."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    colmask = cols < width
    scale = 1.0 + tl.load(W + cols, colmask, 0).to(tl.float32)
    dw = tl.zeros([BLOCK], dtype=tl.float32)
    if PRE:
        pre_scale = 1.0 + tl.load(V + cols, colmask, 0).to(tl.float32)
        dv = tl.zeros([BLOCK], dtype=tl.float32)
    row = pid * per
    end = row + per
    while row < end:
        valid = row < rows
        mask = colmask & valid
        idx = row * width + cols
        dz = tl.load(DZ + idx, mask, 0).to(tl.float32)
        if PRE:
            z = tl.load(Z + idx, mask, 0).to(tl.float32)
            dy = tl.load(DY + idx, mask, 0).to(tl.float32)
            t = tl.load(T + row, valid, 0)
            dv += dy * (z * t)
            contribution = _norm_dx(z, dy, pre_scale, t, width).to(X.dtype.element_ty)
            dz = (dz + contribution.to(tl.float32)).to(X.dtype.element_ty).to(tl.float32)
            tl.store(DR + idx, dz, mask)
        x = tl.load(X + idx, mask, 0).to(tl.float32)
        s = tl.load(S + row, valid, 0)
        dw += dz * (x * s)
        tl.store(DX + idx, _norm_dx(x, dz, scale, s, width), mask)
        row += 1
    tl.store(DW + pid * width + cols, dw, colmask)
    if PRE:
        tl.store(DV + pid * width + cols, dv, colmask)


def _weight_grad(partial: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    return partial.sum(0).to(weight.dtype) if weight.requires_grad else None


class _NormResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, weight, eps, pre_weight, pre_eps):
        width = x.shape[-1]
        rows = x.numel() // width
        x = x.contiguous()
        summed = torch.empty_like(x)
        s = x.new_empty(rows, dtype=torch.float32)
        pre = pre_weight is not None
        normalized, t = (torch.empty_like(summed), torch.empty_like(s)) if pre else (None, None)
        _junction_fwd[(rows,)](
            x,
            residual.contiguous(),
            weight,
            pre_weight,
            summed,
            normalized,
            s,
            t,
            width,
            eps,
            pre_eps,
            pre,
            triton.next_power_of_2(width),
        )
        ctx.save_for_backward(x, weight, pre_weight, summed if pre else None, s, t)
        return (summed, normalized) if pre else (summed,)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_sum, grad_normalized=None):
        x, weight, pre_weight, summed, s, t = ctx.saved_tensors
        width = x.shape[-1]
        rows = s.numel()
        pre = pre_weight is not None
        grad_sum = grad_sum.contiguous()
        if pre and grad_normalized is None:
            grad_normalized = torch.zeros_like(x)
        dx = torch.empty_like(x)
        dr = torch.empty_like(x) if pre else grad_sum
        programs, per = _programs(rows)
        dw = x.new_empty(programs, width, dtype=torch.float32)
        dv = x.new_empty(programs, width, dtype=torch.float32) if pre else None
        _junction_bwd[(programs,)](
            x,
            weight,
            pre_weight,
            summed,
            s,
            t,
            grad_sum,
            grad_normalized.contiguous() if pre else None,
            dx,
            dr,
            dw,
            dv,
            rows,
            per,
            width,
            pre,
            triton.next_power_of_2(width),
        )
        return dx, dr, _weight_grad(dw, weight), None, _weight_grad(dv, pre_weight) if pre else None, None


def norm_residual(x, residual, weight, eps, pre_weight=None, pre_eps=0.0):
    """``residual + norm_w(x)``, and when ``pre_weight`` is given also ``norm_v`` of that sum, each norm centered
    (scale ``1 + weight``). Weights may train."""
    return _NormResidual.apply(x, residual, weight, eps, pre_weight, pre_eps)


@triton.jit
def _row_norm(
    X,
    W,
    S,
    Y,
    DY,
    rows,
    width: tl.constexpr,
    eps: tl.constexpr,
    BACKWARD: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Weightless or frozen-weight norm, ROWS rows per program (from the source unchanged)."""
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, BLOCK)
    idx = row[:, None] * width + col[None, :]
    mask = (row[:, None] < rows) & (col[None, :] < width)
    x = tl.load(X + idx, mask, 0).to(tl.float32)
    if W is not None:
        scale = 1.0 + tl.load(W + col, col < width, 0).to(tl.float32)
    if BACKWARD:
        inv = tl.load(S + row, row < rows, 0)
        g = tl.load(DY + idx, mask, 0).to(tl.float32)
        if W is not None:
            g *= scale[None, :]
        dot = tl.sum(x * g, 1)
        out = g * inv[:, None] - x * ((dot / width) * inv * inv * inv)[:, None]
    else:
        inv = tl.rsqrt(tl.sum(x * x, 1) / width + eps)
        tl.store(S + row, inv, row < rows)
        out = x * inv[:, None]
        if W is not None:
            out *= scale[None, :]
    tl.store(Y + idx, out, mask)


@triton.jit
def _row_norm_bwd_weight(X, W, S, DY, DX, DW, rows, per, width: tl.constexpr, BLOCK: tl.constexpr):
    """Backward of a centered norm whose weight trains: dx per row and this program's float32 sum of dw."""
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    colmask = cols < width
    scale = 1.0 + tl.load(W + cols, colmask, 0).to(tl.float32)
    dw = tl.zeros([BLOCK], dtype=tl.float32)
    row = pid * per
    end = row + per
    while row < end:
        valid = row < rows
        mask = colmask & valid
        idx = row * width + cols
        x = tl.load(X + idx, mask, 0).to(tl.float32)
        g = tl.load(DY + idx, mask, 0).to(tl.float32)
        s = tl.load(S + row, valid, 0)
        dw += g * (x * s)
        tl.store(DX + idx, _norm_dx(x, g, scale, s, width), mask)
        row += 1
    tl.store(DW + pid * width + cols, dw, colmask)


class _RowNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        x = x.contiguous()
        width = x.shape[-1]
        rows = x.numel() // width
        # Narrow attention heads share a program to amortize the row reductions.
        tile = 16 if width <= 256 else 1
        ctx.grid = (triton.cdiv(rows, tile),)
        ctx.params = (rows, width, eps)
        ctx.tile = (tile, triton.next_power_of_2(width))
        inv = x.new_empty(rows, dtype=torch.float32)
        out = torch.empty_like(x)
        _row_norm[ctx.grid](x, weight, inv, out, None, *ctx.params, False, *ctx.tile)
        ctx.save_for_backward(x, weight, inv)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, weight, inv = ctx.saved_tensors
        grad = grad.contiguous()
        dx = torch.empty_like(x)
        if weight is not None and weight.requires_grad:
            rows, width, _ = ctx.params
            programs, per = _programs(rows)
            dw = x.new_empty(programs, width, dtype=torch.float32)
            _row_norm_bwd_weight[(programs,)](x, weight, inv, grad, dx, dw, rows, per, width, ctx.tile[1])
            return dx, _weight_grad(dw, weight), None
        _row_norm[ctx.grid](x, weight, inv, dx, grad, *ctx.params, True, *ctx.tile)
        return dx, None, None


def row_norm(x, eps, centered_weight=None):
    """Normalize the last dimension, optionally scaling by ``1 + centered_weight`` (which may train)."""
    # The attention projections transpose sequence and heads. Work in physical row order so neither direction needs a
    # whole-activation layout copy.
    if x.ndim == 4 and not x.is_contiguous() and x.transpose(1, 2).is_contiguous():
        return _RowNorm.apply(x.transpose(1, 2), centered_weight, eps).transpose(1, 2)
    return _RowNorm.apply(x, centered_weight, eps)


@triton.jit
def _swiglu(G, U, Y, DY, DU, n, BACKWARD: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(G + i, i < n, 0).to(tl.float32)
    u = tl.load(U + i, i < n, 0).to(tl.float32)
    s = tl.sigmoid(g)
    activated = (g * s).to(G.dtype.element_ty).to(tl.float32)
    if BACKWARD:
        grad = tl.load(DY + i, i < n, 0).to(tl.float32)
        # Match the activation-dtype gradient between stock mul and SiLU.
        dact = (grad * u).to(G.dtype.element_ty).to(tl.float32)
        out = dact * (s * (1.0 + g * (1.0 - s)))
        tl.store(DU + i, grad * activated, i < n)
    else:
        out = activated * u
    tl.store(Y + i, out, i < n)


class _SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up):
        gate, up = gate.contiguous(), up.contiguous()
        out = torch.empty_like(gate)
        ctx.grid = (triton.cdiv(gate.numel(), 512),)
        _swiglu[ctx.grid](gate, up, out, None, None, gate.numel(), False, 512)
        ctx.save_for_backward(gate, up)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        gate, up = ctx.saved_tensors
        dg, du = torch.empty_like(gate), torch.empty_like(up)
        _swiglu[ctx.grid](gate, up, dg, grad.contiguous(), du, gate.numel(), True, 512)
        return dg, du


def swiglu(gate, up):
    """``silu(gate) * up`` with the projection dtype's intermediate rounding."""
    return _SwiGLU.apply(gate, up)
