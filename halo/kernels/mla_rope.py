"""Triton kernels for the glue between MLA's projections and attention, as Mistral 4 runs it with interleaved rotary
dims: the query's rotation, scale and concatenation, and the key's rotation, head broadcast and concatenation, each one
launch per direction. Every intermediate is rounded to the states' dtype where the eager ops round it, so the outputs
and the query's and nope parts' gradients equal the eager ones bit for bit; the rotated key's gradient sums its heads in
fp32 in head order. Sizes are runtime arguments left unspecialized."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _round(x, DTYPE: tl.constexpr):
    """``x`` rounded to ``DTYPE`` as an eager op rounds it, kept in fp32. In integer ops for bf16 (round to nearest
    even), and through an opaque move for fp32, so the compiler fuses no product into a later add."""
    if tl.bfloat16 == DTYPE:
        bits = x.to(tl.uint32, bitcast=True)
        bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
        return bits.to(tl.float32, bitcast=True)
    return tl.inline_asm_elementwise("mov.b32 $0, $1;", "=r,r", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit(do_not_specialize=["heads", "nope", "half"])
def _query_fwd_kernel(
    q_ptr, cos_ptr, sin_ptr, scale_ptr, out_ptr, heads, nope, half, NOPE_P: tl.constexpr, HALF_P: tl.constexpr
):
    # q: [rows, heads, nope + 2 * half] in projection order; out: the same shape, rotary dims de-interleaved.
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    width = nope + 2 * half
    base = (row * heads + head) * width
    dtype = out_ptr.dtype.element_ty
    scale = tl.load(scale_ptr + row).to(tl.float32)
    n = tl.arange(0, NOPE_P)
    x = tl.load(q_ptr + base + n, mask=n < nope, other=0.0).to(tl.float32)
    tl.store(out_ptr + base + n, _round(x * scale, dtype).to(dtype), mask=n < nope)
    p = tl.arange(0, HALF_P)
    on = p < half
    x1 = tl.load(q_ptr + base + nope + 2 * p, mask=on, other=0.0).to(tl.float32)
    x2 = tl.load(q_ptr + base + nope + 2 * p + 1, mask=on, other=0.0).to(tl.float32)
    c = tl.load(cos_ptr + row * 2 * half + p, mask=on, other=0.0).to(tl.float32)
    s = tl.load(sin_ptr + row * 2 * half + p, mask=on, other=0.0).to(tl.float32)
    first = _round(_round(x1 * c, dtype) - _round(x2 * s, dtype), dtype)
    second = _round(_round(x2 * c, dtype) + _round(x1 * s, dtype), dtype)
    tl.store(out_ptr + base + nope + p, _round(first * scale, dtype).to(dtype), mask=on)
    tl.store(out_ptr + base + nope + half + p, _round(second * scale, dtype).to(dtype), mask=on)


@triton.jit(do_not_specialize=["heads", "nope", "half"])
def _query_bwd_kernel(
    g_ptr, cos_ptr, sin_ptr, scale_ptr, dq_ptr, heads, nope, half, NOPE_P: tl.constexpr, HALF_P: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    width = nope + 2 * half
    base = (row * heads + head) * width
    dtype = dq_ptr.dtype.element_ty
    scale = tl.load(scale_ptr + row).to(tl.float32)
    n = tl.arange(0, NOPE_P)
    g = tl.load(g_ptr + base + n, mask=n < nope, other=0.0).to(tl.float32)
    tl.store(dq_ptr + base + n, _round(g * scale, dtype).to(dtype), mask=n < nope)
    p = tl.arange(0, HALF_P)
    on = p < half
    g1 = _round(tl.load(g_ptr + base + nope + p, mask=on, other=0.0).to(tl.float32) * scale, dtype)
    g2 = _round(tl.load(g_ptr + base + nope + half + p, mask=on, other=0.0).to(tl.float32) * scale, dtype)
    c = tl.load(cos_ptr + row * 2 * half + p, mask=on, other=0.0).to(tl.float32)
    s = tl.load(sin_ptr + row * 2 * half + p, mask=on, other=0.0).to(tl.float32)
    d1 = _round(g1 * c, dtype) + _round(g2 * s, dtype)
    d2 = _round(g2 * c, dtype) - _round(g1 * s, dtype)
    tl.store(dq_ptr + base + nope + 2 * p, _round(d1, dtype).to(dtype), mask=on)
    tl.store(dq_ptr + base + nope + 2 * p + 1, _round(d2, dtype).to(dtype), mask=on)


@triton.jit(do_not_specialize=["heads", "nope", "kv_width", "half"])
def _key_fwd_kernel(
    kv_ptr, rot_ptr, cos_ptr, sin_ptr, out_ptr, heads, nope, kv_width, half, NOPE_P: tl.constexpr, HALF_P: tl.constexpr
):
    # kv: [rows, heads, kv_width] whose first ``nope`` dims are the key's; rot: [rows, 2 * half] interleaved.
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    dtype = out_ptr.dtype.element_ty
    out = out_ptr + (row * heads + head) * (nope + 2 * half)
    n = tl.arange(0, NOPE_P)
    tl.store(out + n, tl.load(kv_ptr + (row * heads + head) * kv_width + n, mask=n < nope, other=0.0), mask=n < nope)
    p = tl.arange(0, HALF_P)
    on = p < half
    x1 = tl.load(rot_ptr + row * 2 * half + 2 * p, mask=on, other=0.0).to(tl.float32)
    x2 = tl.load(rot_ptr + row * 2 * half + 2 * p + 1, mask=on, other=0.0).to(tl.float32)
    c = tl.load(cos_ptr + row * 2 * half + p, mask=on, other=0.0).to(tl.float32)
    s = tl.load(sin_ptr + row * 2 * half + p, mask=on, other=0.0).to(tl.float32)
    first = _round(x1 * c, dtype) - _round(x2 * s, dtype)
    second = _round(x2 * c, dtype) + _round(x1 * s, dtype)
    tl.store(out + nope + p, _round(first, dtype).to(dtype), mask=on)
    tl.store(out + nope + half + p, _round(second, dtype).to(dtype), mask=on)


@triton.jit(do_not_specialize=["heads", "nope", "kv_width", "half"])
def _key_bwd_kernel(
    g_ptr, cos_ptr, sin_ptr, dkv_ptr, drot_ptr, heads, nope, kv_width, half, NOPE_P: tl.constexpr, HALF_P: tl.constexpr
):
    # One program per row: the nope gradient of every head into dkv's first ``nope`` dims (the rest zero), and the
    # rotated key's gradient summed over heads in fp32, rounded once, then rotated back.
    row = tl.program_id(0).to(tl.int64)
    dtype = drot_ptr.dtype.element_ty
    width = nope + 2 * half
    n = tl.arange(0, NOPE_P)
    p = tl.arange(0, HALF_P)
    on = p < half
    g1 = tl.zeros((HALF_P,), dtype=tl.float32)
    g2 = tl.zeros((HALF_P,), dtype=tl.float32)
    for head in range(0, heads):
        g = g_ptr + (row * heads + head) * width
        dkv = dkv_ptr + (row * heads + head) * kv_width
        tl.store(dkv + n, tl.load(g + n, mask=n < nope, other=0.0), mask=n < nope)
        for start in range(nope, kv_width, NOPE_P):
            cols = start + n
            tl.store(dkv + cols, tl.zeros((NOPE_P,), dtype=dtype), mask=cols < kv_width)
        g1 += tl.load(g + nope + p, mask=on, other=0.0).to(tl.float32)
        g2 += tl.load(g + nope + half + p, mask=on, other=0.0).to(tl.float32)
    g1 = _round(g1, dtype)
    g2 = _round(g2, dtype)
    c = tl.load(cos_ptr + row * 2 * half + p, mask=on, other=0.0).to(tl.float32)
    s = tl.load(sin_ptr + row * 2 * half + p, mask=on, other=0.0).to(tl.float32)
    d1 = _round(g1 * c, dtype) + _round(g2 * s, dtype)
    d2 = _round(g2 * c, dtype) - _round(g1 * s, dtype)
    tl.store(drot_ptr + row * 2 * half + 2 * p, _round(d1, dtype).to(dtype), mask=on)
    tl.store(drot_ptr + row * 2 * half + 2 * p + 1, _round(d2, dtype).to(dtype), mask=on)


def _pads(nope: int, half: int) -> dict:
    return {"NOPE_P": triton.next_power_of_2(nope), "HALF_P": triton.next_power_of_2(half)}


class MLAQuery(torch.autograd.Function):
    """``cat(q_nope, rope_interleaved(q_rot)) * scale`` on ``q`` of shape [batch, seq, heads, nope + 2 * half];
    ``cos``/``sin`` [batch, seq, 2 * half] as ``cat(freqs, freqs)``; ``scale`` [batch, seq] in ``q``'s dtype."""

    @staticmethod
    def forward(ctx, q, cos, sin, scale, nope):
        q = q.contiguous()
        batch, seq, heads, width = q.shape
        half = (width - nope) // 2
        cos, sin, scale = cos.contiguous(), sin.contiguous(), scale.contiguous()
        out = torch.empty_like(q)
        _query_fwd_kernel[(batch * seq, heads)](q, cos, sin, scale, out, heads, nope, half, **_pads(nope, half))
        ctx.save_for_backward(cos, sin, scale)
        ctx.nope = nope
        return out

    @staticmethod
    def backward(ctx, grad):
        cos, sin, scale = ctx.saved_tensors
        grad = grad.contiguous()
        batch, seq, heads, width = grad.shape
        half = (width - ctx.nope) // 2
        dq = torch.empty_like(grad)
        _query_bwd_kernel[(batch * seq, heads)](
            grad, cos, sin, scale, dq, heads, ctx.nope, half, **_pads(ctx.nope, half)
        )
        return dq, None, None, None, None


class MLAKey(torch.autograd.Function):
    """``cat(kv[..., :nope], rope_interleaved(rot) broadcast to every head)`` for ``kv`` of shape [batch, seq, heads,
    kv_width] and ``rot`` [batch, seq, 2 * half]; returns [batch, seq, heads, nope + 2 * half]."""

    @staticmethod
    def forward(ctx, kv, rot, cos, sin, nope):
        kv, rot, cos, sin = kv.contiguous(), rot.contiguous(), cos.contiguous(), sin.contiguous()
        batch, seq, heads, kv_width = kv.shape
        half = rot.shape[-1] // 2
        out = kv.new_empty(batch, seq, heads, nope + 2 * half)
        _key_fwd_kernel[(batch * seq, heads)](kv, rot, cos, sin, out, heads, nope, kv_width, half, **_pads(nope, half))
        ctx.save_for_backward(cos, sin)
        ctx.nope, ctx.kv_shape, ctx.rot_shape = nope, kv.shape, rot.shape
        return out

    @staticmethod
    def backward(ctx, grad):
        cos, sin = ctx.saved_tensors
        grad = grad.contiguous()
        batch, seq, heads, kv_width = ctx.kv_shape
        half = ctx.rot_shape[-1] // 2
        dkv = grad.new_empty(ctx.kv_shape)
        drot = grad.new_empty(ctx.rot_shape)
        _key_bwd_kernel[(batch * seq,)](
            grad, cos, sin, dkv, drot, heads, ctx.nope, kv_width, half, **_pads(ctx.nope, half)
        )
        return dkv, drot, None, None, None
