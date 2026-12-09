"""Expert biases added inside the GLU combine and the weighted unpermute, for rows sorted by expert. Each kernel adds
the bias to the product's bf16 value and rounds the sum to bf16 before using it, as the separate bf16 add did, so the
values and gradients are those of ``out + MoEExpertBiasGather.apply(bias, eids)`` without the gathered bias and the
sum ever being written. Off CUDA the same sums run eagerly."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.fused_glu import (
    _CLAMPED_SILU,
    GluCombine,
    _as_rows,
    _clamped_glu_terms,
    _glu_launch,
    fused_glu_enabled,
)
from halo.kernels.moe_permute import _BLOCK_H, padded_gather_reduce, wire_rows


def bias_fold_applies(combine: GluCombine, dtype: torch.dtype, *biases: torch.Tensor | None) -> bool:
    """The kernels cover the clamped-SiLU combines over bf16 rows with bf16 biases."""
    return (
        fused_glu_enabled()
        and combine.activation == _CLAMPED_SILU
        and dtype == torch.bfloat16
        and all(bias is not None and bias.dtype == dtype for bias in biases)
    )


def _expert_onehot(eids: torch.Tensor, num_experts: int, dtype: torch.dtype) -> torch.Tensor:
    """As ``MoEExpertBiasGather`` builds it, so ``onehot @ grad`` is the same product."""
    return (torch.arange(num_experts, device=eids.device).unsqueeze(1) == eids).to(dtype)


# Rows per program of the bias-gradient sum: few enough partials to sum after, enough programs to fill an H200.
_BIAS_GRAD_ROWS = 512
# tl.dot's smallest operand side; the one-hot pads the local experts up to it.
_BIAS_GRAD_MIN_EXPERTS = 16


@triton.jit(do_not_specialize=["n_rows"])
def _expert_bias_grad_kernel(
    grad_ptr,
    eid_ptr,
    partial_ptr,
    n_rows,
    width,
    stride_row,
    NUM_EXPERTS: tl.constexpr,
    EXPERT_BLOCK: tl.constexpr,
    ROWS_PER_PROGRAM: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """One program's column sums per expert over ``ROWS_PER_PROGRAM`` rows, as ``onehot(eids)ᵀ @ grad`` on the tensor
    cores with fp32 accumulation, into ``partial[program, expert, col]``."""
    program = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_W + tl.arange(0, BLOCK_W)
    col_mask = cols < width
    experts = tl.arange(0, EXPERT_BLOCK)
    acc = tl.zeros((EXPERT_BLOCK, BLOCK_W), dtype=tl.float32)
    first = program.to(tl.int64) * ROWS_PER_PROGRAM
    for start in range(0, ROWS_PER_PROGRAM, BLOCK_R):
        rows = first + start + tl.arange(0, BLOCK_R)
        in_rows = rows < n_rows
        eids = tl.load(eid_ptr + rows, mask=in_rows, other=-1)
        grad = tl.load(
            grad_ptr + rows[:, None] * stride_row + cols[None, :], mask=in_rows[:, None] & col_mask[None, :], other=0.0
        )
        onehot_t = (experts[:, None] == eids[None, :]).to(grad.dtype)
        acc = tl.dot(onehot_t, grad, acc)
    out = partial_ptr + (program.to(tl.int64) * NUM_EXPERTS + experts[:, None]) * width + cols[None, :]
    tl.store(out, acc, mask=(experts[:, None] < NUM_EXPERTS) & col_mask[None, :])


def expert_bias_grad(grad: torch.Tensor, eids: torch.Tensor, num_experts: int) -> torch.Tensor:
    """``onehot(eids)ᵀ @ grad``, the bias gradient of ``[rows, W]`` products sorted by expert, in ``grad``'s dtype from
    fp32 sums. On CUDA one pass reads ``grad`` at any row count (cuBLAS picks a slow kernel for an odd one, and loads it
    mid-run); the partial sums add in a fixed order, so the result repeats its bits."""
    if not (
        grad.is_cuda and grad.dtype in (torch.bfloat16, torch.float16) and grad.dim() == 2 and grad.stride(-1) == 1
    ):
        return _expert_onehot(eids, num_experts, grad.dtype) @ grad
    n_rows, width = grad.shape
    programs = max(1, triton.cdiv(n_rows, _BIAS_GRAD_ROWS))
    partial = torch.empty((programs, num_experts, width), device=grad.device, dtype=torch.float32)
    block_w = 128
    _expert_bias_grad_kernel[(programs, triton.cdiv(width, block_w))](
        grad,
        eids.contiguous(),
        partial,
        n_rows,
        width,
        grad.stride(0),
        NUM_EXPERTS=num_experts,
        EXPERT_BLOCK=max(_BIAS_GRAD_MIN_EXPERTS, triton.next_power_of_2(num_experts)),
        ROWS_PER_PROGRAM=_BIAS_GRAD_ROWS,
        BLOCK_R=64,
        BLOCK_W=block_w,
    )
    return partial.sum(0).to(grad.dtype)


def warm_expert_bias_grad(num_experts: int, widths: tuple[int, ...], device: torch.device, dtype: torch.dtype) -> None:
    """Compile :func:`expert_bias_grad` for each width, as its first launch would otherwise run inside a backward's
    DeepEP span."""
    eids = torch.zeros(1, device=device, dtype=torch.long)
    for width in set(widths):
        expert_bias_grad(torch.zeros((1, width), device=device, dtype=dtype), eids, num_experts)


@triton.jit(do_not_specialize=["n_rows"])
def _glu_bias_fwd_kernel(
    gate_ptr,
    up_ptr,
    gate_bias_ptr,
    up_bias_ptr,
    eid_ptr,
    out_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    alpha,
    limit,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        in_rows = row < n_rows
        mask = col_mask & in_rows
        expert = tl.load(eid_ptr + row, mask=in_rows, other=0).to(tl.int64)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)
        gate_bias = tl.load(gate_bias_ptr + expert * width + cols, mask=mask, other=0.0).to(tl.float32)
        up_bias = tl.load(up_bias_ptr + expert * width + cols, mask=mask, other=0.0).to(tl.float32)
        # Through bf16, as the bf16 add stored its sum.
        gate = (gate + gate_bias).to(tl.bfloat16).to(tl.float32)
        up = (up + up_bias).to(tl.bfloat16).to(tl.float32)
        activated, up_g, _, _, _ = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
        tl.store(out_ptr + row * width + cols, activated * up_g, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _glu_bias_bwd_kernel(
    gate_ptr,
    up_ptr,
    gate_bias_ptr,
    up_bias_ptr,
    eid_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    alpha,
    limit,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        in_rows = row < n_rows
        mask = col_mask & in_rows
        expert = tl.load(eid_ptr + row, mask=in_rows, other=0).to(tl.int64)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)
        gate_bias = tl.load(gate_bias_ptr + expert * width + cols, mask=mask, other=0.0).to(tl.float32)
        up_bias = tl.load(up_bias_ptr + expert * width + cols, mask=mask, other=0.0).to(tl.float32)
        gate = (gate + gate_bias).to(tl.bfloat16).to(tl.float32)
        up = (up + up_bias).to(tl.bfloat16).to(tl.float32)
        dout = tl.load(dout_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
        activated, up_g, gate_a, s, glu = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
        dglu = s + gate_a * alpha * s * (1.0 - s)
        up_in = tl.where((up >= -limit) & (up <= limit), 1.0, 0.0)
        gate_in = tl.where(glu <= limit, 1.0, 0.0) if CLAMP_ACTIVATED else tl.where(gate <= limit, 1.0, 0.0)
        tl.store(dgate_ptr + row * width + cols, dout * up_g * dglu * gate_in, mask=mask)
        tl.store(dup_ptr + row * width + cols, dout * activated * up_in, mask=mask)


def _combine_args(combine: GluCombine) -> dict:
    return {"CLAMP_ACTIVATED": combine.clamp_activated, "UP_PLUS_ONE": combine.up_plus_one}


class BiasedGluCombine(torch.autograd.Function):
    """``combine(gate + gate_bias[eids], up + up_bias[eids])`` over ``[rows, M]`` products sorted by expert."""

    @staticmethod
    def forward(ctx, gate, up, gate_bias, up_bias, eids, combine: GluCombine):
        gate, up, eids = _as_rows(gate), _as_rows(up), eids.contiguous()
        ctx.save_for_backward(gate, up, gate_bias, up_bias, eids)
        ctx.combine = combine
        if not gate.is_cuda:
            return combine._eager(gate + gate_bias.index_select(0, eids), up + up_bias.index_select(0, eids))
        n_rows, width = gate.shape
        out = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
        grid, tile = _glu_launch(n_rows, width)
        _glu_bias_fwd_kernel[grid](
            gate,
            up,
            gate_bias.contiguous(),
            up_bias.contiguous(),
            eids,
            out,
            n_rows,
            width,
            gate.stride(0),
            up.stride(0),
            combine.alpha,
            combine.limit,
            **_combine_args(combine),
            **tile,
        )
        return out

    @staticmethod
    def backward(ctx, grad_out):
        gate, up, gate_bias, up_bias, eids = ctx.saved_tensors
        combine = ctx.combine
        if not gate.is_cuda:
            with torch.enable_grad():
                biased = [
                    (rows + bias.index_select(0, eids)).detach().requires_grad_()
                    for rows, bias in ((gate, gate_bias), (up, up_bias))
                ]
                dgate, dup = torch.autograd.grad(combine._eager(*biased), biased, grad_out)
        else:
            n_rows, width = gate.shape
            dgate, dup = torch.empty_like(gate), torch.empty_like(up)
            grid, tile = _glu_launch(n_rows, width)
            _glu_bias_bwd_kernel[grid](
                gate,
                up,
                gate_bias.contiguous(),
                up_bias.contiguous(),
                eids,
                grad_out.contiguous().view(n_rows, width),
                dgate,
                dup,
                n_rows,
                width,
                gate.stride(0),
                up.stride(0),
                combine.alpha,
                combine.limit,
                **_combine_args(combine),
                **tile,
            )
        experts = gate_bias.shape[0]
        return dgate, dup, expert_bias_grad(dgate, eids, experts), expert_bias_grad(dup, eids, experts), None, None


@triton.jit(do_not_specialize=["n_src"])
def _gather_reduce_bias_kernel(
    src_ptr,
    bias_ptr,
    eid_ptr,
    weight_ptr,
    inv_map_ptr,
    out_ptr,
    n_src,
    hidden,
    out_width,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    # ``out`` rows are ``out_width`` wide (moe_permute.wire_rows); the columns past ``hidden`` get zeros.
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        src_row = tl.load(inv_map_ptr + row * TOP_K + k)
        valid = src_row < n_src
        expert = tl.load(eid_ptr + src_row, mask=valid, other=0).to(tl.int64)
        vals = tl.load(src_ptr + src_row * hidden + cols, mask=col_mask & valid, other=0.0).to(tl.float32)
        bias = tl.load(bias_ptr + expert * hidden + cols, mask=col_mask & valid, other=0.0).to(tl.float32)
        vals = (vals + bias).to(tl.bfloat16).to(tl.float32)
        vals = vals * tl.load(weight_ptr + src_row, mask=valid, other=0.0).to(tl.float32)
        acc += vals
    tl.store(out_ptr + row * out_width + cols, acc, mask=cols < out_width)


@triton.jit(do_not_specialize=["grad_out_stride"])
def _weighted_unpermute_bias_bwd_kernel(
    grad_out_ptr,
    expert_out_ptr,
    bias_ptr,
    eid_ptr,
    weight_ptr,
    token_idx_ptr,
    grad_expert_ptr,
    grad_weight_ptr,
    hidden,
    grad_out_stride,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    token = tl.load(token_idx_ptr + row).to(tl.int64)
    expert = tl.load(eid_ptr + row).to(tl.int64)
    weight = tl.load(weight_ptr + row).to(tl.float32)
    dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < hidden
        grad = tl.load(grad_out_ptr + token * grad_out_stride + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(grad_expert_ptr + row * hidden + cols, grad * weight, mask=mask)
        y = tl.load(expert_out_ptr + row * hidden + cols, mask=mask, other=0.0).to(tl.float32)
        bias = tl.load(bias_ptr + expert * hidden + cols, mask=mask, other=0.0).to(tl.float32)
        dot += grad * (y + bias).to(tl.bfloat16).to(tl.float32)
    tl.store(grad_weight_ptr + row, tl.sum(dot, axis=0))


class BiasedWeightedUnpermute(torch.autograd.Function):
    """``MoEWeightedUnpermute`` over ``expert_out + bias[eids]``, with ``MoEExpertBiasGather``'s bias gradient."""

    @staticmethod
    def forward(ctx, expert_out, bias, eids, weights, sorted_token_idx, inv_map):
        expert_out, weights, eids = expert_out.contiguous(), weights.contiguous(), eids.contiguous()
        ctx.save_for_backward(expert_out, bias, eids, weights, sorted_token_idx.contiguous())
        if not expert_out.is_cuda:
            return padded_gather_reduce(expert_out + bias.index_select(0, eids), inv_map, weights)
        n_out, top_k = inv_map.shape
        hidden = expert_out.shape[-1]
        full, out = wire_rows(n_out, hidden, expert_out.device, expert_out.dtype)
        if n_out:
            _gather_reduce_bias_kernel[(n_out, triton.cdiv(full.shape[1], _BLOCK_H))](
                expert_out,
                bias.contiguous(),
                eids,
                weights,
                inv_map.contiguous(),
                full,
                expert_out.shape[0],
                hidden,
                full.shape[1],
                TOP_K=top_k,
                BLOCK_H=_BLOCK_H,
            )
        return out

    @staticmethod
    def backward(ctx, grad_out):
        expert_out, bias, eids, weights, sorted_token_idx = ctx.saved_tensors
        if not grad_out.is_cuda:
            gathered = grad_out.index_select(0, sorted_token_idx)
            grad_expert = gathered * weights.unsqueeze(-1).to(gathered.dtype)
            accumulate = torch.promote_types(expert_out.dtype, torch.float32)
            biased = expert_out + bias.index_select(0, eids)
            grad_weights = (gathered.to(accumulate) * biased.to(accumulate)).sum(-1)
        else:
            n_sorted, hidden = sorted_token_idx.shape[0], grad_out.shape[-1]
            if grad_out.stride(-1) != 1:
                grad_out = grad_out.contiguous()
            grad_expert = torch.empty((n_sorted, hidden), device=grad_out.device, dtype=grad_out.dtype)
            grad_weights = torch.empty(n_sorted, device=grad_out.device, dtype=torch.float32)
            if n_sorted:
                _weighted_unpermute_bias_bwd_kernel[(n_sorted,)](
                    grad_out,
                    expert_out,
                    bias.contiguous(),
                    eids,
                    weights,
                    sorted_token_idx,
                    grad_expert,
                    grad_weights,
                    hidden,
                    grad_out.stride(0),
                    BLOCK_H=_BLOCK_H,
                )
        return (
            grad_expert,
            expert_bias_grad(grad_expert, eids, bias.shape[0]),
            None,
            grad_weights.to(weights.dtype),
            None,
            None,
        )
