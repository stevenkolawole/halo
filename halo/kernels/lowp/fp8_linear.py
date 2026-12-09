"""FP8 products for the dense linear layers of the text decoder, on PyTorch's own ``torch._scaled_mm`` (Hopper's FP8
tensor cores). Weights, gradients and optimizer state stay in their own dtype; each product casts its two operands to FP8
on the fly and returns bf16 (a straight-through estimator, as in torchao's float8 training).

Modes, per product of ``y = x @ W.T``, ``grad_x = g @ W`` and ``grad_W = g.T @ x``:
- ``forward_backward``: all three in FP8.
- ``backward``: the forward in bf16, so the loss is that of bf16 by construction; the two backward products in FP8
  (DeepSeek-V3 keeps the forward precise in the same way).

Scaling: ``tensorwise`` (one scale per operand; e4m3 operands, e5m2 for the output gradient) or ``rowwise`` (one scale
per row of the left operand and per column of the right one along the contracted axis, all e4m3; Hopper and newer).
Norms, embeddings and the output layer are not touched: only ``nn.Linear`` modules inside decoder layers change."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from contextlib import contextmanager
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.env import env_flag

logger = logging.getLogger(__name__)

Fp8Mode = Literal["off", "forward_backward", "backward"]
Fp8Scaling = Literal["tensorwise", "rowwise"]
E4M3, E5M2 = torch.float8_e4m3fn, torch.float8_e5m2
# _scaled_mm contracts over multiples of 16 and needs the right operand's two sizes to be multiples of 16.
ALIGN = 16
_AMAX_FLOOR = 1e-12


class _State:
    mode: Fp8Mode = "off"
    scaling: Fp8Scaling = "tensorwise"
    calls = 0


STATE = _State()


def _cast(t: torch.Tensor, dtype: torch.dtype, dim: int | None) -> tuple[torch.Tensor, torch.Tensor]:
    """``(q, inverse_scale)``: ``q`` in ``dtype`` with ``q * inverse_scale`` close to ``t``. One scale for the tensor
    (``dim`` None) or one per slice reduced over ``dim``, kept as a size-1 axis."""
    top = torch.finfo(dtype).max
    amax = (t.abs().amax() if dim is None else t.abs().amax(dim=dim, keepdim=True)).float().clamp(min=_AMAX_FLOOR)
    scale = top / amax
    return (t.float() * scale).clamp(-top, top).to(dtype), scale.reciprocal()


if not env_flag("HALO_FP8_EAGER_CASTS"):
    # One fused reduction and one fused cast in place of six element-wise kernels per operand.
    _cast = torch.compile(_cast, dynamic=True)


def _product(a: torch.Tensor, a_scale: torch.Tensor, b: torch.Tensor, b_scale: torch.Tensor) -> torch.Tensor:
    """``a [M, K]`` row-major times ``b [K, N]`` column-major, both FP8, in bf16. Off CUDA (a CPU rehearsal) the same
    product is computed by dequantizing, which ``_scaled_mm`` on a CPU does only for scalar scales."""
    if a.is_cuda:
        return torch._scaled_mm(a, b, scale_a=a_scale, scale_b=b_scale, out_dtype=torch.bfloat16)
    return ((a.float() * a_scale) @ (b.float() * b_scale)).to(torch.bfloat16)


def _pad_rows(t: torch.Tensor) -> torch.Tensor:
    return F.pad(t, (0, 0, 0, -t.shape[0] % ALIGN)) if t.shape[0] % ALIGN else t


def _forward_fp8(x: torch.Tensor, weight: torch.Tensor, rowwise: bool) -> torch.Tensor:
    """``x [M, K] @ W.T``: rows of x and rows of W (columns of W.T) are scaled along K."""
    xq, xs = _cast(x, E4M3, 1 if rowwise else None)
    wq, ws = _cast(weight, E4M3, 1 if rowwise else None)
    return _product(xq, xs, wq.t(), ws.t() if rowwise else ws)


def _input_gradient_fp8(g: torch.Tensor, weight: torch.Tensor, rowwise: bool) -> torch.Tensor:
    """``g [M, N] @ W [N, K]``, contracted over N."""
    gq, gs = _cast(g, E4M3 if rowwise else E5M2, 1 if rowwise else None)
    wq, ws = _cast(weight.t().contiguous(), E4M3, 1 if rowwise else None)  # [K, N], rows scaled along N
    return _product(gq, gs, wq.t(), ws.t() if rowwise else ws)


def _weight_gradient_fp8(g: torch.Tensor, x: torch.Tensor, rowwise: bool) -> torch.Tensor:
    """``g.T [N, M] @ x [M, K]``, contracted over the tokens M (padded with zero rows to a multiple of 16)."""
    g, x = _pad_rows(g), _pad_rows(x)
    gq, gs = _cast(g.t().contiguous(), E4M3 if rowwise else E5M2, 1 if rowwise else None)
    xq, xs = _cast(x.t().contiguous(), E4M3, 1 if rowwise else None)  # [K, M], rows scaled along M
    return _product(gq, gs, xq.t(), xs.t() if rowwise else xs)


class _Fp8Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, forward_fp8: bool, rowwise: bool):
        flat = x.reshape(-1, x.shape[-1])
        if forward_fp8:
            out = _forward_fp8(flat, weight, rowwise)
            out = out + bias if bias is not None else out
        else:
            out = F.linear(flat, weight, bias)
        ctx.save_for_backward(flat, weight)
        ctx.rowwise, ctx.has_bias, ctx.shape = rowwise, bias is not None, x.shape
        return out.reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad):
        flat, weight = ctx.saved_tensors
        g = grad.reshape(-1, grad.shape[-1]).to(torch.bfloat16)
        grad_x = _input_gradient_fp8(g, weight, ctx.rowwise).to(flat.dtype) if ctx.needs_input_grad[0] else None
        grad_w = _weight_gradient_fp8(g, flat, ctx.rowwise).to(weight.dtype) if ctx.needs_input_grad[1] else None
        grad_b = g.sum(0).to(weight.dtype) if ctx.has_bias and ctx.needs_input_grad[2] else None
        return (grad_x.reshape(ctx.shape) if grad_x is not None else None), grad_w, grad_b, None, None


def _fp8_forward(self: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    if STATE.mode == "off" or x.dtype != torch.bfloat16 or self.weight.dtype != torch.bfloat16:
        return F.linear(x, self.weight, self.bias)
    if not STATE.calls:
        logger.info("First FP8 product: %s, %s scaling, input %s.", STATE.mode, STATE.scaling, tuple(x.shape))
    STATE.calls += 1
    return _Fp8Linear.apply(x, self.weight, self.bias, STATE.mode == "forward_backward", STATE.scaling == "rowwise")


def apply_fp8_linears(layers: Iterable[nn.Module], mode: Fp8Mode, scaling: Fp8Scaling = "tensorwise") -> int:
    """Installs the FP8 forward on every ``nn.Linear`` inside ``layers`` (the text decoder's layers) whose sizes
    ``_scaled_mm`` accepts, and sets the mode; returns the count. A no-grad forward of these layers runs as the training forward does,
    so scores taken without a gradient (old log-probabilities) match the trained forward; a separate reference model is
    not converted."""
    if mode not in ("forward_backward", "backward") or scaling not in ("tensorwise", "rowwise"):
        raise ValueError(
            f"fp8_linears={mode!r}, fp8_scaling={scaling!r}: expected forward_backward or backward, and tensorwise or rowwise"
        )
    converted = 0
    for layer in layers:
        for module in layer.modules():
            if isinstance(module, nn.Linear) and module.in_features % ALIGN == 0 and module.out_features % ALIGN == 0:
                if "forward" in vars(module):
                    raise RuntimeError(
                        f"{type(module).__name__} already carries an instance forward; FP8 cannot wrap it"
                    )
                module.forward = _fp8_forward.__get__(module)
                converted += 1
    if not converted:
        raise RuntimeError(f"fp8_linears={mode!r} found no decoder linear layer to convert")
    STATE.mode, STATE.scaling = mode, scaling
    logger.info("FP8 products (%s, %s scaling) on %d decoder linear layers.", mode, scaling, converted)
    return converted


@contextmanager
def fp8_mode(mode: Fp8Mode, scaling: Fp8Scaling = "tensorwise"):
    """Switches the mode of layers already converted, for the length of the block."""
    before = STATE.mode, STATE.scaling
    STATE.mode, STATE.scaling = mode, scaling
    try:
        yield
    finally:
        STATE.mode, STATE.scaling = before
