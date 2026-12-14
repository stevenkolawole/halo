#!/usr/bin/env python
"""Every matmul of Gemma 4's global-attention matmul path, forward and backward, sees operands whose contiguous dimension,
row stride, batch stride and offset are multiples of 8 elements (16 bytes in bf16). On B200 an unaligned operand sends
cuBLAS to its SM75 CUTLASS align1 kernels (60 ms a step in runs/blackwell_decompose/gemma_b200_sm75_who.json, traced on
ae30fcf2, before the key padding of e132e345). Shapes are the kit model's global layers (16 heads, 2 KV heads, head 512)
with odd token counts."""

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from halo.models.attention import sdpa_flex_sliding as attention

GEMMS = {torch.ops.aten.bmm.default, torch.ops.aten.mm.default, torch.ops.aten.baddbmm.default}


class _Gemms(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.calls = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in GEMMS:
            self.calls.append(
                [(tuple(a.shape), a.stride(), a.storage_offset()) for a in args if isinstance(a, torch.Tensor)]
            )
        return func(*args, **(kwargs or {}))


def _misaligned(shape, stride, offset):
    """A GEMM operand is aligned when one of its last two dims is contiguous and the other strides, the contiguous
    dimension's size and the offset are multiples of 8."""
    if offset % 8:
        return "offset"
    rows, cols = shape[-2:]
    row_stride, col_stride = stride[-2:]
    if col_stride == 1:
        inner, outer = cols, row_stride
    elif row_stride == 1:
        inner, outer = rows, col_stride
    else:
        return "no contiguous dimension"
    batch = stride[0] if len(shape) == 3 and shape[0] > 1 else 8
    if inner % 8 or outer % 8 or batch % 8:
        return f"inner {inner}, stride {outer}, batch stride {batch}"
    return None


@pytest.mark.parametrize("tokens", [37, 41, 3551])
@pytest.mark.parametrize("causal", [True, False])
def test_every_gemm_operand_is_aligned(tokens, causal):
    if tokens > 100 and not causal:
        pytest.skip("one long case is enough")
    torch.manual_seed(0)
    query = torch.randn(1, 16, tokens, 512, requires_grad=True)
    key = torch.randn(1, 2, tokens, 512, requires_grad=True)
    value = torch.randn(1, 2, tokens, 512, requires_grad=True)
    mask = None if causal else torch.ones(1, 1, tokens, tokens, dtype=torch.bool).tril()
    with _Gemms() as seen:
        out = attention._matmul_global_attention(query, key, value, mask, 0.05, causal)
        out.square().sum().backward()
    assert len(seen.calls) >= 6, seen.calls  # 2 forward and 4 backward products
    bad = [(call, why) for call in seen.calls for op in call if (why := _misaligned(*op))]
    assert not bad, bad


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
