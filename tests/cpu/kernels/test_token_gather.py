#!/usr/bin/env python
"""The segment-sum backward of a token gather against the fp32 ``index_add_`` it replaces on CUDA, bit for bit, under
``TRITON_INTERPRET=1`` in a fresh process (the variable is read at kernel definition): gather dims 0, 1 and 2, a token
copied fifteen times, tokens gathered by nothing, and bf16 and fp32 gradients. The bf16 result may equal the fp32 sum
truncated, as the interpreter's downcast truncates; the one-card GPU check covers the rounding."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "TOKEN_GATHER_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels.token_gather import sum_gathered_tokens
from tests.common.triton_interpreter import interpreter_findings

findings = interpreter_findings()
torch.manual_seed(0)
for dtype in (() if findings else (torch.float32, torch.bfloat16)):
    for dim, shape in ((0, (9, 3, 40)), (1, (2, 9, 1100)), (2, (2, 3, 9, 8))):
        sources = shape[dim]
        # Token 2 fans out fifteen times; tokens 7 and 8 are gathered by nothing.
        index = torch.cat([torch.full((15,), 2), torch.randint(0, 7, (20,))])[torch.randperm(35)]
        grad_shape = list(shape)
        grad_shape[dim] = index.numel()
        grad = torch.randn(grad_shape).to(dtype)
        expected = torch.zeros(shape, dtype=torch.float32).index_add_(dim, index, grad.float()).to(dtype)
        got = sum_gathered_tokens(grad, index, torch.Size(shape), dim)
        # The interpreter casts fp32 to bf16 through numpy, which truncates where the GPU rounds to nearest even.
        truncated = (torch.zeros(shape, dtype=torch.float32).index_add_(dim, index, grad.float()).view(torch.int32) & -65536).view(torch.float32).to(dtype)
        if got.dtype != dtype or not (torch.equal(got, expected) or torch.equal(got, truncated)):
            findings.append(f"{{dtype}} dim {{dim}}: max difference {{(got.float() - expected.float()).abs().max().item()}}")
print({_MARKER!r} + "|".join(findings))
"""


def test_segment_sum_equals_fp32_index_add_interpreted():
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
