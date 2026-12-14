#!/usr/bin/env python
"""The key and value gather of tree attention in one launch each way, against the two ``GatherTokens`` it replaces on
CUDA, under ``TRITON_INTERPRET=1`` in a fresh process: the forward bit for bit, reading a value sliced off a wider
projection in place; the backward bit for bit against the single segment sum and against the fp32 ``index_add_`` (or
its truncation in bf16, as the interpreter's downcast truncates), at the split form's dim 0 and the gather form's dim 2
with a token copied fifteen times and tokens gathered by nothing."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "TOKEN_GATHER_PAIR_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import pytest
import torch
from halo.kernels.token_gather import select_token_pair, sum_gathered_token_pair, sum_gathered_tokens, token_segments
from halo.models.attention.tree import _GatherTokenPair
from halo.models.attention.tree_plan import GatherTokens
from tests.common.triton_interpreter import interpreter_findings

findings = interpreter_findings()
torch.manual_seed(0)
T, H, NOPE, ROPE, V = 9, 3, 16, 8, 24


def mla_pair(dtype, dim):
    # Mistral 4's layout: a contiguous key and a value sliced off kv = [nope | v], viewed [1, H, T, D] (dim 2) or
    # [T, H, D] (dim 0).
    key = torch.randn(1, T, H, NOPE + ROPE).to(dtype).transpose(1, 2)
    kv = torch.randn(1, T, H, NOPE + V).to(dtype)
    value = kv[..., NOPE:].transpose(1, 2)
    if dim == 0:
        key, value = key[0].transpose(0, 1), value[0].transpose(0, 1)
    return key, value


for dtype in (() if findings else (torch.float32, torch.bfloat16)):
    for dim in (0, 2):
        index = torch.cat([torch.full((15,), 2), torch.randint(0, 7, (20,))])[torch.randperm(35)]
        key, value = mla_pair(dtype, dim)
        assert not value.is_contiguous()
        k_got, v_got = select_token_pair(key, value, index, dim)
        for name, got, want in (("key", k_got, key.index_select(dim, index)), ("value", v_got, value.index_select(dim, index))):
            if not (got.is_contiguous() and got.shape == want.shape and torch.equal(got, want)):
                findings.append(f"{{dtype}} dim {{dim}} {{name}} forward differs")
        k_grad, v_grad = torch.randn(k_got.shape).to(dtype), torch.randn(v_got.shape).to(dtype)
        segments = token_segments(index, T)
        k_sum, v_sum = sum_gathered_token_pair(k_grad, v_grad, segments, key.shape, value.shape, dim)
        for name, got, grad, shape in (("key", k_sum, k_grad, key.shape), ("value", v_sum, v_grad, value.shape)):
            single = sum_gathered_tokens(grad, index, shape, dim)
            exact = torch.zeros(shape, dtype=torch.float32).index_add_(dim, index, grad.float())
            truncated = (exact.view(torch.int32) & -65536).view(torch.float32).to(dtype)
            if not torch.equal(got, single):
                findings.append(f"{{dtype}} dim {{dim}} {{name}}: pair sum differs from the single segment sum")
            if not (torch.equal(got, exact.to(dtype)) or torch.equal(got, truncated)):
                findings.append(f"{{dtype}} dim {{dim}} {{name}}: max {{(got.float() - exact).abs().max().item()}} off fp32")
    # The autograd pair against two GatherTokens on the CPU path (fp32 index_add_), fp32 only: bitwise.
    if dtype == torch.float32:
        for dim in (0, 2):
            index = torch.cat([torch.full((15,), 2), torch.randint(0, 7, (20,))])[torch.randperm(35)]
            base_k, base_v = mla_pair(dtype, dim)
            leaves = [t.detach().clone().requires_grad_() for t in (base_k, base_v, base_k, base_v)]
            pair = _GatherTokenPair.apply(leaves[0], leaves[1], index, token_segments(index, T), dim)
            single = [GatherTokens.apply(t, index, dim) for t in leaves[2:]]
            grads = [torch.randn(t.shape) for t in pair]
            torch.autograd.backward(list(pair) + single, grads + grads)
            for a, b, name in ((leaves[0], leaves[2], "key"), (leaves[1], leaves[3], "value")):
                if not torch.equal(a.grad, b.grad):
                    findings.append(f"autograd dim {{dim}} {{name}}: max {{(a.grad - b.grad).abs().max().item()}}")
print({_MARKER!r} + "|".join(findings))
"""


def test_pair_gather_and_segment_sum_equal_two_single_gathers_interpreted():
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
