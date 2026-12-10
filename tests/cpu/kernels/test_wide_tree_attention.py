#!/usr/bin/env python
"""The folded wide-head tree attention (``halo/kernels/wide_tree_attention.py``) gives masked attention's output and its
q, k and v gradients in float32, over key intervals that leave whole key tiles unread, under Triton's interpreter in a
fresh process; and the tree call routes 512-wide global heads to it on SM90 only."""

import pytest
import torch

from halo.models.attention import sdpa_flex_sliding
from tests.common.repo import probe_findings

pytestmark = pytest.mark.cpu

_MARKER = "WIDE_TREE_GAPS:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels import wide_tree_attention as W

torch.manual_seed(0)
heads, kv, seq, keys, dim = 4, 2, 37, 53, 16
# Tree-like intervals: each query sees a prefix block of keys and its own run up to itself; some tiles are skipped.
starts = torch.tensor([0] * 12 + [20] * 13 + [33] * 12, dtype=torch.int32)
first = starts
last = (starts + torch.arange(seq) % 13 + 7).clamp(max=keys - 1).to(torch.int32)
q = torch.randn(1, heads, seq, dim, dtype=torch.float32, requires_grad=True)
k = torch.randn(1, kv, keys, dim, dtype=torch.float32, requires_grad=True)
v = torch.randn(1, kv, keys, dim, dtype=torch.float32, requires_grad=True)
grad = torch.randn(1, seq, heads, dim)

def reference():
    q64, k64, v64 = (t.detach().double().requires_grad_() for t in (q, k, v))
    group = heads // kv
    kk, vv = k64.repeat_interleave(group, 1), v64.repeat_interleave(group, 1)
    idx = torch.arange(keys)
    mask = (idx[None] >= first[:, None]) & (idx[None] <= last[:, None])
    scores = (q64 @ kk.transpose(-1, -2)) * 0.25
    out = (scores.masked_fill(~mask, float("-inf")).softmax(-1) @ vv).transpose(1, 2)
    out.backward(grad.double())
    return out.detach(), q64.grad, k64.grad, v64.grad

def rel(a, b):
    return ((a.double() - b).norm() / b.norm()).item()

found = []
want = reference()
for tile in (8, 16, 64):
    for t in (q, k, v):
        t.grad = None
    out = W._FoldedIntervalAttention.apply(q, k, v, first, last, 0.25, tile, tile, None).transpose(1, 2)
    out.backward(grad)
    for name, got, ref in zip(("out", "dq", "dk", "dv"), (out.detach(), q.grad, k.grad, v.grad), want):
        if rel(got, ref) > 1e-5:
            found.append(f"tile {{tile}} {{name}} {{rel(got, ref):.2e}}")
ranges = W.key_ranges(first, last, seq, 8)
if not any(lo > 0 for _, lo, _ in ranges):
    found.append("premise: no key tile was skipped")
print({_MARKER!r} + "|".join(found))
"""


def test_folded_tree_attention_matches_masked_attention_in_float32_interpreted():
    assert probe_findings(_PROBE, _MARKER) == []


class _Cuda:
    """A tensor stand-in reporting CUDA, for the routing rule alone."""

    def __init__(self, shape, dtype=torch.bfloat16):
        self.shape, self.dtype, self.device = shape, dtype, torch.device("cuda", 0)


@pytest.mark.parametrize(
    ("capability", "dim", "runs"), [((9, 0), 512, True), ((10, 0), 512, False), ((9, 0), 256, False)]
)
def test_wide_global_tree_calls_take_the_folded_kernel_on_hopper_only(monkeypatch, capability, dim, runs):
    monkeypatch.setattr(sdpa_flex_sliding.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(sdpa_flex_sliding.torch.cuda, "get_device_capability", lambda *_: capability)
    query, key = _Cuda((1, 16, 3500, dim)), _Cuda((1, 2, 5400, dim))
    assert sdpa_flex_sliding._folded_tree_runs(query, key, key) is runs


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
