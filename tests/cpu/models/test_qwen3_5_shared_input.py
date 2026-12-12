#!/usr/bin/env python
"""HALO_QWEN3_5_SHARED_INPUT: the GatedDeltaNet whose four input projections sum their input gradient in the products'
epilogue gives the upstream layer's output, input gradient and every parameter's gradient in float32, and
``SharedInputLinear`` matches separate linears when an output carries no gradient."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "SHARED_INPUT_GAPS:"
_PROBE = f"""
import os
os.environ["HALO_QWEN3_5_SHARED_INPUT"] = "1"
import torch
import torch.nn.functional as F
from transformers.models.qwen3_5 import modeling_qwen3_5 as M
from halo.kernels.shared_input_linear import SharedInputLinear
from halo.models.families import qwen3_5
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

torch.manual_seed(0)
found = []

def gap(label, got, want, tolerance=1e-5):
    if got is None or want is None or got.shape != want.shape:
        found.append(label + " missing")
    elif ((got - want).norm() / want.norm().clamp_min(1e-30)).item() > tolerance:
        found.append(label + f" {{((got - want).norm() / want.norm()).item():.1e}}")

x = torch.randn(2, 9, 24)
weights = [torch.randn(width, 24) for width in (40, 8, 3)]
grads = [torch.randn(2, 9, 40), None, torch.randn(2, 9, 3)]

def run(fn):
    xs, ws = x.clone().requires_grad_(), [w.clone().requires_grad_() for w in weights]
    outs = fn(xs, ws)
    torch.autograd.backward([o for o, g in zip(outs, grads) if g is not None], [g for g in grads if g is not None])
    return outs, xs.grad, [w.grad for w in ws]

want = run(lambda xs, ws: [F.linear(xs, w) for w in ws])
got = run(lambda xs, ws: SharedInputLinear.apply(xs, *ws))
for index in range(3):
    gap(f"function output {{index}}", got[0][index], want[0][index])
gap("function dx", got[1], want[1])
for index in (0, 2):
    gap(f"function dw {{index}}", got[2][index], want[2][index])
if got[2][1] is not None:
    found.append("function dw 1 not None")

layer = next(
    module for module in tiny_family_model(TINY_DENSE_FAMILIES["qwen3_5"]).float().modules()
    if isinstance(module, M.Qwen3_5GatedDeltaNet)
)
hidden = torch.randn(1, 37, layer.hidden_size)
scale = torch.randn(1, 37, layer.hidden_size)

def layer_step():
    layer.zero_grad()
    inputs = hidden.clone().requires_grad_()
    out = layer(inputs)
    (out * scale).sum().backward()
    return out.detach(), inputs.grad, {{name: p.grad.clone() for name, p in layer.named_parameters()}}

upstream = layer_step()
qwen3_5.apply_qwen3_5_patches()
qwen3_5.apply_qwen3_5_patches()
if M.Qwen3_5GatedDeltaNet.forward is qwen3_5.UPSTREAM_GATED_DELTA_FORWARD:
    found.append("not patched")
shared = layer_step()
gap("layer output", shared[0], upstream[0])
gap("layer input gradient", shared[1], upstream[1])
# A_log and dt_bias sum their gradient over every token behind a 32-wide product in place of two 16-wide ones: in
# float32 4e-5 to 6e-5 apart, in float64 1e-12, so the order of the sums, not the gradient, differs.
for name, expected in upstream[2].items():
    gap("layer " + name, shared[2].get(name), expected, 1e-4 if name in ("A_log", "dt_bias") else 1e-5)
print({_MARKER!r} + "|".join(found))
"""


def test_shared_input_projections_match_upstream_in_float32():
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
