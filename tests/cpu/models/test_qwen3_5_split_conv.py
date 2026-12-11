#!/usr/bin/env python
"""HALO_QWEN3_5_FUSED_CONV: fla's Triton causal conv over query, key and value (``halo/kernels/split_causal_conv.py``)
gives the per-document torch conv's outputs and gradients in float32 across document boundaries, and the patched
GatedDeltaNet gives the upstream layer's, run per document. The kernels run under Triton's interpreter in a fresh
process, at one autotune config, as the interpreter has no driver to benchmark on."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "SPLIT_CONV_GAPS:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
os.environ["HALO_QWEN3_5_FUSED_CONV"] = "1"
import torch
import torch.nn.functional as F
from fla.modules.causal_conv1d import ops
from fla.ops.utils import prepare_chunk_indices
from transformers.models.qwen3_5 import modeling_qwen3_5 as M
from halo.kernels.split_causal_conv import SplitCausalConv1d
from halo.models.families import qwen3_5
from halo.models.segment_markers import GATED_DELTA_CHUNK_SIZE
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

for kernel in (ops.causal_conv1d_fwd_kernel, ops.causal_conv1d_bwd_kernel):
    kernel.fn.configs = kernel.fn.configs[:1]
torch.manual_seed(0)
found = []

def gap(label, got, want, tolerance=1e-5):
    if got is None or want is None or got.shape != want.shape:
        found.append(label + " missing")
    elif ((got - want).norm() / want.norm().clamp_min(1e-30)).item() > tolerance:
        found.append(label)

# Documents at the chunk edge (64, 65) and of one to three tokens, as the graph buckets' tails hold.
lengths = [1, 2, 3, 64, 65, 7]
bounds = torch.tensor([0, *lengths]).cumsum(0).to(torch.int32)
widths, kernel_width = (16, 16, 32), 4
x = torch.randn(1, sum(lengths), sum(widths))
weight = torch.randn(sum(widths), kernel_width)
grads = [torch.randn(1, sum(lengths), width) for width in widths]

def reference(x, weight):
    pieces = []
    for start, end in zip(bounds[:-1].tolist(), bounds[1:].tolist()):
        document = x[:, start:end].transpose(1, 2)
        out = F.conv1d(document, weight.unsqueeze(1), padding=kernel_width - 1, groups=x.shape[-1])[..., : end - start]
        pieces.append(F.silu(out).transpose(1, 2))
    return torch.cat(pieces, dim=1).split(widths, dim=-1)

def run(fn, *extra):
    xs, ws = x.clone().requires_grad_(), weight.clone().requires_grad_()
    outs = fn(xs, ws, *extra)
    torch.autograd.backward(outs, grads)
    return outs, xs.grad, ws.grad

want = run(reference)
for label, chunk_indices in (("derived", None), ("given", prepare_chunk_indices(bounds, GATED_DELTA_CHUNK_SIZE))):
    got = run(lambda xs, ws: SplitCausalConv1d.apply(xs, ws, widths, "silu", bounds, chunk_indices))
    for index, (out, ref) in enumerate(zip(got[0], want[0])):
        found += [] if out.is_contiguous() else [f"{{label}} output {{index}} not contiguous"]
        gap(f"{{label}} output {{index}}", out, ref)
    gap(f"{{label}} dx", got[1], want[1])
    gap(f"{{label}} dw", got[2], want[2])

config = TINY_DENSE_FAMILIES["qwen3_5"]
layer = next(
    module for module in tiny_family_model(config).float().modules() if isinstance(module, M.Qwen3_5GatedDeltaNet)
)
hidden = torch.randn(1, sum(lengths), layer.hidden_size)
weights = torch.randn(1, sum(lengths), layer.hidden_size)
positions = torch.cat([torch.arange(length) for length in lengths]).unsqueeze(0)
seq_idx = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths)).unsqueeze(0).to(torch.int32)

def layer_step(forward, **kwargs):
    layer.zero_grad()
    inputs = hidden.clone().requires_grad_()
    out = forward(inputs, **kwargs)
    (out * weights).sum().backward()
    return out.detach(), inputs.grad, {{name: p.grad.clone() for name, p in layer.named_parameters()}}

per_document = layer_step(
    lambda inputs: torch.cat([layer(document) for document in inputs.split(lengths, dim=1)], dim=1)
)
qwen3_5.apply_qwen3_5_patches()
qwen3_5.apply_qwen3_5_patches()
if M.Qwen3_5GatedDeltaNet.forward is qwen3_5.UPSTREAM_GATED_DELTA_FORWARD:
    found.append("not patched")
fused = layer_step(layer, seq_idx=seq_idx, cu_seq_lens_q=bounds, cu_seq_lens_k=bounds, position_ids=positions)
gap("layer output", fused[0], per_document[0])
gap("layer input gradient", fused[1], per_document[1])
# A_log and dt_bias sum their gradient over every token of the row, here at once and there per document: 2e-5 apart.
for name, expected in per_document[2].items():
    gap("layer " + name, fused[2][name], expected, 1e-4 if name in ("A_log", "dt_bias") else 1e-5)
print({_MARKER!r} + "|".join(found))
"""


def test_split_conv_matches_the_per_document_conv_and_layer_in_float32_interpreted():
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
