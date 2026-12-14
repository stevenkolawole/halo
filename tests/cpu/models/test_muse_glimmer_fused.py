#!/usr/bin/env python
"""Muse Glimmer's fused decoder (``halo/models/families/muse_glimmer.py`` on ``halo/kernels/glimmer_fused.py``) gives the
upstream layer's output and every gradient, norm weights included, in float32, with and without activation
checkpointing. The kernels run under Triton's interpreter in a fresh process."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "GLIMMER_FUSED_GAPS:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from transformers.models.muse_glimmer import modeling_muse_glimmer as M
from halo.models.families import muse_glimmer as fused

torch.manual_seed(0)
config = M.MuseGlimmerTextConfig(hidden_size=64, intermediate_size=96, num_attention_heads=4, num_key_value_heads=2,
                                 head_dim=16, num_hidden_layers=2, vocab_size=128)
config._attn_implementation = "sdpa"
model = M.MuseGlimmerTextModel(config).float().train()
with torch.no_grad():
    for name, parameter in model.named_parameters():
        if "layernorm" in name:
            parameter.normal_(0, 0.2)
ids = torch.randint(0, 128, (2, 23))
weights = torch.randn(2, 23, 64)

def run():
    model.zero_grad()
    out = model(input_ids=ids).last_hidden_state
    (out * weights).sum().backward()
    grads = dict((name, p.grad.clone()) for name, p in model.named_parameters() if p.grad is not None)
    return out.detach(), grads

def gaps(label, got, want):
    out, grads = got
    found = []
    if ((out - want[0]).norm() / want[0].norm()).item() > 1e-5:
        found.append(label + " output")
    if set(grads) != set(want[1]):
        found.append(label + " gradient set")
    for name in want[1]:
        if name in grads and ((grads[name] - want[1][name]).norm() / want[1][name].norm()).item() > 1e-5:
            found.append(label + " " + name)
    return found

upstream = run()
fused.apply_muse_glimmer_patches()
fused.apply_muse_glimmer_patches()
fused._fuses = lambda hidden: hidden.dtype in (torch.float32, torch.bfloat16)  # the interpreter stands in for CUDA
found = gaps("plain", run(), upstream)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False))
found += gaps("checkpointed", run(), upstream)
if not any("layernorm" in name for name in upstream[1]):
    found.append("no norm weight trained")
print({_MARKER!r} + "|".join(found))
"""


def test_fused_decoder_matches_upstream_in_float32_interpreted():
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
