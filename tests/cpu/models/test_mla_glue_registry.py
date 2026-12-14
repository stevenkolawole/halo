#!/usr/bin/env python
"""The MLA glue forward picks its attention call from ``modeling_mistral4.ALL_ATTENTION_FUNCTIONS``, the name the tree
plan and packed-row registries wrap, so a wrapped registry sees every call; run under ``TRITON_INTERPRET=1`` in a fresh
process (the variable is read at kernel definition)."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "MLA_GLUE_REGISTRY:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from transformers.models.mistral4 import modeling_mistral4 as m4
from halo.models.mla_glue import _fused_forward
from tests.common.triton_interpreter import interpreter_findings

findings = interpreter_findings()
if not findings:
    config = m4.Mistral4Config(hidden_size=64, num_attention_heads=2, num_key_value_heads=2, q_lora_rank=32,
                               kv_lora_rank=16, qk_nope_head_dim=64, qk_rope_head_dim=64, v_head_dim=128)
    config._attn_implementation = "flash_attention_2"
    attention = m4.Mistral4Attention(config, layer_idx=0).to(torch.bfloat16)
    seen = []

    class Recorder:
        def get_interface(self, name, default):
            def interface(module, query, key, value, attention_mask, **kwargs):
                seen.append((name, sorted(kwargs)))
                return query.transpose(1, 2)[..., : config.v_head_dim].contiguous(), None
            return interface

    stock, m4.ALL_ATTENTION_FUNCTIONS = m4.ALL_ATTENTION_FUNCTIONS, Recorder()
    try:
        hidden = torch.randn(1, 6, 64, dtype=torch.bfloat16)
        positions = torch.arange(6)[None]
        cos, sin = m4.Mistral4RotaryEmbedding(config=config)(hidden, positions)
        _fused_forward(attention, hidden, (cos, sin), None, positions, tree_attention={{}})
    finally:
        m4.ALL_ATTENTION_FUNCTIONS = stock
    if len(seen) != 1 or seen[0][0] != "flash_attention_2" or "tree_attention" not in seen[0][1]:
        findings = [f"the module registry saw {{seen}}"]
print({_MARKER!r} + "|".join(findings))
"""


def test_glue_reads_the_module_attention_registry():
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
