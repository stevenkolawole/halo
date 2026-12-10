"""A CPU stand-in for GatedDeltaNet's segment-aware kernels (causal_conv1d and fla need a GPU): a Qwen3.5 linear-attention
layer handed the varlen set runs each document of the flattened row on its own, and the availability check passes."""

import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

from halo.models import segment_markers


def install_segment_kernel_stand_in(patch) -> None:
    forward = Qwen3_5GatedDeltaNet.forward

    def per_document(self, hidden_states, cache=None, attention_mask=None, seq_idx=None, cu_seq_lens_q=None, **kwargs):
        if cu_seq_lens_q is None:
            return forward(self, hidden_states, cache, attention_mask, **kwargs)
        assert seq_idx.shape == hidden_states.shape[:2]
        documents = hidden_states.split(cu_seq_lens_q.diff().tolist(), dim=1)
        return torch.cat([forward(self, document) for document in documents], dim=1)

    patch.setattr(Qwen3_5GatedDeltaNet, "forward", per_document)
    patch.setattr(segment_markers, "GDN_SEGMENT_AWARE_BACKENDS", (("stand-in", lambda: True),))
