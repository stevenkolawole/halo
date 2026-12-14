"""Qwen3.5's GatedDeltaNet with its four input projections sharing one input gradient, summed in the products' epilogue,
and beta and a run as one 32-wide product. Cached decoding and tree rows keep the upstream forward. Idempotent."""

import torch
import torch.nn.functional as F
from transformers.models.qwen3_5 import modeling_qwen3_5

from halo.kernels.fan_out_linear import FanOutLinear
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.gradient_checkpointing import patch_layer_forward

UPSTREAM_GATED_DELTA_FORWARD = modeling_qwen3_5.Qwen3_5GatedDeltaNet.forward


def _projections(self, hidden_states):
    """Query-key-value, z, beta and a projections, with one summed input gradient."""
    weight_ba = torch.cat([self.in_proj_b.weight, self.in_proj_a.weight])
    mixed_qkv, z, ba = FanOutLinear.apply(hidden_states, self.in_proj_qkv.weight, self.in_proj_z.weight, weight_ba)
    return mixed_qkv, z, *ba.split(self.num_v_heads, dim=-1)


def _is_upstream_only(self, cache, kwargs):
    return cache is not None or TREE_ATTENTION_KEY in kwargs or self.activation not in ("silu", "swish")


def _shared_input_forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
    """The upstream training forward (DaoAILab's conv) with the projections of :func:`_projections`."""
    if _is_upstream_only(self, cache, kwargs):
        return UPSTREAM_GATED_DELTA_FORWARD(self, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
    hidden_states = modeling_qwen3_5.apply_mask_to_padding_states(hidden_states, attention_mask)
    batch, length, _ = hidden_states.shape
    mixed_qkv, z, b, a = _projections(self, hidden_states)
    mixed_qkv = modeling_qwen3_5.causal_conv1d_fn(
        mixed_qkv.transpose(1, 2),
        self.conv1d.weight.squeeze(1),
        self.conv1d.bias,
        activation=self.activation,
        **kwargs,
    ).transpose(1, 2)
    query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
    core, _ = modeling_qwen3_5.torch_chunk_gated_delta_rule(
        query.reshape(batch, length, -1, self.head_k_dim),
        key.reshape(batch, length, -1, self.head_k_dim),
        value.reshape(batch, length, -1, self.head_v_dim),
        g=-self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias),
        beta=b.sigmoid(),
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=kwargs.pop("cu_seq_lens_q", None),
        **kwargs,
    )
    core = self.norm(core.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
    return self.out_proj(core.reshape(batch, length, -1))


def apply_qwen3_5_patches() -> None:
    patch_layer_forward(modeling_qwen3_5.Qwen3_5GatedDeltaNet, _shared_input_forward)
