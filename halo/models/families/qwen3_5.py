"""Qwen3.5's GatedDeltaNet with its causal conv on fla's Triton kernel, which writes query, key and value as their own
contiguous tensors, so fla's delta rule copies none of them (``HALO_QWEN3_5_FUSED_CONV``, off by default). Cached
decoding, tree rows, a conv bias and rows marked by ``seq_idx`` alone keep the upstream forward. Its four input
projections can share one input gradient summed in the products' epilogue (``HALO_QWEN3_5_SHARED_INPUT``). Idempotent."""

import torch
import torch.nn.functional as F
from transformers.models.qwen3_5 import modeling_qwen3_5

from halo.env import env_flag
from halo.kernels.shared_input_linear import SharedInputLinear
from halo.kernels.split_causal_conv import SplitCausalConv1d
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.gradient_checkpointing import patch_layer_forward

FUSED_CONV_ENV = "HALO_QWEN3_5_FUSED_CONV"
SHARED_INPUT_ENV = "HALO_QWEN3_5_SHARED_INPUT"
UPSTREAM_GATED_DELTA_FORWARD = modeling_qwen3_5.Qwen3_5GatedDeltaNet.forward


def _projections(self, hidden_states):
    """Query-key-value, z, beta and a projections; b and a run as one 32-wide product under the shared input."""
    if not env_flag(SHARED_INPUT_ENV):
        return (
            self.in_proj_qkv(hidden_states),
            self.in_proj_z(hidden_states),
            self.in_proj_b(hidden_states),
            self.in_proj_a(hidden_states),
        )
    weight_ba = torch.cat([self.in_proj_b.weight, self.in_proj_a.weight])
    mixed_qkv, z, ba = SharedInputLinear.apply(
        hidden_states, self.in_proj_qkv.weight, self.in_proj_z.weight, weight_ba
    )
    return mixed_qkv, z, *ba.split(self.num_v_heads, dim=-1)


def _is_upstream_only(self, cache, kwargs):
    return cache is not None or TREE_ATTENTION_KEY in kwargs or self.activation not in ("silu", "swish")


def _split_conv_forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
    if (
        _is_upstream_only(self, cache, kwargs)
        or self.conv1d.bias is not None
        or kwargs.get("seq_idx") is not None
        and kwargs.get("cu_seq_lens_q") is None
    ):
        return UPSTREAM_GATED_DELTA_FORWARD(self, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
    hidden_states = modeling_qwen3_5.apply_mask_to_padding_states(hidden_states, attention_mask)
    batch, length, _ = hidden_states.shape
    cu_seqlens = kwargs.pop("cu_seq_lens_q", None)
    mixed_qkv, z, b, a = _projections(self, hidden_states)
    query, key, value = SplitCausalConv1d.apply(
        mixed_qkv,
        self.conv1d.weight.squeeze(1),
        (self.key_dim, self.key_dim, self.value_dim),
        self.activation,
        cu_seqlens,
        kwargs.get("chunk_indices"),
    )
    query = query.view(batch, length, -1, self.head_k_dim)
    key = key.view(batch, length, -1, self.head_k_dim)
    value = value.view(batch, length, -1, self.head_v_dim)
    beta = b.sigmoid()
    g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
    core, _ = modeling_qwen3_5.torch_chunk_gated_delta_rule(
        query,
        key,
        value,
        g=g,
        beta=beta,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens,
        **kwargs,
    )
    core = self.norm(core.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
    return self.out_proj(core.reshape(batch, length, -1))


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
    if env_flag(FUSED_CONV_ENV):
        patch_layer_forward(modeling_qwen3_5.Qwen3_5GatedDeltaNet, _split_conv_forward)
    elif env_flag(SHARED_INPUT_ENV):
        patch_layer_forward(modeling_qwen3_5.Qwen3_5GatedDeltaNet, _shared_input_forward)
