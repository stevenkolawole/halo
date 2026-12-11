"""Qwen3.5's GatedDeltaNet with its causal conv on fla's Triton kernel, which writes query, key and value as their own
contiguous tensors, so fla's delta rule copies none of them (``HALO_QWEN3_5_FUSED_CONV``, off by default). Cached
decoding, tree rows, a conv bias and rows marked by ``seq_idx`` alone keep the upstream forward. Idempotent."""

import torch.nn.functional as F
from transformers.models.qwen3_5 import modeling_qwen3_5

from halo.env import env_flag
from halo.kernels.split_causal_conv import SplitCausalConv1d
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.gradient_checkpointing import patch_layer_forward

FUSED_CONV_ENV = "HALO_QWEN3_5_FUSED_CONV"
UPSTREAM_GATED_DELTA_FORWARD = modeling_qwen3_5.Qwen3_5GatedDeltaNet.forward


def _split_conv_forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
    if (
        cache is not None
        or TREE_ATTENTION_KEY in kwargs
        or self.conv1d.bias is not None
        or self.activation not in ("silu", "swish")
        or kwargs.get("seq_idx") is not None
        and kwargs.get("cu_seq_lens_q") is None
    ):
        return UPSTREAM_GATED_DELTA_FORWARD(self, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
    hidden_states = modeling_qwen3_5.apply_mask_to_padding_states(hidden_states, attention_mask)
    batch, length, _ = hidden_states.shape
    cu_seqlens = kwargs.pop("cu_seq_lens_q", None)
    query, key, value = SplitCausalConv1d.apply(
        self.in_proj_qkv(hidden_states),
        self.conv1d.weight.squeeze(1),
        (self.key_dim, self.key_dim, self.value_dim),
        self.activation,
        cu_seqlens,
        kwargs.get("chunk_indices"),
    )
    query = query.view(batch, length, -1, self.head_k_dim)
    key = key.view(batch, length, -1, self.head_k_dim)
    value = value.view(batch, length, -1, self.head_v_dim)
    beta = self.in_proj_b(hidden_states).sigmoid()
    g = -self.A_log.float().exp() * F.softplus(self.in_proj_a(hidden_states).float() + self.dt_bias)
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
    z = self.in_proj_z(hidden_states).reshape(-1, self.head_v_dim)
    core = self.norm(core.reshape(-1, self.head_v_dim), z)
    return self.out_proj(core.reshape(batch, length, -1))


def apply_qwen3_5_patches() -> None:
    if env_flag(FUSED_CONV_ENV):
        patch_layer_forward(modeling_qwen3_5.Qwen3_5GatedDeltaNet, _split_conv_forward)
