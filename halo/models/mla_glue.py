"""Mistral 4's MLA attention with the glue between its projections and the attention call on two Triton kernels: the
query's rotation, scale and concatenation, and the key's rotation, head broadcast and concatenation. Equal to upstream's
forward in the outputs bit for bit. A cache, input off
CUDA or upstream's non-interleaved rotation runs upstream's forward."""

import logging

import torch
from transformers.models.mistral4 import modeling_mistral4

from halo.kernels.mla_rope import MLAKey, MLAQuery
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.config_access import model_type_matches
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_PATCHED_ATTR = "_halo_mla_kernels"


def _fused_forward(self, hidden_states, position_embeddings, attention_mask, position_ids, **kwargs):
    """``Mistral4Attention.forward`` (transformers ~5.24) without a cache, with interleaved rotary dims."""
    batch, seq = hidden_states.shape[:-1]
    q_states = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states))).view(batch, seq, -1, self.qk_head_dim)
    compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
    kv_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
    kv = self.kv_b_proj(self.kv_a_layernorm(kv_pass)).view(batch, seq, -1, self.qk_nope_head_dim + self.v_head_dim)

    cos, sin = (part.expand(batch, seq, -1) for part in position_embeddings)
    rope = self.config.rope_parameters
    scale = modeling_mistral4.get_llama_4_attn_scale(
        position_ids, rope.get("llama_4_scaling_beta"), rope.get("original_max_position_embeddings")
    ).to(q_states.dtype)
    scale = scale.reshape(scale.shape[0], -1).expand(batch, seq)
    query_states = MLAQuery.apply(q_states, cos, sin, scale, self.qk_nope_head_dim).transpose(1, 2)
    key_states = MLAKey.apply(kv, k_rot, cos, sin, self.qk_nope_head_dim).transpose(1, 2)
    value_states = kv[..., self.qk_nope_head_dim :].transpose(1, 2)

    # Read through the module, as upstream's forward does: the tree plan and packed-row registries wrap that name.
    attention_interface = modeling_mistral4.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, modeling_mistral4.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        position_ids=position_ids,
        **kwargs,
    )
    attn_output = attn_output.reshape(batch, seq, -1).contiguous()
    return self.o_proj(attn_output), attn_weights


def apply_mla_glue_patches(model_config) -> None:
    if not model_type_matches(model_config, "mistral4"):
        return
    owner = modeling_mistral4.Mistral4Attention
    if getattr(owner.forward, _PATCHED_ATTR, False):
        return
    stock = owner.forward
    verify_upstream_parameters(
        stock,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "position_ids", "cache", "kwargs"),
        "the MLA glue kernels",
    )

    def forward(self, hidden_states, position_embeddings, attention_mask, position_ids, cache=None, **kwargs):
        if cache is None and hidden_states.is_cuda and self.config.rope_interleave:
            return _fused_forward(self, hidden_states, position_embeddings, attention_mask, position_ids, **kwargs)
        return stock(self, hidden_states, position_embeddings, attention_mask, position_ids, cache=cache, **kwargs)

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(owner, forward)
    if is_global_main_process():
        logger.info("Patched Mistral4Attention.forward onto the MLA glue kernels")
