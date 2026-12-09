"""Gemma 4's text decoder layer with its norm-plus-residual pairs and its rotary embedding compiled: each pair (the
attention's output norm and residual add, the MoE block's two output norms and their sum, the feed-forward output norm
and residual add) and ``apply_rotary_pos_emb`` run as one compiled function on tensors, the norm's weight and epsilon
passed in, so one graph serves every layer and row length."""

import torch
from transformers.models.gemma4 import modeling_gemma4

from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters

_LAYER = modeling_gemma4.Gemma4TextDecoderLayer

UPSTREAM_LAYER_FORWARD = _LAYER.forward
UPSTREAM_ROTARY = modeling_gemma4.apply_rotary_pos_emb


def _rms_norm(hidden: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """``Gemma4RMSNorm.forward``: statistics and scale in float32, cast back to the input's dtype."""
    wide = hidden.float()
    normed = wide * torch.pow(wide.pow(2).mean(-1, keepdim=True) + eps, -0.5)
    if weight is not None:
        normed = normed * weight.float()
    return normed.type_as(hidden)


def _norm_add(hidden: torch.Tensor, weight: torch.Tensor | None, eps: float, residual: torch.Tensor) -> torch.Tensor:
    return residual + _rms_norm(hidden, weight, eps)


def _norm_sum(first, first_weight, second, second_weight, eps: float) -> torch.Tensor:
    return _rms_norm(first, first_weight, eps) + _rms_norm(second, second_weight, eps)


_compiled_norm_add = torch.compile(_norm_add, dynamic=True)
_compiled_norm_sum = torch.compile(_norm_sum, dynamic=True)
_compiled_rotary = torch.compile(UPSTREAM_ROTARY, dynamic=True)


def _weight(norm) -> torch.Tensor | None:
    return norm.weight if norm.with_scale else None


def _layer_forward(
    self,
    hidden_states: torch.Tensor,
    per_layer_input: torch.Tensor | None = None,
    shared_kv_states=None,
    position_embeddings: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    **kwargs,
) -> torch.Tensor:
    residual = hidden_states
    hidden_states, _ = self.self_attn(
        hidden_states=self.input_layernorm(hidden_states),
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        shared_kv_states=shared_kv_states,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )
    norm = self.post_attention_layernorm
    hidden_states = _compiled_norm_add(hidden_states, _weight(norm), norm.eps, residual)

    residual = hidden_states
    hidden_states = self.mlp(self.pre_feedforward_layernorm(hidden_states))
    if self.enable_moe_block:
        flat = residual.reshape(-1, residual.shape[-1])
        _, top_k_weights, top_k_index = self.router(flat)
        experts = self.experts(self.pre_feedforward_layernorm_2(flat), top_k_index, top_k_weights)
        first, second = self.post_feedforward_layernorm_1, self.post_feedforward_layernorm_2
        hidden_states = _compiled_norm_sum(
            hidden_states, _weight(first), experts.reshape(residual.shape), _weight(second), first.eps
        )
    norm = self.post_feedforward_layernorm
    hidden_states = _compiled_norm_add(hidden_states, _weight(norm), norm.eps, residual)

    if self.hidden_size_per_layer_input:
        residual = hidden_states
        hidden_states = self.act_fn(self.per_layer_input_gate(hidden_states)) * per_layer_input
        hidden_states = residual + self.post_per_layer_input_norm(self.per_layer_projection(hidden_states))

    hidden_states *= self.layer_scalar
    return hidden_states


def gemma4_glue_compiled() -> bool:
    """Whether Gemma 4's decoder layers run the forward of this module."""
    forward = _LAYER.forward
    while forward is not _layer_forward and (inner := getattr(forward, "__wrapped__", None)) is not None:
        forward = inner
    return forward is _layer_forward


def apply_gemma4_compiled_glue() -> None:
    """Process-wide and idempotent: every Gemma 4 text decoder layer takes the forward above, and every Gemma 4
    attention the compiled rotary."""
    if gemma4_glue_compiled():
        return
    verify_upstream_parameters(
        UPSTREAM_LAYER_FORWARD,
        (
            "self",
            "hidden_states",
            "per_layer_input",
            "shared_kv_states",
            "position_embeddings",
            "attention_mask",
            "position_ids",
            "cache",
            "kwargs",
        ),
        "_layer_forward",
    )
    verify_upstream_parameters(UPSTREAM_ROTARY, ("x", "cos", "sin", "unsqueeze_dim"), "_compiled_rotary")
    patch_layer_forward(_LAYER, _layer_forward)
    modeling_gemma4.apply_rotary_pos_emb = _compiled_rotary
