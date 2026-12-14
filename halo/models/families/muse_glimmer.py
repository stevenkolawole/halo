"""Muse Glimmer's text decoder on fused kernels: each centered norm with the residual add around it and the next
norm in one launch, the weightless query/key norm in one launch, the SiLU gate product in one, the query scale with
the rotary embedding in one per projection, and the attention's sigmoid output gate in one, forward and backward,
norm weights trained or frozen. Anything off CUDA or off float32/bfloat16 runs the upstream code."""

import logging

import torch
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.glimmer_fused import norm_residual, row_norm, swiglu
from halo.kernels.glimmer_rope import scaled_rope, sigmoid_gate
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_LAYER = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer
_MLP = modeling_muse_glimmer.MuseGlimmerTextMLP
_NORM = modeling_muse_glimmer.MuseGlimmerRMSNorm
_ATTENTION = modeling_muse_glimmer.MuseGlimmerTextAttention

# The forwards transformers ships, which the fused ones fall back to.
UPSTREAM_LAYER_FORWARD = _LAYER.forward
UPSTREAM_MLP_FORWARD = _MLP.forward
UPSTREAM_NORM_FORWARD = _NORM.forward
UPSTREAM_ATTENTION_FORWARD = _ATTENTION.forward
_CACHE_NAMES = ("cache", "past_key_value", "past_key_values")


def _fuses(hidden_states: torch.Tensor) -> bool:
    if not hidden_states.is_cuda or hidden_states.dtype not in (torch.float32, torch.bfloat16):
        return False
    return not torch.is_autocast_enabled("cuda") or hidden_states.dtype == torch.get_autocast_dtype("cuda")


def _norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if self.with_scale or not _fuses(hidden_states):
        return UPSTREAM_NORM_FORWARD(self, hidden_states)
    return row_norm(hidden_states, self.eps)


def _mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    if self.config.hidden_activation not in ("silu", "swish") or not _fuses(x):
        return UPSTREAM_MLP_FORWARD(self, x)
    return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


def _attention_forward(self, hidden_states, position_embeddings=None, attention_mask=None, *args, **kwargs):
    """Upstream's attention with the glue fused: the query/key norm, the query scale and the rotary embedding run on
    the projections' own [batch, tokens, heads, head_dim] layout, and the output gate in one kernel. Layers without a
    rotary embedding (NoPE), a cache, a scaled query/key norm or an unfused dtype run the upstream forward."""
    if (
        args
        or position_embeddings is None
        or any(kwargs.get(name) is not None for name in _CACHE_NAMES)
        or self.qk_norm.with_scale
        or not _fuses(hidden_states)
    ):
        return UPSTREAM_ATTENTION_FORWARD(self, hidden_states, position_embeddings, attention_mask, *args, **kwargs)
    for name in _CACHE_NAMES:
        kwargs.pop(name, None)
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    cos, sin = position_embeddings
    eps = self.qk_norm.eps
    query_states = scaled_rope(
        row_norm(self.q_proj(hidden_states).view(hidden_shape), eps), cos, sin, float(self.qk_scale_factor)
    )
    key_states = scaled_rope(row_norm(self.k_proj(hidden_states).view(hidden_shape), eps), cos, sin, 1.0)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    attention_interface = modeling_muse_glimmer.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, modeling_muse_glimmer.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states.transpose(1, 2),
        key_states.transpose(1, 2),
        value_states,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = sigmoid_gate(attn_output, self.gate_proj(hidden_states))
    return self.o_proj(attn_output), attn_weights


@takes_legacy_cache_names
def _layer_forward(
    self, hidden_states, position_embeddings=None, attention_mask=None, position_ids=None, cache=None, **kwargs
):
    if not _fuses(hidden_states):
        return UPSTREAM_LAYER_FORWARD(
            self, hidden_states, position_embeddings, attention_mask, position_ids, cache=cache, **kwargs
        )
    first, post, pre, last = (
        self.input_layernorm,
        self.post_attention_layernorm,
        self.pre_feedforward_layernorm,
        self.post_feedforward_layernorm,
    )
    attended, _ = self.self_attn(
        hidden_states=row_norm(hidden_states, first.eps, first.weight),
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )
    residual, normalized = norm_residual(attended, hidden_states, post.weight, post.eps, pre.weight, pre.eps)
    (out,) = norm_residual(self.mlp(normalized), residual, last.weight, last.eps)
    return out


def muse_glimmer_fused() -> bool:
    """Whether Muse Glimmer's decoder layers run the fused forwards of this module."""
    forward = _LAYER.forward
    while forward is not _layer_forward and (inner := getattr(forward, "__wrapped__", None)) is not None:
        forward = inner
    return forward is _layer_forward


def apply_muse_glimmer_patches() -> None:
    """Idempotent."""
    if muse_glimmer_fused():
        return
    verify_upstream_parameters(
        UPSTREAM_LAYER_FORWARD,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "position_ids", "cache", "kwargs"),
        "_layer_forward",
    )
    verify_upstream_parameters(UPSTREAM_MLP_FORWARD, ("self", "x"), "_mlp_forward")
    verify_upstream_parameters(UPSTREAM_NORM_FORWARD, ("self", "hidden_states"), "_norm_forward")
    patch_layer_forward(_NORM, _norm_forward)
    patch_layer_forward(_MLP, _mlp_forward)
    patch_layer_forward(_LAYER, _layer_forward)
    patch_layer_forward(_ATTENTION, _attention_forward)
    if is_global_main_process():
        logger.info("Muse Glimmer's decoder norms, residual adds and gate product run on fused Triton kernels.")
