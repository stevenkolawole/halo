"""Muse Glimmer's text decoder on fused kernels: each centered norm with the residual add around it and the next
norm in one launch, the weightless query/key norm in one launch, and the SiLU gate product in one, forward and
backward, norm weights trained or frozen. Anything off CUDA or off float32/bfloat16 runs the upstream code."""

import logging

import torch
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.glimmer_fused import norm_residual, row_norm, swiglu
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_LAYER = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer
_MLP = modeling_muse_glimmer.MuseGlimmerTextMLP
_NORM = modeling_muse_glimmer.MuseGlimmerRMSNorm

# The forwards transformers ships, which the fused ones fall back to.
UPSTREAM_LAYER_FORWARD = _LAYER.forward
UPSTREAM_MLP_FORWARD = _MLP.forward
UPSTREAM_NORM_FORWARD = _NORM.forward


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
    if is_global_main_process():
        logger.info("Muse Glimmer's decoder norms, residual adds and gate product run on fused Triton kernels.")
