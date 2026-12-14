"""Gemma 4's text decoder layer with each output norm and the add after it (residual, or the MoE block's two branches)
compiled as one function over the norm module, whichever forward it runs, and with a compiled rotary embedding. Unless
``HALO_GEMMA_DENSE_OVERLAP=0``, the dense MLP, which reads the experts' input, runs on a side stream beside their exchange."""

import torch
import torch.nn as nn
from transformers.models.gemma4 import modeling_gemma4

from halo.env import env_flag
from halo.models.compiled_layers import register_compiled_layer_glue
from halo.models.families.gemma4_router import apply_gemma4_router_tail
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters

_LAYER = modeling_gemma4.Gemma4TextDecoderLayer

UPSTREAM_LAYER_FORWARD = _LAYER.forward
UPSTREAM_ROTARY = modeling_gemma4.apply_rotary_pos_emb

dense_overlap_enabled = env_flag("HALO_GEMMA_DENSE_OVERLAP", default=True)
_dense_streams: dict[int, torch.cuda.Stream] = {}


def _norm_add(norm: nn.Module, hidden: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    return residual + norm(hidden)


def _norm_sum(first: nn.Module, dense: torch.Tensor, second: nn.Module, experts: torch.Tensor) -> torch.Tensor:
    return first(dense) + second(experts)


_compiled_norm_add = torch.compile(_norm_add, dynamic=True)
_compiled_norm_sum = torch.compile(_norm_sum, dynamic=True)
_compiled_rotary = torch.compile(UPSTREAM_ROTARY, dynamic=True)


def _dense_stream(device: torch.device) -> torch.cuda.Stream:
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _dense_streams:
        _dense_streams[index] = torch.cuda.Stream(device=index)
    return _dense_streams[index]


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
    hidden_states = _compiled_norm_add(self.post_attention_layernorm, hidden_states, residual)

    residual = hidden_states
    side = (
        _dense_stream(residual.device)
        if dense_overlap_enabled and self.enable_moe_block and residual.is_cuda
        else None
    )
    if side is None:
        hidden_states = self.mlp(self.pre_feedforward_layernorm(residual))
    else:
        # Launched before the dispatch, whose host wait for the receive counts then leaves the GPU this work to run.
        current = torch.cuda.current_stream()
        side.wait_stream(current)
        with torch.cuda.stream(side):
            hidden_states = self.mlp(self.pre_feedforward_layernorm(residual))
    if self.enable_moe_block:
        flat = residual.reshape(-1, residual.shape[-1])
        _, top_k_weights, top_k_index = self.router(flat)
        experts = self.experts(self.pre_feedforward_layernorm_2(flat), top_k_index, top_k_weights)
        if side is not None:
            current.wait_stream(side)
            hidden_states.record_stream(current)
        hidden_states = _compiled_norm_sum(
            self.post_feedforward_layernorm_1,
            hidden_states,
            self.post_feedforward_layernorm_2,
            experts.reshape(residual.shape),
        )
    hidden_states = _compiled_norm_add(self.post_feedforward_layernorm, hidden_states, residual)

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
    if env_flag("HALO_GEMMA_ROUTER_TAIL", default=True):
        apply_gemma4_router_tail()
    modeling_gemma4.apply_rotary_pos_emb = _compiled_rotary


def apply_gemma4_patches() -> None:
    """Process-wide and idempotent: Gemma 4's compiled layers take the forward above once their parts compile."""
    register_compiled_layer_glue(("gemma4_text",), apply_gemma4_compiled_glue)
