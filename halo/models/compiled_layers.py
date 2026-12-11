"""Compiles the MLP and the norms of each decoder layer of the dense models where it was measured faster, on by
default on Hopper or newer GPUs. Muse Glimmer's layers stay eager once its fused Triton kernels serve them. Each part is
compiled with dynamic shapes and inlined parameters, so one graph serves every layer and row length; the modules keep
their parameters and names, so checkpoints, FSDP2 and gradient checkpointing see the same model. Models with experts,
and every family not measured, are left as they are."""

import logging

import torch
import torch.nn as nn

from halo.models.introspection.config_access import text_config
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# One decoder layer's linear part at 8,192 tokens on an H200, forward and backward, compiled against eager: 1.15 times on
# Muse Glimmer, 1.09 on Qwen3.5-9B and 1.08 on Ministral 3 8B, with gradients nearer float32 than eager's. Muse Glimmer's
# fused kernels cover its norms, residual adds and gate product at 1.26 times eager. Inductor fuses each norm into one
# kernel and the SwiGLU product into the MLP's; the matrix products stay cuBLAS's.
COMPILED_MODEL_TYPES = frozenset({"qwen3_5_text", "ministral3", "muse_glimmer_text"})
_NORMS = ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm")


def _decoder_layers(model: nn.Module) -> list[nn.Module]:
    return [
        module
        for module in model.modules()
        if isinstance(getattr(module, "mlp", None), nn.Module) and hasattr(module, "post_attention_layernorm")
    ]


def _runs_fused_glimmer(config) -> bool:
    if config.model_type != "muse_glimmer_text":
        return False
    from halo.models.families.muse_glimmer import muse_glimmer_fused

    return muse_glimmer_fused()


def compiles_dense_layers(model: nn.Module) -> bool:
    """Whether `compile_dense_layers` compiles this model on this host: a measured family, no experts, a GPU of compute
    capability 9.0 or more."""
    config = text_config(model.config) if hasattr(model, "config") else None
    if config is None or getattr(config, "model_type", None) not in COMPILED_MODEL_TYPES:
        return False
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0):
        return False
    if _runs_fused_glimmer(config):
        return False
    return all(not hasattr(layer.mlp, "experts") for layer in _decoder_layers(model))


def compile_dense_layers(model: nn.Module, *, force: bool = False) -> int:
    """Compiles each decoder layer's MLP and norms in place where `compiles_dense_layers` holds (always with `force`, for
    tests). Returns the count of compiled layers; idempotent."""
    if not (force or compiles_dense_layers(model)):
        config = text_config(model.config) if hasattr(model, "config") else None
        if (
            config is not None
            and torch.cuda.is_available()
            and _runs_fused_glimmer(config)
            and is_global_main_process()
        ):
            logger.info("Muse Glimmer's decoder norms, residual adds and gate product run on fused Triton kernels.")
        return 0
    layers = _decoder_layers(model)
    for layer in layers:
        for part in (
            layer.mlp,
            *(getattr(layer, name) for name in _NORMS if isinstance(getattr(layer, name, None), nn.Module)),
        ):
            if part._compiled_call_impl is None:
                part.compile(dynamic=True)
    if layers and is_global_main_process():
        logger.info("Halo compiles the MLP and norms of %d decoder layers.", len(layers))
    return len(layers)
