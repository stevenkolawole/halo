"""Compiles the two norms of each decoder layer in place, for Qwen3.5's text tower on a Hopper or newer GPU, where its
norms run quack's kernel and its MLP Liger's (Dynamo cannot trace Liger's autograd Functions, so the MLP stays eager).
Parameters and names are kept, so checkpoints, FSDP2 and gradient checkpointing see the same model."""

import logging

import torch
import torch.nn as nn

from halo.models.introspection.config_access import text_config
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

COMPILED_MODEL_TYPES = frozenset({"qwen3_5_text"})
_NORMS = ("input_layernorm", "post_attention_layernorm")


def _decoder_layers(model: nn.Module) -> list[nn.Module]:
    return [
        module for module in model.modules() if all(isinstance(getattr(module, n, None), nn.Module) for n in _NORMS)
    ]


def compiles_dense_layers(model: nn.Module) -> bool:
    """Whether `compile_dense_layers` compiles this model on this host: Qwen3.5's text tower on a GPU of compute
    capability 9.0 or more."""
    config = text_config(model.config) if hasattr(model, "config") else None
    if config is None or getattr(config, "model_type", None) not in COMPILED_MODEL_TYPES:
        return False
    return torch.cuda.is_available() and torch.cuda.get_device_capability() >= (9, 0)


def compile_dense_layers(model: nn.Module, *, force: bool = False) -> int:
    """Compiles each decoder layer's norms in place where `compiles_dense_layers` holds (always with `force`, for tests).
    Returns the count of layers compiled; idempotent."""
    if not (force or compiles_dense_layers(model)):
        return 0
    layers = _decoder_layers(model)
    for layer in layers:
        for name in _NORMS:
            if getattr(layer, name)._compiled_call_impl is None:
                getattr(layer, name).compile(dynamic=True)
    if layers and is_global_main_process():
        logger.info("Halo compiles the norms of %d decoder layers.", len(layers))
    return len(layers)
