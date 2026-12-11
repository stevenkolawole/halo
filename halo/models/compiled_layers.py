"""Compiles the MLP and norms of each decoder layer in place, for the dense text towers measured faster compiled on a
Hopper or newer GPU. Muse Glimmer is not among them: its own fused kernels serve those parts. Parts Liger already
replaced stay eager, because Dynamo cannot trace Liger's autograd Functions. Parameters and names are kept, so
checkpoints, FSDP2 and gradient checkpointing see the same model."""

import logging

import torch
import torch.nn as nn

from halo.models.introspection.config_access import text_config
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# One decoder layer's linear part at 8,192 tokens on an H200, compiled against eager: 1.09 times on Qwen3.5-9B and 1.08
# on Ministral 3 8B, gradients nearer float32 than eager's.
COMPILED_MODEL_TYPES = frozenset({"qwen3_5_text", "ministral3"})
_NORMS = ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm")


def _decoder_layers(model: nn.Module) -> list[nn.Module]:
    return [
        module
        for module in model.modules()
        if isinstance(getattr(module, "mlp", None), nn.Module) and hasattr(module, "post_attention_layernorm")
    ]


def _is_liger_part(part: nn.Module) -> bool:
    """Whether Liger replaced this module: by swapping its class before the build, or by binding its forward after."""
    forward = getattr(part.forward, "__func__", part.forward)
    return any(
        (getattr(owner, "__module__", None) or "").startswith("liger_kernel") for owner in (type(part), forward)
    )


def compiles_dense_layers(model: nn.Module) -> bool:
    """Whether `compile_dense_layers` compiles this model on this host: a measured family, no experts, a GPU of compute
    capability 9.0 or more."""
    config = text_config(model.config) if hasattr(model, "config") else None
    if config is None or getattr(config, "model_type", None) not in COMPILED_MODEL_TYPES:
        return False
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0):
        return False
    return all(not hasattr(layer.mlp, "experts") for layer in _decoder_layers(model))


def compile_dense_layers(model: nn.Module, *, force: bool = False) -> int:
    """Compiles each decoder layer's MLP and norms in place where `compiles_dense_layers` holds (always with `force`, for
    tests). Parts Liger replaced stay eager. Returns the count of layers with a compiled part; idempotent."""
    if not (force or compiles_dense_layers(model)):
        return 0
    layers = _decoder_layers(model)
    layers_compiled, left_to_liger = 0, set()
    for layer in layers:
        parts = {"mlp": layer.mlp}
        parts.update(
            (name, getattr(layer, name)) for name in _NORMS if isinstance(getattr(layer, name, None), nn.Module)
        )
        compiled_here = False
        for name, part in parts.items():
            if _is_liger_part(part):
                left_to_liger.add(name)
                continue
            if part._compiled_call_impl is None:
                part.compile(dynamic=True)
            compiled_here = True
        layers_compiled += compiled_here
    if layers and is_global_main_process():
        if layers_compiled:
            logger.info("Halo compiles the MLP and norms of %d decoder layers.", layers_compiled)
        if left_to_liger:
            logger.info(
                "Halo leaves %s of %d decoder layers to Liger's kernels, uncompiled.",
                ", ".join(sorted(left_to_liger)),
                len(layers),
            )
    return layers_compiled
