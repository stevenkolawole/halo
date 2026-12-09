"""Compiles the MLP and the norms of each decoder layer of the dense models where it was measured faster, on by
default on Hopper or newer GPUs. One decoder layer's linear part at 8,192 tokens on an H200, forward and backward,
compiled against eager: 1.15 times on Muse Glimmer, 1.09 on Qwen3.5-9B and 1.08 on Ministral 3 8B, with gradients
nearer float32 than eager's (runs/dense_models/results/fp8_fused). Muse Glimmer's layers are left eager once its
fused Triton kernels serve them (halo/models/families/muse_glimmer.py): those kernels already cover its norms, residual
adds and gate product, at 1.26 times eager against compiled's 1.15 (runs/dense_models/results/glimmer_fused). Inductor fuses each norm into one kernel and the
SwiGLU product into the MLP's; the matrix products stay cuBLAS's.

Gemma 4 keeps its dense MLP beside its experts (``layer.experts``, which expert parallelism replaces): its dense MLP, its
seven layer norms, the attention's query, key and value norms and the router are compiled; the experts are not. Its
layer forward also runs each output norm with its residual add, and the rotary embedding, as compiled functions
(halo/models/families/gemma4.py).

Each part is compiled with dynamic shapes and inlined parameters, so one graph serves every layer and every row length
(`torch._dynamo.config.inline_inbuilt_nn_modules`, on by default). The modules keep their parameters and names, so
checkpoints, FSDP2 and gradient checkpointing see the same model. Models whose MLP holds the experts, and every family
not measured, are left as they are."""

import logging

import torch
import torch.nn as nn

from halo.models.families.gemma4 import apply_gemma4_compiled_glue
from halo.models.introspection.config_access import text_config
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# The text towers measured faster compiled (module docstring).
COMPILED_MODEL_TYPES = frozenset({"qwen3_5_text", "ministral3", "muse_glimmer_text", "gemma4_text"})
_NORMS = (
    "input_layernorm",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "post_feedforward_layernorm",
    # Gemma 4's MoE block: the dense MLP's output norm, and the experts' input and output norms.
    "post_feedforward_layernorm_1",
    "pre_feedforward_layernorm_2",
    "post_feedforward_layernorm_2",
)
# Inside the attention module: Gemma 4's query, key and value norms.
_ATTENTION_NORMS = ("q_norm", "k_norm", "v_norm")
# Model types whose experts sit beside a dense MLP (``layer.experts``), so the dense MLP, the norms and the router are
# compiled and the experts, which expert parallelism replaces, stay as they are.
_DENSE_BESIDE_EXPERTS = frozenset({"gemma4_text"})
# Model types whose decoder layer forward is replaced by one that calls compiled norm-plus-residual pairs and rotary.
_LAYER_GLUE = {"gemma4_text": apply_gemma4_compiled_glue}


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


def _parts(layer: nn.Module, model_type: str | None) -> list[nn.Module]:
    """The MLP and the norms of ``layer``; beside experts, also the router and the attention's norms."""
    parts = [layer.mlp, *(getattr(layer, name) for name in _NORMS if isinstance(getattr(layer, name, None), nn.Module))]
    if model_type in _DENSE_BESIDE_EXPERTS:
        attention = getattr(layer, "self_attn", None)
        parts += [getattr(attention, name) for name in _ATTENTION_NORMS if isinstance(getattr(attention, name, None), nn.Module)]
        if isinstance(getattr(layer, "router", None), nn.Module):
            parts.append(layer.router)
    return parts


def compile_dense_layers(model: nn.Module, *, force: bool = False) -> int:
    """Compiles each decoder layer's MLP and norms in place where `compiles_dense_layers` holds (always with `force`, for
    tests). Returns the count of compiled layers; idempotent."""
    if not (force or compiles_dense_layers(model)):
        config = text_config(model.config) if hasattr(model, "config") else None
        if config is not None and torch.cuda.is_available() and _runs_fused_glimmer(config) and is_global_main_process():
            logger.info("Muse Glimmer's decoder norms, residual adds and gate product run on fused Triton kernels.")
        return 0
    layers = _decoder_layers(model)
    config = text_config(model.config) if hasattr(model, "config") else None
    model_type = getattr(config, "model_type", None)
    for layer in layers:
        for part in _parts(layer, model_type):
            if part._compiled_call_impl is None:
                part.compile(dynamic=True)
    if layers and (glue := _LAYER_GLUE.get(model_type)) is not None:
        glue()
    if layers and is_global_main_process():
        logger.info("Halo compiles the MLP and norms of %d decoder layers.", len(layers))
    return len(layers)
