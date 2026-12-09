"""Compiles the MLP and the norms of each decoder layer of the dense models where it was measured faster, on by
default on Hopper or newer GPUs. One decoder layer's linear part at 8,192 tokens on an H200, forward and backward,
compiled against eager: 1.15 times on Muse Glimmer, 1.09 on Qwen3.5-9B and 1.08 on Ministral 3 8B, with gradients
nearer float32 than eager's (runs/dense_models/results/fp8_fused). Muse Glimmer's layers are left eager once its
fused Triton kernels serve them (halo/models/families/muse_glimmer.py): those kernels already cover its norms, residual
adds and gate product, at 1.26 times eager against compiled's 1.15 (runs/dense_models/results/glimmer_fused). Inductor fuses each norm into one kernel and the
SwiGLU product into the MLP's; the matrix products stay cuBLAS's.

Each part is compiled with dynamic shapes and inlined parameters, so one graph serves every layer and every row length
(`torch._dynamo.config.inline_inbuilt_nn_modules`, on by default). The modules keep their parameters and names, so
checkpoints, FSDP2 and gradient checkpointing see the same model. Models with experts, and every family not measured,
are left as they are.

A part Liger already replaced (its class or its bound `forward` comes from `liger_kernel`) is left out: Dynamo cannot
trace Liger's autograd Functions, whose Triton kernels fail in `overwrite_tensor_vt_proxy` at the first compiled
forward (Qwen3.5-9B KTO and family-port runs, 9 December 2026), and Liger's kernel already fuses that part. Wrapping
Liger's forward in `torch.compiler.disable` would leave the same work eager behind a graph break, so the parts the
other choice would compile are the same: on Qwen3.5 with Liger's `rms_norm` and `swiglu` on, none."""

import logging

import torch
import torch.nn as nn

from halo.models.introspection.config_access import text_config
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# The text towers measured faster compiled (module docstring).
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
    if _runs_fused_glimmer(config):
        return False
    return all(not hasattr(layer.mlp, "experts") for layer in _decoder_layers(model))


def compile_dense_layers(model: nn.Module, *, force: bool = False) -> int:
    """Compiles each decoder layer's MLP and norms in place where `compiles_dense_layers` holds (always with `force`, for
    tests). Parts Liger replaced stay eager. Returns the count of layers with a compiled part; idempotent."""
    if not (force or compiles_dense_layers(model)):
        config = text_config(model.config) if hasattr(model, "config") else None
        if config is not None and torch.cuda.is_available() and _runs_fused_glimmer(config) and is_global_main_process():
            logger.info("Muse Glimmer's decoder norms, residual adds and gate product run on fused Triton kernels.")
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
