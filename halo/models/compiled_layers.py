"""Compiles each decoder layer's MLP and norms in place, with dynamic shapes, for the text towers in
:data:`COMPILED_LAYER_FAMILIES`, measured faster compiled on a Hopper or newer GPU. Parts Liger replaced stay eager,
as Dynamo cannot trace Liger's autograd Functions. Parameters and names are kept, so checkpoints, FSDP2 and gradient
checkpointing see the same model; measurements are on the families' doc pages."""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import torch
import torch.nn as nn

from halo.models.introspection.config_access import text_config
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CompiledLayerFamily:
    """One text tower's compiled parts. ``beside_experts``: its experts sit beside a dense MLP (``layer.experts``) and
    stay eager, as expert parallelism replaces them; the router and the attention's query, key and value norms compile
    too. ``layer_glue``: a decoder layer forward that calls compiled pieces, registered by the family module
    (:func:`register_compiled_layer_glue`) and installed once the parts compile."""

    beside_experts: bool = False
    layer_glue: Callable[[], None] | None = field(default=None, compare=False)


# One decoder layer's linear part at 8,192 tokens on an H200, compiled against eager: 1.09 times on Qwen3.5-9B and 1.08
# on Ministral 3 8B, gradients nearer float32 than eager's. Muse Glimmer is not among them: its own fused forwards
# serve these parts.
COMPILED_LAYER_FAMILIES: dict[str, CompiledLayerFamily] = {
    "qwen3_5_text": CompiledLayerFamily(),
    "ministral3": CompiledLayerFamily(),
    "gemma4_text": CompiledLayerFamily(beside_experts=True),
}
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
# Inside the attention module, beside experts: the query, key and value norms.
_ATTENTION_NORMS = ("q_norm", "k_norm", "v_norm")


@dataclass(frozen=True)
class LayerGraphRun:
    """The run's whole-layer CUDA graphs, set by the trainer before the first step and read by a family's layer forward
    (:func:`configure_layer_graphs`). ``buckets``: the token counts a training row pads to, the smallest that holds it,
    whose layers replay as graphs; empty turns the graphs off. ``reduce_max``: each value's MAX across the world, by
    which every rank agrees when to capture (models import no collective)."""

    buckets: tuple[int, ...] = ()
    reduce_max: Callable[[list[int]], list[int]] | None = field(default=None, compare=False)


_layer_graph_run = LayerGraphRun()


def configure_layer_graphs(run: LayerGraphRun) -> None:
    """Run setup, before the first training step: the layer graphs every later forward reads."""
    global _layer_graph_run
    _layer_graph_run = run


def layer_graph_run() -> LayerGraphRun:
    return _layer_graph_run


def register_compiled_layer_glue(model_types: tuple[str, ...], glue: Callable[[], None]) -> None:
    """Called by a family module at import: the process-wide, idempotent patch its compiled layers take."""
    for model_type in model_types:
        if model_type not in COMPILED_LAYER_FAMILIES:
            raise ValueError(f"model_type={model_type!r} has no COMPILED_LAYER_FAMILIES record to attach a glue to.")
        COMPILED_LAYER_FAMILIES[model_type] = replace(COMPILED_LAYER_FAMILIES[model_type], layer_glue=glue)


def _decoder_layers(model: nn.Module) -> list[nn.Module]:
    return [
        module
        for module in model.modules()
        if isinstance(getattr(module, "mlp", None), nn.Module) and hasattr(module, "post_attention_layernorm")
    ]


def _compiled_layer_family(model: nn.Module) -> CompiledLayerFamily | None:
    config = text_config(model.config) if hasattr(model, "config") else None
    model_type = getattr(config, "model_type", None)
    return COMPILED_LAYER_FAMILIES.get(model_type) if model_type is not None else None


def _is_liger_part(part: nn.Module) -> bool:
    """Whether Liger replaced this module: by swapping its class before the build, or by binding its forward after."""
    forward = getattr(part.forward, "__func__", part.forward)
    return any(
        (getattr(owner, "__module__", None) or "").startswith("liger_kernel") for owner in (type(part), forward)
    )


def compiles_dense_layers(model: nn.Module) -> bool:
    """Whether `compile_dense_layers` compiles this model on this host: a declared family, no experts inside the MLP, a
    GPU of compute capability 9.0 or more."""
    if _compiled_layer_family(model) is None:
        return False
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0):
        return False
    return all(not hasattr(layer.mlp, "experts") for layer in _decoder_layers(model))


def _parts(layer: nn.Module, family: CompiledLayerFamily | None) -> dict[str, nn.Module]:
    """The MLP and the norms of ``layer`` by name; beside experts, also the attention's norms and the router."""
    parts = {"mlp": layer.mlp}
    parts.update((name, getattr(layer, name)) for name in _NORMS if isinstance(getattr(layer, name, None), nn.Module))
    if family is not None and family.beside_experts:
        attention = getattr(layer, "self_attn", None)
        parts.update(
            (f"self_attn.{name}", getattr(attention, name))
            for name in _ATTENTION_NORMS
            if isinstance(getattr(attention, name, None), nn.Module)
        )
        if isinstance(getattr(layer, "router", None), nn.Module):
            parts["router"] = layer.router
    return parts


def compile_dense_layers(model: nn.Module, *, force: bool = False) -> int:
    """Compiles each decoder layer's MLP and norms in place where `compiles_dense_layers` holds (always with `force`, for
    tests). Parts Liger replaced stay eager. Returns the count of layers with a compiled part; idempotent."""
    if not (force or compiles_dense_layers(model)):
        return 0
    layers = _decoder_layers(model)
    family = _compiled_layer_family(model)
    layers_compiled, left_to_liger = 0, set()
    for layer in layers:
        compiled_here = False
        for name, part in _parts(layer, family).items():
            if _is_liger_part(part):
                left_to_liger.add(name)
                continue
            if part._compiled_call_impl is None:
                part.compile(dynamic=True)
            compiled_here = True
        layers_compiled += compiled_here
    if layers_compiled and family is not None and family.layer_glue is not None:
        family.layer_glue()
    if is_global_main_process():
        if layers_compiled:
            logger.info("Halo compiles the MLP and norms of %d decoder layers.", layers_compiled)
        if left_to_liger:
            logger.info(
                "Halo leaves %s of %d decoder layers to Liger's kernels, uncompiled.",
                ", ".join(sorted(left_to_liger)),
                len(layers),
            )
    return layers_compiled
