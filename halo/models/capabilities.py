"""What each model family supports, declared once per family in :data:`MODEL_CAPABILITIES` and read by shared code.

Trainers, distributed code and kernels ask :func:`capabilities_of` (or one of the queries below) instead of testing a
``model_type`` by name. A family absent from the registry gets :data:`NO_CAPABILITIES`: every lever that needs a
declaration stays off for it, so an unlisted family runs Halo's base paths."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import Enum

from halo.models.introspection.config_access import text_config
from halo.models.moe.family_specs import llama_4_scaling_beta


class TreeAttentionPath(Enum):
    """How a pair's or group's answers read one copy of their prompt. ``MASK``: attention layers only, through a tree
    mask. ``PREFIX_STATE``: the stateful mixers also start each answer from the prompt's carried state."""

    NONE = "none"
    MASK = "mask"
    PREFIX_STATE = "prefix_state"


class StatefulMixer(Enum):
    """The family's non-attention sequence mixer, whose state a packed row must restart at document boundaries."""

    NONE = "none"
    MAMBA2 = "mamba2"
    GATED_DELTA = "gated_delta"


class FusedKernel(Enum):
    """Fused kernels a family's adapter installs, each equal in loss to the eager path it replaces."""

    RMSNORM = "rmsnorm"
    NORM_ADD = "norm_add"
    GATED_NORM = "gated_norm"
    GLU = "glu"
    ROTARY = "rotary"
    CAUSAL_CONV = "causal_conv"
    EXPERT_BIAS_FOLD = "expert_bias_fold"


@dataclass(frozen=True)
class ModelCapabilities:
    """One family's declared support. ``model_types`` are the text-config types the record answers to.

    ``kept_layers_with_experts``: a routed-expert family measured faster with kept layers than full checkpointing
    (dense families take kept layers without a declaration). ``saved_matmuls_below_gib``: under checkpointing on packed
    rows, keep matrix products' outputs in place of kept layers on cards with less memory than this. ``graph_capture``:
    the training step is captured whole as CUDA graphs. ``answer_only_logits``: the head computes logits at answer
    positions only. ``dual_batch_layer_forward``: the decoder-layer forward that runs the expert products on two halves
    of the rows, registered by the family module (:func:`register_dual_batch_layer_forward`)."""

    model_types: tuple[str, ...]
    tree_attention: TreeAttentionPath = TreeAttentionPath.NONE
    stateful_mixer: StatefulMixer = StatefulMixer.NONE
    gated_delta_layers: bool = False
    routed_experts: bool = False
    expert_placement: bool = False
    attention_sinks: bool = False
    fused_kernels: frozenset[FusedKernel] = frozenset()
    graph_capture: bool = False
    answer_only_logits: bool = False
    kept_layers_with_experts: bool = False
    saved_matmuls_below_gib: float | None = None
    dual_batch_layer_forward: Callable | None = field(default=None, compare=False)


NO_CAPABILITIES = ModelCapabilities(model_types=())

_DECLARED = (
    ModelCapabilities(
        model_types=("gpt_oss",),
        tree_attention=TreeAttentionPath.MASK,
        routed_experts=True,
        expert_placement=True,
        attention_sinks=True,
        fused_kernels=frozenset({FusedKernel.EXPERT_BIAS_FOLD}),
        answer_only_logits=True,
    ),
    ModelCapabilities(
        model_types=("gemma4", "gemma4_text"),
        tree_attention=TreeAttentionPath.MASK,
        routed_experts=True,
        expert_placement=True,
        fused_kernels=frozenset({FusedKernel.NORM_ADD}),
        answer_only_logits=True,
        kept_layers_with_experts=True,
    ),
    ModelCapabilities(
        model_types=("mistral4", "mistral3"),
        tree_attention=TreeAttentionPath.MASK,
        routed_experts=True,
        expert_placement=True,
        answer_only_logits=True,
    ),
    ModelCapabilities(
        model_types=("muse_glimmer", "muse_glimmer_text"),
        fused_kernels=frozenset(
            {FusedKernel.RMSNORM, FusedKernel.NORM_ADD, FusedKernel.GLU, FusedKernel.ROTARY, FusedKernel.GATED_NORM}
        ),
        answer_only_logits=True,
        saved_matmuls_below_gib=160.0,
    ),
    ModelCapabilities(
        model_types=("nemotron_h",),
        tree_attention=TreeAttentionPath.PREFIX_STATE,
        stateful_mixer=StatefulMixer.MAMBA2,
        answer_only_logits=True,
    ),
    ModelCapabilities(
        model_types=("qwen3_5", "qwen3_5_text"),
        tree_attention=TreeAttentionPath.MASK,
        stateful_mixer=StatefulMixer.GATED_DELTA,
        gated_delta_layers=True,
        fused_kernels=frozenset({FusedKernel.RMSNORM, FusedKernel.GATED_NORM, FusedKernel.CAUSAL_CONV}),
        graph_capture=True,
        answer_only_logits=True,
    ),
)

MODEL_CAPABILITIES: dict[str, ModelCapabilities] = {}


def register_model_capabilities(record: ModelCapabilities) -> None:
    """Add one family's record. A type already declared is refused: a family has one record."""
    for model_type in record.model_types:
        if model_type in MODEL_CAPABILITIES:
            raise ValueError(f"model_type={model_type!r} already has a ModelCapabilities record; edit that record.")
    MODEL_CAPABILITIES.update(dict.fromkeys(record.model_types, record))


for _record in _DECLARED:
    register_model_capabilities(_record)


def register_dual_batch_layer_forward(model_types: tuple[str, ...], forward: Callable) -> None:
    """Called by a family module at import: its decoder-layer forward for two halves of the rows."""
    for model_type in model_types:
        if model_type not in MODEL_CAPABILITIES:
            raise ValueError(f"model_type={model_type!r} has no ModelCapabilities record to attach a forward to.")
        MODEL_CAPABILITIES[model_type] = replace(MODEL_CAPABILITIES[model_type], dual_batch_layer_forward=forward)


def capabilities_of(config) -> ModelCapabilities:
    """The record for ``config``'s text model type, or :data:`NO_CAPABILITIES`."""
    return MODEL_CAPABILITIES.get(getattr(text_config(config), "model_type", None), NO_CAPABILITIES)


def shares_prompts_by_tree_attention(config) -> bool:
    return capabilities_of(config).tree_attention is not TreeAttentionPath.NONE


def mixer_carries_prompt_state(config) -> bool:
    """Whether the stateful mixers start each answer from its prompt's state (a Mamba-2 scan), so the pair-prompt plan
    holds for them; other stateful mixers refuse it."""
    return capabilities_of(config).tree_attention is TreeAttentionPath.PREFIX_STATE


def supports_expert_placement(config) -> bool:
    return capabilities_of(config).expert_placement


def keeps_layers_with_experts(config) -> bool:
    return capabilities_of(config).kept_layers_with_experts


def saves_matmuls_over_kept_layers(config, device_memory_gib: float) -> bool:
    limit = capabilities_of(config).saved_matmuls_below_gib
    return limit is not None and device_memory_gib < limit


def packs_in_place_of_rows_alone(config) -> bool:
    """Whether packing replaces the per-row forward: a llama-4 query scale reads the per-document positions a packed
    row restarts. Read from the config, as the scale is a config field and not a family fact."""
    return llama_4_scaling_beta(config) > 0


def has_fused_kernel(config, kernel: FusedKernel) -> bool:
    return kernel in capabilities_of(config).fused_kernels
