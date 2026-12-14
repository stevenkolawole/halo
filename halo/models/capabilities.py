"""What each model family supports, read by shared code in place of a ``model_type`` test.

A fact that already has a home is read from it: the tree-attention path from ``TREE_FAMILIES``, the stateful mixers
from the segment markers, routed experts from the config. Facts with no other home sit in one
:class:`ModelCapabilities` row per family in :data:`MODEL_CAPABILITIES`; an unlisted family keeps every such lever off."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from halo.kernels.logprobs import LogprobKernel
from halo.models.attention.tree import PREFIX_FAMILIES, TREE_FAMILIES
from halo.models.introspection.config_access import text_config
from halo.models.moe.config_fields import has_routed_experts
from halo.models.moe.family_specs import llama_4_scaling_beta
from halo.models.segment_markers import SegmentMarkers, segment_markers_for


class TreeAttentionPath(Enum):
    """How a pair's or group's answers read one copy of their prompt. ``MASK``: through the tree mask, with any
    stateful mixer restarted per answer by its tree kernels. ``NONE``: the family has no tree path."""

    NONE = "none"
    MASK = "mask"


@dataclass(frozen=True)
class ModelCapabilities:
    """One family's declared facts. ``model_types`` are the text-config types the row answers to.

    ``kept_layers_with_experts``: a routed-expert family measured faster with kept layers than with full
    checkpointing (a dense family takes kept layers without a row). ``saved_matmuls_below_gib``: on packed rows under
    checkpointing, keep the matrix products' outputs in place of kept layers on a card with less memory than this.
    ``answer_logprob_kernel``: the fused kernel the preference trainers read answer log-probs with, the one measured on
    the family's row. ``layer_graphs``: the family's decoder layers can replay as CUDA graphs at padded token buckets
    (``layer_graph_token_buckets``, :class:`halo.models.compiled_layers.LayerGraphRun`); off unless a run sets them.
    ``kept_layers_reserved_gib``: the GiB the kept-layers forecast leaves free in place of 10% of the card.
    ``early_first_gathers``: a step's first FSDP2 gathers start before its host preparation."""

    model_types: tuple[str, ...]
    kept_layers_with_experts: bool = False
    saved_matmuls_below_gib: float | None = None
    answer_logprob_kernel: LogprobKernel = LogprobKernel.CHUNKED
    layer_graphs: bool = False
    kept_layers_reserved_gib: float | None = None
    early_first_gathers: bool = False


MODEL_CAPABILITIES = (
    ModelCapabilities(
        model_types=("gemma4", "gemma4_text"),
        kept_layers_with_experts=True,
        answer_logprob_kernel=LogprobKernel.QUACK,
        # Opt-in on every card: an H200 cannot hold the graph pools at expert parallel 8, and on 8 B300s two trees hung
        # at the first exchange of step 14, when one rank never reached the DeepEP barrier its peers waited in.
        layer_graphs=True,
    ),
    ModelCapabilities(model_types=("gpt_oss",), answer_logprob_kernel=LogprobKernel.TRITON),
    # Small 4's offline GRPO row on 8 B300s. The reserve covers what lies outside torch (CUDA context, NCCL, DeepEP
    # buffers: 5.2 GiB at 18 layers on H200) and fragmentation: 10% of a B300 (26.9 GiB) kept the MoE activations of 0
    # or 1 of 36 layers, 8 GiB keeps about 34 (runs/why/mistral4_reserve18.md).
    ModelCapabilities(model_types=("mistral4",), kept_layers_reserved_gib=8.0, early_first_gathers=True),
    ModelCapabilities(model_types=("muse_glimmer", "muse_glimmer_text"), saved_matmuls_below_gib=160.0),
    ModelCapabilities(model_types=("qwen3_5", "qwen3_5_text"), answer_logprob_kernel=LogprobKernel.QUACK),
)
NO_CAPABILITIES = ModelCapabilities(model_types=())


def _index_by_model_type(rows: tuple[ModelCapabilities, ...]) -> dict[str, ModelCapabilities]:
    index: dict[str, ModelCapabilities] = {}
    for row in rows:
        for model_type in row.model_types:
            if model_type in index:
                raise ValueError(f"model_type={model_type!r} has two ModelCapabilities rows; keep one.")
            index[model_type] = row
    return index


_BY_MODEL_TYPE = _index_by_model_type(MODEL_CAPABILITIES)


def _text_model_type(config) -> str:
    return getattr(text_config(config), "model_type", "")


def get_model_capabilities(config) -> ModelCapabilities:
    """The row for ``config``'s text model type, or :data:`NO_CAPABILITIES`."""
    return _BY_MODEL_TYPE.get(_text_model_type(config), NO_CAPABILITIES)


def get_tree_attention_path(config) -> TreeAttentionPath:
    return TreeAttentionPath.MASK if _text_model_type(config) in TREE_FAMILIES else TreeAttentionPath.NONE


def supports_prompt_state_carry(config) -> bool:
    """Whether the family's stateful mixers start each answer from its prompt's carried state (a Mamba-2 scan), so a
    pair's answers can share one prompt copy through them."""
    return _text_model_type(config) in PREFIX_FAMILIES


def has_stateful_mixers(config) -> bool:
    """Whether a packed row's documents must restart a conv or recurrent state, as the segment markers declare."""
    return segment_markers_for(config) != SegmentMarkers()


def supports_kept_layers(config) -> bool:
    """Dense families take kept layers; a routed-expert family only where its row declares them measured."""
    return not has_routed_experts(config) or get_model_capabilities(config).kept_layers_with_experts


def get_kept_layers_reserved_gib(config) -> float | None:
    return get_model_capabilities(config).kept_layers_reserved_gib


def get_answer_logprob_kernel(config) -> LogprobKernel:
    return get_model_capabilities(config).answer_logprob_kernel


def uses_saved_matmuls(config, device_memory_gib: float) -> bool:
    limit = get_model_capabilities(config).saved_matmuls_below_gib
    return limit is not None and device_memory_gib < limit


def uses_packing_over_rows_alone(config) -> bool:
    """Whether packing replaces the per-row forward: a llama-4 query scale reads the per-document positions a packed
    row restarts. A config field, not a family fact."""
    return llama_4_scaling_beta(config) > 0


def resolve_layer_graph_buckets(config, requested: list[int] | None) -> tuple[int, ...]:
    """The token buckets of the run's layer graphs: ``requested`` sorted once each, or none when unset or empty."""
    if not requested:
        return ()
    if not get_model_capabilities(config).layer_graphs:
        raise ValueError(
            f"layer_graph_token_buckets: model_type={_text_model_type(config)!r} has no layer graphs; leave it unset."
        )
    if any(bucket <= 0 for bucket in requested):
        raise ValueError(f"layer_graph_token_buckets={requested!r}: give positive token counts.")
    return tuple(sorted(set(requested)))
