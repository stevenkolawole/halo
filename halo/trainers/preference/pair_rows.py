"""Preference pairs as one row without padding, each prompt in it once where tree attention is verified. SMPO and DPO
build their forward here and keep their own losses."""

from __future__ import annotations

import inspect
import logging
from typing import NamedTuple

import torch
import torch.nn as nn
from transformers.utils import is_flash_attn_2_available

from halo.hardware import supports_flash_attention
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, next_token_targets
from halo.model_loading.model_preparation import apply_family_patches
from halo.models.attention.sdpa_flex_sliding import SDPA_FLEX_SLIDING
from halo.models.attention.selection import (
    effective_attn_implementation,
    has_attention_logit_softcap,
    has_head_dim_beyond_flash,
    is_flash_attn_implementation,
)
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.segment_markers import (
    SegmentMarkers,
    segment_marker_kwargs,
    segment_markers_for,
    send_marker_kwargs,
)
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)


def log_flattening(method: str, refusal: str | None) -> None:
    if is_global_main_process():
        logger.info(
            f"{method} flattens each batch into one row without padding."
            if refusal is None
            else f"{method} forwards padded batches: {refusal}"
        )


def varlen_in_place_of_sdpa(models: list[nn.Module]) -> bool:
    """Where the config asks for SDPA (built as ``sdpa_flex_sliding`` for a windowed model) and FlashAttention 2 runs here, joined rows take its varlen kernel, which this sets
    on ``models``: SDPA would need a dense block mask over every joined token, and tree attention runs on flash kernels
    only. The attention of each row is the same; on the KTO row at batch 8 on an H200 the 8 full-attention layers took
    11.1 ms per step against 125 ms, with outputs and gradients as near float32 (runs/dense_models/results/fa3_kto).
    The caller sets SDPA back where its rows stay padded."""
    if not (torch.cuda.is_available() and is_flash_attn_2_available() and supports_flash_attention()):
        return False
    for model in models:
        config = base_transformers_model(model).config
        if effective_attn_implementation(config) not in ("sdpa", SDPA_FLEX_SLIDING) or has_head_dim_beyond_flash(
            config
        ):
            return False
        if has_attention_logit_softcap(config):
            return False
    set_attention(models, "flash_attention_2")
    return True


def set_attention(models: list[nn.Module], attn_implementation: str) -> None:
    """On the loaded models' configs (each level, as the load resolves it), with the family patches the load applies."""
    for model in models:
        config = base_transformers_model(model).config
        for level in {id(c): c for c in (config, config.get_text_config())}.values():
            level._attn_implementation = attn_implementation
        apply_family_patches(config, attn_implementation)


def log_varlen(method: str) -> None:
    if is_global_main_process():
        logger.info(f"{method}'s joined rows run FlashAttention 2's varlen kernel in place of SDPA's block mask.")


def takes_logits_to_keep(model: nn.Module) -> bool:
    return "logits_to_keep" in inspect.signature(base_transformers_model(model).forward).parameters


def flat_row_markers(config) -> SegmentMarkers:
    """``position_ids`` alone keep the flattened row's documents apart in attention; these are the segment markers this
    family's conv / linear-attention mixers read on top. A flash backend takes the varlen set too, which every attention
    layer would otherwise derive from ``position_ids``, each a host read."""
    markers = segment_markers_for(config)
    return SegmentMarkers(
        seq_idx=markers.seq_idx,
        cu_seq_lens=markers.cu_seq_lens or is_flash_attn_implementation(effective_attn_implementation(config)),
    )


class RowLayout(NamedTuple):
    """Where padded rows' tokens go in their flattened row, read off the masks alone: ``tokens`` (flat indices into the
    padded rows), their ``position_ids``, the segment ``markers``, and ``scoring``, the positions whose next token holds
    a label."""

    tokens: torch.Tensor
    position_ids: torch.Tensor
    markers: dict
    scoring: torch.Tensor

    def to(self, device: torch.device) -> RowLayout:
        """Non-blocking copies, so a layout built on the host reaches the device without a sync."""
        return RowLayout(
            self.tokens.to(device, non_blocking=True),
            self.position_ids.to(device, non_blocking=True),
            send_marker_kwargs(self.markers, device),
            self.scoring.to(device, non_blocking=True),
        )


def mask_layout(attention_mask: torch.Tensor, labelled: torch.Tensor, markers: SegmentMarkers) -> RowLayout:
    """``labelled`` is True where a row's label holds a token. Built where the masks are: host masks need no device
    read."""
    tokens = attention_mask.flatten().nonzero().squeeze(1)
    # Counted off the mask: a caller's collator may leave pads between a prompt and its answer.
    position_ids = (attention_mask.cumsum(dim=1) - 1).flatten()[tokens].unsqueeze(0)
    # A document's first token is not predicted from inside its document.
    labelled = labelled.flatten()[tokens] & (position_ids[0] != 0)
    scoring = labelled[1:].nonzero().squeeze(1)
    return RowLayout(tokens, position_ids, segment_marker_kwargs(position_ids, markers), scoring)


class FlatRow(NamedTuple):
    """``targets``, ``sequence`` and ``column`` describe each position with logits: the token it predicts, and its place
    in the padded rows."""

    forward_kwargs: dict
    targets: torch.Tensor
    sequence: torch.Tensor
    column: torch.Tensor


def flatten_pairs(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    *,
    markers: SegmentMarkers,
    scored_only: bool,
    layout: RowLayout | None = None,
) -> FlatRow:
    """The ``[chosen ⧺ rejected]`` rows as one row: each becomes one document whose ``position_ids`` restart at 0, with
    the family's segment markers for mixers that read them. ``scored_only`` asks the model for logits at the positions
    that predict a label. ``layout`` (:func:`mask_layout` of these masks and labels, on ``input_ids``' device) replaces
    the one read off them."""
    width = input_ids.size(1)
    layout = layout or mask_layout(attention_mask, labels != LABEL_IGNORE_INDEX, markers)
    tokens, position_ids, forward_kwargs = layout.tokens, layout.position_ids, dict(layout.markers)
    # A document's first token is not predicted from inside its document.
    flat_labels = labels.flatten()[tokens].masked_fill(position_ids[0] == 0, LABEL_IGNORE_INDEX)
    targets = next_token_targets(flat_labels.unsqueeze(0))[0]
    forward_kwargs |= {"input_ids": input_ids.flatten()[tokens].unsqueeze(0), "position_ids": position_ids}
    if scored_only:
        # The output layer is a vocabulary wide per position, and only an answer token's prediction is read.
        scoring = layout.scoring
        targets, tokens = targets[scoring], tokens[scoring]
        forward_kwargs["logits_to_keep"] = scoring
    return FlatRow(forward_kwargs, targets, tokens // width, tokens % width)
