"""Preference pairs as one row without padding, each prompt in it once where tree attention is verified. SMPO and DPO
build their forward here and keep their own losses."""

from __future__ import annotations

import inspect
import logging
from typing import NamedTuple

import torch
import torch.nn as nn
from accelerate.utils import send_to_device
from transformers.utils import is_flash_attn_2_available

from halo.data.collators.smpo import share_pair_prompts
from halo.hardware import supports_flash_attention
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, next_token_targets
from halo.model_loading.dtype import resolve_training_dtype
from halo.model_loading.model_preparation import apply_family_patches
from halo.model_loading.parallel.whole_model import warm_tree_attention_kernels
from halo.models.attention.gpt_oss_sinks import is_sink_key
from halo.models.attention.sdpa_flex_sliding import SDPA_FLEX_SLIDING
from halo.models.attention.selection import (
    effective_attn_implementation,
    has_attention_logit_softcap,
    has_head_dim_beyond_flash,
    is_flash_attn_implementation,
)
from halo.models.attention.tree import install_tree_attention, resolve_tree_plan_options
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.capabilities import supports_prompt_state_carry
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


def _has_stateful_mixers(model: nn.Module) -> bool:
    """Stateful mixers the pair-prompt plan cannot carry a state into: all but a Mamba-2 scan's."""
    config = base_transformers_model(model).config
    try:
        options = resolve_tree_plan_options(config, prefix=True)
    except ValueError:  # no tree family: install_tree_attention gives the refusal
        return False
    return options["conv_kernel"] is not None and not supports_prompt_state_carry(config)


def resolve_prompt_sharing(method: str, model: nn.Module, args) -> bool:
    """COLLECTIVE. Whether a pair's answers can read one copy of their prompt, where tree attention is verified for the
    model, which this installs."""
    refusal = None
    if any(is_sink_key(name) and param.requires_grad for name, param in model.named_parameters()):
        refusal = "train_sinks is unverified under tree attention."
    elif _has_stateful_mixers(model):
        refusal = "the pair-prompt plan carries no conv or recurrence parts for linear-attention layers."
    else:
        try:
            install_tree_attention(model, "gather", prefix=True)
        except ValueError as exc:
            refusal = exc
        else:
            warm_tree_attention_kernels(model, dtype=resolve_training_dtype(args), full_form="gather")
    if is_global_main_process():
        logger.info(
            f"{method} forwards each pair's prompt once."
            if refusal is None
            else f"{method} forwards each pair's prompt with both answers: {refusal}"
        )
    return refusal is None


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
    in the padded rows. ``prompt_weights`` counts the answers each token serves, ``None`` with every prompt repeated. A
    row built in a dataloader worker carries no ``column``."""

    forward_kwargs: dict
    targets: torch.Tensor
    sequence: torch.Tensor
    column: torch.Tensor | None = None
    prompt_weights: torch.Tensor | None = None
    pad: int = 0  # tokens of the pad document at the row's end (a token bucket); routed to no expert


def flatten_pairs(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    lengths: list[list[int]] | None = None,
    *,
    markers: SegmentMarkers,
    scored_only: bool,
    config=None,
    layout: RowLayout | None = None,
    pad_to: int | tuple[int, ...] | None = None,
) -> FlatRow:
    """The ``[chosen ⧺ rejected]`` rows as one row: each becomes one document whose ``position_ids`` restart at 0, with
    the family's segment markers for mixers that read them. ``lengths``, each pair's prompt, chosen row and rejected row,
    share the prompts of rows flushed left (tree attention, read off the model ``config``): a rejected document starts at
    its last prompt token and reads the rest in the chosen one. ``scored_only`` asks the model for logits at the
    positions that predict a label. Without ``lengths``, ``layout`` (:func:`mask_layout` of these masks and labels, on
    ``input_ids``' device) replaces the one read off them. ``pad_to`` appends one document that fills the row to the
    smallest of these token counts that holds it: the row's own tokens again, positions from 0, no logits, and (through
    ``FlatRow.pad`` and :func:`unrouted_tokens`) no expert, so every step forwards one shape."""
    width = input_ids.size(1)
    if pad_to is not None and not scored_only:
        raise ValueError("flatten_pairs: pad_to needs scored_only, so the pad document has no logits")
    if lengths is None:
        layout = layout or mask_layout(attention_mask, labels != LABEL_IGNORE_INDEX, markers)
        tokens, position_ids, forward_kwargs, plan = layout.tokens, layout.position_ids, dict(layout.markers), None
        pad = _pad_length(tokens.numel(), pad_to)
        if pad:
            forward_kwargs = segment_marker_kwargs(_with_pad_positions(position_ids, pad), markers)
    else:
        if layout is not None or config is None:
            raise ValueError(
                "shared prompts take their layout from the tree plan of the model config, not a mask layout"
            )
        options = resolve_tree_plan_options(config, prefix=True)
        forwarded = sum(chosen + rejected - max(prompt - 1, 0) for prompt, chosen, rejected in lengths)
        pad = _pad_length(forwarded, pad_to)
        tokens, plan = send_to_device(
            share_pair_prompts(
                lengths,
                width,
                sliding_window=options["sliding_window"],
                conv_kernel=options["conv_kernel"],
                pad=pad,
                fixed=_fixed_plan(input_ids, forwarded + pad, pad_to),
            ),
            input_ids.device,
        )
        # Shared rows are flushed left, so a token's column is its position. The mask may describe other rows than the
        # forwarded ones, as when SMPO moves pairs.
        position_ids = (tokens % width).unsqueeze(0)
        forward_kwargs = {TREE_ATTENTION_KEY: plan}
    # A document's first token is not predicted from inside its document.
    flat_labels = labels.flatten()[tokens].masked_fill(position_ids[0] == 0, LABEL_IGNORE_INDEX)
    targets = next_token_targets(flat_labels.unsqueeze(0))[0]
    row_ids = input_ids.flatten()[tokens]
    if pad:
        row_ids = torch.cat([row_ids, row_ids.repeat(-(-pad // row_ids.numel()))[:pad]])
    forward_kwargs |= {"input_ids": row_ids.unsqueeze(0), "position_ids": _with_pad_positions(position_ids, pad)}
    if scored_only:
        # The output layer is a vocabulary wide per position, and only an answer token's prediction is read.
        scoring = layout.scoring if layout is not None else (targets != LABEL_IGNORE_INDEX).nonzero().squeeze(1)
        targets, tokens = targets[scoring], tokens[scoring]
        forward_kwargs["logits_to_keep"] = scoring
    return FlatRow(forward_kwargs, targets, tokens // width, tokens % width, plan and plan["leaf_count"], pad)


def _fixed_plan(input_ids: torch.Tensor, bucket: int, pad_to: int | tuple[int, ...] | None) -> tuple[int, int] | None:
    """A bucketed row's plan shapes, the same for every row of the bucket: a sequence per input row and one for the pad,
    and twice the bucket in keys. A row gathers its own tokens plus its rejected rows' shared prompts, which are tokens
    of its chosen rows, so it never gathers more."""
    return None if pad_to is None else (input_ids.size(0) + 1, 2 * bucket)


def _pad_length(tokens: int, pad_to: int | tuple[int, ...] | None) -> int:
    """Pad up to the smallest bucket that holds the row; a row longer than every bucket stays unpadded (it runs eager)."""
    if pad_to is None:
        return 0
    fits = [bucket for bucket in ((pad_to,) if isinstance(pad_to, int) else pad_to) if bucket >= tokens]
    return min(fits) - tokens if fits else 0


def _with_pad_positions(position_ids: torch.Tensor, pad: int) -> torch.Tensor:
    if not pad:
        return position_ids
    return torch.cat([position_ids, torch.arange(pad, device=position_ids.device).unsqueeze(0)], dim=1)
