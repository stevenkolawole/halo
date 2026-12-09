"""DPO's policy and reference forwards over pairs without padding, each prompt once (:mod:`pair_rows`). TRL's loss stays
as it is: it gets rows cut to their answers, and the model it calls runs the flattened row in their place."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager

import torch
import torch.nn as nn
from trl.trainer.dpo_trainer import DataCollatorForPreference

from halo.configs.preference import DPOScriptArguments
from halo.data.completion_spans import completion_labels
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.moe.balancing import expert_load_token_weights
from halo.trainers.preference.pair_rows import (
    FlatRow,
    flat_row_markers,
    flatten_pairs,
    log_flattening,
    log_varlen,
    resolve_prompt_sharing,
    set_attention,
    takes_logits_to_keep,
    varlen_in_place_of_sdpa,
)
from halo.trainers.preference.preference_rules import find_flattening_refusal


def _weighted_aux_loss(model: nn.Module, router_logits, weights: torch.Tensor) -> torch.Tensor:
    """The family's router aux loss with a shared prompt token counted once per answer: its mask is a token weight."""
    base = base_transformers_model(model)
    aux_loss = sys.modules[type(base).__module__].load_balancing_loss_func
    return aux_loss(router_logits, base.num_experts, base.num_experts_per_tok, weights)


class FlatDPOMixin:
    """Ahead of ``TRLPreferenceMixin``, whose fp32 log-probs then score the cut rows."""

    _pad_pairs = DPOScriptArguments.pad_pairs
    _flattens_rows = False
    _shares_prompts = False

    def __init__(self, *args, pad_pairs: bool = DPOScriptArguments.pad_pairs, **kwargs):
        self._pad_pairs = pad_pairs
        super().__init__(*args, **kwargs)

    def _configure_distributed_modes(self) -> None:
        """COLLECTIVE. The layout is chosen before the wrap, as tree attention is installed on the bare model."""
        varlen = varlen_in_place_of_sdpa(self._scored_models())
        refusal = self._find_flat_dpo_refusal()
        if varlen and refusal is not None:  # the rows stay padded, so SDPA serves them as the config asked
            set_attention(self._scored_models(), "sdpa")
        elif varlen:
            log_varlen("DPO")
        log_flattening("DPO", refusal)
        self._flattens_rows = refusal is None
        if self._flattens_rows:
            self._segment_markers = flat_row_markers(self.model.config)
            # A cut from the left leaves a pair's rows with different parts of the prompt.
            same_prompts = self.args.max_length is None or self.args.truncation_mode == "keep_start"
            self._shares_prompts = same_prompts and all(
                resolve_prompt_sharing("DPO", model, self.args) for model in self._scored_models()
            )
        super()._configure_distributed_modes()

    def _scored_models(self) -> list[nn.Module]:
        return [self.model] if self.ref_model is None else [self.model, self.ref_model]

    def _find_flat_dpo_refusal(self) -> str | None:
        if self.use_chunked_dpo_logprobs:
            return "use_chunked_dpo_logprobs scores padded rows."
        if self._pad_pairs:
            return "pad_pairs is set."
        if type(self.data_collator) is not DataCollatorForPreference and not self._is_vision_dataset:
            return f"{type(self.data_collator).__name__} may not build rows as TRL's DataCollatorForPreference does."
        for model in self._scored_models():
            refusal = find_flattening_refusal(
                model, self.args, self.parallelism_config, is_vlm=self._is_vision_dataset, data_collator=None
            )
            if refusal is not None:
                return refusal
            if not takes_logits_to_keep(model):
                return f"{type(model).__name__} computes logits at every position."
        configs = [base_transformers_model(model).config for model in self._scored_models()]
        if any(
            (config.model_type, getattr(config, "sliding_window", None))
            != (configs[0].model_type, getattr(configs[0], "sliding_window", None))
            for config in configs
        ):
            return "the reference model is of another architecture than the policy."
        return None

    def compute_ref_log_probs(self, model, inputs):
        if not self._flattens_rows:
            return super().compute_ref_log_probs(model, inputs)
        with self._flat_forwards(inputs) as answers:
            return super().compute_ref_log_probs(model, answers)

    def _compute_loss(self, model, inputs, return_outputs):
        # A caller that asks for the outputs reads them beside the padded input_ids.
        if not self._flattens_rows or return_outputs:
            return super()._compute_loss(model, inputs, return_outputs)
        with self._flat_forwards(inputs) as answers:
            return super()._compute_loss(model, answers, return_outputs)

    @contextmanager
    def _flat_forwards(self, inputs: dict[str, torch.Tensor]) -> Iterator[dict[str, torch.Tensor]]:
        """TRL's batch with each row cut to its answer and the token before it. While the block runs, the policy and the
        reference take that batch and return its logits from the flattened row. ``attention_mask`` stays whole, as TRL
        counts the trained tokens on it."""
        input_ids, attention_mask, completion_mask = (
            inputs[name] for name in ("input_ids", "attention_mask", "completion_mask")
        )
        prompts = ((completion_mask.cumsum(dim=1) == 0) & attention_mask.bool()).sum(dim=1)
        starts = (prompts - 1).clamp(min=0)
        chosen, rejected = attention_mask.sum(dim=1).chunk(2)
        lengths = torch.stack([prompts[: chosen.numel()], chosen, rejected], dim=1)
        # One host read: the attention plan is built there, and the cut rows need their width.
        *pairs, (answer_width, _, _) = torch.cat(
            [lengths, (attention_mask.sum(dim=1) - starts).max().expand(1, 3)]
        ).tolist()
        row = flatten_pairs(
            input_ids,
            attention_mask,
            completion_labels(input_ids, completion_mask),
            pairs if self._shares_prompts else None,
            config=self.model.config,
            markers=self._segment_markers,
            scored_only=True,
        )
        columns = starts.unsqueeze(1) + torch.arange(answer_width, device=starts.device)
        inside, columns = columns < input_ids.size(1), columns.clamp(max=input_ids.size(1) - 1)
        answers = {
            **inputs,
            "input_ids": input_ids.gather(1, columns),
            "completion_mask": completion_mask.gather(1, columns) * inside,
        }
        place = (row.sequence, row.column - starts[row.sequence])
        hooks = []
        for model in self._scored_models():
            hooks += [
                model.register_forward_pre_hook(_flat_inputs(row), with_kwargs=True),
                model.register_forward_hook(_answer_logits(row, place, tuple(answers["input_ids"].shape))),
            ]
        try:
            with expert_load_token_weights(row.prompt_weights):
                yield answers
        finally:
            for hook in hooks:
                hook.remove()


def _flat_inputs(row: FlatRow):
    def swap(model, args, kwargs):
        kept = {name: value for name, value in kwargs.items() if name not in ("input_ids", "attention_mask")}
        return args, kept | row.forward_kwargs

    return swap


def _answer_logits(row: FlatRow, place: tuple[torch.Tensor, torch.Tensor], shape: tuple[int, int]):
    def restore(model, args, outputs):
        logits = outputs.logits
        outputs.logits = logits.new_zeros(*shape, logits.size(-1)).index_put(place, logits[0])
        if row.prompt_weights is not None and outputs.get("aux_loss") is not None:
            outputs.aux_loss = _weighted_aux_loss(model, outputs.router_logits, row.prompt_weights)
        return outputs

    return restore
