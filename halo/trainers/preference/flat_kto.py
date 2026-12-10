"""KTO's policy and reference forwards over rows without padding, in training each on the rank with room. TRL's loss stays
as it is: it gets rows cut to their answers, and the model it calls runs the flattened row in their place."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from typing import NamedTuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from transformers.utils import is_flash_attn_2_available
from trl.trainer.kto_trainer import DataCollatorForUnpairedPreference

from halo.data.completion_spans import completion_labels
from halo.env import env_flag
from halo.hardware import supports_flash_attention
from halo.model_loading.model_preparation import apply_family_patches
from halo.models.attention.selection import (
    effective_attn_implementation,
    has_attention_logit_softcap,
    has_head_dim_beyond_flash,
    is_flash_attn_implementation,
)
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.kept_layers import CUDA_MEMORY, DeviceMemory, KeptLayers
from halo.runtime.collectives import all_gather_cat
from halo.runtime.ranks import is_global_main_process, is_multi_rank_run
from halo.trainers.preference.flat_logits import scoring_flat_logits, stand_in
from halo.trainers.preference.moved_pairs import plan_pairs
from halo.trainers.preference.pair_rows import (
    FlatRow,
    flat_row_markers,
    flatten_pairs,
    log_flattening,
    takes_logits_to_keep,
)
from halo.trainers.preference.preference_rules import find_flattening_refusal

logger = logging.getLogger(__name__)

# TRL's batch holds two sets of rows: the answers, and under the `kto` loss each prompt with another row's answer.
_ANSWERS, _KL = "", "KL_"
# A dense kernel's mask is the square of the joined row: 1 GiB of booleans at this length.
_MAX_DENSE_ROW = 2**15
# Kill switch: off, TRL's log-probs run over a padded [rows, width, vocabulary] plane of the flattened logits.
FLAT_LOGPROBS_ENV = "HALO_KTO_FLAT_LOGPROBS"


class _CutRows(NamedTuple):
    """One set of rows: what TRL reads (``input_ids``, ``completion_mask``), and the flattened row its model runs."""

    input_ids: torch.Tensor
    completion_mask: torch.Tensor
    row: FlatRow
    place: tuple[torch.Tensor, torch.Tensor]


class FlatKTOMixin:
    """Ahead of ``TRLPreferenceMixin``, whose fp32 log-probs then score the cut rows."""

    _flattens_rows = False
    _moves_rows = False
    # kept_layers_per_step: built at the first training step, when the model holds its sharded weights.
    _kept_layers: KeptLayers | None = None
    _kept_layers_memory: DeviceMemory = CUDA_MEMORY
    _kept_count: int | None = None
    _logged_flat_scores = False

    def __init__(self, *args, kept_layers_per_step: bool | None = None, **kwargs):
        self.kept_layers_per_step = kept_layers_per_step
        super().__init__(*args, **kwargs)

    def _configure_distributed_modes(self) -> None:
        varlen = self._varlen_in_place_of_sdpa()
        refusal = self._find_flat_kto_refusal()
        if varlen and refusal is not None:  # the rows stay padded, so SDPA serves them as the config asked
            self._set_attention("sdpa")
        elif varlen and is_global_main_process():
            logger.info("KTO's joined rows run FlashAttention 2's varlen kernel in place of SDPA's block mask.")
        log_flattening("KTO", refusal)
        self._flattens_rows = refusal is None
        able = bool(self._flattens_rows and self.args.gradient_checkpointing)
        if self.kept_layers_per_step is None:  # unset: on wherever it can run
            self.kept_layers_per_step = able
        if self.kept_layers_per_step and not able:
            raise ValueError(
                "kept_layers_per_step chooses which checkpointed layers keep their activations on KTO's flattened rows: "
                f"set gradient_checkpointing: true, and let KTO flatten its rows ({refusal or 'it does'})."
            )
        if self._flattens_rows:
            self._segment_markers = flat_row_markers(self.model.config)
            self._moves_rows = (
                is_multi_rank_run() and self.parallelism_config.data_parallel_size == dist.get_world_size()
            )
            if self._moves_rows and is_global_main_process():
                logger.info("KTO evens out rows across ranks: a row may train away from the rank that drew it.")
        super()._configure_distributed_modes()

    def _varlen_in_place_of_sdpa(self) -> bool:
        """Where the config asks for SDPA and FlashAttention 2 runs here, joined rows take its varlen kernel: SDPA would
        need a dense block mask over every joined token. The attention of each row is the same; on the KTO row at batch
        8 on an H200 the 8 full-attention layers took 11.1 ms per step against 125 ms, with outputs and gradients as
        near float32 (runs/dense_models/results/fa3_kto)."""
        if not (torch.cuda.is_available() and is_flash_attn_2_available() and supports_flash_attention()):
            return False
        for model in self._scored_models():
            config = base_transformers_model(model).config
            if effective_attn_implementation(config) != "sdpa" or has_head_dim_beyond_flash(config):
                return False
            if has_attention_logit_softcap(config):
                return False
        self._set_attention("flash_attention_2")
        return True

    def _set_attention(self, attn_implementation: str) -> None:
        """On the loaded models' configs (each level, as the load resolves it), with the family patches the load applies."""
        for model in self._scored_models():
            config = base_transformers_model(model).config
            for level in {id(c): c for c in (config, config.get_text_config())}.values():
                level._attn_implementation = attn_implementation
            apply_family_patches(config, attn_implementation)

    def _scored_models(self) -> list[nn.Module]:
        return [self.model] if self.ref_model is None else [self.model, self.ref_model]

    def _find_flat_kto_refusal(self) -> str | None:
        if self.aux_loss_enabled:
            return "the router aux loss is a mean over a rank's own rows."
        if type(self.data_collator) is not DataCollatorForUnpairedPreference:
            return f"{type(self.data_collator).__name__} may not build rows as TRL's text collator does."
        for model in self._scored_models():
            refusal = find_flattening_refusal(
                model,
                self.args,
                self.parallelism_config,
                is_vlm=self._is_vision_dataset,
                data_collator=None,
                allow_gated_delta_net=True,
            )
            if refusal is not None:
                return refusal
            if not takes_logits_to_keep(model):
                return f"{type(model).__name__} computes logits at every position."
            if not is_flash_attn_implementation(effective_attn_implementation(model.config)):
                batch = max(self.args.per_device_train_batch_size, self.args.per_device_eval_batch_size)
                if self.args.max_length is None or batch * self.args.max_length > _MAX_DENSE_ROW:
                    return f"a dense attention mask over more than {_MAX_DENSE_ROW} joined tokens would not pay."
        if len({model.config.model_type for model in self._scored_models()}) > 1:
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
        if self._moves_rows and self.model.training:
            inputs = move_kto_rows(inputs, self._train_batch_size)
        with self._flat_forwards(inputs) as answers, self._keeping_layers(model, inputs):
            return super()._compute_loss(model, answers, return_outputs)

    def _keeping_layers(self, model, inputs: dict[str, torch.Tensor]):
        """COLLECTIVE on a training step with kept_layers_per_step: every rank keeps the count the poorest one can afford.
        The step's sizes are the tokens of both sets of rows and the logit positions TRL reads in each."""
        if not (self.kept_layers_per_step and model.training and torch.is_grad_enabled()):
            return nullcontext()
        if self._kept_layers is None:
            self._kept_layers = KeptLayers(model, self._kept_layers_memory)
        sizes = []
        for prefix in (_ANSWERS, _KL):
            if f"{prefix}attention_mask" in inputs:
                answers = inputs[f"{prefix}completion_mask"]
                sizes += [
                    int(inputs[f"{prefix}attention_mask"].sum()),
                    (int(answers.sum(dim=1).max()) + 1) * len(answers),
                ]
        sizes = tuple(sizes)
        device = inputs["attention_mask"].device
        count = self._kept_layers.agree(self._kept_layers.forecast(sizes).kept, device)
        if count != self._kept_count and is_global_main_process():
            logger.info("KTO keeps the activations of %d of %d decoder layers.", count, len(self._kept_layers.layers))
        self._kept_count = count
        return self._kept_layers.keeping(count, sizes)

    @contextmanager
    def _flat_forwards(self, inputs: dict[str, torch.Tensor]) -> Iterator[dict[str, torch.Tensor]]:
        """TRL's batch with each row cut to its answer and the token before it. While the block runs, the policy and the
        reference take either set of rows and return its logits from the flattened row. The attention masks stay whole,
        as TRL counts the trained tokens on them."""
        prefixes = [prefix for prefix in (_ANSWERS, _KL) if f"{prefix}input_ids" in inputs]
        cuts, answers, running = [], dict(inputs), []
        for prefix in prefixes:
            cuts.append(self._cut_rows(inputs, prefix, other_than=cuts[0].input_ids.size(1) if cuts else None))
        for prefix, cut in zip(prefixes, cuts, strict=True):
            answers |= {f"{prefix}input_ids": cut.input_ids, f"{prefix}completion_mask": cut.completion_mask}

        def flatten(model, args, kwargs):
            given = args[0] if args else kwargs["input_ids"]
            # TRL and a wrapper may copy the batch, so the sets are told apart by their widths.
            cut = next((cut for cut in cuts if cut.input_ids.shape == given.shape), None)
            if cut is None:
                raise RuntimeError(
                    "TRL's KTO loss forwards rows other than its batch's. Re-audit FlatKTOMixin against it."
                )
            running.append(cut)
            kept = {name: value for name, value in kwargs.items() if name not in ("input_ids", "attention_mask")}
            # With a cache, transformers builds a dense kernel's mask without the document borders, and TRL's reference
            # scoring leaves use_cache to the config.
            return (), kept | cut.row.forward_kwargs | {"use_cache": False}

        def restore(model, args, outputs):
            cut, logits = running.pop(), outputs.logits
            if flat_scores:
                outputs.logits = stand_in(logits[0], cut.place, tuple(cut.input_ids.shape))
            else:
                outputs.logits = logits.new_zeros(*cut.input_ids.shape, logits.size(-1)).index_put(
                    cut.place, logits[0]
                )
            return outputs

        # TRL's log-prob functions score the flattened logits behind a stand-in, so no padded logits plane is built.
        flat_scores = env_flag(FLAT_LOGPROBS_ENV, default=True)
        if flat_scores and not self._logged_flat_scores:
            self._logged_flat_scores = True
            if is_global_main_process():
                logger.info("KTO scores the flattened logits without a padded logits plane.")
        hooks = []
        for model in self._scored_models():
            hooks += [
                model.register_forward_pre_hook(flatten, with_kwargs=True),
                model.register_forward_hook(restore),
            ]
        try:
            with scoring_flat_logits() if flat_scores else nullcontext():
                yield answers
        finally:
            for hook in hooks:
                hook.remove()

    def _cut_rows(self, inputs: dict[str, torch.Tensor], prefix: str, other_than: int | None) -> _CutRows:
        """``other_than`` is a width these rows must not have; they get one unscored column more instead."""
        input_ids, attention_mask, completion_mask = (
            inputs[f"{prefix}{name}"] for name in ("input_ids", "attention_mask", "completion_mask")
        )
        lengths = attention_mask.sum(dim=1)
        starts = (lengths - completion_mask.sum(dim=1) - 1).clamp(min=0)
        row = flatten_pairs(
            input_ids,
            attention_mask,
            completion_labels(input_ids, completion_mask),
            None,
            config=self.model.config,
            markers=self._segment_markers,
            scored_only=True,
        )
        width = int((lengths - starts).max())
        columns = starts.unsqueeze(1) + torch.arange(width + (width == other_than), device=starts.device)
        inside, columns = columns < input_ids.size(1), columns.clamp(max=input_ids.size(1) - 1)
        return _CutRows(
            input_ids.gather(1, columns),
            completion_mask.gather(1, columns) * inside,
            row,
            (row.sequence, row.column - starts[row.sequence]),
        )


def move_kto_rows(batch: dict[str, torch.Tensor], batch_size: int) -> dict[str, torch.Tensor]:
    """COLLECTIVE over the default group. ``batch`` with the rows this rank trains in place of its own. Every rank keeps
    its number of rows, so TRL's mean over a rank's rows, averaged over ranks, stays the mean over the step's rows. The
    KL rows enter the loss through one mean over the step, so they are dealt apart from the answers. One host read."""
    ranks, rows = dist.get_world_size(), batch["input_ids"].size(0)
    prefixes = [prefix for prefix in (_ANSWERS, _KL) if f"{prefix}input_ids" in batch]
    lengths = torch.stack([batch[f"{prefix}attention_mask"].sum(dim=1) for prefix in prefixes], dim=1)
    everyone = all_gather_cat(F.pad(lengths, (0, 0, 0, batch_size - rows)), 0, None, ranks).tolist()
    moved = dict(batch)
    for prefix, costs in zip(prefixes, map(list, zip(*everyone, strict=True)), strict=True):
        plan = plan_pairs(costs, ranks, equal_counts=True)
        if plan is None:
            continue
        mine, width = plan[dist.get_rank()], max(costs)
        index = torch.tensor(mine, device=lengths.device)
        for name, value in batch.items():
            if ("KL_" in name) != (prefix == _KL):
                continue
            if value.dim() == 2:
                value = F.pad(value, (0, width - value.size(1)))
            value = all_gather_cat(value.contiguous(), 0, None, ranks)[index]
            moved[name] = value[:, : max(costs[row] for row in mine)] if value.dim() == 2 else value
    return moved
