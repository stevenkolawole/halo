# Copyright 2024 White Circle
#
# Licensed under the Halo License (the "License"): the Apache License, Version 2.0
# (a copy is provided in APACHE-2.0.txt), as modified by, and subject to, the
# Supplemental Terms in the LICENSE file at the root of this repository.
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Offline GRPO over stored completions and rewards. Full fine-tuning scores raw run-start reference log-probs once and
checkpoints them; CP owns token shards of the same rows, and every micro-batch divides by its share of the optimizer
step's denominator."""

import logging
from collections.abc import Callable
from contextlib import nullcontext
from typing import Any, Union

import datasets
import torch
import torch.distributed as dist
import torch.nn.functional as F
from peft import PeftConfig
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, IterableDataset
from transformers import (
    BaseImageProcessor,
    EvalPrediction,
    FeatureExtractionMixin,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    ProcessorMixin,
    Trainer,
    TrainerCallback,
)
from trl.trainer.utils import disable_dropout_in_model, selective_log_softmax

from halo.callbacks.variable_scheduler import VariableSchedulerCallback
from halo.configs.grpo_offline import OfflineGRPOConfig
from halo.data.collators.offline_grpo import (
    REF_PER_TOKEN_LOGPS_COLUMN,
    VISION_INPUTS_KEY,
    OfflineGRPOCPDataCollatorWithPadding,
    OfflineGRPODataCollatorWithPadding,
    OfflineGRPOVLMDataCollatorWithPadding,
)
from halo.distributed.context_parallel.sequence_chunks import cp_chunk_bounds, cp_sum_rows
from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, loss_token_counts_per_row
from halo.model_loading.dtype import resolve_training_dtype
from halo.model_loading.parallel.frozen_models import place_and_freeze
from halo.model_loading.parallel.peft_setup import peft_bf16_autocast, prepare_policy_model
from halo.model_loading.parallel.whole_model import resolve_trainer_model, warm_tree_attention_kernels
from halo.models.attention.selection import effective_attn_implementation, is_document_isolating_attn_implementation
from halo.models.attention.tree import install_tree_attention, resolve_tree_plan_options
from halo.models.capabilities import (
    TreeAttentionPath,
    get_kept_layers_reserved_gib,
    get_tree_attention_path,
    supports_kept_layers,
    uses_packing_over_rows_alone,
    uses_saved_matmuls,
)
from halo.models.introspection.context_window import is_bounded_length
from halo.models.kept_layers import (
    CUDA_MEMORY,
    DeviceMemory,
    KeptLayers,
    apply_attention_checkpoints,
    apply_saved_matmuls,
)
from halo.models.moe.balancing import expert_load_token_weights
from halo.models.moe.config_fields import has_routed_experts
from halo.runtime.collectives import all_gather_cat
from halo.runtime.consensus import rank_min
from halo.runtime.ranks import is_global_main_process, is_multi_rank_run
from halo.trainers.construction.training_args_overrides import keep_all_dataset_columns
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.full_logits_memory import LogitsWidth
from halo.trainers.grpo.logprob_scoring import (
    LogprobScoringMixin,
    completion_window,
    joined_row_spans,
    packed_row_markers,
)
from halo.trainers.grpo.objective.advantages import GROUP_ADVANTAGE_METHODS
from halo.trainers.grpo.objective.offline_loss import (
    LOSS_TYPES,
    PG_FORMULATIONS,
    clamp_negative_advantage_logps,
    offline_loss,
    offline_loss_normalizer,
    offline_token_objective,
)
from halo.trainers.grpo.offline.group_rows import tokenize_offline_splits
from halo.trainers.grpo.offline.group_sampler import GroupedLoaderMixin
from halo.trainers.grpo.offline.moved_rows import move_row_forwards, moved_rows
from halo.trainers.grpo.offline.offline_rules import (
    find_row_packing_refusal,
    forwards_rows_alone,
    reject_encoder_decoder,
    reject_image_batches_cut_per_row,
    reject_offline_cp_options,
    reject_offline_pp_options,
    reject_offline_vlm_parallelism,
    reject_unsupported_reference_input,
    require_processor,
    require_tokenizer,
    resolve_pp_max_length,
)
from halo.trainers.grpo.offline.pipeline_loss import OfflineGRPOPipelineMixin
from halo.trainers.grpo.offline.reference import OfflineGRPOReferenceMixin
from halo.trainers.grpo.packed_forward import build_packed_rows, build_shared_prompt_rows, group_shared_prompts
from halo.trainers.hidden_state_forward import reject_backbone_without_image_inputs
from halo.trainers.metrics.world_metrics import WorldMetrics

logger = logging.getLogger(__name__)


def _device_memory_gib() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 2**30


class OfflineGRPOTrainer(
    LogprobScoringMixin,
    OfflineGRPOPipelineMixin,
    GroupedLoaderMixin,
    OfflineGRPOReferenceMixin,
    DistributedTrainerMixin,
    Trainer,
):
    """Full fine-tuning freezes run-start per-token reference scores in each checkpoint; PEFT scores its base with
    adapters disabled; native expert LoRA uses an explicit frozen base model. ``is_vlm`` takes raw rows whose prompts
    hold images, tokenized through ``processing_class``, a processor; it excludes CP and PP."""

    _tag_names = ["trl", "offline-grpo"]

    # Single-forward objective whose denominators come from batch metadata alone; the KL reference
    # is scored by the shared reference sweep before training.
    PP_REFUSAL = None
    SUPPORTS_CP = True
    POLICY_GRADIENT_LOSS = True
    # Each micro-batch divides by its share of the step's denominator, so the parent's grad-accum division stands.
    LOSS_IS_OWN_MEAN = True
    # A KL reference is a separate model or the run-start scores, so only the saves read the policy's experts by id.
    _supports_expert_placement = True

    # Set by :meth:`_configure_row_packing`: every scoring forward flattens its rows in place of padding them.
    _packs_rows = False
    _saves_matmuls = _keeps_layers = False
    # Set beside it, at most one of the two: a training step's rows are dealt anew across the ranks by length, whole
    # (``_moves_rows``) or only their forward, with the log-probs sent home (``_moves_forwards``, under expert
    # parallelism, where the ranks meet in every MoE layer).
    _moves_rows = False
    _moves_forwards = False
    # Set beside it: the rows of a group read one copy of their prompt through tree attention.
    _shares_prompts = False
    # kept_layers_per_step: built at the first training step, when the model holds its sharded weights.
    _kept_layers: KeptLayers | None = None
    _kept_layers_memory: DeviceMemory = CUDA_MEMORY
    _kept_count: int | None = None
    _guards_attention_only: bool = False

    # Buffered per-sample key → logged sign prefixes (unclamped: negative side only, where it binds).
    _SIGN_METRIC_KEYS = {
        "logps": ("positive", "negative"),
        "pg_objective": ("positive", "negative"),
        "logps_unclamped": ("negative",),
        "kl": ("positive", "negative"),
        "ref_logps": ("positive", "negative"),
        "ref_logps_unclamped": ("negative",),
    }

    def __init__(
        self,
        model: PreTrainedModel | nn.Module = None,
        args: OfflineGRPOConfig = None,
        train_dataset: Union[Dataset, IterableDataset, "datasets.Dataset"] | None = None,
        eval_dataset: Union[Dataset, dict[str, Dataset], "datasets.Dataset"] | None = None,
        processing_class: PreTrainedTokenizerBase
        | BaseImageProcessor
        | FeatureExtractionMixin
        | ProcessorMixin
        | None = None,
        model_init: Callable[[], PreTrainedModel] | None = None,
        compute_loss_func: Callable | None = None,
        compute_metrics: Callable[[EvalPrediction], dict] | None = None,
        callbacks: list[TrainerCallback] | None = None,
        optimizers: tuple[torch.optim.Optimizer | None, torch.optim.lr_scheduler.LambdaLR | None] = (None, None),
        optimizer_cls_and_kwargs: tuple[type[torch.optim.Optimizer], dict[str, Any]] | None = None,
        preprocess_logits_for_metrics: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        peft_config: PeftConfig | None = None,
        ref_model: PreTrainedModel | nn.Module | None = None,
        parallelism_config: "ParallelismConfig" = None,
        save_sharded_ep: bool = False,
        is_vlm: bool = False,
        **kwargs,
    ):
        self._is_vlm = is_vlm
        processor = require_processor(processing_class) if is_vlm else None
        if is_vlm:
            reject_offline_vlm_parallelism(parallelism_config)
        resume_context_given = "resume_checkpoint" in kwargs
        self._init_reference_logps(
            resume_checkpoint=kwargs.pop("resume_checkpoint", None), resume_context_given=resume_context_given
        )
        reject_offline_cp_options(
            parallelism_config, ref_model, self._reference_mode(model, parallelism_config, peft_config)
        )
        self._sign_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}

        self._configure_objective(args, require_tokenizer(processing_class))
        self._precompute_reference = self.sweeps_run_start_reference(
            model, self.beta, parallelism_config, peft=peft_config is not None
        )
        reject_unsupported_reference_input(
            train_dataset,
            eval_dataset,
            active=self._precompute_reference,
            presharded=kwargs.get("dataset_presharded", False),
        )
        # Read by LogprobScoringMixin: CP always scores through the chunked sweep, PP refuses it.
        self._use_chunked_grpo_logprobs = args.use_chunked_grpo_logprobs or (
            parallelism_config is not None and parallelism_config.is_cp_mode
        )
        # Stored completions carry no sampling distribution to match, so log-probs are plain
        # (the full-logits path's implicit temperature); the chunked kernel divides by this.
        self.temperature = 1.0

        reject_offline_pp_options(args, parallelism_config, peft_config, compute_metrics)
        args.max_length = resolve_pp_max_length(args, parallelism_config)
        model = resolve_trainer_model(model, args, parallelism_config=parallelism_config)
        reject_encoder_decoder(model)
        self._use_chunked_grpo_logprobs |= forwards_rows_alone(
            args, parallelism_config, getattr(model, "config", None)
        )
        if is_vlm and self._use_chunked_grpo_logprobs:
            reject_backbone_without_image_inputs(model, flag="use_chunked_grpo_logprobs")
            reject_image_batches_cut_per_row(args, model.config, effective_attn_implementation(model.config))
        model, self._peft_has_been_casted_to_bf16 = prepare_policy_model(
            model, peft_config, args, disable_dropout=args.disable_dropout
        )
        dist_kwargs = self._init_distributed_config(
            kwargs,
            training_args=args,
            parallelism_config=parallelism_config,
            save_sharded_ep=save_sharded_ep,
            model=model,
        )
        model = dist_kwargs.pop("model")
        if parallelism_config.is_cp_mode:
            data_collator = OfflineGRPOCPDataCollatorWithPadding(
                pad_token_id=self.padding_value, cp_size=parallelism_config.cp_size
            )
        elif is_vlm:
            data_collator = OfflineGRPOVLMDataCollatorWithPadding(pad_token_id=self.padding_value, processor=processor)
        else:
            data_collator = OfflineGRPODataCollatorWithPadding(pad_token_id=self.padding_value)
        keep_all_dataset_columns(
            args,
            "OfflineGRPODataCollatorWithPadding requires remove_unused_columns=False (it reads "
            "prompt/completion/reward columns the Trainer would otherwise strip); forcing it off. "
            "Set it explicitly in your OfflineGRPOConfig.",
        )
        train_dataset, eval_dataset = tokenize_offline_splits(
            train_dataset,
            eval_dataset,
            args,
            processing_class,
            getattr(model, "config", None),
            getattr(model, "generation_config", None),
            is_vlm=is_vlm,
        )

        self.ref_model = self._kl_reference(model, ref_model, self.beta, self.parallelism_config, peft_config)
        if is_vlm and self._use_chunked_grpo_logprobs and self.ref_model is not None:
            reject_image_batches_cut_per_row(
                args, self.ref_model.config, effective_attn_implementation(self.ref_model.config)
            )
        if self.ref_model is not None and args.disable_dropout:
            disable_dropout_in_model(self.ref_model)
        callbacks = self._with_min_log_prob_scheduler(args, model, callbacks)

        super().__init__(
            model,
            args,
            data_collator,
            train_dataset,
            eval_dataset,
            processing_class,
            model_init,
            compute_loss_func,
            compute_metrics,
            callbacks,
            optimizers,
            optimizer_cls_and_kwargs,
            preprocess_logits_for_metrics,
            **dist_kwargs,
        )
        self._finish_offline_init(train_dataset, eval_dataset)

    def _configure_objective(self, args: OfflineGRPOConfig, tokenizer) -> None:
        """The loss-type and PG dispatches branch on these strings, so they are refused here rather than at the first
        microbatch."""
        self.padding_value = tokenizer.pad_token_id
        self.max_completion_length = args.max_completion_length
        self.min_log_prob = args.min_log_prob
        self.loss_type = args.loss_type
        if self.loss_type not in LOSS_TYPES:
            raise ValueError(f"Unknown loss type: {self.loss_type!r}. Supported types: {list(LOSS_TYPES)}")
        if args.advantage_method not in GROUP_ADVANTAGE_METHODS:
            raise ValueError(
                f"Unknown advantage_method: {args.advantage_method!r}. Supported: {list(GROUP_ADVANTAGE_METHODS)}"
            )
        if args.policy_gradient_formulation not in PG_FORMULATIONS:
            raise ValueError(
                f"Unknown policy_gradient_formulation: {args.policy_gradient_formulation!r}. "
                f"Supported: {list(PG_FORMULATIONS)}"
            )
        if self.loss_type == "dr_grpo" and not is_bounded_length(self.max_completion_length):
            raise ValueError(
                f"loss_type='dr_grpo' normalizes by max_completion_length, so it must be set to a "
                f"positive value (got {self.max_completion_length!r}); it is the loss constant, not a "
                f"generation budget. A zero or negative constant divides the loss by zero or flips its sign."
            )
        self.beta = args.kl_beta
        if is_global_main_process():
            logger.info(f"Using loss type: {self.loss_type}")
            logger.info(f"Using PG formulation: {args.policy_gradient_formulation}")

    @staticmethod
    def _with_min_log_prob_scheduler(args: OfflineGRPOConfig, model, callbacks):
        """Adds the ``min_log_prob`` ramp when ``initial_min_log_prob`` schedules one, which seeds the floor on
        ``model``."""
        if args.initial_min_log_prob is not None and args.min_log_prob is not None:
            model.min_log_prob = args.initial_min_log_prob
            if is_global_main_process():
                logger.info(f"Initialized model.min_log_prob = {args.initial_min_log_prob} for scheduling")

            min_log_prob_scheduler = VariableSchedulerCallback(
                attribute_name="min_log_prob", initial_value=args.initial_min_log_prob, final_value=args.min_log_prob
            )

            if callbacks is None:
                callbacks = []
            callbacks.append(min_log_prob_scheduler)
            if is_global_main_process():
                logger.info(f"Added min_log_prob scheduler: {args.initial_min_log_prob} → {args.min_log_prob}")
        elif args.initial_min_log_prob is None and args.min_log_prob is not None:
            if is_global_main_process():
                logger.info(f"Using constant min_log_prob = {args.min_log_prob} (no scheduling)")
        elif is_global_main_process():
            logger.info("No min_log_prob clipping enabled")
        return callbacks

    def _finish_offline_init(self, train_dataset, eval_dataset) -> None:
        """Post-``Trainer`` setup, ending in the run-start reference sweep."""
        self.model.add_model_tags(self._tag_names)
        if self.ref_model is not None:
            place_and_freeze(self.ref_model, self.model)
            if not self._precompute_reference:
                self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)
        self._cache_group_ids(train_dataset, eval_dataset)
        # Expert parallelism takes over checkpointing in _configure_distributed_modes and clears
        # args.gradient_checkpointing, so the checks below read the value the run was configured with.
        self._checkpoints_layers = bool(self.args.gradient_checkpointing)
        self._configure_distributed_modes()
        self._reject_unreproducible_chunked_head()
        self._verify_full_logits_fit(self._loss_logits_width())
        self._configure_row_packing()
        self._saves_matmuls, self._keeps_layers = self._resolve_kept_activations()
        if self.args.checkpoint_attention_only is None:
            # By default the per-step memory forecast decides which layers checkpoint only their attention; the others
            # keep their whole-layer checkpoint, so the default never needs more memory than the device has.
            self.args.checkpoint_attention_only = self._guards_attention_only = (
                self._checkpoints_attention_only_by_default()
            )
        validate_checkpoint_keys(self.args, checkpoints_layers=self._checkpoints_layers, packs_rows=self._packs_rows)
        if self._precompute_reference:
            self.train_dataset = self._precompute_reference_logps(self.train_dataset, "training")
            if self.eval_dataset is not None:
                self.eval_dataset = self._precompute_reference_logps(self.eval_dataset, "evaluation")
            if self.ref_model is not None:
                self.ref_model.to("cpu")
                self.ref_model = None

    def _resolve_kept_activations(self) -> tuple[bool, bool]:
        """(saved matmuls, kept layers). Unset, both follow the run: on checkpointed packed rows Muse Glimmer saves its
        matrix products' outputs and every model that supports kept layers keeps those its memory allows (each measured
        the faster on its model); anywhere else neither. Set, a switch is taken as given."""
        saves, keeps = self.args.checkpoint_saves_matmuls, self.args.kept_layers_per_step
        able = bool(self.args.gradient_checkpointing and self._packs_rows)
        if saves and keeps:
            raise ValueError("kept_layers_per_step and checkpoint_saves_matmuls spend the same memory; choose one.")
        if (saves or keeps) and not able:
            raise ValueError(
                "kept_layers_per_step and checkpoint_saves_matmuls change what checkpointed layers keep on packed rows; this "
                f"run has gradient_checkpointing={self.args.gradient_checkpointing} and packs rows: {self._packs_rows}. "
                "Drop them, or turn gradient_checkpointing on on a run whose rows pack."
            )
        if saves is None and keeps is None:
            # Each family's choice is measured (ModelCapabilities): Muse Glimmer saves its matmuls on a 141 GB H200 and
            # keeps layers on a 180 GB B200; a routed-expert family keeps layers only where it was measured faster.
            config = self.accelerator.unwrap_model(self.model).config
            saves = able and uses_saved_matmuls(config, _device_memory_gib())
            keeps = able and not saves and supports_kept_layers(config)
        return bool(saves), bool(keeps)

    def _checkpoints_attention_only_by_default(self) -> bool:
        """Whether an unset checkpoint_attention_only turns on: for a MoE tower with a llama-4 query scale (Mistral 4)
        whose rows pack under gradient_checkpointing, so its expert exchange and products run once per step. Losses
        and gradients are those of full checkpointing; the MoE activations stay held."""
        config = self.accelerator.unwrap_model(self.model).config
        return bool(
            getattr(self, "_checkpoints_layers", self.args.gradient_checkpointing)
            and not self._saves_matmuls
            and self._packs_rows
            and uses_packing_over_rows_alone(config)
            and has_routed_experts(config)
        )

    def _configure_row_packing(self) -> None:
        """COLLECTIVE when it packs. Flatten the rows of each batch into one forward, training, evaluation and
        reference alike, unless the model, its backend or its head cannot. That replaces the padded forward and, for a
        tower with a llama-4 query scale, the per-row one: a packed row restarts each row's positions as the per-row
        path does. A batch of one row, an image run, whose pixels no flattened row carries, and any other run whose
        rows go alone keep their path."""
        if (
            self._is_vlm
            or self.args.per_device_train_batch_size == 1
            or self.parallelism_config.is_cp_mode
            or self._pp_runner is not None
        ):
            return
        config = self.accelerator.unwrap_model(self.model).config
        if self._trains_rows_densely and not uses_packing_over_rows_alone(config):
            return
        refusal = find_row_packing_refusal(
            self.accelerator.unwrap_model(self.model), resolve_head=self._resolve_output_embedding
        )
        if is_global_main_process():
            logger.info(
                "Offline GRPO packs each batch's rows into one forward without padding."
                if refusal is None
                else f"Offline GRPO forwards padded batches, as this run's rows cannot be packed: {refusal}"
            )
        if refusal is None:
            self._packs_rows = True
            if is_multi_rank_run():
                # Under expert parallelism a step lasts as long as the rank holding the most tokens in the MoE layers,
                # so only the forward moves. Elsewhere whole rows move, and TP peers forward one batch together, so
                # only ranks that all hold their own rows can trade them.
                self._moves_forwards = has_routed_experts(config)
                self._moves_rows = (
                    not self._moves_forwards and self.parallelism_config.data_parallel_size == dist.get_world_size()
                )
            if is_global_main_process() and (self._moves_rows or self._moves_forwards):
                logger.info(
                    "Offline GRPO forwards each step's rows on the rank with room."
                    if self._moves_forwards
                    else "Offline GRPO evens out rows across ranks: a row may train away from the rank that drew it."
                )
            # Prompt sharing here is measured only where packing replaces the per-row forward (Mistral 4).
            self._shares_prompts = (
                uses_packing_over_rows_alone(config)
                and get_tree_attention_path(config) is not TreeAttentionPath.NONE
                and self._install_prompt_sharing(self.accelerator.unwrap_model(self.model))
            )
            self._warm_packed_row_kernels()

    def _install_prompt_sharing(self, model) -> bool:
        """COLLECTIVE. Whether the rows of a group read one copy of their prompt: tree attention installed on the model
        and its kernels warmed, else the reason it cannot, logged."""
        try:
            install_tree_attention(model, "gather")
        except ValueError as exc:
            refusal = str(exc)
        else:
            refusal = None
            warm_tree_attention_kernels(model, dtype=resolve_training_dtype(self.args), full_form="gather")
        if is_global_main_process():
            logger.info(
                "Offline GRPO forwards each group's prompt once."
                if refusal is None
                else f"Offline GRPO forwards each row's prompt: {refusal}"
            )
        return refusal is None

    def _loss_logits_width(self) -> LogitsWidth | None:
        """One logit past the completion is kept for the next-token shift. ``None`` under PP, where the last stage's
        plane is the pipeline's, and with max_completion_length unset."""
        if self._pp_runner is not None or not is_bounded_length(self.max_completion_length):
            return None
        return LogitsWidth(self.max_completion_length + 1, "max_completion_length")

    def _get_num_items_in_batch(self, batch_samples: list, device: torch.device) -> torch.Tensor | None:
        """COLLECTIVE over the ranks the step averages gradients across. Each micro-batch's share of the loss
        denominator: the raw normalizer over every row of the optimizer step, divided by the ranks and micro-batches
        whose losses the step averages, so a row's weight does not depend on how the rows split. ``None`` under PP,
        whose runner divides by :meth:`_pp_step_normalizer`."""
        if self._pp_runner is not None or not batch_samples:
            return None
        step_normalizer = offline_loss_normalizer(
            torch.cat([self._row_loss_token_counts(batch).to(device) for batch in batch_samples]),
            torch.cat([batch["group_size"].to(device) for batch in batch_samples]),
            loss_type=self.loss_type,
            max_completion_length=self.max_completion_length,
        )
        return self._replica_mean_across_ranks(step_normalizer) / len(batch_samples)

    def _row_loss_token_counts(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Each row's supervised-token count, as the loss counts it: from the full-row labels every CP rank holds."""
        if self.parallelism_config.is_cp_mode:
            return loss_token_counts_per_row(batch["labels"]).float()
        return batch["completion_attention_mask"].sum(dim=1, dtype=torch.float32)

    def training_step(self, model, inputs, num_items_in_batch=None):
        """Refuses a micro-batch the train loop hands no step share, which would normalize over its own rows alone."""
        if num_items_in_batch is None and self._pp_runner is None:
            raise RuntimeError(
                "OfflineGRPOTrainer received a training micro-batch without its share of the optimizer step's loss "
                "denominator. Trainer.get_batch_samples computes it through the _get_num_items_in_batch override; "
                "a transformers release that renames or bypasses that hook needs the override moved with it."
            )
        return super().training_step(model, inputs, num_items_in_batch)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("OfflineGRPOTrainer does not support returning outputs")

        with peft_bf16_autocast(self._peft_has_been_casted_to_bf16, self.accelerator.device):
            return self._compute_loss_inner(model, inputs, num_items_in_batch)

    def _compute_loss_inner(self, model, inputs, normalizer=None):
        """``normalizer`` is the train loop's share of the step's denominator; evaluation batches normalize alone."""
        if self.parallelism_config.is_cp_mode:
            return self._compute_cp_loss_inner(model, inputs, normalizer)
        # Without the step's denominator a batch normalizes over its own rows, which must then stay together.
        row_spans = nullcontext()
        if self._moves_rows and normalizer is not None:
            inputs, lengths = moved_rows(inputs)
            # The scorers take the rows' spans from the lengths the move read, not from another read of the mask.
            row_spans = self._scoring_with_row_spans(joined_row_spans(lengths, inputs["prompt_input_ids"].size(1)))
        input_ids, attention_mask, logits_to_keep, vision_inputs = self._joined_rows(inputs)
        completion_mask = inputs["completion_attention_mask"]
        advantages = inputs["advantage"]  # [B], pre-computed at tokenization (no gather needed)
        with row_spans:
            with self._keeping_layers(model, attention_mask, completion_mask):
                logps = self._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep, vision_inputs)

            ref_logps = None
            if self.beta != 0.0:
                if self._precompute_reference:
                    ref_logps = inputs.get(REF_PER_TOKEN_LOGPS_COLUMN)
                    if ref_logps is None:
                        raise RuntimeError("Offline GRPO needs the checkpointed run-start reference on every row")
                else:
                    with torch.no_grad(), self._reference_policy() as reference:
                        ref_logps = self._get_per_token_logps(
                            reference, input_ids, attention_mask, logits_to_keep, vision_inputs
                        )
        per_token_loss, sample_values = self._token_objective(
            logps, advantages, ref_logps, self._live_min_log_prob
        )  # [B, T]

        loss = offline_loss(
            per_token_loss,
            completion_mask,
            inputs["group_size"],
            loss_type=self.loss_type,
            max_completion_length=self.max_completion_length,
            normalizer=normalizer,
        )

        self._record_sign_metrics(sample_values, advantages, completion_mask)
        return loss

    def _compute_cp_loss_inner(self, model, inputs, normalizer=None):
        """Reduce only each logical row's token sums. The scorer shifts the target at every shard boundary; reference
        values are stored at the target-token positions in that same full-row grid."""
        ids, attention_mask, labels = inputs["input_ids"], inputs["attention_mask"], inputs["labels"]
        local_logps, local_labels = self._cp_chunked_logps(model, ids, attention_mask, labels)
        advantages = inputs["advantage"]

        ref_logps = None
        if self.beta != 0.0:
            if REF_PER_TOKEN_LOGPS_COLUMN not in inputs:
                raise RuntimeError(
                    "CP offline GRPO with kl_beta > 0 needs the run-start raw reference log-probs "
                    "on every row; a fresh run must sweep them before training."
                )
            full_reference = inputs[REF_PER_TOKEN_LOGPS_COLUMN]
            if full_reference.shape != labels.shape:
                raise ValueError("CP reference log-probs must align with the full-row target grid")
            start, _ = cp_chunk_bounds(ids.size(1), self.cp_config.cp_rank, self.cp_config.cp_size)
            ref_logps = full_reference[:, start + 1 : start + 1 + local_logps.size(1)]

        per_token_loss, sample_values = self._token_objective(
            local_logps, advantages, ref_logps, self._live_min_log_prob
        )
        supervised = local_labels != LABEL_IGNORE_INDEX
        loss = offline_loss(
            per_token_loss,
            supervised,
            inputs["group_size"],
            loss_type=self.loss_type,
            max_completion_length=self.max_completion_length,
            row_token_counts=loss_token_counts_per_row(labels),
            cp_config=self.cp_config,
            normalizer=normalizer,
        )
        self._record_sign_metrics(sample_values, advantages, supervised)
        return loss

    def _keeping_layers(self, model, attention_mask, completion_mask):
        """COLLECTIVE on a training step with kept_layers_per_step: every rank keeps the count the poorest one can
        afford, since FSDP gathers a layer's weights at other times in a kept layer than in a checkpointed one. The
        backward runs after this returns, outside the forwards it measures."""
        attention_only = self.args.checkpoint_attention_only
        # After the train loop's gradient_checkpointing_enable, which sets every layer's flag again; every rank applies.
        training = model.training and torch.is_grad_enabled()
        if attention_only and training and apply_attention_checkpoints(model) and is_global_main_process():
            logger.info("Offline GRPO checkpoints only the attention of every decoder layer.")
        if not (training and self._packs_rows):
            return nullcontext()
        if self._saves_matmuls:
            # After the train loop's gradient_checkpointing_enable, which installs the functions this wraps.
            if apply_saved_matmuls(model) and is_global_main_process():
                logger.info("Offline GRPO's checkpointed layers keep their matrix products' outputs.")
            return nullcontext()
        guards = self._guards_attention_only and not self._keeps_layers
        if not (self._keeps_layers or guards):
            return nullcontext()
        if self._kept_layers is None:
            reserved_gib = kept_layers_reserved_gib(self.args, model)
            self._kept_layers = KeptLayers(
                model,
                self._kept_layers_memory,
                reserved_bytes=None if reserved_gib is None else int(reserved_gib * 2**30),
                attention_only=attention_only and not guards,
                guards_attention_only=guards,
                held_bytes=self._deferred_gradient_bytes,
            )
        sizes = (int(attention_mask.sum()), int(completion_mask.sum()))
        forecast = self._kept_layers.forecast(sizes)
        count = rank_min([forecast.kept])[0]
        if count != self._kept_count and is_global_main_process():
            logger.info(
                "Offline GRPO keeps the %sactivations of %d of %d decoder layers.",
                "MoE " if guards else "attention " if attention_only else "",
                count,
                len(self._kept_layers.layers),
            )
        if not getattr(self, "_held_logged", False) and is_global_main_process():
            held = self._deferred_gradient_bytes()
            if held:
                self._held_logged = True
                logger.info(
                    "Offline GRPO's kept-layers forecast counts %.2f GiB of held gradients once; forecast peak %.2f GiB.",
                    held / 2**30,
                    forecast.peak / 2**30,
                )
        self._kept_count = count
        return self._kept_layers.keeping(count, sizes)

    def _deferred_gradient_bytes(self) -> int:
        """Gradients the optimizer keeps for expert updates it runs inside the next forward (0 without deferral)."""
        optimizer = getattr(self, "optimizer", None)
        optimizer = getattr(optimizer, "optimizer", optimizer)  # under accelerate's wrapper
        held = getattr(optimizer, "deferred_held_bytes", None)
        return held() if callable(held) else 0  # pyright: ignore[reportReturnType]

    @staticmethod
    def _joined_rows(
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, int, dict[str, torch.Tensor]]:
        """Each left-padded prompt joined to its right-padded completion in one causal row, the width the scorer
        keeps, and an image run's processor tensors (empty on a text run), already as wide as the rows."""
        completion_ids = batch["completion_input_ids"]
        input_ids = torch.cat([batch["prompt_input_ids"], completion_ids], dim=1)
        attention_mask = torch.cat([batch["prompt_attention_mask"], batch["completion_attention_mask"]], dim=1)
        return input_ids, attention_mask, completion_ids.size(1), batch.get(VISION_INPUTS_KEY, {})

    def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep, vision_inputs):
        # A caller's own reference model can run another backend than the policy packing was decided on.
        if self._packs_rows and is_document_isolating_attn_implementation(
            effective_attn_implementation((unwrapped := self.accelerator.unwrap_model(model)).config)
        ):
            scores, targets, widths = self._redirect_hidden_state_forward(
                model, unwrapped, self._packed_scores, unwrapped, input_ids, attention_mask, logits_to_keep
            )
            parts = scores.split(widths)
            if self._scores_full_logits:
                # One row per call: off its fused kernel, TRL's softmax holds a full-vocab temporary per leading index.
                parts = [
                    selective_log_softmax(logits.unsqueeze(0), ids.unsqueeze(0)).squeeze(0)
                    for logits, ids in zip(parts, targets.split(widths), strict=True)
                ]
            return completion_window(parts, logits_to_keep)
        if self._scores_full_logits:
            # +1 because the last logit (next-token pred) is excluded below.
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                logits_to_keep=logits_to_keep + 1,
                **vision_inputs,
            ).logits
            logits = logits[:, :-1, :]  # (B, L-1, V)

            input_ids = input_ids[:, -logits_to_keep:]
            logits = logits[:, -logits_to_keep:]
            selected_logps = selective_log_softmax(logits, input_ids)
        else:
            selected_logps, _ = self._chunked_completion_logps(
                model, input_ids, attention_mask, logits_to_keep, vision_inputs=vision_inputs
            )
        return selected_logps

    def _packed_scores(self, unwrapped_model, input_ids, attention_mask, logits_to_keep):
        """``(scores, targets, widths)`` of the rows' real completion tokens: their logits where the padded forward
        builds logits, so the same softmax scores both layouts, else their log-probs from the chunked sweep."""
        head = self._head_projector(unwrapped_model)
        grouped = self._moves_forwards or self._shares_prompts
        if grouped and self.model.training and self._armed_candidate_ids is None and not self._scores_full_logits:
            spans, completions, widths, targets = self._packed_row_targets(input_ids, attention_mask, logits_to_keep)
            prompts = [hi - lo - completion for (lo, hi), completion in zip(spans, completions, strict=True)]
            groups = (
                group_shared_prompts(input_ids, spans, completions)
                if self._shares_prompts
                else [[row] for row in range(len(spans))]
            )
            tokens = [input_ids[row, lo:hi] for row, (lo, hi) in enumerate(spans)]
            moved = (
                move_row_forwards(
                    input_ids, spans, widths, prompts, targets, groups, self.args.per_device_train_batch_size
                )
                if self._moves_forwards
                else None
            )
            if moved is None:
                return (
                    self._grouped_logps(unwrapped_model, head, tokens, widths, prompts, groups, targets),
                    targets,
                    widths,
                )
            logps = self._grouped_logps(
                unwrapped_model, head, moved.tokens, moved.widths, moved.prompts, moved.groups, moved.targets
            )
            return torch.cat(moved.return_home(logps)), targets, widths
        hidden, targets, widths = self._packed_completion_hidden(
            unwrapped_model, input_ids, attention_mask, logits_to_keep
        )
        inputs = head.head_inputs(hidden)
        if self._scores_full_logits:
            return head.project(*inputs), targets, widths
        return head.logprobs(inputs, targets, self.temperature)[0], targets, widths

    def _grouped_logps(self, unwrapped_model, head, tokens, widths, prompts, groups, targets) -> torch.Tensor:
        """Log-probs of the rows' scored positions, row after row, from one backbone call; each group's prompt is
        forwarded once where the run shares prompts."""
        if self._shares_prompts:
            window = resolve_tree_plan_options(unwrapped_model.config)["sliding_window"]
            shared = build_shared_prompt_rows(tokens, widths, prompts, groups, sliding_window=window)
            with expert_load_token_weights(shared.prompt_weights):
                hidden = self._packed_hidden_state(unwrapped_model, shared.rows)
        else:
            spans = [(0, row.numel()) for row in tokens]
            rows = build_packed_rows(
                pad_sequence(tokens, batch_first=True), spans, widths, packed_row_markers(unwrapped_model.config)
            )
            hidden = self._packed_hidden_state(unwrapped_model, rows)
        return head.logprobs(head.head_inputs(hidden), targets, self.temperature)[0]

    def _warmup_logps(self, model, input_ids, attention_mask, logits_to_keep, compute_entropy: bool) -> torch.Tensor:
        with peft_bf16_autocast(self._peft_has_been_casted_to_bf16, self.accelerator.device):
            return self._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep, {})

    @property
    def _scores_full_logits(self) -> bool:
        """TRL's ``selective_log_softmax`` keeps the logits' compute dtype; the chunked kernel (always on under CP) and
        the pipeline's last-stage loss score in fp32."""
        return not self._use_chunked_grpo_logprobs and self._pp_runner is None

    @property
    def _live_min_log_prob(self) -> float | None:
        """``VariableSchedulerCallback`` writes the scheduled value onto the unwrapped ``self.model``; reading the
        wrapper ``compute_loss`` receives would pin step 0's value for the whole run."""
        return getattr(self.model, "min_log_prob", self.min_log_prob)

    def _token_objective(self, logps, advantages, ref_logps, min_log_prob):
        return offline_token_objective(
            clamp_negative_advantage_logps(logps, advantages, min_log_prob),
            logps,
            advantages,
            policy_gradient_formulation=self.args.policy_gradient_formulation,
            beta=self.beta,
            ref_logps=None
            if ref_logps is None
            else clamp_negative_advantage_logps(ref_logps, advantages, min_log_prob),
            ref_logps_unclamped=ref_logps,
        )

    def _record_sign_metrics(
        self,
        sample_values: dict[str, torch.Tensor],
        advantages: torch.Tensor,
        mask: torch.Tensor,
        rows: torch.Tensor | None = None,
    ) -> None:
        """Split by advantage sign, on device since a per-microbatch ``.item()`` would be dozens of host syncs a step.
        ``rows`` selects a row-padded pipeline batch's real rows; inert rows would count as zero-valued positive
        samples."""
        # Count and every diagnostic travel in one CP sum, since each shard owns tokens of the same logical rows.
        keys = tuple(sample_values)
        totals = torch.stack(
            [mask.sum(dim=1, dtype=torch.float32)]
            + [(sample_values[key].detach() * mask).sum(dim=1, dtype=torch.float32) for key in keys]
        )
        totals = cp_sum_rows(totals, self.cp_config if self.parallelism_config.is_cp_mode else None)
        counts = totals[0].clamp(min=1)
        metrics = self._sign_metrics["train" if self.model.training else "eval"]
        positive = advantages.detach() >= 0
        real = torch.ones_like(positive) if rows is None else rows
        signs = {"positive": real & positive, "negative": real & ~positive}
        for index, key in enumerate(keys, start=1):
            for sign in self._SIGN_METRIC_KEYS[key]:
                metrics.moments(f"{sign}/{key}", totals[index] / counts, signs[sign])

    def _score_reference_batch(self, batch) -> list[torch.Tensor]:
        if self.parallelism_config.is_cp_mode:
            return self._cp_score_reference_batch(batch)
        if self._pp_runner is not None:
            return self._pp_score_reference_batch(batch)
        logps = self._get_per_token_logps(
            self.ref_model if self.ref_model is not None else self.model, *self._joined_rows(batch)
        )
        return [
            values[valid.bool()].float().cpu()
            for values, valid in zip(logps, batch["completion_attention_mask"], strict=True)
        ]

    def _cp_score_reference_batch(self, batch) -> list[torch.Tensor]:
        local_logps, _ = self._cp_chunked_logps(
            self.model, batch["input_ids"], batch["attention_mask"], batch["labels"]
        )
        start, end = cp_chunk_bounds(batch["input_ids"].size(1), self.cp_config.cp_rank, self.cp_config.cp_size)
        local_logps = F.pad(local_logps.float(), (0, end - start - local_logps.size(1)))
        full_logps = all_gather_cat(local_logps, 1, self.cp_config.process_group, self.cp_config.cp_size)
        # Every rank holds the full labels; the shards' shifted targets tile this grid.
        full_valid = F.pad(batch["labels"][:, 1:] != LABEL_IGNORE_INDEX, (0, 1))
        return [logps[valid].cpu() for logps, valid in zip(full_logps, full_valid, strict=True)]

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys: list[str] | None = None):
        if self._pp_runner is not None:
            # compute_loss and its sign metrics need the full model, so the mixin drives the schedule.
            return self._pp_prediction_step(inputs, prediction_loss_only)
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs)
            loss = loss.mean().detach()
        return loss, None, None

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        # model.training, since HF sets should_evaluate alongside should_log and clears it only after evaluate(): a
        # step that logs and evals would read "eval", drop the train sign metrics and prefix eval_* onto a train line.
        mode = "train" if self.model.training else "eval"
        # COLLECTIVE when anything was recorded. Under PP only the last stage's ranks record anything, as DP
        # replicas of the whole sample set, so they fold over the stage group (a world flush would block the other
        # stages in a collective they never enter) and the chain gets the scalars from the broadcast below.
        sign_metrics = self._sign_metrics[mode]
        metrics = sign_metrics.flush(group=self._pp_stage_group) if sign_metrics else {}

        current_min_log_prob = self._live_min_log_prob
        if current_min_log_prob is not None:
            metrics["min_log_prob_restriction"] = current_min_log_prob

        if self._pp_runner is not None:
            metrics = self._pp_broadcast_log_metrics(metrics)

        if mode == "eval":
            metrics = {f"eval_{key}": val for key, val in metrics.items()}

        logs = {**logs, **metrics}
        super().log(logs, start_time)


def kept_layers_reserved_gib(args, model) -> float | None:
    """The configured reserve, or the family's (ModelCapabilities); None keeps 10% of the card."""
    configured = getattr(args, "kept_layers_reserved_gib", None)
    if configured is not None:
        return configured
    config = getattr(model, "config", None)
    return None if config is None else get_kept_layers_reserved_gib(config)


def validate_checkpoint_keys(args, *, checkpoints_layers: bool, packs_rows: bool) -> None:
    """The checkpoint keys' combinations offline GRPO accepts. ``checkpoints_layers`` is gradient_checkpointing as
    configured, before expert parallelism clears it. Module level, so a pack script can check an arm's config on CPU."""
    reserved_gib = getattr(args, "kept_layers_reserved_gib", None)
    if reserved_gib is not None and reserved_gib < 0:
        raise ValueError(f"kept_layers_reserved_gib is a size in GiB, not {reserved_gib}.")
    if args.kept_layers_per_step and args.checkpoint_saves_matmuls:
        raise ValueError("kept_layers_per_step and checkpoint_saves_matmuls spend the same memory; choose one.")
    if args.checkpoint_attention_only and (args.checkpoint_saves_matmuls or not checkpoints_layers):
        raise ValueError(
            "checkpoint_attention_only replaces every layer's whole-layer checkpoint with one around its attention: "
            "it needs gradient_checkpointing and excludes checkpoint_saves_matmuls."
        )
    if (args.kept_layers_per_step or args.checkpoint_saves_matmuls) and not (checkpoints_layers and packs_rows):
        raise ValueError(
            "kept_layers_per_step and checkpoint_saves_matmuls change what checkpointed layers keep on packed rows; this "
            f"run has gradient_checkpointing={checkpoints_layers} and packs rows: {packs_rows}. "
            "Drop them, or turn gradient_checkpointing on on a run whose rows pack."
        )
