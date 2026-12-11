"""KTO's policy and reference forwards over rows without padding, in training each on the rank with room. TRL's loss gets
rows cut to their answers, and the model it calls runs the flattened row in their place. The step's layout is read off one
host copy of its masks, and its loss is TRL's op for op with the metrics held on the device until they are logged."""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from typing import NamedTuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from accelerate.utils import is_peft_model
from transformers.utils import is_flash_attn_2_available
from trl.models.utils import disable_gradient_checkpointing
from trl.trainer.kto_trainer import DataCollatorForUnpairedPreference
from trl.trainer.utils import use_adapter

from halo.data.completion_spans import completion_labels
from halo.distributed.fsdp import fsdp2_param_groups
from halo.distributed.kept_gathers import (
    gathered_addresses,
    gathered_trainable_parameters,
    keep_gathered,
    reductions_held,
    regather_in_place,
)
from halo.env import env_flag
from halo.hardware import supports_flash_attention
from halo.model_loading.dtype import resolve_training_dtype
from halo.model_loading.model_preparation import apply_family_patches
from halo.model_loading.parallel.whole_model import warm_tree_attention_kernels
from halo.models.attention.layout import has_gated_delta_net_layers
from halo.models.attention.selection import (
    effective_attn_implementation,
    has_attention_logit_softcap,
    has_head_dim_beyond_flash,
    is_flash_attn_implementation,
)
from halo.models.attention.tree import install_tree_attention, resolve_tree_plan_options
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.gradient_checkpointing_plan import plan_layers
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.kept_layers import CUDA_MEMORY, DeviceMemory, KeptLayers
from halo.models.segment_markers import SegmentMarkers, segment_marker_kwargs, send_marker_kwargs
from halo.runtime.collectives import all_gather_cat
from halo.runtime.ranks import is_global_main_process, is_multi_rank_run
from halo.trainers.preference.flat_logits import scoring_flat_logits, stand_in
from halo.trainers.preference.kto_prompt_fork import (
    PROMPT_FORK_ENV,
    PromptForkMode,
    RowSet,
    build_forked_reference_row,
    build_kl_resume_row,
    build_prompt_states,
    resolve_kl_prompts,
    resolve_prompt_fork_mode,
)
from halo.trainers.preference.moved_pairs import plan_pairs
from halo.trainers.preference.pair_rows import (
    FlatRow,
    flat_row_markers,
    flatten_pairs,
    log_flattening,
    mask_layout,
    takes_logits_to_keep,
)
from halo.trainers.preference.policy_graphs import (
    POLICY_GRAPHS_ENV,
    CapturedTrainingForwards,
    GradientBuffers,
    PolicyGraphMode,
    install_policy_graphs,
    policy_graph_refusal,
    resolve_policy_graph_mode,
)
from halo.trainers.preference.preference_rules import find_flattening_refusal
from halo.trainers.preference.reference_graphs import (
    REFERENCE_GRAPHS_ENV,
    CapturedForwards,
    ReferenceGraphMode,
    RowBucket,
    pad_flat_row,
    resolve_bucket_granularity,
    resolve_graphed_tokens,
    resolve_reference_graph_mode,
    resolve_row_bucket,
    resolve_tail_reserve,
)
from halo.trainers.preference.trl_preference import (
    fp32_logprobs_and_entropy,
    fp32_selective_logprobs,
    fp32_trl_logprobs,
)

logger = logging.getLogger(__name__)

# TRL's batch holds two sets of rows: the answers, and under the `kto` loss each prompt with another row's answer.
_ANSWERS, _KL = "", "KL_"
# A dense kernel's mask is the square of the joined row: 1 GiB of booleans at this length.
_MAX_DENSE_ROW = 2**15
# Kill switch: off, TRL's log-probs run over a padded [rows, width, vocabulary] plane of the flattened logits.
FLAT_LOGPROBS_ENV = "HALO_KTO_FLAT_LOGPROBS"
# Kill switch: off, the layout is read off the device masks and TRL's own loss reads each metric as it goes.
HOST_LAYOUT_ENV = "HALO_KTO_HOST_LAYOUT"
# The batch columns the step's layout and row sets are read off, besides the masks of each set of rows.
_LABEL = "label"
# The host copy's per-pair verdict that answer row j and KL row j hold the same prompt, read under the prompt fork.
_SAME_PROMPT = "KL_same_prompt"
# TRL's batch columns its KTO loss does not hand the model (``_non_model_keys`` in its ``_compute_loss``).
_NON_MODEL_KEYS = frozenset(
    {
        "completion_mask",
        "KL_input_ids",
        "KL_attention_mask",
        "KL_completion_mask",
        "KL_token_type_ids",
        "KL_mm_token_type_ids",
        "label",
        "ref_logps",
        "ref_KL_logps",
    }
)


class _CutRows(NamedTuple):
    """One set of rows: what TRL reads (``input_ids``, ``completion_mask``), and the flattened row its model runs."""

    input_ids: torch.Tensor
    completion_mask: torch.Tensor
    row: FlatRow
    place: tuple[torch.Tensor, torch.Tensor]
    last_column: int
    masks_completion_mask: torch.Tensor  # ``completion_mask`` where the masks were read (the host, with a host copy)
    host_cu_seq_lens: torch.Tensor | None  # the row's varlen set on the host, when the layout was read there
    host_rows: RowSet | None  # the rows as the prompt fork reads them, when the layout was read on the host


class _ForkStep:
    """A step's prompt fork: its rows, the policy's recorded prompt states, and the reference's KL logits from the
    joined forward until the loss reads them."""

    def __init__(self, answers: _CutRows, kl: _CutRows, prompts: list[int]):
        self.answers, self.kl, self.prompts = answers, kl, prompts
        self.rows = (answers.host_rows, kl.host_rows)
        self.states = None
        self.reference_joined = False
        self.joined_answers = 0
        self.reference_kl_logits: torch.Tensor | None = None


class FlatKTOMixin:
    """Ahead of ``TRLPreferenceMixin``, whose fp32 log-probs then score the cut rows."""

    _flattens_rows = False
    _moves_rows = False
    # kept_layers_per_step: built at the first training step, when the model holds its sharded weights.
    _kept_layers: KeptLayers | None = None
    _kept_layers_memory: DeviceMemory = CUDA_MEMORY
    _kept_count: int | None = None
    # Under ``captured``, whether every bucket's trained pair was captured before the timed steps.
    _trained_pairs_warmed = False
    _logged_flat_scores = False
    # Per step of the deferred loss, its mode and its metric tensors, until ``log`` reads them.
    _pending_metrics: list[tuple[str, dict[str, torch.Tensor]]] | None = None
    _reference_graph_mode: ReferenceGraphMode = "off"
    # The reference decoder's forward under ``captured``, installed at the first training step.
    _reference_forwards: CapturedForwards | None = None
    _policy_graph_mode: PolicyGraphMode = "off"
    # The policy decoder's forward under ``captured``, and the policy's kept gradients, built at the first training step.
    _policy_forwards: CapturedTrainingForwards | None = None
    _gradient_buffers: GradientBuffers | None = None
    # The policy's FSDP2 groups, kept gathered under ``captured`` on several ranks, and where their weights sit.
    _kept_groups: list | None = None
    _kept_addresses: tuple[int, ...] | None = None
    _reference_graphs_explicit = False
    _prompt_fork: PromptForkMode = "off"
    # Under the prompt fork, the step's rows and states while its loss runs.
    _fork_step: _ForkStep | None = None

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
        self._configure_reference_graphs(refusal)
        self._configure_policy_graphs(refusal)
        self._configure_prompt_fork(refusal)
        super()._configure_distributed_modes()

    def _configure_reference_graphs(self, refusal: str | None) -> None:
        mode, explicit = resolve_reference_graph_mode()
        self._reference_graphs_explicit = explicit
        if mode == "off":
            return
        why = None
        if refusal is not None:
            why = f"the rows stay padded ({refusal})"
        elif self.ref_model is None:
            why = "no reference model of its own runs a forward (stored references, or the adapter-free policy)"
        elif not env_flag(HOST_LAYOUT_ENV, default=True):
            why = f"{HOST_LAYOUT_ENV}=0 leaves the row's layout on the device, where padding it would read the device"
        elif not self._segment_markers.cu_seq_lens:
            why = "the model takes no varlen set, so a tail of padding would not be a document of its own"
        elif mode == "captured" and not torch.cuda.is_available():
            why = "CUDA graphs need a GPU"
        if why is not None and not explicit:
            return
        if why is not None:
            raise ValueError(f"{REFERENCE_GRAPHS_ENV}={mode} pads KTO's reference rows, but {why}. Unset it.")
        self._reference_graph_mode = mode
        if is_global_main_process():
            logger.info(
                "KTO pads its reference rows to %d-token buckets%s.",
                resolve_bucket_granularity(),
                " and replays them from CUDA graphs" if mode == "captured" else "",
            )

    def _configure_policy_graphs(self, refusal: str | None) -> None:
        mode = resolve_policy_graph_mode()
        if mode == "off":
            return
        why = refusal and f"the rows stay padded ({refusal})"
        if why is None and not env_flag(HOST_LAYOUT_ENV, default=True):
            why = f"{HOST_LAYOUT_ENV}=0 leaves the row's layout on the device, where padding it would read the device"
        if why is None and not self._segment_markers.cu_seq_lens:
            why = "the model takes no varlen set, so a tail of padding would not be a document of its own"
        if why is None and mode == "captured":
            if not torch.cuda.is_available():
                why = "CUDA graphs need a GPU"
            else:
                why = policy_graph_refusal(
                    self.model,
                    self.parallelism_config,
                    self.args,
                    multi_rank=is_multi_rank_run(),
                    has_reference=self.ref_model is not None,
                )
        if why is not None:
            raise ValueError(f"{POLICY_GRAPHS_ENV}={mode} pads KTO's policy rows, but {why}. Unset it.")
        self._policy_graph_mode = mode
        if is_global_main_process():
            logger.info(
                "KTO pads its policy rows to %d-token buckets and keeps its gradients in fixed buffers%s.",
                resolve_bucket_granularity(),
                " and replays the policy's passes from CUDA graphs" if mode == "captured" else "",
            )

    def _configure_prompt_fork(self, refusal: str | None) -> None:
        """COLLECTIVE when on (the tree kernels' warm-up)."""
        mode = resolve_prompt_fork_mode()
        if mode == "off":
            return
        why = refusal and f"the rows stay padded ({refusal})"
        if why is None and not env_flag(HOST_LAYOUT_ENV, default=True):
            why = f"{HOST_LAYOUT_ENV}=0 leaves the rows' layout on the device, and the fork plans them on the host"
        if why is None and (self.ref_model is None or self.precompute_ref_logps):
            why = "no reference model of its own runs a forward"
        if why is None and not getattr(self, "calculate_KL", False):
            why = f"the {self.loss_type} loss has no KL rows"
        if why is None and mode == "both" and self._policy_graph_mode == "captured":
            why = (
                f"{POLICY_GRAPHS_ENV}=captured replays the policy's answer forward from a CUDA graph, where no wrapper "
                f"records its prompt states; set {POLICY_GRAPHS_ENV}=padded or {PROMPT_FORK_ENV}=reference"
            )
        if why is None and self._reference_graphs_explicit and self._reference_graph_mode != "off":
            why = f"{REFERENCE_GRAPHS_ENV}={self._reference_graph_mode} pads the reference rows the fork joins into a tree"
        if why is None:
            try:
                for model in self._scored_models():
                    install_tree_attention(base_transformers_model(model), "gather")
            except ValueError as exc:
                why = str(exc)
        if why is not None:
            raise ValueError(f"{PROMPT_FORK_ENV}={mode} forks KTO's prompts, but {why}. Unset it.")
        self._reference_graph_mode = "off"
        warm_tree_attention_kernels(self.ref_model, dtype=resolve_training_dtype(self.args), full_form="gather")
        layers = decoder_layers(backbone_with_layers(base_transformers_model(self.model)))
        self._fork_layer_counts = (
            sum(hasattr(layer, "self_attn") for layer in layers),
            sum(hasattr(layer, "linear_attn") for layer in layers),
        )
        self._prompt_fork = mode
        if is_global_main_process():
            logger.info(
                "KTO forks each prompt: the reference runs answer row j and KL row j from one copy of it%s.",
                ", and the policy's KL rows resume from the prompt states its answer forward records"
                if mode == "both"
                else "",
            )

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
        with self._flat_forwards(inputs, self._host_masks(inputs)) as answers:
            return super().compute_ref_log_probs(model, answers)

    def _compute_loss(self, model, inputs, return_outputs):
        # A caller that asks for the outputs reads them beside the padded input_ids.
        if not self._flattens_rows or return_outputs:
            return super()._compute_loss(model, inputs, return_outputs)
        if self._moves_rows and self.model.training:
            inputs = move_kto_rows(inputs, self._train_batch_size, joined=self._prompt_fork != "off")
        host = self._host_masks(inputs)
        if self._reference_graph_mode == "captured" and self._reference_forwards is None:
            self.warm_reference_graphs(len(inputs[_LABEL]))
        if self._policy_graph_mode != "off" and model.training and torch.is_grad_enabled():
            if self._policy_graph_mode == "captured" and self._kept_groups is None and fsdp2_param_groups(self.model):
                self._keep_policy_gathered()
            attached = self._attach_gradient_buffers()
            if self._policy_graph_mode == "captured" and self._policy_forwards is None:
                self.warm_policy_graphs(len(inputs[_LABEL]))
            if self._policy_forwards is not None:
                self._policy_forwards.ready = attached and self._kept_weights_in_place()
                gate_measured = self._kept_layers is not None and self._kept_layers.has_measured_step
                if (
                    self._policy_forwards.ready
                    and not self._trained_pairs_warmed
                    and (gate_measured or not self.kept_layers_per_step)
                    and self.state.global_step >= 1
                ):
                    self.warm_trained_policy_pairs(len(inputs[_LABEL]))
            if self._policy_forwards is not None and is_global_main_process():
                forwards = self._policy_forwards
                logger.info(
                    "KTO policy graphs so far: %d trained replays, %d eager trained passes, %d trained pairs.",
                    forwards.replays,
                    forwards.eager_calls,
                    forwards.trained_graph_count,
                )
        with self._keeping_layers(model, host or inputs), self._flat_forwards(inputs, host) as answers:
            if host is None:
                return super()._compute_loss(model, answers, return_outputs)
            return self._deferred_metrics_loss(model, answers, host)

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        self._record_pending_metrics()
        super().log(logs, start_time)

    def _deferred_metrics_loss(self, model, batch: dict[str, torch.Tensor], host: dict[str, torch.Tensor]):
        """TRL's KTO loss (its ``_compute_loss`` without the chunked path, which Halo turns off), op for op, so the loss
        and its gradients are TRL's bit for bit. The chosen and rejected rows and the answer positions of each come from
        the host copy of the batch; the metrics stay on the device until :meth:`log` reads them."""
        mode = "train" if self.model.training else "eval"
        device, gather = self.accelerator.device, self.accelerator.gather_for_metrics
        labels = batch[_LABEL]
        num_chosen = labels.sum().to(device)
        num_rejected = (len(labels) - num_chosen).to(device)
        fork = self._fork_step
        with fp32_trl_logprobs(self._compute_kl_logps):
            model_kwargs = {name: value for name, value in batch.items() if name not in _NON_MODEL_KEYS}
            model_kwargs["use_cache"] = False
            if fork is not None and self._prompt_fork == "both":
                # The KL rows resume from the prompt states the answer forward records; neither takes the other's input.
                outputs = model(**model_kwargs)
                KL_logps = self._compute_kl_logps(model, batch)
            else:
                KL_logps = self._compute_kl_logps(model, batch)
                outputs = model(**model_kwargs)
            shift_logits = outputs.logits[:, :-1, :]
            per_token_logps, per_token_entropies = fp32_logprobs_and_entropy(
                shift_logits,
                batch["input_ids"][:, 1:],
                entropy_requires_grad=False,
                row_mask=batch["completion_mask"][:, 1:],
            )
            completion_logps = per_token_logps.sum(-1)
            chosen_rows = host[_LABEL].bool()
            chosen_idx, rejected_idx = (
                rows.nonzero().view(-1).to(per_token_logps.device, non_blocking=True)
                for rows in (chosen_rows, ~chosen_rows)
            )
            chosen_logps = completion_logps.index_select(0, chosen_idx)
            rejected_logps = completion_logps.index_select(0, rejected_idx)
            if self.precompute_ref_logps:
                ref_chosen_logps = batch["ref_logps"].index_select(0, chosen_idx)
                ref_rejected_logps = batch["ref_logps"].index_select(0, rejected_idx)
                ref_KL_logps = batch["ref_KL_logps"] if self.calculate_KL else None
            else:
                with (
                    torch.no_grad(),
                    disable_gradient_checkpointing(self.model, self.args.gradient_checkpointing_kwargs),
                ):
                    if is_peft_model(self.model) and self.ref_model is None:
                        unwrapped = self.accelerator.unwrap_model(self.model)
                        adapter = "ref" if "ref" in unwrapped.peft_config else None
                        with use_adapter(unwrapped, adapter_name=adapter):
                            ref_KL_logps = self._compute_kl_logps(self.model, batch)
                            ref_outputs = self.model(**model_kwargs)
                    elif fork is not None:
                        fork.reference_joined = True
                        ref_outputs = self.ref_model(**model_kwargs)
                        # TRL's _compute_kl_logps on the KL rows' logits of the joined forward.
                        ref_KL_logps = fp32_selective_logprobs(
                            fork.reference_kl_logits[:, :-1, :],
                            batch[f"{_KL}input_ids"][:, 1:],
                            row_mask=batch[f"{_KL}completion_mask"][:, 1:],
                        ).sum(-1)
                    else:
                        ref_KL_logps = self._compute_kl_logps(self.ref_model, batch)
                        ref_outputs = self.ref_model(**model_kwargs)
                ref_per_token_logps = fp32_selective_logprobs(
                    ref_outputs.logits[:, :-1, :], batch["input_ids"][:, 1:], row_mask=batch["completion_mask"][:, 1:]
                )
                ref_completion_logps = ref_per_token_logps.sum(-1)
                ref_chosen_logps = ref_completion_logps.index_select(0, chosen_idx)
                ref_rejected_logps = ref_completion_logps.index_select(0, rejected_idx)

        if self.calculate_KL:
            kl = gather((KL_logps - ref_KL_logps).mean().detach()).mean().clamp(min=0)
        else:
            kl = torch.zeros(1, device=chosen_logps.device)
        chosen_losses = chosen_rewards = rejected_losses = rejected_rewards = torch.zeros(0, device=device)
        if chosen_logps.shape[0] != 0 or ref_chosen_logps.shape[0] != 0:
            chosen_logratios = chosen_logps - ref_chosen_logps
            if self.loss_type == "kto":
                chosen_losses = 1 - F.sigmoid(self.beta * (chosen_logratios - kl))
            elif self.loss_type == "apo_zero_unpaired":
                chosen_losses = 1 - F.sigmoid(self.beta * chosen_logratios)
            chosen_rewards = self.beta * chosen_logratios.detach()
        if rejected_logps.shape[0] != 0 or ref_rejected_logps.shape[0] != 0:
            rejected_logratios = rejected_logps - ref_rejected_logps
            if self.loss_type == "kto":
                rejected_losses = 1 - F.sigmoid(self.beta * (kl - rejected_logratios))
            elif self.loss_type == "apo_zero_unpaired":
                rejected_losses = F.sigmoid(self.beta * rejected_logratios)
            rejected_rewards = self.beta * rejected_logratios.detach()
        losses = torch.cat((self.desirable_weight * chosen_losses, self.undesirable_weight * rejected_losses), 0)

        mask = batch["completion_mask"][:, 1:]
        entropy_tokens = gather(mask.sum()).sum()
        step = {
            "kl": kl,
            "entropy": gather((per_token_entropies * mask).sum()).sum() / entropy_tokens,
            "entropy_tokens": entropy_tokens,
        }
        if mode == "train":
            step["num_tokens"] = gather(batch["attention_mask"].sum()).sum()
        # TRL reads each set's mean logit at its answer positions; the positions come from the host mask.
        host_mask = host["completion_mask"][:, 1:]
        for name, rows, idx in (("chosen", chosen_rows, chosen_idx), ("rejected", ~chosen_rows, rejected_idx)):
            answer_positions = host_mask[rows].flatten().nonzero().view(-1).to(device, non_blocking=True)
            set_logits = shift_logits.detach().index_select(0, idx).flatten(0, 1).index_select(0, answer_positions)
            step[f"{name}_logits"] = gather(set_logits.mean(-1).sum()).sum()
            step[f"{name}_tokens"] = gather(mask.index_select(0, idx).sum()).sum()
        step["num_chosen"], step["num_rejected"] = gather(num_chosen).sum(), gather(num_rejected).sum()
        for name, rewards, logps in (
            ("chosen", chosen_rewards, chosen_logps),
            ("rejected", rejected_rewards, rejected_logps),
        ):
            step[f"{name}_rewards"] = gather(rewards.nansum()).nansum()
            step[f"{name}_logps"] = gather(logps.detach().nansum()).nansum()
        self._pending_metrics = [*(self._pending_metrics or []), (mode, step)]
        return losses.nanmean()

    def _record_pending_metrics(self) -> None:
        """The deferred steps' metrics into ``_metrics`` in one host read, by TRL's own host arithmetic."""
        pending, self._pending_metrics = self._pending_metrics or [], None
        if not pending:
            return
        values = iter(
            torch.stack([value.reshape(()).double() for _, step in pending for value in step.values()]).tolist()
        )
        for mode, step in pending:
            read = {name: next(values) for name in step}
            metrics = self._metrics[mode]
            metrics["kl"].append(read["kl"])
            metrics["entropy"].append(read["entropy"] if read["entropy_tokens"] > 0 else 0.0)
            if "num_tokens" in read:
                self._total_train_tokens += int(read["num_tokens"]) // self._tp_size
            metrics["num_tokens"] = [self._total_train_tokens]
            for name in ("chosen", "rejected"):
                if read[f"{name}_tokens"] > 0:
                    metrics[f"logits/{name}"].append(read[f"{name}_logits"] / int(read[f"{name}_tokens"]))
            for name in ("chosen", "rejected"):
                if read[f"num_{name}"] > 0:
                    count = int(read[f"num_{name}"])
                    metrics[f"rewards/{name}"].append(read[f"{name}_rewards"] / count)
                    metrics[f"logps/{name}"].append(read[f"{name}_logps"] / count)
            if read["num_chosen"] > 0 and read["num_rejected"] > 0:
                metrics["rewards/margins"].append(metrics["rewards/chosen"][-1] - metrics["rewards/rejected"][-1])

    def warm_reference_graphs(self, rows: int) -> None:
        """Capture the reference decoder at every bucket of ``rows`` documents up to the graphed tokens, on synthetic
        rows, before the first step runs any. A step's rows then select a graph and capture nothing; rows of another
        bucket run eagerly."""
        module = base_transformers_model(self.ref_model).get_decoder()
        forwards = CapturedForwards(module.forward)
        module.forward = forwards
        self._reference_forwards = forwards
        granularity, device = resolve_bucket_granularity(), self.accelerator.device
        largest = resolve_row_bucket(resolve_graphed_tokens(), rows, granularity).tokens
        markers = dataclasses.replace(
            self._segment_markers, chunk_indices=has_gated_delta_net_layers(self.model.config)
        )
        forwards.capturing = True
        try:
            with torch.no_grad():
                for tokens in range(granularity, largest + 1, granularity):
                    real = tokens - resolve_tail_reserve(rows)
                    if real < rows:
                        continue
                    bucket = resolve_row_bucket(real, rows, granularity)
                    lengths = [real - rows + 1] + [1] * (rows - 1)
                    position_ids = torch.cat([torch.arange(length) for length in lengths]).unsqueeze(0)
                    host_markers = segment_marker_kwargs(position_ids, markers)
                    row = send_marker_kwargs(host_markers, device) | {
                        "input_ids": torch.zeros(1, real, dtype=torch.long, device=device),
                        "position_ids": position_ids.to(device),
                        "logits_to_keep": torch.zeros(1, dtype=torch.long, device=device),
                    }
                    padded = pad_flat_row(row, host_markers["cu_seq_lens_q"], bucket)
                    self.ref_model(**padded, use_cache=False)
        finally:
            forwards.capturing = False
        if is_global_main_process():
            logger.info("KTO captured %d reference graphs of %d rows.", forwards.graph_count, rows)

    def _keep_policy_gathered(self) -> None:
        """COLLECTIVE (from the first optimizer step on): FSDP2 keeps the policy's weights gathered, and each optimizer
        step gathers the new shards into the same storage, so the captured graphs read the current weights."""
        self._kept_groups = keep_gathered(self.model)
        groups = self._kept_groups
        self.optimizer.register_step_post_hook(lambda *_: regather_in_place(groups))
        if is_global_main_process():
            logger.info("KTO keeps the policy's %d FSDP2 groups gathered at fixed addresses.", len(groups))

    def _kept_weights_in_place(self) -> bool:
        """Whether the gathered weights sit where the trained graphs were captured; drops the graphs when they moved."""
        if self._kept_groups is None:
            return True
        addresses = gathered_addresses(self._kept_groups)
        if addresses is None:
            return False
        if self._kept_addresses is not None and addresses != self._kept_addresses:
            self._policy_forwards.drop_graphs()
        self._kept_addresses = addresses
        return True

    def _attach_gradient_buffers(self) -> bool:
        """Attach the kept gradient buffers; ``False`` while FSDP2 has not gathered the policy yet (its first step)."""
        if self._kept_groups is not None:
            # Every gathered weight that trains, the root's too: the decoder's final norm sits in the root's group.
            trained = gathered_trainable_parameters(self._kept_groups)
            if trained is None:
                return False
            if self._gradient_buffers is not None and any(
                kept is not now for kept, now in zip(self._gradient_buffers.parameters, trained, strict=True)
            ):
                self._gradient_buffers = None
        else:
            # The decoder's only: a vision tower a text step never reaches keeps no gradient, as eagerly.
            decoder = base_transformers_model(self.model).get_decoder()
            trained = [parameter for parameter in decoder.parameters() if parameter.requires_grad]
        if self._gradient_buffers is None:
            self._gradient_buffers = GradientBuffers(trained)
        self._gradient_buffers.attach()
        return True

    def warm_policy_graphs(self, rows: int) -> None:
        """Capture the policy decoder's no-grad forward at every bucket of ``rows`` documents up to the graphed tokens, on
        synthetic rows."""
        module = base_transformers_model(self.model).get_decoder()
        layers = plan_layers(self.model)
        forwards = install_policy_graphs(module, layers)
        self._policy_forwards = forwards
        if self._kept_groups is not None:
            groups = self._kept_groups
            forwards.capture_context = lambda: reductions_held(groups)
        forwards.no_grad.capturing = True
        try:
            for _, padded in self._synthetic_bucket_rows(rows):
                with torch.no_grad():
                    self.model(**padded, use_cache=False)
        finally:
            forwards.no_grad.capturing = False
        forwards.clear_pending()
        # Trained pairs are captured by warm_trained_policy_pairs once the memory gate has measured a step; a bucket it
        # missed (one past the graphed tokens' table, or a failed capture) captures in the step that first needs it.
        forwards.lazy = True
        forwards.replays = forwards.eager_calls = 0
        if is_global_main_process():
            logger.info(
                "KTO captured %d policy graphs of %d rows, %d of them trained pairs.",
                forwards.graph_count,
                rows,
                forwards.trained_graph_count,
            )

    def warm_trained_policy_pairs(self, rows: int) -> None:
        """COLLECTIVE with kept_layers_per_step. Capture the policy's trained forward and backward at every bucket of
        ``rows`` documents, largest first, each keeping the layers the memory gate affords at that bucket's tokens, so no
        timed step captures. Runs once the gate has measured a step and the optimizer holds its state."""
        forwards, device = self._policy_forwards, self.accelerator.device
        for bucket, padded in sorted(self._synthetic_bucket_rows(rows), key=lambda item: -item[0].tokens):
            keeping = nullcontext()
            if self._kept_layers is not None:
                sizes = (bucket.tokens,) * 4
                count = self._kept_layers.agree(self._kept_layers.forecast(sizes).kept, device)
                keeping = self._kept_layers.keeping(count, sizes)
            with keeping:
                self.model(**padded, use_cache=False)
            forwards.clear_pending()
        forwards.replays = forwards.eager_calls = 0
        self._trained_pairs_warmed = True
        if is_global_main_process():
            logger.info(
                "KTO captured %d trained policy pairs of %d rows before timing.", forwards.trained_graph_count, rows
            )

    def _synthetic_bucket_rows(self, rows: int) -> list[tuple[RowBucket, dict]]:
        """One synthetic flattened row of ``rows`` documents per bucket up to the graphed tokens, padded to its bucket."""
        granularity, device = resolve_bucket_granularity(), self.accelerator.device
        largest = resolve_row_bucket(resolve_graphed_tokens(), rows, granularity).tokens
        markers = dataclasses.replace(
            self._segment_markers, chunk_indices=has_gated_delta_net_layers(self.model.config)
        )
        built = []
        for tokens in range(granularity, largest + 1, granularity):
            real = tokens - resolve_tail_reserve(rows)
            if real < rows:
                continue
            bucket = resolve_row_bucket(real, rows, granularity)
            lengths = [real - rows + 1] + [1] * (rows - 1)
            position_ids = torch.cat([torch.arange(length) for length in lengths]).unsqueeze(0)
            host_markers = segment_marker_kwargs(position_ids, markers)
            row = send_marker_kwargs(host_markers, device) | {
                "input_ids": torch.zeros(1, real, dtype=torch.long, device=device),
                "position_ids": position_ids.to(device),
                "logits_to_keep": torch.zeros(1, dtype=torch.long, device=device),
            }
            built.append((bucket, pad_flat_row(row, host_markers["cu_seq_lens_q"], bucket)))
        return built

    def _host_masks(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor] | None:
        """The masks of each set of rows and the labels, in one device-to-host read; ``None`` under the kill switch."""
        if not env_flag(HOST_LAYOUT_ENV, default=True):
            return None
        names = [
            f"{prefix}{name}"
            for prefix in (_ANSWERS, _KL)
            if f"{prefix}input_ids" in inputs
            for name in ("attention_mask", "completion_mask")
        ]
        tensors = [*(inputs[name] for name in names), torch.as_tensor(inputs[_LABEL], device=inputs[names[0]].device)]
        names.append(_LABEL)
        if self._prompt_fork != "off" and f"{_KL}input_ids" in inputs:
            tensors.append(_same_prompts(inputs))
            names.append(_SAME_PROMPT)
        joined = torch.cat([tensor.reshape(-1).long() for tensor in tensors]).cpu()
        pieces = joined.split([tensor.numel() for tensor in tensors])
        return {
            name: piece.view(tensor.shape).to(tensor.dtype)
            for name, piece, tensor in zip(names, pieces, tensors, strict=True)
        }

    def _keeping_layers(self, model, masks: dict[str, torch.Tensor]):
        """COLLECTIVE on a training step with kept_layers_per_step: every rank keeps the count the poorest one can afford.
        The step's sizes are the tokens of both sets of rows and the logit positions TRL reads in each, from ``masks``
        (the batch, or its host copy)."""
        if not (self.kept_layers_per_step and model.training and torch.is_grad_enabled()):
            return nullcontext()
        if self._kept_layers is None:
            self._kept_layers = KeptLayers(model, self._kept_layers_memory)
        sizes = []
        for prefix in (_ANSWERS, _KL):
            if f"{prefix}attention_mask" in masks:
                answers = masks[f"{prefix}completion_mask"]
                sizes += [
                    int(masks[f"{prefix}attention_mask"].sum()),
                    (int(answers.sum(dim=1).max()) + 1) * len(answers),
                ]
        sizes = tuple(sizes)
        device = self.accelerator.device
        count = self._kept_layers.agree(self._kept_layers.forecast(sizes).kept, device)
        if count != self._kept_count and is_global_main_process():
            logger.info("KTO keeps the activations of %d of %d decoder layers.", count, len(self._kept_layers.layers))
        self._kept_count = count
        return self._kept_layers.keeping(count, sizes)

    @contextmanager
    def _flat_forwards(
        self, inputs: dict[str, torch.Tensor], host: dict[str, torch.Tensor] | None = None
    ) -> Iterator[dict[str, torch.Tensor]]:
        """TRL's batch with each row cut to its answer and the token before it. While the block runs, the policy and the
        reference take either set of rows and return its logits from the flattened row. The attention masks stay whole,
        as TRL counts the trained tokens on them. Given ``host``, the host copy of the batch's masks, the layout is read
        off it, and its completion masks are cut as the yielded ones are."""
        prefixes = [prefix for prefix in (_ANSWERS, _KL) if f"{prefix}input_ids" in inputs]
        cuts, answers, running = [], dict(inputs), []
        # Built on the host, fla's chunk table spares each forward fla's own read of the device bounds.
        chunk_indices = host is not None and has_gated_delta_net_layers(self.model.config)
        markers = dataclasses.replace(self._segment_markers, chunk_indices=chunk_indices)
        for prefix in prefixes:
            other_than = cuts[0].input_ids.size(1) if cuts else None
            cuts.append(self._cut_rows(inputs, host or inputs, markers, prefix, other_than))
        for prefix, cut in zip(prefixes, cuts, strict=True):
            answers |= {f"{prefix}input_ids": cut.input_ids, f"{prefix}completion_mask": cut.completion_mask}
            if host is not None:
                host[f"{prefix}completion_mask"] = cut.masks_completion_mask
        step = None
        if self._prompt_fork != "off" and host is not None and len(cuts) == 2:
            same = host[_SAME_PROMPT].bool().tolist()
            step = _ForkStep(*cuts, resolve_kl_prompts(cuts[0].host_rows, cuts[1].host_rows, same))
        plan_options = resolve_tree_plan_options(self.model.config) if step is not None else None

        def flatten(model, args, kwargs):
            given = args[0] if args else kwargs["input_ids"]
            # TRL and a wrapper may copy the batch, so the sets are told apart by their widths.
            cut = next((cut for cut in cuts if cut.input_ids.shape == given.shape), None)
            if cut is None:
                raise RuntimeError(
                    "TRL's KTO loss forwards rows other than its batch's. Re-audit FlatKTOMixin against it."
                )
            kept = {name: value for name, value in kwargs.items() if name not in ("input_ids", "attention_mask")}
            kind = None
            if step is not None and model is self.ref_model and step.reference_joined:
                ids = (inputs["input_ids"], inputs[f"{_KL}input_ids"])
                row, step.joined_answers = build_forked_reference_row(
                    *step.rows, step.prompts, ids, plan_options=plan_options
                )
                kind = "joined"
            elif step is not None and self._prompt_fork == "both" and model is not self.ref_model and cut is step.kl:
                if step.states is None:
                    raise RuntimeError(
                        "KTO's policy KL rows ran before its answer rows recorded their prompts. Re-audit "
                        "FlatKTOMixin._deferred_metrics_loss."
                    )
                window = plan_options["sliding_window"]
                row = build_kl_resume_row(
                    step.states, step.rows[1], step.prompts, inputs[f"{_KL}input_ids"], sliding_window=window
                )
            else:
                padded = self._reference_graph_mode if model is self.ref_model else self._policy_graph_mode
                row = cut.row.forward_kwargs if padded == "off" else self._padded_row(cut)
                if step is not None and self._prompt_fork == "both" and model is not self.ref_model:
                    device = cut.input_ids.device
                    step.states = build_prompt_states(
                        step.rows[0], conv_kernel=plan_options["conv_kernel"], device=device
                    )
                    step.states.recording = True
                    row, kind = {**row, TREE_ATTENTION_KEY: step.states.capture_plan()}, "record"
            running.append((cut, kind))
            # With a cache, transformers builds a dense kernel's mask without the document borders, and TRL's reference
            # scoring leaves use_cache to the config.
            return (), kept | row | {"use_cache": False}

        def scored(cut: _CutRows, logits: torch.Tensor) -> torch.Tensor:
            if flat_scores:
                return stand_in(logits, cut.place, tuple(cut.input_ids.shape), cut.last_column)
            return logits.new_zeros(*cut.input_ids.shape, logits.size(-1)).index_put(cut.place, logits)

        def restore(model, args, outputs):
            (cut, kind), logits = running.pop(), outputs.logits[0]
            if kind == "record":
                step.states.recording = False
                step.states.verify_recorded(*self._fork_layer_counts)
            if kind == "joined":  # the answers' logits, then the KL rows'
                step.reference_kl_logits = scored(step.kl, logits[step.joined_answers :])
                logits = logits[: step.joined_answers]
            outputs.logits = scored(cut, logits)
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
        self._fork_step = step
        try:
            with scoring_flat_logits() if flat_scores else nullcontext():
                yield answers
        finally:
            self._fork_step = None
            for hook in hooks:
                hook.remove()

    def _padded_row(self, cut: _CutRows) -> dict:
        """The flattened row, padded to its bucket; unpadded beyond the graphed tokens."""
        lengths = cut.host_cu_seq_lens
        if lengths is None:
            raise RuntimeError(
                f"{REFERENCE_GRAPHS_ENV} and {POLICY_GRAPHS_ENV} need the row's layout read on the host."
            )
        tokens = int(lengths[-1])
        if tokens > resolve_graphed_tokens():
            return cut.row.forward_kwargs
        bucket = resolve_row_bucket(tokens, len(lengths) - 1, resolve_bucket_granularity())
        return pad_flat_row(cut.row.forward_kwargs, lengths, bucket)

    def _cut_rows(
        self,
        inputs: dict[str, torch.Tensor],
        masks: dict[str, torch.Tensor],
        markers: SegmentMarkers,
        prefix: str,
        other_than: int | None,
    ) -> _CutRows:
        """The layout is read off ``masks``, the batch or its host copy; a host one costs no device read. ``other_than``
        is a width these rows must not have; they get one unscored column more instead."""
        input_ids, device = inputs[f"{prefix}input_ids"], inputs[f"{prefix}input_ids"].device
        attention_mask, completion_mask = (masks[f"{prefix}{name}"] for name in ("attention_mask", "completion_mask"))
        lengths = attention_mask.sum(dim=1)
        starts = (lengths - completion_mask.sum(dim=1) - 1).clamp(min=0)
        # completion_labels holds a label exactly where completion_mask is set.
        layout = mask_layout(attention_mask, completion_mask.bool(), markers)
        row = flatten_pairs(
            input_ids,
            inputs[f"{prefix}attention_mask"],
            completion_labels(input_ids, inputs[f"{prefix}completion_mask"]),
            None,
            config=self.model.config,
            markers=markers,
            scored_only=True,
            layout=layout.to(device),
        )
        width = int((lengths - starts).max())
        columns = starts.unsqueeze(1) + torch.arange(width + (width == other_than), device=starts.device)
        inside, columns = columns < input_ids.size(1), columns.clamp(max=input_ids.size(1) - 1)
        cut_completion_mask = completion_mask.gather(1, columns) * inside
        host_cu_seq_lens = layout.markers.get("cu_seq_lens_q")
        if host_cu_seq_lens is not None and host_cu_seq_lens.device.type != "cpu":
            host_cu_seq_lens = None
        scored = layout.tokens[layout.scoring]
        sequence = scored // input_ids.size(1)
        column = scored % input_ids.size(1) - starts[sequence]
        host_rows = None
        if scored.device.type == "cpu":
            host_rows = RowSet(lengths.tolist(), starts.tolist(), scored.numpy(), input_ids.size(1))
        return _CutRows(
            input_ids.gather(1, columns.to(device, non_blocking=True)),
            cut_completion_mask.to(device, non_blocking=True),
            row,
            (sequence.to(device, non_blocking=True), column.to(device, non_blocking=True)),
            int(column.max()) if column.numel() else -1,
            cut_completion_mask,
            host_cu_seq_lens,
            host_rows,
        )


def _same_prompts(inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    """Per pair, on the device: answer row j and KL row j hold the same prompt but its last token."""
    cores = [
        (inputs[f"{prefix}attention_mask"].sum(dim=1) - inputs[f"{prefix}completion_mask"].sum(dim=1) - 1).clamp(min=0)
        for prefix in (_ANSWERS, _KL)
    ]
    answers, kl = inputs["input_ids"], inputs[f"{_KL}input_ids"]
    width = min(answers.size(1), kl.size(1))
    inside = torch.arange(width, device=answers.device) < cores[0].unsqueeze(1)
    return ((answers[:, :width] == kl[:, :width]) | ~inside).all(dim=1) & (cores[0] == cores[1])


def move_kto_rows(batch: dict[str, torch.Tensor], batch_size: int, *, joined: bool = False) -> dict[str, torch.Tensor]:
    """COLLECTIVE over the default group. ``batch`` with the rows this rank trains in place of its own. Every rank keeps
    its number of rows, so TRL's mean over a rank's rows, averaged over ranks, stays the mean over the step's rows. The
    KL rows enter the loss through one mean over the step, so they are dealt apart from the answers, unless ``joined``:
    then KL row j goes with answer row j, whose prompt it shares, at their summed cost. One host read."""
    ranks, rows = dist.get_world_size(), batch["input_ids"].size(0)
    prefixes = [prefix for prefix in (_ANSWERS, _KL) if f"{prefix}input_ids" in batch]
    lengths = torch.stack([batch[f"{prefix}attention_mask"].sum(dim=1) for prefix in prefixes], dim=1)
    everyone = all_gather_cat(F.pad(lengths, (0, 0, 0, batch_size - rows)), 0, None, ranks).tolist()
    moved = dict(batch)
    own = dict(zip(prefixes, map(list, zip(*everyone, strict=True)), strict=True))
    deals = [(None, [sum(row) for row in everyone])] if joined else list(own.items())
    for prefix, costs in deals:
        plan = plan_pairs(costs, ranks, equal_counts=True)
        if plan is None:
            continue
        mine = plan[dist.get_rank()]
        index = torch.tensor(mine, device=lengths.device)
        for name, value in batch.items():
            if prefix is not None and ("KL_" in name) != (prefix == _KL):
                continue
            widths = own[_KL if "KL_" in name else _ANSWERS]
            if value.dim() == 2:
                value = F.pad(value, (0, max(widths) - value.size(1)))
            value = all_gather_cat(value.contiguous(), 0, None, ranks)[index]
            moved[name] = value[:, : max(widths[row] for row in mine)] if value.dim() == 2 else value
    return moved
