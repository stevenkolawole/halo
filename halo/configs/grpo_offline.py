from dataclasses import dataclass, field
from typing import ClassVar, Literal

from transformers import TrainingArguments

from halo.config_validation import ValidatedConfig, present, require_finite, require_int
from halo.configs.grpo import ChunkedLogprobsArguments
from halo.configs.script_arguments import (
    CommonScriptArguments,
    DatasetNumProcArguments,
    GenerationEvalArguments,
    ModelInitKwargsArguments,
    VisionTrainingArguments,
)


@dataclass
class OfflineGRPOScriptArguments(VisionTrainingArguments, GenerationEvalArguments, CommonScriptArguments):
    PROJECT_NAME: ClassVar[str] = "offline-grpo-tuning"
    # Not a key: the prompt column is where the VLM run dispatch looks for image parts, and it is always ``prompt``.
    conversation_field: ClassVar[str] = "prompt"

    images_field: str | None = field(
        default=None,
        metadata={
            "help": "VLM only: dataset column holding each group's image(s), renamed to 'images'. They fill the "
            "prompt's image placeholders in order, else lead its first user turn, and every completion of the group "
            "sees them. Setting it declares the run VLM on a multimodal checkpoint."
        },
    )


@dataclass
class OfflineGRPOConfig(
    ChunkedLogprobsArguments, DatasetNumProcArguments, ModelInitKwargsArguments, ValidatedConfig, TrainingArguments
):
    RETIRED_CHOICES: ClassVar[dict[str, dict[str, str]]] = {
        "loss_type": {
            "bnpo": "it divided each micro-batch by its own weighted token count. The step-wide weighted token mean "
            "is 'dapo'; 'grpo' weighs each completion alike whatever its length. Set loss_type to 'dapo' or 'grpo'."
        }
    }
    max_prompt_length: int | None = field(
        default=512,
        metadata={
            "help": "Prompt budget in tokens; a longer prompt is left-truncated, keeping the tokens nearest the "
            "completion. Unset = no cap, which pipeline parallelism refuses."
        },
    )
    max_completion_length: int | None = field(
        default=None,
        metadata={
            "help": "Completion budget in tokens; a longer stored completion is truncated from the end. Unset = no "
            "cap, which loss_type='dr_grpo' (its normalizer) and pipeline parallelism refuse."
        },
    )
    # Not a key: the trainer writes pipeline parallelism's fixed row length here, and the attribute's presence is how a
    # config declares rows to the EP capacity gate.
    max_length: int | None = field(default=None, init=False)
    kl_beta: float = field(
        default=0.0, metadata={"help": "Coefficient of the KL penalty to the reference policy; 0 = no KL term."}
    )
    disable_dropout: bool = field(default=True, metadata={"help": "Whether to disable dropout in the model."})
    advantage_method: Literal["z_norm", "minmax", "quantile_norm", "quantile_uniform", "robust"] = field(
        default="quantile_norm",
        metadata={
            "help": "How rewards map to advantages: 'z_norm' (z-score), 'minmax' ([-1, 1]), 'quantile_norm' "
            "(inverse normal CDF of ranks), 'quantile_uniform' ([-1, 1]) or 'robust' (median/IQR, outlier-resistant)."
        },
    )
    best_completion_emphasis: float | str = field(
        default=0.0,
        metadata={
            "help": "Boost of the best completion(s) per group: 0.0 = off, a float > 1.0 a fixed boost (1.5 = "
            "+50%), 'auto' std-adaptive. A value in (0.0, 1.0] is rejected as a silent no-op. "
            "See agent-docs/reference/configuration-reference.md#offlinegrpoconfig."
        },
    )
    kept_layers_per_step: bool | None = field(
        default=None,
        metadata={
            "help": "Unset: on for every model but Muse Glimmer, where gradient_checkpointing is on and rows pack. "
            "With gradient_checkpointing and packed rows: before each training step, keep the activations of as "
            "many of the last decoder layers as the step's token counts allow, from a memory line measured in the run, "
            "one count agreed by every rank. Losses and gradients are those of full checkpointing. "
            "See KeptLayers."
        },
    )
    kept_layers_reserved_gib: float | None = field(
        default=None,
        metadata={
            "help": "With kept_layers_per_step or attention-only checkpoints on MoE towers: the GiB of the card the memory "
            "forecast leaves free for memory outside torch and fragmentation. Unset: the family's ModelCapabilities "
            "row (8 GiB for Mistral Small 4), else 10% of the card. "
            "See halo.models.kept_layers."
        },
    )
    checkpoint_saves_matmuls: bool | None = field(
        default=None,
        metadata={
            "help": "Unset: on for Muse Glimmer where gradient_checkpointing is on and rows pack. With gradient_checkpointing (non-reentrant) on packed rows: every checkpointed decoder layer keeps "
            "the outputs of its matrix products and recomputes only what lies between them. Losses and gradients are "
            "those of full checkpointing. Not with kept_layers_per_step. See KeptLayers."
        },
    )
    checkpoint_attention_only: bool | None = field(
        default=None,
        metadata={
            "help": "Unset: on for MoE towers with a llama-4 query scale (Mistral 4) whose rows pack under "
            "gradient_checkpointing without checkpoint_saves_matmuls, off otherwise. "
            "With gradient_checkpointing: every decoder layer drops its whole-layer checkpoint and checkpoints "
            "only its attention, so the MLP or MoE block, with its expert exchange, runs once per step and keeps its "
            "activations. Losses and gradients are those of full checkpointing. With kept_layers_per_step, the last "
            "layers the memory forecast allows also keep their attention's activations. Not with "
            "checkpoint_saves_matmuls. See halo.models.kept_layers."
        },
    )
    min_log_prob: float | None = field(
        default=-3.0,
        metadata={
            "help": "Clip floor for completion tokens with negative advantages (-3.0 ≈ 5% probability), below 0; "
            "prevents instability from extremely low-probability tokens. Unset = no clipping."
        },
    )
    initial_min_log_prob: float | None = field(
        default=None,
        metadata={
            "help": "When set, linearly schedules min_log_prob from this start value to its final value over "
            "training; below 0, refused without min_log_prob. A start near minus the mean CE loss on the SFT data works."
        },
    )
    drop_degenerate_groups: bool = field(
        default=False,
        metadata={
            "help": "Drop groups whose completions all scored exactly the same reward, or that hold fewer than two, "
            "at tokenization: their all-zero advantages carry no gradient yet dilute the loss normalizer. Near-ties "
            "are kept, since the rank-based advantage methods train them at full scale."
        },
    )
    loss_type: Literal["grpo", "dapo", "dr_grpo"] = field(
        default="dapo",
        metadata={
            "help": "Loss normalization over the optimizer step's rows, each weighted 1/group_size: 'dapo' (the "
            "weighted token mean, a row weighing w·tokens), 'grpo' (each row's token mean, then the weighted row "
            "mean, a row weighing w) or 'dr_grpo' (the weighted token sum over the summed weights times "
            "max_completion_length, a row weighing w·tokens, length-bias-free)."
        },
    )
    policy_gradient_formulation: Literal["prob_weighted", "reinforce"] = field(
        default="prob_weighted",
        metadata={
            "help": "Per-token policy gradient: 'prob_weighted' (L = -π·A, conservative, with no importance ratio) "
            "or 'reinforce' (L = -log π·A, unscaled, more aggressive and less stable offline)."
        },
    )

    def _validate_fields(self) -> None:
        super()._validate_fields()
        owner = type(self).__name__
        # The ``float | str`` union bypasses the Literal gate: a misspelled sentinel fails only in ``datasets.map``.
        emphasis = self.best_completion_emphasis
        if isinstance(emphasis, str):
            if emphasis != "auto":
                raise ValueError(
                    f"best_completion_emphasis must be 'auto' or a number, got {emphasis!r}; "
                    f"'auto' is the only string sentinel (std-adaptive boost)."
                )
        else:
            require_finite(owner, best_completion_emphasis=emphasis)
            if emphasis != 0.0 and not emphasis > 1.0:
                raise ValueError(
                    f"best_completion_emphasis must be 0.0 (off), a value > 1.0 (a boost), or 'auto', got "
                    f"{emphasis}. The consumer applies the factor only when it exceeds 1.0, so (0.0, 1.0] "
                    f"and negative values are silent no-ops."
                )
        require_finite(owner, ge=0, why=" (0 = no KL term)", kl_beta=self.kl_beta)
        require_finite(owner, ge=0, **present(kept_layers_reserved_gib=self.kept_layers_reserved_gib))
        # A floor at or above 0 clamps every negative-advantage token to that constant, zeroing their gradient.
        require_finite(
            owner,
            lt=0,
            why=" (log probabilities are <= 0)",
            **present(min_log_prob=self.min_log_prob, initial_min_log_prob=self.initial_min_log_prob),
        )
        if self.initial_min_log_prob is not None and self.min_log_prob is None:
            raise ValueError(
                f"initial_min_log_prob={self.initial_min_log_prob} schedules min_log_prob, which is unset: there is "
                f"no floor to schedule toward. Set min_log_prob, or drop initial_min_log_prob."
            )
        require_int(
            owner,
            ge=1,
            **present(
                max_prompt_length=self.max_prompt_length,
                max_completion_length=self.max_completion_length,
            ),
        )
