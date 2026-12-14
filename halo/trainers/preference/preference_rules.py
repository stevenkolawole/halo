"""Construction refusals of the SMPO, DPO and KTO trainers."""

from collections.abc import Callable, Mapping
from typing import Any

from halo.data.collators.collator_rules import reject_multi_document_rows
from halo.data.collators.smpo import DataCollatorForSMPO
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.attention.selection import effective_attn_implementation
from halo.models.capabilities import has_stateful_mixers
from halo.models.introspection.model_classes import remote_code_model_class
from halo.models.moe.family_specs import attention_reads_row_positions, llama_4_query_scale_start
from halo.models.segment_markers import has_segment_aware_kernels, packing_isolation_is_measured
from halo.trainers.parallelism.pipeline_rules import reject_pp_peft

# Why each DPO loss type that couples the whole batch cannot be split into pipeline microbatches.
_PP_BATCH_COUPLED_DPO_LOSSES = {
    "aot": "it sorts the paired log-ratios across the whole batch (torch.sort over dim 0), so a "
    "microbatch split re-pairs the sorted quantiles",
    "aot_unpaired": "it sorts the chosen and rejected log-ratios across the whole batch "
    "(torch.sort over dim 0), so a microbatch split re-pairs the sorted quantiles",
    "sft": "its cross-entropy is a mean over the whole batch's chosen completion tokens — a "
    "batch-global token denominator that changes with the microbatch split",
}


def reject_smpo_options(args, parallelism_config: ParallelismConfig | None) -> None:
    if args.padding_free and parallelism_config and parallelism_config.cp_size > 1:
        raise ValueError(
            "padding_free mode is incompatible with Context Parallelism (CP). "
            "CP requires fixed-length sequences for collective synchronization. "
            "Please disable padding_free when using CP."
        )


def find_flattening_refusal(
    model,
    args,
    parallelism_config: ParallelismConfig,
    *,
    is_vlm: bool,
    data_collator,
    allow_stateful_layers: bool = False,
    allow_flex_document_rows: bool = False,
) -> str | None:
    """Why a run with ``padding_free`` unset keeps its padded batches. Reads config and module types only, so every rank
    reaches the same verdict. ``allow_stateful_layers`` admits the hybrids whose conv and recurrent layers read segment
    markers (GatedDeltaNet, Nemotron-H's Mamba) where the segment-aware kernels are installed, on a dense attention
    kernel too: only their few softmax layers pay for its mask. ``allow_flex_document_rows`` admits
    ``sdpa_flex_sliding``, for a trainer whose flattened step is verified on it. A router bias update counts the
    flattened row's trained tokens only, each shared prompt weighted by its answers, so balancing routers flatten too."""
    config = model.config
    stateful = has_stateful_mixers(config)
    is_hybrid = allow_stateful_layers and stateful
    if is_vlm:
        return "image placeholders must stay aligned with their patches."
    if max(parallelism_config.cp_size, parallelism_config.pp_size, parallelism_config.tp_size) > 1:
        return "context and pipeline parallelism need fixed-length rows, and tensor parallelism is unverified."
    if data_collator is not None and type(data_collator) is not DataCollatorForSMPO:
        return f"{type(data_collator).__name__} may not pad prompts on the left, as DataCollatorForSMPO does."
    if args.torch_compile:
        return "torch_compile is unverified on rows whose length changes every step."
    if args.neftune_noise_alpha is not None:
        return "neftune_noise_alpha scales its noise by the row length, and a flattened batch is one long row."
    if not packing_isolation_is_measured(config) or remote_code_model_class(model) is not None:
        return f"{type(model).__name__} is not measured to keep the rows of a flattened batch apart."
    if stateful and not (is_hybrid and has_segment_aware_kernels(config)):
        return f"the state of model_type={config.model_type!r} layers is kept apart by kernels not every host has."
    if attention_reads_row_positions(config):
        # Flattening moves a token's index, and a llama-4 query scale is 1 at every index before its start.
        scale_start = llama_4_query_scale_start(config)
        if scale_start is None or not args.max_length or args.max_length > scale_start:
            return f"the attention of model_type={config.model_type!r} reads a token's index in its row."
    try:
        reject_multi_document_rows(
            config,
            "packing" if is_hybrid else "padding_free",
            attn_impl=effective_attn_implementation(config),
            allow_cross_document_linear_attention=False,
            keeps_packed_rows=False,
            varlen_rows=True,
            flex_document_rows=allow_flex_document_rows,
        )
    except ValueError as exc:
        return str(exc)
    return None


def reject_smpo_vlm_options(args, parallelism_config: ParallelismConfig | None, *, is_vlm: bool) -> None:
    """``padding_free`` drops the prompt-tensor alignment the vision tower maps patches through; CP scatters a prompt's
    placeholder span while every rank keeps the pixels. A text run, on any checkpoint, keeps both."""
    if not is_vlm:
        return
    if args.padding_free:
        raise ValueError(
            "SMPO VLM mode is incompatible with padding_free: flattening the batch breaks the "
            "image-placeholder ↔ pixel-patch alignment. Disable padding_free for VLM training."
        )
    if parallelism_config is not None and parallelism_config.cp_size > 1:
        raise ValueError(
            "SMPO VLM mode is incompatible with Context Parallelism (CP): sequence splitting "
            "scatters expanded image placeholder spans across CP ranks. Drop "
            "context_parallel_size for VLM training."
        )


def reject_smpo_pp_options(
    args, parallelism_config: ParallelismConfig | None, peft_config: Any | None, *, is_vlm: bool
) -> None:
    """Reads the explicit ctor parameters too, which the mixin's kwargs-reading hook cannot see."""
    if parallelism_config is None or not parallelism_config.is_pp_mode:
        return
    if is_vlm:
        raise ValueError(
            "SMPO VLM mode is not supported under pipeline parallelism: vision tensors ride the "
            "chosen|rejected concat into the vision tower of the full multimodal forward, but a "
            "pipeline stage's forward takes hidden_states and the fixed-shape P2P contract "
            "carries no patch-space tensors. Train VLM SMPO without PP."
        )
    if args.padding_free:
        raise ValueError(
            "padding_free is not supported under pipeline parallelism: it flattens each batch "
            "into one variable-length row, and the pipeline's P2P buffer shapes are frozen "
            "after the first step. Disable padding_free."
        )
    if args.lower_clip_percentile is not None or args.upper_clip_percentile is not None:
        raise ValueError(
            "lower_clip_percentile/upper_clip_percentile are not supported under pipeline "
            "parallelism: the clip bound is a token quantile over the WHOLE batch half, and a "
            "microbatch loss sees only its own tokens — the bound (and thus the objective) "
            "would change with pipeline_microbatches. Set both to null under PP "
            "(min_log_prob, a per-token constant, stays supported)."
        )
    reject_pp_peft(peft_config, explicit_param_trainer="SMPO")


def reject_dpo_pp_objective(args, *, supported: Mapping[str, Callable]) -> None:
    """``supported`` maps the loss types the PP last-stage loss re-implements."""
    loss_types = args.loss_type if isinstance(args.loss_type, list) else [args.loss_type]
    for loss_type in loss_types:
        if loss_type in supported:
            continue
        mechanism = _PP_BATCH_COUPLED_DPO_LOSSES.get(
            loss_type,
            "its per-pair loss is not re-implemented in the PP last-stage loss, and running it "
            "unaudited would train a silently different objective",
        )
        raise ValueError(
            f"loss_type '{loss_type}' is not supported under pipeline parallelism: {mechanism}. "
            f"Supported under PP: {', '.join(supported)}."
        )
    if args.f_divergence_type != "reverse_kl":
        raise ValueError(
            f"f_divergence_type='{args.f_divergence_type}' is not supported under "
            f"pipeline parallelism: the PP last-stage loss implements the standard reverse-KL "
            f"scores only; another divergence would silently be computed as reverse-KL."
        )
    if args.use_weighting:
        raise ValueError(
            "use_weighting (WPO) is not supported under pipeline parallelism: the per-pair "
            "weights need a full-vocab logsumexp over the shifted logits inside the loss, which "
            "the PP last-stage loss does not implement."
        )
    if args.ld_alpha is not None:
        raise ValueError(
            "ld_alpha (length-desensitized DPO) is not supported under pipeline parallelism: it "
            "reshapes the sequence log-probs themselves, the PP last-stage loss does not "
            "implement that shaping, and the precomputed reference columns would have to be "
            "produced with the identical shaping to stay comparable."
        )


def reject_kto_pp_loss_type(args) -> None:
    if args.loss_type != "apo_zero_unpaired":
        raise ValueError(
            f"loss_type '{args.loss_type}' is not supported under pipeline "
            f"parallelism: the default 'kto' loss needs a world-global detached KL baseline "
            f"(per-rank batch mean, all-gathered, clamped) that no microbatch can compute, "
            f"plus a per-batch no-grad policy forward over the KL sequences — a full-model "
            f"pass even with precomputed reference log-probs. Only the KL-free "
            f"'apo_zero_unpaired' loss is decomposable and supported under PP."
        )


def reject_policy_from_checkpoint_without_resume(kwargs: Mapping[str, Any]) -> None:
    if kwargs.get("policy_from_checkpoint", False) and kwargs.get("resume_checkpoint") is None:
        raise ValueError("policy_from_checkpoint=True needs the resume_checkpoint the policy was built from.")
