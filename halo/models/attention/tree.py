"""Tree attention: every token of a tree-packed row sees exactly its own root-to-leaf path. Each admitted family's
sequence mixers read their part of the collator's plan, on backends pinned against every example run alone."""

import copy
import functools
import logging
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from transformers import modeling_flash_attention_utils as flash_utils
from transformers.integrations.flash_attention import get_target_dtype
from transformers.models.cohere2 import modeling_cohere2
from transformers.models.cohere2_moe import modeling_cohere2_moe
from transformers.models.gemma import modeling_gemma
from transformers.models.gemma2 import modeling_gemma2
from transformers.models.gemma3 import modeling_gemma3
from transformers.models.gemma4 import modeling_gemma4
from transformers.models.glm4_moe_lite import modeling_glm4_moe_lite
from transformers.models.glm5_next import modeling_glm5_next
from transformers.models.gpt_oss import modeling_gpt_oss
from transformers.models.laguna import modeling_laguna
from transformers.models.lfm2_moe import modeling_lfm2_moe
from transformers.models.llama import modeling_llama
from transformers.models.llama4 import modeling_llama4
from transformers.models.ministral3 import modeling_ministral3
from transformers.models.mistral import modeling_mistral
from transformers.models.mistral4 import modeling_mistral4
from transformers.models.mixtral import modeling_mixtral
from transformers.models.muse_glimmer import modeling_muse_glimmer
from transformers.models.muse_spark import modeling_muse_spark
from transformers.models.nemotron_h import modeling_nemotron_h
from transformers.models.olmo3 import modeling_olmo3
from transformers.models.qwen2 import modeling_qwen2
from transformers.models.qwen3 import modeling_qwen3
from transformers.models.qwen3_5 import modeling_qwen3_5
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe
from transformers.models.qwen3_moe import modeling_qwen3_moe
from transformers.models.qwen3_next import modeling_qwen3_next
from transformers.models.qwen3_vl import modeling_qwen3_vl
from transformers.models.step3p7 import modeling_step3p7

from halo.kernels.token_gather import (
    select_token_pair,
    sum_gathered_token_pair,
    token_segments,
    warm_token_gather_kernels,
)
from halo.models.attention.backend_setup import WARMUP_MIN_SEQ_LEN, tree_kernel_warmups, warm_fa4_kernels
from halo.models.attention.gpt_oss_sinks import uses_gpt_oss_sinks
from halo.models.attention.layout import resolve_head_dim, resolve_num_key_value_heads
from halo.models.attention.packed_position_ids import FlashInterfaceViewBase
from halo.models.attention.prompt_states import PROMPT_STATES_KEY
from halo.models.attention.sdpa_flex_sliding import SDPA_FLEX_SLIDING
from halo.models.attention.selection import (
    FA4_DEDICATED_HEAD_DIM,
    effective_attn_implementation,
    uses_fa4_dedicated_head_dim,
)
from halo.models.attention.tree_plan import (
    TREE_ATTENTION_KEY,
    FullAttentionForm,
    GatherTokens,
    NodeTable,
    build_tree_attention_plan,
)
from halo.models.attention.tree_sparse import reject_unfoldable_tree_options, tree_sparse_forward
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.config_access import text_config
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.segment_markers import require_linear_attention_kernels
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# The one backend that returns the log-sum-exp the split form reads, with a gradient.
_SPLIT_FORM_IMPLEMENTATION = "flash_attention_4"

# Their varlen kernels take more keys than queries per sequence and align the causal mask and the window bottom-right.
TREE_ATTN_IMPLEMENTATIONS = (_SPLIT_FORM_IMPLEMENTATION, "flash_attention_2")

_RECURRENCE_STATE_ARGS = ("initial_state", "output_final_state", "cu_seqlens", "cu_seqlens_cpu")
_RECURRENCE_L2NORM_FLAG = "use_qk_l2norm_in_kernel"
_RECURRENCE_L2NORM_EPS = 1e-6

# The split form needs a parent and a child; the recurrence a state going out, one coming in and going out, and one
# coming in, each a separate kernel compile.
# Where an attention layer leaves the plan for its projection, for the length of the layer's forward.
_PROJECTION_PLAN_ATTR = "_halo_tree_plan"
_SPLIT_WARMUP_DEPTH = 2
_RECURRENCE_WARMUP_DEPTH = 3


@dataclass(frozen=True)
class _StatefulMixer:
    """``conv`` and ``recurrence`` are module-level functions of the modeling module, ``recurrence`` ``None`` for a
    mixer that is a convolution alone; ``mixer_class`` is the mixer's class where ``layer_attr`` also holds the family's
    softmax layers."""

    conv: str
    recurrence: str | None
    layer_attr: str
    conv_kernel_field: str
    mixer_class: type | None = None


@dataclass(frozen=True)
class ProjectionConv:
    """A causal conv inside a projection the attention calls without the plan. ``projection_attr`` names the projection
    on each attention layer; ``forward(projection, hidden_states, seq_idx)`` runs it with no tap crossing a document of
    ``seq_idx``; ``kernel(config)`` is the tokens a tap window spans, its own included."""

    projection_attr: str
    forward: Callable
    kernel: Callable


@dataclass(frozen=True)
class TreeFamily:
    """``sparse`` is the class of key-selecting softmax layers, which read the plan in their own forward.
    ``attn_implementations`` are the backends whose reading of the plan is verified for the family; ``attention_attr``
    is the decoder layer's slot that holds its softmax layers."""

    module: ModuleType
    stateful: _StatefulMixer | None = None
    sparse: type | None = None
    attention_attr: str = "self_attn"
    attn_implementations: tuple[str, ...] = TREE_ATTN_IMPLEMENTATIONS
    # Keys and values gathered in one Triton launch each way on CUDA, a token's copies summed in fp32 per segment
    # (halo.kernels.token_gather); measured on Small 4's offline GRPO row. Elsewhere GatherTokens' index_add.
    fused_key_value_gather: bool = False
    projection_conv: ProjectionConv | None = None


_GATED_DELTA_NET = _StatefulMixer(
    conv="causal_conv1d_fn",
    recurrence="torch_chunk_gated_delta_rule",
    layer_attr="linear_attn",
    conv_kernel_field="linear_conv_kernel_dim",
)

_KIMI_DELTA_ATTENTION = _StatefulMixer(
    conv="causal_conv1d_fn",
    recurrence="chunk_kimi_delta_attention",
    layer_attr="self_attn",
    conv_kernel_field="linear_conv_kernel_dim",
    mixer_class=modeling_glm5_next.Glm5NextTextLinearAttention,
)

_SHORT_CONV = _StatefulMixer(
    conv="causal_conv1d_fn", recurrence=None, layer_attr="conv", conv_kernel_field="conv_L_cache"
)

# Verified against every example run alone; the CPU tree-attention oracle and the sparse-attention test sweep it. A
# family whose module Halo owns registers its own row (register_tree_family).
TREE_FAMILIES = {
    "cohere2": TreeFamily(modeling_cohere2),
    "cohere2_moe": TreeFamily(modeling_cohere2_moe),
    # Its 512-wide global heads run no flash kernel.
    "gemma4_text": TreeFamily(modeling_gemma4, attn_implementations=(SDPA_FLEX_SLIDING,)),
    "gemma": TreeFamily(modeling_gemma),
    "gemma2": TreeFamily(modeling_gemma2),
    "gemma3_text": TreeFamily(modeling_gemma3),
    "glm4_moe_lite": TreeFamily(modeling_glm4_moe_lite),
    "glm5_next_text": TreeFamily(
        modeling_glm5_next, _KIMI_DELTA_ATTENTION, sparse=modeling_glm5_next.Glm5NextTextAttention
    ),
    "gpt_oss": TreeFamily(modeling_gpt_oss),
    "laguna": TreeFamily(modeling_laguna),
    "lfm2_moe": TreeFamily(modeling_lfm2_moe, _SHORT_CONV),
    "llama": TreeFamily(modeling_llama),
    "llama4_text": TreeFamily(modeling_llama4),
    "ministral3": TreeFamily(modeling_ministral3),
    "mistral": TreeFamily(modeling_mistral),
    "mistral4": TreeFamily(modeling_mistral4, fused_key_value_gather=True),
    "mixtral": TreeFamily(modeling_mixtral),
    "muse_glimmer_text": TreeFamily(modeling_muse_glimmer),
    "muse_spark_text": TreeFamily(modeling_muse_spark),
    "olmo3": TreeFamily(modeling_olmo3),
    "qwen2": TreeFamily(modeling_qwen2),
    "qwen3": TreeFamily(modeling_qwen3),
    "qwen3_5_moe_text": TreeFamily(modeling_qwen3_5_moe, _GATED_DELTA_NET),
    "qwen3_5_text": TreeFamily(modeling_qwen3_5, _GATED_DELTA_NET),
    "qwen3_moe": TreeFamily(modeling_qwen3_moe),
    "qwen3_next": TreeFamily(modeling_qwen3_next, _GATED_DELTA_NET),
    "qwen3_vl_text": TreeFamily(modeling_qwen3_vl),
    "step3p5": TreeFamily(modeling_step3p7),
}

# Admitted for pair prompts only (a prefix plan: a sequence continues a run of another one's tokens), checked against
# the prompt forwarded with each answer; a tree row's depth levels are not carried into the Mamba-2 scan.
PREFIX_FAMILIES = {
    "nemotron_h": TreeFamily(
        modeling_nemotron_h,
        _StatefulMixer(
            conv="causal_conv1d_fn",
            recurrence="mamba2_chunk_scan",
            layer_attr="mixer",
            conv_kernel_field="conv_kernel",
            mixer_class=modeling_nemotron_h.NemotronHMamba2Mixer,
        ),
        attention_attr="mixer",
    ),
}


class _GatherTokenPair(torch.autograd.Function):
    """:class:`GatherTokens` of a key and value by one index, one launch each way on CUDA; ``segments`` are the
    index's :func:`token_segments`, built once per plan part."""

    @staticmethod
    def forward(ctx, key, value, index, segments, dim):
        ctx.save_for_backward(*segments)
        ctx.dim, ctx.shapes, ctx.dtypes = dim, (key.shape, value.shape), (key.dtype, value.dtype)
        return select_token_pair(key, value, index, dim)

    @staticmethod
    def backward(ctx, k_grad, v_grad):
        k_sum, v_sum = sum_gathered_token_pair(k_grad, v_grad, ctx.saved_tensors, *ctx.shapes, ctx.dim)  # pyright: ignore[reportCallIssue]
        return k_sum.to(ctx.dtypes[0]), v_sum.to(ctx.dtypes[1]), None, None, None


def _fuses_key_value_gather(config) -> bool:
    family = TREE_FAMILIES.get(getattr(text_config(config), "model_type", ""))
    return family is not None and family.fused_key_value_gather


def _select_key_value(module, key, value, part, dim):
    """Keys and values gathered by ``part["k_index"]``, a token's copies summed in fp32 in the backward. On CUDA, for a
    family that declares ``fused_key_value_gather``, the pair shares one launch each way and the index's segments are
    built at the part's first layer. A fixed-shape part (``k_live``) takes the per-tensor gather, which drops its padding
    keys' gradient."""
    index, live = part["k_index"], part.get("k_live")
    if live is not None or not (key.is_cuda and _fuses_key_value_gather(module.config)):
        return tuple(GatherTokens.apply(states, index, dim, live) for states in (key, value))
    segments = part.get("k_segments")
    if segments is None:
        segments = part["k_segments"] = token_segments(index, key.shape[dim])
    return _GatherTokenPair.apply(key, value, index, segments, dim)


class _PermuteTokens(torch.autograd.Function):
    """``index_select`` by a permutation, whose backward is the inverse permutation's. The stock backward of a gather
    zero-fills a full-size gradient and scatters into it."""

    @staticmethod
    def forward(ctx, states, order, inverse, dim):
        ctx.save_for_backward(inverse)
        ctx.dim = dim
        return states.index_select(dim, order)

    @staticmethod
    def backward(ctx, grad):
        (inverse,) = ctx.saved_tensors
        return grad.index_select(ctx.dim, inverse), None, None, None


class _L2Norm(torch.autograd.Function):
    """``x * rsqrt(sum(x**2) + eps)``, the delta-rule kernels' q/k normalization, in fp32 under bf16 states."""

    @staticmethod
    def forward(ctx, states, eps):
        wide = states.to(torch.promote_types(states.dtype, torch.float32))
        scale = torch.rsqrt(wide.square().sum(-1, keepdim=True) + eps)
        normalized = (wide * scale).to(states.dtype)
        ctx.save_for_backward(normalized, scale)
        return normalized

    @staticmethod
    def backward(ctx, grad):
        normalized, scale = ctx.saved_tensors
        wide, grad_wide = normalized.to(scale.dtype), grad.to(scale.dtype)
        tangent = grad_wide - wide * (grad_wide * wide).sum(-1, keepdim=True)
        return (tangent * scale).to(grad.dtype), None


class _MergeAncestors(torch.autograd.Function):
    """A softmax over two disjoint key sets is the mix of the partial softmaxes, ``w * out_own + (1 - w) * out_anc``
    with ``w = sigmoid(lse_own - lse_anc)``. ``lse_own`` already holds the sink. The closed-form backward spares
    autograd three full-size passes over the attention output."""

    @staticmethod
    def forward(ctx, out, lse, out_anc, lse_anc, index):
        # The mix runs at the normalizers' precision (fp32 under a bf16 kernel) and rounds once.
        own, out_anc = out.index_select(0, index).to(lse.dtype), out_anc.to(lse.dtype)
        weight = torch.sigmoid(lse.index_select(1, index) - lse_anc).transpose(0, 1).unsqueeze(-1)
        ctx.save_for_backward(index, weight, own - out_anc)
        ctx.lse_shape = lse.shape
        return out.index_copy(0, index, torch.lerp(out_anc, own, weight).to(out.dtype))

    @staticmethod
    def backward(ctx, grad):
        index, weight, difference = ctx.saved_tensors
        merged = grad.index_select(0, index).to(weight.dtype)
        d_out = grad.index_copy(0, index, (merged * weight).to(grad.dtype))
        d_out_anc = (merged * (1 - weight)).to(grad.dtype)
        d_lse_own = ((merged * difference).sum(-1) * (weight * (1 - weight)).squeeze(-1)).transpose(0, 1)
        d_lse = torch.zeros(ctx.lse_shape, dtype=weight.dtype, device=grad.device).index_copy(1, index, d_lse_own)
        return d_out, d_lse, d_out_anc, -d_lse_own, None


def _gather_form(interface, module, query, key, value, plan, part, **kwargs):
    """Keys are gathered once, so a token shared across calls still sums its gradient in fp32; a part with ``chunks``
    then attends one run of whole nodes per call."""
    key, value = _select_key_value(module, key, value, part, 2)
    if "chunks" not in part:
        return interface(
            module,
            query,
            key,
            value,
            None,
            cu_seq_lens_q=plan["cu_seqlens_q"],
            cu_seq_lens_k=part["cu_seqlens_k"],
            max_length_q=plan["max_seqlen_q"],
            max_length_k=part["max_seqlen_k"],
            **kwargs,
        )
    outputs = []
    for chunk in part["chunks"]:
        queries, keys = slice(*chunk["q_span"]), slice(*chunk["k_span"])
        out, _ = interface(
            module,
            query[:, :, queries],
            key[:, :, keys],
            value[:, :, keys],
            None,
            cu_seq_lens_q=chunk["cu_seqlens_q"],
            cu_seq_lens_k=chunk["cu_seqlens_k"],
            max_length_q=chunk["max_seqlen_q"],
            max_length_k=chunk["max_seqlen_k"],
            **kwargs,
        )
        outputs.append(out)
    return torch.cat(outputs, dim=1), None


def _split_form(module, query, key, value, plan, *, dropout=0.0, scaling=None, s_aux=None, softcap=None, **_):
    part = plan["full"]
    (_, varlen, *_), (flash_kwargs, _) = flash_utils.lazy_import_flash_attention(module.config._attn_implementation)
    q, k, v = (states[0].transpose(0, 1) for states in (query, key, value))
    q, k, v = flash_utils.fa_peft_integration_check(q, k, v, get_target_dtype(query, module))
    shared = {"dropout": dropout, "softmax_scale": scaling, "softcap": softcap}

    out, lse = varlen(
        q,
        k,
        v,
        cu_seqlens_q=plan["cu_seqlens_q"],
        cu_seqlens_k=plan["cu_seqlens_q"],
        return_lse=True,
        **flash_kwargs(
            query_length=q.shape[0],
            key_length=k.shape[0],
            is_causal=True,
            s_aux=None if s_aux is None else s_aux.to(q.dtype),
            max_seqlen_q=plan["max_seqlen_q"],
            max_seqlen_k=plan["max_seqlen_q"],
            **shared,
        ),
    )
    index = part["q_index"]
    k_anc, v_anc = _select_key_value(module, k, v, part, 0)
    out_anc, lse_anc = varlen(
        q.index_select(0, index),
        k_anc,
        v_anc,
        cu_seqlens_q=part["cu_seqlens_q"],
        cu_seqlens_k=part["cu_seqlens_k"],
        return_lse=True,
        **flash_kwargs(
            query_length=index.shape[0],
            key_length=part["k_index"].shape[0],
            is_causal=False,
            max_seqlen_q=part["max_seqlen_q"],
            max_seqlen_k=part["max_seqlen_k"],
            **shared,
        ),
    )
    return _MergeAncestors.apply(out, lse, out_anc, lse_anc, index).unsqueeze(0), None


def _prompt_states_attention(fn, module, query, key, value, attention_mask, plan, **kwargs):
    """A recording forward keeps its prompts' keys and values and attends as it would; a resuming one places them
    before its own keys, each continuation reading its prompt's."""
    states = plan[PROMPT_STATES_KEY]
    if "full" not in plan:
        if states.recording:
            states.record_keys(module.layer_idx, key, value)
        return fn(module, query, key, value, attention_mask, **kwargs)
    recorded_key, recorded_value = states.keys[module.layer_idx]
    key, value = torch.cat([recorded_key, key], dim=2), torch.cat([recorded_value, value], dim=2)
    part = plan["sliding"] if kwargs.get("sliding_window") is not None else plan["full"]
    return _gather_form(fn, module, query, key, value, plan, part, **kwargs)


class TreeAttentionRegistry(FlashInterfaceViewBase):
    """A plan without attention parts describes plain documents, which the stock interface isolates by itself.
    ``sdpa_flex_sliding`` reads the plan itself."""

    def wrap_flash_interface(self, fn):
        @functools.wraps(fn)
        def with_tree_plan(module, query, key, value, attention_mask, **kwargs):
            plan = kwargs.pop(TREE_ATTENTION_KEY, None)
            if plan is not None and "sparse" in plan:
                # A sparse family's plan carries no flash parts, so a flash layer would run it as one sequence.
                raise ValueError(
                    f"a sparse-attention tree plan reached the flash interface of {type(module).__name__}"
                )
            if plan is not None and PROMPT_STATES_KEY in plan:
                return _prompt_states_attention(fn, module, query, key, value, attention_mask, plan, **kwargs)
            if plan is None or "full" not in plan:
                return fn(module, query, key, value, attention_mask, **kwargs)
            if (stash := plan.get("kv_stash")) is not None:
                # A pipeline chunk: its keys follow the earlier chunks' keys of this layer, which its plan indexes.
                earlier = stash.setdefault(id(module), [])
                earlier.append((key, value))
                if len(earlier) > 1:
                    key = torch.cat([k for k, _ in earlier], dim=2)
                    value = torch.cat([v for _, v in earlier], dim=2)
            if kwargs.get("sliding_window") is not None:
                return _gather_form(fn, module, query, key, value, plan, plan["sliding"], **kwargs)
            if "q_index" in plan["full"]:
                return _split_form(module, query, key, value, plan, **kwargs)
            return _gather_form(fn, module, query, key, value, plan, plan["full"], **kwargs)

        return with_tree_plan


def _tree_conv(conv):
    """A causal convolution that gives each node of a tree row the last tokens of its path as context."""

    @functools.wraps(conv)
    def with_tree_plan(hidden_states, *args, **kwargs):
        plan = kwargs.pop(TREE_ATTENTION_KEY, None)
        if plan is None:
            return conv(hidden_states, *args, **kwargs)
        if PROMPT_STATES_KEY in plan:
            states = plan[PROMPT_STATES_KEY]
            if "conv" not in plan:
                if states.recording:
                    states.record_conv_inputs(hidden_states)
                return conv(hidden_states, *args, **kwargs)
            hidden_states = torch.cat([states.next_conv_inputs(plan), hidden_states], dim=2)
        part = plan["conv"]
        # The CUDA kernel reads seq_idx from channel-last memory only, hence the [B, T, C] view.
        behind = GatherTokens.apply(hidden_states.transpose(1, 2), part["index"], 1).transpose(1, 2)
        out = conv(behind, *args, **{**kwargs, "seq_idx": part["seq_idx"]})
        return out.transpose(1, 2).index_select(1, part["own"]).transpose(1, 2)

    return with_tree_plan


def _install_projection_conv(attention_class: type, projection_class: type, conv: ProjectionConv) -> None:
    """Each node's projection reads the last tokens of its path through its taps, as :func:`_tree_conv` gives a conv."""
    attention_forward, projection_forward = attention_class.forward, projection_class.forward

    @functools.wraps(attention_forward)
    def attention_with_plan(self, *args, **kwargs):
        projection = getattr(self, conv.projection_attr)
        setattr(projection, _PROJECTION_PLAN_ATTR, kwargs.get(TREE_ATTENTION_KEY))
        try:
            return attention_forward(self, *args, **kwargs)
        finally:
            setattr(projection, _PROJECTION_PLAN_ATTR, None)

    @functools.wraps(projection_forward)
    def projection_with_plan(self, hidden_states, *args, **kwargs):
        plan = getattr(self, _PROJECTION_PLAN_ATTR, None)
        if plan is None:
            return projection_forward(self, hidden_states, *args, **kwargs)
        if PROMPT_STATES_KEY in plan or "conv" not in plan:
            raise ValueError(
                f"{projection_class.__name__} convolves along the sequence, and this plan carries no path conv part "
                f"for it (prompt-state and pair-prompt plans do not). Turn the prompt sharing off for this model."
            )
        if any(arg is not None for arg in (*args, *kwargs.values())):
            raise ValueError(
                f"tree attention runs {projection_class.__name__} without a cache or a padding mask, as a tree row "
                f"has neither. Pass use_cache=False and no 2D attention_mask."
            )
        part = plan["conv"]
        behind = GatherTokens.apply(hidden_states, part["index"], 1)
        return tuple(out.index_select(1, part["own"]) for out in conv.forward(self, behind, part["seq_idx"]))

    patch_layer_forward(attention_class, attention_with_plan)
    patch_layer_forward(projection_class, projection_with_plan)


@functools.lru_cache(maxsize=1)
def _host_bounds(bounds: tuple[int, ...]) -> torch.Tensor:
    """Cached, so a one-level plan hands every layer the same objects, which fla's chunk-index cache keys on."""
    return torch.tensor(bounds)


def _prompt_states_recurrence(recurrence, plan, query, key, value, g, beta, kwargs):
    """A recording forward scans as it would and keeps each prompt's end state; a resuming one starts each continuation
    from its prompt's."""
    states = plan[PROMPT_STATES_KEY]
    if "conv" not in plan:
        out = recurrence(query, key, value, g=g, beta=beta, **kwargs)
        if states.recording:
            states.record_scan_state(recurrence, query, key, value, g, beta, kwargs)
        return out
    kwargs = {name: arg for name, arg in kwargs.items() if name not in _RECURRENCE_STATE_ARGS}
    out, _ = recurrence(
        query,
        key,
        value,
        g=g,
        beta=beta,
        initial_state=states.next_initial_state(plan, len(plan["cu_seqlens_host"]) - 1),
        output_final_state=False,
        cu_seqlens=plan["cu_seqlens_q"],
        cu_seqlens_cpu=_host_bounds(plan["cu_seqlens_host"]),
        **kwargs,
    )
    return out, None


def _tree_recurrence(recurrence):
    """A delta-rule scan that runs a tree row one depth at a time, each node from its parent's final state."""

    @functools.wraps(recurrence)
    def with_tree_plan(query, key, value, *, g, beta, **kwargs):
        plan = kwargs.pop(TREE_ATTENTION_KEY, None)
        if plan is None:
            return recurrence(query, key, value, g=g, beta=beta, **kwargs)
        if PROMPT_STATES_KEY in plan:
            return _prompt_states_recurrence(recurrence, plan, query, key, value, g, beta, kwargs)
        kwargs = {name: arg for name, arg in kwargs.items() if name not in _RECURRENCE_STATE_ARGS}
        if kwargs.get(_RECURRENCE_L2NORM_FLAG):
            # Per token, so once over the row is what every depth would compute. The kernel keys a
            # compile on the token count it normalizes, which a depth changes on every call.
            query, key = (_L2Norm.apply(states, _RECURRENCE_L2NORM_EPS) for states in (query, key))
            kwargs[_RECURRENCE_L2NORM_FLAG] = False
        levels, order, restore = plan["levels"], plan["depth_order"], plan["restore"]
        # One permutation per input and a view of it per depth, instead of a gather per depth.
        sizes = [level["cu_seqlens_host"][-1] for level in levels]
        queries, keys, values, gates, betas = (
            _PermuteTokens.apply(states, order, restore, 1).split(sizes, dim=1)
            for states in (query, key, value, g, beta)
        )
        outputs, state = [], None
        for depth, level in enumerate(levels):
            out, state = recurrence(
                queries[depth],
                keys[depth],
                values[depth],
                g=gates[depth],
                beta=betas[depth],
                initial_state=None if state is None else state.index_select(0, level["parent"]),
                output_final_state=depth + 1 < len(levels),
                cu_seqlens=level["cu_seqlens"],
                # Given host bounds, fla skips reading the device copy back, a host sync per depth per layer.
                cu_seqlens_cpu=_host_bounds(level["cu_seqlens_host"]),
                **kwargs,
            )
            outputs.append(out)
        return _PermuteTokens.apply(torch.cat(outputs, dim=1), restore, order, 1), None

    return with_tree_plan


def _prefix_state_scan(part, x, dt, A, B, C, dt_bias, dt_softplus, dt_limit) -> torch.Tensor:
    """What a sequence's scan output lacks for having started from a zero state in place of its prefix's final one:
    ``C_t . exp(A * sum of dt to t) h0`` per head, with ``h0 = sum_s exp(A * sum of dt after s) dt_s B_s x_s`` over the
    prefix, as the scan's own discretization. Exact algebra of the scan, in fp32; added into the scan's output."""
    groups, heads, head_dim = B.shape[2], x.shape[2], x.shape[3]
    prefix, own = part["prefix"], part["own"]

    def take(tensor, at):  # rows of the flat row at ``at``; index_select's backward adds, with no sort
        return tensor[0].index_select(0, at.flatten()).view(*at.shape, *tensor.shape[2:]).float()

    def step(at, real):  # dt as the scan discretizes it, 0 on pads
        rows = take(dt, at) + dt_bias.float()
        rows = F.softplus(rows) if dt_softplus else rows
        return torch.clamp(rows, min=dt_limit[0], max=dt_limit[1]) * real[..., None]

    A = A.float()
    dt_prefix = step(prefix, part["prefix_real"])  # [s, l, h], pads add no time and no input
    after = dt_prefix.sum(1, keepdim=True) - dt_prefix.cumsum(1)
    weight = (torch.exp(A * after) * dt_prefix).view(*prefix.shape, groups, heads // groups)
    x_prefix = take(x, prefix).view(*prefix.shape, groups, heads // groups, head_dim)
    state = torch.einsum("slgq,slgqp,slgn->sgqpn", weight, x_prefix, take(B, prefix))
    decay = torch.exp(A * step(own, part["own_real"]).cumsum(1)) * part["own_real"][..., None]
    term = torch.einsum("stgn,sgqpn->stgqp", take(C, own), state) * decay.view(*own.shape, groups, heads // groups, 1)
    return torch.zeros(x.shape[1:], dtype=torch.float32, device=x.device).index_add(
        0, own.flatten(), term.reshape(-1, heads, head_dim)
    )[None]


def _tree_mamba_scan(scan):
    """A Mamba-2 chunk scan over a prefix plan: each sequence scanned as its own document, then the state its prefix
    leaves carried into it (:func:`_prefix_state_scan`); gradients reach the prefix from every sequence reading it."""

    @functools.wraps(scan)
    def with_tree_plan(hidden_states, dt, A, B, C, *args, **kwargs):
        plan = kwargs.pop(TREE_ATTENTION_KEY, None)
        if plan is None:
            return scan(hidden_states, dt, A, B, C, *args, **kwargs)
        if "prefix_state" not in plan:
            raise ValueError("a Mamba-2 scan reads prefix plans only; this tree plan has no prefix_state part")
        part = plan["prefix_state"]
        out = scan(hidden_states, dt, A, B, C, *args, **{**kwargs, "seq_idx": part["seq_idx"]})
        if "prefix" not in part:
            return out
        with torch.autocast(hidden_states.device.type, enabled=False):
            term = _prefix_state_scan(
                part,
                hidden_states,
                dt,
                A,
                B,
                C,
                kwargs["dt_bias"],
                kwargs["dt_softplus"],
                kwargs["dt_limit"],
            )
        return out + term.to(out.dtype)

    return with_tree_plan


# The recurrence wrapper of each stateful family, by the function it wraps.
_RECURRENCE_WRAPS = {"mamba2_chunk_scan": _tree_mamba_scan}


def register_tree_family(model_type: str, family: TreeFamily) -> None:
    """Idempotent. For a family whose module Halo owns, called from that module, so this module names no family."""
    if TREE_FAMILIES.setdefault(model_type, family) is not family:
        raise ValueError(f"model_type={model_type!r} already has a different tree family registered")


def _require_tree_family(model_config, *, prefix: bool = False) -> TreeFamily:
    """``prefix`` admits the families verified for prefix plans only."""
    model_type = getattr(text_config(model_config), "model_type", None)
    family = None
    if model_type is not None:
        family = TREE_FAMILIES.get(model_type) or (PREFIX_FAMILIES.get(model_type) if prefix else None)
    if family is None:
        raise ValueError(
            f"tree packing is not available for model_type={model_type!r}: only {sorted(TREE_FAMILIES)} "
            f"are verified against every example run alone. A family joins by passing that test."
        )
    return family


def reject_prompt_state_plans(model_config) -> None:
    """Refuse a family whose projection convolves along the sequence: a prompt-state plan carries no conv part for it."""
    family = _require_tree_family(model_config)
    if family.projection_conv is not None:
        raise ValueError(
            f"model_type={getattr(text_config(model_config), 'model_type', None)!r} convolves inside "
            f"{family.projection_conv.projection_attr}, and a prompt-state plan carries no conv part for it."
        )


def _conv_kernel(family: TreeFamily, config) -> int | None:
    if family.stateful is not None:
        return getattr(config, family.stateful.conv_kernel_field)
    return family.projection_conv.kernel(config) if family.projection_conv is not None else None


def resolve_tree_plan_options(model_config, *, prefix: bool = False) -> dict[str, int | bool | None]:
    """The model-dependent arguments of :func:`~halo.models.attention.tree_plan.build_tree_attention_plan`."""
    family, config = _require_tree_family(model_config, prefix=prefix), text_config(model_config)
    return {
        "sliding_window": getattr(config, "sliding_window", None),
        "conv_kernel": _conv_kernel(family, config),
        "sparse_attention": family.sparse is not None,
    }


def _decoder_layer_modules(model, attr: str, of_class: type | None = None) -> list[torch.nn.Module]:
    backbone = backbone_with_layers(base_transformers_model(model))
    layers = decoder_layers(backbone) if backbone is not None else ()
    modules = [getattr(layer, attr) for layer in layers if hasattr(layer, attr)]
    return [module for module in modules if of_class is None or isinstance(module, of_class)]


def resolve_tree_full_form(
    model_config, attn_implementation: str | None, requested: FullAttentionForm | None
) -> FullAttentionForm:
    """``requested``, else ``split`` where its log-sum-exp takes a gradient on this backend, else ``gather``. A sparse
    family's plan has no full-attention part, so it refuses a request, and the ``gather`` it returns goes unread."""
    if _require_tree_family(model_config).sparse is not None:
        if requested is not None:
            raise ValueError(
                f"tree_full_attention={requested!r} picks how full-attention layers read a tree plan, and "
                f"{getattr(text_config(model_config), 'model_type', None)}'s layers attend in their own forward "
                f"instead. Remove it."
            )
        return "gather"
    if requested is not None:
        return requested
    runs_split = attn_implementation == _SPLIT_FORM_IMPLEMENTATION and not uses_fa4_dedicated_head_dim(model_config)
    return "split" if runs_split else "gather"


def reject_unsupported_tree_attention(
    model_config,
    attn_implementation: str | None,
    full_form: FullAttentionForm,
    lora_target_modules: str | list[str] | None = None,
    quantization_config=None,
    *,
    prefix: bool = False,
) -> None:
    """Refuse what tree attention cannot run, from the config alone, so a run checks before the load. A family with
    key-selecting softmax layers attends in its own forward on any backend, so what is refused there is what that
    forward would skip or misread: training-time dropout, an adapter on the folded projection, a quantized one."""
    family = _require_tree_family(model_config, prefix=prefix)
    if family.sparse is None:
        if attn_implementation not in family.attn_implementations:
            raise ValueError(
                f"tree packing is verified on {list(family.attn_implementations)} for model_type="
                f"{getattr(text_config(model_config), 'model_type', None)!r}, but this model resolved to "
                f"attn_implementation={attn_implementation!r}. Set attn_implementation to one of them."
            )
        if full_form == "split" and attn_implementation != _SPLIT_FORM_IMPLEMENTATION:
            raise ValueError(
                f"tree_full_attention='split' reads the attention kernel's log-sum-exp, which only "
                f"{_SPLIT_FORM_IMPLEMENTATION} returns with a gradient; this model resolved to "
                f"{attn_implementation!r}. Set tree_full_attention: gather."
            )
        if full_form == "split" and uses_fa4_dedicated_head_dim(model_config):
            raise ValueError(
                f"tree_full_attention='split' backpropagates through the attention kernel's log-sum-exp, and "
                f"{_SPLIT_FORM_IMPLEMENTATION}'s head_dim-{FA4_DEDICATED_HEAD_DIM} kernel, which this model's "
                f"heads run, takes no gradient for it. Set tree_full_attention: gather."
            )
    if family.stateful is not None:
        require_linear_attention_kernels(
            getattr(text_config(model_config), "model_type", None),
            "tree_packing",
            conv_only=family.stateful.recurrence is None,
        )
    if family.sparse is not None:
        reject_unfoldable_tree_options(model_config, lora_target_modules, quantization_config)


def install_tree_attention(model, full_form: FullAttentionForm, *, prefix: bool = False) -> None:
    """Idempotent. A plan reaching a stock interface is dropped without a word and the row runs as one causal sequence,
    so anything leaving the plan unread is refused, such as a remote-code class of the same model type."""
    reject_unsupported_tree_attention(
        model.config, effective_attn_implementation(model.config), full_form, prefix=prefix
    )
    family = _require_tree_family(model.config, prefix=prefix)
    module = family.module
    attentions = _decoder_layer_modules(model, family.attention_attr)
    if family.attention_attr != "self_attn":  # a block's one mixer slot, which holds the other mixers too
        attentions = [layer for layer in attentions if type(layer).__name__.endswith("Attention")]
    foreign = sorted({type(layer).__module__ for layer in attentions} - {module.__name__})
    if foreign or not attentions:
        raise ValueError(
            f"tree packing installs on {module.__name__}, but this model's attention layers come from "
            f"{foreign or 'no self_attn module'}: its tree plan would never be read. Load the native "
            f"transformers class for this model type."
        )
    if isinstance(module.ALL_ATTENTION_FUNCTIONS, TreeAttentionRegistry):
        return
    module.ALL_ATTENTION_FUNCTIONS = TreeAttentionRegistry(module.ALL_ATTENTION_FUNCTIONS)
    if family.stateful is not None:
        setattr(module, family.stateful.conv, _tree_conv(getattr(module, family.stateful.conv)))
        if (recurrence := family.stateful.recurrence) is not None:
            wrap = _RECURRENCE_WRAPS.get(recurrence, _tree_recurrence)
            setattr(module, recurrence, wrap(getattr(module, recurrence)))
    if family.sparse is not None:
        patch_layer_forward(family.sparse, tree_sparse_forward(family.sparse.forward))
    if family.projection_conv is not None:
        attr = family.projection_conv.projection_attr
        for attention_class, projection_class in {(type(layer), type(getattr(layer, attr))) for layer in attentions}:
            _install_projection_conv(attention_class, projection_class, family.projection_conv)
    if is_global_main_process():
        full_layers = f"{family.sparse.__name__} selects on each path" if family.sparse else full_form
        logger.info(f"Installed tree attention on {module.__name__} (full layers: {full_layers})")


def _on_device(plan, device: torch.device):
    if isinstance(plan, dict):
        return {name: _on_device(part, device) for name, part in plan.items()}
    if isinstance(plan, list):
        return [_on_device(part, device) for part in plan]
    return plan.to(device) if torch.is_tensor(plan) else plan


def _warmup_plan(
    depth: int, device: torch.device, *, full_form: FullAttentionForm, conv_kernel: int | None = None
) -> dict:
    """Two root-to-leaf chains ``depth`` nodes deep, so every kernel compiles against a real ``cu_seqlens``; nodes are
    long enough to land on the tiles a training row uses."""
    lengths = np.full(2 * depth, WARMUP_MIN_SEQ_LEN)
    parents = np.array([-1 if node % depth == 0 else node - 1 for node in range(2 * depth)])
    table = NodeTable(starts=np.cumsum(lengths) - lengths, lengths=lengths, parents=parents)
    plan = build_tree_attention_plan(table, sliding_window=None, full_form=full_form, conv_kernel=conv_kernel)
    return _on_device(plan, device)


def warm_split_form_kernels(model_config, *, dtype: torch.dtype) -> None:
    """Compiles what the split form adds: a non-causal pass and a backward that takes a log-sum-exp gradient."""
    device = torch.device("cuda", torch.cuda.current_device())
    config = text_config(model_config)
    heads, kv_heads = config.num_attention_heads, resolve_num_key_value_heads(model_config)
    head_dim = resolve_head_dim(model_config)
    plan = _warmup_plan(_SPLIT_WARMUP_DEPTH, device, full_form="split")
    tokens = int(plan["cu_seqlens_q"][-1])
    query, key, value = (
        torch.randn(1, n, tokens, head_dim, device=device, dtype=dtype, requires_grad=True)
        for n in (heads, kv_heads, kv_heads)
    )
    sinks = torch.randn(heads, device=device, dtype=dtype) if uses_gpt_oss_sinks(model_config) else None
    out, _ = _split_form(SimpleNamespace(config=config), query, key, value, plan, scaling=head_dim**-0.5, s_aux=sinks)
    out.sum().backward()
    torch.cuda.synchronize()


def warm_recurrent_mixer_kernels(model, *, dtype: torch.dtype) -> None:
    """Compiles the recurrence kernels that take and return a state. A no-op for a family without one."""
    stateful = _require_tree_family(model.config).stateful
    if stateful is None or stateful.recurrence is None:
        return
    config = text_config(model.config)
    mixer = copy.deepcopy(_decoder_layer_modules(model, stateful.layer_attr, stateful.mixer_class)[0]).to(dtype)
    device = next(mixer.parameters()).device
    plan = _warmup_plan(
        _RECURRENCE_WARMUP_DEPTH, device, full_form="gather", conv_kernel=getattr(config, stateful.conv_kernel_field)
    )
    tokens = int(plan["cu_seqlens_q"][-1])
    hidden_states = torch.randn(1, tokens, config.hidden_size, device=device, dtype=dtype, requires_grad=True)
    mixer(hidden_states=hidden_states, **{TREE_ATTENTION_KEY: plan}).sum().backward()
    torch.cuda.synchronize()


def warm_tree_kernels(model, *, dtype: torch.dtype, full_form: FullAttentionForm) -> None:
    """Rank-local, best-effort. Left to the first batch that holds a branch, each compile stalls that rank alone, so
    the caller runs this on every rank behind one fence."""
    try:
        implementation = effective_attn_implementation(model.config)
        if implementation is not None and (warm := tree_kernel_warmups.get(implementation)) is not None:
            warm(model, dtype=dtype)
        elif _require_tree_family(model.config).sparse is None:
            if full_form == "split":
                warm_split_form_kernels(model.config, dtype=dtype)
            else:
                warm_fa4_kernels(model, dtype=dtype, behind_prefix=True)
        warm_recurrent_mixer_kernels(model, dtype=dtype)
        if _fuses_key_value_gather(model.config):
            warm_token_gather_kernels(torch.device("cuda", torch.cuda.current_device()), dtype)
        if is_global_main_process():
            logger.info(f"Tree attention kernel warmup done (full layers: {full_form}, dtype={dtype})")
    except Exception as e:
        # On every rank, as the skip is rank-local and a rank without the warm-up stalls later.
        logger.warning(f"Tree attention kernel warmup skipped (non-fatal): {type(e).__name__}: {e}")
