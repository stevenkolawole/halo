"""Gemma 4's text decoder layer: each output norm and the add after it compiled as one function, a compiled rotary
embedding, and, unless ``HALO_GEMMA_DENSE_OVERLAP=0``, the dense MLP on a side stream beside the experts' exchange. With
the run's layer graphs (:class:`~halo.models.compiled_layers.LayerGraphRun`), a training row padded to a token bucket
replays each decoder layer, DeepEP's exchange included, as one CUDA graph forward and backward; a layer that cannot
replay runs its regions before the exchange as graphs at the bucket."""

import functools
import logging
import weakref
from collections import Counter
from typing import cast

import torch
import torch.nn as nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.gemma4 import modeling_gemma4

from halo.env import env_flag
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.compiled_layers import layer_graph_run, register_compiled_layer_glue
from halo.models.families.gemma4_router import apply_gemma4_router_tail
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.introspection.param_roles import is_storage_fixed
from halo.models.moe.balancing import (
    current_expert_load_token_weights,
    expert_load_token_weights,
    no_cpu_sync_dispatch,
    resolve_unrouted_tokens,
    unrouted_tokens,
)
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_multi_rank_run

logger = logging.getLogger(__name__)

_LAYER = modeling_gemma4.Gemma4TextDecoderLayer

UPSTREAM_LAYER_FORWARD = _LAYER.forward
UPSTREAM_ROTARY = modeling_gemma4.apply_rotary_pos_emb

dense_overlap_enabled = env_flag("HALO_GEMMA_DENSE_OVERLAP", default=True)
_dense_streams: dict[int, torch.cuda.Stream] = {}


def _norm_add(norm: nn.Module, hidden: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    return residual + norm(hidden)


def _norm_sum(first: nn.Module, dense: torch.Tensor, second: nn.Module, experts: torch.Tensor) -> torch.Tensor:
    return first(dense) + second(experts)


_compiled_norm_add = torch.compile(_norm_add, dynamic=True)
_compiled_norm_sum = torch.compile(_norm_sum, dynamic=True)
_compiled_rotary = torch.compile(UPSTREAM_ROTARY, dynamic=True)


def _qkv(attn: nn.Module, norm: nn.Module, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """The attention's input side as upstream runs it: input norm, projections, q/k/v norms, rotary, head-major."""
    hidden = norm(hidden)
    shape = (*hidden.shape[:-1], -1, attn.head_dim)
    query = UPSTREAM_ROTARY(attn.q_norm(attn.q_proj(hidden).view(shape)), cos, sin, unsqueeze_dim=2).transpose(1, 2)
    key = attn.k_proj(hidden).view(shape)
    value = attn.v_proj(hidden).view(shape) if attn.v_proj is not None else key
    key = UPSTREAM_ROTARY(attn.k_norm(key), cos, sin, unsqueeze_dim=2).transpose(1, 2)
    return query, key, attn.v_norm(value).transpose(1, 2)


def _out_norm_add(attn: nn.Module, norm: nn.Module, attended: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    return residual + norm(attn.o_proj(attended.reshape(*residual.shape[:-1], -1)))


def _dense(norm: nn.Module, mlp: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    return mlp(norm(hidden))


def _dense_traced(norm: nn.Module, mlp: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    """The dense MLP as upstream writes it, so Inductor fuses the activation and multiply itself: the toolkit's fused
    GLU (a Triton autograd function) breaks the compiled graph, and every frame after the break recompiles per shape
    until Dynamo's limit sends it back to eager (gemma_stack_resident8 region_a_1, 11 Dec)."""
    hidden = norm(hidden)
    return mlp.down_proj(mlp.act_fn(mlp.gate_proj(hidden)) * mlp.up_proj(hidden))


def _norm(norm: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    return norm(hidden)


def _compiled_attention_block(attn, in_norm, out_norm, hidden, cos, sin, *, call):
    """:func:`_attention_block` with the Inductor-fused glue the eager layer runs, for the layer graph's capture."""
    attended, _ = call(attn, *_compiled_qkv(attn, in_norm, hidden, cos, sin))
    return _compiled_out_norm_add(attn, out_norm, attended, hidden)


def _layer_body(layer, hidden, cos, sin, *context, call, present):
    """The whole decoder layer on one fixed-shape plan, as :func:`_layer_forward` runs it without a cache or the dense
    side stream. ``context``: the per-layer input and the step's pad mask and expert-load weights, those ``present``
    names, passed in so that a replay reads this step's and not the capture's."""
    given = iter(context)
    per_layer_input, unrouted, load = (next(given) if here else None for here in present)
    with unrouted_tokens(unrouted), expert_load_token_weights(load):
        # The glue runs as the eager layer runs it, compiled: captured unfused it cost about 8 ms a step more
        # elementwise work than it saved (layer_graph3, 2 H200).
        hidden = _compiled_attention_block(
            layer.self_attn, layer.input_layernorm, layer.post_attention_layernorm, hidden, cos, sin, call=call
        )
        residual = hidden
        out = _compiled_dense(layer.pre_feedforward_layernorm, layer.mlp, residual)
        if layer.enable_moe_block:
            flat = residual.reshape(-1, residual.shape[-1])
            _, weights, index = layer.router(flat)
            experts = layer.experts(_compiled_norm(layer.pre_feedforward_layernorm_2, flat), index, weights)
            out = _compiled_norm_sum(
                layer.post_feedforward_layernorm_1,
                out,
                layer.post_feedforward_layernorm_2,
                experts.reshape(residual.shape),
            )
        hidden = _compiled_norm_add(layer.post_feedforward_layernorm, out, residual)
        if per_layer_input is not None:
            gated = layer.act_fn(layer.per_layer_input_gate(hidden)) * per_layer_input
            hidden = hidden + layer.post_per_layer_input_norm(layer.per_layer_projection(gated))
        return hidden * layer.layer_scalar


_compiled_qkv = torch.compile(_qkv, dynamic=True)
_compiled_out_norm_add = torch.compile(_out_norm_add, dynamic=True)
_compiled_dense = torch.compile(_dense_traced, dynamic=True)
_compiled_norm = torch.compile(_norm, dynamic=True)


def token_bucket() -> tuple[int, ...] | None:
    """The token counts a training step's flattened row is padded to (the smallest that holds it), whose layers replay
    as CUDA graphs, or ``None`` without layer graphs. A row longer than the largest runs unpadded and eager."""
    return layer_graph_run().buckets or None


class _Region(nn.Module):
    """One region of one layer as a function of its tensors, with its weights registered here so that
    ``functional_call`` can pass them in as graph inputs: a graph reads every weight from a static copy, which the
    replay refreshes when FSDP has gathered the weight elsewhere."""

    def __init__(self, fn, modules: tuple[nn.Module, ...], owners: tuple[nn.Module | None, ...]):
        super().__init__()
        self.fn, self.callees = fn, modules
        self.owners = nn.ModuleList([owner for owner in owners if owner is not None])

    def forward(self, *tensors: torch.Tensor):
        return self.fn(*self.callees, *tensors)


# Per region: its function, the modules it is called with, the modules whose weights it reads, and which of its tensors
# take a gradient (the rotary tables do not).
_REGIONS = {
    "qkv": (
        _qkv,
        lambda layer: (layer.self_attn, layer.input_layernorm),
        lambda layer: (
            layer.input_layernorm,
            *(getattr(layer.self_attn, n) for n in ("q_proj", "k_proj", "v_proj", "q_norm", "k_norm", "v_norm")),
        ),
        (True, False, False),
    ),
    "out": (
        _out_norm_add,
        lambda layer: (layer.self_attn, layer.post_attention_layernorm),
        lambda layer: (layer.self_attn.o_proj, layer.post_attention_layernorm),
        (True, True),
    ),
    "dense": (
        _dense_traced,
        lambda layer: (layer.pre_feedforward_layernorm, layer.mlp),
        lambda layer: (layer.pre_feedforward_layernorm, layer.mlp),
        (True,),
    ),
    "norm": (
        _norm,
        lambda layer: (layer.pre_feedforward_layernorm_2,),
        lambda layer: (layer.pre_feedforward_layernorm_2,),
        (True,),
    ),
    "layer": (_layer_body, lambda layer: (layer,), lambda layer: (layer,), (True,)),
}
# Calls replayed, graphs captured, weights copied in because FSDP moved them, and eager calls by reason.
region_graph_stats: Counter[str] = Counter()
_graphs: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


class _Statics(list):
    """A capture's static weights, in the order of its region's parameters; ``in_place[i]``: weight ``i`` is the
    parameter itself, read at its own address, rather than a copy the replay refreshes. ``lent[i]``: the address of the
    gradient buffer weight ``i``'s ``.grad`` took by alias."""

    def __init__(self):
        super().__init__()
        self.in_place: tuple[bool, ...] = ()
        self.lent: dict[int, int] = {}


def _static_weights(region: nn.Module) -> _Statics:
    """The capture's weights: the parameters whose storage is fixed are aliased, the rest cloned."""
    owner = {id(p): m for m in region.owners.modules() for p in m.parameters(recurse=False)}
    statics, kept = _Statics(), []
    for param in region.owners.parameters():
        alias = is_storage_fixed(param, owner[id(param)])
        statics.append((param.detach() if alias else param.detach().clone()).requires_grad_(param.requires_grad))
        kept.append(alias)
    statics.in_place = tuple(kept)
    return statics


class _OwnGradients(torch.autograd.Function):
    """The weights copied into the graph's static copies in one launch, so the replay copies none of them; a weight
    read in place passes through as itself (the replay sees its own address and copies nothing). Gradients leave the
    backward graph's buffers, which its next replay overwrites: copied out, or for a weight read in place handed over by
    alias and recorded, for ``_UnaliasGradients`` to copy only a ``.grad`` still holding one then."""

    @staticmethod
    def forward(ctx, statics: _Statics, *weights: torch.Tensor):
        kept = statics.in_place
        copied = [(s, w) for s, w, k in zip(statics, weights, kept, strict=True) if not k]
        if copied:
            torch._foreach_copy_([s for s, _ in copied], [w for _, w in copied])
        ctx.statics, ctx.weights = statics, weights
        region_graph_stats["weights copied"] += len(copied)
        region_graph_stats["weights read in place"] += len(weights) - len(copied)
        return tuple(w.view_as(w) if k else s.view_as(s) for s, w, k in zip(statics, weights, kept, strict=True))

    @staticmethod
    def backward(ctx, *grads: torch.Tensor):
        statics = ctx.statics
        kept = statics.in_place
        for index, (grad, weight, alias) in enumerate(zip(grads, ctx.weights, kept, strict=True)):
            if alias and grad is not None and weight.grad is None:  # autograd's accumulation takes the buffer itself
                statics.lent[index] = grad.data_ptr()
        # A weight FSDP gathers hands its gradient to FSDP's hooks, which may keep it past ``.grad``: copied out.
        present = [g for g, alias in zip(grads, kept, strict=True) if g is not None and not alias]
        copies = iter(torch._foreach_add(present, 0) if present else ())
        region_graph_stats["gradients copied"] += len(present)
        return (None, *(g if g is None or alias else next(copies) for g, alias in zip(grads, kept, strict=True)))


class _UnaliasGradients(torch.autograd.Function):
    """Identity on a replay's outputs whose backward runs just before the graph's: a ``.grad`` that still aliases a
    gradient buffer (a later micro-batch of the step, or a ``.grad`` zeroed in place) is copied out before the replay
    overwrites the buffer."""

    @staticmethod
    def forward(ctx, statics: _Statics, weights: tuple[torch.Tensor, ...], *outputs: torch.Tensor):
        ctx.statics, ctx.weights = statics, weights
        return tuple(o.view_as(o) for o in outputs)

    @staticmethod
    def backward(ctx, *grads: torch.Tensor):
        lent = ctx.statics.lent
        for index, address in list(lent.items()):
            weight = ctx.weights[index]
            if weight.grad is not None and weight.grad.data_ptr() == address:
                weight.grad = weight.grad.clone()
                region_graph_stats["gradients copied"] += 1
            del lent[index]
        return (None, None, *grads)


def _replay(graphed, statics: _Statics, weights: list[torch.Tensor], *tensors: torch.Tensor):
    """One replay of ``graphed`` on ``tensors`` with the region's weights."""
    out = graphed(*tensors, *_OwnGradients.apply(statics, *weights))
    if not torch.is_grad_enabled():
        return out
    outs = _UnaliasGradients.apply(statics, tuple(weights), *(out if isinstance(out, tuple) else (out,)))
    return outs if isinstance(out, tuple) else outs[0]


def _graph_region(run, sample_args: tuple[torch.Tensor, ...], pool):
    return torch.cuda.make_graphed_callables(run, sample_args, allow_unused_input=True, pool=pool)


def _new_pool():
    return torch.cuda.graph_pool_handle()


# Per layer and region: one memory pool and one set of static weights for the captures at every bucket. A step replays
# one bucket, and nothing a capture holds between replays is read across steps (inputs are copied in, gradients cloned
# out), so the buckets' graphs can share the pool's working memory.
_shared: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _capture(layer: nn.Module, name: str, tensors: tuple[torch.Tensor, ...], call=None, **bound):
    fn, modules, owners, takes_grad = _REGIONS[name]
    region = _Region(fn if call is None else functools.partial(fn, call=call, **bound), modules(layer), owners(layer))
    names = [f"owners.{n}" for n, _ in region.owners.named_parameters()]
    count = len(tensors)

    def run(*args):
        return torch.func.functional_call(region, dict(zip(names, args[count:], strict=True)), args[:count])

    per_layer = _shared.setdefault(layer, {})
    if name not in per_layer:
        per_layer[name] = (_new_pool(), _static_weights(region))
    pool, weights = per_layer[name]
    # Captured on the first call, which under checkpointing runs without grad; the graph is the training one.
    # The whole layer's optional inputs take a gradient as they arrive: the per-layer input does, the pad mask not.
    takes_grad = takes_grad + tuple(t.requires_grad for t in tensors[len(takes_grad) :])
    samples = [t.detach().clone().requires_grad_(grad) for t, grad in zip(tensors, takes_grad, strict=True)]
    reserved = torch.cuda.memory_reserved() if tensors[0].is_cuda else 0
    logger.info("Gemma 4 region graphs: capturing %s at %s", name, tuple(tensors[0].shape))
    with torch.enable_grad():
        graphed = _graph_region(run, (*samples, *weights), pool)
    if tensors[0].is_cuda:
        region_graph_stats["capture reserved bytes"] += torch.cuda.memory_reserved() - reserved
    region_graph_stats["captures"] += 1
    return region, graphed, weights


def release_region_graphs(names: frozenset[str] | None = None) -> None:
    """Drops the captures of regions ``names`` (all for ``None``) on every layer, with their pools once none is left, so
    their memory returns to the allocator."""
    for layer in list(_graphs.keys()):
        entries = _graphs[layer]
        for entry in [entry for entry in entries if names is None or entry[0] in names]:
            del entries[entry]
            region_graph_stats["captures released"] += 1
        held = {entry[0] for entry in entries}
        for name in [name for name in _shared.get(layer, {}) if name not in held]:
            del _shared[layer][name]
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _region(layer: nn.Module, name: str, *tensors: torch.Tensor):
    """Region ``name`` of ``layer`` on ``tensors``, at a token bucket: a graph replay, or eager off the buckets."""
    fn, modules, _, _ = _REGIONS[name]
    buckets = token_bucket() or ()
    # Every region's last tensor is token-major: the hidden states, the residual or the rotary table.
    tokens = tensors[-1].shape[:-1].numel()
    if tokens not in buckets:
        reason = f"eager: {tokens} tokens, buckets {buckets}"
        if not region_graph_stats[reason]:
            logger.warning("Gemma 4 region graphs: %s", reason)
        region_graph_stats[reason] += 1
        return fn(*modules(layer), *tensors)
    per_layer = _graphs.setdefault(layer, {})
    entry = (name, tokens)
    if entry not in per_layer:
        per_layer[entry] = _capture(layer, name, tensors)
    region, graphed, static_weights = per_layer[entry]
    weights = list(region.owners.parameters())
    region_graph_stats["replays"] += 1
    return _replay(graphed, static_weights, weights, *tensors)


def _plan_signature(plan) -> tuple:
    if isinstance(plan, dict):
        return tuple((name, _plan_signature(part)) for name, part in sorted(plan.items()))
    if isinstance(plan, list):
        return tuple(_plan_signature(part) for part in plan)
    return (tuple(plan.shape), plan.dtype) if torch.is_tensor(plan) else plan


def _clone_plan(plan):
    if isinstance(plan, dict):
        return {name: _clone_plan(part) for name, part in plan.items()}
    if isinstance(plan, list):
        return [_clone_plan(part) for part in plan]
    return plan.clone() if torch.is_tensor(plan) else plan


def _refill_plan(static, plan) -> None:
    for name, part in plan.items() if isinstance(plan, dict) else enumerate(plan):
        if isinstance(part, dict | list):
            _refill_plan(static[name], part)
        elif torch.is_tensor(part):
            static[name].copy_(part)


class _StaticPlans:
    """One plan per fixed shape at fixed addresses, which the captured attention calls read: the step's plan is copied
    into it once, at the first layer that reads it."""

    def __init__(self):
        self.by_shape: dict[tuple, dict] = {}
        self.source: dict | None = None  # held, so a later step's plan cannot reuse its id

    def get(self, plan: dict) -> tuple[dict, tuple]:
        signature = _plan_signature(plan)
        static = self.by_shape.get(signature)
        if static is None:
            static = self.by_shape[signature] = cast(dict, _clone_plan(plan))
            region_graph_stats["plan shapes"] += 1
        elif plan is not self.source:
            _refill_plan(static, plan)
        self.source = plan
        return static, signature


static_plans = _StaticPlans()


def _plan_is_static(self, kwargs) -> bool:
    """Whether the attention call can be captured: the bucket's plan has fixed shapes and nothing else the call reads is
    a tensor (a call with a tree plan reads it in place of ``attention_mask``)."""
    plan = kwargs.get(TREE_ATTENTION_KEY)
    extra = {name: value for name, value in kwargs.items() if name not in (TREE_ATTENTION_KEY, "position_ids")}
    return (
        isinstance(plan, dict)
        and bool(plan.get("fixed_shape"))
        and not any(torch.is_tensor(value) for value in extra.values())
        and not (self.self_attn.training and self.self_attn.attention_dropout)
    )


def _static_call(self, kwargs):
    """The attention call on the static plan of this step's plan shape, and that shape's signature."""
    static, signature = static_plans.get(kwargs[TREE_ATTENTION_KEY])
    extra = {name: value for name, value in kwargs.items() if name not in (TREE_ATTENTION_KEY, "position_ids")}
    attn = self.self_attn
    interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        attn.config._attn_implementation, modeling_gemma4.eager_attention_forward
    )
    call = functools.partial(
        _call_attention, interface, {**extra, TREE_ATTENTION_KEY: static}, attn.scaling, attn.sliding_window
    )
    return call, signature


class _LayerGraphStep:
    """What every rank agreed at the first decoder layer of a step's forward: whether every rank's row sits at a bucket
    with a fixed plan, and whether this step captures. A capture runs DeepEP's exchange in its warmup and capture
    passes, so it happens on every rank at once: every graphed layer captures again on a capture step, also where it
    already holds the key, and only on such a step. A rank that met a layer without its capture asks for the next one."""

    def __init__(self):
        self.eligible = self.capture = self.missed = False
        self.seen: set = set()
        self.reserved_at_capture = 0  # region_graph_stats["capture reserved bytes"] when the last capture step began

    def agree(self, eligible: bool, key) -> None:
        need = eligible and (self.missed or key not in self.seen)
        # A capture step after the first may not fit: it needs about what the last one reserved. The pools at expert
        # parallel 8 are 65 to 76 GiB (gemma_lg2b8), so without this a new key runs the card out of memory mid-run.
        cost = region_graph_stats["capture reserved bytes"] - self.reserved_at_capture
        tight = need and cost > 0 and _free_bytes() < 1.1 * cost
        # COLLECTIVE across the world (the EP group's ranks), once per step: one small all-reduce.
        values = [int(need), int(not eligible), int(tight)]
        reduce_max = layer_graph_run().reduce_max
        if reduce_max is None and is_multi_rank_run():
            raise RuntimeError(
                "Gemma 4 layer graphs agree across ranks; the trainer must set LayerGraphRun.reduce_max"
            )
        any_need, any_ineligible, any_tight = values if reduce_max is None else reduce_max(values)
        # A skipped capture runs the step eager on every rank: a rank that replays while a peer without the key runs
        # eager enters DeepEP's exchange from the graph while the peer waits in the eager layer's capacity all-reduce.
        self.eligible = not any_ineligible and not any_tight
        self.capture = self.eligible and bool(any_need)
        if any_tight and not any_ineligible:
            region_graph_stats["layer captures skipped: no room"] += 1
        self.missed = False
        if self.capture:
            self.seen.add(key)
            self.reserved_at_capture = region_graph_stats["capture reserved bytes"]


def _free_bytes() -> int:
    """Bytes a capture could still take on this card: free on the device plus reserved but unallocated."""
    free, _ = torch.cuda.mem_get_info()
    return free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()


layer_graph_step = _LayerGraphStep()


def _arena(layer: nn.Module):
    """The capacity of the DeepEP buffer the layer's experts exchange through: a capture holds its addresses, so a
    rebuilt buffer voids every layer's capture. ``None`` without one."""
    arena = getattr(
        getattr(getattr(getattr(layer, "experts", None), "dispatcher", None), "backend", None), "_arena", None
    )
    return None if arena is None else (id(arena), arena.capacity)


def _layer_graph_key(self, hidden_states, per_layer_input, kwargs):
    """``(key, context tensors, present)`` of this layer's capture at this step, or ``None`` where it cannot capture."""
    buckets = token_bucket()
    tokens = hidden_states.shape[:-1].numel()
    if buckets is None or tokens not in buckets or not _plan_is_static(self, kwargs):
        return None
    signature = _plan_signature(kwargs[TREE_ATTENTION_KEY])
    context = (per_layer_input, resolve_unrouted_tokens(tokens), current_expert_load_token_weights())
    present = tuple(t is not None for t in context)
    key = (tokens, signature, present)
    return key, tuple(t for t in context if t is not None), present


def _layer_graph_blocker(self) -> str | None:
    """Why this layer runs eager at a bucket: Python state a replay would skip."""
    if not self.training or not torch.is_grad_enabled():
        return "not a training forward"
    if active_recompute_scope() is not None:
        return "checkpointed (its activations would live in the graph's pool anyway)"
    return None


def _graphed_layer(self, hidden_states, per_layer_input, position_embeddings, kwargs) -> torch.Tensor | None:
    """The whole layer replayed as one graph at this step's bucket, after the step's agreement; ``None`` runs it eager."""
    if self.self_attn.layer_idx == 0:
        # Once per step: on the forward's own pass, not on a checkpoint's recompute in the backward.
        scope = active_recompute_scope()
        original = scope is None or not scope.is_recompute
        if self.training and original and (torch.is_grad_enabled() or scope is not None):
            found = _layer_graph_key(self, hidden_states, per_layer_input, kwargs)
            layer_graph_step.agree(found is not None, None if found is None else found[0])
    blocker = _layer_graph_blocker(self)
    found = (
        None
        if blocker is not None or not layer_graph_step.eligible
        else _layer_graph_key(self, hidden_states, per_layer_input, kwargs)
    )
    if found is None:
        reason = f"layer eager: {blocker or 'step outside the buckets'}"
        region_graph_stats[reason] += 1
        return None
    key, context, present = found
    per_layer = _graphs.setdefault(self, {})
    entry = per_layer.get(("layer", *key))
    if entry is not None and entry[3] != _arena(self):
        release_region_graphs(frozenset({"layer"}))
        layer_graph_step.missed, entry = True, None
    if layer_graph_step.capture:
        call, _ = _static_call(self, kwargs)
        cos, sin = position_embeddings
        tensors = (hidden_states, cos, sin, *context)
        region, graphed, weights = _capture(self, "layer", tensors, call, present=present)
        entry = per_layer["layer", *key] = (region, graphed, weights, _arena(self))
        region_graph_stats["layer captures"] += 1
    elif entry is None:
        layer_graph_step.missed = True
        region_graph_stats["layer eager: no capture at this key yet"] += 1
        return None
    else:
        _static_call(self, kwargs)  # refills the static plan the capture reads
    region, graphed, static_weights, _ = entry
    cos, sin = position_embeddings
    region_graph_stats["layer replays"] += 1
    return _replay(graphed, static_weights, list(region.owners.parameters()), hidden_states, cos, sin, *context)


def _call_attention(interface, kwargs, scaling, window, attn, query, key, value):
    return interface(attn, query, key, value, None, dropout=0.0, scaling=scaling, sliding_window=window, **kwargs)


def _region_a_attention(self, hidden_states, position_embeddings, attention_mask, **kwargs):
    """Upstream Gemma4TextAttention.forward for a layer with its own keys and no cache, with the input norm folded in and
    the output projection left to the caller (fused with the norm and residual after it)."""
    attn = self.self_attn
    cos, sin = position_embeddings
    query, key, value = _region(self, "qkv", hidden_states, cos, sin)
    interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        attn.config._attn_implementation, modeling_gemma4.eager_attention_forward
    )
    attended, _ = interface(
        attn,
        query,
        key,
        value,
        attention_mask,
        dropout=attn.attention_dropout if attn.training else 0.0,
        scaling=attn.scaling,
        sliding_window=attn.sliding_window,
        **kwargs,
    )
    return attended


def _region_a_applies(self, cache) -> bool:
    attn = self.self_attn
    return (
        token_bucket() is not None and cache is None and not attn.is_kv_shared_layer and not attn.store_full_length_kv
    )


def _dense_or_region(layer: nn.Module, hidden: torch.Tensor, region_a: bool) -> torch.Tensor:
    return _region(layer, "dense", hidden) if region_a else _dense(layer.pre_feedforward_layernorm, layer.mlp, hidden)


def _dense_stream(device: torch.device) -> torch.cuda.Stream:
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _dense_streams:
        _dense_streams[index] = torch.cuda.Stream(device=index)
    return _dense_streams[index]


def _layer_forward(
    self,
    hidden_states: torch.Tensor,
    per_layer_input: torch.Tensor | None = None,
    shared_kv_states=None,
    position_embeddings: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    **kwargs,
) -> torch.Tensor:
    args = (hidden_states, per_layer_input, shared_kv_states, position_embeddings, attention_mask, position_ids, cache)
    if not _region_a_applies(self, cache):
        return _eager_layer_forward(self, *args, **kwargs)
    # Every rank's dispatches, graphed or not, skip DeepEP's host read: a capture cannot hold it.
    with no_cpu_sync_dispatch():
        graphed = _graphed_layer(
            self, hidden_states, per_layer_input, position_embeddings, {"position_ids": position_ids, **kwargs}
        )
        return graphed if graphed is not None else _eager_layer_forward(self, *args, **kwargs)


def _eager_layer_forward(
    self,
    hidden_states: torch.Tensor,
    per_layer_input: torch.Tensor | None = None,
    shared_kv_states=None,
    position_embeddings: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    **kwargs,
) -> torch.Tensor:
    residual = hidden_states
    region_a = _region_a_applies(self, cache)
    if region_a:
        attended = _region_a_attention(
            self, hidden_states, position_embeddings, attention_mask, position_ids=position_ids, **kwargs
        )
        hidden_states = _region(self, "out", attended, residual)
    else:
        hidden_states, _ = self.self_attn(
            hidden_states=self.input_layernorm(hidden_states),
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            shared_kv_states=shared_kv_states,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
        hidden_states = _compiled_norm_add(self.post_attention_layernorm, hidden_states, residual)

    residual = hidden_states
    side = (
        _dense_stream(residual.device)
        if dense_overlap_enabled and self.enable_moe_block and residual.is_cuda
        else None
    )
    if side is None:
        hidden_states = _dense_or_region(self, residual, region_a)
    else:
        # Launched before the dispatch, whose host wait for the receive counts then leaves the GPU this work to run.
        current = torch.cuda.current_stream()
        side.wait_stream(current)
        with torch.cuda.stream(side):
            hidden_states = _dense_or_region(self, residual, region_a)
    if self.enable_moe_block:
        flat = residual.reshape(-1, residual.shape[-1])
        _, top_k_weights, top_k_index = self.router(flat)
        experts_in = _region(self, "norm", flat) if region_a else _norm(self.pre_feedforward_layernorm_2, flat)
        experts = self.experts(experts_in, top_k_index, top_k_weights)
        if side is not None:
            current.wait_stream(side)
            hidden_states.record_stream(current)
        hidden_states = _compiled_norm_sum(
            self.post_feedforward_layernorm_1,
            hidden_states,
            self.post_feedforward_layernorm_2,
            experts.reshape(residual.shape),
        )
    hidden_states = _compiled_norm_add(self.post_feedforward_layernorm, hidden_states, residual)

    if self.hidden_size_per_layer_input:
        residual = hidden_states
        hidden_states = self.act_fn(self.per_layer_input_gate(hidden_states)) * per_layer_input
        hidden_states = residual + self.post_per_layer_input_norm(self.per_layer_projection(hidden_states))

    hidden_states *= self.layer_scalar
    return hidden_states


def gemma4_glue_compiled() -> bool:
    """Whether Gemma 4's decoder layers run the forward of this module."""
    forward = _LAYER.forward
    while forward is not _layer_forward and (inner := getattr(forward, "__wrapped__", None)) is not None:
        forward = inner
    return forward is _layer_forward


def apply_gemma4_compiled_glue() -> None:
    """Process-wide and idempotent: every Gemma 4 text decoder layer takes the forward above, and every Gemma 4
    attention the compiled rotary."""
    if gemma4_glue_compiled():
        return
    verify_upstream_parameters(
        UPSTREAM_LAYER_FORWARD,
        (
            "self",
            "hidden_states",
            "per_layer_input",
            "shared_kv_states",
            "position_embeddings",
            "attention_mask",
            "position_ids",
            "cache",
            "kwargs",
        ),
        "_layer_forward",
    )
    verify_upstream_parameters(UPSTREAM_ROTARY, ("x", "cos", "sin", "unsqueeze_dim"), "_compiled_rotary")
    patch_layer_forward(_LAYER, _layer_forward)
    if env_flag("HALO_GEMMA_ROUTER_TAIL", default=True):
        apply_gemma4_router_tail()
    modeling_gemma4.apply_rotary_pos_emb = _compiled_rotary


def apply_gemma4_patches() -> None:
    """Process-wide and idempotent: Gemma 4's compiled layers take the forward above once their parts compile."""
    register_compiled_layer_glue(("gemma4_text",), apply_gemma4_compiled_glue)
