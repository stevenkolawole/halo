"""Two micro-batches through every expert-parallel decoder layer, so that one's DeepEP exchange runs while the other
computes, as in DeepSeek-V3's DualPipe overlap. Off unless ``HALO_EP_DUAL_BATCH=1``.

The caller forwards one row made of two halves (:func:`flatten_halves`) with a :class:`DualBatch` under
:data:`DUAL_BATCH_KEY`. Each decoder layer then runs, per half: attention and routing (compute), dispatch
(communication), expert products (compute) and combine (communication), in this order:

    compute stream:        A attention+route | B attention+route | A experts | B experts
    communication stream:                    | A dispatch        | B dispatch | A combine, B combine

so that A's dispatch runs beside B's attention, B's dispatch beside A's experts, and A's combine beside B's experts.
The maths of each half is the layer's own; only the rounding of the expert products, which see half the rows, differs.
Autograd runs each backward on its forward's stream, in reverse order of creation, which pairs the backward the same way.
"""

from __future__ import annotations

import contextlib
import functools
import os
from itertools import pairwise

import torch

from halo.env import env_flag
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.moe.balancing import current_expert_load_token_weights, expert_load_token_weights

SWITCH = "HALO_EP_DUAL_BATCH"
# Runs both halves on the compute stream: the same order with no overlap, to tell a stream race from the halves' maths.
ONE_STREAM = "HALO_EP_DUAL_BATCH_ONE_STREAM"
# A diagnosis switch for the loss gap (runs/why/dual_loss_check.md): "plain_halves" runs the layer's own forward on each
# half in turn (no stages, one dispatcher); "one_dispatcher" runs the stages with the first dispatcher for both halves.
PROBE = "HALO_EP_DUAL_BATCH_PROBE"
DUAL_BATCH_KEY = "halo_dual_batch"
_streams: dict[int, torch.cuda.Stream] = {}


def dual_batch_enabled(model: torch.nn.Module | None = None) -> bool:
    """On by default for models whose expert-parallel ``mlp`` runs in stages (gpt-oss), off for the rest, Gemma 4
    included: its halves stopped at step 4 on 8 H200s (DeepEP barrier timeout, gemma_halves8 at 5efe8a0d), so they stay
    off until a run on 8 cards passes. ``HALO_EP_DUAL_BATCH=0`` or ``=1`` overrides."""
    setting = os.environ.get(SWITCH, "").strip()
    if setting:
        return env_flag(SWITCH)
    if model is None:
        return False
    layers = _dual_layers(model)
    return bool(layers) and all(getattr(layer, "mlp", None) is _staged_moe(layer) for layer in layers)


def _dual_layers(model: torch.nn.Module) -> list:
    backbone = backbone_with_layers(base_transformers_model(model))
    layers = (decoder_layers(backbone) if backbone is not None else None) or []
    return [layer for layer in layers if _staged_moe(layer) is not None]


def _staged_moe(layer: torch.nn.Module):
    """The layer's expert-parallel MoE that runs in stages: ``mlp`` (gpt-oss), or ``experts`` beside a dense ``mlp``
    (Gemma 4, whose router sits in the decoder layer)."""
    for name in ("mlp", "experts"):
        module = getattr(layer, name, None)
        if hasattr(module, "dual_stages"):
            return module
    return None


# Decoder layers that took a DualBatch in the current forward: the trainer checks every layer did, so a patch that
# never runs (the dual_loss_check_r7 fault: plain flash on the joined row) raises instead of training the wrong row.
entered = [0]
# Of those, the calls that overlapped one half's exchange with the other's compute (a kept layer, not a checkpointed one).
overlapped = [0]


class DualBatch:
    """Where the second half starts in the row, and each half's own attention arguments (a tree plan or segment
    markers). A plain object, so FSDP's input casting passes it through untouched."""

    def __init__(self, split: int, first: dict, second: dict):
        self.split, self.first, self.second = split, first, second


def flatten_halves(flatten, input_ids, attention_mask, labels, lengths, **options):
    """``flatten(...)`` (:func:`halo.trainers.preference.pair_rows.flatten_pairs`) of the first and second half of the
    pairs, joined into one row of the same kind: positions with logits keep their pair's ``sequence`` in the whole batch.
    ``input_ids`` and ``labels`` hold the chosen rows, then the rejected rows; ``lengths`` one entry per pair."""
    pairs = len(lengths)
    first = pairs // 2
    halves = []
    for start, stop in ((0, first), (first, pairs)):
        own = stop - start
        pick = torch.cat([torch.arange(start, stop), torch.arange(pairs + start, pairs + stop)]).to(input_ids.device)
        row = flatten(input_ids[pick], attention_mask, labels[pick], lengths[start:stop], **options)
        sequence = torch.where(row.sequence < own, row.sequence + start, row.sequence - own + pairs + start)
        halves.append((row, sequence))
    (a, a_sequence), (b, b_sequence) = halves
    split = a.forward_kwargs["input_ids"].shape[1]
    joined = ("input_ids", "position_ids")
    kwargs = {name: torch.cat([a.forward_kwargs[name], b.forward_kwargs[name]], dim=1) for name in joined}
    if "logits_to_keep" in a.forward_kwargs:
        kwargs["logits_to_keep"] = torch.cat(
            [a.forward_kwargs["logits_to_keep"], b.forward_kwargs["logits_to_keep"] + split]
        )
    own = [{k: v for k, v in row.forward_kwargs.items() if k not in (*joined, "logits_to_keep")} for row in (a, b)]
    kwargs[DUAL_BATCH_KEY] = DualBatch(split, *own)
    weights = None if a.prompt_weights is None else torch.cat([a.prompt_weights, b.prompt_weights])
    return type(a)(
        kwargs,
        torch.cat([a.targets, b.targets]),
        torch.cat([a_sequence, b_sequence]),
        torch.cat([a.column, b.column]),
        weights,
    )


def install_dual_batch(model: torch.nn.Module) -> None:
    """Let ``model``'s expert-parallel decoder layers take a :class:`DualBatch`. Idempotent."""
    dual = _dual_layers(model)
    if not dual:
        backbone = backbone_with_layers(base_transformers_model(model))
        kinds = sorted(
            {
                type(getattr(layer, name, None)).__name__
                for layer in (decoder_layers(backbone) or [])
                for name in ("mlp", "experts")
            }
        )
        raise RuntimeError(f"{SWITCH}: no decoder layer's MoE runs in stages (dual_stages); MoE classes: {kinds}")
    # FSDP2 gives a sharded layer a subclass, and transformers' GradientCheckpointingLayer.__init_subclass__ gives that
    # subclass its own forward, which holds the model class's forward of that moment. Patching only the model class
    # then leaves sharded layers on the old forward (dual_loss_check_r7: the halves reached attention as one row), so
    # the layer's own class is patched too.
    for owner in {cls for layer in dual for cls in (_model_class(layer), type(layer))}:
        if not getattr(owner.forward, "takes_dual_batch", False):
            patch_layer_forward(owner, _taking_dual_batch(owner.forward))


def _model_class(layer: torch.nn.Module) -> type:
    """The model's own decoder-layer class, under the subclass FSDP2 gives a sharded module."""
    return next(cls for cls in type(layer).__mro__ if "forward" in vars(cls) and not cls.__name__.startswith("FSDP"))


def _taking_dual_batch(forward):
    @functools.wraps(forward)
    def taking(self, hidden_states, *args, **kwargs):
        dual = kwargs.pop(DUAL_BATCH_KEY, None)
        if dual is None:
            return forward(self, hidden_states, *args, **kwargs)
        gemma4 = hasattr(getattr(self, "experts", None), "dual_stages")
        if gemma4 and len(args) == 1:  # Gemma 4's model passes per_layer_input by position
            kwargs["per_layer_input"], args = args[0], ()
        if args:
            raise ValueError(f"{SWITCH}: decoder layers take their arguments by name.")
        entered[0] += 1
        if isinstance(dual, ChunkedBatch):
            return chunked_layer_forward(self, hidden_states, dual, **kwargs)
        # A checkpointed layer's recompute replays its exchanges by layer, so it runs the halves in turn; a kept layer
        # overlaps them.
        if os.environ.get(PROBE) == "plain_halves" or active_recompute_scope() is not None:
            return _plain_halves(forward, self, hidden_states, dual, **kwargs)
        overlapped[0] += 1
        if gemma4:
            return gemma4_dual_layer_forward(self, hidden_states, dual, **kwargs)
        return dual_layer_forward(self, hidden_states, dual, **kwargs)

    taking.takes_dual_batch = True
    return taking


def _side_stream(device: torch.device) -> torch.cuda.Stream:
    if device.index not in _streams:
        _streams[device.index] = torch.cuda.Stream(device=device)
    return _streams[device.index]


# The halves' compute runs on a CUDA green context that leaves DeepEP's SMs free, so a dispatch or combine beside the
# other half's products starts at once instead of queueing for SMs. HALO_EP_DUAL_BATCH_GREEN=0 keeps the caller's stream.
GREEN = "HALO_EP_DUAL_BATCH_GREEN"
_green: dict[int, torch.cuda.Stream | None] = {}


def _deepep_sms() -> int:
    from halo.distributed.expert_parallel.deepep.settings import DEEPEP_NUM_SMS  # noqa: PLC0415

    if DEEPEP_NUM_SMS:
        return DEEPEP_NUM_SMS
    try:
        import deep_ep  # noqa: PLC0415

        return int(deep_ep.Buffer.num_sms)
    except (ImportError, AttributeError):
        return 20


def _green_stream(device: torch.device) -> torch.cuda.Stream | None:
    if os.environ.get(GREEN, "1").strip() == "0" or env_flag(ONE_STREAM):
        return None
    if device.index not in _green:
        stream = None
        try:
            from torch.cuda import green_contexts  # noqa: PLC0415

            if getattr(green_contexts, "SUPPORTED", False):
                total = torch.cuda.get_device_properties(device).multi_processor_count
                context = green_contexts.GreenContext.create(total - _deepep_sms(), device.index)
                raw = context.Stream()
                stream = torch.cuda.Stream(
                    stream_id=raw.stream_id, device_index=raw.device_index, device_type=raw.device_type
                )
                _green_contexts.append(context)  # the stream lives only as long as its context
        except (ImportError, RuntimeError, AttributeError):
            stream = None
        _green[device.index] = stream
    return _green[device.index]


_green_contexts: list = []


class _Streams:
    """The compute and communication streams of one layer, with events between them; no-ops off CUDA."""

    def __init__(self, device: torch.device):
        self.cuda = device.type == "cuda"
        self.caller = torch.cuda.current_stream(device) if self.cuda else None
        self.compute = (_green_stream(device) or self.caller) if self.cuda else None
        self.comm = (self.compute if env_flag(ONE_STREAM) else _side_stream(device)) if self.cuda else None
        if self.cuda and self.compute is not self.caller:
            self.compute.wait_stream(self.caller)

    def close(self) -> None:
        """The caller's stream waits for both, so the next layer and the loss read finished halves."""
        if self.cuda:
            self.caller.wait_stream(self.compute)
            self.caller.wait_stream(self.comm)

    @contextlib.contextmanager
    def on(self, stream_name: str, after: torch.cuda.Event | None):
        if not self.cuda:
            yield
            return
        stream = getattr(self, stream_name)
        if after is not None:
            stream.wait_event(after)
        with torch.cuda.stream(stream):
            yield

    def mark(self, stream_name: str) -> torch.cuda.Event | None:
        if not self.cuda:
            return None
        event = torch.cuda.Event()
        event.record(getattr(self, stream_name))
        return event

    def hand_over(self, tensors, stream_name: str) -> None:
        """Keep tensors made on one stream from being reused while the other still reads them."""
        if not self.cuda:
            return
        stream = getattr(self, stream_name)
        for tensor in tensors:
            if isinstance(tensor, torch.Tensor) and tensor.is_cuda:
                tensor.record_stream(stream)


def _finish(stages):
    try:
        next(stages)
    except StopIteration as done:
        return done.value
    raise RuntimeError("a dual-batch MoE stage list has more stages than dispatch, compute and combine")


def dual_layer_forward(
    layer,
    hidden_states,
    dual: DualBatch,
    *,
    attention_mask=None,
    position_ids=None,
    position_embeddings=None,
    **kwargs,
):
    """A gpt-oss-style decoder layer (norm, attention, residual, norm, MoE, residual) over both halves."""
    if attention_mask is not None:
        raise ValueError(f"{SWITCH} needs a row without an attention mask: each half carries its own attention plan.")
    n, total = dual.split, hidden_states.shape[1]
    weights = current_expert_load_token_weights()
    streams = _Streams(hidden_states.device)
    mlp = layer.mlp
    mlp.reserve_dual_capacity(max(n, total - n) * hidden_states.shape[0])

    def attend_and_route(part, own, second):
        h = hidden_states[:, part]
        attended, _ = layer.self_attn(
            hidden_states=layer.input_layernorm(h),
            attention_mask=None,
            position_ids=position_ids[:, part],
            position_embeddings=tuple(t[:, part] for t in position_embeddings),
            **(kwargs | own),
        )
        h = h + attended
        stages = mlp.dual_stages(layer.post_attention_layernorm(h), second=second)
        with expert_load_token_weights(None if weights is None else weights.reshape(-1)[_flat(part, n, total)]):
            routed = next(stages)
        streams.hand_over(routed, "comm")
        return h, stages

    streams.hand_over((hidden_states, *position_embeddings), "compute")
    with streams.on("compute", None):  # the green stream when there is one, else the caller's
        a_res, a = attend_and_route(slice(None, n), dual.first, False)
    a_ready = streams.mark("compute")
    with streams.on("compute", None):
        b_res, b = attend_and_route(slice(n, None), dual.second, os.environ.get(PROBE) != "one_dispatcher")
    b_ready = streams.mark("compute")

    with streams.on("comm", a_ready):  # beside B's attention
        streams.hand_over(next(a), "compute")
    a_ready = streams.mark("comm")
    with streams.on("compute", a_ready):
        streams.hand_over(next(a), "comm")
    a_ready = streams.mark("compute")
    with streams.on("comm", b_ready):  # beside A's experts
        streams.hand_over(next(b), "compute")
    b_ready = streams.mark("comm")
    with streams.on("compute", b_ready):
        streams.hand_over(next(b), "comm")
    b_ready = streams.mark("compute")
    with streams.on("comm", a_ready):  # beside B's experts
        a_out = _finish(a)
    with streams.on("comm", b_ready):
        b_out = _finish(b)
    streams.hand_over((a_out, b_out), "compute")
    with streams.on("compute", streams.mark("comm")):
        out = torch.cat([a_res + a_out, b_res + b_out], dim=1)
    streams.close()
    streams.hand_over((out, a_res, b_res, a_out, b_out), "caller")
    return out


def gemma4_dual_layer_forward(
    layer,
    hidden_states,
    dual: DualBatch,
    *,
    per_layer_input=None,
    attention_mask=None,
    position_ids=None,
    position_embeddings=None,
    **kwargs,
):
    """Gemma 4's decoder layer over both halves, in :func:`dual_layer_forward`'s order. Per half the compute stage is
    the input norm, attention, the post-attention norm and residual, the dense MLP and its norm, the router and the
    experts' input norm; then the experts' dispatch, products and combine; then the two output norms summed, the
    post-feedforward norm, the residual and the layer scalar. Each half's maths is the layer's own forward
    (:func:`halo.models.families.gemma4._layer_forward`); only the expert products see half the rows.
    ``attention_mask`` is not read: each half carries its own tree plan, which tree attention reads instead."""
    from halo.models.attention.tree_plan import TREE_ATTENTION_KEY  # noqa: PLC0415
    from halo.models.families.gemma4 import _compiled_norm_add, _compiled_norm_sum  # noqa: PLC0415

    if not (dual.first.get(TREE_ATTENTION_KEY) and dual.second.get(TREE_ATTENTION_KEY)):
        raise ValueError(f"{SWITCH}: each Gemma 4 half needs its own tree plan; the row's mask would join the halves.")
    n, total = dual.split, hidden_states.shape[1]
    weights = current_expert_load_token_weights()
    streams = _Streams(hidden_states.device)
    experts = layer.experts
    if getattr(experts, "top_k", None) is None:  # Gemma 4's EP layer adopts no routing: the router sits in the layer
        experts.top_k = layer.router.config.top_k_experts
    experts.reserve_dual_capacity(max(n, total - n) * hidden_states.shape[0])
    kwargs = {k: v for k, v in kwargs.items() if k != "cache"}

    def attend_and_route(part, own, second):
        residual = hidden_states[:, part]
        attended, _ = layer.self_attn(
            hidden_states=layer.input_layernorm(residual),
            position_embeddings=tuple(t[:, part] for t in position_embeddings),
            attention_mask=None,
            position_ids=position_ids[:, part],
            cache=None,
            **(kwargs | own),
        )
        residual = _compiled_norm_add(layer.post_attention_layernorm, attended, residual)
        dense = layer.mlp(layer.pre_feedforward_layernorm(residual))
        flat = residual.reshape(-1, residual.shape[-1])
        _, top_k_weights, top_k_index = layer.router(flat)
        stages = experts.dual_stages(
            layer.pre_feedforward_layernorm_2(flat), top_k_index, top_k_weights, second=second
        )
        with expert_load_token_weights(None if weights is None else weights.reshape(-1)[_flat(part, n, total)]):
            routed = next(stages)
        streams.hand_over(routed, "comm")
        return residual, dense, stages

    streams.hand_over((hidden_states, *position_embeddings), "compute")
    with streams.on("compute", None):
        a_res, a_dense, a = attend_and_route(slice(None, n), dual.first, False)
    a_ready = streams.mark("compute")
    with streams.on("compute", None):
        b_res, b_dense, b = attend_and_route(slice(n, None), dual.second, True)
    b_ready = streams.mark("compute")

    with streams.on("comm", a_ready):  # beside B's attention
        streams.hand_over(next(a), "compute")
    a_ready = streams.mark("comm")
    with streams.on("compute", a_ready):
        streams.hand_over(next(a), "comm")
    a_ready = streams.mark("compute")
    with streams.on("comm", b_ready):  # beside A's experts
        streams.hand_over(next(b), "compute")
    b_ready = streams.mark("comm")
    with streams.on("compute", b_ready):
        streams.hand_over(next(b), "comm")
    b_ready = streams.mark("compute")
    with streams.on("comm", a_ready):  # beside B's experts
        a_out = _finish(a)
    with streams.on("comm", b_ready):
        b_out = _finish(b)
    streams.hand_over((a_out, b_out), "compute")
    with streams.on("compute", streams.mark("comm")):
        halves = []
        for residual, dense, routed in ((a_res, a_dense, a_out), (b_res, b_dense, b_out)):
            mixed = _compiled_norm_sum(
                layer.post_feedforward_layernorm_1,
                dense,
                layer.post_feedforward_layernorm_2,
                routed.reshape(residual.shape),
            )
            halves.append(_compiled_norm_add(layer.post_feedforward_layernorm, mixed, residual))
        out = torch.cat(halves, dim=1)
        if layer.hidden_size_per_layer_input:  # token-wise, so on the joined row as the layer's own forward runs it
            residual = out
            out = layer.act_fn(layer.per_layer_input_gate(out)) * per_layer_input
            out = residual + layer.post_per_layer_input_norm(layer.per_layer_projection(out))
        out = out * layer.layer_scalar
    streams.close()
    streams.hand_over((out, a_res, b_res, a_out, b_out, a_dense, b_dense), "caller")
    return out


def _plain_halves(
    forward,
    layer,
    hidden_states,
    dual: DualBatch,
    *,
    position_ids=None,
    position_embeddings=None,
    per_layer_input=None,
    **kwargs,
):
    """The layer's own forward on each half in turn, each with its own attention plan and expert-load weights."""
    n, total = dual.split, hidden_states.shape[1]
    weights = current_expert_load_token_weights()
    outs = []
    for part, own in ((slice(None, n), dual.first), (slice(n, None), dual.second)):
        per_token = {} if per_layer_input is None else {"per_layer_input": per_layer_input[:, part]}
        with expert_load_token_weights(None if weights is None else weights.reshape(-1)[_flat(part, n, total)]):
            out = forward(
                layer,
                hidden_states[:, part],
                position_ids=position_ids[:, part],
                position_embeddings=tuple(t[:, part] for t in position_embeddings),
                **(kwargs | per_token | own),
            )
        outs.append(out[0] if isinstance(out, tuple) else out)
    return torch.cat(outs, dim=1)


def _flat(part: slice, n: int, total: int) -> slice:
    """The flat token range of one half of a one-row batch."""
    return slice(0, n) if part.start is None else slice(n, total)


# ---- K chunks pipelined across layers (HALO_EP_CHUNKS=K): runs/why/chunk_pipeline.md ----

CHUNKS = "HALO_EP_CHUNKS"


def chunk_count() -> int:
    return int(os.environ.get(CHUNKS, "0") or 0)


class ChunkedBatch:
    """Where each chunk starts in the row and each chunk's own attention arguments. A plain object, as DualBatch."""

    def __init__(self, bounds: list[int], parts: list[dict]):
        self.bounds, self.parts = bounds, parts


def flatten_chunks(flatten, input_ids, attention_mask, labels, lengths, *, chunks: int, **options):
    """``flatten(...)`` of the whole batch (the shared-prompt row; its tokens, targets and order are kept) with the tree
    plan replaced by ``chunks`` per-chunk plans over equal token counts (:func:`cut_documents`)."""
    from halo.distributed.expert_parallel.chunk_split import build_chunk_plan, cut_documents
    from halo.models.attention.tree import resolve_tree_plan_options
    from halo.models.attention.tree_plan import TREE_ATTENTION_KEY

    row = flatten(input_ids, attention_mask, labels, lengths, **options)
    window = resolve_tree_plan_options(options["config"])["sliding_window"]
    chunked = cut_documents(lengths, input_ids.size(1), chunks)
    stash: dict = {}
    device = input_ids.device
    parts, bounds, position = [], [], 0
    for index in range(chunks):
        plan = build_chunk_plan(chunked, index, sliding_window=window, stash=stash)
        plan = {k: _to(v, device) for k, v in plan.items()}
        parts.append({TREE_ATTENTION_KEY: plan})
        bounds.append(position)
        position += sum(len(piece.tokens) for piece in chunked[index])
    kwargs = {k: v for k, v in row.forward_kwargs.items() if k != TREE_ATTENTION_KEY}
    kwargs[DUAL_BATCH_KEY] = ChunkedBatch(bounds + [position], parts)
    return type(row)(kwargs, row.targets, row.sequence, row.column, row.prompt_weights)


def _to(value, device):
    if isinstance(value, dict) and not value:  # the stash, filled during the forward
        return value
    if isinstance(value, dict):
        return {k: _to(v, device) for k, v in value.items()}
    return value.to(device) if torch.is_tensor(value) else value


def chunked_layer_forward(
    layer,
    hidden_states,
    chunked: ChunkedBatch,
    *,
    attention_mask=None,
    position_ids=None,
    position_embeddings=None,
    **kwargs,
):
    """:func:`dual_layer_forward` over K chunks. Issue order A0, D0, then per chunk c: A_c, E_{c-1}, D_c, C_{c-1}, so
    chunk c-1's experts run beside chunk c's dispatch and its combine beside the next attention. Chunks alternate the two
    dispatchers, whose arenas are then never reused while in flight: chunk c's experts finish before chunk c+2's
    attention starts on the compute stream, and its combine precedes chunk c+2's dispatch on the communication stream."""
    if attention_mask is not None:
        raise ValueError(f"{CHUNKS} needs a row without an attention mask: each chunk carries its own attention plan.")
    bounds, total = chunked.bounds, hidden_states.shape[1]
    weights = current_expert_load_token_weights()
    streams = _Streams(hidden_states.device)
    mlp = layer.mlp
    mlp.reserve_dual_capacity(max(b - a for a, b in pairwise(bounds)) * hidden_states.shape[0])
    k = len(chunked.parts)
    residual, stages, ready = [None] * k, [None] * k, [None] * k
    outs = [None] * k

    def attend_and_route(c):
        part = slice(bounds[c], bounds[c + 1])
        h = hidden_states[:, part]
        attended, _ = layer.self_attn(
            hidden_states=layer.input_layernorm(h),
            attention_mask=None,
            position_ids=position_ids[:, part],
            position_embeddings=tuple(t[:, part] for t in position_embeddings),
            **(kwargs | chunked.parts[c]),
        )
        h = h + attended
        gen = mlp.dual_stages(layer.post_attention_layernorm(h), second=bool(c % 2))
        token_weights = None if weights is None else weights.reshape(-1)[bounds[c] : bounds[c + 1]]
        with expert_load_token_weights(token_weights):
            routed = next(gen)
        streams.hand_over(routed, "comm")
        residual[c], stages[c] = h, gen
        ready[c] = streams.mark("compute")

    def dispatch(c):
        with streams.on("comm", ready[c]):
            streams.hand_over(next(stages[c]), "compute")
        ready[c] = streams.mark("comm")

    def experts(c):
        with streams.on("compute", ready[c]):
            streams.hand_over(next(stages[c]), "comm")
        ready[c] = streams.mark("compute")

    def combine(c):
        with streams.on("comm", ready[c]):
            outs[c] = _finish(stages[c])

    attend_and_route(0)
    dispatch(0)
    for c in range(1, k):
        attend_and_route(c)
        experts(c - 1)
        dispatch(c)
        combine(c - 1)
    experts(k - 1)
    combine(k - 1)
    streams.hand_over(outs, "compute")
    if streams.cuda:
        streams.compute.wait_stream(streams.comm)
    return torch.cat([residual[c] + outs[c] for c in range(k)], dim=1)
