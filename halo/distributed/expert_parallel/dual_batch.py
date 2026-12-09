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

import torch

from halo.env import env_flag
from halo.models.gradient_checkpointing import patch_layer_forward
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


def dual_batch_enabled() -> bool:
    return env_flag(SWITCH)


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
    backbone = backbone_with_layers(base_transformers_model(model))
    layers = (decoder_layers(backbone) if backbone is not None else None) or []
    for owner in {_model_class(layer) for layer in layers if hasattr(layer.mlp, "dual_stages")}:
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
        if args:
            raise ValueError(f"{SWITCH}: decoder layers take their arguments by name.")
        if os.environ.get(PROBE) == "plain_halves":
            return _plain_halves(forward, self, hidden_states, dual, **kwargs)
        return dual_layer_forward(self, hidden_states, dual, **kwargs)

    taking.takes_dual_batch = True
    return taking


def _side_stream(device: torch.device) -> torch.cuda.Stream:
    if device.index not in _streams:
        _streams[device.index] = torch.cuda.Stream(device=device)
    return _streams[device.index]


class _Streams:
    """The compute and communication streams of one layer, with events between them; no-ops off CUDA."""

    def __init__(self, device: torch.device):
        self.cuda = device.type == "cuda"
        self.compute = torch.cuda.current_stream(device) if self.cuda else None
        self.comm = (self.compute if env_flag(ONE_STREAM) else _side_stream(device)) if self.cuda else None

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

    a_res, a = attend_and_route(slice(None, n), dual.first, False)
    a_ready = streams.mark("compute")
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
    if streams.cuda:
        streams.compute.wait_stream(streams.comm)
    return torch.cat([a_res + a_out, b_res + b_out], dim=1)


def _plain_halves(forward, layer, hidden_states, dual: DualBatch, *, position_ids=None, position_embeddings=None, **kwargs):
    """The layer's own forward on each half in turn, each with its own attention plan and expert-load weights."""
    n, total = dual.split, hidden_states.shape[1]
    weights = current_expert_load_token_weights()
    outs = []
    for part, own in ((slice(None, n), dual.first), (slice(n, None), dual.second)):
        with expert_load_token_weights(None if weights is None else weights.reshape(-1)[_flat(part, n, total)]):
            out = forward(
                layer,
                hidden_states[:, part],
                position_ids=position_ids[:, part],
                position_embeddings=tuple(t[:, part] for t in position_embeddings),
                **(kwargs | own),
            )
        outs.append(out[0] if isinstance(out, tuple) else out)
    return torch.cat(outs, dim=1)


def _flat(part: slice, n: int, total: int) -> slice:
    """The flat token range of one half of a one-row batch."""
    return slice(0, n) if part.start is None else slice(n, total)
