"""KTO's reference passes over a flattened row padded to a fixed bucket, and their replay from one CUDA graph per bucket.
The padding is a tail of extra documents, so the real tokens, which come first and are read causally, keep their values;
the tail is sized so every row of a bucket has the same token count, document count and gated delta chunk count, which
fix every kernel's grid."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from typing import Any, Literal, NamedTuple, cast, get_args

import torch
import torch.nn.functional as F
from fla.ops.utils import prepare_chunk_indices

from halo.env import env_positive_int, env_str
from halo.models.segment_markers import (
    GATED_DELTA_CHUNK_SIZE,
    SegmentMarkers,
    segment_marker_kwargs,
    send_marker_kwargs,
)

logger = logging.getLogger(__name__)

REFERENCE_GRAPHS_ENV = "HALO_KTO_REFERENCE_GRAPHS"
REFERENCE_GRAPH_BUCKET_ENV = "HALO_KTO_REFERENCE_GRAPH_BUCKET"
REFERENCE_GRAPH_TOKENS_ENV = "HALO_KTO_REFERENCE_GRAPH_TOKENS"
ReferenceGraphMode = Literal["off", "padded", "captured"]


class RowBucket(NamedTuple):
    """The fixed shape of a padded row: its tokens, its documents (the real ones and the tail) and its gated delta
    chunks."""

    tokens: int
    documents: int
    chunks: int


def resolve_reference_graph_mode() -> tuple[ReferenceGraphMode, bool]:
    """The mode and whether the environment set it; unset means ``captured``, and ``0`` means ``off``. ``padded`` pads
    the rows without capturing, so a run can tell what the padding changes from what the graphs do."""
    given = env_str(REFERENCE_GRAPHS_ENV)
    mode = {None: "captured", "": "captured", "0": "off"}.get(given, given)
    if mode not in get_args(ReferenceGraphMode):
        raise ValueError(f"{REFERENCE_GRAPHS_ENV}={mode!r} is none of {(*get_args(ReferenceGraphMode), '0')}.")
    return cast(ReferenceGraphMode, mode), bool(given)


def resolve_bucket_granularity() -> int:
    granularity = env_positive_int(REFERENCE_GRAPH_BUCKET_ENV, 512)
    if granularity % GATED_DELTA_CHUNK_SIZE:
        raise ValueError(
            f"{REFERENCE_GRAPH_BUCKET_ENV}={granularity} is not a multiple of the gated delta chunk "
            f"({GATED_DELTA_CHUNK_SIZE}), so a bucket's chunk count would not be fixed."
        )
    return granularity


def resolve_graphed_tokens() -> int:
    """Rows of more real tokens than this run eagerly and unpadded."""
    return env_positive_int(REFERENCE_GRAPH_TOKENS_ENV, 8192)


def resolve_tail_reserve(documents: int) -> int:
    """The fewest tail tokens a row of ``documents`` documents takes: what ``documents + 1`` tail documents of 1 to 64
    tokens each need to make up any real chunk count."""
    return (GATED_DELTA_CHUNK_SIZE - 1) * documents + GATED_DELTA_CHUNK_SIZE


def resolve_row_bucket(tokens: int, documents: int, granularity: int) -> RowBucket:
    """The bucket of a row of ``tokens`` real tokens in ``documents`` documents."""
    padded = math.ceil((tokens + resolve_tail_reserve(documents)) / granularity) * granularity
    return RowBucket(padded, 2 * documents + 1, padded // GATED_DELTA_CHUNK_SIZE + documents)


def tail_lengths(lengths: list[int], bucket: RowBucket) -> list[int]:
    """Lengths of the tail documents that bring real documents of ``lengths`` to ``bucket``'s tokens, documents and
    chunks; each is at least one token, so no document is empty."""
    size = GATED_DELTA_CHUNK_SIZE
    count, tokens = bucket.documents - len(lengths), bucket.tokens - sum(lengths)
    chunks = bucket.chunks - sum(math.ceil(length / size) for length in lengths)
    if not (count <= chunks and size * (chunks - count) + count <= tokens <= size * chunks):
        raise ValueError(f"No tail of {count} documents fills {lengths} to {bucket}.")
    # The first document takes every extra chunk; each starts at the fewest tokens its chunks need.
    per_document = [chunks - count + 1] + [1] * (count - 1)
    tail = [size * (chunk - 1) + 1 for chunk in per_document]
    spare = tokens - sum(tail)
    for index, chunk in enumerate(per_document):
        grow = min(spare, size * chunk - tail[index])
        tail[index] += grow
        spare -= grow
    return tail


def pad_flat_row(forward_kwargs: dict, cu_seq_lens: torch.Tensor, bucket: RowBucket) -> dict:
    """``forward_kwargs`` of one flattened row, followed by a tail of documents up to ``bucket``. ``cu_seq_lens`` is the
    row's varlen set on the host; the tail's markers are built there too, so padding reads nothing off the device.
    ``logits_to_keep`` indexes the real tokens, which keep their places."""
    lengths = cu_seq_lens.diff().tolist()
    tail = tail_lengths(lengths, bucket)
    input_ids = forward_kwargs["input_ids"]
    device, real = input_ids.device, len(lengths)
    positions = torch.cat([torch.arange(length) for length in tail]).unsqueeze(0)
    bounds = cu_seq_lens.new_tensor(tail).cumsum(0) + cu_seq_lens[-1]
    markers = {"cu_seq_lens_q": torch.cat([cu_seq_lens, bounds]).to(cu_seq_lens.dtype)}
    markers["cu_seq_lens_k"] = markers["cu_seq_lens_q"]
    if "chunk_indices" in forward_kwargs:
        markers["chunk_indices"] = prepare_chunk_indices(markers["cu_seq_lens_q"], GATED_DELTA_CHUNK_SIZE)
        if len(markers["chunk_indices"]) != bucket.chunks:
            raise RuntimeError(f"The padded row holds {len(markers['chunk_indices'])} chunks, not {bucket.chunks}.")
    padded = dict(forward_kwargs) | send_marker_kwargs(markers, device)
    padded["input_ids"] = F.pad(input_ids, (0, sum(tail)))
    padded["position_ids"] = torch.cat(
        [
            forward_kwargs["position_ids"],
            positions.to(device, forward_kwargs["position_ids"].dtype, non_blocking=True),
        ],
        dim=1,
    )
    if "seq_idx" in forward_kwargs:
        tail_ids = torch.arange(real, real + len(tail)).repeat_interleave(torch.tensor(tail)).unsqueeze(0)
        padded["seq_idx"] = torch.cat(
            [forward_kwargs["seq_idx"], tail_ids.to(device, forward_kwargs["seq_idx"].dtype, non_blocking=True)], dim=1
        )
    padded["max_length_q"] = padded["max_length_k"] = bucket.tokens
    return padded


def synthetic_bucket_rows(markers: SegmentMarkers, rows: int, device: torch.device) -> list[tuple[RowBucket, dict]]:
    """One synthetic flattened row of ``rows`` documents per bucket up to the graphed tokens, padded to its bucket, for
    capturing every bucket before the timed steps."""
    granularity = resolve_bucket_granularity()
    largest = resolve_row_bucket(resolve_graphed_tokens(), rows, granularity).tokens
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


def call_signature(args: tuple, kwargs: dict) -> tuple | None:
    """Shapes and dtypes of the tensors, which tensors are one, and every other argument by value; ``None`` when an
    argument cannot be keyed."""
    places: dict[int, int] = {}
    key = []
    for name, value in [*enumerate(args), *sorted(kwargs.items())]:
        if isinstance(value, torch.Tensor):
            place = places.setdefault(id(value), len(places))
            key.append((name, place, tuple(value.shape), value.dtype, value.device, value.requires_grad))
            continue
        try:
            hash(value)
        except TypeError:
            return None
        key.append((name, type(value), value))
    return tuple(key)


class _Graph(NamedTuple):
    graph: torch.cuda.CUDAGraph
    inputs: list[torch.Tensor]  # one static tensor per distinct tensor argument, in signature order
    outputs: Any


def distinct_tensors(args: tuple, kwargs: dict) -> list[torch.Tensor]:
    seen: dict[int, torch.Tensor] = {}
    for _, value in [*enumerate(args), *sorted(kwargs.items())]:
        if isinstance(value, torch.Tensor):
            seen.setdefault(id(value), value)
    return list(seen.values())


class CapturedForwards:
    """A no-grad forward replayed from one CUDA graph per call signature, every graph in one memory pool. Graphs are
    captured only while :attr:`capturing` is set: a signature's first call there runs eagerly on the capture stream
    (loading and tuning its kernels), and is then captured on tensors of its own. Later calls with a captured signature
    copy their tensors in and replay; any other call runs eagerly. A replay's outputs live in the pool, where the next
    replay of any graph may overwrite them: read them before the next call."""

    def __init__(self, forward: Callable):
        self._forward = forward
        self._graphs: dict[tuple, _Graph] = {}
        self._missed: set[tuple | None] = set()
        self._pool = torch.cuda.graph_pool_handle()
        self._stream = torch.cuda.Stream()
        self.capturing = False

    def __call__(self, *args, **kwargs):
        key = None if torch.is_grad_enabled() else call_signature(args, kwargs)
        entry = self._graphs.get(key) if key is not None else None
        if entry is not None:
            for static, given in zip(entry.inputs, distinct_tensors(args, kwargs), strict=True):
                static.copy_(given)
            entry.graph.replay()
            return entry.outputs
        if key is None or not self.capturing:
            if key not in self._missed:
                self._missed.add(key)
                logger.warning("A reference pass ran eagerly: no CUDA graph was captured for its call signature.")
            return self._forward(*args, **kwargs)
        return self._capture(key, args, kwargs)

    @property
    def graph_count(self) -> int:
        return len(self._graphs)

    def clear(self) -> None:
        """Forget every graph, for weights that moved; later calls capture again while :attr:`capturing` is set."""
        self._graphs.clear()

    def _capture(self, key: tuple, args: tuple, kwargs: dict):
        current = torch.cuda.current_stream()
        self._stream.wait_stream(current)
        with torch.cuda.stream(self._stream):
            result = self._forward(*args, **kwargs)
        current.wait_stream(self._stream)
        given = distinct_tensors(args, kwargs)
        # Tensors of their own: fla memoizes its chunk offsets by the identity of cu_seqlens, so a capture on the
        # caller's tensors would bake in the offsets the eager call computed, and record no kernel for them.
        inputs = [tensor.clone() for tensor in given]
        static = {id(tensor): copy for tensor, copy in zip(given, inputs, strict=True)}
        static_args = tuple(static.get(id(value), value) for value in args)
        static_kwargs = {
            name: static.get(id(value), value) if isinstance(value, torch.Tensor) else value
            for name, value in kwargs.items()
        }
        graph = torch.cuda.CUDAGraph()
        # thread_local: the dataloader's pinning thread may call CUDA while this thread captures.
        with torch.cuda.graph(graph, pool=self._pool, stream=self._stream, capture_error_mode="thread_local"):
            outputs = self._forward(*static_args, **static_kwargs)
        self._graphs[key] = _Graph(graph, inputs, outputs)
        return result
