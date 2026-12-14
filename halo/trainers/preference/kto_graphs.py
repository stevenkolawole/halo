"""KTO's graph replays, on top of the shared policy and reference graph modules: the reference's no-grad forward from one
CUDA graph per call signature, and a policy decoder whose trained passes replay in pairs and whose no-grad passes (the KL
rows) replay through a graph of the reference's kind, in a pool of their own."""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import nullcontext
from typing import Any, Literal, NamedTuple

import torch
import torch.nn as nn

from halo.runtime.ranks import get_local_world_size
from halo.trainers.preference.policy_graphs import CapturedTrainingForwards, policy_graph_refusal
from halo.trainers.preference.reference_graphs import call_signature, distinct_tensors

logger = logging.getLogger(__name__)

# ``padded`` pads the reference's rows without capturing: the CPU form of ``captured``.
ReferenceGraphMode = Literal["off", "padded", "captured"]


class _Graph(NamedTuple):
    graph: torch.cuda.CUDAGraph
    inputs: list[torch.Tensor]  # one static tensor per distinct tensor argument, in signature order
    outputs: Any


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


class KTOTrainingForwards(CapturedTrainingForwards):
    """:class:`CapturedTrainingForwards` whose passes without gradients replay from graphs too (``no_grad``), whose
    captures run inside ``capture_context`` (the trainer holds FSDP2's reductions there on several ranks), and whose
    graphs can all be dropped when the gathered weights moved."""

    def __init__(self, decoder: nn.Module, forward: Callable):
        self.no_grad = CapturedForwards(forward)
        self._capturing = False
        super().__init__(decoder, forward)
        self.capture_context: Callable[[], Any] = nullcontext

    @property
    def capturing(self) -> bool:
        return self._capturing

    @capturing.setter
    def capturing(self, value: bool) -> None:
        self._capturing = value
        self.no_grad.capturing = value

    @property
    def graph_count(self) -> int:
        return len(self._pairs) + self.no_grad.graph_count

    def __call__(self, *args, **kwargs):
        if self.ready and not torch.is_grad_enabled():
            return self.no_grad(*args, **kwargs)
        return super().__call__(*args, **kwargs)

    def _capture(self, key: tuple, kwargs: dict):
        if not self.capturing:
            self._log_new_signature(key)
        with self.capture_context():
            return super()._capture(key, kwargs)

    def drop_graphs(self) -> None:
        """Forget every graph, trained and no-grad: the weights they read moved (a save or an evaluation resharded
        them). Both kinds are captured again in the steps that need them."""
        logger.info("The policy's gathered weights moved; its %d graphs are captured again.", self.graph_count)
        self._pairs.clear()
        self.no_grad.clear()
        self.no_grad.capturing = True

    def _log_new_signature(self, key: tuple) -> None:
        """Name the parts of a signature captured after the warm-up that differ from the nearest warmed one."""
        signature = key[0]
        nearest = min(
            (k[0] for k in self._pairs),
            key=lambda old: sum(a != b for a, b in zip(old, signature, strict=False)) + abs(len(old) - len(signature)),
            default=(),
        )
        differ = [b for a, b in zip(nearest, signature, strict=False) if a != b]
        logger.info("A trained policy signature the warm-up missed is captured now; it differs in %s.", differ)


def install_kto_policy_graphs(module: nn.Module) -> KTOTrainingForwards:
    """Replays ``module``, the policy's decoder, from graphs."""
    forwards = KTOTrainingForwards(module, module.forward)
    module.forward = forwards
    return forwards


def kto_policy_graph_refusal(
    model: nn.Module, parallelism_config: Any, args: Any, *, multi_rank: bool, has_reference: bool
) -> str | None:
    """Why the policy's passes cannot replay from graphs here, or ``None``: :func:`policy_graph_refusal`'s reasons, and
    that the weights stay gathered at fixed addresses only on plain FSDP2 within one node
    (``halo.distributed.kept_gathers``), with a reference model of its own."""
    why = policy_graph_refusal(model, parallelism_config, args)
    if why is not None:
        return why
    if multi_rank and torch.distributed.get_world_size() != get_local_world_size():
        return "several nodes: the gathered weights are kept only on plain FSDP2 within one node"
    if multi_rank and getattr(args, "gradient_accumulation_steps", 1) > 1:
        return (
            "gradient accumulation: FSDP2 holds the unreduced gradients outside the fixed buffers between micro-steps"
        )
    if not has_reference:
        return "the reference pass is the policy's own, which the policy's graphs would replay with its gradients"
    return None
