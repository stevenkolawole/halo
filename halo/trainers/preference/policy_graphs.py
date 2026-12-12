"""KTO's policy passes over rows padded to the reference graphs' buckets, replayed from CUDA graphs: the no-grad KL
forward through :class:`CapturedForwards`, and the trained forward and its backward through one pair of graphs per
bucket. The backward graph adds each parameter's gradient into a buffer that lives across steps, so a replay writes the
same memory the optimizer reads. Off by default; ``HALO_KTO_FSDP_GRAPH_BUFFERS`` turns it on."""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Literal, cast, get_args

import torch
import torch.nn as nn

from halo.env import env_str
from halo.runtime.ranks import get_local_world_size
from halo.trainers.preference.reference_graphs import CapturedForwards, call_signature, distinct_tensors

logger = logging.getLogger(__name__)

POLICY_GRAPHS_ENV = "HALO_KTO_FSDP_GRAPH_BUFFERS"
SMPO_POLICY_GRAPHS_ENV = "HALO_SMPO_POLICY_GRAPHS"
# On: a captured backward keeps each gradient it makes in the graph pool and hands that tensor to the parameter after a
# replay, in place of adding it into a zeroed buffer.
SMPO_GRAD_INTO_BUFFERS_ENV = "HALO_SMPO_GRAD_INTO_BUFFERS"
# On: the dataloader workers build each graphed row (``halo.trainers.preference.prepared_rows``).
SMPO_WORKER_ROWS_ENV = "HALO_SMPO_WORKER_ROWS"
PolicyGraphMode = Literal["off", "padded", "captured"]


def resolve_policy_graph_mode(env: str = POLICY_GRAPHS_ENV) -> PolicyGraphMode:
    """Unset or ``0`` means ``off``; ``1`` means ``captured``. ``padded`` pads the policy rows and keeps the gradient
    buffers without capturing, so a run can tell what the padding changes from what the graphs do."""
    given = env_str(env)
    mode = {None: "off", "": "off", "0": "off", "1": "captured"}.get(given, given)
    if mode not in get_args(PolicyGraphMode):
        raise ValueError(f"{env}={mode!r} is none of {(*get_args(PolicyGraphMode), '0', '1')}.")
    return cast(PolicyGraphMode, mode)


class GradientBuffers:
    """One gradient buffer per trained parameter, kept across steps. Attached and zeroed where a step's backward starts
    with no gradient, so autograd adds into them (0 + g is g) in place of allocating a new gradient each step; a step
    of a gradient accumulation window that already holds them keeps adding."""

    def __init__(self, parameters: list[nn.Parameter]):
        self.parameters = parameters
        self.buffers = [torch.zeros_like(parameter) for parameter in parameters]

    def attach(self, owned: frozenset[int] = frozenset()) -> None:
        """``owned``: ids of the parameters whose gradients the captured graphs hand over; they keep no buffer."""
        attached = [(p, b) for p, b in zip(self.parameters, self.buffers, strict=True) if id(p) not in owned]
        if all(parameter.grad is buffer for parameter, buffer in attached):
            return
        if any(parameter.grad is not None for parameter in self.parameters):
            raise RuntimeError(
                f"{POLICY_GRAPHS_ENV} adds the policy's gradients into its own buffers, but a step began with "
                "gradients of another origin. Clear them (zero_grad) between steps."
            )
        torch._foreach_zero_([buffer for _, buffer in attached])
        for parameter, buffer in attached:
            parameter.grad = buffer


@dataclass
class _Pair:
    forward_graph: torch.cuda.CUDAGraph
    backward_graph: torch.cuda.CUDAGraph
    inputs: list[torch.Tensor]  # one static tensor per distinct tensor argument, the embeddings among them
    embeddings: torch.Tensor  # the static leaf the forward graph reads its input from
    hidden: torch.Tensor  # the forward graph's output
    grad: torch.Tensor  # the backward graph's incoming gradient
    output_type: type
    # Under HALO_SMPO_GRAD_INTO_BUFFERS: each parameter with the pool tensor the backward graph writes its gradient to.
    gradients: tuple[tuple[nn.Parameter, torch.Tensor], ...] = ()
    pending: bool = False  # a replayed forward whose backward has not run: its activations live in the static pool


class _Replay(torch.autograd.Function):
    """The decoder between its input embeddings and its last hidden state, as a pair of graphs; the parameters'
    gradients are added inside the backward graph, the embeddings' gradient is handed on."""

    @staticmethod
    def forward(ctx, pair: _Pair, embeddings: torch.Tensor) -> torch.Tensor:
        if pair.pending:
            raise RuntimeError(
                "A captured policy forward replayed twice before its backward: the second replay would overwrite the "
                "activations the first one's backward reads."
            )
        pair.pending = True
        pair.embeddings.detach().copy_(embeddings)
        pair.forward_graph.replay()
        ctx.pair = pair
        return pair.hidden.detach()

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        pair: _Pair = ctx.pair
        pair.grad.copy_(grad)
        pair.backward_graph.replay()
        pair.pending = False
        for parameter, gradient in pair.gradients:
            if parameter.grad is gradient:
                raise RuntimeError(
                    f"{SMPO_GRAD_INTO_BUFFERS_ENV} hands each replay's gradients over whole, but a parameter still "
                    "holds the last replay's: accumulating gradients across replays needs the switch off."
                )
            if parameter.grad is not None:  # a gradient that reached it outside the graph first
                gradient.add_(parameter.grad)
            parameter.grad = gradient
        return None, pair.embeddings.grad


class CapturedTrainingForwards:
    """A decoder's forward replayed from CUDA graphs: under ``no_grad`` through :class:`CapturedForwards` (its own
    pool), with gradients through one pair of graphs per call signature (another pool), captured while
    :attr:`capturing` is set. A trained pair replays at its call signature whatever layers the step checkpoints: its
    activations live in the pool, sized when it was captured. Token ids are embedded eagerly first, so the graphs start
    at the embeddings and the embedding's sparse backward stays outside them. A replay's outputs live in the pool until the next replay of the same kind."""

    def __init__(self, decoder: nn.Module, forward: Callable, layers: list[nn.Module]):
        self._decoder = decoder
        self._forward = forward
        self._layers = layers
        self.no_grad = CapturedForwards(forward)
        self._pairs: dict[tuple, _Pair] = {}
        self._missed: set[tuple | None] = set()
        self._failed: set[tuple] = set()
        self._pool: tuple | None = None
        self._stream: torch.cuda.Stream | None = None
        self.capturing = False
        # Under ``lazy``, a trained call whose signature (its bucket) has no pair yet is captured in
        # the step itself, then replayed for that step, up to ``max_pairs`` pairs.
        self.lazy = False
        # Set by the trainer each step: the gradient buffers are attached and the gathered weights sit where the graphs
        # were captured. Until then every call runs eagerly.
        self.ready = True
        # A context held around every capture; the trainer holds FSDP2's reductions there on several ranks.
        self.capture_context: Callable[[], Any] = nullcontext
        # Set by the trainer around a step's call: held only where that call captures or runs eagerly. A replay keeps the
        # layers its pair was captured with, so the context's per-step work (SMPO's kept-layer forecast) is skipped there.
        self.unreplayed_context: Callable[[], Any] = nullcontext
        self.max_pairs = 64
        # HALO_SMPO_GRAD_INTO_BUFFERS, and the ids of the parameters whose gradients the pairs then hand over.
        self.pool_gradients = False
        self.owned: frozenset[int] = frozenset()
        self.replays = 0
        self.eager_calls = 0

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

    @property
    def trained_graph_count(self) -> int:
        return len(self._pairs)

    def __call__(self, *args, **kwargs):
        if not self.ready:
            return self._forward(*args, **kwargs)
        if not torch.is_grad_enabled():
            return self.no_grad(*args, **kwargs)
        if args or kwargs.get("input_ids") is None and kwargs.get("inputs_embeds") is None:
            return self._eager(None, args, kwargs)
        if kwargs.get("input_ids") is not None:
            kwargs = dict(kwargs) | {
                "input_ids": None,
                "inputs_embeds": self._decoder.get_input_embeddings()(kwargs["input_ids"]),
            }
        key = self._key(kwargs)
        pair = self._pairs.get(key) if key is not None else None
        if pair is None:
            if (
                key is not None
                and key not in self._failed
                and (self.capturing or self.lazy and len(self._pairs) < self.max_pairs)
            ):
                if not self.capturing:
                    self._log_new_signature(key)
                try:
                    with self.unreplayed_context(), self.capture_context():
                        pair = self._capture(key, kwargs)
                    return self._replay(pair, kwargs)
                except Exception:  # noqa: BLE001 -- a signature that cannot be captured runs eagerly from then on
                    self._failed.add(key)
                    logger.exception("Capturing a trained policy pass failed; its call signature runs eagerly.")
                    torch.cuda.synchronize()
            with self.unreplayed_context():
                return self._eager(key, args, kwargs)
        return self._replay(pair, kwargs)

    def drop_graphs(self) -> None:
        """Forget every graph, trained and no-grad: the weights they read moved (a save or an evaluation resharded
        them). Both kinds are captured again in the steps that need them."""
        logger.info("The policy's gathered weights moved; its %d graphs are captured again.", self.graph_count)
        self._pairs.clear()
        self.no_grad.clear()
        self.no_grad.capturing = True

    def clear_pending(self) -> None:
        """Forget replayed forwards whose backward never ran (the warm-up's, which only capture)."""
        for pair in self._pairs.values():
            pair.pending = False

    def _replay(self, pair: _Pair, kwargs: dict):
        self.replays += 1
        for static, given in zip(pair.inputs, distinct_tensors((), kwargs), strict=True):
            if static is not pair.embeddings:
                static.copy_(given)
        return pair.output_type(last_hidden_state=_Replay.apply(pair, kwargs["inputs_embeds"]))

    def _eager(self, key: tuple | None, args: tuple, kwargs: dict):
        self.eager_calls += 1
        if key not in self._missed:
            self._missed.add(key)
            logger.warning("A trained policy pass ran eagerly: no CUDA graph was captured for its call signature.")
        return self._forward(*args, **kwargs)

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

    def _key(self, kwargs: dict) -> tuple | None:
        signature = call_signature((), kwargs)
        if signature is None:
            return None
        return signature, self._decoder.training

    def _capture(self, key: tuple, kwargs: dict):
        """A local forward and backward on the capture stream first (loading and tuning the kernels of both; its
        gradients add zero, the incoming gradient being zero), then the forward and the backward captured on tensors of
        their own. The caller then replays the new pair on its own tensors, so the call returns its real output and its
        backward its real gradients."""
        if self._stream is None:
            self._pool, self._stream = torch.cuda.graph_pool_handle(), torch.cuda.Stream()
        current = torch.cuda.current_stream()
        self._stream.wait_stream(current)
        given = distinct_tensors((), kwargs)
        # Tensors of their own, as CapturedForwards: fla memoizes its chunk offsets by the identity of cu_seqlens.
        inputs = [tensor.detach().clone() for tensor in given]
        static = {id(tensor): copy for tensor, copy in zip(given, inputs, strict=True)}
        embeddings = static[id(kwargs["inputs_embeds"])].requires_grad_()
        static_kwargs = {
            name: static.get(id(value), value) if isinstance(value, torch.Tensor) else value
            for name, value in kwargs.items()
        }
        with torch.cuda.stream(self._stream):
            # On the caller's tensors: fla memoizes chunk offsets by the identity of cu_seqlens, so a warm-up on the
            # static ones would leave the capture with no kernel for them and every replay on this row's offsets.
            warm_kwargs = kwargs | {"inputs_embeds": kwargs["inputs_embeds"].detach().clone().requires_grad_()}
            warm = self._forward(**warm_kwargs)
            torch.autograd.backward(warm.last_hidden_state, torch.zeros_like(warm.last_hidden_state))
        current.wait_stream(self._stream)
        forward_graph, backward_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        # thread_local: the dataloader's pinning thread may call CUDA while this thread captures.
        with torch.cuda.graph(forward_graph, pool=self._pool, stream=self._stream, capture_error_mode="thread_local"):
            outputs = self._forward(**static_kwargs)
        hidden = outputs.last_hidden_state
        extra = [name for name, value in outputs.items() if name != "last_hidden_state" and value is not None]
        if extra:
            raise RuntimeError(f"The policy decoder returns {extra} beside its last hidden state; it cannot replay.")
        grad = torch.zeros_like(hidden)
        trained = [parameter for parameter in self._decoder.parameters() if parameter.requires_grad]
        held = [parameter.grad for parameter in trained] if self.pool_gradients else []
        if self.pool_gradients:
            # Each gradient the capture makes then lands in a pool tensor of its own, which a replay rewrites whole.
            for parameter in trained:
                parameter.grad = None
        with torch.cuda.graph(backward_graph, pool=self._pool, stream=self._stream, capture_error_mode="thread_local"):
            torch.autograd.backward(hidden, grad)
        if embeddings.grad is None:
            raise RuntimeError("The captured policy backward gave its input embeddings no gradient.")
        gradients = ()
        if self.pool_gradients:
            gradients = tuple((p, p.grad) for p in trained if p.grad is not None)
            for parameter, before in zip(trained, held, strict=True):
                parameter.grad = None if parameter.grad is not None else before
            owned = frozenset(id(parameter) for parameter, _ in gradients)
            if self.owned and owned != self.owned:
                raise RuntimeError(
                    "A captured policy backward wrote gradients to other parameters than earlier pairs."
                )
            self.owned = owned
        pair = _Pair(forward_graph, backward_graph, inputs, embeddings, hidden, grad, type(outputs), gradients)
        self._pairs[key] = pair
        return pair


def install_policy_graphs(module: nn.Module, layers: list[nn.Module]) -> CapturedTrainingForwards:
    """Replays ``module``, the policy's decoder, from graphs; ``layers`` are its checkpointable decoder layers."""
    forwards = CapturedTrainingForwards(module, module.forward, layers)
    module.forward = forwards
    return forwards


def policy_graph_refusal(
    model: nn.Module, parallelism_config: Any, args: Any, *, multi_rank: bool, has_reference: bool
) -> str | None:
    """Why the policy's passes cannot replay from graphs here, or ``None``. Dense models, on one card or on plain FSDP2
    within one node, where the weights stay gathered at fixed addresses (``halo.distributed.kept_gathers``)."""
    config = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    for name in ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts"):
        if getattr(config, name, None):
            return f"the model routes tokens to experts ({name}={getattr(config, name)}), so its kernel shapes change"
    for name in ("ep_size", "cp_size", "tp_size", "expert_tp_size", "pp_size"):
        size = getattr(parallelism_config, name, 1) or 1
        if size > 1:
            return f"{name}={size}: only plain data parallelism keeps the policy's kernels fixed"
    if multi_rank and torch.distributed.get_world_size() != get_local_world_size():
        return "several nodes: the gathered weights are kept only on plain FSDP2 within one node"
    if multi_rank and getattr(args, "gradient_accumulation_steps", 1) > 1:
        return (
            "gradient accumulation: FSDP2 holds the unreduced gradients outside the fixed buffers between micro-steps"
        )
    if getattr(args, "use_peft", False) or hasattr(model, "peft_config"):
        return "an adapter model switches adapters between passes"
    if not has_reference:
        return "the reference pass is the policy's own, which the policy's graphs would replay with its gradients"
    return None
