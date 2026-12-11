"""How many decoder layers a checkpointed step runs without recompute, chosen anew for each step from its token counts,
or which operations of every checkpointed layer keep their outputs. ``gradient_checkpointing_plan: auto`` measures one
step and refuses rows whose micro-batches vary in tokens; here each step is priced by its own sizes. Only the recompute
changes, so losses and gradients are those of full checkpointing."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial

import torch
import torch.distributed as dist
from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models.gradient_checkpointing_plan import plan_layers

# Left free on the device: fragmentation, buffers of the collectives, and what the measured line misses.
RESERVED_SHARE = 0.10
# Added to every forecast of measured bytes. On an H200 a KTO step at batch 8 came 0.08 GiB above a forecast of 75 GiB.
MARGIN_SHARE = 0.02
# Kept by every checkpointed layer under saved matmuls, with torch's own attention kernels: everything between them
# (norms, activations, rotary, gates) is recomputed in the backward.
SAVED_MATMUL_OPS = frozenset(
    {
        torch.ops.aten.mm.default,
        torch.ops.aten.addmm.default,
        torch.ops.aten.bmm.default,
        torch.ops.aten._scaled_mm.default,
    }
    | {
        getattr(torch.ops.aten, name).default
        for name in (
            "_scaled_dot_product_flash_attention",
            "_scaled_dot_product_efficient_attention",
            "_flash_attention_forward",
        )
        if hasattr(torch.ops.aten, name)
    }
)
# Measurements kept per kind. Each one bounds every step, so the forecast takes the smallest of their bounds.
KEPT_MEASUREMENTS = 16


@dataclass(frozen=True)
class DeviceMemory:
    """``usable`` counts what the allocator holds or could still take from the device."""

    allocated: Callable[[], int]
    peak: Callable[[], int]
    reset_peak: Callable[[], None]
    usable: Callable[[], int]
    total: Callable[[], int]


CUDA_MEMORY = DeviceMemory(
    torch.cuda.memory_allocated,
    torch.cuda.max_memory_allocated,
    torch.cuda.reset_peak_memory_stats,
    lambda: torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved(),
    lambda: torch.cuda.mem_get_info()[1],
)


@dataclass
class _Measured:
    """The bytes of one step. Whatever mix of linear and quadratic terms they grow by, ``bound`` is not below it."""

    sizes: tuple[int, ...]
    bytes: int

    def bound(self, sizes: tuple[int, ...]) -> int:
        ratio = max(new / max(old, 1) for new, old in zip(sizes, self.sizes, strict=True))
        return math.ceil(self.bytes * (ratio if ratio <= 1 else ratio * ratio))


def _bound(measured: list[_Measured], sizes: tuple[int, ...]) -> int:
    """Each measurement is an upper bound for any step, so the tightest one holds. A single measurement made on a step
    with one small size would bound larger steps by its square of ratios (511 GiB forecast for a 38 GiB step)."""
    return min(entry.bound(sizes) for entry in measured)


def _bound_with_fixed(measured: list[_Measured], sizes: tuple[int, ...]) -> int:
    """For memory with a part that does not grow with the step: that part is at most the smallest measurement, so on a
    smaller step only what lies above it is scaled down; on a larger step all of it is scaled up, as by ``bound``.
    Scaling all of it down made a small KTO step's forecast 0.74 GiB short of a 2.1 GiB buffer held at every size
    (kto_glimmer_checks)."""
    fixed = min(entry.bytes for entry in measured)

    def bound(entry: _Measured) -> int:
        ratio = max(new / max(old, 1) for new, old in zip(sizes, entry.sizes, strict=True))
        return math.ceil(fixed + (entry.bytes - fixed) * ratio) if ratio <= 1 else entry.bound(sizes)

    return min(bound(entry) for entry in measured)


def _remember(measured: list[_Measured], entry: _Measured) -> None:
    """Keeps the newest measurements and always the one on the most trained tokens."""
    measured.append(entry)
    if len(measured) > KEPT_MEASUREMENTS:
        largest = max(measured, key=lambda item: item.sizes[0])
        oldest = next(item for item in measured if item is not largest)
        measured.remove(oldest)


@dataclass
class StepForecast:
    """``peak`` is the predicted allocation at the end of the forwards, where the kept layers hold the most."""

    kept: int
    peak: int


@dataclass
class KeptLayers:
    """The last layers are kept: their activations are the first the backward frees, before earlier layers recompute and
    while few gradients exist. ``sizes`` describe a step, the trained tokens first, then whatever else its memory grows
    with. The first step keeps one layer of each kind, and the line is measured on it."""

    model: torch.nn.Module
    memory: DeviceMemory = CUDA_MEMORY
    reserved_share: float = RESERVED_SHARE
    gradient_bytes: int | None = None
    margin_share: float = MARGIN_SHARE
    layers: list[GradientCheckpointingLayer] = field(init=False)
    _layer: dict[str, list[_Measured]] = field(init=False, default_factory=dict)
    _rest: list[_Measured] | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        self.layers = plan_layers(self.model)
        types = getattr(self.model.config.get_text_config(), "layer_types", None)
        self._kinds = list(types) if types else [type(layer).__name__ for layer in self.layers]
        if not self.layers or len(self._kinds) != len(self.layers):
            raise ValueError(f"{type(self.model).__name__} has no decoder layers whose checkpointing can be switched.")
        if self.gradient_bytes is None:
            trained = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
            local = [p.to_local() if hasattr(p, "to_local") else p for p in trained]
            self.gradient_bytes = sum(parameter.numel() * parameter.element_size() for parameter in local)

    @property
    def has_measured_step(self) -> bool:
        return self._rest is not None

    def forecast(self, sizes: tuple[int, ...]) -> StepForecast:
        """Call between steps, with the last step's graph freed."""
        count = len(self.layers)
        if self._rest is None:
            first = next(n for n in range(1, count + 1) if set(self._kinds[-n:]) == set(self._kinds))
            return StepForecast(first, 0)
        grow = 1 + self.margin_share
        peak = self.memory.allocated() + self.gradient_bytes + math.ceil(grow * _bound_with_fixed(self._rest, sizes))
        limit = self.memory.usable() - int(self.reserved_share * self.memory.total())
        kept = 0
        for kind in reversed(self._kinds):
            more = math.ceil(grow * _bound(self._layer[kind], sizes[:1]))
            if peak + more > limit:
                break
            peak, kept = peak + more, kept + 1
        return StepForecast(kept, peak)

    def agree(self, kept: int, device: torch.device) -> int:
        """COLLECTIVE over the default group, one host read. FSDP gathers the weights of a checkpointed and of a kept
        layer at different times, so ranks that differ would hang; the fullest one decides."""
        if not dist.is_initialized() or dist.get_world_size() == 1:
            return kept
        least = torch.tensor(kept, device=device)
        dist.all_reduce(least, op=dist.ReduceOp.MIN)
        return int(least)

    @contextmanager
    def keeping(self, kept: int, sizes: tuple[int, ...]) -> Iterator[None]:
        """Around a step's forwards, its backward outside. Forwards without a graph are not measured."""
        flags = [layer.gradient_checkpointing for layer in self.layers]
        chosen = range(len(self.layers) - kept, len(self.layers))
        if self._rest is None:
            self.memory.reset_peak()
        start, earlier_peak, before, held = self.memory.allocated(), self.memory.peak(), {}, {}

        def enter(index):
            def hook(layer, args, kwargs):
                if torch.is_grad_enabled():
                    before[index] = self.memory.allocated()

            return hook

        def leave(index):
            def hook(layer, args, output):
                if index in before:
                    held[index] = self.memory.allocated() - before.pop(index)

            return hook

        def watch_loss(layer, args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if torch.is_grad_enabled() and hidden.requires_grad:
                hidden.register_hook(lambda _: self._record(sizes, held, start, earlier_peak))

        handles = [self.layers[-1].register_forward_hook(watch_loss)]
        for index in chosen:
            # Outside FSDP's own hooks, which bring a layer's weights in and drop them again.
            handles.append(self.layers[index].register_forward_pre_hook(enter(index), with_kwargs=True, prepend=True))
            handles.append(self.layers[index].register_forward_hook(leave(index)))
            self.layers[index].gradient_checkpointing = False
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()
            for layer, flag in zip(self.layers, flags, strict=True):
                layer.gradient_checkpointing = flag

    def _record(self, sizes: tuple[int, ...], held: dict[int, int], start: int, earlier_peak: int) -> None:
        """Runs as the backward reaches the last layer: every forward is done and every kept activation still held."""
        largest: dict[str, int] = {}
        for index, size in held.items():
            largest[self._kinds[index]] = max(size, largest.get(self._kinds[index], 0))
        for kind, size in largest.items():
            _remember(self._layer.setdefault(kind, []), _Measured(sizes[:1], size))
        peak = self.memory.peak()
        # A peak of an earlier step says nothing about this one.
        if self._rest is None or peak > earlier_peak:
            rest = max(peak - start - sum(held.values()), 0)
            if self._rest is None:
                self._rest = []
            _remember(self._rest, _Measured(sizes, rest))


def _matmul_policy(ctx, op, *args, **kwargs) -> CheckpointPolicy:
    return CheckpointPolicy.MUST_SAVE if op in SAVED_MATMUL_OPS else CheckpointPolicy.PREFER_RECOMPUTE


def apply_saved_matmuls(model: torch.nn.Module) -> int:
    """Every checkpointed decoder layer of ``model`` keeps its matrix products' outputs and recomputes the rest; returns
    the layers changed. Idempotent. Raises on a reentrant checkpoint, which takes no selective policy."""
    changed = 0
    for layer in plan_layers(model):
        function = layer._gradient_checkpointing_func
        if getattr(function, "_saves_matmuls", False):
            continue
        inner = function
        while (wrapped := getattr(inner, "__wrapped__", None)) is not None:
            inner = wrapped
        if getattr(inner, "keywords", {}).get("use_reentrant") is not False:
            raise ValueError(
                "Saved matmuls choose what a non-reentrant checkpoint keeps; set gradient_checkpointing_kwargs: "
                "{use_reentrant: false}."
            )
        saving = partial(function, context_fn=partial(create_selective_checkpoint_contexts, _matmul_policy))
        saving._saves_matmuls = True
        layer._gradient_checkpointing_func = saving
        changed += 1
    return changed
