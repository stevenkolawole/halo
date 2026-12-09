"""How many decoder layers a checkpointed step runs without recompute, chosen anew for each step from its token counts.
``gradient_checkpointing_plan: auto`` measures one step and refuses rows whose micro-batches vary in tokens; here each
step is priced by its own sizes. Only the recompute changes, so losses and gradients are those of full checkpointing."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
import torch.distributed as dist
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models.gradient_checkpointing_plan import plan_layers

# Left free on the device: fragmentation, buffers of the collectives, and what the measured line misses.
RESERVED_SHARE = 0.10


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
    layers: list[GradientCheckpointingLayer] = field(init=False)
    _layer: dict[str, _Measured] = field(init=False, default_factory=dict)
    _rest: _Measured | None = field(init=False, default=None)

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

    def forecast(self, sizes: tuple[int, ...]) -> StepForecast:
        """Call between steps, with the last step's graph freed."""
        count = len(self.layers)
        if self._rest is None:
            first = next(n for n in range(1, count + 1) if set(self._kinds[-n:]) == set(self._kinds))
            return StepForecast(first, 0)
        peak = self.memory.allocated() + self.gradient_bytes + self._rest.bound(sizes)
        limit = self.memory.usable() - int(self.reserved_share * self.memory.total())
        kept = 0
        for kind in reversed(self._kinds):
            more = self._layer[kind].bound(sizes[:1])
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
        for index, size in held.items():
            seen = self._layer.get(self._kinds[index])
            if seen is None or size > seen.bound(sizes[:1]) or sizes[0] > seen.sizes[0]:
                self._layer[self._kinds[index]] = _Measured(sizes[:1], size)
        peak = self.memory.peak()
        # A peak of an earlier step says nothing about this one.
        if self._rest is None or peak > earlier_peak:
            rest = max(peak - start - sum(held.values()), 0)
            if self._rest is None or rest > self._rest.bound(sizes) or sizes[0] > self._rest.sizes[0]:
                self._rest = _Measured(sizes, rest)
