"""Updates of chosen modules' parameters that run on a side CUDA stream after :meth:`step` returns, each just before the
forward of the module before its owner, so the update of one layer runs beside the forward of the previous one."""

# A deferred update is the same kernel launch on the same inputs, later: the optimizer snapshots every input at step
# time, and the forward of each owning module waits for its own update. Under ``CUDA_DEVICE_MAX_CONNECTIONS=1`` both
# streams share one hardware queue in submission order, so an update submitted before the forward of the layer ahead of
# its owner overlaps that forward, where updates submitted all at once would not.
#
# Everything still pending is flushed, in order, before anything else may read or replace the parameters or their state:
# the next step, ``state_dict`` and ``load_state_dict`` of the optimizer or of an owning module, the step-skip settle, a
# move of expert rows between ranks, and a ``zero_grad`` that keeps its gradients.

from collections.abc import Callable, Iterable, Sequence

import torch
from torch import Tensor, nn


class DeferredUpdates:
    """Updates queued by owner position (forward order), submitted on a side stream as the forward reaches them. Off
    CUDA a submitted update runs at once on the current thread, which keeps the order logic testable on CPU."""

    def __init__(self) -> None:
        self._position_of: dict[int, int] = {}
        self._pending: dict[int, list[tuple[Callable[[], None], tuple[Tensor, ...]]]] = {}
        # Position -> (done event and its device, or None off CUDA; inputs kept alive until waited for).
        self._submitted: dict[int, tuple[tuple[torch.cuda.Event, torch.device] | None, list[Tensor]]] = {}
        self._step_event: torch.cuda.Event | None = None
        self._streams: dict[torch.device, torch.cuda.Stream] = {}
        self._hooks: list = []
        # Submissions a forward made ahead of its own module: the GPU check asserts the overlap path ran.
        self.lookahead_submissions = 0

    def register(self, modules: Sequence[nn.Module], params_of: Callable[[nn.Module], Iterable[Tensor]]) -> None:
        """``modules`` in forward order; the parameters ``params_of`` returns for each are deferred to its forward."""
        for position, module in enumerate(modules):
            for param in params_of(module):
                self._position_of[id(param)] = position
            self._hooks += [
                # Prepended, so no earlier hook of the module reads a weight before its update.
                module.register_forward_pre_hook(self._before_forward_hook(position), prepend=True),
                module.register_state_dict_pre_hook(lambda *_: self.flush()),
                module.register_load_state_dict_pre_hook(lambda *_: self.flush()),
            ]

    def position_of(self, param: Tensor) -> int | None:
        return self._position_of.get(id(param))

    def defer(self, position: int, launch: Callable[[], None], inputs: Sequence[Tensor]) -> None:
        """Queue ``launch`` for the owner at ``position``; ``inputs`` are the tensors it reads that their owner could
        drop before it runs (gradients ``zero_grad`` sets to None, the snapshotted scale and skip flag)."""
        self._pending.setdefault(position, []).append((launch, tuple(inputs)))

    def held_bytes(self) -> int:
        """Bytes of the device tensors the queued and unwaited updates keep alive, each tensor counted once."""
        seen: dict[int, int] = {}
        for launches in self._pending.values():
            for _, inputs in launches:
                for tensor in inputs:
                    seen[tensor.untyped_storage().data_ptr()] = (
                        tensor.untyped_storage().nbytes() if tensor.is_cuda else 0
                    )
        for _, inputs in self._submitted.values():
            for tensor in inputs:
                seen[tensor.untyped_storage().data_ptr()] = tensor.untyped_storage().nbytes() if tensor.is_cuda else 0
        return sum(seen.values())

    def mark_step(self) -> None:
        """At the end of the step: the side stream starts no update before the work the step queued, the snapshots
        included."""
        device = self._device()
        if device is not None:
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(device))
            self._step_event = event

    def flush(self) -> None:
        """Submit every pending update in order, and make the current stream wait for all of them."""
        if self._pending:
            self._submit_through(max(self._pending))
        for position in sorted(self._submitted):
            self._wait(position)
        self._step_event = None

    def remove_hooks(self) -> None:
        self.flush()
        for handle in self._hooks:
            handle.remove()
        self._hooks = []

    def _before_forward_hook(self, position: int) -> Callable:
        def before_forward(_module, _args) -> None:
            # Order only shapes the overlap: a module's own update is always submitted and waited for here.
            if position + 1 in self._pending:
                self.lookahead_submissions += 1
            self._submit_through(position + 1)
            self._wait(position)

        return before_forward

    def _device(self) -> torch.device | None:
        return _cuda_device(tensor for launches in self._pending.values() for _, held in launches for tensor in held)

    def _submit_through(self, position: int) -> None:
        for queued in sorted(p for p in self._pending if p <= position):
            self._submit(queued)

    def _submit(self, position: int) -> None:
        launches = self._pending.pop(position)
        inputs = [tensor for _, held in launches for tensor in held]
        device = _cuda_device(inputs)
        if device is None:
            for launch, _ in launches:
                launch()
            self._submitted[position] = (None, inputs)
            return
        stream = self._streams.get(device)
        if stream is None:
            stream = self._streams[device] = torch.cuda.Stream(device)
        if self._step_event is not None:
            stream.wait_event(self._step_event)
        else:
            stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for launch, _ in launches:
                launch()
            done = torch.cuda.Event()
            done.record(stream)
        # The allocator may hand these to the main stream once freed; recorded, it waits for the update first.
        for tensor in inputs:
            if tensor.is_cuda:
                tensor.record_stream(stream)
        self._submitted[position] = ((done, device), inputs)

    def _wait(self, position: int) -> None:
        done, _inputs = self._submitted.pop(position, (None, None))
        if done is not None:
            event, device = done
            torch.cuda.current_stream(device).wait_event(event)


def _cuda_device(tensors: Iterable[Tensor]) -> torch.device | None:
    return next((tensor.device for tensor in tensors if tensor.is_cuda), None)
