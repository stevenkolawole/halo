"""``kept_layers_per_step`` for a trainer that joins its rows: before each training step, the last checkpointed decoder
layers that the step's memory allows keep their activations, from a memory line measured in the run
(:class:`~halo.models.kept_layers.KeptLayers`). Losses and gradients are those of full checkpointing. The choice depends
on the trainer only through the step's sizes, so every model family whose layers checkpoint takes it."""

import logging
from contextlib import AbstractContextManager, nullcontext

import torch
import torch.nn as nn

from halo.models.kept_layers import CUDA_MEMORY, DeviceMemory, KeptLayers
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)


def resolve_kept_layers(method: str, requested: bool | None, *, able: bool, why_not: str | None) -> bool:
    """Unset: on wherever it can run, which is on flattened rows under gradient checkpointing, on a GPU whose memory it
    measures."""
    if requested is None:
        return able and torch.cuda.is_available()
    if requested and not able:
        raise ValueError(
            f"kept_layers_per_step chooses which checkpointed layers keep their activations on {method}'s flattened "
            f"rows: set gradient_checkpointing: true, and let {method} flatten its rows ({why_not or 'it does'})."
        )
    return requested


class KeptLayersPerStep:
    """Built at the first training step, when the model holds its sharded weights."""

    def __init__(self, method: str, memory: DeviceMemory = CUDA_MEMORY):
        self.method, self.memory = method, memory
        self.kept: KeptLayers | None = None
        self.count: int | None = None

    def keeping(self, model: nn.Module, sizes: tuple[int, ...], device: torch.device) -> AbstractContextManager:
        """COLLECTIVE on a training step: every rank keeps the count the poorest one can afford. ``sizes``: the step's
        trained tokens first, then whatever else its memory grows with, the same count of them every step."""
        if not (model.training and torch.is_grad_enabled()):
            return nullcontext()
        if self.kept is None:
            self.kept = KeptLayers(model, self.memory)
        count = self.kept.agree(self.kept.forecast(sizes).kept, device)
        if count != self.count and is_global_main_process():
            logger.info(
                "%s keeps the activations of %d of %d decoder layers.", self.method, count, len(self.kept.layers)
            )
        self.count = count
        return self.kept.keeping(count, sizes)
