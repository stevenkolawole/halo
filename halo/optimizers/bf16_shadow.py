"""A bf16 copy of an fp32 master weight that the fused fp32 AdamW writes in the same pass as the weight, so a forward
(and its recompute) reads the copy where it would cast the weight: the cast's round-to-nearest of the same fp32 value,
without the cast's read of the fp32 bank."""

# The copy is checked at every use. The fused kernel does not bump the weight's version counter, so the optimizer marks the
# copy current after each launch that writes it; any other writer (a ``load_state_dict``, the eager fp32 step, a move of
# expert rows) bumps the counter or swaps the storage, and the next use rebuilds the copy from the weight.
#
# A transient copy holds no memory between steps: under deferred updates the launch that steps the weight allocates the
# copy (one layer ahead of its forward), the forward takes it and the autograd node that saves it frees it after the
# backward, as it frees the cast it replaces. Its peak is the cast path's peak; the persistent copy adds one bank per
# layer (about 27 GiB at 36 Small 4 layers on 8 B300s).

import torch
from torch import Tensor


class BF16Shadow:
    """The bf16 copy of one fp32 weight and the version and storage of the weight it was last written from."""

    __slots__ = ("tensor", "transient", "_version", "_ptr")

    def __init__(self, param: Tensor, transient: bool = False) -> None:
        self.transient = transient
        if transient:
            self.tensor, self._version, self._ptr = None, -1, None
            return
        with torch.no_grad():
            self.tensor = param.detach().to(torch.bfloat16)
        self.mark(param)

    def fill(self, tensor: Tensor, param: Tensor) -> None:
        """Hand over a copy the fused step is writing from ``param`` (transient copies)."""
        self.tensor = tensor
        self.mark(param)

    def mark(self, param: Tensor) -> None:
        """Record that ``tensor`` now holds ``param`` rounded: the fused step wrote both in one pass."""
        self._version = param._version
        self._ptr = param.data_ptr()

    def invalidate(self) -> None:
        """Force a rebuild at the next use (a writer that bypasses the version counter, such as a storage read)."""
        self._version = -1

    def current(self, param: Tensor) -> Tensor:
        """The copy, rebuilt from ``param`` first if anything but the fused step wrote ``param`` since the last mark. A
        transient copy is given away: the caller's reference is the last, and a second use before the next fill casts."""
        if self.transient:
            tensor, self.tensor = self.tensor, None
            fresh = tensor is not None and self._ptr == param.data_ptr() and self._version == param._version
            self._version = -1
            if tensor is None or not fresh or tensor.shape != param.shape:
                with torch.no_grad():
                    return param.detach().to(torch.bfloat16)
            if tensor.is_cuda:
                # Allocated on the update's stream: freed after the backward, it waits for this stream's readers.
                tensor.record_stream(torch.cuda.current_stream(tensor.device))
            return tensor
        tensor = self.tensor
        if tensor is None or self._ptr != param.data_ptr() or tensor.shape != param.shape:
            with torch.no_grad():
                tensor = self.tensor = param.detach().to(torch.bfloat16)
            self.mark(param)
        elif self._version != param._version:
            with torch.no_grad():
                tensor.copy_(param.detach())
            self.mark(param)
        return tensor


class _ShadowCast(torch.autograd.Function):
    """``param.to(bfloat16)`` that returns the ready copy; the backward is the cast's (the gradient cast back)."""

    @staticmethod
    def forward(ctx, param: Tensor, shadow: Tensor) -> Tensor:
        ctx.param_dtype = param.dtype
        return shadow.view_as(shadow)

    @staticmethod
    def backward(ctx, grad: Tensor):
        return grad.to(ctx.param_dtype), None


def cast_through_shadow(param: Tensor, shadow: BF16Shadow) -> Tensor:
    """``param.to(torch.bfloat16)``, read from ``shadow``: the same bits forward, the same gradient to ``param``."""
    return _ShadowCast.apply(param, shadow.current(param))
