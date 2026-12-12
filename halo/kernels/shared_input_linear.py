"""Bias-free linear maps that read one input: one product per weight forward, and a backward that sums the input's
gradient in the products' own epilogue (``addmm_``, beta 1), so autograd adds no separate gradient sums of the input."""

import torch


class SharedInputLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, *weights):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, *weights)
        rows = x.reshape(-1, x.shape[-1])
        return tuple((rows @ weight.t()).view(*x.shape[:-1], weight.shape[0]) for weight in weights)

    @staticmethod
    def backward(ctx, *grads):
        x, *weights = ctx.saved_tensors
        rows = x.reshape(-1, x.shape[-1])
        dx, dweights = None, []
        for index, (grad, weight) in enumerate(zip(grads, weights, strict=True)):
            if grad is None:
                dweights.append(None)
                continue
            grad = grad.reshape(-1, grad.shape[-1])
            if ctx.needs_input_grad[0]:
                dx = grad @ weight if dx is None else dx.addmm_(grad, weight)
            dweights.append(grad.t() @ rows if ctx.needs_input_grad[index + 1] else None)
        return (None if dx is None else dx.view_as(x)), *dweights
