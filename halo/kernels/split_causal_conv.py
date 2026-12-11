"""fla's Triton causal conv1d over consecutive channel groups of one channel-last input, each group written to its own
contiguous output, so a split into query, key and value needs no copy before fla's delta rule. Documents of a flattened
row stay apart through ``cu_seqlens``; with ``chunk_indices`` given, no call reads the host."""

import torch
from fla.modules.causal_conv1d import causal_conv1d_bwd, causal_conv1d_fwd


class SplitCausalConv1d(torch.autograd.Function):
    """``x`` ``[B, T, C]``, ``weight`` ``[C, W]``, ``widths`` summing to ``C``; one contiguous output per width. The
    backward takes one gradient per output and returns ``x``'s as one ``[B, T, C]`` tensor."""

    @staticmethod
    def forward(ctx, x, weight, widths, activation, cu_seqlens, chunk_indices):
        if sum(widths) != x.shape[-1] or weight.shape[0] != x.shape[-1]:
            raise ValueError(f"widths {widths} must sum to the channels of x {tuple(x.shape)} and weight")
        starts = [sum(widths[:index]) for index in range(len(widths))]
        spans = [(start, start + width) for start, width in zip(starts, widths, strict=True)]
        outputs = [
            causal_conv1d_fwd(
                x=x[..., start:end],
                weight=weight[start:end],
                bias=None,
                residual=None,
                activation=activation,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
            )[0]
            for start, end in spans
        ]
        ctx.save_for_backward(x, weight, cu_seqlens, chunk_indices)
        ctx.spans, ctx.activation = spans, activation
        return tuple(outputs)

    @staticmethod
    def backward(ctx, *grads):
        x, weight, cu_seqlens, chunk_indices = ctx.saved_tensors
        dxs, dws = [], []
        for (start, end), dy in zip(ctx.spans, grads, strict=True):
            dx, dw, _, _, _ = causal_conv1d_bwd(
                x=x[..., start:end],
                dy=dy,
                dht=None,
                weight=weight[start:end],
                activation=ctx.activation,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
            )
            dxs.append(dx)
            dws.append(dw)
        # One copy into the input's layout, as the split's own backward would make.
        return torch.cat(dxs, dim=-1), torch.cat(dws), None, None, None, None
