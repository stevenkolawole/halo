"""A CPU tensor reporting ``is_cuda``, for tests of code branching to a CUDA-only path on that attribute alone, and
stand-ins for the ``out_dtype`` matmuls and the attention kernels that path calls, which CPU lacks."""

from itertools import pairwise

import torch

_KERNEL_ALIGNMENT = 8
_LSE_QUERY_PADDING = 128


class CudaLike(torch.Tensor):
    """``tensor.as_subclass(CudaLike)``; ops return the subclass, so a kernel stand-in takes
    ``as_subclass(torch.Tensor)`` back first."""

    is_cuda = True


class CudaBmm:
    """``torch.bmm`` and ``torch.baddbmm``. A patch, since a function mode does not see the backward of an autograd
    function."""

    def __init__(self, bmm):
        self._bmm = bmm
        self.calls: list[tuple[torch.dtype, torch.dtype, torch.dtype | None]] = []

    def __call__(self, a, b, *, out_dtype=None):
        self.calls.append((a.dtype, b.dtype, out_dtype))
        if out_dtype is None:
            return self._bmm(a, b)
        plain = [t.as_subclass(torch.Tensor).to(out_dtype) for t in (a, b)]
        return self._bmm(*plain).as_subclass(CudaLike)

    def baddbmm(self, accumulator, a, b, *, out_dtype, out):
        self.calls.append((a.dtype, b.dtype, out_dtype))
        plain = [t.as_subclass(torch.Tensor).to(out_dtype) for t in (a, b)]
        return out.add_(self._bmm(*plain))


def efficient_attention(
    query, key, value, attn_bias, compute_log_sumexp, dropout_p=0.0, is_causal=False, *, scale=None
) -> tuple[torch.Tensor, ...]:
    """``torch._scaled_dot_product_efficient_attention``, holding callers to what the kernel checks: a head width and a
    bias row stride at a multiple of 8, a bias over every head. A query with no key gets a zero output and a zero log-sum-exp, whose query axis pads
    with values the kernel never wrote."""
    batch, heads, queries, width = query.shape
    if width % _KERNEL_ALIGNMENT:
        raise RuntimeError(
            f"Mem efficient attention requires last dimension of inputs to be divisible by 8, got {width}"
        )
    if attn_bias.shape != (batch, heads, queries, key.shape[2]):
        raise RuntimeError(f"attn_bias: wrong shape {tuple(attn_bias.shape)}")
    if attn_bias.stride(2) % _KERNEL_ALIGNMENT:
        raise RuntimeError(f"attn_bias is not correctly aligned, stride {attn_bias.stride(2)}")
    query, key, value, attn_bias = (t.as_subclass(torch.Tensor) for t in (query, key, value, attn_bias))
    wide = torch.promote_types(query.dtype, torch.float32)
    scores = query.to(wide) @ key.to(wide).transpose(-1, -2) * scale + attn_bias.to(wide)
    lse = torch.logsumexp(scores, dim=-1).nan_to_num(neginf=0.0)
    probs = torch.exp(scores - lse[..., None]).to(value.dtype)
    out = (probs.to(wide) @ value.to(wide)).to(value.dtype)
    if not compute_log_sumexp:
        return out, torch.empty(0), torch.empty(0), torch.empty(0)
    padded = torch.full((batch, heads, queries + -queries % _LSE_QUERY_PADDING), float("nan"), dtype=wide)
    padded[..., :queries] = lse
    return out, padded, torch.empty(0), torch.empty(0)


def masked_softmax_backward(scores, allowed, lse, scale, upstream_scores, delta, writes_probs, dtype):
    """``halo.kernels.masked_softmax.masked_softmax_backward``, whose Triton launch has no CPU build, pass by pass."""
    probs = torch.exp(scores * scale - lse[..., None]).masked_fill(~allowed, 0.0)
    d_scores = None if upstream_scores is None else (probs * (upstream_scores - delta[..., None]) * scale).to(dtype)
    return probs.to(dtype) if writes_probs else None, d_scores


def _varlen_attention(query, key, value, cu_seqlens_q, cu_seqlens_k, mask_type, scale):
    """Each sequence of ``[1, T, H, D]`` tokens over its own keys, causal from the top left (``mask_type`` 1) or with
    its last query on its last key (2), in at least fp32: the output and the log-sum-exp ``[1, H, T]``."""
    outs, lses = [], []
    bounds = zip(pairwise(cu_seqlens_q.tolist()), pairwise(cu_seqlens_k.tolist()), strict=True)
    for (q_start, q_end), (k_start, k_end) in bounds:
        q, k, v = query[0, q_start:q_end], key[0, k_start:k_end], value[0, k_start:k_end]
        wide = torch.promote_types(q.dtype, torch.float32)
        scores = torch.einsum("qhd,khd->hqk", q.to(wide), k.to(wide)) * scale
        offset = (k_end - k_start) - (q_end - q_start) if mask_type == 2 else 0
        allowed = torch.arange(k_end - k_start)[None] <= torch.arange(q_end - q_start)[:, None] + offset
        scores = scores.masked_fill(~allowed, float("-inf"))
        lse = torch.logsumexp(scores, dim=-1)
        outs.append(torch.einsum("hqk,khd->qhd", torch.exp(scores - lse[..., None]), v.to(wide)).to(v.dtype))
        lses.append(lse)
    return torch.cat(outs)[None], torch.cat(lses, dim=-1)[None]


def efficient_attention_forward(
    query,
    key,
    value,
    bias,
    cu_seqlens_q,
    cu_seqlens_k,
    max_q,
    max_k,
    dropout_p,
    mask_type,
    compute_log_sumexp=False,
    *,
    scale,
):
    """``torch.ops.aten._efficient_attention_forward`` on varlen rows without bias or dropout."""
    assert bias is None and dropout_p == 0.0 and mask_type in (1, 2)
    plain = [t.as_subclass(torch.Tensor) for t in (query, key, value)]
    out, lse = _varlen_attention(*plain, cu_seqlens_q, cu_seqlens_k, mask_type, scale)
    seed = offset = torch.empty(0)
    return out.as_subclass(CudaLike), lse, seed, offset, max_q, max_k


def efficient_attention_backward(
    grad,
    query,
    key,
    value,
    bias,
    out,
    cu_seqlens_q,
    cu_seqlens_k,
    max_q,
    max_k,
    lse,
    dropout_p,
    seed,
    offset,
    mask_type,
    bias_requires_grad,
    *,
    scale,
):
    """``torch.ops.aten._efficient_attention_backward`` of :func:`efficient_attention_forward`, by autograd."""
    plain = [t.as_subclass(torch.Tensor).detach().requires_grad_() for t in (query, key, value)]
    with torch.enable_grad():
        recomputed, _ = _varlen_attention(*plain, cu_seqlens_q, cu_seqlens_k, mask_type, scale)
        grads = torch.autograd.grad(recomputed, plain, grad.as_subclass(torch.Tensor))
    return (*(g.as_subclass(CudaLike) for g in grads), None)
