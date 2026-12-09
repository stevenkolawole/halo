"""Log-probs of target tokens from a bf16 logits plane on CUDA in two Triton passes: the forward reads each row once
(online max and sum of exponentials in fp32) and keeps its ``log Z``; the backward writes ``g * (onehot - exp(x - log
Z))`` in bf16 in one pass. The chunked path of :func:`selective_logprobs` makes about five passes over an fp32 plane
(upcast, ``log_softmax``, their checkpoint recompute, the softmax backward); both round the gradient to bf16 once."""

import torch
import triton
import triton.language as tl

from halo.kernels.logprobs import selective_logprobs

# 8 KiB of bf16 per load: enough bytes in flight per program on H200 and B200, few registers.
_FWD_BLOCK_V = 4096
_BWD_BLOCK_V = 4096


@triton.jit(do_not_specialize=["n_rows"])
def _logprobs_fwd_kernel(
    logits_ptr, target_ptr, logp_ptr, log_z_ptr, n_rows, vocab, stride_row, BLOCK_V: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    base = logits_ptr + row * stride_row
    running_max = -float("inf")
    running_sum = 0.0
    for start in range(0, vocab, BLOCK_V):
        cols = start + tl.arange(0, BLOCK_V)
        x = tl.load(base + cols, mask=cols < vocab, other=float("-inf")).to(tl.float32)
        new_max = tl.maximum(running_max, tl.max(x, axis=0))
        running_sum = running_sum * tl.exp(running_max - new_max) + tl.sum(tl.exp(x - new_max), axis=0)
        running_max = new_max
    log_z = running_max + tl.log(running_sum)
    target = tl.load(target_ptr + row).to(tl.int64)
    tl.store(logp_ptr + row, tl.load(base + target).to(tl.float32) - log_z)
    tl.store(log_z_ptr + row, log_z)


@triton.jit(do_not_specialize=["n_rows"])
def _logprobs_bwd_kernel(
    logits_ptr, target_ptr, log_z_ptr, grad_logp_ptr, grad_logits_ptr, n_rows, vocab, stride_row, BLOCK_V: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = cols < vocab
    g = tl.load(grad_logp_ptr + row).to(tl.float32)
    log_z = tl.load(log_z_ptr + row)
    target = tl.load(target_ptr + row).to(tl.int64)
    x = tl.load(logits_ptr + row * stride_row + cols, mask=mask, other=0.0).to(tl.float32)
    # As log_softmax's backward takes it for a one-hot output gradient: g * onehot - exp(logp) * g.
    grad = tl.where(cols == target, g, 0.0) - tl.exp(x - log_z) * g
    tl.store(grad_logits_ptr + row * vocab + cols, grad.to(grad_logits_ptr.dtype.element_ty), mask=mask)


class _FusedLogprobs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, targets):
        n_rows, vocab = logits.shape
        logps = torch.empty(n_rows, device=logits.device, dtype=torch.float32)
        log_z = torch.empty(n_rows, device=logits.device, dtype=torch.float32)
        if n_rows:
            _logprobs_fwd_kernel[(n_rows,)](
                logits, targets, logps, log_z, n_rows, vocab, logits.stride(0), BLOCK_V=_FWD_BLOCK_V
            )
        ctx.save_for_backward(logits, targets, log_z)
        return logps

    @staticmethod
    def backward(ctx, grad_logps):
        logits, targets, log_z = ctx.saved_tensors
        n_rows, vocab = logits.shape
        grad_logits = torch.empty((n_rows, vocab), device=logits.device, dtype=logits.dtype)
        if n_rows:
            grid = (n_rows, triton.cdiv(vocab, _BWD_BLOCK_V))
            _logprobs_bwd_kernel[grid](
                logits,
                targets,
                log_z,
                grad_logps.contiguous(),
                grad_logits,
                n_rows,
                vocab,
                logits.stride(0),
                BLOCK_V=_BWD_BLOCK_V,
            )
        return grad_logits, None


def fused_logprobs_apply(logits: torch.Tensor) -> bool:
    """bf16 rows on CUDA whose vocabulary is contiguous and whose rows flatten without a copy."""
    return (
        logits.is_cuda
        and logits.dtype == torch.bfloat16
        and logits.dim() == 3
        and logits.stride(-1) == 1
        and logits.stride(1) == logits.size(-1)
        and (logits.size(0) == 1 or logits.stride(0) == logits.size(1) * logits.size(-1))
    )


def fused_selective_logprobs(logits: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """:func:`selective_logprobs` (no ``row_mask``) through the two fused passes where :func:`fused_logprobs_apply`
    holds, through the chunked fp32 path elsewhere. Same contract: ``[B, T]`` fp32 log-probs of ``index``."""
    if not fused_logprobs_apply(logits) or index.shape != logits.shape[:-1]:
        return selective_logprobs(logits, index)
    batch, length, vocab = logits.shape
    flat = logits.view(batch * length, vocab)
    return _FusedLogprobs.apply(flat, index.reshape(-1).contiguous()).view(batch, length)


def warm_fused_logprobs(device: torch.device, vocab: int) -> None:
    """Compile both passes before the first step, at the model's vocabulary."""
    logits = torch.zeros((1, 2, vocab), device=device, dtype=torch.bfloat16, requires_grad=True)
    index = torch.zeros((1, 2), device=device, dtype=torch.long)
    with torch.enable_grad():
        torch.autograd.grad(fused_selective_logprobs(logits, index).sum(), logits)
