"""Gemma 4's router with a hand-written backward for its tail (softmax, top-k, renormalisation, per-expert scale). The
norm and projection stay compiled; the tail runs as one autograd Function whose backward sums the per-expert scale's
gradient in float32, where Inductor's fused reduction of that backward cost about 3 ms a layer at kit size."""

import torch
from transformers.models.gemma4 import modeling_gemma4

from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import verify_upstream_parameters

_ROUTER = modeling_gemma4.Gemma4TextRouter
UPSTREAM_ROUTER_FORWARD = _ROUTER.forward


class RouterTail(torch.autograd.Function):
    """``scores [T, E]`` and ``per_expert_scale [E]`` to Gemma4TextRouter's three outputs, as its forward computes them."""

    @staticmethod
    def forward(ctx, scores: torch.Tensor, per_expert_scale: torch.Tensor, top_k: int):
        probabilities = torch.softmax(scores, dim=-1, dtype=torch.float32)
        picked, index = torch.topk(probabilities, k=top_k, dim=-1)
        total = picked.sum(dim=-1, keepdim=True)
        normalised = picked / total
        scale = per_expert_scale[index]
        weights = normalised * scale
        ctx.save_for_backward(probabilities, normalised, total, index, per_expert_scale)
        ctx.scores_dtype = scores.dtype
        ctx.mark_non_differentiable(index)
        return probabilities, weights, index

    @staticmethod
    def backward(ctx, grad_probabilities, grad_weights, _grad_index):
        probabilities, normalised, total, index, per_expert_scale = ctx.saved_tensors
        grad_scores = grad_scale = None
        grad_picked_all = (
            torch.zeros_like(probabilities) if grad_probabilities is None else grad_probabilities.float().clone()
        )
        if grad_weights is not None:
            grad_weights = grad_weights.float()
            if ctx.needs_input_grad[1]:
                grad_scale = torch.zeros(per_expert_scale.shape, dtype=torch.float32, device=per_expert_scale.device)
                grad_scale.index_add_(0, index.reshape(-1), (grad_weights * normalised).reshape(-1))
                grad_scale = grad_scale.to(per_expert_scale.dtype)
            grad_normalised = grad_weights * per_expert_scale[index].float()
            # d(picked / total): (g - sum(g * normalised)) / total, per token.
            grad_picked = (grad_normalised - (grad_normalised * normalised).sum(dim=-1, keepdim=True)) / total
            grad_picked_all.scatter_add_(1, index, grad_picked)
        if ctx.needs_input_grad[0]:
            inner = (grad_picked_all * probabilities).sum(dim=-1, keepdim=True)
            grad_scores = (probabilities * (grad_picked_all - inner)).to(ctx.scores_dtype)
        return grad_scores, grad_scale, None


@torch.compiler.disable
def _tail(scores: torch.Tensor, per_expert_scale: torch.Tensor, top_k: int):
    return RouterTail.apply(scores, per_expert_scale, top_k)


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    hidden_states = self.norm(hidden_states)
    hidden_states = hidden_states * self.scale * self.scalar_root_size
    expert_scores = self.proj(hidden_states)
    return _tail(expert_scores, self.per_expert_scale, self.config.top_k_experts)


def gemma4_router_tail_applied() -> bool:
    return _ROUTER.forward is _router_forward


def apply_gemma4_router_tail() -> None:
    """Process-wide and idempotent: every Gemma 4 router takes the forward above."""
    if gemma4_router_tail_applied():
        return
    verify_upstream_parameters(UPSTREAM_ROUTER_FORWARD, ("self", "hidden_states"), "_router_forward")
    patch_layer_forward(_ROUTER, _router_forward)
