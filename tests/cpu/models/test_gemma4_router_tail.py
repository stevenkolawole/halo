#!/usr/bin/env python
"""Gemma 4's router with the hand-written tail returns what the upstream router returns, and the same gradients."""

import pytest
import torch
from transformers.models.gemma4 import modeling_gemma4
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

from halo.models.families import gemma4_router
from tests.common.models import TINY_GEMMA4_MOE_CONFIG


def _router_step(forward, dtype: torch.dtype):
    torch.manual_seed(7)
    config = Gemma4TextConfig(**{**TINY_GEMMA4_MOE_CONFIG, "num_experts": 16, "top_k_experts": 4})
    router = modeling_gemma4.Gemma4TextRouter(config)
    with torch.no_grad():
        router.per_expert_scale.uniform_(0.5, 1.5)
        router.scale.uniform_(0.5, 1.5)
    router = router.to(dtype)
    hidden = torch.randn(40, config.hidden_size, dtype=dtype, requires_grad=True)
    weights_grad = torch.randn(40, 4)
    probabilities_grad = torch.randn(40, 16)
    probabilities, weights, index = forward(router, hidden)
    ((weights.float() * weights_grad).sum() + (probabilities * probabilities_grad).sum()).backward()
    grads = [hidden.grad, router.proj.weight.grad, router.scale.grad, router.per_expert_scale.grad]
    return [probabilities, weights, index], grads


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_tail_matches_upstream(dtype):
    upstream_out, upstream_grads = _router_step(gemma4_router.UPSTREAM_ROUTER_FORWARD, dtype)
    tail_out, tail_grads = _router_step(gemma4_router._router_forward, dtype)
    for upstream, tail in zip(upstream_out, tail_out, strict=False):
        assert torch.equal(upstream, tail)
    for upstream, tail in zip(upstream_grads, tail_grads, strict=False):
        torch.testing.assert_close(tail, upstream, rtol=1e-5, atol=1e-6)


def test_apply_installs_the_tail_once(monkeypatch):
    monkeypatch.setattr(modeling_gemma4.Gemma4TextRouter, "forward", gemma4_router.UPSTREAM_ROUTER_FORWARD)
    gemma4_router.apply_gemma4_router_tail()
    gemma4_router.apply_gemma4_router_tail()
    assert gemma4_router.gemma4_router_tail_applied()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
