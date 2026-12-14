"""The single-group sweep divides every expert gradient in one call where that rounds as the per-tensor divide does."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from halo.trainers.distributed_trainer import DistributedTrainerMixin


def _every_bf16() -> torch.Tensor:
    """All 65,536 bit patterns, subnormals, infinities and NaNs included."""
    return torch.arange(-(2**15), 2**15, dtype=torch.int16).view(torch.bfloat16).clone()


def _sweep(divisor: int, grads: list[torch.Tensor], optimizer=None) -> SimpleNamespace:
    params = [SimpleNamespace(grad=grad, requires_grad=True) for grad in grads]
    host = SimpleNamespace(
        _ep_config=SimpleNamespace(
            sweep_reduces_across_replicas=False,
            runs_post_backward_sweep=True,
            expert_replica_group=None,
            stage_world_size=divisor,
            expert_tp_size=1,
            fp32_grad_reduce=False,
        ),
        state=SimpleNamespace(global_step=0),
        _classify_deferred_params=lambda _: (params, [], []),
        _top_level_model=lambda: SimpleNamespace(parameters=lambda: params),
        optimizer=optimizer,
    )
    host._grad_divide_deferring_optimizer = lambda *args: DistributedTrainerMixin._grad_divide_deferring_optimizer(
        host, *args
    )
    DistributedTrainerMixin._run_deferred_grad_sweep(host)
    return host


@pytest.mark.parametrize("divisor", [2, 8, 16, 6])
def test_the_divide_has_the_bits_of_a_multiply_by_the_reciprocal(divisor):
    # The CUDA kernel of div_ computes float(grad) * (1 / divisor) and rounds once.
    grads = [_every_bf16(), _every_bf16()[:100], torch.randn(33)]
    expected = [(grad.float() * (1 / divisor)).to(grad.dtype) for grad in grads]
    calls = []
    joined = torch._foreach_div_
    with patch.object(torch, "_foreach_div_", lambda *args: calls.append(1) or joined(*args)):
        _sweep(divisor, grads)
    assert len(calls) == (divisor != 6)
    if divisor != 6:  # the CPU kernel of div_ is a true divide
        for grad, wanted in zip(grads, expected, strict=True):
            assert torch.equal(grad.nan_to_num(nan=0.5), wanted.nan_to_num(nan=0.5))
            assert torch.equal(grad.isnan(), wanted.isnan())


def test_no_gradient_is_no_call():
    _sweep(8, [])


class _DeferringOptimizer:
    def __init__(self):
        self.deferred = []
        self.param_groups = []

    def defer_grad_divide(self, params, divisor):
        self.deferred.append(([id(param) for param in params], divisor))

    def steps_params(self, params):
        return True


@pytest.mark.parametrize("divisor", [8, 6])
def test_a_deferring_optimizer_takes_a_power_of_two_divide(divisor):
    grads = [torch.randn(33).to(torch.bfloat16), torch.randn(5).to(torch.bfloat16)]
    before = [grad.clone() for grad in grads]
    optimizer = _DeferringOptimizer()
    host = _sweep(divisor, grads, optimizer)
    deferred = divisor.bit_count() == 1
    assert len(optimizer.deferred) == int(deferred)
    if deferred:
        # The gradients stay undivided; the optimizer divides them and the clip's norm scales their bucket.
        assert all(torch.equal(grad, old) for grad, old in zip(grads, before, strict=True))
        assert optimizer.deferred[0][1] == divisor and host._deferred_grad_divide[1] == divisor
        assert host._deferred_grad_divide[0] == set(optimizer.deferred[0][0])
    else:
        assert not any(torch.equal(grad, old) for grad, old in zip(grads, before, strict=True))
        assert host._deferred_grad_divide == (set(), 1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
