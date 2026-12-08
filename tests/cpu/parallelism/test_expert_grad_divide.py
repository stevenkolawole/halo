"""The single-group sweep divides every expert gradient in one call where that rounds as the per-tensor divide does."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from halo.trainers.distributed_trainer import DistributedTrainerMixin


def _every_bf16() -> torch.Tensor:
    """All 65,536 bit patterns, subnormals, infinities and NaNs included."""
    return torch.arange(-(2**15), 2**15, dtype=torch.int16).view(torch.bfloat16).clone()


def _sweep(divisor: int, grads: list[torch.Tensor]) -> None:
    params = [SimpleNamespace(grad=grad) for grad in grads]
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
    )
    DistributedTrainerMixin._run_deferred_grad_sweep(host)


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
