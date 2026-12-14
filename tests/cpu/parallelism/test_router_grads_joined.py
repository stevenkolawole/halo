"""The trainer takes the router averages of every EP layer off their in-backward hooks and makes them one collective
with the hooks' values."""

import json
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from halo.distributed.expert_parallel.moe_layer.grad_sync import EPGradSyncMixin
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from tests.common.gloo import run_gloo_ranks

WORLD, LAYERS = 2, 3


class _Layer(EPGradSyncMixin, nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ep_config, self._grad_sync_hooks = config, []
        self.router = nn.Linear(5, 7, bias=False)
        self._install_gradient_sync_hooks()

    def _live_router_module(self):
        return self.router

    def replicated_named_params(self):
        return []


def _train(rank: int, joined: bool) -> tuple[list[torch.Tensor], int]:
    config = SimpleNamespace(
        uses_backward_grad_hooks=True,
        has_grad_sync_peers=True,
        sweep_reduces_across_replicas=False,
        runs_post_backward_sweep=True,
        expert_replica_group=None,
        stage_world_size=WORLD,
        expert_tp_size=1,
        fp32_grad_reduce=True,
        dp_scope_group=None,
    )
    torch.manual_seed(0)
    layers = [_Layer(config) for _ in range(LAYERS)]
    optimizer = torch.optim.SGD([param for layer in layers for param in layer.parameters()], lr=1.0)
    host = SimpleNamespace(
        _ep_config=config,
        _ep_layers=lambda: layers,
        _classify_deferred_params=lambda _: ([], [], []),
        _top_level_model=lambda: torch.nn.ModuleList(layers),
        optimizer=optimizer,
        state=SimpleNamespace(global_step=0),
        args=SimpleNamespace(max_grad_norm=1.0),
        parallelism_config=SimpleNamespace(is_tp_mode=False),
    )
    for name in (
        "_register_grad_sync_step_hooks",
        "_run_deferred_grad_sweep",
        "_sync_qlora_grads",
        "_grad_divide_deferring_optimizer",
    ):
        setattr(host, name, MethodType(getattr(DistributedTrainerMixin, name), host))
    if joined:
        host._register_grad_sync_step_hooks()
        host._register_grad_sync_step_hooks()  # a second optimizer build keeps the list
        assert len(host._router_params) == LAYERS
        assert not any(layer._grad_sync_hooks for layer in layers)
    torch.manual_seed(1 + rank)
    sums, reduce = [], dist.all_reduce

    def counted(tensor, *args, op=dist.ReduceOp.SUM, **kwargs):
        sums.extend([1] if op == dist.ReduceOp.SUM else [])
        return reduce(tensor, *args, op=op, **kwargs)

    with patch.object(dist, "all_reduce", counted):
        sum(layer.router(torch.randn(4, 5)).square().sum() for layer in layers).backward()
        host._run_deferred_grad_sweep()
    return [layer.router.weight.grad for layer in layers], len(sums)


def _worker(rank: int, out: str) -> None:
    (hooked, hook_calls), (joined, joined_calls) = _train(rank, False), _train(rank, True)
    equal = all(torch.equal(one, other) for one, other in zip(hooked, joined, strict=True))
    with open(f"{out}.{rank}", "w") as fh:
        json.dump({"equal": equal, "calls": [hook_calls, joined_calls], "grad": joined[0].tolist()}, fh)


def test_one_collective_gives_the_hooks_gradients(tmp_path):
    run_gloo_ranks(_worker, WORLD, str(tmp_path / "grads"))
    results = [json.loads((tmp_path / f"grads.{rank}").read_text()) for rank in range(WORLD)]
    for result in results:
        assert result["equal"]
        assert result["calls"] == [LAYERS, 1]
    assert results[0]["grad"] == results[1]["grad"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
