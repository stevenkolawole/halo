#!/usr/bin/env python
"""Pairs forwarded on the rank with room and experts seated by load, alone and together, train what SMPO trains with both
at home: loss, metrics, every gradient and the weights, on a tiny GPT-OSS whose experts gloo ranks split."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from datasets import Dataset

import halo.distributed.expert_parallel.config as ep_config_module
from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.moe_layer.expert_seats import ExpertPlacement
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.optimizers.adamw_bf16 import AdamWBF16
from tests.common.ep_gloo import use_gloo_dispatch
from tests.common.gloo import run_gloo_ranks
from tests.cpu.trainers import test_smpo_row_layouts as layouts

# Plans follow steps 1 and 2, so steps 2 and 3 run on seats chosen by load.
STEPS = ("one_long_pair", "a_rank_moves_every_pair_away", "uneven")
ARMS = {"home": (False, False), "moved": (True, False), "placed": (False, True), "both": (True, True)}
# The weights stay put at a learning rate of 0, so a step differs by its own rounding only: the limits of one step. The
# second limits are those of the placement's tests.
LIMITS = {0.0: {"values": 2e-6, "grads": 5e-5, "weights": 0.0}, 1e-3: {"values": 2e-5, "grads": 1e-4, "weights": 5e-4}}
# Adam's usual 1e-8 is the size of the rounding noise in gradients that are zero, as a few of a key bias are: it would step
# them by a learning rate in a random direction, in two layouts that move nothing too.
EPSILON = 1e-3


def _by_expert_id(model: torch.nn.Module, read) -> dict[str, torch.Tensor]:
    """COLLECTIVE. ``read`` of every parameter, an expert parameter's whole and in the order of the expert ids."""
    out = {name: read(param).clone() for name, param in model.named_parameters()}
    for path, layer in named_ep_layers(model):
        for attr, param in layer.expert_named_params():
            rows = [torch.empty_like(param) for _ in range(dist.get_world_size())]
            dist.all_gather(rows, read(param).contiguous())
            whole = torch.cat(rows).detach()
            seats = layer.expert_seats
            out[f"{path}.{attr}"] = whole if seats is None else whole[torch.tensor(seats.seating).argsort()]
    return out


def _train(trainer, rows: range, placed: bool, lr: float) -> SimpleNamespace:
    world = dist.get_world_size()
    config = EPConfig(ep_size=world, stage_world_size=world, nvlink_domain_size=world, experts_fsdp_managed=False)
    with torch.no_grad():
        for layer in trainer.model.model.layers:
            # The first rank's experts take more than their share, so the plan has something to move.
            layer.mlp.router.bias[: layer.mlp.router.bias.numel() // world] += 1.0
    apply_ep_layers(trainer.model, config)
    trainer.model.train()
    layers = [layer for _, layer in named_ep_layers(trainer.model)]
    experts = {id(param) for layer in layers for _, param in layer.expert_named_params()}
    optimizer = AdamWBF16(trainer.model.named_parameters(), lr=lr, eps=EPSILON, weight_decay=0.01)
    placement = ExpertPlacement(layers, optimizer) if placed else None
    run = SimpleNamespace(values=[], grads=[], weights=[], reseated=[], tokens=[])
    trainer.model.model.layers[0].register_forward_pre_hook(lambda _, args: run.tokens.append(args[0].shape[1]))
    for spread in STEPS:
        data = Dataset.from_list(layouts._spread(spread))
        trainer.train_dataset = trainer._prepare_dataset(data, layouts._tokenizer(), trainer.args, "train")
        run.reseated.append(placed and any(not layer.expert_seats.at_home for layer in layers))
        values, _ = layouts._step(trainer, rows)
        for param in trainer.model.parameters():
            if param.grad is not None:
                if id(param) not in experts:
                    dist.all_reduce(param.grad)
                param.grad /= world
        run.values.append({name: torch.as_tensor(value).clone() for name, value in values.items()})
        run.grads.append(_by_expert_id(trainer.model, lambda p: torch.zeros_like(p) if p.grad is None else p.grad))
        if placed:
            placement.before_step()
        optimizer.step()
        optimizer.zero_grad()
        if placed:
            placement.after_step()
        run.weights.append(_by_expert_id(trainer.model, lambda p: p.detach()))
    return run


def _largest_gaps(run: SimpleNamespace, home: SimpleNamespace) -> dict[str, tuple[float, int, str]]:
    """Over all ranks, per kind the largest gap with its step and tensor; a value's is absolute below 1."""
    worst = {}
    for kind, floor in (("values", 1.0), ("grads", 1e-12), ("weights", 1e-12)):
        gaps = [(0.0, 0, "")]
        for step, (actual, expected) in enumerate(zip(getattr(run, kind), getattr(home, kind), strict=True)):
            assert actual.keys() == expected.keys()
            for name, tensor in expected.items():
                gap = (actual[name] - tensor).abs().max() / tensor.abs().max().clamp(min=floor)
                gaps.append((gap.item(), step, name))
        everyone = [None] * dist.get_world_size()
        dist.all_gather_object(everyone, max(gaps))
        worst[kind] = max(everyone)
    return worst


@layouts.reference_kernel()
def _rank(rank: int, tmp_path: str, per_rank: int, lr: float) -> None:
    use_gloo_dispatch()
    ep_config_module.supports_grouped_mm = lambda: False
    rows, runs = range(rank * per_rank, (rank + 1) * per_rank), {}
    for arm, (moves, placed) in ARMS.items():
        args = {"per_device_train_batch_size": per_rank, **layouts.CLIPS["partial_floor"]}
        moving, staying = layouts._trainers(f"{tmp_path}/{arm}", rank, **args)
        runs[arm] = _train(moving if moves else staying, rows, placed, lr)
    worst = {arm: _largest_gaps(run, runs["home"]) for arm, run in runs.items() if arm != "home"}
    if rank == 0:
        for arm, gaps in worst.items():
            print(f"GAPS {dist.get_world_size()} ranks, lr {lr}, {arm}: {gaps}", flush=True)
    # Both changes are in force where they are compared.
    assert runs["placed"].reseated == runs["both"].reseated == [False, True, True]
    slowest = torch.tensor([runs["home"].tokens, runs["moved"].tokens, runs["both"].tokens])
    dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
    assert (slowest[1, :2] < slowest[0, :2]).all() and slowest[1].equal(slowest[2])
    over = {arm: gap for arm, gaps in worst.items() for kind, gap in gaps.items() if gap[0] > LIMITS[lr][kind]}
    assert not over, over


@pytest.mark.parametrize("lr", sorted(LIMITS))
@pytest.mark.parametrize("ranks", [2, 4])
def test_moved_pairs_and_placed_experts_train_as_at_home(tmp_path, ranks, lr):
    run_gloo_ranks(_rank, ranks, str(tmp_path), 8 // ranks, lr)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
