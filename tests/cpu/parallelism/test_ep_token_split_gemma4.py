#!/usr/bin/env python
"""Gemma 4 with its expert rows split per forward (``HALO_EP_TOKEN_SPLIT``) trains what it trains unsplit: log-probs,
the clipped norm, every gradient and the weights over 2 steps of 2 forwards, on a tiny Gemma 4 over 4 gloo ranks with
routing skewed so that copies are made and a third rank's rows reach a copy."""

import copy
import datetime
from unittest import mock

import pytest
import torch

import halo.distributed.expert_parallel.moe_layer.layer as layer_module
import halo.distributed.expert_parallel.moe_layer.token_split as token_split_module
import halo.trainers.parallelism.grad_sync as grad_sync_module
from halo.distributed.expert_parallel.moe_layer.token_split import plan_token_split
from tests.common.ep_gloo import use_gloo_dispatch
from tests.common.gloo import run_gloo_ranks
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model
from tests.cpu.parallelism.test_ep_expert_placement import EXPERTS, PLACED, TOP_K, VOCAB, _batches, _ep_trainer, _gap

PG_TIMEOUT = datetime.timedelta(seconds=240)
WORLD, STEPS = 4, 2
# Experts 0 and 1 (rank 0's) are in nearly every token's top 4 and experts 6 and 7 (rank 3's) in nearly none.
ROUTER_BIAS = [3.0, 3.0, 0.0, 0.0, 0.0, 0.0, -3.0, -3.0]
# float32 throughout: the split only regroups rows and adds each copy's gradient to its owner's in another order.
LOSS_TOLERANCE, GRAD_TOLERANCE = 1e-6, 1e-5
# Adam divides a gradient by its own size, so weights get the placement test's bound for equal sums in another order.
WEIGHT_TOLERANCE = PLACED["weights"]


def _tiny_gemma4() -> torch.nn.Module:
    """Gemma 4's router has no bias, so one is added to its projection; both arms start from this same model."""
    torch.manual_seed(0)
    overrides = {"vocab_size": VOCAB, "num_experts": EXPERTS, "top_k_experts": TOP_K, "initializer_range": 0.1}
    model = tiny_family_model(TINY_MOE_FAMILIES["gemma4_text"], overrides=overrides)
    for layer in model.model.layers:
        proj = layer.router.proj
        biased = torch.nn.Linear(proj.in_features, proj.out_features, bias=True)
        with torch.no_grad():
            biased.weight.copy_(proj.weight)
            biased.bias.copy_(torch.tensor(ROUTER_BIAS))
        layer.router.proj = biased
    return model


def _worker(rank: int, world: int, out: str) -> None:
    use_gloo_dispatch()
    start = _tiny_gemma4()
    runs, plans = {}, []

    def recorded(every, *args, **kwargs):
        copies = plan_token_split(every, *args, **kwargs)
        total = [sum(column) for column in zip(*every, strict=True)]
        # A rank that is neither owner nor helper and still sends rows to the copy.
        third = [
            any(
                r not in (owner, helper) and sum(row[expert] for row in every[: r + 1]) > total[expert] - rows
                for r in range(world)
            )
            for expert, owner, helper, rows in copies
        ]
        plans.append({"copies": copies, "third": any(third)})
        return copies

    for arm in ("whole", "split"):
        on = arm == "split"
        with (
            mock.patch.object(layer_module, "TOKEN_SPLIT", on),
            mock.patch.object(grad_sync_module, "TOKEN_SPLIT", on),
            mock.patch.object(token_split_module, "plan_token_split", recorded),
        ):
            trainer = _ep_trainer(copy.deepcopy(start), world, placed=False, grouped=True)
            runs[arm] = [trainer.step(_batches(step, rank)) for step in range(STEPS)]
    result = {
        "loss": [_gap(s["logps"], w["logps"]) for s, w in zip(runs["split"], runs["whole"], strict=True)],
        "norm": [_gap(s["norm"], w["norm"]) for s, w in zip(runs["split"], runs["whole"], strict=True)],
        "grads": [_gap(s["grads"], w["grads"]) for s, w in zip(runs["split"], runs["whole"], strict=True)],
        "weights": [_gap(s["weights"], w["weights"]) for s, w in zip(runs["split"], runs["whole"], strict=True)],
        "plans": plans,
    }
    torch.save(result, f"{out}.{rank}")


@pytest.fixture(scope="module")
def ranks(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("gemma4_token_split") / "run")
    run_gloo_ranks(_worker, WORLD, WORLD, out, pg_timeout=PG_TIMEOUT)
    return [torch.load(f"{out}.{rank}", weights_only=False) for rank in range(WORLD)]


def test_split_trains_what_the_whole_layout_trains(ranks):
    for run in ranks:
        assert max(run["loss"]) <= LOSS_TOLERANCE, run["loss"]
        assert max(run["norm"]) <= LOSS_TOLERANCE, run["norm"]
        assert max(run["grads"]) <= GRAD_TOLERANCE, run["grads"]
        assert max(run["weights"]) <= WEIGHT_TOLERANCE, run["weights"]
    worst = {kind: max(max(run[kind]) for run in ranks) for kind in ("loss", "norm", "grads", "weights")}
    print(f"\nlargest relative gaps {worst}")


def test_every_split_forward_moves_rows_to_copies(ranks):
    """Otherwise the comparison above could pass on a split that never moved a row."""
    plans = ranks[0]["plans"]
    # 2 decoder layers x 2 forwards x 2 steps of the split arm; the whole arm never plans.
    assert len(plans) == 2 * 2 * STEPS, len(plans)
    assert all(plan["copies"] for plan in plans), plans
    assert any(plan["third"] for plan in plans), plans
    print(f"copies per layer and forward: {[len(plan['copies']) for plan in plans]}")


def test_plan_trims_the_busiest_rank_to_the_target():
    """Two ranks of four experts, rank 0 holding 80 of the 97 rows each rank routes."""
    every = [[40, 30, 5, 5, 5, 5, 1, 1], [40, 30, 5, 5, 5, 5, 1, 1]]
    ranks = len(every)
    copies = plan_token_split(every)
    load = [sum(column) for column in zip(*every, strict=True)]
    held = [sum(load[r * 4 : (r + 1) * 4]) for r in range(ranks)]
    for expert, owner, helper, rows in copies:
        assert owner == expert // 4 and helper != owner and 0 < rows <= load[expert]
        held[owner] -= rows
        held[helper] += rows
    assert copies and max(held) * ranks * 20 <= sum(held) * 21, (copies, held)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
