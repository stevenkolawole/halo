#!/usr/bin/env python
"""FSDP2 groups kept gathered at fixed addresses train a tiny dense model as plain FSDP2 does, bit for bit, on two gloo
ranks: the new shards are gathered in place after each optimizer step, and a pass run with the reductions held (as a
CUDA-graph capture runs) reduces nothing and leaves the attached gradients in place."""

import json

import pytest
import torch
import torch.distributed as dist

import halo.distributed.fsdp as fsdp
from halo.distributed.kept_gathers import (
    gathered_addresses,
    gathered_trainable_parameters,
    keep_gathered,
    reductions_held,
    regather_in_place,
)
from halo.distributed.mesh import build_dp_mesh
from tests.common.gloo import run_gloo_ranks
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

WORLD = 2
STEPS = 3
TOKENS = 12


def _sharded_grads(model) -> list[list[float]]:
    """Every parameter's full gradient, read from its shard. COLLECTIVE."""
    groups = fsdp.fsdp2_param_groups(model)
    return [
        fsdp_param.sharded_param.grad.full_tensor().flatten().tolist()
        for group in groups
        for fsdp_param in group.fsdp_params
        if fsdp_param.sharded_param.grad is not None
    ]


def _train(rank: int, mode: str) -> dict:
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES["qwen3"])
    fsdp._apply_fsdp2(
        model,
        build_dp_mesh(WORLD, device_type="cpu"),
        compute_dtype=torch.float32,
        fp32_reduce=True,
        topology="1D full-shard",
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    groups = None
    if mode != "plain":
        groups = keep_gathered(model)
        if mode != "stale":
            optimizer.register_step_post_hook(lambda *_: regather_in_place(groups))
    buffers: dict[int, torch.Tensor] = {}
    out = {"losses": [], "grads": [], "addresses": [], "held_kept_buffers": []}
    for step in range(STEPS):
        generator = torch.Generator().manual_seed(100 * step + rank)
        input_ids = torch.randint(0, model.config.vocab_size, (1, TOKENS), generator=generator)
        trained = gathered_trainable_parameters(groups) if groups is not None else None
        if trained is not None:
            for parameter in trained:
                buffer = buffers.setdefault(id(parameter), torch.zeros_like(parameter))
                buffer.zero_()
                parameter.grad = buffer
        if mode == "held" and trained is not None:
            # A capture's warm-up: a full pass with a zero incoming gradient, its reductions held.
            with reductions_held(groups):
                logits = model(input_ids=input_ids).logits
                logits.backward(torch.zeros_like(logits))
            out["held_kept_buffers"].append(all(parameter.grad is buffers[id(parameter)] for parameter in trained))
        loss = model(input_ids=input_ids, labels=input_ids).loss
        loss.backward()
        out["losses"].append(loss.item())
        out["grads"].append(_sharded_grads(model))
        if groups is not None:
            out["addresses"].append(gathered_addresses(groups))
        optimizer.step()
        optimizer.zero_grad()
    return out


def _gloo_coalesces() -> bool:
    """Whether this build's gloo runs a coalesced all-gather; NCCL, which the real path uses, does."""
    out = torch.zeros(WORLD)
    try:
        with dist._coalescing_manager(group=dist.group.WORLD, device=torch.device("cpu")):
            dist.all_gather_into_tensor(out, torch.ones(1))
    except Exception:  # noqa: BLE001 - the backend's error type is not public
        return False
    return True


def _worker(rank: int, path: str) -> None:
    if not _gloo_coalesces():
        if rank == 0:
            with open(path, "w") as handle:
                json.dump({"unsupported": True}, handle)
        dist.barrier()
        return
    results = {mode: _train(rank, mode) for mode in ("plain", "kept", "held", "stale")}
    if rank == 0:
        with open(path, "w") as handle:
            json.dump(results, handle)
    dist.barrier()


def test_kept_gathers_train_as_plain_fsdp2_bitwise(tmp_path):
    path = tmp_path / "results.json"
    run_gloo_ranks(_worker, WORLD, str(path))
    results = json.loads(path.read_text())
    if results.get("unsupported"):
        pytest.skip("this gloo build cannot coalesce collectives; the kept gathers need NCCL (run on a GPU host)")
    plain, kept, held, stale = (results[mode] for mode in ("plain", "kept", "held", "stale"))
    assert kept["losses"] == plain["losses"] and kept["grads"] == plain["grads"]
    assert held["losses"] == plain["losses"] and held["grads"] == plain["grads"]
    assert held["held_kept_buffers"] == [True] * (STEPS - 1)
    # Gathered from step 1 on, and never moved.
    assert len({tuple(addresses) for addresses in kept["addresses"] if addresses}) == 1 and kept["addresses"][-1]
    # Without the in-place gather the kept copy goes stale from the second step.
    assert stale["losses"][0] == plain["losses"][0] and stale["losses"][1:] != plain["losses"][1:]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
