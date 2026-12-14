#!/usr/bin/env python
"""HALO_ADAMW_STATIC_TABLES: fused AdamWBF16 launches that read their index and scalar tables, and the deferred clip
scale, at fixed addresses give the per-step launches' update bit for bit over 4 steps (fresh gradients, steps and seeds
each time, clip scale on and off, gradients re-created on odd steps) and keep those addresses; once captured, a launch
whose first gradient moved refuses the step. Under Triton's interpreter in a fresh process."""

from collections import defaultdict

import pytest
import torch

from halo.optimizers.adamw_bf16 import AdamWBF16, _fused_update, _FusedUpdate, _StaticLaunches
from tests.common.repo import probe_findings

_MARKER = "STATIC_ADAMW_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from collections import defaultdict
import math
import torch
from halo.optimizers.adamw_bf16 import (
    _MAX_TENSORS_PER_LAUNCH, _SR_KEY, _FusedUpdate, _StaticLaunches, _divisibility, _launch_fused, _launch_tables,
)
from halo.optimizers.stochastic_rounding import sr_param_index, sr_seed_pair
from tests.common.adamw_bf16_reference import BETAS, CASE, EPS, LR, _case_tensors

found = []
per_step, static = _case_tensors("cpu"), _case_tensors("cpu")
launches = _StaticLaunches()
generator = torch.Generator().manual_seed(7)
addresses = None
for step_shift, grad_scale in enumerate((None, torch.tensor(0.3), torch.tensor(0.7), None)):
    # On odd steps the static side's gradients are new tensors at the same offsets of a new buffer, as after
    # zero_grad(set_to_none=True).
    if step_shift % 2:
        buffer = torch.empty_like(static[1][0]._base)
        static[1] = [buffer.as_strided(g.shape, g.stride(), g.storage_offset()) for g in static[1]]
    for i, (n, _, _, _) in enumerate(CASE):
        fresh = torch.randn(n, generator=generator).to(per_step[1][i].dtype)
        per_step[1][i].copy_(fresh)
        static[1][i].copy_(fresh)
    groups = (defaultdict(list), defaultdict(list))
    for i, (n, step, wd, _) in enumerate(CASE):
        if not n:
            continue
        step += step_shift
        seed = sr_seed_pair(_SR_KEY, step, sr_param_index(f"p{{i}}"))[0]
        hparams = (BETAS[0], BETAS[1], LR / (1.0 - BETAS[0] ** step), math.sqrt(1.0 - BETAS[1] ** step), EPS,
                   1.0 - LR * wd, 1.0 - BETAS[0], 1.0 - BETAS[1])
        for roles, group in zip((per_step, static), groups):
            tensors = tuple(role[i] for role in roles)
            update = _FusedUpdate(tensors[0], tensors, hparams, seed, _divisibility(tensors))
            group[update.group_key].append(update)
    for live in groups[0].values():
        index, hparams, num_programs = _launch_tables(live)
        _launch_fused(live, index, hparams, num_programs, grad_scale, None, _MAX_TENSORS_PER_LAUNCH)
    launches.pending = [list(live) for live in groups[1].values()]
    launches.refresh(grad_scale, None)
    launches.run(grad_scale, None, _MAX_TENSORS_PER_LAUNCH)
    held = [launches._index.data_ptr(), launches._hparams.data_ptr()]
    if addresses is not None and held != addresses:
        found.append(f"step {{step_shift}} moved the tables")
    addresses = held
    for role, name in enumerate(("param", "grad", "exp_avg", "exp_avg_sq")):
        for i, (want, got) in enumerate(zip(per_step[role], static[role], strict=True)):
            if not torch.equal(want, got):
                found.append(f"step {{step_shift}} {{name}}[{{i}}]")
# Once captured, a moved first gradient must refuse the step: the graph would replay the old pointer.
launches._captured = launches._signature(None, None)
launches.pending = [[u._replace(tensors=(u.tensors[0], u.tensors[1].clone(), *u.tensors[2:])) for u in live]
                    for live in groups[1].values()]
try:
    launches.refresh(None, None)
    found.append("a moved gradient after capture did not raise")
except RuntimeError:
    pass
if all(torch.equal(a, b) for a, b in zip(per_step[0], _case_tensors("cpu")[0])):
    found.append("no parameter moved: the comparison is blind")
print({_MARKER!r} + "|".join(found))
"""


def test_static_tables_step_as_the_per_step_tables_bit_for_bit():
    assert probe_findings(_PROBE, _MARKER) == []


def test_a_deferred_clip_scale_lands_in_one_tensor_across_steps():
    weight = torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
    optimizer = AdamWBF16([{"params": [weight], "param_names": ["w"]}], static_tables=True)
    optimizer.defer_grad_scale(torch.tensor(0.5))
    held = optimizer._grad_scale
    optimizer.zero_grad()
    optimizer.defer_grad_scale(torch.tensor(0.25))
    assert optimizer._grad_scale is held and held.item() == 0.25


def _launches(groups, state) -> list[list[_FusedUpdate]]:
    """Every fused update built afresh and grouped by launch, as the full step does."""
    pending = defaultdict(list)
    for group in groups:
        for p, name in zip(group["params"], group["param_names"], strict=True):
            if p.grad is not None:
                update = _fused_update(p, name, state[p], group)
                pending[update.group_key].append(update)
    return list(pending.values())


def _full_tables(groups, state) -> tuple[torch.Tensor, torch.Tensor]:
    launches = _StaticLaunches()
    launches.pending = _launches(groups, state)
    launches.refresh(None, None)
    return launches._host


def test_fast_refresh_writes_the_tables_a_full_rebuild_writes():
    """Steps 2 to 5 from the remembered plan (two groups, a parameter without a gradient, a learning-rate change at
    step 4) write the flat tables of a full rebuild bit for bit; a re-created gradient falls back to the full path."""
    generator = torch.Generator().manual_seed(3)
    params = [torch.nn.Parameter(torch.randn(n, generator=generator).bfloat16()) for n in (4096, 300, 1, 70000, 512)]
    for p in params[:4]:
        p.grad = torch.randn(p.shape, generator=generator).bfloat16()
    hyper = {"lr": 3e-4, "betas": (0.9, 0.95), "eps": 1e-8}
    groups = [
        {"params": params[:3], "param_names": ["a", "b", "c"], "weight_decay": 0.1, **hyper},
        {"params": params[3:], "param_names": ["d", "e"], "weight_decay": 0.0, **hyper},
    ]
    state = {p: {"step": 1, "exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.zeros_like(p)} for p in params}
    fast = _StaticLaunches()
    fast.pending = _launches(groups, state)
    fast.refresh(None, None)
    fast.remember(groups, state)
    for step in range(2, 6):
        if step == 4:
            groups[0]["lr"] = 1e-4
        assert fast.fast_refresh(groups, state, None, None)
        assert all(held["step"] == step for held in state.values())
        want = _full_tables(groups, state)
        assert torch.equal(fast._host[0], want[0]) and torch.equal(fast._host[1], want[1]), step
    params[0].grad = params[0].grad.clone()
    assert not fast.fast_refresh(groups, state, None, None)
    assert all(held["step"] == 5 for held in state.values())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
