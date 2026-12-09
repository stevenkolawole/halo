#!/usr/bin/env python
"""Experts seated by load train what experts seated by id train: log-probs, loss, every gradient, the weights and the
optimizer state, on a tiny GPT-OSS and a tiny Mistral 4 over gloo ranks, against the fixed layout and against the
undistributed model."""

import copy
import datetime
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from accelerate.state import GradientState

import halo.distributed.expert_parallel.config as ep_config_module
from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.moe_layer.expert_seats import (
    ExpertPlacement,
    busiest_load,
    find_placement_refusal,
    plan_seating,
)
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.optimizers.muon import build_muon_optimizer
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.preference.smpo import SMPOTrainer
from tests.common.ep_gloo import by_expert_id, use_gloo_dispatch
from tests.common.gloo import run_gloo_ranks
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

PG_TIMEOUT = datetime.timedelta(seconds=240)
EXPERTS, TOP_K, VOCAB = 8, 4, 128
ROWS_PER_RANK, LENGTH = 2, 40
# Plans follow steps 1, 2 and 4. The save after step 2 sends the experts home, so step 3 runs there and step 4 does not.
STEPS, SAVED_AFTER, ACCUMULATION = 4, 2, 2
LEARNING_RATE = 1e-3
# Largest difference relative to the largest entry of the same tensor, in fp32, from equal sums taken in another order.
# Adam divides a gradient by its own size, so a weight whose gradient is near zero moves by far more than its rounding.
PLACED = {"logps": 2e-5, "norm": 2e-5, "grads": 1e-4, "weights": 5e-4, "state": 1e-4}
# Halo's fixed layout itself is this far from the undistributed model after 3 steps: 2e-5, 7e-5 and 4e-4, measured.
UNDISTRIBUTED = {"logps": 1e-4, "grads": 3e-4, "weights": 1e-3}
# Router bias per expert. Skewed: expert 1 takes a slot of every token and expert 5 none, but every rank has work.
# Idle: experts 6 and 7 take none, so with four ranks the last rank skips every step.
ROUTER_BIAS = {
    "skewed": [0, 50, 0, 0, 0, -50, 0, 0],
    "mild": [1, 1, 1, 1, 0, 0, 0, 0],
    "idle": [0, 50, 0, 0, 0, 0, -50, -50],
}


class _Trainer(DistributedTrainerMixin):
    """The mixin's own sweep, clip and optimizer hooks around a plain loop."""

    def __init__(self, model: torch.nn.Module, ep_config: EPConfig, *, placed: bool):
        self.model = model
        self.args = SimpleNamespace(max_grad_norm=0.5)
        self.parallelism_config = SimpleNamespace(
            is_tp_mode=False, is_cp_mode=False, is_pp_mode=False, has_ep_group=True
        )
        self.accelerator = SimpleNamespace()
        self.state = SimpleNamespace(global_step=0)
        self._ep_config = ep_config
        self._supports_expert_placement = placed
        self._device_mesh = self._pp_stage_group = self._pp_chain_group = None
        self._fsdp_wrapped = False
        self._param_id_caches = {}
        self._install_ep_clip()
        self.optimizer = AdamWBF16(model.named_parameters(), lr=LEARNING_RATE, weight_decay=0.01)
        self._register_grad_sync_step_hooks()
        self._install_expert_placement()

    def step(self, batches: list[torch.Tensor]) -> dict:
        """COLLECTIVE. One optimizer step on this rank's ``batches``; what it saw, by expert id, gradients unclipped."""
        self.model.train()
        seatings = [_seating(layer) for _, layer in named_ep_layers(self.model)]
        received = _count_received(self.model)
        logps = []
        for index, ids in enumerate(batches):
            GradientState()._set_sync_gradients(index == len(batches) - 1)
            logp = _log_probs(self.model, ids)
            (-logp.mean() / len(batches)).backward()
            logps.append(logp.detach())
        ep_params = self._get_ep_param_ids()
        for param in self.model.parameters():
            if id(param) not in ep_params:
                dist.all_reduce(param.grad)
                param.grad.div_(dist.get_world_size())
        norm = self.accelerator.clip_grad_norm_(self.model.parameters(), 1e9)
        grads = by_expert_id(self.model, lambda p: torch.zeros_like(p) if p.grad is None else p.grad)
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.state.global_step += 1
        return {
            "logps": torch.stack(logps),
            "norm": norm.detach().clone(),
            "grads": grads,
            "weights": by_expert_id(self.model, lambda p: p.detach()),
            "state": self.optimizer_state(),
            "seatings": seatings,
            "received": received,
        }

    def optimizer_state(self) -> dict[str, torch.Tensor]:
        def entry(key: str):
            return lambda p: self.optimizer.state.get(p, {}).get(key, torch.zeros_like(p))

        return {
            f"{key}.{name}": tensor
            for key in ("exp_avg", "exp_avg_sq")
            for name, tensor in by_expert_id(self.model, entry(key)).items()
        }


def _seating(layer) -> list[int]:
    return list(range(EXPERTS)) if layer.expert_seats is None else list(layer.expert_seats.seating)


def _count_received(model: torch.nn.Module) -> list[int]:
    """Expert slots each layer computes on this rank from here on, filled in by the dispatches."""
    layers = [layer for _, layer in named_ep_layers(model)]
    totals = [0] * len(layers)
    for index, layer in enumerate(layers):
        compute = type(layer)._compute_experts

        def counted(*args, recv_counts, _index=index, _layer=layer, _compute=compute, **kwargs):
            totals[_index] += sum(recv_counts)
            return _compute(_layer, *args, recv_counts=recv_counts, **kwargs)

        layer._compute_experts = counted
    return totals


def _log_probs(model: torch.nn.Module, ids: torch.Tensor) -> torch.Tensor:
    logits = model(input_ids=ids, use_cache=False).logits[:, :-1]
    return logits.log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)


def _bias_gpt_oss_router(model: torch.nn.Module, bias: torch.Tensor) -> None:
    for layer in model.model.layers:
        layer.mlp.router.bias.copy_(bias)


def _bias_mistral4_router(model: torch.nn.Module, bias: torch.Tensor) -> None:
    """Mistral 4's router has no bias: a first feature of every token that no layer writes stays positive at every
    router, which weighs it per expert, so an expert at -50 gets no token at all."""
    model.model.embed_tokens.weight[:, 0] = 1
    for layer in model.model.layers:
        layer.self_attn.o_proj.weight[0] = 0
        layer.mlp.shared_experts.down_proj.weight[0] = 0
        layer.mlp.experts.down_proj[:, 0] = 0
        layer.mlp.gate.weight[:, 0] = bias / 5


# Each family's expert count field, the lever that skews its routing, and whether transformers stores its experts as
# ``F.linear`` weights, which the EP layer keeps transposed. Mistral 4 routes within its 3 best groups of 2 experts, so
# the group mask picks the experts before the seats move them.
FAMILIES = {
    "gpt_oss": ({"num_local_experts": EXPERTS}, _bias_gpt_oss_router, False),
    "mistral4": ({"n_routed_experts": EXPERTS, "n_group": 4, "topk_group": 3}, _bias_mistral4_router, True),
}


def _tiny_model(family: str, routing: str) -> torch.nn.Module:
    torch.manual_seed(0)
    fields, bias_router, _ = FAMILIES[family]
    overrides = {
        "num_hidden_layers": 2,
        "vocab_size": VOCAB,
        "num_experts_per_tok": TOP_K,
        "initializer_range": 0.1,
        **fields,
    }
    model = tiny_family_model(TINY_MOE_FAMILIES[family], overrides=overrides)
    with torch.no_grad():
        bias_router(model, torch.tensor(ROUTER_BIAS[routing], dtype=torch.float32))
    return model


def _batches(step: int, rank: int) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(100 * step + rank)
    return [torch.randint(2, VOCAB, (ROWS_PER_RANK, LENGTH), generator=generator) for _ in range(ACCUMULATION)]


def _ep_trainer(model: torch.nn.Module, world: int, *, placed: bool, grouped: bool) -> _Trainer:
    """COLLECTIVE. ``model`` is taken over."""
    ep_config_module.supports_grouped_mm = lambda: grouped
    config = EPConfig(ep_size=world, stage_world_size=world, nvlink_domain_size=world, experts_fsdp_managed=False)
    apply_ep_layers(model, config)
    return _Trainer(model, config, placed=placed)


def _save(trainer: _Trainer) -> tuple[dict[str, torch.Tensor], dict]:
    """COLLECTIVE: the gathered weights and this rank's optimizer shard, as a checkpoint holds them."""
    trainer._send_experts_home()
    weights = {name: p.detach().clone() for name, p in trainer.model.named_parameters() if ".mlp." not in name}
    for path, layer in named_ep_layers(trainer.model):
        weights.update(layer.gather_layer_state_dict(path))
    weights = {name: tensor.clone() for name, tensor in weights.items()}
    return weights, copy.deepcopy(trainer.optimizer.state_dict())


def _worker(rank: int, world: int, family: str, routing: str, grouped: bool, out: str) -> None:
    """Compares here and leaves only numbers, since every step holds the model's gradients, weights and moments."""
    use_gloo_dispatch()
    start = _tiny_model(family, routing)
    runs = {}
    for kind in ("fixed", "placed"):
        trainer = _ep_trainer(copy.deepcopy(start), world, placed=kind == "placed", grouped=grouped)
        steps = []
        for step in range(STEPS):
            steps.append(trainer.step(_batches(step, rank)))
            if step + 1 == SAVED_AFTER:
                refused = _gather_refuses(trainer)
                saved = _save(trainer)
        runs[kind] = {"steps": steps, "saved": saved, "final": _save(trainer), "refused": refused}
    fixed, placed = runs["fixed"], runs["placed"]
    resumed_model = copy.deepcopy(start)
    weights, optimizer = placed["saved"]
    resumed_model.load_state_dict(weights)
    resumed = _ep_trainer(resumed_model, world, placed=True, grouped=grouped)
    resumed.optimizer.load_state_dict(copy.deepcopy(optimizer))
    resumed_steps = [resumed.step(_batches(step, rank)) for step in range(SAVED_AFTER, STEPS)]
    result = {
        "steps": [_step_gaps(*pair) for pair in zip(placed["steps"], fixed["steps"], strict=True)],
        "resumed": [_step_gaps(*pair) for pair in zip(resumed_steps, placed["steps"][SAVED_AFTER:], strict=True)],
        "checkpoints": [_checkpoint_gaps(placed[moment], fixed[moment], start) for moment in ("saved", "final")],
        "refused": placed["refused"],
        "seatings": [step["seatings"] for step in placed["steps"]],
        "received": {kind: [step["received"] for step in run["steps"]] for kind, run in runs.items()},
    }
    if rank == 0:
        result["undistributed"] = _undistributed_gaps(start, placed, world, family, routing, grouped)
    torch.save(result, f"{out}.{rank}")


def _step_gaps(actual: dict, expected: dict) -> dict[str, float]:
    return {kind: _gap(actual[kind], expected[kind]) for kind in PLACED}


def _checkpoint_gaps(actual: tuple, expected: tuple, start: torch.nn.Module) -> dict[str, float]:
    """Weights and optimizer shard of two saves, whose names, groups and step counts must be the same."""
    (weights, optimizer), (expected_weights, expected_optimizer) = actual, expected
    assert weights.keys() == dict(start.named_parameters()).keys()
    assert optimizer["param_groups"] == expected_optimizer["param_groups"]
    moments = []
    for shard in (optimizer, expected_optimizer):
        moments.append({(i, k): v for i, state in shard["state"].items() for k, v in state.items() if k != "step"})
    steps = [{i: int(state["step"]) for i, state in o["state"].items()} for o in (optimizer, expected_optimizer)]
    assert steps[0] == steps[1]
    return {"weights": _gap(weights, expected_weights), "state": _gap(*moments)}


def _ep_layout(model: torch.nn.Module, name: str, family: str) -> torch.Tensor:
    """The gradient of parameter ``name`` laid out as the EP layer stores it."""
    grad = model.get_parameter(name).grad
    return grad.transpose(1, 2) if FAMILIES[family][2] and ".experts." in name else grad


def _undistributed_gaps(
    start: torch.nn.Module, placed: dict, world: int, family: str, routing: str, grouped: bool
) -> dict:
    """The fixed layout shares the gloo dispatch with the placement; this reference shares nothing."""
    model = copy.deepcopy(start).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    worst = dict.fromkeys(UNDISTRIBUTED, 0.0)
    for step, actual in enumerate(placed["steps"]):
        logps = torch.stack([torch.stack([_log_probs(model, b) for b in _batches(step, r)]) for r in range(world)])
        (-logps.mean()).backward()
        worst["logps"] = max(worst["logps"], _gap(actual["logps"], logps[0].detach()))
        # The grouped layout stores gate and up apart, so there the final weights alone cover the experts.
        names = [name for name, _ in model.named_parameters() if not (grouped and ".experts." in name)]
        grads = {name.replace(".experts.", "."): _ep_layout(model, name, family) for name in names}
        worst["grads"] = max(worst["grads"], _gap({name: actual["grads"][name] for name in grads}, grads))
        optimizer.step()
        optimizer.zero_grad()
    weights, _ = placed["final"]
    for name, param in model.named_parameters():
        # A rank without a token leaves its experts alone; here they get a zero gradient and weight decay.
        rows = slice(6) if routing == "idle" and ".experts." in name else slice(None)
        worst["weights"] = max(worst["weights"], _gap(weights[name][rows], param.detach()[rows]))
    return worst


def _gap(actual, expected) -> float:
    """Largest difference relative to the largest entry of the same tensor; over a dict, of its worst tensor."""
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        return max(_gap(actual[name], tensor) for name, tensor in expected.items())
    return float((actual - expected).abs().max() / expected.abs().max().clamp(min=1e-12))


def _gather_refuses(trainer: _Trainer) -> bool:
    path, layer = named_ep_layers(trainer.model)[0]
    try:
        layer.gather_layer_state_dict(path)
    except RuntimeError as error:
        return "seated by load" in str(error)
    return False


CASES = [
    ("gpt_oss", 4, "skewed", False),
    ("gpt_oss", 4, "skewed", True),
    ("gpt_oss", 2, "mild", False),
    ("gpt_oss", 4, "idle", False),
    ("mistral4", 4, "skewed", False),
    ("mistral4", 4, "skewed", True),
    ("mistral4", 4, "idle", False),
]


@pytest.fixture(
    scope="module", params=CASES, ids=lambda c: f"{c[0]}-{c[1]}ranks-{c[2]}-{'grouped' if c[3] else 'loop'}"
)
def runs(request, tmp_path_factory):
    family, world, routing, grouped = request.param
    out = str(tmp_path_factory.mktemp("placement") / "run")
    run_gloo_ranks(_worker, world, world, family, routing, grouped, out, pg_timeout=PG_TIMEOUT)
    return request.param, [torch.load(f"{out}.{rank}", weights_only=False) for rank in range(world)]


def _within(gaps: dict[str, float], limits: dict[str, float]) -> bool:
    return all(gap <= limits[kind] for kind, gap in gaps.items())


def test_placement_trains_what_the_fixed_layout_trains(runs):
    for run in runs[1]:
        assert len(run["steps"]) == STEPS
        for gaps in run["steps"]:
            assert _within(gaps, PLACED), gaps


def test_placement_trains_what_the_undistributed_model_trains(runs):
    gaps = runs[1][0]["undistributed"]
    assert _within(gaps, UNDISTRIBUTED), gaps


def test_the_busiest_rank_gets_lighter(runs):
    """Otherwise the comparisons above could pass on experts that never moved."""
    (_, _, routing, _), ranks = runs
    for step in range(STEPS):
        moved = routing != "idle" and step not in (0, SAVED_AFTER)
        for layer in range(2):
            assert (ranks[0]["seatings"][step][layer] != list(range(EXPERTS))) == moved
            fixed, placed = ([run["received"][kind][step][layer] for run in ranks] for kind in ("fixed", "placed"))
            assert sum(fixed) == sum(placed)
            assert max(placed) < max(fixed) if moved else placed == fixed


def test_a_checkpoint_is_the_fixed_layouts_and_resumes(runs):
    (_, _, routing, _), ranks = runs
    for run in ranks:
        assert run["refused"] == (routing != "idle")
        for gaps in (*run["checkpoints"], *run["resumed"]):
            assert _within(gaps, PLACED), gaps


def test_a_moved_layer_steps_on_a_rank_without_tokens():
    """Its experts would otherwise come home with fewer steps than the rows they rejoin."""
    weights = [torch.nn.Parameter(torch.ones(2, 3)) for _ in range(2)]
    config = SimpleNamespace(dispatch_ep_group=None, dispatch_ep_rank=0, ep_size=2)
    layers = [
        SimpleNamespace(ep_config=config, num_experts=4, expert_named_params=lambda w=weight: [("w", w)])
        for weight in weights
    ]
    placement = ExpertPlacement(layers, torch.optim.AdamW(weights))
    placement._plan[1] = [0, 2, 1, 3]
    placement.before_step()
    assert weights[0].grad is None
    assert torch.equal(weights[1].grad, torch.zeros(2, 3))


class _WentHome(Exception):
    pass


# The trainers whose runs place experts.
PLACING_TRAINERS = [SMPOTrainer, OfflineGRPOTrainer]


@pytest.mark.parametrize("trainer_cls", [DistributedTrainerMixin, *PLACING_TRAINERS])
@pytest.mark.parametrize("method", ["save_model", "_load_from_checkpoint"])
def test_experts_go_home_before_a_checkpoint_is_touched(trainer_cls, method, monkeypatch, tmp_path):
    def send_home(self):
        raise _WentHome

    monkeypatch.setattr(DistributedTrainerMixin, "_send_experts_home", send_home)
    trainer = trainer_cls.__new__(trainer_cls)
    trainer.model = torch.nn.Linear(1, 1)
    monkeypatch.setattr(trainer, "_top_level_model", lambda: trainer.model, raising=False)
    args = {"save_model": (str(tmp_path / "out"),), "_load_from_checkpoint": ("x",)}
    with pytest.raises(_WentHome):
        getattr(trainer, method)(*args[method])
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize("ranks", [2, 4, 8])
def test_a_plan_seats_every_expert_once_and_never_worse_than_home(ranks):
    generator = torch.Generator().manual_seed(ranks)
    for _ in range(50):
        load = (torch.rand(32, generator=generator) ** 4 * 10_000).long().tolist()
        plan = plan_seating(load, ranks)
        assert sorted(plan) == list(range(32))
        assert busiest_load(load, plan, ranks) <= busiest_load(load, list(range(32)), ranks)
        assert busiest_load(load, plan, ranks) >= max(max(load), sum(load) / ranks)


def test_a_plan_swaps_experts_off_the_busiest_rank_where_greedy_seating_leaves_it_heavy():
    # Heaviest first onto the idlest rank gives 20 against 18 (8+7+4+1 on one rank, 8+7+2+1 on the other); one swap gives 19.
    load = [4, 2, 8, 1, 7, 7, 1, 8]
    assert busiest_load(load, plan_seating(load, 2), 2) == 19


def _refusal_layer(**changes) -> SimpleNamespace:
    config = SimpleNamespace(expert_tp_size=1, sweep_reduces_across_replicas=False, spans_domains=False)
    config.__dict__.update({k: v for k, v in changes.items() if hasattr(config, k)})
    weight = torch.nn.Parameter(torch.zeros(1), requires_grad=changes.get("trainable", True))
    fields = {"ep_size": 8, "SUPPORTS_EXPERT_PLACEMENT": True, "has_expert_lora": False, "_lowp": None}
    fields.update({k: v for k, v in changes.items() if k in fields})
    return SimpleNamespace(ep_config=config, expert_named_params=lambda: [("w", weight)], **fields)


def test_only_verified_setups_are_placed():
    assert find_placement_refusal([_refusal_layer()]) is None
    for change in (
        {"ep_size": 1},
        {"expert_tp_size": 2},
        {"sweep_reduces_across_replicas": True},
        {"spans_domains": True},
        {"SUPPORTS_EXPERT_PLACEMENT": False},
        {"has_expert_lora": True},
        {"_lowp": object()},
        {"trainable": False},
    ):
        assert find_placement_refusal([_refusal_layer(**change)]) is not None, change


def _muon(_, lr: float):
    return build_muon_optimizer(torch.nn.Linear(4, 4, dtype=torch.bfloat16), lr=lr, ns_use_kernels=False)


@pytest.mark.parametrize(("optimizer", "placed"), [(AdamWBF16, True), (torch.optim.AdamW, True), (_muon, False)])
def test_only_optimizers_that_update_each_expert_by_itself_are_placed(optimizer, placed):
    layer = _refusal_layer()
    layer.num_experts = 8
    layer.ep_config.__dict__.update(dispatch_ep_group=None, dispatch_ep_rank=0, ep_size=8)
    trainer = DistributedTrainerMixin.__new__(DistributedTrainerMixin)
    trainer.parallelism_config = SimpleNamespace(
        is_tp_mode=False, is_cp_mode=False, is_pp_mode=False, has_ep_group=True
    )
    trainer._supports_expert_placement, trainer._ep_layers = True, lambda: [layer]
    trainer.optimizer = optimizer([("w", layer.expert_named_params()[0][1])], lr=1e-3)
    trainer._install_expert_placement()
    assert (trainer._expert_placement is not None) == placed


@pytest.mark.parametrize("trainer_cls", PLACING_TRAINERS)
def test_a_placing_trainer_plans_around_every_optimizer_step(trainer_cls, monkeypatch):
    calls = []
    monkeypatch.setattr(ExpertPlacement, "before_step", lambda self: calls.append("before"))
    monkeypatch.setattr(ExpertPlacement, "after_step", lambda self: calls.append("after"))
    layer = _refusal_layer()
    layer.num_experts = 8
    layer.ep_config.__dict__.update(dispatch_ep_group=None, dispatch_ep_rank=0, ep_size=8)
    trainer = trainer_cls.__new__(trainer_cls)
    trainer.parallelism_config = SimpleNamespace(
        is_tp_mode=False, is_cp_mode=False, is_pp_mode=False, has_ep_group=True
    )
    trainer._ep_layers = lambda: [layer]
    weight = layer.expert_named_params()[0][1]
    trainer.optimizer = AdamWBF16([("w", weight)], lr=1e-3)
    trainer._install_expert_placement()
    weight.grad = torch.ones_like(weight)
    trainer.optimizer.step()
    assert calls == ["before", "after"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
