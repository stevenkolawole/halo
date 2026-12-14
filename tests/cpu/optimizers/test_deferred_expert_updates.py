#!/usr/bin/env python
"""AdamWBF16's deferred fp32 updates (``halo/optimizers/deferred_updates.py``, design 2) write what the step would have:
each runs at its owner's forward or at a flush, never later than a reader of the weights or their state. Off CUDA a
submitted update runs at once, so the order logic runs here with an eager stand-in for the fused fp32 step."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from halo.distributed.expert_parallel.moe_layer.expert_seats import ExpertPlacement
from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import AdamWBF16

LAYERS, STEPS = 4, 3


def _eager_fused_step(
    p,
    grad,
    exp_avg,
    exp_avg_sq,
    *,
    beta1,
    beta2,
    step_size,
    bc2_sqrt,
    eps,
    wd_factor,
    grad_scale,
    grad_multiplier,
    skip=None,
    **_,
):
    if skip is not None and bool(skip):
        return
    grad = grad * grad_multiplier
    if grad_scale is not None:
        grad = grad * grad_scale
    exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
    p.mul_(wd_factor).addcdiv_(exp_avg, (exp_avg_sq.sqrt() / bc2_sqrt).add_(eps), value=-step_size)


@pytest.fixture(autouse=True)
def eager_fused_step(monkeypatch):
    calls = []

    def step(p, *args, **kwargs):
        calls.append(p)
        _eager_fused_step(p, *args, **kwargs)

    monkeypatch.setattr(adamw_bf16, "can_fuse", lambda *tensors: True)
    monkeypatch.setattr(adamw_bf16, "fused_adam_fp32_step", step)
    return calls


def _model() -> nn.Sequential:
    torch.manual_seed(0)
    return nn.Sequential(*(nn.Linear(8, 8) for _ in range(LAYERS)))


def _optimizer(model: nn.Sequential, deferred: bool) -> AdamWBF16:
    named = list(model.named_parameters())
    optimizer = AdamWBF16(
        [{"params": [p for _, p in named], "param_names": [n for n, _ in named]}], lr=1e-2, weight_decay=0.1
    )
    if deferred:
        optimizer.defer_module_updates(list(model), lambda layer: list(layer.parameters()))
    return optimizer


def _backward(model: nn.Sequential, step: int) -> None:
    torch.manual_seed(100 + step)
    model(torch.randn(5, 8)).square().sum().backward()


def _snapshot(model: nn.Sequential, optimizer: AdamWBF16) -> list[torch.Tensor]:
    out = []
    for p in model.parameters():
        state = optimizer.state[p]
        out += [p.detach().clone(), state["exp_avg"].clone(), state["exp_avg_sq"].clone()]
    return out


def _train(deferred: bool, *, scale: bool = False, skip_step: int | None = None, between=None):
    """``STEPS`` steps; each one's forward submits the previous step's updates. The clip scale and skip flag are
    rewritten in place after every step, as a trainer reusing its buffers would."""
    model = _model()
    optimizer = _optimizer(model, deferred)
    scale_buffer, flag = torch.tensor(0.5), torch.tensor(False)
    for step in range(STEPS):
        _backward(model, step)
        if scale:
            scale_buffer.fill_(0.5 + step)
            optimizer.defer_grad_scale(scale_buffer)
        if skip_step is not None:
            flag.fill_(step == skip_step)
            optimizer.skip_next_step_if(flag)
        optimizer.step()
        scale_buffer.fill_(123.0)
        flag.fill_(step != skip_step)
        if skip_step is not None:
            optimizer.settle_step(skipped=step == skip_step)
        optimizer.zero_grad(set_to_none=True)
        if between is not None:
            between(model, optimizer)
    optimizer.flush_deferred_updates()
    return _snapshot(model, optimizer), model, optimizer


def _equal(a: list[torch.Tensor], b: list[torch.Tensor]) -> bool:
    return len(a) == len(b) and all(
        torch.equal(x.view(torch.int32), y.view(torch.int32)) for x, y in zip(a, b, strict=True)
    )


@pytest.mark.parametrize("scale", [False, True])
def test_deferred_steps_write_the_undeferred_bits(scale):
    assert _equal(_train(True, scale=scale)[0], _train(False, scale=scale)[0])


def test_a_skipped_step_settles_after_its_updates_land():
    expected = _train(False, skip_step=1)[0]
    assert _equal(_train(True, skip_step=1)[0], expected)


def test_a_step_waits_until_the_forward_of_the_layer_ahead(eager_fused_step):
    model = _model()
    optimizer = _optimizer(model, deferred=True)
    _backward(model, 0)
    before = [p.detach().clone() for p in model.parameters()]
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    assert not eager_fused_step, "the step ran an update it should have deferred"
    assert all(torch.equal(p, b) for p, b in zip(model.parameters(), before, strict=True))

    seen = []
    for index, layer in enumerate(model):
        layer.register_forward_pre_hook(lambda *_, index=index: seen.append((index, len(eager_fused_step))))
    model(torch.randn(2, 8))
    # Two parameters a layer: layer 0's forward finds layers 0 and 1 updated, every later one the layer after it too.
    assert seen == [(0, 4), (1, 6), (2, 8), (3, 8)]
    assert optimizer._deferral.lookahead_submissions == LAYERS - 1


def test_settling_an_applied_step_keeps_its_updates_deferred(eager_fused_step):
    """The row logs every step, and the log settles the step's verdict: an applied step must not flush, or no update
    would ever overlap a forward (mistral4_design2_check found lookahead_submissions 0)."""
    model = _model()
    optimizer = _optimizer(model, deferred=True)
    _backward(model, 0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    optimizer.settle_step(skipped=False)
    assert not eager_fused_step, "settling an applied step ran the deferred updates"
    model(torch.randn(2, 8))
    assert optimizer._deferral.lookahead_submissions == LAYERS - 1


@pytest.mark.parametrize(
    "reader",
    [
        lambda model, optimizer: optimizer.state_dict(),
        lambda model, optimizer: optimizer.load_state_dict(optimizer.state_dict()),
        lambda model, optimizer: model.state_dict(),
        lambda model, optimizer: model[2].state_dict(),
        lambda model, optimizer: model.load_state_dict(model.state_dict()),
        lambda model, optimizer: optimizer.zero_grad(set_to_none=False),
        lambda model, optimizer: optimizer.flush_deferred_updates(),
    ],
    ids=[
        "optimizer_state_dict",
        "optimizer_load",
        "model_state_dict",
        "layer_state_dict",
        "model_load",
        "zero_grad_kept",
        "explicit",
    ],
)
def test_a_reader_flushes_every_pending_update(reader, eager_fused_step):
    model = _model()
    optimizer = _optimizer(model, deferred=True)
    _backward(model, 0)
    optimizer.step()
    reader(model, optimizer)
    assert len(eager_fused_step) == 2 * LAYERS
    assert not optimizer._deferral._pending and not optimizer._deferral._submitted


def test_a_held_gradient_survives_zero_grad():
    model = _model()
    optimizer = _optimizer(model, deferred=True)
    _backward(model, 0)
    grads = [p.grad.clone() for p in model.parameters()]
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    held = [t for launches in optimizer._deferral._pending.values() for _, inputs in launches for t in inputs]
    assert len(held) == 2 * LAYERS and all(torch.equal(h, g) for h, g in zip(held, grads, strict=True))


def test_steps_with_readers_between_them_match():
    def readers(model, optimizer):
        optimizer.state_dict()
        model.state_dict()

    assert _equal(_train(True, between=readers)[0], _train(False)[0])


def _expert_layer(param: torch.Tensor) -> SimpleNamespace:
    return SimpleNamespace(expert_named_params=lambda: [("w", param)])


@pytest.mark.parametrize("case", ["no_layers", "cpu_experts", "not_stepped"])
def test_unmeasured_configurations_defer_nothing(case):
    model = _model()
    optimizer = _optimizer(model, deferred=False)
    layers = {
        "no_layers": [],
        "cpu_experts": [_expert_layer(model[0].weight)],
        "not_stepped": [_expert_layer(nn.Parameter(torch.zeros(2)))],
    }[case]
    assert adamw_bf16.defer_expert_updates(optimizer, layers) == 0
    assert optimizer._deferral is None


def test_expert_moves_flush_first_and_only_when_a_layer_moves(monkeypatch):
    events = []
    optimizer = SimpleNamespace(state={}, flush_deferred_updates=lambda: events.append("flush"))
    seats = SimpleNamespace(seating=[0, 1, 2, 3], assign=lambda seating: setattr(seats, "seating", list(seating)))
    weight = torch.zeros(2, 3)
    layer = SimpleNamespace(expert_seats=seats, expert_named_params=lambda: [("w", weight)])
    placement = ExpertPlacement.__new__(ExpertPlacement)
    placement.optimizer, placement.layers, placement.seats = optimizer, [layer], [seats]
    monkeypatch.setattr(ExpertPlacement, "_move_rows", lambda self, tensor, now, then: events.append("move"))
    placement._seat([[0, 1, 2, 3]])
    assert events == []
    placement._seat([[1, 0, 2, 3]])
    assert events == ["flush", "move"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
