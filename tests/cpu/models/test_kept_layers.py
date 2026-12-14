#!/usr/bin/env python
"""A step that keeps the activations of some layers trains what a fully checkpointed one trains, and the count is chosen so
that the predicted peak stays under the limit on steps larger than any seen."""

import random

import pytest
import torch

from halo.models.kept_layers import DeviceMemory, KeptLayers, _bound, _bound_with_fixed, _Measured
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

GIB = 2**30


class _Device:
    """Allocator readings a test sets. ``usable`` is the whole device."""

    def __init__(self, total: int = 100 * GIB):
        self.now, self.highest, self.total = 0, 0, total

    def hold(self, size: int) -> None:
        self.now += size
        self.highest = max(self.highest, self.now)

    def reader(self) -> DeviceMemory:
        return DeviceMemory(
            lambda: self.now,
            lambda: self.highest,
            lambda: setattr(self, "highest", self.now),
            lambda: self.total,
            lambda: self.total,
        )


def _model(family: str):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES[family]).train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def _recomputed_forwards(model, layers) -> list[int]:
    """Counts each layer's MLP calls: one more than the forward's means a recompute."""
    calls = [0] * len(layers)
    for index, layer in enumerate(layers):
        layer.mlp.register_forward_pre_hook(lambda *_, index=index: calls.__setitem__(index, calls[index] + 1))
    return calls


@pytest.mark.parametrize("family", ["qwen3", "qwen3_5", "muse_glimmer"])
def test_every_count_trains_the_fully_checkpointed_step(family):
    model = _model(family)
    kept = KeptLayers(model, _Device().reader())
    calls = _recomputed_forwards(model, kept.layers)
    input_ids = torch.randint(3, 15, (2, 12))
    expected = None
    for count in (0, 1, len(kept.layers) // 2, len(kept.layers)):
        model.zero_grad(set_to_none=True)
        calls[:] = [0] * len(calls)
        with kept.keeping(count, (24,)):
            loss = model(input_ids=input_ids, labels=input_ids, use_cache=False).loss
        assert all(layer.gradient_checkpointing for layer in kept.layers), "the flags are back before the backward"
        loss.backward()
        assert calls == [2] * (len(calls) - count) + [1] * count
        found = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
        expected = expected or (loss.detach(), found)
        assert torch.equal(loss, expected[0]) and found.keys() == expected[1].keys()
        assert all(torch.equal(found[name], expected[1][name]) for name in found)


def _run_step(device: _Device, kept: KeptLayers, count: int, tokens: int, scored: int, costs) -> int:
    """A step on ``device`` whose kept layers, checkpoints and head hold bytes by ``costs``; its peak."""
    layer_cost, rest_cost = costs
    start, device.highest = device.now, device.now
    releases = []
    for index in range(len(kept.layers) - count, len(kept.layers)):
        releases.append(
            kept.layers[index].register_forward_hook(lambda *_: device.hold(layer_cost(tokens)), prepend=True)
        )
    with kept.keeping(count, (tokens, scored)):
        loss = kept.model(input_ids=torch.ones(1, 4, dtype=torch.long), use_cache=False).logits.sum()
        device.hold(rest_cost(tokens, scored))
    loss.backward()
    for release in releases:
        release.remove()
    peak, device.now = device.highest, start
    return peak


def test_the_forecast_holds_on_steps_larger_than_any_seen():
    draw = random.Random(0)
    device = _Device()
    device.hold(20 * GIB)
    kept = KeptLayers(_model("qwen3"), device.reader(), gradient_bytes=5 * GIB)
    limit = 90 * GIB
    costs = (lambda t: 2 * 2**20 * t + 300 * t * t, lambda t, s: 2**20 * t + 4 * 2**20 * s + 100 * t * t)
    assert kept.forecast((2000, 500)).kept == 1
    counts = set()
    for tokens, scored in [(800, 100), *((draw.randint(100, 15000), draw.randint(50, 2000)) for _ in range(60))]:
        forecast = kept.forecast((tokens, scored))
        peak = _run_step(device, kept, forecast.kept, tokens, scored, costs)
        counts.add(forecast.kept)
        if forecast.peak:
            assert peak <= forecast.peak and (forecast.kept == 0 or forecast.peak <= limit)
    assert {0, len(kept.layers)} <= counts


def test_a_first_step_with_one_small_size_does_not_stop_keeping():
    """KTO at batch 2 on an H200: the first step had a narrow block of logits, so one measurement bounded wider steps by
    the square of that ratio (511 GiB for a 38 GiB step) and no layer was kept again. Later measurements must tighten it."""
    device = _Device()
    device.hold(20 * GIB)
    kept = KeptLayers(_model("qwen3"), device.reader(), gradient_bytes=0)
    costs = (lambda t: 2**20 * t, lambda t, s: 2**20 * t + 2**20 * s)
    _run_step(device, kept, kept.forecast((4000, 1)).kept, 4000, 1, costs)
    wide = (3000, 2000)
    for _ in range(3):
        _run_step(device, kept, kept.forecast(wide).kept, *wide, costs)
    assert kept.forecast(wide).kept == len(kept.layers)


def test_a_forward_without_a_graph_measures_nothing():
    device = _Device()
    kept = KeptLayers(_model("qwen3"), device.reader())
    with kept.keeping(1, (4,)), torch.no_grad():
        kept.model(input_ids=torch.ones(1, 4, dtype=torch.long), use_cache=False)
    assert kept._rest is None and not kept._layer


def test_a_fixed_reserve_changes_only_the_kept_count():
    """A card whose 10% reserve is larger than what it needs left free (26.9 GiB on a B300): a fixed reserve of a few GiB
    keeps more layers from the same measurements, and the forecast's peak follows the same line for each kept layer."""
    device = _Device(total=100 * GIB)
    device.hold(20 * GIB)
    kept = KeptLayers(_model("qwen3"), device.reader(), gradient_bytes=5 * GIB)
    costs = (lambda t: 2 * 2**20 * t + 300 * t * t, lambda t, s: 2**20 * t + 4 * 2**20 * s + 100 * t * t)
    for tokens, scored in [(800, 100), (3000, 400), (5000, 900)]:
        _run_step(device, kept, kept.forecast((tokens, scored)).kept, tokens, scored, costs)
    size = (6000, 900)
    layers = len(kept.layers)
    measured = (dict(kept._layer), kept._rest)
    shared = kept.forecast(size)
    kept.reserved_bytes = 10 * GIB
    assert kept.forecast(size) == shared
    found = {}
    for reserve in (40, 35, 30, 25, 20, 15, 10, 8, 4, 0):
        kept.reserved_bytes = reserve * GIB
        found[reserve] = kept.forecast(size)
    counts = [forecast.kept for forecast in found.values()]
    assert counts == sorted(counts) and counts[0] < counts[-1] <= layers
    # Each forecast's peak is where the shared line puts that many kept layers: nothing but the count moves.
    peaks = {}
    for reserve, forecast in found.items():
        assert forecast.peak <= device.total - reserve * GIB
        assert peaks.setdefault(forecast.kept, forecast.peak) == forecast.peak
    assert [peaks[count] for count in sorted(peaks)] == sorted(peaks.values())
    assert (dict(kept._layer), kept._rest) == measured


class _Held:
    """Gradients deferred updates keep between steps: each layer's share is freed inside that layer's forward."""

    def __init__(self, device: _Device, total: int):
        self.device, self.total, self.now = device, total, total

    def attach(self, kept: KeptLayers):
        share = self.total // len(kept.layers)

        def free(*_):
            if torch.is_grad_enabled() and self.now >= share:
                self.now -= share
                self.device.hold(-share)

        return [layer.mlp.register_forward_pre_hook(free) for layer in kept.layers]


def _deferred_step(device, kept, held: _Held, count, tokens, scored, costs) -> int:
    hooks = held.attach(kept)
    try:
        peak = _run_step(
            device, kept, count, tokens, scored, costs
        )  # puts device.now back to the start, held included
    finally:
        for hook in hooks:
            hook.remove()
    held.now = held.total  # the next optimizer step holds them again
    return peak


def _deferred_kept(counted: bool, reserve: int):
    base, total = 20 * GIB, 6 * GIB
    device = _Device(total=400 * GIB)
    device.hold(base + total)
    held = _Held(device, total)
    kept = KeptLayers(
        _model("qwen3"),
        device.reader(),
        gradient_bytes=total,
        reserved_bytes=reserve,
        held_bytes=(lambda: held.now) if counted else None,
    )
    costs = (lambda t: 2 * 2**20 * t + 300 * t * t, lambda t, s: 2**20 * t + 4 * 2**20 * s + 100 * t * t)
    for tokens, scored in [(800, 100), (3000, 400), (5000, 900)]:
        _deferred_step(device, kept, held, kept.forecast((tokens, scored)).kept, tokens, scored, costs)
    return device, held, kept, costs, base, total


def test_held_gradients_are_counted_once_and_the_forecast_still_bounds_the_step():
    """Deferred updates keep last step's gradients alive into the next forward, so ``allocated`` between steps already
    holds them. Counted once, the forecast for every reserve stays above the step's true peak, where every gradient is
    back (``gradient_bytes``), and keeps every layer when the card has room."""
    device, held, kept, costs, base, total = _deferred_kept(True, 0)
    size = (6000, 900)
    layers = len(kept.layers)
    for reserve_gib in range(0, 400, 7):
        kept.reserved_bytes = reserve_gib * GIB
        forecast = kept.forecast(size)
        truth = base + total + forecast.kept * costs[0](size[0]) + costs[1](*size)  # every gradient back, kept, rest
        assert forecast.peak >= truth
    kept.reserved_bytes = 0
    full = kept.forecast(size)
    assert full.kept == layers
    # The kept sizes are activations only: a layer's freed share of the held gradients is not subtracted from them.
    assert all(m.bytes >= costs[0](m.sizes[0]) for ms in kept._layer.values() for m in ms)


def test_without_the_held_count_a_kept_layer_measures_its_freed_gradients_as_negative_activations():
    """The reason for ``held_bytes``: a kept layer whose forward frees its share of the held gradients measures its
    activations short by that share, and a share larger than the activations (B300: about 1.5 GiB of fp32 expert
    gradients against about 0.64 GiB of MoE activations a layer) would forecast a negative size."""
    _, _, kept, costs, _, total = _deferred_kept(False, 0)
    share = total // len(kept.layers)
    assert all(m.bytes == costs[0](m.sizes[0]) - share for ms in kept._layer.values() for m in ms)


def test_a_fixed_buffer_is_not_scaled_down_on_a_smaller_step():
    """Memory of a fixed 2 GiB plus 1 MiB per token, measured at 2,000 and 1,000 tokens: a step of 500 tokens needs
    2.5 GiB less a little. Scaling the whole measurement down forecast 1.25 GiB; the fixed part keeps it above."""
    fixed, per_token = 2 * 2**30, 2**20
    measured = [_Measured((tokens,), fixed + per_token * tokens) for tokens in (2000, 1000)]
    need = fixed + per_token * 500
    assert _bound(measured, (500,)) < need
    assert _bound_with_fixed(measured, (500,)) >= need
    assert _bound_with_fixed(measured, (3000,)) >= fixed + per_token * 3000


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
