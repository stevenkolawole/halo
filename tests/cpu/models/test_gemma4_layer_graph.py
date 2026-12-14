"""Gemma 4's whole decoder layer as one graph per bucket (``LayerGraphRun``): on a bucket's fixed-shape plan it
trains the unpadded row's step, captures only on a step every rank agreed to capture, and launches a few pieces of work
per layer where the regions launch hundreds. The capture is replaced by an autograd function that runs the callable it
would capture and counts one launch for its forward and one for its backward, as a replay would; the DeepEP exchange
inside it needs two GPUs (runs/persistent_moe/in/gemma_layer_graph_kill)."""

from collections import Counter
from contextlib import contextmanager

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from transformers.models.gemma4 import modeling_gemma4
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models import compiled_layers
from halo.models.attention.sdpa_flex_sliding import SDPA_FLEX_SLIDING
from halo.models.compiled_layers import LayerGraphRun
from halo.models.families import gemma4
from halo.models.segment_markers import SegmentMarkers
from halo.trainers.preference.pair_rows import flatten_pairs
from tests.common.flex_sliding import flex_sliding_kernels_on_cpu
from tests.common.models import TINY_GEMMA4_MOE_CONFIG

BUCKET, WIDTH = 32, 10
LAYOUTS = ([[3, 7, 6], [2, 5, 9]], [[2, 8, 5], [3, 6, 7]], [[4, 9, 9], [1, 3, 4]], [[9, 10, 10], [9, 10, 10]])


def _config():
    layer_types = ["sliding_attention", "full_attention"] * 2
    config = Gemma4TextConfig(**{**TINY_GEMMA4_MOE_CONFIG, "num_hidden_layers": 4, "layer_types": layer_types})
    config._attn_implementation = "eager"
    return config


def _model():
    torch.manual_seed(3)
    model = modeling_gemma4.Gemma4ForCausalLM(_config())
    model.config._attn_implementation = SDPA_FLEX_SLIDING
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return model.float().train()


def _row(lengths, pad_to):
    rows = [chosen for _, chosen, _ in lengths] + [rejected for _, _, rejected in lengths]
    generator = torch.Generator().manual_seed(sum(rows))
    ids = torch.randint(1, 128, (len(rows), WIDTH), generator=generator)
    mask = torch.zeros(len(rows), WIDTH, dtype=torch.long)
    for row, n in enumerate(rows):
        mask[row, :n] = 1
    labels = ids.masked_fill(mask == 0, LABEL_IGNORE_INDEX)
    options = {"config": _config(), "markers": SegmentMarkers(), "scored_only": True, "pad_to": pad_to}
    return flatten_pairs(ids, mask, labels, lengths, **options)


def _step(model, row):
    model.zero_grad(set_to_none=True)
    logits = model(**row.forward_kwargs, use_cache=False).logits[0].float()
    loss = -torch.log_softmax(logits, -1).gather(-1, row.targets.unsqueeze(-1)).mean()
    loss.backward()
    return loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


class _Launches(TorchDispatchMode):
    """Aten calls that do work (views left out), with a replayed graph counted as one call each way."""

    def __init__(self):
        super().__init__()
        self.counts: Counter = Counter()
        self.paused = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if not self.paused and not func.is_view:
            self.counts["ops"] += 1
        return func(*args, **(kwargs or {}))

    @contextmanager
    def pause(self):
        self.paused, was = True, self.paused
        try:
            yield
        finally:
            self.paused = was


_launches: list[_Launches | None] = [None]


class _Replay(torch.autograd.Function):
    """A graphed callable's two replays: the forward and backward of ``run`` with no call counted inside them."""

    @staticmethod
    def forward(ctx, run, *args):
        mode = _launches[0]
        with mode.pause() if mode else contextmanager(lambda: (yield))(), torch.enable_grad():
            inputs = [a.detach().requires_grad_(a.requires_grad) for a in args]
            out = run(*inputs)
        if mode:
            mode.counts["graph replays"] += 1
        ctx.inputs, ctx.outs = inputs, out if isinstance(out, tuple) else (out,)
        return tuple(o.detach() for o in out) if isinstance(out, tuple) else out.detach()

    @staticmethod
    def backward(ctx, *grads):
        mode = _launches[0]
        wanted = [i for i in ctx.inputs if i.requires_grad]
        with mode.pause() if mode else contextmanager(lambda: (yield))():
            got = iter(torch.autograd.grad(ctx.outs, wanted, grads, allow_unused=True))
        if mode:
            mode.counts["graph replays"] += 1
        return (None, *(next(got) if i.requires_grad else None for i in ctx.inputs))


def _run(monkeypatch, *buckets: int, reduce_max=None) -> None:
    monkeypatch.setattr(compiled_layers, "_layer_graph_run", LayerGraphRun(buckets=buckets, reduce_max=reduce_max))


def _stand_in(captured):
    def graph_region(run, samples, pool):
        shapes = tuple(tuple(t.shape) for t in samples)
        captured.append(shapes)

        def replay(*args):
            assert tuple(tuple(t.shape) for t in args) == shapes, "a replay of another shape"
            return _Replay.apply(run, *args)

        return replay

    return graph_region


@pytest.fixture
def graphs(monkeypatch):
    gemma4.apply_gemma4_compiled_glue()
    captured: list[tuple] = []
    monkeypatch.setattr(gemma4, "_graph_region", _stand_in(captured))
    monkeypatch.setattr(gemma4, "_new_pool", object)
    monkeypatch.setattr(gemma4, "static_plans", gemma4._StaticPlans())
    monkeypatch.setattr(gemma4, "layer_graph_step", gemma4._LayerGraphStep())
    gemma4.region_graph_stats.clear()
    return captured


def test_the_layer_graph_trains_the_unpadded_step_with_one_capture_per_layer(monkeypatch, graphs):
    model = _model()
    with flex_sliding_kernels_on_cpu():
        _run(monkeypatch)
        plain = [_step(model, _row(lengths, None)) for lengths in LAYOUTS]
        _run(monkeypatch, BUCKET)
        graphed = [_step(model, _row(lengths, BUCKET)) for lengths in LAYOUTS]
    stats = gemma4.region_graph_stats
    layers = sum(gemma4._region_a_applies(layer, None) for layer in model.model.layers)
    assert layers == 2
    assert len(graphs) == stats["captures"] == layers, dict(stats)
    assert stats["layer replays"] == len(LAYOUTS) * layers, dict(stats)
    assert not [key for key in stats if "eager" in key], dict(stats)
    for (p_loss, p_grads), (g_loss, g_grads) in zip(plain, graphed, strict=True):
        torch.testing.assert_close(g_loss, p_loss, rtol=0, atol=1e-5)
        assert g_grads.keys() == p_grads.keys()
        for name, grad in p_grads.items():
            assert (g_grads[name] - grad).abs().max() <= 1e-4 * grad.abs().max() + 1e-6, name


def test_a_step_captures_only_when_every_rank_can(monkeypatch, graphs):
    """A peer whose row is outside the buckets stops the capture; a peer that needs one makes every rank capture again,
    also where the key is held; a layer met without its capture runs eager and asks for the next step's."""
    model = _model()
    peers = {"need": 0, "ineligible": 0}
    _run(
        monkeypatch,
        BUCKET,
        reduce_max=lambda values: [max(values[0], peers["need"]), max(values[1], peers["ineligible"]), values[2]],
    )
    stats = gemma4.region_graph_stats
    with flex_sliding_kernels_on_cpu():
        peers["ineligible"] = 1
        _step(model, _row(LAYOUTS[0], BUCKET))
        assert stats["layer captures"] == 0 and stats["layer eager: step outside the buckets"] == 2, dict(stats)
        peers["ineligible"] = 0
        _step(model, _row(LAYOUTS[0], BUCKET))
        assert stats["layer captures"] == 2
        _step(model, _row(LAYOUTS[1], BUCKET))
        assert stats["layer captures"] == 2 and stats["layer replays"] == 4
        peers["need"] = 1
        _step(model, _row(LAYOUTS[2], BUCKET))
        assert stats["layer captures"] == 4, dict(stats)
        peers["need"] = 0
        gemma4.release_region_graphs(frozenset({"layer"}))
        _step(model, _row(LAYOUTS[3], BUCKET))
        assert stats["layer eager: no capture at this key yet"] == 2 and gemma4.layer_graph_step.missed
        _step(model, _row(LAYOUTS[3], BUCKET))
        assert stats["layer captures"] == 6, dict(stats)


def test_launches_per_step_by_layout(monkeypatch, graphs):
    """Aten calls a step dispatches outside graphs plus its graph replays, forward and backward: the regions graphed
    around an eager attention call (a layer that cannot replay whole), against the layer graph. Printed for the lane
    file."""
    model = _model()
    _run(monkeypatch, BUCKET)
    counts = {}
    arms = (("regions", lambda self: "kept out for this count"), ("layer_graph", gemma4._layer_graph_blocker))
    with flex_sliding_kernels_on_cpu():
        for name, blocker in arms:
            monkeypatch.setattr(gemma4, "_layer_graph_blocker", blocker)
            _step(model, _row(LAYOUTS[0], BUCKET))  # captures
            _launches[0] = mode = _Launches()
            try:
                with mode:
                    _step(model, _row(LAYOUTS[1], BUCKET))
            finally:
                _launches[0] = None
            counts[name] = dict(mode.counts)
    print("launches per step (2 region-A layers of 4):", counts)
    total = {name: c.get("ops", 0) + c.get("graph replays", 0) for name, c in counts.items()}
    assert counts["layer_graph"]["graph replays"] == 2 * 2
    assert total["layer_graph"] < total["regions"], total


def test_a_capture_step_without_room_for_the_last_ones_cost_runs_eager(monkeypatch):
    step = gemma4._LayerGraphStep()
    monkeypatch.setattr(gemma4, "region_graph_stats", Counter())
    monkeypatch.setattr(gemma4, "_free_bytes", lambda: 10 * 2**30)
    step.agree(True, "a")  # the first capture has no cost to go by
    assert step.capture
    gemma4.region_graph_stats["capture reserved bytes"] += 20 * 2**30
    step.agree(True, "a")
    assert step.eligible and not step.capture  # nothing new to capture
    step.agree(True, "b")
    assert not step.eligible and not step.capture and "b" not in step.seen
    assert gemma4.region_graph_stats["layer captures skipped: no room"] == 1
    monkeypatch.setattr(gemma4, "_free_bytes", lambda: 30 * 2**30)
    step.agree(True, "b")
    assert step.capture and "b" in step.seen


def test_a_rank_holding_its_key_runs_eager_when_a_peer_has_no_room(monkeypatch):
    """A replaying rank beside a peer that runs eager would hang DeepEP's exchange (8x B300, 14 Dec): every rank goes
    eager instead."""
    step = gemma4._LayerGraphStep()
    monkeypatch.setattr(gemma4, "region_graph_stats", Counter())
    monkeypatch.setattr(gemma4, "_free_bytes", lambda: 10 * 2**30)
    step.agree(True, "a")
    gemma4.region_graph_stats["capture reserved bytes"] += 20 * 2**30
    peer = {"need": 1, "tight": 1}  # the peer's key is new and its capture would not fit
    _run(
        monkeypatch, reduce_max=lambda values: [max(values[0], peer["need"]), values[1], max(values[2], peer["tight"])]
    )
    step.agree(True, "a")  # this rank holds "a"
    assert not step.eligible and not step.capture


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
