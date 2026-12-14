"""The layer graph reads the weights FSDP leaves alone at their own addresses and copies a
gradient out of its buffer only where ``.grad`` is empty. The stand-in keeps what a real replay keeps: static inputs
copied only where an argument's address differs, and gradient buffers that every backward replay overwrites and returns
by alias. Under it, accumulated micro-batches, an in-place optimizer step and a rebound weight train as the copying
form (every weight FSDP-managed, so each one is copied in) does, bit for bit, and as the eager layer does."""

import pytest
import torch

from halo.models import compiled_layers
from halo.models.compiled_layers import LayerGraphRun
from halo.models.families import gemma4
from halo.models.introspection.param_roles import LEFT_OUT_OF_FSDP_ATTR
from tests.common.flex_sliding import flex_sliding_kernels_on_cpu
from tests.cpu.models.test_gemma4_layer_graph import BUCKET, LAYOUTS, _model, _row


def _replaying(run, samples, pool):
    """torch.cuda.make_graphed_callables' replay on the CPU: reads ``samples`` (the capture's static inputs), copies an
    argument in only where its address differs, and returns gradients that alias buffers the next replay overwrites."""
    statics = list(samples)
    buffers: dict[int, torch.Tensor] = {}

    class Graphed(torch.autograd.Function):
        @staticmethod
        def forward(ctx, *args):
            with torch.no_grad():
                for static, arg in zip(statics, args, strict=True):
                    if static.data_ptr() != arg.data_ptr():
                        static.copy_(arg)
            with torch.enable_grad():
                ins = [s.detach().requires_grad_(s.requires_grad) for s in statics]
                out = run(*ins)
            ctx.ins, ctx.outs = ins, out if isinstance(out, tuple) else (out,)
            return tuple(o.detach() for o in out) if isinstance(out, tuple) else out.detach()

        @staticmethod
        def backward(ctx, *grads):
            wanted = [i for i, t in enumerate(ctx.ins) if t.requires_grad]
            got = dict(
                zip(
                    wanted,
                    torch.autograd.grad(ctx.outs, [ctx.ins[i] for i in wanted], grads, allow_unused=True),
                    strict=False,
                )
            )
            result = []
            for i in range(len(ctx.ins)):
                if got.get(i) is None:
                    result.append(None)
                    continue
                buffer = buffers.setdefault(i, torch.empty_like(got[i]))
                buffer.copy_(got[i])
                result.append(buffer.detach())
            return tuple(result)

    return lambda *args: Graphed.apply(*args)


@pytest.fixture
def replaying(monkeypatch):
    gemma4.apply_gemma4_compiled_glue()
    monkeypatch.setattr(gemma4, "_graph_region", _replaying)
    monkeypatch.setattr(gemma4, "_new_pool", object)
    monkeypatch.setattr(gemma4, "static_plans", gemma4._StaticPlans())
    monkeypatch.setattr(gemma4, "layer_graph_step", gemma4._LayerGraphStep())
    gemma4.region_graph_stats.clear()


def _train(model, steps, rebind=None, set_to_none=True):
    """``steps`` optimizer steps of accumulated micro-batches; an in-place SGD update between them. ``rebind``: a
    parameter name whose storage moves after the first step. Returns the losses and each step's gradients."""
    losses, grads = [], []
    for index, layouts in enumerate(steps):
        model.zero_grad(set_to_none=set_to_none)
        for lengths in layouts:
            row = _row(lengths, BUCKET if gemma4.token_bucket() else None)
            logits = model(**row.forward_kwargs, use_cache=False).logits[0].float()
            loss = -torch.log_softmax(logits, -1).gather(-1, row.targets.unsqueeze(-1)).mean()
            loss.backward()
            losses.append(loss.detach())
        grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
        with torch.no_grad():
            for p in model.parameters():
                if p.grad is not None:
                    p.sub_(0.05 * p.grad)
            if rebind is not None and index == 0:
                param = dict(model.named_parameters())[rebind]
                param.data = param.data.clone()
    return losses, grads


STEPS = [LAYOUTS[:3], [LAYOUTS[3], LAYOUTS[0], LAYOUTS[2]], LAYOUTS[1:]]


def _run(monkeypatch, *, graph: bool, in_place: bool, rebind=None, left_out=None, steps=None, set_to_none=True):
    """``left_out``: names of the parameters an FSDP wrap left out; ``None`` for no wrap. Without ``in_place`` every
    module is FSDP-managed and nothing is left out, so the graph copies every weight in."""
    model = _model()
    if not in_place:
        left_out = set()
    if left_out is not None:  # as the FSDP2 wrap leaves them: every module managed, the left-out parameters marked
        for module in model.modules():
            module._is_fsdp_managed_module = True
        for name, param in model.named_parameters():
            if name in left_out:
                setattr(param, LEFT_OUT_OF_FSDP_ATTR, True)
    monkeypatch.setattr(compiled_layers, "_layer_graph_run", LayerGraphRun(buckets=(BUCKET,) if graph else ()))
    # A new model is a new run: the ranks' agreement starts over, as it does in a trainer.
    monkeypatch.setattr(gemma4, "layer_graph_step", gemma4._LayerGraphStep())
    with flex_sliding_kernels_on_cpu():
        return model, _train(model, steps or STEPS, rebind, set_to_none)


def _assert_same(a, b, exact: bool):
    (a_losses, a_grads), (b_losses, b_grads) = a, b
    for x, y in zip(a_losses, b_losses, strict=True):
        if exact:
            assert torch.equal(x, y)
        else:
            torch.testing.assert_close(x, y, rtol=0, atol=1e-5)
    for a_step, b_step in zip(a_grads, b_grads, strict=True):
        assert a_step.keys() == b_step.keys()
        for name, grad in a_step.items():
            if exact:
                assert torch.equal(grad, b_step[name]), name
            else:
                assert (b_step[name] - grad).abs().max() <= 1e-4 * grad.abs().max() + 1e-6, name


def _expert_names(model):
    return {n for n, _ in model.named_parameters() if ".experts." in n or ".router." in n}


def test_in_place_weights_train_as_the_copying_graph_and_the_eager_layer(monkeypatch, replaying):
    _, eager = _run(monkeypatch, graph=False, in_place=False)
    _, copying = _run(monkeypatch, graph=True, in_place=False)
    copied, gradients = gemma4.region_graph_stats["weights copied"], gemma4.region_graph_stats["gradients copied"]
    gemma4.region_graph_stats.clear()
    _, in_place = _run(monkeypatch, graph=True, in_place=True)
    stats = gemma4.region_graph_stats
    assert copied > 0 and stats["weights copied"] == 0 and stats["weights read in place"] == copied, dict(stats)
    # 3 steps x 3 micro-batches: a gradient is copied out on each step's first micro-batch only.
    assert stats["layer replays"] == 2 * 9 and stats["gradients copied"] == gradients // 3, dict(stats)
    # Against the eager layer only the first step: later steps start from weights the two roundings moved apart.
    _assert_same((copying[0][:3], copying[1][:1]), (eager[0][:3], eager[1][:1]), exact=False)
    _assert_same(in_place, copying, exact=True)


def test_only_the_weights_fsdp_left_out_are_read_in_place(monkeypatch, replaying):
    experts = _expert_names(_model())
    _, copying = _run(monkeypatch, graph=True, in_place=False, left_out=experts)
    gemma4.region_graph_stats.clear()
    _, in_place = _run(monkeypatch, graph=True, in_place=True, left_out=experts)
    stats = gemma4.region_graph_stats
    assert stats["weights copied"] > 0 and stats["weights read in place"] > 0, dict(stats)
    _assert_same(in_place, copying, exact=True)


def test_a_weight_rebound_after_capture_is_copied_back_to_the_captured_address(monkeypatch, replaying):
    name = sorted(_expert_names(_model()))[0]
    _, copying = _run(monkeypatch, graph=True, in_place=False, rebind=name)
    _, in_place = _run(monkeypatch, graph=True, in_place=True, rebind=name)
    _assert_same(in_place, copying, exact=True)


@pytest.mark.parametrize("set_to_none", [True, False])
def test_one_micro_batch_a_step_copies_no_gradient_unless_grad_is_zeroed_in_place(monkeypatch, replaying, set_to_none):
    """The judged row trains one micro-batch a step: ``.grad`` takes the buffer itself and is gone before the next
    replay. A ``.grad`` zeroed in place instead still aliases the buffer then, so it is copied out first."""
    steps = [[layouts] for layouts in LAYOUTS]
    _, copying = _run(monkeypatch, graph=True, in_place=False, steps=steps, set_to_none=set_to_none)
    gemma4.region_graph_stats.clear()
    _, in_place = _run(monkeypatch, graph=True, in_place=True, steps=steps, set_to_none=set_to_none)
    stats = gemma4.region_graph_stats
    assert stats["layer replays"] == 2 * len(steps) and stats["weights copied"] == 0, dict(stats)
    assert (stats["gradients copied"] == 0) == set_to_none, dict(stats)
    _assert_same(in_place, copying, exact=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
