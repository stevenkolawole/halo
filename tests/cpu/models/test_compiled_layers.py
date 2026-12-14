"""Compiled decoder-layer norms train the eager step, with one graph per norm for every layer and row length, also under
gradient checkpointing; and they are on only for Qwen3.5's text tower on a Hopper or newer GPU."""

import copy

import pytest
import torch
from torch._dynamo.utils import counters

from halo.models import compiled_layers
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

TOLERANCE = 1e-5


def _model(family="qwen3_5"):
    torch.manual_seed(0)
    return tiny_family_model(TINY_DENSE_FAMILIES[family], overrides={"num_hidden_layers": 3})


def _step(model, length):
    generator = torch.Generator().manual_seed(length)
    ids = torch.randint(3, 100, (1, length), generator=generator)
    model.zero_grad(set_to_none=True)
    loss = model(input_ids=ids, labels=ids, use_cache=False).loss
    loss.backward()
    return loss.detach(), {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("checkpointing", ["off", "on"])
def test_compiled_norms_train_the_eager_step(checkpointing):
    torch._dynamo.reset()
    eager = _model()
    compiled = copy.deepcopy(eager)
    for model in (eager, compiled):
        model.train()
        if checkpointing != "off":
            model.gradient_checkpointing_enable({"use_reentrant": False})
    assert compiled_layers.compile_dense_layers(compiled, force=True) == 3
    counters.clear()
    for length in (17, 29, 41):
        got, expected = _step(compiled, length), _step(eager, length)
        torch.testing.assert_close(got[0], expected[0], rtol=TOLERANCE, atol=TOLERANCE)
        assert got[1].keys() == expected[1].keys()
        for name, grad in expected[1].items():
            torch.testing.assert_close(got[1][name], grad, rtol=1e-4, atol=1e-5, msg=name)
    # One graph per norm shape, not one per layer or per row length.
    assert 1 <= counters["stats"]["unique_graphs"] <= len(compiled_layers._NORMS)
    assert compiled.state_dict().keys() == eager.state_dict().keys()


def test_compiling_twice_changes_nothing():
    model = _model()
    compiled_layers.compile_dense_layers(model, force=True)
    impl = compiled_layers._decoder_layers(model)[0].input_layernorm._compiled_call_impl
    compiled_layers.compile_dense_layers(model, force=True)
    assert compiled_layers._decoder_layers(model)[0].input_layernorm._compiled_call_impl is impl


@pytest.mark.parametrize(
    ("family", "capability", "expected"),
    [("qwen3_5", (10, 0), True), ("qwen3_5", (9, 0), True), ("qwen3_5", (8, 0), False), ("qwen3", (9, 0), False)],
)
def test_on_for_qwen3_5_on_hopper_or_newer(monkeypatch, family, capability, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: capability)
    assert compiled_layers.compiles_dense_layers(_model(family)) is expected


def test_off_without_a_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert not compiled_layers.compiles_dense_layers(_model())
    assert compiled_layers.compile_dense_layers(_model()) == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
