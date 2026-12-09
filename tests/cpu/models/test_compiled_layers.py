"""Compiled decoder-layer MLPs and norms train the eager step, with one graph per part for every layer and row length,
also under gradient checkpointing and Muse Glimmer's saved matmuls; and they are on only for the measured dense
families on a Hopper GPU."""

import copy

import pytest
import torch
from torch._dynamo.utils import counters

from halo.models import compiled_layers
from halo.models.families import gemma4, muse_glimmer
from halo.models.kept_layers import apply_saved_matmuls
from tests.common.tiny_models import (
    TINY_DENSE_FAMILIES,
    TINY_MINISTRAL3_VLM_FAMILY,
    TINY_MOE_FAMILIES,
    tiny_family_model,
)

FAMILIES = {
    "qwen3_5": TINY_DENSE_FAMILIES["qwen3_5"],
    "muse_glimmer": TINY_DENSE_FAMILIES["muse_glimmer"],
    "ministral3": TINY_MINISTRAL3_VLM_FAMILY,
    # Experts beside a dense MLP: the dense MLP, the norms and the router compile; the experts stay eager.
    "gemma4_text": TINY_MOE_FAMILIES["gemma4_text"],
}
TOLERANCE = 1e-5


@pytest.fixture(autouse=True)
def _upstream_gemma4(monkeypatch):
    """The compiled glue patches Gemma 4's layer class and rotary process-wide; each test starts and ends on upstream's."""
    monkeypatch.setattr(gemma4._LAYER, "forward", gemma4.UPSTREAM_LAYER_FORWARD)
    monkeypatch.setattr(gemma4.modeling_gemma4, "apply_rotary_pos_emb", gemma4.UPSTREAM_ROTARY)


def _model(family):
    torch.manual_seed(0)
    return tiny_family_model(FAMILIES[family], overrides={"num_hidden_layers": 3})


def _step(model, length):
    generator = torch.Generator().manual_seed(length)
    ids = torch.randint(3, 100, (1, length), generator=generator)
    model.zero_grad(set_to_none=True)
    loss = model(input_ids=ids, labels=ids, use_cache=False).loss
    loss.backward()
    return loss.detach(), {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


def _assert_close(got, expected):
    torch.testing.assert_close(got[0], expected[0], rtol=TOLERANCE, atol=TOLERANCE)
    assert got[1].keys() == expected[1].keys()
    for name, grad in expected[1].items():
        torch.testing.assert_close(got[1][name], grad, rtol=1e-4, atol=1e-5, msg=name)


@pytest.mark.parametrize("checkpointing", ["off", "on", "saved_matmuls"])
@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_compiled_parts_train_the_eager_step(family, checkpointing):
    if checkpointing == "saved_matmuls" and family != "muse_glimmer":
        pytest.skip("saved matmuls are Muse Glimmer's layout")
    torch._dynamo.reset()
    eager = _model(family)
    compiled = copy.deepcopy(eager)
    for model in (eager, compiled):
        model.train()
        if checkpointing != "off":
            model.gradient_checkpointing_enable({"use_reentrant": False})
        if checkpointing == "saved_matmuls":
            assert apply_saved_matmuls(model)
    assert compiled_layers.compile_dense_layers(compiled, force=True) == 3
    counters.clear()
    for length in (17, 29, 41):
        _assert_close(_step(compiled, length), _step(eager, length))
    # One graph per kind of part (MLP and each norm shape), not one per layer or per row length.
    first = compiled_layers._decoder_layers(compiled)[0]
    parts = len(compiled_layers._parts(first, compiled_layers.text_config(compiled.config).model_type))
    assert 1 <= counters["stats"]["unique_graphs"] <= parts
    assert compiled.state_dict().keys() == eager.state_dict().keys()


@pytest.mark.parametrize("checkpointing", ["off", "on"])
def test_gemma4_compiled_glue_trains_the_upstream_step(monkeypatch, checkpointing):
    torch._dynamo.reset()
    eager = _model("gemma4_text")
    compiled = copy.deepcopy(eager)
    for model in (eager, compiled):
        model.train()
        if checkpointing == "on":
            model.gradient_checkpointing_enable({"use_reentrant": False})
    lengths = (17, 29, 41)
    expected = [_step(eager, length) for length in lengths]
    assert not gemma4.gemma4_glue_compiled()
    compiled_layers.compile_dense_layers(compiled, force=True)
    assert gemma4.gemma4_glue_compiled()
    assert gemma4.modeling_gemma4.apply_rotary_pos_emb is gemma4._compiled_rotary
    calls = []
    norm_add = gemma4._compiled_norm_add
    monkeypatch.setattr(gemma4, "_compiled_norm_add", lambda *args: calls.append(1) or norm_add(*args))
    for length, reference in zip(lengths, expected, strict=True):
        _assert_close(_step(compiled, length), reference)
    # Two pairs per layer per forward; checkpointing reruns layers' forwards in the backward, so the patched class is
    # still checkpointed.
    forwards = 2 * 3 * len(lengths)
    assert len(calls) > forwards if checkpointing == "on" else len(calls) == forwards


def test_gemma4_glue_is_idempotent():
    compiled_layers.compile_dense_layers(_model("gemma4_text"), force=True)
    forward = gemma4._LAYER.forward
    gemma4.apply_gemma4_compiled_glue()
    assert gemma4._LAYER.forward is forward


def test_gemma4_experts_stay_eager_and_its_router_compiles():
    model = _model("gemma4_text")
    compiled_layers.compile_dense_layers(model, force=True)
    for layer in compiled_layers._decoder_layers(model):
        assert layer.mlp._compiled_call_impl is not None
        assert layer.router._compiled_call_impl is not None
        assert layer.pre_feedforward_layernorm_2._compiled_call_impl is not None
        assert layer.experts._compiled_call_impl is None


def test_compiling_twice_changes_nothing():
    model = _model("ministral3")
    compiled_layers.compile_dense_layers(model, force=True)
    impl = model.model.language_model.layers[0].mlp._compiled_call_impl
    compiled_layers.compile_dense_layers(model, force=True)
    assert model.model.language_model.layers[0].mlp._compiled_call_impl is impl


@pytest.mark.parametrize(
    ("family", "capability", "expected"),
    [
        ("ministral3", (9, 0), True),
        ("ministral3", (8, 0), False),
        ("qwen3_5", (10, 0), True),
        ("muse_glimmer", (9, 0), True),
        ("gemma4_text", (9, 0), True),
        ("gemma4_text", (8, 0), False),
    ],
)
def test_on_for_measured_families_on_hopper_or_newer(monkeypatch, family, capability, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: capability)
    monkeypatch.setattr(muse_glimmer, "muse_glimmer_fused", lambda: False)
    assert compiled_layers.compiles_dense_layers(_model(family)) is expected


def test_off_for_muse_glimmer_on_its_fused_kernels(monkeypatch, caplog):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (9, 0))
    model = _model("muse_glimmer")
    for cls in (muse_glimmer._LAYER, muse_glimmer._MLP, muse_glimmer._NORM):
        monkeypatch.setattr(cls, "forward", cls.forward)
    muse_glimmer.apply_muse_glimmer_patches()
    assert muse_glimmer.muse_glimmer_fused()
    assert not compiled_layers.compiles_dense_layers(model)
    with caplog.at_level("INFO", logger=compiled_layers.__name__):
        assert compiled_layers.compile_dense_layers(model) == 0
    assert "run on fused Triton kernels" in caplog.text
    assert compiled_layers.compiles_dense_layers(_model("ministral3"))


def test_off_for_other_families_and_without_a_gpu(monkeypatch):
    torch.manual_seed(0)
    qwen3 = tiny_family_model(TINY_DENSE_FAMILIES["qwen3"])
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (9, 0))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert not compiled_layers.compiles_dense_layers(qwen3)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert not compiled_layers.compiles_dense_layers(_model("ministral3"))
    assert compiled_layers.compile_dense_layers(_model("ministral3")) == 0
