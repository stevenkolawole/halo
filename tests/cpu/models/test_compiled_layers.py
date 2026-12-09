"""Compiled decoder-layer MLPs and norms train the eager step, with one graph per part for every layer and row length,
also under gradient checkpointing and Muse Glimmer's saved matmuls; and they are on only for the measured dense
families on a Hopper GPU."""

import copy

import pytest
import torch
from liger_kernel.transformers import rms_norm
from liger_kernel.transformers import swiglu as swiglu_module
from liger_kernel.transformers.monkey_patch import _patch_rms_norm_module, _patch_swiglu_module
from torch._dynamo.utils import counters

from halo.models import compiled_layers
from halo.models.families import muse_glimmer
from halo.models.kept_layers import apply_saved_matmuls
from tests.common.tiny_models import TINY_DENSE_FAMILIES, TINY_MINISTRAL3_VLM_FAMILY, tiny_family_model

FAMILIES = {
    "qwen3_5": TINY_DENSE_FAMILIES["qwen3_5"],
    "muse_glimmer": TINY_DENSE_FAMILIES["muse_glimmer"],
    "ministral3": TINY_MINISTRAL3_VLM_FAMILY,
}
TOLERANCE = 1e-5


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
    parts = 1 + sum(hasattr(compiled_layers._decoder_layers(compiled)[0], name) for name in compiled_layers._NORMS)
    assert 1 <= counters["stats"]["unique_graphs"] <= parts
    assert compiled.state_dict().keys() == eager.state_dict().keys()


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


def _recomputed(function, ctx, grad, count):
    """Backward by autograd through the eager formula, for the stand-ins of Liger's Functions below."""
    inputs = [tensor.detach().requires_grad_() for tensor in ctx.saved_tensors]
    with torch.enable_grad():
        grads = torch.autograd.grad(function(ctx, *inputs), inputs, grad)
    return (*grads, *([None] * count))


class _LigerNormStandIn(torch.autograd.Function):
    """LigerRMSNormFunction's signature and Gemma-style formula. The graph break stands for its Triton kernel, which
    Dynamo fails on (`overwrite_tensor_vt_proxy`) and which cannot run on a CPU."""

    @staticmethod
    def _norm(ctx, x, weight):
        upcast = x.float()
        return (
            upcast * torch.rsqrt(upcast.pow(2).mean(-1, keepdim=True) + ctx.eps) * (ctx.offset + weight.float())
        ).to(x.dtype)

    @staticmethod
    def forward(ctx, x, weight, eps, offset, casting_mode, in_place, row_mode):
        torch._dynamo.graph_break()
        ctx.eps, ctx.offset = eps, offset
        ctx.save_for_backward(x, weight)
        return _LigerNormStandIn._norm(ctx, x, weight)

    @staticmethod
    def backward(ctx, grad):
        return _recomputed(_LigerNormStandIn._norm, ctx, grad, 5)


class _LigerSiluMulStandIn(torch.autograd.Function):
    @staticmethod
    def _product(ctx, gate, up):
        return torch.nn.functional.silu(gate) * up

    @staticmethod
    def forward(ctx, gate, up):
        torch._dynamo.graph_break()
        ctx.save_for_backward(gate, up)
        return _LigerSiluMulStandIn._product(ctx, gate, up)

    @staticmethod
    def backward(ctx, grad):
        return _recomputed(_LigerSiluMulStandIn._product, ctx, grad, 0)


def _with_liger(model, monkeypatch, swiglu):
    """Liger's own instance patches on every decoder layer, as `apply_liger_kernel_to_qwen3_5` installs them, with its
    autograd Functions swapped for the stand-ins."""
    monkeypatch.setattr(rms_norm, "LigerRMSNormFunction", _LigerNormStandIn)
    monkeypatch.setattr(swiglu_module, "_swiglu_dispatch", _LigerSiluMulStandIn.apply)
    for layer in compiled_layers._decoder_layers(model):
        _patch_rms_norm_module(layer.input_layernorm, offset=1.0, casting_mode="gemma", in_place=False)
        _patch_rms_norm_module(layer.post_attention_layernorm, offset=1.0, casting_mode="gemma", in_place=False)
        if swiglu:
            _patch_swiglu_module(layer.mlp, swiglu_module.LigerQwen3MoeSwiGLUMLP)
    return model


def test_parts_liger_replaced_stay_eager_and_the_rest_compiles(monkeypatch):
    torch._dynamo.reset()
    eager = _with_liger(_model("qwen3_5"), monkeypatch, swiglu=False)
    compiled = copy.deepcopy(eager)
    eager.train()
    compiled.train()
    assert compiled_layers.compile_dense_layers(compiled, force=True) == 3
    layer = compiled_layers._decoder_layers(compiled)[0]
    assert layer.mlp._compiled_call_impl is not None
    assert (
        layer.input_layernorm._compiled_call_impl is None
        and layer.post_attention_layernorm._compiled_call_impl is None
    )
    with torch._dynamo.error_on_graph_break(True):  # nothing compiled reaches Liger's Functions
        for length in (17, 29):
            _assert_close(_step(compiled, length), _step(eager, length))


def test_a_layer_liger_wholly_replaced_compiles_nothing(monkeypatch):
    model = _with_liger(_model("qwen3_5"), monkeypatch, swiglu=True)
    assert compiled_layers.compile_dense_layers(model, force=True) == 0
    assert all(part._compiled_call_impl is None for part in model.modules())


def test_compiling_liger_parts_fails_without_the_skip(monkeypatch):
    """Control: with the skip off, compile traces into Liger's norm, the failure the GPU runs hit."""
    torch._dynamo.reset()
    model = _with_liger(_model("qwen3_5"), monkeypatch, swiglu=False)
    model.train()
    monkeypatch.setattr(compiled_layers, "_is_liger_part", lambda part: False)
    compiled_layers.compile_dense_layers(model, force=True)
    with (
        torch._dynamo.error_on_graph_break(True),
        pytest.raises(torch._dynamo.exc.Unsupported, match="autograd.Function"),
    ):
        _step(model, 17)


def test_liger_class_swap_is_recognised():
    assert compiled_layers._is_liger_part(rms_norm.LigerRMSNormForQwen3Next(8))
    assert not compiled_layers._is_liger_part(compiled_layers._decoder_layers(_model("qwen3_5"))[0].mlp)
