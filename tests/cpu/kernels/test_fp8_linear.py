#!/usr/bin/env python
"""FP8 products of the decoder's linear layers stay close to bf16's, run the forward in bf16 under the backward-only mode,
and leave forwards without a gradient unchanged. On a CPU the FP8 product is computed by dequantizing the same operands."""

import statistics
from functools import partial

import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint, create_selective_checkpoint_contexts

from halo.kernels.lowp import fp8_linear
from halo.kernels.lowp.fp8_linear import apply_fp8_linears, fp8_mode
from halo.models.gradient_checkpointing_plan import plan_layers
from halo.models.kept_layers import _matmul_policy
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

pytestmark = pytest.mark.cpu


def _layers(seed: int = 0) -> nn.ModuleList:
    torch.manual_seed(seed)
    layer = nn.Sequential(nn.Linear(64, 128, bias=False), nn.SiLU(), nn.Linear(128, 64, bias=True))
    return nn.ModuleList([layer]).to(torch.bfloat16)


def _run(layers: nn.ModuleList, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
    x = x.clone().requires_grad_(True)
    out = layers[0](x)
    out.float().square().mean().backward()
    grads = [p.grad.float().clone() for p in layers.parameters()]
    layers.zero_grad(set_to_none=True)
    return out.detach().float(), grads, x.grad.float()


def _relative(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).norm() / b.norm()).item()


@pytest.fixture(autouse=True)
def _off_after():
    yield
    fp8_linear.STATE.mode, fp8_linear.STATE.scaling = "off", "tensorwise"


@pytest.mark.parametrize("scaling", ["tensorwise", "rowwise"])
def test_products_stay_near_bf16_and_backward_mode_keeps_the_forward(scaling):
    x = torch.randn(2, 37, 64).to(torch.bfloat16)  # 74 tokens: the weight gradient pads them to a multiple of 16
    reference = _run(_layers(), x)
    layers = _layers()
    assert apply_fp8_linears(layers, "forward_backward", scaling) == 2
    out, grads, grad_x = _run(layers, x)
    assert 0 < _relative(out, reference[0]) < 0.08
    assert all(
        0 < _relative(g, r) < 0.15
        for g, r in zip(grads[:2] + grads[3:], reference[1][:2] + reference[1][3:], strict=False)
    )
    assert 0 < _relative(grad_x, reference[2]) < 0.15
    with fp8_mode("backward", scaling):
        out, grads, grad_x = _run(layers, x)
    assert torch.equal(out, reference[0])
    assert 0 < _relative(grad_x, reference[2]) < 0.15


def test_a_no_gradient_forward_matches_the_trained_forward_and_off_mode_is_bf16():
    x = torch.randn(3, 16, 64).to(torch.bfloat16)
    layers = _layers()
    plain = layers[0](x)
    apply_fp8_linears(layers, "forward_backward")
    trained = layers[0](x)
    with torch.no_grad():
        assert torch.equal(layers[0](x), trained)
    assert not torch.equal(trained, plain)
    calls = fp8_linear.STATE.calls
    with fp8_mode("off"):
        assert torch.equal(_run(layers, x)[0], _run(_layers(), x)[0])
    assert fp8_linear.STATE.calls == calls


def test_misaligned_layers_are_left_alone_and_an_empty_match_raises():
    odd = nn.ModuleList([nn.Linear(60, 64)])
    with pytest.raises(RuntimeError, match="no decoder linear"):
        apply_fp8_linears(odd, "backward")
    with pytest.raises(ValueError, match="expected forward_backward or backward"):
        apply_fp8_linears(_layers(), "off")


def test_a_layer_keeping_its_products_trains_what_the_plain_layer_trains():
    layers = _layers()
    apply_fp8_linears(layers, "forward_backward")
    x = torch.randn(40, 64).to(torch.bfloat16)
    plain = _run(layers, x)
    context = partial(create_selective_checkpoint_contexts, _matmul_policy)
    kept = _run(nn.ModuleList([_Checkpointed(layers[0], context)]), x)
    assert all(
        torch.equal(a, b) for a, b in zip([plain[0], *plain[1], plain[2]], [kept[0], *kept[1], kept[2]], strict=False)
    )


class _Checkpointed(nn.Module):
    def __init__(self, inner: nn.Module, context):
        super().__init__()
        self.inner, self.context = inner, context

    def forward(self, x):
        return checkpoint(self.inner, x, use_reentrant=False, context_fn=self.context)


# The tiny Muse Glimmer's own bf16 gradients are 0.16 from float32's (Qwen3's 0.015), so its FP8 forward is checked
# by the replay on the real model; here it runs the backward-only version.
@pytest.mark.parametrize(
    ("family", "mode"), [("qwen3", "forward_backward"), ("qwen3_5", "forward_backward"), ("muse_glimmer", "backward")]
)
def test_a_checkpointed_bf16_decoder_runs_its_linear_layers_in_fp8(family, mode):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES[family]).to(torch.bfloat16).train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    ids = torch.randint(0, model.config.get_text_config().vocab_size, (2, 24))

    def loss_and_gradients():
        model.zero_grad(set_to_none=True)
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        return loss.item(), [p.grad.float().clone() for p in model.parameters() if p.grad is not None]

    plain = loss_and_gradients()
    assert apply_fp8_linears(plan_layers(model), mode) > 0
    calls = fp8_linear.STATE.calls
    fp8 = loss_and_gradients()
    assert fp8_linear.STATE.calls > calls
    assert (fp8[0] == plain[0]) == (mode == "backward") and abs(fp8[0] - plain[0]) / plain[0] < 0.05
    assert 0 < statistics.median(_relative(a, b) for a, b in zip(fp8[1], plain[1], strict=True)) < 0.25
