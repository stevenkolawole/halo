#!/usr/bin/env python
"""The bf16 copy of an fp32 expert bank (``halo/optimizers/bf16_shadow.py``) gives the forward the bits and the weight
the gradient of ``param.to(torch.bfloat16)``, is rebuilt after any writer but the fused step, and AdamWBF16's fused fp32
step writes it and marks it current, deferred or not. Off CUDA a stand-in writes the weight and the copy through
``.data``, which bumps no version counter, as the Triton kernel does not."""

import pytest
import torch
from torch import nn

from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.optimizers.bf16_shadow import BF16Shadow, cast_through_shadow

LAYERS, STEPS = 3, 3


def _kernel_stand_in(
    p, grad, exp_avg, exp_avg_sq, *, beta1, beta2, step_size, bc2_sqrt, eps, wd_factor, shadow=None, **_
):
    exp_avg.data.mul_(beta1).add_(grad, alpha=1.0 - beta1)
    exp_avg_sq.data.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
    p.data.mul_(wd_factor).addcdiv_(exp_avg, (exp_avg_sq.sqrt() / bc2_sqrt).add_(eps), value=-step_size)
    if shadow is not None:
        shadow.data.copy_(p.data)


@pytest.fixture(autouse=True)
def stand_in(monkeypatch):
    monkeypatch.setattr(adamw_bf16, "can_fuse", lambda *tensors: True)
    monkeypatch.setattr(adamw_bf16, "fused_adam_fp32_step", _kernel_stand_in)


class _Bank(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(2, 8, 8))
        self.shadow: BF16Shadow | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = (
            self.weight.to(torch.bfloat16) if self.shadow is None else cast_through_shadow(self.weight, self.shadow)
        )
        return torch.bmm(x.to(torch.bfloat16), weight).float()


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def test_the_copy_reads_and_differentiates_as_the_cast():
    torch.manual_seed(0)
    weight = torch.randn(2, 8, 8, requires_grad=True)
    upstream = torch.randn(2, 8, 8, dtype=torch.bfloat16)
    shadow = BF16Shadow(weight)
    through_copy = cast_through_shadow(weight, shadow)
    assert torch.equal(_bits(through_copy), _bits(weight.to(torch.bfloat16)))
    (grad_copy,) = torch.autograd.grad(through_copy, weight, upstream)
    (grad_cast,) = torch.autograd.grad(weight.to(torch.bfloat16), weight, upstream)
    assert grad_copy.dtype == torch.float32 and torch.equal(_bits(grad_copy), _bits(grad_cast))


def test_a_write_outside_the_fused_step_rebuilds_the_copy():
    weight = torch.randn(4, 4)
    shadow = BF16Shadow(weight)
    weight.mul_(3.0)  # an in-place writer: a load_state_dict copy, a move of expert rows, the eager step
    assert torch.equal(_bits(shadow.current(weight)), _bits(weight.to(torch.bfloat16)))
    weight.data = torch.randn(4, 4)  # a new storage
    assert torch.equal(_bits(shadow.current(weight)), _bits(weight.to(torch.bfloat16)))
    weight.data.add_(1.0)  # bumps no version: only invalidate() catches it
    shadow.invalidate()
    assert torch.equal(_bits(shadow.current(weight)), _bits(weight.to(torch.bfloat16)))


def test_a_marked_copy_is_trusted():
    weight = torch.randn(4, 4)
    shadow = BF16Shadow(weight)
    weight.data.add_(1.0)
    shadow.tensor.data.copy_(weight.data)
    shadow.mark(weight)
    held = shadow.tensor
    assert shadow.current(weight) is held


def _train(shadowed: bool, deferred: bool, transient: bool = False):
    torch.manual_seed(0)
    model = nn.Sequential(*(_Bank() for _ in range(LAYERS)))
    named = list(model.named_parameters())
    optimizer = AdamWBF16([{"params": [p for _, p in named], "param_names": [n for n, _ in named]}], lr=1e-2)
    if deferred:
        optimizer.defer_module_updates(list(model), lambda layer: [layer.weight])
    if shadowed:
        for layer in model:
            layer.shadow = BF16Shadow(layer.weight, transient=transient)
        optimizer.attach_bf16_shadows({layer.weight: layer.shadow for layer in model})
    losses, grads = [], []
    for step in range(STEPS):
        torch.manual_seed(100 + step)
        loss = model(torch.randn(2, 3, 8)).square().sum()
        if shadowed and not transient:
            for layer in model:
                assert torch.equal(_bits(layer.shadow.tensor), _bits(layer.weight.detach().to(torch.bfloat16)))
        if transient:
            # Each forward took its copy: none is held by the shadow between the forward and the next step.
            assert all(layer.shadow.tensor is None for layer in model)
        loss.backward()
        losses.append(loss.detach())
        grads += [layer.weight.grad.clone() for layer in model]
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    optimizer.flush_deferred_updates()
    return losses, grads, [layer.weight.detach().clone() for layer in model]


@pytest.mark.parametrize("deferred", [False, True])
def test_the_step_keeps_losses_and_gradients_of_the_cast(deferred):
    on, off = _train(True, deferred), _train(False, deferred)
    for a, b in zip(sum(on, []), sum(off, []), strict=True):
        assert torch.equal(_bits(a), _bits(b))


def test_a_transient_copy_keeps_losses_gradients_and_weights_bitwise():
    on, off = _train(True, True, transient=True), _train(False, True)
    for a, b in zip(sum(on, []), sum(off, []), strict=True):
        assert torch.equal(_bits(a), _bits(b))


def test_a_transient_copy_is_used_once_then_cast():
    weight = torch.randn(4, 4)
    shadow = BF16Shadow(weight, transient=True)
    assert shadow.tensor is None
    first = shadow.current(weight)  # nothing filled yet: the cast
    assert torch.equal(_bits(first), _bits(weight.to(torch.bfloat16)))
    filled = weight.to(torch.bfloat16)
    shadow.fill(filled, weight)
    assert shadow.current(weight) is filled and shadow.tensor is None
    weight.mul_(2.0)
    shadow.fill(torch.zeros(4, 4, dtype=torch.bfloat16), weight)
    weight.add_(1.0)  # a writer after the fill: the stale copy is dropped for the cast
    assert torch.equal(_bits(shadow.current(weight)), _bits(weight.to(torch.bfloat16)))


def test_the_upcast_node_takes_a_ready_copy():
    from halo.kernels.grouped_mm import grouped_mm_upcast_weight  # noqa: PLC0415

    torch.manual_seed(0)
    x = torch.randn(6, 8, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(2, 8, 4, requires_grad=True)
    offs = torch.tensor([3, 6], dtype=torch.int32)
    try:
        base = grouped_mm_upcast_weight(x, weight, offs=offs)
    except (RuntimeError, NotImplementedError) as error:
        pytest.skip(f"no grouped_mm on this CPU build: {error}")
    ready = grouped_mm_upcast_weight(x, weight, offs=offs, compute_weight=weight.detach().to(torch.bfloat16))
    assert torch.equal(_bits(base), _bits(ready))
    upstream = torch.randn_like(base)
    g_base = torch.autograd.grad(base, (x, weight), upstream)
    g_ready = torch.autograd.grad(ready, (x, weight), upstream)
    for a, b in zip(g_base, g_ready, strict=True):
        assert torch.equal(_bits(a), _bits(b))


def test_a_load_state_dict_reaches_the_forward():
    torch.manual_seed(0)
    layer = _Bank()
    layer.shadow = BF16Shadow(layer.weight)
    layer.load_state_dict({"weight": torch.randn(2, 8, 8)})
    assert torch.equal(
        _bits(cast_through_shadow(layer.weight, layer.shadow)), _bits(layer.weight.detach().to(torch.bfloat16))
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
