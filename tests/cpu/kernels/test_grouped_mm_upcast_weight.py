"""fp32 master expert weights through ``grouped_mm_upcast_weight``: off a GPU every ``HALO_EXPERT_WGRAD_FP32`` mode
runs the bf16 product and cast, bitwise equal to ``grouped_mm(x, W.to(bf16))``; unknown modes read as ``quack``."""

import pytest
import torch

from halo.kernels import grouped_mm as gm


@pytest.mark.parametrize("mode", ["quack", "torch", "off"])
def test_upcast_weight_matches_cast_path_on_cpu(monkeypatch, mode):
    monkeypatch.setenv(gm.WGRAD_FP32_ENV, mode)
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(48, 32, generator=gen).to(torch.bfloat16)
    w = torch.randn(3, 32, 16, generator=gen)
    offs = torch.tensor([16, 16, 48], dtype=torch.int32)  # the second expert gets no rows
    grad = torch.randn(48, 16, generator=gen).to(torch.bfloat16)

    x_ref, w_ref = x.clone().requires_grad_(), w.clone().requires_grad_()
    gm.grouped_mm(x_ref, w_ref.to(torch.bfloat16), offs=offs).backward(grad)
    x_new, w_new = x.clone().requires_grad_(), w.clone().requires_grad_()
    out = gm.grouped_mm_upcast_weight(x_new, w_new, offs=offs, dtype=torch.bfloat16)
    out.backward(grad)

    assert out.dtype == torch.bfloat16 and w_new.grad.dtype == torch.float32
    assert torch.equal(x_new.grad, x_ref.grad)
    assert torch.equal(w_new.grad, w_ref.grad)


def test_wgrad_mode_reads_env(monkeypatch):
    for value, expected in [("off", "off"), (" Torch ", "torch"), ("bogus", "quack")]:
        monkeypatch.setenv(gm.WGRAD_FP32_ENV, value)
        assert gm._wgrad_fp32_mode() == expected
    monkeypatch.delenv(gm.WGRAD_FP32_ENV)
    assert gm._wgrad_fp32_mode() == "quack"


def test_the_fp32_weight_gradient_defaults_off_on_blackwell_unless_named(monkeypatch):
    """HALO_EXPERT_WGRAD_FP32 unset: "off" on compute capability 10 and above, "quack" below; a named value wins."""
    monkeypatch.delenv(gm.WGRAD_FP32_ENV, raising=False)
    cuda = torch.device("cuda", 0)
    for capability, expected in (((10, 3), "off"), ((10, 0), "off"), ((9, 0), "quack")):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None, c=capability: c)
        assert gm._wgrad_fp32_mode(cuda) == expected
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 3))
    monkeypatch.setenv(gm.WGRAD_FP32_ENV, "quack")
    assert gm._wgrad_fp32_mode(cuda) == "quack"
    assert gm._wgrad_fp32_mode(torch.device("cpu")) == "quack"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
