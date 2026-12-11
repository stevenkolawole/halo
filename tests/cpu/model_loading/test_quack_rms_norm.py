"""HALO_QUACK_RMS_NORM: Qwen3.5's plain norm leaves upstream Liger for quack's fused RMSNorm, with Qwen3.5's ``(1 + w)``
as quack's weight offset; unset, the spec is as before."""

import importlib

import pytest
import torch

from halo.model_loading.liger import family_specs, fused_modules


def _qwen3_5_spec(monkeypatch, value):
    monkeypatch.setenv(family_specs.QUACK_RMS_NORM_ENV, value)
    reloaded = importlib.reload(family_specs)
    return next(spec for spec in reloaded.LIGER_FAMILY_SPECS if "qwen3_5" in spec.model_types)


def test_the_switch_takes_qwen3_5s_plain_norm_from_upstream(monkeypatch):
    try:
        on = _qwen3_5_spec(monkeypatch, "1")
        assert on.rms_norm == ("Qwen3_5RMSNorm",) and on.rms_norm_kernel == "quack"
        assert (on.rms_norm_offset, on.rms_norm_casting_mode, on.upstream_off) == (1.0, "gemma", ("rms_norm",))
        off = _qwen3_5_spec(monkeypatch, "0")
        assert off.rms_norm == () and off.upstream_off == () and off.rms_norm_kernel == "liger"
    finally:
        monkeypatch.delenv(family_specs.QUACK_RMS_NORM_ENV)
        importlib.reload(family_specs)


def test_the_quack_forward_passes_the_offset_and_keeps_the_shape(monkeypatch):
    """quack is CUDA only, so a stand-in records the call; the reference is Qwen3.5's own norm."""
    calls = []

    def stand_in(x, weight, eps, weight_offset):
        calls.append((x.shape, x.is_contiguous(), eps, weight_offset))
        rstd = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
        return (x.float() * rstd * (weight.float() + weight_offset)).to(x.dtype)

    monkeypatch.setattr("quack.rmsnorm.rmsnorm", stand_in, raising=False)
    norm = torch.nn.Module()
    norm.weight, norm.variance_epsilon, norm.offset = torch.nn.Parameter(torch.randn(8)), 1e-6, 1.0
    x = torch.randn(2, 3, 4, 8).transpose(1, 2)  # not contiguous, as a head-wise norm's input may be
    out = fused_modules.quack_rms_norm_forward(norm, x)
    reference = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + norm.weight.float())
    assert out.shape == x.shape and torch.allclose(out, reference.to(x.dtype))
    assert calls == [((24, 8), True, 1e-6, 1.0)]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
