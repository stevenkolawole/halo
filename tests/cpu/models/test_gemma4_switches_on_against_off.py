"""Three switches that only change how a GPU runs a Gemma 4 step, each shown on a tiny model on the CPU: on and off give
the same result (or the switch changes nothing there), and each reads its environment variable with the default on.

``HALO_GEMMA_DENSE_OVERLAP`` runs the dense MLP on a side stream beside the experts' exchange: only a CUDA residual
takes it. ``HALO_GEMMA_ROUTER_TAIL`` swaps the router's top-k and scaling for one fused function. ``HALO_FLEX_WIDE_TREE``
sends the 512-wide global tree call to FlexAttention: only a CUDA call takes it."""

import pytest
import torch
from transformers.models.gemma4 import modeling_gemma4

from halo.models.attention import sdpa_flex_sliding
from halo.models.families import gemma4, gemma4_router
from tests.cpu.models.test_gemma4_layer_graph import _config


def _model():
    torch.manual_seed(5)
    model = modeling_gemma4.Gemma4ForCausalLM(_config())
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return model.float().eval()


def _logits(model):
    ids = torch.randint(1, 128, (2, 9), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        return model(input_ids=ids, use_cache=False).logits


def test_dense_overlap_on_and_off_agree_and_a_cpu_layer_never_takes_the_side_stream(monkeypatch):
    gemma4.apply_gemma4_compiled_glue()

    def refuse(*_):
        raise AssertionError("the dense side stream is for CUDA residuals only")

    monkeypatch.setattr(gemma4, "_dense_stream", refuse)
    model = _model()
    monkeypatch.setattr(gemma4, "dense_overlap_enabled", True)
    on = _logits(model)
    monkeypatch.setattr(gemma4, "dense_overlap_enabled", False)
    off = _logits(model)
    assert torch.equal(on, off)


@pytest.mark.parametrize("value, expected", [(None, True), ("0", False), ("1", True)])
def test_dense_overlap_reads_its_switch_with_the_default_on(monkeypatch, value, expected):
    monkeypatch.delenv("HALO_GEMMA_DENSE_OVERLAP", raising=False)
    if value is not None:
        monkeypatch.setenv("HALO_GEMMA_DENSE_OVERLAP", value)
    assert gemma4.env_flag("HALO_GEMMA_DENSE_OVERLAP", default=True) is expected


def test_router_tail_matches_the_upstream_router_forward():
    model = _model()
    router = next(m for m in model.modules() if isinstance(m, modeling_gemma4.Gemma4TextRouter))
    hidden = torch.randn(7, router.proj.in_features, generator=torch.Generator().manual_seed(2))
    upstream = gemma4_router.UPSTREAM_ROUTER_FORWARD(router, hidden)
    fused = gemma4_router._router_forward(router, hidden)
    for got, want in zip(fused, upstream, strict=True):
        torch.testing.assert_close(got, want)


def test_router_tail_is_applied_by_default_and_not_when_its_switch_is_off(monkeypatch):
    calls = []
    monkeypatch.setattr(gemma4, "apply_gemma4_router_tail", lambda: calls.append("tail"))
    monkeypatch.setattr(gemma4, "gemma4_glue_compiled", lambda: False)
    monkeypatch.setattr(gemma4, "patch_layer_forward", lambda *_: None)
    monkeypatch.delenv("HALO_GEMMA_ROUTER_TAIL", raising=False)
    gemma4.apply_gemma4_compiled_glue()
    assert calls == ["tail"]
    monkeypatch.setenv("HALO_GEMMA_ROUTER_TAIL", "0")
    gemma4.apply_gemma4_compiled_glue()
    assert calls == ["tail"]


@pytest.mark.parametrize("value, expected", [(None, True), ("0", False), ("1", True)])
def test_wide_tree_flex_reads_its_switch_with_the_default_on(monkeypatch, value, expected):
    monkeypatch.delenv("HALO_FLEX_WIDE_TREE", raising=False)
    if value is not None:
        monkeypatch.setenv("HALO_FLEX_WIDE_TREE", value)
    assert sdpa_flex_sliding.wide_tree_flex_enabled() is expected


@pytest.mark.parametrize("value", ["0", "1"])
def test_a_cpu_call_never_takes_the_wide_tree_path_whatever_the_switch(monkeypatch, value):
    monkeypatch.setenv("HALO_FLEX_WIDE_TREE", value)
    q = torch.zeros(1, 2, 64, 512)
    assert sdpa_flex_sliding._wide_tree_call(torch.nn.Module(), q, q, q, None) is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
