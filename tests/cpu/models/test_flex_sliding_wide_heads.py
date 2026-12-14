"""The flex-sliding backend reads head widths per layer, in the resolver's wide-head check and the warm-up's calls.
A heterogeneous ``config.head_dim`` raises a ``RuntimeError``, which ``getattr(..., None)`` does not catch."""

import types

import pytest
from transformers import Gemma4ForCausalLM, Gemma4TextConfig, MistralConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextAttention

from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.layout import AttentionCall
from halo.models.attention.sdpa_flex_sliding import flex_attention_calls
from halo.models.attention.selection import FLASH_MAX_HEAD_DIM, has_head_dim_beyond_flash
from tests.common.models import TINY_GEMMA4_WIDE_HEAD_CONFIG


def _gemma4(head_dim: int, global_head_dim: int) -> Gemma4TextConfig:
    return Gemma4TextConfig(
        **{
            **TINY_GEMMA4_WIDE_HEAD_CONFIG,
            "num_hidden_layers": 4,
            "head_dim": head_dim,
            "global_head_dim": global_head_dim,
            "layer_types": ["sliding_attention", "sliding_attention", "full_attention", "full_attention"],
        }
    )


def test_a_per_layer_head_dim_is_read_per_layer():
    config = _gemma4(head_dim=256, global_head_dim=2 * FLASH_MAX_HEAD_DIM)
    with pytest.raises(RuntimeError):  # the global attribute is ambiguous on this config
        _ = config.head_dim
    assert has_head_dim_beyond_flash(config) is True


def test_narrow_per_layer_heads_are_not_wide():
    config = _gemma4(head_dim=64, global_head_dim=FLASH_MAX_HEAD_DIM)
    assert has_head_dim_beyond_flash(config) is False


def test_a_uniform_config_reads_its_single_head_dim():
    assert has_head_dim_beyond_flash(MistralConfig(head_dim=FLASH_MAX_HEAD_DIM)) is False
    assert has_head_dim_beyond_flash(MistralConfig(head_dim=2 * FLASH_MAX_HEAD_DIM)) is True


def test_the_warmup_compiles_what_the_sliding_layers_call_with():
    """Dynamo guards on ``scaling`` (Gemma 4 attends at 1.0), so a graph for any other value compiles mid-run.
    The 512-wide global layers take no FlexAttention call, so they add none."""
    model = Gemma4ForCausalLM(_gemma4(head_dim=256, global_head_dim=2 * FLASH_MAX_HEAD_DIM))
    sliding = [m for m in model.modules() if isinstance(m, Gemma4TextAttention) and m.sliding_window]
    assert {m.scaling for m in sliding} == {1.0}  # not the default head_dim ** -0.5
    assert flex_attention_calls(model) == {AttentionCall(4, 2, 256, 256, 32, 1.0, None)}


WIDE_CALL = AttentionCall(16, 2, 512, 512, None, 1.0, None)


@pytest.mark.parametrize(
    ("capability", "runs"), [((9, 0), True), ((10, 0), False), ((10, 3), False), ((12, 0), False), ((8, 0), False)]
)
def test_wide_tree_calls_run_on_hopper_only(monkeypatch, capability, runs):
    monkeypatch.setattr(sdpa_flex_sliding.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(sdpa_flex_sliding.torch.cuda, "get_device_capability", lambda *_: capability)
    monkeypatch.setattr(sdpa_flex_sliding, "_wide_tree_failed", False)
    assert sdpa_flex_sliding._wide_tree_runs(WIDE_CALL) is runs


def test_a_wide_warmup_that_fails_off_hopper_leaves_the_global_calls_on_matmul(monkeypatch):
    monkeypatch.setattr(sdpa_flex_sliding, "_WIDE_TREE_CAPABILITIES", (9, 10))  # a capability added later
    monkeypatch.setattr(sdpa_flex_sliding.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(sdpa_flex_sliding.torch.cuda, "get_device_capability", lambda *_: (10, 0))
    monkeypatch.setattr(sdpa_flex_sliding, "_wide_tree_failed", False)
    monkeypatch.setattr(
        sdpa_flex_sliding, "effective_attn_implementation", lambda _: sdpa_flex_sliding.SDPA_FLEX_SLIDING
    )
    monkeypatch.setattr(sdpa_flex_sliding, "flex_attention_calls", lambda _: set())
    monkeypatch.setattr(sdpa_flex_sliding, "attention_calls", lambda _: {WIDE_CALL})
    monkeypatch.setattr(sdpa_flex_sliding, "interval_block_mask", lambda *_: None)

    def too_big(*_, **__):
        raise RuntimeError("out of resource: shared memory")

    monkeypatch.setattr(sdpa_flex_sliding, "_warm_call", too_big)
    sdpa_flex_sliding.warm_flex_tree_kernels(
        types.SimpleNamespace(config=None),
        dtype=sdpa_flex_sliding.torch.bfloat16,
        device=sdpa_flex_sliding.torch.device("cpu"),
    )
    assert sdpa_flex_sliding._wide_tree_failed is True
    assert sdpa_flex_sliding._wide_tree_runs(WIDE_CALL) is False


def test_a_wide_warmup_that_fails_on_hopper_still_raises(monkeypatch):
    monkeypatch.setattr(sdpa_flex_sliding.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(sdpa_flex_sliding.torch.cuda, "get_device_capability", lambda *_: (9, 0))
    monkeypatch.setattr(sdpa_flex_sliding, "_wide_tree_failed", False)
    monkeypatch.setattr(
        sdpa_flex_sliding, "effective_attn_implementation", lambda _: sdpa_flex_sliding.SDPA_FLEX_SLIDING
    )
    monkeypatch.setattr(sdpa_flex_sliding, "flex_attention_calls", lambda _: set())
    monkeypatch.setattr(sdpa_flex_sliding, "attention_calls", lambda _: {WIDE_CALL})
    monkeypatch.setattr(sdpa_flex_sliding, "interval_block_mask", lambda *_: None)
    monkeypatch.setattr(sdpa_flex_sliding, "_warm_call", lambda *_, **__: (_ for _ in ()).throw(RuntimeError("bug")))
    with pytest.raises(RuntimeError):
        sdpa_flex_sliding.warm_flex_tree_kernels(
            types.SimpleNamespace(config=None),
            dtype=sdpa_flex_sliding.torch.bfloat16,
            device=sdpa_flex_sliding.torch.device("cpu"),
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
