#!/usr/bin/env python
"""Gemma 4's KV-shared layers read keys and values an earlier layer stores in a dict during the forward. A reentrant
checkpoint runs that layer's first forward without a graph, so the gradient through the shared keys is lost. The
26B-A4B rows keep ``num_kv_shared_layers`` at its default, 0."""

import pytest
import torch

from tests.common.tiny_models import TINY_FAMILY_ROSTER, tiny_family_model


def _gradients(num_kv_shared_layers: int, use_reentrant: bool | None) -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    model = tiny_family_model(
        TINY_FAMILY_ROSTER["gemma4_text"],
        overrides={
            "num_hidden_layers": 4,
            "num_kv_shared_layers": num_kv_shared_layers,
            "sliding_window": 6,
            "layer_types": ["sliding_attention", "full_attention"] * 2,
        },
    ).train()
    model.config._attn_implementation = "sdpa"
    if use_reentrant is not None:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
    ids = torch.randint(0, 128, (1, 24), generator=torch.Generator().manual_seed(1))
    model(input_ids=ids, labels=ids).loss.backward()
    return {name: param.grad for name, param in model.named_parameters() if param.grad is not None}


def _worst_gap(num_kv_shared_layers: int, use_reentrant: bool) -> float:
    plain, checkpointed = _gradients(num_kv_shared_layers, None), _gradients(num_kv_shared_layers, use_reentrant)
    assert plain.keys() == checkpointed.keys()
    return max((checkpointed[name] - grad).abs().max().item() for name, grad in plain.items())


@pytest.mark.parametrize(
    ("num_kv_shared_layers", "use_reentrant"),
    [
        pytest.param(0, True, id="no_sharing-reentrant"),
        pytest.param(2, False, id="sharing-non_reentrant"),
        pytest.param(
            2,
            True,
            id="sharing-reentrant",
            marks=pytest.mark.xfail(
                strict=True,
                reason="a reentrant checkpoint drops the gradient through the keys and values a KV-shared layer reads",
            ),
        ),
    ],
)
def test_checkpointing_leaves_the_gradients_as_the_plain_step(num_kv_shared_layers, use_reentrant):
    assert _worst_gap(num_kv_shared_layers, use_reentrant) <= 1e-6


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
