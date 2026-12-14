#!/usr/bin/env python
"""A forward given ``logits_to_keep`` as positions returns, for every family whose forward takes it, the full
forward's logits at those positions and the same gradients: the preference trainers' answer-only logits rest on it."""

import pytest
import torch

from halo.models.introspection.config_access import text_config
from halo.trainers.preference.pair_rows import takes_logits_to_keep
from tests.common.tiny_models import TINY_FAMILY_ROSTER, tiny_family_model

ROW = 16
# Scattered answer positions, the row's last among them, as a flattened batch keeps them.
KEPT = torch.tensor([2, 3, 4, 9, 10, 11, 15])
# Remote code whose forward takes no ``logits_to_keep``; the trainers score every position there.
KEEPS_EVERY_POSITION = frozenset({"bailing_moe"})


def _grads(model) -> dict[str, torch.Tensor]:
    return {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("family", sorted(TINY_FAMILY_ROSTER))
def test_kept_positions_give_the_full_forwards_logits_and_gradients(family):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_FAMILY_ROSTER[family]).eval()
    assert takes_logits_to_keep(model) is (family not in KEEPS_EVERY_POSITION)
    if family in KEEPS_EVERY_POSITION:
        pytest.skip(f"{type(model).__name__}.forward takes no logits_to_keep, so the trainers keep every position")
    vocab = text_config(model.config).vocab_size
    input_ids = torch.randint(0, vocab, (1, ROW), generator=torch.Generator().manual_seed(1))
    targets = torch.randint(0, vocab, (len(KEPT),), generator=torch.Generator().manual_seed(2))

    full = model(input_ids=input_ids, use_cache=False).logits[0, KEPT]
    torch.nn.functional.cross_entropy(full.float(), targets).backward()
    full_grads = _grads(model)
    model.zero_grad(set_to_none=True)
    kept = model(input_ids=input_ids, use_cache=False, logits_to_keep=KEPT).logits[0]
    torch.nn.functional.cross_entropy(kept.float(), targets).backward()
    kept_grads = _grads(model)

    assert kept.shape == full.shape
    # The output layer multiplies fewer rows, which may block its fp32 matmul differently.
    torch.testing.assert_close(kept, full, rtol=1e-5, atol=1e-6)
    assert not torch.allclose(kept[:-1], full[1:]), "neighbouring positions agree: the comparison is blind"
    assert kept_grads.keys() == full_grads.keys()
    for name, grad in kept_grads.items():
        scale = full_grads[name].abs().max().item()
        assert (grad - full_grads[name]).abs().max().item() <= 1e-5 * scale + 1e-12, name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
