#!/usr/bin/env python
"""The token bucket's pad document takes no expert (FlatRow.pad and unrouted_tokens): on Gemma 4
with EP layers, a row padded to the bucket and masked trains as the unpadded row in float32, with the experts handed the
same number of slots, and a pad left routed takes slots (the exchange cost bucket_graph2 measured)."""

import pytest
import torch
from transformers.models.gemma4 import modeling_gemma4

from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.models.moe.balancing import unrouted_tokens
from halo.models.moe.config_fields import resolve_expert_count
from tests.common.parallelism import single_process_ep_config
from tests.cpu.models.test_gemma4_bucket_graph import BUCKET, _config, _flat, _perturbed


def _model():
    torch.manual_seed(0)
    model = _perturbed(modeling_gemma4.Gemma4ForCausalLM(_config()))
    apply_ep_layers(model, single_process_ep_config(resolve_expert_count(model.config)))
    return model.float().train()


def _count_slots(monkeypatch, model) -> list[int]:
    slots = [0]
    for _, layer in named_ep_layers(model):
        original = layer._compute_experts

        def counted(tokens, experts, *args, _original=original, **kwargs):
            slots[0] += int((experts >= 0).sum())
            return _original(tokens, experts, *args, **kwargs)

        monkeypatch.setattr(layer, "_compute_experts", counted)
    return slots


def _step(model, row, mask):
    model.zero_grad(set_to_none=True)
    with unrouted_tokens(mask):
        logits = model(**row.forward_kwargs).logits[0].float()
    logps = torch.log_softmax(logits, -1).gather(-1, row.targets.unsqueeze(-1)).squeeze(-1)
    loss = -logps.mean()
    loss.backward()
    return loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def _pad_mask(row):
    tokens = row.forward_kwargs["input_ids"].numel()
    return torch.arange(tokens) >= tokens - row.pad


def test_masked_pad_trains_as_the_unpadded_row_and_takes_no_slots(monkeypatch):
    model = _model()
    slots = _count_slots(monkeypatch, model)
    plain, padded = _flat(None), _flat(BUCKET)
    assert padded.pad == BUCKET - 57 and plain.pad == 0
    loss, grads = _step(model, plain, None)
    plain_slots, slots[0] = slots[0], 0
    padded_loss, padded_grads = _step(model, padded, _pad_mask(padded))
    torch.testing.assert_close(padded_loss, loss, rtol=0, atol=1e-6)
    assert padded_grads.keys() == grads.keys()
    for name, grad in grads.items():
        assert (padded_grads[name] - grad).abs().max() <= 1e-6 * grad.abs().max().clamp_min(1e-30), name
    assert slots[0] == plain_slots, "pad tokens reached the experts"


def test_pad_left_routed_takes_slots(monkeypatch):
    model = _model()
    slots = _count_slots(monkeypatch, model)
    _step(model, _flat(None), None)
    plain_slots, slots[0] = slots[0], 0
    _step(model, _flat(BUCKET), None)
    assert slots[0] > plain_slots


def test_a_mask_of_another_length_is_refused():
    model = _model()
    padded = _flat(BUCKET)
    with pytest.raises(ValueError, match="does not describe this forward"):
        _step(model, padded, _pad_mask(padded)[:-1])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
