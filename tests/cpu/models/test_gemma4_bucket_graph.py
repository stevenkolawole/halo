#!/usr/bin/env python
"""The token bucket (``layer_graph_token_buckets``): a flattened pair row padded to it by one document gives its real tokens the
loss and gradients of the unpadded row in float32, the pad enters the tree plan as its own sequence, and Gemma 4's
regions then run at one shape every step. The graph itself needs CUDA (tests/gpu/gemma_bucket_graph_check.py); here
the capture is replaced by the callable it would capture, so everything around it runs."""

import pytest
import torch
from transformers.models.gemma4 import modeling_gemma4
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

from halo.data.collators.smpo import share_pair_prompts
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models import compiled_layers
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.capabilities import resolve_layer_graph_buckets
from halo.models.compiled_layers import LayerGraphRun
from halo.models.families import gemma4
from halo.models.segment_markers import SegmentMarkers
from halo.trainers.preference.pair_rows import flatten_pairs
from tests.common.models import TINY_GEMMA4_MOE_CONFIG

BUCKET = 64


def _config():
    # Four layers: the last of each type stores its keys for an assistant model and stays outside the regions.
    layer_types = ["sliding_attention", "full_attention"] * 2
    config = Gemma4TextConfig(**{**TINY_GEMMA4_MOE_CONFIG, "num_hidden_layers": 4, "layer_types": layer_types})
    config._attn_implementation = "eager"
    return config


def _buckets(monkeypatch, *buckets: int) -> None:
    monkeypatch.setattr(compiled_layers, "_layer_graph_run", LayerGraphRun(buckets=buckets))


def _perturbed(model):
    torch.manual_seed(3)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return model.float().train()


def _pairs(lengths: list[int], width: int = 24):
    """Rows flushed left, ``lengths`` real tokens each, labels on every real token."""
    generator = torch.Generator().manual_seed(sum(lengths))
    ids = torch.randint(1, 128, (len(lengths), width), generator=generator)
    mask = torch.zeros(len(lengths), width, dtype=torch.long)
    for row, n in enumerate(lengths):
        mask[row, :n] = 1
    return ids, mask, ids.masked_fill(mask == 0, LABEL_IGNORE_INDEX)


def _flat(pad_to, lengths=(17, 11, 20, 9)):
    ids, mask, labels = _pairs(list(lengths))
    return flatten_pairs(
        ids, mask, labels, None, config=_config(), markers=SegmentMarkers(), scored_only=True, pad_to=pad_to
    )


def _loss_and_grads(model, row):
    model.zero_grad(set_to_none=True)
    logits = model(**row.forward_kwargs).logits[0].float()
    logps = torch.log_softmax(logits, -1).gather(-1, row.targets.unsqueeze(-1)).squeeze(-1)
    loss = -logps.mean()
    loss.backward()
    return loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def test_pad_document_leaves_the_real_tokens_loss_and_gradients_unchanged():
    torch.manual_seed(0)
    model = _perturbed(modeling_gemma4.Gemma4ForCausalLM(_config()))
    plain, padded = _flat(None), _flat(BUCKET)
    assert padded.forward_kwargs["input_ids"].shape == (1, BUCKET)
    assert padded.forward_kwargs["position_ids"][0, -(BUCKET - 57) :].tolist() == list(range(BUCKET - 57))
    assert torch.equal(padded.targets, plain.targets)
    plain_loss, plain_grads = _loss_and_grads(model, plain)
    padded_loss, padded_grads = _loss_and_grads(model, padded)
    torch.testing.assert_close(padded_loss, plain_loss, rtol=0, atol=1e-6)
    assert padded_grads.keys() == plain_grads.keys()
    for name, grad in plain_grads.items():
        # Relative to the tensor's largest entry: the pad's tokens reorder the embedding's scatter-add over its rows.
        assert (padded_grads[name] - grad).abs().max() <= 1e-6 * grad.abs().max(), name


def test_pad_document_enters_the_tree_plan_as_its_own_sequence():
    lengths = [[3, 7, 6], [2, 5, 9]]
    tokens, plan = share_pair_prompts(lengths, 10, sliding_window=4)
    padded_tokens, padded_plan = share_pair_prompts(lengths, 10, sliding_window=4, pad=5)
    assert torch.equal(padded_tokens, tokens)
    real = int(plan["cu_seqlens_q"][-1])
    assert padded_plan["cu_seqlens_q"].tolist() == [*plan["cu_seqlens_q"].tolist(), real + 5]
    assert padded_plan["leaf_count"].tolist() == [*plan["leaf_count"].tolist(), 1, 1, 1, 1, 1]


def test_tree_row_is_padded_to_the_bucket():
    lengths = [[3, 7, 6], [2, 5, 9]]
    ids, mask, labels = _pairs([7, 5, 6, 9], width=10)
    options = {"config": _config(), "markers": SegmentMarkers(), "scored_only": True}
    plain = flatten_pairs(ids, mask, labels, lengths, **options)
    padded = flatten_pairs(ids, mask, labels, lengths, pad_to=32, **options)
    real = plain.forward_kwargs["input_ids"].numel()
    assert padded.forward_kwargs["input_ids"].shape == (1, 32)
    assert padded.forward_kwargs["position_ids"][0, real:].tolist() == list(range(32 - real))
    assert int(padded.forward_kwargs[TREE_ATTENTION_KEY]["cu_seqlens_q"][-1]) == 32
    assert int(padded.prompt_weights.numel()) == 32
    assert torch.equal(padded.forward_kwargs["logits_to_keep"], plain.forward_kwargs["logits_to_keep"])
    assert torch.equal(padded.targets, plain.targets) and torch.equal(padded.sequence, plain.sequence)


def test_row_longer_than_every_bucket_stays_unpadded():
    plain = _flat(None)
    assert torch.equal(_flat(40).forward_kwargs["input_ids"], plain.forward_kwargs["input_ids"])


def test_ladder_pads_to_the_smallest_bucket_that_holds_the_row():
    assert _flat((40, BUCKET, BUCKET + 32)).forward_kwargs["input_ids"].shape == (1, BUCKET)


def test_requested_buckets_are_sorted_once_each_and_positive():
    assert resolve_layer_graph_buckets(_config(), [3072, 2560, 3072]) == (2560, 3072)
    with pytest.raises(ValueError, match="layer_graph_token_buckets"):
        resolve_layer_graph_buckets(_config(), [0])


def test_layer_graphs_are_off_unless_set():
    assert resolve_layer_graph_buckets(_config(), None) == ()
    assert resolve_layer_graph_buckets(_config(), []) == ()


def test_a_family_without_layer_graphs_refuses_buckets():
    config = type("Config", (), {"model_type": "qwen3_moe"})()
    with pytest.raises(ValueError, match="layer_graph_token_buckets"):
        resolve_layer_graph_buckets(config, [4096])


def test_pad_without_scored_only_is_refused():
    ids, mask, labels = _pairs([5, 6])
    with pytest.raises(ValueError, match="scored_only"):
        flatten_pairs(
            ids, mask, labels, None, config=_config(), markers=SegmentMarkers(), scored_only=False, pad_to=32
        )


def _layer_step(model, segments: list[int]):
    """One training step of the text model on one row of ``segments`` documents padded to the bucket."""
    generator = torch.Generator().manual_seed(sum(segments) + len(segments))
    positions = [torch.arange(n) for n in segments]
    pad = BUCKET - sum(segments)
    position_ids = torch.cat([*positions, torch.arange(pad)]).unsqueeze(0)
    ids = torch.randint(0, 128, (1, BUCKET), generator=generator)
    model.zero_grad(set_to_none=True)
    out = model(input_ids=ids, position_ids=position_ids, use_cache=False).last_hidden_state
    out[:, : sum(segments)].pow(2).mean().backward()
    return out.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def test_bucket_unset_captures_nothing(monkeypatch):
    gemma4.apply_gemma4_compiled_glue()
    _buckets(monkeypatch)
    monkeypatch.setattr(gemma4, "_graph_region", lambda *_: pytest.fail("captured with the bucket unset"))
    model = _perturbed(modeling_gemma4.Gemma4TextModel(_config()))
    assert not gemma4._region_a_applies(model.layers[0], None)
    _layer_step(model, [30, 20])
    assert model.layers[0] not in gemma4._graphs


def test_regions_replay_one_shape_every_step_at_the_bucket(monkeypatch):
    gemma4.apply_gemma4_compiled_glue()
    model = _perturbed(modeling_gemma4.Gemma4TextModel(_config()))
    rows = ([30, 20], [5, 40, 12], [63])
    _buckets(monkeypatch)
    plain = [_layer_step(model, segments) for segments in rows]

    captured: list[tuple] = []

    def stand_in(run, samples, pool):
        shapes = tuple(tuple(t.shape) for t in samples)
        # Captured during checkpointing's no-grad pass, the graph must still take the hidden states' gradient.
        assert samples[0].requires_grad, "a region captured without its input's gradient"
        captured.append(shapes)

        def replay(*args):
            assert tuple(tuple(t.shape) for t in args) == shapes, "a replay of another shape"
            return run(*args)

        return replay

    monkeypatch.setattr(gemma4, "_graph_region", stand_in)
    monkeypatch.setattr(gemma4, "_new_pool", object)
    _buckets(monkeypatch, BUCKET)
    gemma4.region_graph_stats.clear()
    graphed = [_layer_step(model, segments) for segments in rows]
    layers = sum(gemma4._region_a_applies(layer, None) for layer in model.layers)
    regions = len(gemma4._REGIONS) - 1  # without a fixed-shape plan the layers run eager, their regions graphed
    assert layers == 2
    assert len(captured) == layers * regions == gemma4.region_graph_stats["captures"]
    assert gemma4.region_graph_stats["replays"] == len(rows) * layers * regions
    assert not [key for key in gemma4.region_graph_stats if key.startswith("eager")], dict(gemma4.region_graph_stats)
    # The plain layer runs the output norm and residual compiled, the regions eagerly: float32 rounding apart.
    for (p_out, p_grads), (g_out, g_grads) in zip(plain, graphed, strict=True):
        torch.testing.assert_close(g_out, p_out, rtol=1e-5, atol=1e-5)
        assert g_grads.keys() == p_grads.keys()
        for name in p_grads:
            torch.testing.assert_close(g_grads[name], p_grads[name], rtol=1e-4, atol=1e-5, msg=name)


def test_a_call_off_the_bucket_runs_eagerly_and_is_counted(monkeypatch):
    gemma4.apply_gemma4_compiled_glue()
    monkeypatch.setattr(gemma4, "_graph_region", lambda *_: pytest.fail("captured off the bucket"))
    _buckets(monkeypatch, BUCKET + 1)
    gemma4.region_graph_stats.clear()
    _layer_step(_perturbed(modeling_gemma4.Gemma4TextModel(_config())), [30, 20])
    assert gemma4.region_graph_stats[f"eager: {BUCKET} tokens, buckets {(BUCKET + 1,)}"] > 0


def test_region_reads_its_weights_from_the_graph_inputs(monkeypatch):
    """A graph replays the addresses it captured, so a region must read every weight from the inputs the replay
    refreshes, not from the module, whose weights FSDP gathers elsewhere each step."""
    monkeypatch.setattr(gemma4, "_graph_region", lambda run, samples, pool: run)
    monkeypatch.setattr(gemma4, "_new_pool", object)
    layer = _perturbed(modeling_gemma4.Gemma4TextModel(_config())).layers[0]
    hidden = torch.randn(1, BUCKET, layer.hidden_size)
    region, run, static_weights = gemma4._capture(layer, "dense", (hidden,))
    weights = list(region.owners.parameters())
    assert len(static_weights) == len(weights) > 0
    assert torch.equal(run(hidden, *weights), gemma4._dense_traced(layer.pre_feedforward_layernorm, layer.mlp, hidden))
    assert not torch.equal(run(hidden, *[w * 2 for w in weights]), run(hidden, *weights))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
