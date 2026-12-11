#!/usr/bin/env python
"""KTO's reference rows padded to a bucket train the unpadded step bit for bit, and every row of a bucket takes the same
shapes, so one CUDA graph serves it. The capture itself needs a GPU (runs/dense_models/kto_graphs)."""

import math
import random

import pytest
import torch

from halo.models.segment_markers import GATED_DELTA_CHUNK_SIZE, SegmentMarkers, segment_marker_kwargs
from halo.trainers.preference import flat_kto
from halo.trainers.preference.reference_graphs import (
    REFERENCE_GRAPHS_ENV,
    call_signature,
    pad_flat_row,
    resolve_row_bucket,
    resolve_tail_reserve,
    tail_lengths,
)
from tests.cpu.trainers.test_kto_row_layouts import FA2, _batch, _install_segment_kernels, _step, _trainer

MARKERS = SegmentMarkers(seq_idx=True, cu_seq_lens=True, chunk_indices=True)


@pytest.fixture(autouse=True)
def segment_kernels(monkeypatch) -> None:
    _install_segment_kernels(monkeypatch)


def _row(lengths: list[int]) -> tuple[dict, torch.Tensor]:
    position_ids = torch.cat([torch.arange(length) for length in lengths]).unsqueeze(0)
    markers = segment_marker_kwargs(position_ids, MARKERS)
    tokens = torch.randint(1, 100, (1, sum(lengths)))
    row = markers | {"input_ids": tokens, "position_ids": position_ids, "logits_to_keep": torch.arange(3)}
    return row, markers["cu_seq_lens_q"]


@pytest.mark.parametrize("granularity", [GATED_DELTA_CHUNK_SIZE, 512])
def test_a_tail_brings_any_row_to_its_buckets_shape(granularity):
    draw = random.Random(5)
    for _ in range(3000):
        documents = draw.randint(1, 9)
        lengths = [draw.choice([1, 63, 64, 65, 128, draw.randint(1, 3000)]) for _ in range(documents)]
        bucket = resolve_row_bucket(sum(lengths), documents, granularity)
        tail = tail_lengths(lengths, bucket)
        assert min(tail) >= 1 and sum(lengths) + sum(tail) == bucket.tokens and bucket.tokens % granularity == 0
        assert documents + len(tail) == bucket.documents == 2 * documents + 1
        chunks = sum(math.ceil(length / GATED_DELTA_CHUNK_SIZE) for length in [*lengths, *tail])
        assert chunks == bucket.chunks == bucket.tokens // GATED_DELTA_CHUNK_SIZE + documents
        assert bucket.tokens - sum(lengths) < resolve_tail_reserve(documents) + granularity


def test_rows_of_one_bucket_share_a_signature_and_keep_their_tokens():
    rows = [_row([700, 9, 130]), _row([1, 1, 900])]
    bucket = resolve_row_bucket(839, 3, 512)
    assert resolve_row_bucket(902, 3, 512) == bucket
    padded = [pad_flat_row(row, cu_seq_lens, bucket) for row, cu_seq_lens in rows]
    assert call_signature((), padded[0]) == call_signature((), padded[1]) is not None
    assert padded[0]["cu_seq_lens_q"] is padded[0]["cu_seq_lens_k"]
    for (row, cu_seq_lens), out in zip(rows, padded, strict=True):
        real = row["input_ids"].size(1)
        assert out["input_ids"].shape == (1, bucket.tokens) and out["max_length_q"] == bucket.tokens
        for name in ("input_ids", "position_ids", "seq_idx"):
            assert torch.equal(out[name][:, :real], row[name])
        assert torch.equal(out["cu_seq_lens_q"][: len(cu_seq_lens)], cu_seq_lens)
        assert torch.equal(out["logits_to_keep"], row["logits_to_keep"])
        assert all(out[name].dtype == row[name].dtype for name in row if isinstance(row[name], torch.Tensor))
        assert len(out["chunk_indices"]) == bucket.chunks
        # Each tail document restarts its positions and takes a document index of its own.
        tail = out["position_ids"][0, real:]
        assert int((tail == 0).sum()) == bucket.documents - 3 and torch.equal(
            out["seq_idx"][0, real:].unique().sort()[0], torch.arange(3, 7, dtype=torch.int32)
        )


@pytest.mark.parametrize(
    ("family", "attn", "loss_type"),
    [("qwen3_5", "sdpa", "kto"), ("qwen3_5_composite", "sdpa", "kto"), ("qwen3_5", FA2, "apo_zero_unpaired")],
)
def test_a_padded_reference_trains_the_unpadded_step_bitwise(tmp_path, monkeypatch, family, attn, loss_type):
    monkeypatch.setenv(REFERENCE_GRAPHS_ENV, "padded")
    trainer = _trainer(tmp_path, family, attn, loss_type=loss_type)
    assert trainer._reference_graph_mode == "padded"
    seen = []
    trainer.ref_model.get_decoder().embed_tokens.register_forward_pre_hook(
        lambda _, args: seen.append(args[0].shape[1])
    )
    for rows in (range(4), range(4, 8)):
        batch, seen[:] = _batch(trainer, rows), []
        padded = _step(trainer, batch)
        widths, seen[:] = list(seen), []
        trainer._reference_graph_mode = "off"
        plain = _step(trainer, batch)
        trainer._reference_graph_mode = "padded"
        # Both reference passes ran on a bucket, longer than their real tokens.
        tokens = [
            int(batch[f"{prefix}attention_mask"].sum()) for prefix in ("KL_", "") if f"{prefix}input_ids" in batch
        ]
        assert widths == [resolve_row_bucket(count, 4, 512).tokens for count in tokens] and seen == tokens
        (values, grads), (expected_values, expected_grads) = padded, plain
        assert values.keys() == expected_values.keys()
        for name, value in expected_values.items():
            assert torch.equal(torch.as_tensor(values[name]), torch.as_tensor(value)), name
        assert grads.keys() == expected_grads.keys() and grads
        for name, grad in expected_grads.items():
            assert torch.equal(grads[name], grad), name


@pytest.mark.parametrize(("mode", "args"), [("captured", {}), ("padded", {"precompute_ref_log_probs": True})])
def test_reference_graphs_refuse_a_run_they_cannot_serve(tmp_path, monkeypatch, mode, args):
    monkeypatch.setenv(REFERENCE_GRAPHS_ENV, mode)
    with pytest.raises(ValueError, match=REFERENCE_GRAPHS_ENV):
        _trainer(tmp_path, **args)


def test_an_unknown_mode_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv(REFERENCE_GRAPHS_ENV, "on")
    with pytest.raises(ValueError, match="none of"):
        _trainer(tmp_path)


class _SignatureRecorder:
    """Stands in for ``CapturedForwards`` on CPU: counts the calls whose signature the warm-up recorded."""

    def __init__(self, forward):
        self._forward, self.signatures, self.capturing, self.hits, self.misses = forward, set(), False, 0, 0

    def __call__(self, *args, **kwargs):
        key = call_signature(args, kwargs)
        if self.capturing:
            self.signatures.add(key)
        elif key in self.signatures:
            self.hits += 1
        else:
            self.misses += 1
        return self._forward(*args, **kwargs)

    @property
    def graph_count(self) -> int:
        return len(self.signatures)


@pytest.mark.parametrize("family", ["qwen3_5", "qwen3_5_composite"])
def test_a_steps_reference_passes_select_warmed_signatures(tmp_path, monkeypatch, family):
    monkeypatch.setenv(REFERENCE_GRAPHS_ENV, "padded")
    monkeypatch.setattr(flat_kto, "CapturedForwards", _SignatureRecorder)
    trainer = _trainer(tmp_path, family)
    trainer._reference_graph_mode = "captured"
    _step(trainer, _batch(trainer, [0, 1]))
    recorder = trainer._reference_forwards
    assert recorder.graph_count > 0 and (recorder.hits, recorder.misses) == (2, 0)


@pytest.mark.parametrize(("given", "mode"), [(None, "off"), ("0", "off"), ("padded", "padded")])
def test_an_unset_mode_captures_only_where_it_can(tmp_path, monkeypatch, given, mode):
    if given is None:
        monkeypatch.delenv(REFERENCE_GRAPHS_ENV, raising=False)
    else:
        monkeypatch.setenv(REFERENCE_GRAPHS_ENV, given)
    assert _trainer(tmp_path)._reference_graph_mode == mode


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
