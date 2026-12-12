"""SMPO's policy graphs (HALO_SMPO_POLICY_GRAPHS) on CPU: rows padded to a bucket train the flattened step, the
captured path finds a warmed signature for every real row, and expert models are refused."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from halo.models import segment_markers
from halo.models.introspection.unwrapping import base_transformers_model
from halo.trainers.preference import policy_graphs
from halo.trainers.preference.prepared_rows import PreparedRowCollator
from tests.common.gated_delta_segments import install_segment_kernel_stand_in
from tests.common.tiny_models import TINY_DENSE_FAMILIES, TINY_MOE_FAMILIES, tiny_family_model
from tests.cpu.trainers.test_smpo_row_layouts import VOCAB, _assert_same_step, _step, _trainer


def test_rows_padded_to_a_graph_bucket_train_the_flattened_step(tmp_path, monkeypatch):
    """HALO_SMPO_POLICY_GRAPHS=padded: the row read off one host copy of the masks, padded with tail documents to its
    bucket and its gradients added into fixed buffers, trains what the plain flattened row trains, twice in a row."""
    install_segment_kernel_stand_in(monkeypatch)
    monkeypatch.setenv("HALO_KTO_REFERENCE_GRAPH_BUCKET", "64")
    torch.manual_seed(1234)
    model = tiny_family_model(TINY_DENSE_FAMILIES["qwen3_5"]).double()
    flat = _trainer(model, f"{tmp_path}/flat", "sdpa")
    monkeypatch.setenv("HALO_SMPO_POLICY_GRAPHS", "padded")
    padded = _trainer(model, f"{tmp_path}/padded", "sdpa")
    assert padded._policy_graph_mode == "padded" and flat._policy_graph_mode == "off"
    seen = []
    decoder = base_transformers_model(padded.model).get_decoder()
    decoder.register_forward_pre_hook(
        lambda _m, _a, kwargs: seen.append(kwargs["position_ids"].size(-1)), with_kwargs=True
    )
    for trainer in (flat, padded):
        trainer.model.train()
    for rows in (range(4), range(4, 8)):
        expected = _step(flat, rows)
        _assert_same_step(_step(padded, rows), expected)
        assert all(
            parameter.grad is buffer
            for parameter, buffer in zip(
                padded._gradient_buffers.parameters, padded._gradient_buffers.buffers, strict=False
            )
        )
        flat.model.zero_grad(set_to_none=True)
        padded.model.zero_grad(set_to_none=True)
    assert seen and all(tokens % 64 == 0 for tokens in seen)


def test_rows_built_by_the_collator_train_as_the_rows_built_on_the_step(tmp_path, monkeypatch):
    """HALO_SMPO_WORKER_ROWS: the padded row the collator builds trains what the step's own build trains (loss, logps
    and every gradient), and the step takes that row in place of building one."""
    install_segment_kernel_stand_in(monkeypatch)
    monkeypatch.setenv("HALO_KTO_REFERENCE_GRAPH_BUCKET", "64")
    monkeypatch.setenv("HALO_SMPO_POLICY_GRAPHS", "padded")
    torch.manual_seed(1234)
    model = tiny_family_model(TINY_DENSE_FAMILIES["qwen3_5"]).double()
    on_step = _trainer(model, f"{tmp_path}/on_step", "sdpa")
    monkeypatch.setenv("HALO_SMPO_WORKER_ROWS", "1")
    worker = _trainer(model, f"{tmp_path}/worker", "sdpa")
    assert isinstance(worker.data_collator, PreparedRowCollator)
    assert not isinstance(on_step.data_collator, PreparedRowCollator)
    for trainer in (on_step, worker):
        trainer.model.train()
    for rows in (range(4), range(4, 8)):
        _assert_same_step(_step(worker, rows), _step(on_step, rows))
        on_step.model.zero_grad(set_to_none=True)
        worker.model.zero_grad(set_to_none=True)
    assert worker._stepped_on_worker_row and not on_step._stepped_on_worker_row


def test_policy_graphs_refuse_a_model_that_routes_to_experts(tmp_path, monkeypatch):
    monkeypatch.setattr(segment_markers, "SEQ_IDX_CONV_BACKEND", ("stand-in", lambda: True))
    trainer = _trainer(
        tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"], overrides={"vocab_size": VOCAB}), tmp_path, "sdpa"
    )
    # Resolved on a built trainer: a refusal raised inside the trainer's construction left the switch set for later tests.
    monkeypatch.setenv("HALO_SMPO_POLICY_GRAPHS", "padded")
    with pytest.raises(ValueError, match="routes tokens to experts"):
        trainer._resolve_policy_graphs(trainer.args)


class _NoGradStandIn:
    """CapturedForwards without a CUDA stream: every no-grad call runs eagerly."""

    def __init__(self, forward):
        self._forward, self.capturing, self.graph_count = forward, False, 0

    def __call__(self, *args, **kwargs):
        return self._forward(*args, **kwargs)

    def clear(self):
        pass


class _TrainedRecorder(policy_graphs.CapturedTrainingForwards):
    """Stands in for the captured pairs on CPU: records the warm-up's trained signatures and counts a step's hits."""

    hits = misses = 0

    def _capture(self, key, kwargs):
        pair = self._pairs[key] = SimpleNamespace(pending=False)
        return pair

    def _replay(self, pair, kwargs):
        self.hits += 1
        return self._forward(**kwargs)

    def _eager(self, key, args, kwargs):
        self.misses += 1
        return self._forward(*args, **kwargs)


def test_captured_graphs_warm_every_bucket_at_the_second_step_and_replay_the_real_rows(tmp_path, monkeypatch):
    """HALO_SMPO_POLICY_GRAPHS=captured: the first step runs eagerly, the second captures a pair per bucket from
    synthetic rows, and every real row after that finds its bucket's signature."""
    install_segment_kernel_stand_in(monkeypatch)
    monkeypatch.setenv("HALO_KTO_REFERENCE_GRAPH_BUCKET", "64")
    monkeypatch.setenv("HALO_KTO_REFERENCE_GRAPH_TOKENS", "512")
    monkeypatch.setenv("HALO_SMPO_POLICY_GRAPHS", "captured")
    monkeypatch.setattr(policy_graphs, "CapturedForwards", _NoGradStandIn)
    monkeypatch.setattr(policy_graphs, "CapturedTrainingForwards", _TrainedRecorder)
    torch.manual_seed(1234)
    trainer = _trainer(tiny_family_model(TINY_DENSE_FAMILIES["qwen3_5"]).double(), tmp_path, "sdpa")
    trainer.model.train()
    _step(trainer, range(4))
    recorder = trainer._policy_forwards
    assert not recorder.ready and (recorder.hits, recorder.misses) == (0, 0)
    trainer.model.zero_grad(set_to_none=True)
    _step(trainer, range(4))
    warmed = recorder.trained_graph_count
    assert warmed > 1 and recorder.misses == 0 and recorder.hits == warmed + 1
    for rows in (range(4, 8), range(4)):
        trainer.model.zero_grad(set_to_none=True)
        _step(trainer, rows)
    assert recorder.misses == 0 and recorder.hits == warmed + 3 and recorder.trained_graph_count == warmed
    # A signature the warm-up missed is captured in the step that first needs it, not run eagerly.
    recorder._pairs.clear()
    trainer.model.zero_grad(set_to_none=True)
    _step(trainer, range(4))
    assert recorder.misses == 0 and recorder.trained_graph_count == 1


def test_a_replayed_step_skips_the_kept_layer_forecast(tmp_path, monkeypatch):
    """A replayed pair keeps the layers it was captured with, so the kept-layer context (its forecast reads the GPU's
    memory every step) is held only around a call that captures or runs eagerly."""
    install_segment_kernel_stand_in(monkeypatch)
    monkeypatch.setenv("HALO_KTO_REFERENCE_GRAPH_BUCKET", "64")
    monkeypatch.setenv("HALO_KTO_REFERENCE_GRAPH_TOKENS", "512")
    monkeypatch.setenv("HALO_SMPO_POLICY_GRAPHS", "captured")
    monkeypatch.setattr(policy_graphs, "CapturedForwards", _NoGradStandIn)
    monkeypatch.setattr(policy_graphs, "CapturedTrainingForwards", _TrainedRecorder)
    torch.manual_seed(1234)
    trainer = _trainer(tiny_family_model(TINY_DENSE_FAMILIES["qwen3_5"]).double(), tmp_path, "sdpa")
    calls = []
    monkeypatch.setattr(trainer, "_keeping_layers", lambda model, sizes: calls.append(sizes) or nullcontext())
    trainer.model.train()
    for _ in range(2):  # eager, then the warm-up of every bucket
        trainer.model.zero_grad(set_to_none=True)
        _step(trainer, range(4))
    warmed = trainer._policy_forwards.trained_graph_count
    assert len(calls) == 1 + warmed
    trainer.model.zero_grad(set_to_none=True)
    _step(trainer, range(4, 8))
    assert len(calls) == 1 + warmed and trainer._policy_forwards.unreplayed_context is nullcontext
    trainer._policy_forwards._pairs.clear()  # the next row's signature is captured in its step, under the context
    trainer.model.zero_grad(set_to_none=True)
    _step(trainer, range(4))
    assert len(calls) == 2 + warmed


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
