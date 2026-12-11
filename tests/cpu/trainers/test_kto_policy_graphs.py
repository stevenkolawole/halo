#!/usr/bin/env python
"""KTO's policy rows padded to a bucket, with gradients added into kept buffers, give the unpadded step's losses bit for bit
and its gradients to the last bits, and
a step's policy passes select the signatures the warm-up recorded. The capture itself needs a GPU
(runs/dense_models/kto_policy_graphs)."""

from types import SimpleNamespace

import pytest
import torch

from halo.trainers.preference import flat_kto, policy_graphs
from halo.trainers.preference.policy_graphs import POLICY_GRAPHS_ENV, CapturedTrainingForwards
from halo.trainers.preference.reference_graphs import REFERENCE_GRAPHS_ENV, resolve_row_bucket
from tests.cpu.trainers.test_kto_reference_graphs import _SignatureRecorder
from tests.cpu.trainers.test_kto_row_layouts import FA2, _batch, _install_segment_kernels, _step, _trainer


@pytest.fixture(autouse=True)
def segment_kernels(monkeypatch) -> None:
    _install_segment_kernels(monkeypatch)


@pytest.mark.parametrize(
    ("family", "attn", "loss_type"),
    [("qwen3_5", "sdpa", "kto"), ("qwen3_5_composite", "sdpa", "kto"), ("qwen3_5", FA2, "apo_zero_unpaired")],
)
def test_padded_policy_rows_train_the_unpadded_step(tmp_path, monkeypatch, family, attn, loss_type):
    monkeypatch.setenv(POLICY_GRAPHS_ENV, "padded")
    trainer = _trainer(tmp_path, family, attn, loss_type=loss_type)
    assert trainer._policy_graph_mode == "padded"
    seen = []
    trainer.model.get_decoder().embed_tokens.register_forward_pre_hook(lambda _, args: seen.append(args[0].shape[1]))
    for rows in (range(4), range(4, 8)):
        batch, seen[:] = _batch(trainer, rows), []
        padded = _step(trainer, batch)
        widths, seen[:] = list(seen), []
        buffers = trainer._gradient_buffers.buffers
        assert all(parameter.grad is buffer for parameter, buffer in zip(trainer._gradient_buffers.parameters, buffers, strict=True))
        trainer._policy_graph_mode = "off"
        plain = _step(trainer, batch)
        trainer._policy_graph_mode = "padded"
        tokens = [
            int(batch[f"{prefix}attention_mask"].sum()) for prefix in ("KL_", "") if f"{prefix}input_ids" in batch
        ]
        assert widths == [resolve_row_bucket(count, 4, 512).tokens for count in tokens] and seen == tokens
        (values, grads), (expected_values, expected_grads) = padded, plain
        assert values.keys() == expected_values.keys()
        for name, value in expected_values.items():
            assert torch.equal(torch.as_tensor(values[name]), torch.as_tensor(value)), name
        # Only the full-attention layers move: their projections by about 1e-16 of their largest value, their query and
        # key norms (sums that cancel) by about 1e-7, as the CPU stand-in for the varlen kernel runs the longer row in
        # another order. On a GPU the job checks the steps bit for bit.
        assert grads.keys() == expected_grads.keys() and grads
        moved = {name for name, grad in expected_grads.items() if not torch.equal(grads[name], grad)}
        assert all(".self_attn." in name for name in moved)
        for name in moved:
            torch.testing.assert_close(grads[name], expected_grads[name], rtol=1e-6, atol=1e-9)


def test_a_step_starting_with_foreign_gradients_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv(POLICY_GRAPHS_ENV, "padded")
    trainer = _trainer(tmp_path)
    batch = _batch(trainer, range(4))
    _step(trainer, batch)
    trainer.model.zero_grad(set_to_none=True)
    parameter = next(parameter for parameter in trainer.model.parameters() if parameter.requires_grad)
    parameter.grad = torch.zeros_like(parameter)
    with pytest.raises(RuntimeError, match="another origin"):
        trainer.compute_loss(trainer.model, batch)


@pytest.mark.parametrize(("mode", "match"), [("captured", "need a GPU"), ("on", "none of")])
def test_policy_graphs_refuse_a_run_they_cannot_serve(tmp_path, monkeypatch, mode, match):
    monkeypatch.setenv(POLICY_GRAPHS_ENV, mode)
    with pytest.raises(ValueError, match=match):
        _trainer(tmp_path)


@pytest.mark.parametrize(("given", "mode"), [(None, "off"), ("0", "off"), ("padded", "padded")])
def test_the_flag_is_off_unless_set(tmp_path, monkeypatch, given, mode):
    if given is None:
        monkeypatch.delenv(POLICY_GRAPHS_ENV, raising=False)
    else:
        monkeypatch.setenv(POLICY_GRAPHS_ENV, given)
    trainer = _trainer(tmp_path)
    assert trainer._policy_graph_mode == mode
    _step(trainer, _batch(trainer, range(4)))
    assert (trainer._gradient_buffers is None) == (mode == "off")


class _TrainedRecorder(CapturedTrainingForwards):
    """Stands in for the captured pairs on CPU: records the warm-up's trained signatures and counts a step's hits."""

    hits = misses = 0

    def _capture(self, key, kwargs):
        self._pairs[key] = SimpleNamespace(pending=False)
        return self._forward(**kwargs)

    def _replay(self, pair, kwargs):
        self.hits += 1
        return self._forward(**kwargs)

    def _eager(self, key, args, kwargs):
        self.misses += 1
        return self._forward(*args, **kwargs)


@pytest.mark.parametrize("family", ["qwen3_5", "qwen3_5_composite"])
def test_a_steps_policy_passes_select_warmed_signatures(tmp_path, monkeypatch, family):
    monkeypatch.setenv(POLICY_GRAPHS_ENV, "padded")
    monkeypatch.setenv(REFERENCE_GRAPHS_ENV, "0")
    monkeypatch.setattr(policy_graphs, "CapturedForwards", _SignatureRecorder)
    monkeypatch.setattr(policy_graphs, "CapturedTrainingForwards", _TrainedRecorder)
    trainer = _trainer(tmp_path, family)
    trainer._policy_graph_mode = "captured"
    for layer in flat_kto.plan_layers(trainer.model):
        layer.gradient_checkpointing = False
    trainer.kept_layers_per_step = False
    batch = _batch(trainer, [0, 1])
    _step(trainer, batch)
    recorder = trainer._policy_forwards
    # The KL rows' no-grad pass hits a warmed signature; the answers' trained pass is captured in the step itself.
    assert recorder.no_grad.graph_count > 0 and (recorder.no_grad.hits, recorder.no_grad.misses) == (1, 0)
    assert recorder.trained_graph_count == 1 and (recorder.hits, recorder.misses) == (0, 0)
    trainer.model.zero_grad(set_to_none=True)
    _step(trainer, batch)
    assert recorder.trained_graph_count == 1 and (recorder.hits, recorder.misses) == (1, 0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
