#!/usr/bin/env python
"""kept_layers_per_step on offline GRPO's packed and moved rows: every rank keeps the count the poorest one affords, and
the run trains and logs bit for bit as with every layer checkpointed, on CPU reference flash kernels and gloo ranks."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from halo.models.gradient_checkpointing_plan import plan_layers
from halo.models.kept_layers import DeviceMemory, KeptLayers
from halo.trainers.grpo.offline import trainer as offline_trainer
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.gloo import run_gloo_ranks
from tests.cpu.grpo.test_offline_grpo_moved_rows import _AverageGradients, _trainer

RICH = 10**15


def _memory(usable: int) -> DeviceMemory:
    """A CPU allocates nothing the reader sees, so only ``usable`` decides: 0 keeps no layer, RICH keeps them all."""
    return DeviceMemory(lambda: 0, lambda: 0, lambda: None, lambda: usable, lambda: 1)


def _kept_rank(rank: int, path: str, budgets: tuple[int, ...]) -> None:
    patch = pytest.MonkeyPatch()
    patch.setattr(OfflineGRPOTrainer, "_apply_dp_fsdp2", lambda *args, **kwargs: None)
    counts = []
    keeping = KeptLayers.keeping

    def recorded(self, kept, sizes):
        counts.append(kept)
        return keeping(self, kept, sizes)

    patch.setattr(KeptLayers, "keeping", recorded)
    runs = []
    for kept in (True, False):
        trainer = _trainer(f"{path}/{kept}", gradient_checkpointing=True, kept_layers_per_step=kept)
        trainer._kept_layers_memory = _memory(budgets[rank])
        trainer.add_callback(recorder := _AverageGradients())
        trainer.train()
        runs.append((recorder.steps, trainer.state.log_history))
    layers = len(trainer.accelerator.unwrap_model(trainer.model).model.layers)
    assert len(counts) == 4, "two micro-batches in each of two steps, none in evaluation or the plain run"
    seen = [None] * dist.get_world_size()
    dist.all_gather_object(seen, counts)
    assert all(found == seen[0] for found in seen), f"the ranks kept different counts: {seen}"
    assert counts[0] == 1, "the first step keeps one layer of each kind and measures it"
    assert counts[1:] == [layers if min(budgets) == RICH else 0] * 3, counts
    (kept_steps, kept_logs), (plain_steps, plain_logs) = runs
    assert len(kept_steps) == len(plain_steps) == 2
    for kept, plain in zip(kept_steps, plain_steps, strict=True):
        assert kept.keys() == plain.keys() and any(grad.abs().max() > 1e-5 for grad in plain.values())
        assert all(torch.equal(kept[name], grad) for name, grad in plain.items())
    for kept, plain in zip(kept_logs, plain_logs, strict=True):
        assert kept.keys() == plain.keys()
        for name in kept:
            if name in ("loss", "eval_loss") or "/" in name:
                assert kept[name] == plain[name], name


@pytest.mark.parametrize("budgets", [(0, RICH), (RICH, RICH)], ids=["one_rank_poor", "both_rich"])
def test_kept_layers_train_as_full_checkpointing_with_one_count_for_all_ranks(tmp_path, budgets):
    run_gloo_ranks(_kept_rank, 2, str(tmp_path), budgets)


def _saved_matmuls_rank(rank: int, path: str) -> None:
    patch = pytest.MonkeyPatch()
    patch.setattr(OfflineGRPOTrainer, "_apply_dp_fsdp2", lambda *args, **kwargs: None)
    runs = []
    for saves in (True, False):
        trainer = _trainer(f"{path}/{saves}", gradient_checkpointing=True, checkpoint_saves_matmuls=saves)
        trainer.add_callback(recorder := _AverageGradients())
        trainer.train()
        runs.append((recorder.steps, trainer.state.log_history))
        layers = plan_layers(trainer.accelerator.unwrap_model(trainer.model))
        assert layers and all(
            getattr(layer._gradient_checkpointing_func, "_saves_matmuls", False) == saves for layer in layers
        )
    (saved_steps, saved_logs), (plain_steps, plain_logs) = runs
    assert len(saved_steps) == len(plain_steps) == 2
    for saved, plain in zip(saved_steps, plain_steps, strict=True):
        assert saved.keys() == plain.keys() and any(grad.abs().max() > 1e-5 for grad in plain.values())
        assert all(torch.equal(saved[name], grad) for name, grad in plain.items())
    for saved, plain in zip(saved_logs, plain_logs, strict=True):
        assert saved.keys() == plain.keys()
        for name in saved:
            if name in ("loss", "eval_loss") or "/" in name:
                assert saved[name] == plain[name], name


def test_saved_matmuls_train_as_full_checkpointing(tmp_path):
    run_gloo_ranks(_saved_matmuls_rank, 2, str(tmp_path))


def test_saved_matmuls_and_kept_layers_exclude_each_other(tmp_path):
    with pytest.raises(ValueError, match="choose one"):
        _trainer(str(tmp_path), gradient_checkpointing=True, kept_layers_per_step=True, checkpoint_saves_matmuls=True)


def test_kept_layers_need_checkpointing(tmp_path):
    with pytest.raises(ValueError, match="kept_layers_per_step"):
        _trainer(str(tmp_path), gradient_checkpointing=False, kept_layers_per_step=True)


def _resolved(model_type, checkpointing=True, packs=True, saves=None, keeps=None):
    args = SimpleNamespace(
        gradient_checkpointing=checkpointing, checkpoint_saves_matmuls=saves, kept_layers_per_step=keeps
    )
    fake = SimpleNamespace(
        args=args, _packs_rows=packs, model=SimpleNamespace(config=SimpleNamespace(model_type=model_type))
    )
    return OfflineGRPOTrainer._resolve_kept_activations(fake)


@pytest.mark.parametrize(
    ("model_type", "checkpointing", "packs", "expected"),
    [
        ("muse_glimmer", True, True, (True, False)),
        ("qwen3", True, True, (False, True)),
        ("qwen3", False, True, (False, False)),
        ("muse_glimmer", True, False, (False, False)),
    ],
)
def test_unset_switches_follow_the_model_and_the_run(model_type, checkpointing, packs, expected):
    assert _resolved(model_type, checkpointing, packs) == expected


@pytest.mark.parametrize(("memory_gib", "expected"), [(141.0, (True, False)), (179.0, (False, True))])
def test_muse_glimmer_keeps_whole_layers_on_a_large_card(monkeypatch, memory_gib, expected):
    monkeypatch.setattr(offline_trainer, "_device_memory_gib", lambda: memory_gib)
    assert _resolved("muse_glimmer") == expected
    assert _resolved("qwen3") == (False, True)


def test_a_set_switch_is_taken_as_given():
    assert _resolved("muse_glimmer", keeps=True) == (False, True)
    assert _resolved("qwen3", saves=False, keeps=False) == (False, False)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
