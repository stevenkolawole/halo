#!/usr/bin/env python
"""On one device the clip hands torch's coefficient to AdamWBF16 instead of scaling every gradient, and training
matches accelerate's clip-then-step bit for bit: weights, moments and reported norms."""

import copy

import pytest
import torch
from datasets import Dataset
from transformers import TrainerCallback

from halo.configs.preference import SMPOConfig
from halo.distributed.parallelism_config import ParallelismConfig
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.preference.smpo import SMPOTrainer
from tests.common.tiny_models import TINY_DENSE_FAMILY, tiny_family_model, word_level_tokenizer

VOCAB = 64
STEPS = 3
# Far under the tiny model's gradient norm, so every step clips.
MAX_GRAD_NORM = 1e-3


def _pairs() -> list[dict[str, str]]:
    generator = torch.Generator().manual_seed(0)

    def words(count: int) -> str:
        return " ".join(f"w{i}" for i in torch.randint(3, VOCAB, (count,), generator=generator).tolist())

    return [{"prompt": words(6) + " ", "chosen": words(5), "rejected": words(4)} for _ in range(2 * STEPS)]


def _stepped(optimizer) -> torch.optim.Optimizer:
    return getattr(optimizer, "optimizer", optimizer)  # accelerate's AcceleratedOptimizer, where it wraps


class _ClipRecorder(TrainerCallback):
    """What the optimizer holds once the clip ran, just before its step."""

    def __init__(self):
        self.pending_scales: list[torch.Tensor | None] = []

    def on_pre_optimizer_step(self, args, state, control, optimizer=None, **kwargs):
        scale = _stepped(optimizer)._grad_scale
        self.pending_scales.append(None if scale is None else scale.clone())


def _train(model, tmp_path, monkeypatch, *, defer: bool):
    tokenizer = word_level_tokenizer([f"w{i}" for i in range(3, VOCAB)])
    recorder = _ClipRecorder()
    trainer = SMPOTrainer(
        model=copy.deepcopy(model),
        args=SMPOConfig(
            output_dir=str(tmp_path / ("deferred" if defer else "in_place")),
            per_device_train_batch_size=2,
            max_steps=STEPS,
            learning_rate=1e-2,
            max_grad_norm=MAX_GRAD_NORM,
            max_length=24,
            max_prompt_length=12,
            loss_type="smooth_lower_bound",
            bf16=True,
            use_cpu=True,
            use_liger_kernel=False,
            train_sampling_strategy="sequential",
            logging_steps=1,
            save_strategy="no",
            report_to="none",
        ),
        processing_class=tokenizer,
        train_dataset=Dataset.from_list(_pairs()),
        callbacks=[recorder],
        parallelism_config=ParallelismConfig(),
        is_vlm=False,
    )
    if not defer:
        # accelerate's own clip, as the trainer ran it before the hand-off.
        vars(trainer.accelerator).pop("clip_grad_norm_", None)
    multiplies = []
    foreach_mul_ = torch._foreach_mul_

    def counted(tensors, *args, **kwargs):
        multiplies.append(len(tensors))
        return foreach_mul_(tensors, *args, **kwargs)

    monkeypatch.setattr(torch, "_foreach_mul_", counted)
    trainer.train()
    monkeypatch.undo()
    norms = [entry["grad_norm"] for entry in trainer.state.log_history if "grad_norm" in entry]
    return trainer, norms, recorder.pending_scales, multiplies


def test_the_deferred_clip_trains_as_clip_then_step(tmp_path, monkeypatch):
    torch.manual_seed(0)
    tokenizer = word_level_tokenizer([f"w{i}" for i in range(3, VOCAB)])
    model = tiny_family_model(TINY_DENSE_FAMILY, tokenizer).to(torch.bfloat16)
    model.config._attn_implementation = "sdpa"

    deferred, deferred_norms, scales, deferred_muls = _train(model, tmp_path, monkeypatch, defer=True)
    in_place, in_place_norms, unscaled, in_place_muls = _train(model, tmp_path, monkeypatch, defer=False)

    assert isinstance(_stepped(deferred.optimizer), AdamWBF16), "the row's optimizer is AdamWBF16"
    assert len(deferred_norms) == STEPS and all(norm > MAX_GRAD_NORM for norm in in_place_norms), (
        "every step must clip, or the hand-off goes untested"
    )
    assert all(scale is not None and scale < 1 for scale in scales), "a step ran without the deferred coefficient"
    assert unscaled == [None] * STEPS, "the reference arm deferred too"
    assert deferred_muls == [], "the deferred clip still scaled the gradients in place"
    assert len(in_place_muls) == STEPS, "accelerate's clip scales the gradients once per step"
    assert deferred_norms == in_place_norms

    for (name, got), want in zip(deferred.model.named_parameters(), in_place.model.parameters(), strict=True):
        assert torch.equal(got, want), f"{name} differs from clip-then-step"
        got_state = _stepped(deferred.optimizer).state[got]
        want_state = _stepped(in_place.optimizer).state[want]
        assert got_state["step"] == want_state["step"] == STEPS
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(got_state[key], want_state[key]), f"{name} {key} differs from clip-then-step"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
