#!/usr/bin/env python
"""kept_layers_per_step on Mistral 4 under the row's reentrant checkpoints (bet 61): on two gloo ranks with packed,
moved and prompt-shared rows, a kept layer runs its MoE block once per step where a checkpointed one runs it twice, and
the loss and rank-averaged gradients equal those of every layer checkpointed, bit for bit, in float32. So do layers that
checkpoint only their attention (checkpoint_attention_only), whose MoE block also runs once."""

import pytest
import torch
import torch.distributed as dist
from transformers import modeling_flash_attention_utils as flash_utils

from halo.models.gradient_checkpointing_plan import plan_layers
from halo.models.kept_layers import DeviceMemory
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.gloo import run_gloo_ranks
from tests.common.packed_flash_varlen import install_reference_flash
from tests.cpu.grpo.test_offline_grpo_moved_row_forwards import FA2, _batch, _trainer

RICH = 10**15


def _memory(usable: int) -> DeviceMemory:
    """A CPU allocates nothing the reader sees, so only ``usable`` decides: RICH keeps every layer."""
    return DeviceMemory(lambda: 0, lambda: 0, lambda: None, lambda: usable, lambda: 1)


def _step(trainer, batch, moe_calls: list[int]) -> tuple[torch.Tensor, dict[str, torch.Tensor], int]:
    """Loss, rank-averaged gradients, and the MoE block calls of the forward and backward."""
    model = trainer.model.train()
    model.zero_grad(set_to_none=True)
    moe_calls.clear()
    loss = trainer.compute_loss(model, batch, num_items_in_batch=torch.tensor(12.0))
    loss.backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    for grad in grads.values():
        dist.all_reduce(grad)
        grad /= dist.get_world_size()
    return loss.detach(), grads, len(moe_calls)


def _kept_rank(rank: int, tmp_path: str) -> None:
    install_reference_flash(attn_implementation=FA2)
    flash_utils._pad_fn, flash_utils._unpad_fn = flash_utils._pad_input, flash_utils._unpad_input
    OfflineGRPOTrainer._apply_dp_fsdp2 = lambda *args, **kwargs: None
    trainer = _trainer(f"{tmp_path}/{rank}")
    assert trainer._packs_rows and trainer._moves_forwards and trainer._shares_prompts, "the premise: the row's layout"
    model = trainer.model
    # As the row pins: gradient_checkpointing with use_reentrant true.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    layers = plan_layers(trainer.accelerator.unwrap_model(model))
    assert len(layers) >= 2 and all(layer.gradient_checkpointing for layer in layers), "Mistral 4's layers switch"
    moe_calls: list[int] = []
    for layer in layers:
        layer.mlp.register_forward_hook(lambda *_: moe_calls.append(1))
    batch = _batch(rank, model.config.vocab_size)

    trainer._keeps_layers = False
    plain = _step(trainer, batch, moe_calls)
    assert plain[2] == 2 * len(layers), f"every checkpointed layer runs its MoE block twice: {plain[2]}"

    trainer._keeps_layers = True
    trainer._kept_layers_memory = _memory(RICH)
    first = _step(trainer, batch, moe_calls)
    assert trainer._kept_count == 1 and first[2] == 2 * len(layers) - 1, "the first step keeps one layer, measured"
    kept = _step(trainer, batch, moe_calls)
    assert trainer._kept_count == len(layers) and kept[2] == len(layers), f"no MoE re-run once all kept: {kept[2]}"
    assert all(layer.gradient_checkpointing for layer in layers), "the flags come back after each step"

    for loss, grads, _ in (first, kept):
        assert torch.equal(loss, plain[0])
        assert grads.keys() == plain[1].keys() and any(grad.abs().max() > 1e-4 for grad in grads.values())
        for name, grad in plain[1].items():
            assert torch.equal(grads[name], grad), name


def test_mistral4_kept_layers_skip_the_moe_rerun_and_train_as_checkpointed(tmp_path):
    run_gloo_ranks(_kept_rank, 2, str(tmp_path))


def _attention_only_rank(rank: int, tmp_path: str) -> None:
    install_reference_flash(attn_implementation=FA2)
    flash_utils._pad_fn, flash_utils._unpad_fn = flash_utils._pad_input, flash_utils._unpad_input
    OfflineGRPOTrainer._apply_dp_fsdp2 = lambda *args, **kwargs: None
    trainer = _trainer(f"{tmp_path}/{rank}")
    assert trainer._packs_rows and trainer._moves_forwards and trainer._shares_prompts, "the premise: the row's layout"
    model = trainer.model
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    layers = plan_layers(trainer.accelerator.unwrap_model(model))
    moe_calls: list[int] = []
    projections: list[int] = []  # an attention projection's calls, which the recompute repeats inside the checkpoint
    for layer in layers:
        layer.mlp.register_forward_hook(lambda *_: moe_calls.append(1))
        next(layer.self_attn.children()).register_forward_hook(lambda *_: projections.append(1))
    batch = _batch(rank, model.config.vocab_size)

    plain = _step(trainer, batch, moe_calls)
    assert plain[2] == 2 * len(layers)

    trainer.args.checkpoint_attention_only = True
    projections.clear()
    wrapped = _step(trainer, batch, moe_calls)
    assert wrapped[2] == len(layers), f"the MoE block runs once per step: {wrapped[2]}"
    assert len(projections) == 2 * len(layers), f"the attention is still recomputed: {len(projections)}"
    assert not any(layer.gradient_checkpointing for layer in layers), "no whole-layer checkpoint is left"
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    again = _step(trainer, batch, moe_calls)
    assert again[2] == len(layers), "enabling checkpointing again does not bring the whole-layer checkpoint back"

    for loss, grads, _ in (wrapped, again):
        assert torch.equal(loss, plain[0])
        assert grads.keys() == plain[1].keys() and any(grad.abs().max() > 1e-4 for grad in grads.values())
        for name, grad in plain[1].items():
            assert torch.equal(grads[name], grad), name


def test_mistral4_attention_only_checkpoints_run_the_moe_once_and_train_as_checkpointed(tmp_path):
    run_gloo_ranks(_attention_only_rank, 2, str(tmp_path))


def _kept_attention_rank(rank: int, tmp_path: str) -> None:
    install_reference_flash(attn_implementation=FA2)
    flash_utils._pad_fn, flash_utils._unpad_fn = flash_utils._pad_input, flash_utils._unpad_input
    OfflineGRPOTrainer._apply_dp_fsdp2 = lambda *args, **kwargs: None
    trainer = _trainer(f"{tmp_path}/{rank}")
    model = trainer.model
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    layers = plan_layers(trainer.accelerator.unwrap_model(model))
    moe_calls: list[int] = []
    projections: list[int] = []
    for layer in layers:
        layer.mlp.register_forward_hook(lambda *_: moe_calls.append(1))
        next(layer.self_attn.children()).register_forward_hook(lambda *_: projections.append(1))
    batch = _batch(rank, model.config.vocab_size)
    plain = _step(trainer, batch, moe_calls)

    trainer.args.checkpoint_attention_only = True
    trainer._keeps_layers = True
    trainer._kept_layers_memory = _memory(RICH)
    projections.clear()
    first = _step(trainer, batch, moe_calls)
    assert trainer._kept_count == 1 and first[2] == len(layers), (
        "the first step keeps one attention, the MoE runs once"
    )
    assert len(projections) == 2 * len(layers) - 1, f"one attention is not recomputed: {len(projections)}"
    projections.clear()
    kept = _step(trainer, batch, moe_calls)
    assert trainer._kept_count == len(layers) and len(projections) == len(layers), f"no recompute: {len(projections)}"
    assert not any(layer.self_attn.kept_unchecked for layer in layers), "the attention checkpoints come back each step"
    projections.clear()
    trainer._kept_layers_memory = _memory(0)
    trainer._kept_layers = None
    poor = _step(trainer, batch, moe_calls)
    assert len(projections) == 2 * len(layers) - 1, "a fresh forecast keeps one on its first step"

    for loss, grads, _ in (first, kept, poor):
        assert torch.equal(loss, plain[0])
        assert grads.keys() == plain[1].keys() and any(grad.abs().max() > 1e-4 for grad in grads.values())
        for name, grad in plain[1].items():
            assert torch.equal(grads[name], grad), name


def test_mistral4_kept_attention_skips_the_attention_rerun_and_trains_as_checkpointed(tmp_path):
    run_gloo_ranks(_kept_attention_rank, 2, str(tmp_path))


def _default_for(model, *, checkpointing: bool, saves_matmuls: bool = False, packs: bool = True) -> bool:
    """What an unset checkpoint_attention_only resolves to for ``model`` under these arguments."""
    from types import SimpleNamespace  # noqa: PLC0415

    stub = SimpleNamespace(
        accelerator=SimpleNamespace(unwrap_model=lambda m: m),
        model=model,
        _packs_rows=packs,
        _saves_matmuls=saves_matmuls,
        args=SimpleNamespace(gradient_checkpointing=checkpointing, checkpoint_saves_matmuls=saves_matmuls),
    )
    return OfflineGRPOTrainer._checkpoints_attention_only_by_default(stub)


def test_attention_only_checkpoints_are_mistral4s_default_where_its_rows_pack_under_checkpointing():
    from tests.common.offline_grpo import make_offline_tokenizer  # noqa: PLC0415
    from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model  # noqa: PLC0415

    torch.manual_seed(0)
    mistral4 = tiny_family_model(TINY_MOE_FAMILIES["mistral4"], make_offline_tokenizer())
    assert _default_for(mistral4, checkpointing=True)
    assert not _default_for(mistral4, checkpointing=False)
    assert not _default_for(mistral4, checkpointing=True, saves_matmuls=True)
    assert not _default_for(mistral4, checkpointing=True, packs=False)
    other = tiny_family_model(TINY_MOE_FAMILIES["qwen3_moe"], make_offline_tokenizer())
    assert not _default_for(other, checkpointing=True), "a tower without a llama-4 query scale keeps its checkpoints"


def test_the_default_reads_checkpointing_as_configured_after_expert_parallelism_clears_it():
    """Under expert parallelism _configure_distributed_modes sets args.gradient_checkpointing to False, before the
    default is resolved; the default and the key checks read the configured value."""
    from types import SimpleNamespace  # noqa: PLC0415

    from halo.trainers.grpo.offline.trainer import validate_checkpoint_keys  # noqa: PLC0415
    from tests.common.offline_grpo import make_offline_tokenizer  # noqa: PLC0415
    from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model  # noqa: PLC0415

    torch.manual_seed(0)
    mistral4 = tiny_family_model(TINY_MOE_FAMILIES["mistral4"], make_offline_tokenizer())
    cleared = SimpleNamespace(gradient_checkpointing=False, checkpoint_saves_matmuls=False)
    stub = SimpleNamespace(
        accelerator=SimpleNamespace(unwrap_model=lambda m: m),
        model=mistral4,
        _packs_rows=True,
        _saves_matmuls=False,
        args=cleared,
        _checkpoints_layers=True,
    )
    assert OfflineGRPOTrainer._checkpoints_attention_only_by_default(stub)
    keys = SimpleNamespace(
        gradient_checkpointing=False,
        checkpoint_saves_matmuls=False,
        kept_layers_per_step=True,
        checkpoint_attention_only=False,
    )
    validate_checkpoint_keys(keys, checkpoints_layers=True, packs_rows=True)
    with pytest.raises(ValueError, match="gradient_checkpointing=False"):
        validate_checkpoint_keys(keys, checkpoints_layers=False, packs_rows=True)


def _guarded_rank(rank: int, tmp_path: str) -> None:
    install_reference_flash(attn_implementation=FA2)
    flash_utils._pad_fn, flash_utils._unpad_fn = flash_utils._pad_input, flash_utils._unpad_input
    OfflineGRPOTrainer._apply_dp_fsdp2 = lambda *args, **kwargs: None
    trainer = _trainer(f"{tmp_path}/{rank}")
    model = trainer.model
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    layers = plan_layers(trainer.accelerator.unwrap_model(model))
    moe_calls: list[int] = []
    projections: list[int] = []
    for layer in layers:
        layer.mlp.register_forward_hook(lambda *_: moe_calls.append(1))
        next(layer.self_attn.children()).register_forward_hook(lambda *_: projections.append(1))
    batch = _batch(rank, model.config.vocab_size)
    plain = _step(trainer, batch, moe_calls)

    # The default: attention-only checkpoints, guarded by the forecast.
    trainer.args.checkpoint_attention_only, trainer._guards_attention_only = True, True
    trainer._kept_layers_memory = _memory(RICH)
    projections.clear()
    first = _step(trainer, batch, moe_calls)
    assert trainer._kept_count == 1 and first[2] == 2 * len(layers) - 1, (
        f"first step: one layer keeps its MoE: {first[2]}"
    )
    assert len(projections) == 2 * len(layers), (
        f"no attention runs three times inside a whole checkpoint: {len(projections)}"
    )
    projections.clear()
    rich = _step(trainer, batch, moe_calls)
    assert trainer._kept_count == len(layers) and rich[2] == len(layers), f"room for all: the MoE runs once: {rich[2]}"
    assert len(projections) == 2 * len(layers), "every attention is still recomputed"
    trainer._kept_layers_memory, trainer._kept_layers = _memory(0), None
    _step(trainer, batch, moe_calls)
    projections.clear()
    poor = _step(trainer, batch, moe_calls)
    assert trainer._kept_count == 0 and poor[2] == 2 * len(layers), (
        f"no room: every layer checkpoints whole: {poor[2]}"
    )
    assert len(projections) == 2 * len(layers), f"and its attention runs twice, not three times: {len(projections)}"

    for loss, grads, _ in (first, rich, poor):
        assert torch.equal(loss, plain[0])
        assert grads.keys() == plain[1].keys() and any(grad.abs().max() > 1e-4 for grad in grads.values())
        for name, grad in plain[1].items():
            assert torch.equal(grads[name], grad), name


def test_mistral4_default_attention_only_checkpoints_fall_back_to_whole_layers_without_room(tmp_path):
    run_gloo_ranks(_guarded_rank, 2, str(tmp_path))


def test_mistral4_reserve_defaults_to_8_gib_and_config_wins():
    from types import SimpleNamespace  # noqa: PLC0415

    from halo.trainers.grpo.offline.trainer import kept_layers_reserved_gib  # noqa: PLC0415

    class _Config(SimpleNamespace):
        def get_text_config(self):
            return self.text

    mistral4 = SimpleNamespace(config=_Config(model_type="mistral3", text=SimpleNamespace(model_type="mistral4")))
    other = SimpleNamespace(config=SimpleNamespace(model_type="qwen3_moe"))
    unset, set_ = SimpleNamespace(kept_layers_reserved_gib=None), SimpleNamespace(kept_layers_reserved_gib=12.0)
    assert kept_layers_reserved_gib(unset, mistral4) == 8.0
    assert kept_layers_reserved_gib(set_, mistral4) == 12.0
    assert kept_layers_reserved_gib(unset, other) is None
    assert kept_layers_reserved_gib(set_, other) == 12.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
