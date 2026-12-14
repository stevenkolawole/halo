#!/usr/bin/env python
"""Offline GRPO deals a step's packed rows to the ranks with room: the real trainer trains and logs as it does with every
row at home, on CPU reference flash kernels and gloo ranks."""

import pytest
import torch
import torch.distributed as dist
from transformers import TrainerCallback
from transformers import modeling_flash_attention_utils as flash_utils

from halo.data.collators.offline_grpo import REF_PER_TOKEN_LOGPS_COLUMN, OfflineGRPODataCollatorWithPadding
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.grpo.offline import trainer as trainer_module
from halo.trainers.grpo.offline.moved_rows import moved_rows, slot_index
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.gloo import run_gloo_ranks
from tests.common.offline_grpo import make_offline_tokenizer, offline_grpo_config, skewed_length_groups
from tests.common.packed_flash_varlen import install_reference_flash, set_attn_implementation
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

FA2 = "flash_attention_2"
PER_RANK = 2
# (prompt, completion) lengths per rank: rank 0 draws the long rows, and one completion is empty.
LENGTHS = (((30, 9), (20, 12)), ((2, 1), (1, 0)), ((3, 2), (5, 4)), ((4, 1), (2, 6)))
EQUAL = (((6, 3), (6, 3)),) * 4


class _AverageGradients(TrainerCallback):
    """Stands in for the FSDP2 wrap, which needs a GPU mesh, and keeps each step's averaged gradients."""

    def __init__(self):
        self.steps = []

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        grads = {name: parameter.grad for name, parameter in model.named_parameters() if parameter.grad is not None}
        for grad in grads.values():
            dist.all_reduce(grad)
            grad /= dist.get_world_size()
        self.steps.append({name: grad.clone() for name, grad in grads.items()})


def _batch(lengths, rank: int, *, reference: bool) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(rank)
    features = []
    for index, (prompt, completion) in enumerate(lengths[rank]):
        row = {
            "prompt_input_ids": torch.randint(3, 15, (prompt,), generator=generator).tolist(),
            "completion_input_ids": torch.randint(3, 15, (completion,), generator=generator).tolist(),
            "group_id": rank,
            "group_size": 2 + rank,
            "advantage": rank + index / 2,
        }
        if reference:
            row[REF_PER_TOKEN_LOGPS_COLUMN] = [-(rank + 1.0) - token for token in range(completion)]
        features.append(row)
    return OfflineGRPODataCollatorWithPadding(pad_token_id=0)(features)


def _rows(batch: dict[str, torch.Tensor]) -> list[tuple]:
    """Each row's real tokens and metadata, which must travel together."""
    rows = []
    for index in range(len(batch["advantage"])):
        prompt = batch["prompt_input_ids"][index][batch["prompt_attention_mask"][index].bool()].tolist()
        real = batch["completion_attention_mask"][index].bool()
        row = [prompt, batch["completion_input_ids"][index][real].tolist()]
        row += [batch[name][index].item() for name in ("group_id", "group_size", "advantage")]
        if REF_PER_TOKEN_LOGPS_COLUMN in batch:
            row.append(batch[REF_PER_TOKEN_LOGPS_COLUMN][index][real].tolist())
        rows.append(tuple(map(str, row)))
    return rows


def _batches_rank(rank: int, ranks: int) -> None:
    for reference in (False, True):
        batch = _batch(LENGTHS, rank, reference=reference)
        moved = moved_rows(batch)[0]
        assert moved.keys() == batch.keys()
        before, after = [None] * ranks, [None] * ranks
        dist.all_gather_object(before, _rows(batch))
        dist.all_gather_object(after, _rows(moved))
        assert sorted(sum(before, [])) == sorted(sum(after, [])), "every row trains once, whole"
        assert all(after), "a rank without a row would leave its peers in the gradient average"
        tokens = [None] * ranks
        real = sum(int(moved[f"{side}_attention_mask"].sum()) for side in ("prompt", "completion"))
        dist.all_gather_object(tokens, real)
        assert max(tokens) < sum(map(sum, LENGTHS[0]))
        for side in ("prompt", "completion"):
            longest = int(moved[f"{side}_attention_mask"].sum(dim=1).max())
            assert moved[f"{side}_input_ids"].size(1) == max(longest, 1), "no column is all padding"
    batch = _batch(EQUAL, rank, reference=False)
    assert moved_rows(batch)[0] is batch


@pytest.mark.parametrize("ranks", [2, 4])
def test_rows_move_whole_to_the_ranks_with_room(ranks):
    run_gloo_ranks(_batches_rank, ranks, ranks)


def _trainer(path: str, **overrides) -> OfflineGRPOTrainer:
    install_reference_flash(attn_implementation=FA2)
    flash_utils._pad_fn, flash_utils._unpad_fn = flash_utils._pad_input, flash_utils._unpad_input
    tokenizer = make_offline_tokenizer()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES["qwen3"], tokenizer).float()
    set_attn_implementation(model.config, FA2)
    fields = {
        "steps": 2,
        "save_steps": 2,
        "seed": 0,
        "kl_beta": 0.0,
        "sequence_length": 64,
        "evaluate": True,
        "save": False,
        "per_device_train_batch_size": PER_RANK,
        "gradient_accumulation_steps": 2,
        "gradient_checkpointing": False,
        "use_chunked_grpo_logprobs": False,
        "use_cpu": True,
        "bf16": False,
        "optim": "sgd",
        "learning_rate": 1e-2,
        "max_grad_norm": 0.0,
        "logging_steps": 1,
    }
    return OfflineGRPOTrainer(
        model=model,
        args=offline_grpo_config(path, **(fields | overrides)),
        train_dataset=skewed_length_groups(16),
        eval_dataset=skewed_length_groups(4),
        processing_class=tokenizer,
        parallelism_config=ParallelismConfig(),
        moe_balancing="none",
        resume_checkpoint=None,
    )


def _training_rank(rank: int, path: str, loss_type: str, kl_beta: float) -> None:
    patch = pytest.MonkeyPatch()
    patch.setattr(OfflineGRPOTrainer, "_apply_dp_fsdp2", lambda *args, **kwargs: None)
    moves = []

    def recorded(batch):
        moves.append((batch, (moved := moved_rows(batch))[0]))
        return moved

    patch.setattr(trainer_module, "moved_rows", recorded)
    runs = []
    for moving in (True, False):
        trainer = _trainer(f"{path}/{moving}", loss_type=loss_type, kl_beta=kl_beta)
        assert trainer._moves_rows
        trainer._moves_rows = moving
        trainer.add_callback(recorder := _AverageGradients())
        trainer.train()
        assert len(moves) == 4, "two micro-batches in each of two steps, and no evaluation batch"
        runs.append((recorder.steps, trainer.state.log_history))
    assert any(batch is not moved for batch, moved in moves), "the premise: some step moves a row"
    (moved_steps, moved_logs), (home_steps, home_logs) = runs
    assert len(moved_steps) == len(home_steps) == 2
    for moved, home in zip(moved_steps, home_steps, strict=True):
        assert moved.keys() == home.keys() and any(grad.abs().max() > 1e-5 for grad in home.values())
        for name, grad in home.items():
            torch.testing.assert_close(
                moved[name], grad, rtol=1e-3, atol=1e-6, msg=lambda text, name=name: f"{name}: {text}"
            )
    for moved, home in zip(moved_logs, home_logs, strict=True):
        assert moved.keys() == home.keys()
        for name in moved:
            if name in ("loss", "eval_loss") or "/" in name:
                assert moved[name] == pytest.approx(home[name], rel=1e-4, abs=1e-5), name


@pytest.mark.parametrize(("loss_type", "kl_beta"), [("dapo", 0.0), ("grpo", 0.1)])
def test_a_run_with_moved_rows_trains_and_logs_as_at_home(tmp_path, loss_type, kl_beta):
    run_gloo_ranks(_training_rank, 2, str(tmp_path), loss_type, kl_beta)


def test_one_rank_keeps_its_rows(tmp_path):
    trainer = _trainer(str(tmp_path))
    assert trainer._packs_rows and not trainer._moves_rows


def test_the_slot_index_puts_each_rows_positions_at_its_own_columns():
    generator = torch.Generator().manual_seed(0)
    for _ in range(20):
        width = int(torch.randint(1, 12, (), generator=generator))
        order = torch.randperm(16, generator=generator)[: int(torch.randint(1, 16, (), generator=generator))].tolist()
        widths = torch.randint(1, width + 1, (len(order),), generator=generator).tolist()
        expected = [
            row * width + column for row, row_width in zip(order, widths, strict=True) for column in range(row_width)
        ]
        index = slot_index(order, widths, width)
        assert index.dtype == torch.int64 and index.tolist() == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
