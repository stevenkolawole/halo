#!/usr/bin/env python
"""Offline GRPO rows forwarded on another rank train as at home: Mistral 4 on two gloo ranks, one holding long rows
and one short, steps to the same loss and rank-averaged gradients with its rows moved, while the slowest rank forwards
fewer tokens."""

import pytest
import torch
import torch.distributed as dist
from transformers import modeling_flash_attention_utils as flash_utils

from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.gloo import run_gloo_ranks
from tests.common.models import TINY_MISTRAL4_CONFIG
from tests.common.offline_grpo import make_offline_tokenizer, mixed_length_groups, offline_grpo_config
from tests.common.packed_flash_varlen import install_reference_flash, set_attn_implementation
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

FA2 = "flash_attention_2"
# Per rank, (prompt, completion) lengths; rows of equal prompt length share one prompt and so move together. Rank 0
# holds two long groups, rank 1 short rows and an empty completion.
RANK_ROWS = (((20, 15), (20, 8), (12, 10), (12, 3)), ((3, 2), (3, 1), (2, 0), (1, 3)))


def _trainer(tmp_path: str) -> OfflineGRPOTrainer:
    torch.manual_seed(0)
    # The llama-4 query scale steps every 8 positions, so a moved row reads positions past a step.
    rope = TINY_MISTRAL4_CONFIG["rope_parameters"] | {"original_max_position_embeddings": 8}
    model = tiny_family_model(
        TINY_MOE_FAMILIES["mistral4"], make_offline_tokenizer(), overrides={"rope_parameters": rope}
    )
    set_attn_implementation(model.float().config, FA2)
    fields = {
        "steps": 2,
        "save_steps": 2,
        "seed": 0,
        "kl_beta": 0.0,
        "sequence_length": 64,
        "evaluate": False,
        "save": False,
        "per_device_train_batch_size": len(RANK_ROWS[0]),
        "gradient_checkpointing": False,
        "use_chunked_grpo_logprobs": True,
        "use_cpu": True,
        "bf16": False,
        "loss_type": "dapo",
    }
    return OfflineGRPOTrainer(
        model=model,
        args=offline_grpo_config(tmp_path, **fields),
        train_dataset=mixed_length_groups(8),
        processing_class=make_offline_tokenizer(),
        parallelism_config=ParallelismConfig(),
        moe_balancing="none",
        resume_checkpoint=None,
    )


def _batch(rank: int, vocab: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(1 + rank)
    prompts = {
        length: torch.randint(3, vocab, (length,), generator=generator).tolist() for length, _ in RANK_ROWS[rank]
    }
    features = [
        {
            "prompt_input_ids": prompts[prompt],
            "completion_input_ids": torch.randint(3, vocab, (completion,), generator=generator).tolist(),
            "group_id": 10 * rank + list(prompts).index(prompt),
            "group_size": len(RANK_ROWS[rank]),
            "advantage": 1.0 if index % 2 else -0.5,
        }
        for index, (prompt, completion) in enumerate(RANK_ROWS[rank])
    ]
    return OfflineGRPODataCollatorWithPadding(pad_token_id=0)(features)


def _step(trainer, batch, *, moved: bool) -> tuple[torch.Tensor, dict[str, torch.Tensor], int]:
    """Loss, rank-averaged gradients and the tokens this rank forwarded."""
    trainer._moves_forwards = moved
    model = trainer.model.train()
    model.zero_grad(set_to_none=True)
    forwarded = []
    hook = model.base_model.register_forward_pre_hook(
        lambda _module, _args, kwargs: forwarded.append(kwargs["input_ids"].numel()), with_kwargs=True
    )
    loss = trainer.compute_loss(model, batch, num_items_in_batch=torch.tensor(12.0))
    loss.backward()
    hook.remove()
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    for grad in grads.values():
        dist.all_reduce(grad)
        grad /= dist.get_world_size()
    return loss.detach(), grads, sum(forwarded)


def _moved_rank(rank: int, tmp_path: str) -> None:
    install_reference_flash(attn_implementation=FA2)
    flash_utils._pad_fn, flash_utils._unpad_fn = flash_utils._pad_input, flash_utils._unpad_input
    OfflineGRPOTrainer._apply_dp_fsdp2 = lambda *args, **kwargs: None
    trainer = _trainer(f"{tmp_path}/{rank}")
    assert trainer._packs_rows and trainer._moves_forwards and trainer._shares_prompts, (
        "the premise: all three by themselves"
    )
    batch = _batch(rank, trainer.model.config.vocab_size)
    trainer._shares_prompts, trainer._packs_rows = False, False
    alone_loss, alone, _ = _step(trainer, batch, moved=False)
    trainer._shares_prompts, trainer._packs_rows = True, True
    home_loss, home, home_tokens = _step(trainer, batch, moved=False)
    torch.testing.assert_close(home_loss, alone_loss, rtol=1e-5, atol=1e-7)
    moved_loss, moved, moved_tokens = _step(trainer, batch, moved=True)
    torch.testing.assert_close(moved_loss, home_loss, rtol=1e-5, atol=1e-7)
    assert home.keys() == moved.keys() and any(grad.abs().max() > 1e-4 for grad in home.values())
    for name, grad in home.items():
        torch.testing.assert_close(
            moved[name], grad, rtol=1e-4, atol=1e-6, msg=lambda text, name=name: f"{name}: {text}"
        )
    slowest = torch.tensor([home_tokens, moved_tokens])
    dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
    assert slowest[1] < 0.95 * slowest[0], slowest.tolist()


def test_rows_forwarded_on_the_rank_with_room_train_as_at_home(tmp_path):
    run_gloo_ranks(_moved_rank, 2, str(tmp_path))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
