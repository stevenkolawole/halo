#!/usr/bin/env python
"""A DPO batch without padding, each prompt in it twice or once, trains what TRL's padded batch trains: loss, every
metric and every gradient, with the router aux loss, against a frozen copy, a disabled adapter and stored references."""

import copy
from collections.abc import Iterator
from unittest import mock

import pytest
import torch
from datasets import Dataset
from peft import LoraConfig
from trl import DPOConfig

from halo.callbacks.moe_metrics import MoEMetricsCallback
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.parallelism import mode_setup
from halo.trainers.preference import flat_dpo
from halo.trainers.preference.dpo import DistributedDPOTrainer
from tests.common.ep_gloo import use_gloo_dispatch
from tests.common.gloo import run_gloo_ranks
from tests.common.tiny_models import TINY_DENSE_FAMILIES, TINY_MOE_FAMILIES, tiny_family_model
from tests.cpu.trainers.test_smpo_expert_parallel_layouts import split_experts
from tests.cpu.trainers.test_smpo_row_layouts import (
    FA4,
    MAX_LENGTH,
    _assert_same_step,
    _gpt_oss,
    _gradients,
    _pairs,
    _tokenizer,
    query_scaling_model,
    reference_kernel,
)

ROWS = (range(4), range(4, 8))
# TRL sums log-probs over an answer, so a step's values are larger than SMPO's means, and the aux loss adds a sum over
# tokens taken in another order.
VALUE_TOL = 1e-5


@pytest.fixture(autouse=True)
def kernel_calls() -> Iterator[list[dict]]:
    pytest.importorskip("flash_attn.cute")
    with reference_kernel() as calls:
        yield calls


def _model(aux_coef: float = 0.0):
    model = _gpt_oss("neutralized")
    model.config.output_router_logits = aux_coef > 0
    model.config.router_aux_loss_coef = aux_coef
    return model


def _perturbed(model):
    """A policy away from its reference, so the log-ratios are not zero."""
    policy = copy.deepcopy(model)
    generator = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for parameter in policy.parameters():
            if parameter.requires_grad:
                parameter += 0.02 * torch.randn(parameter.shape, generator=generator)
    return policy


def _trainer(model, tmp_path, attn: str = FA4, *, pad_pairs=False, lora=False, **args) -> DistributedDPOTrainer:
    policy, reference = (model, None) if lora else (_perturbed(model), copy.deepcopy(model))
    if args.get("precompute_ref_log_probs"):
        policy, reference = copy.deepcopy(model), None
    policy = copy.deepcopy(policy)
    for scored in (policy, reference):
        if scored is not None:
            scored.config._attn_implementation = attn
    targets = ["q_proj", "k_proj", "v_proj", "o_proj"]
    defaults = {
        "per_device_train_batch_size": 4,
        "max_length": MAX_LENGTH,
        "gradient_checkpointing": False,
        "bf16": False,
        "use_cpu": True,
        "report_to": "none",
        "disable_tqdm": True,
    }
    trainer = DistributedDPOTrainer(
        model=policy,
        ref_model=reference,
        args=DPOConfig(output_dir=str(tmp_path), **(defaults | args)),
        train_dataset=Dataset.from_list(_pairs()),
        processing_class=_tokenizer(),
        peft_config=LoraConfig(r=4, lora_alpha=8, target_modules=targets, task_type="CAUSAL_LM") if lora else None,
        parallelism_config=ParallelismConfig(),
        pad_pairs=pad_pairs,
    )
    if lora:
        generator = torch.Generator().manual_seed(7)
        for name, parameter in trainer.model.named_parameters():
            if "lora_" in name:
                parameter.data = 0.1 * torch.randn(parameter.shape, generator=generator)
    return trainer


def _batch(trainer, rows) -> dict[str, torch.Tensor]:
    return trainer.data_collator([trainer.train_dataset[row] for row in rows])


def _step(trainer, rows):
    trainer.model.train()
    trainer.model.zero_grad(set_to_none=True)
    trainer._metrics["train"].clear()
    trainer._total_train_tokens = 0
    loss = trainer.compute_loss(trainer.model, _batch(trainer, rows))
    loss.backward()
    metrics = {name: values[-1] for name, values in trainer._metrics["train"].items()}
    return {"loss": loss.detach(), **metrics}, _gradients(trainer.model)


def _layouts(model, tmp_path, **kwargs) -> tuple[DistributedDPOTrainer, ...]:
    """Shared prompts, repeated prompts, and the shipped padded batch under the same kernel and under eager."""
    shared, packed, padded, eager = (
        _trainer(model, tmp_path, attn, pad_pairs=pads, **kwargs)
        for attn, pads in ((FA4, False), (FA4, False), (FA4, True), ("eager", False))
    )
    assert shared._shares_prompts and packed._flattens_rows
    packed._shares_prompts = False
    assert not padded._flattens_rows and not eager._flattens_rows
    return shared, packed, padded, eager


def _assert_layouts_agree(trainers) -> None:
    shared, packed, padded, eager = trainers
    for rows in ROWS:
        expected = _step(padded, rows)
        assert expected[0]["num_tokens"] > 0 and "mean_token_accuracy" in expected[0]
        for trainer in (shared, packed):
            _assert_same_step(_step(trainer, rows), expected, VALUE_TOL)
        _assert_same_step(_step(shared, rows), _step(eager, rows), VALUE_TOL)


@pytest.mark.parametrize("aux_coef", [0.0, 0.5])
def test_a_batch_without_padding_trains_trls_step(tmp_path, aux_coef):
    trainers = _layouts(_model(aux_coef), tmp_path)
    assert all(trainer.aux_loss_enabled == (aux_coef > 0) for trainer in trainers)
    _assert_layouts_agree(trainers)


def _assert_same_lora_step(actual, expected) -> None:
    (values, grads), (expected_values, expected_grads) = actual, expected
    assert values.keys() == expected_values.keys() and grads.keys() == expected_grads.keys()
    assert grads and all("lora_" in name for name in grads)
    for name, value in expected_values.items():
        assert float(values[name]) == pytest.approx(float(value), rel=VALUE_TOL, abs=VALUE_TOL), name
    for name, grad in expected_grads.items():
        assert (grads[name] - grad).abs().max() <= 5e-5 * grad.abs().max(), name


def test_an_adapter_trains_trls_step_against_its_base(tmp_path):
    """The reference row: LoRA on attention, the adapter disabled for the reference, the aux loss on."""
    shared, packed, padded, _ = _layouts(_model(0.5), tmp_path, lora=True)
    for rows in ROWS:
        expected = _step(padded, rows)
        assert abs(expected[0]["rewards/margins"]) > 1e-3
        for trainer in (shared, packed):
            _assert_same_lora_step(_step(trainer, rows), expected)


@pytest.mark.parametrize(
    "objective",
    [{"loss_type": "ipo"}, {"loss_type": "sft"}, {"use_weighting": True}, {"ld_alpha": 0.5}],
    ids=lambda objective: next(iter(objective.values())),
)
def test_trls_other_objectives_read_the_cut_rows_alike(tmp_path, objective):
    _assert_layouts_agree(_layouts(_model(), tmp_path, **objective))


def test_stored_references_are_those_of_the_padded_sweep(tmp_path):
    shared, _, padded, _ = _layouts(_model(), tmp_path, precompute_ref_log_probs=True)
    for column in shared.REFERENCE_COLUMNS:
        actual, expected = (torch.tensor(list(t.train_dataset[column])) for t in (shared, padded))
        torch.testing.assert_close(actual, expected, rtol=VALUE_TOL, atol=VALUE_TOL)


@pytest.mark.parametrize("family", ["qwen3", "qwen3_moe", "glm4_moe_lite", "laguna", "muse_glimmer"])
def test_the_other_families_that_share_train_trls_step(tmp_path, family):
    torch.manual_seed(1234)
    model = tiny_family_model({**TINY_DENSE_FAMILIES, **TINY_MOE_FAMILIES}[family])
    if family in ("qwen3_moe", "laguna"):
        model.config.output_router_logits, model.config.router_aux_loss_coef = True, 0.5
    shared, padded = (_trainer(model, tmp_path, pad_pairs=pads) for pads in (False, True))
    assert shared._shares_prompts and not padded._flattens_rows
    _assert_same_step(_step(shared, ROWS[0]), _step(padded, ROWS[0]), VALUE_TOL)


@pytest.mark.parametrize("name", ["ministral3", "mistral4"])
def test_a_query_scale_that_starts_past_the_rows_trains_trls_step(tmp_path, name):
    model = query_scaling_model(name)
    shared, padded = (_trainer(model, tmp_path, pad_pairs=pads) for pads in (False, True))
    assert shared._shares_prompts and not padded._flattens_rows
    _assert_same_step(_step(shared, ROWS[0]), _step(padded, ROWS[0]), VALUE_TOL)


def test_a_prompt_cut_from_the_left_is_repeated(tmp_path):
    """The rows of a pair then hold different parts of the prompt."""
    flat, padded = (
        _trainer(_model(), tmp_path, pad_pairs=pads, truncation_mode="keep_end", max_length=20)
        for pads in (False, True)
    )
    assert (flat._flattens_rows, flat._shares_prompts) == (True, False)
    for rows in ROWS:
        _assert_same_step(_step(flat, rows), _step(padded, rows), VALUE_TOL)


def test_each_model_forwards_a_prompt_once_and_scores_answers_only(tmp_path):
    trainer, seen = _trainer(_model(), tmp_path), []
    for model in (trainer.model, trainer.ref_model):
        model.model.embed_tokens.register_forward_pre_hook(lambda _, args: seen.append(args[0].numel()))
        model.lm_head.register_forward_pre_hook(lambda _, args: seen.append(args[0].shape[1]))
    batch = _batch(trainer, ROWS[0])
    kept = {name: value.clone() for name, value in batch.items()}
    trainer.compute_loss(trainer.model, batch)
    answers = int(batch["completion_mask"].sum())
    prompts = int(batch["attention_mask"].sum() - answers) // 2
    # The last token of each of the 4 prompts is repeated: it predicts both first answer tokens.
    assert seen == [prompts + 4 + answers, answers] * 2
    # The benchmark kit digests the batch the trainer receives.
    assert batch.keys() == kept.keys() and all(torch.equal(batch[name], kept[name]) for name in kept)
    assert not trainer.model._forward_hooks and not trainer.ref_model._forward_pre_hooks


def test_a_caller_that_reads_the_logits_gets_the_padded_ones(tmp_path):
    flat, padded = (_trainer(_model(), tmp_path, pad_pairs=pads) for pads in (False, True))
    batch = _batch(flat, ROWS[0])
    (loss, outputs), (expected, padded_outputs) = (
        trainer.compute_loss(trainer.model, batch, return_outputs=True) for trainer in (flat, padded)
    )
    assert torch.equal(loss, expected) and torch.equal(outputs.logits, padded_outputs.logits)


def test_a_shared_prompt_counts_once_per_answer_toward_expert_load(tmp_path):
    shared, packed, _, _ = _layouts(_model(), tmp_path)
    loads = []
    for trainer in (shared, packed):
        callback = MoEMetricsCallback(topk=trainer.model.config.num_experts_per_tok, enable_router_logits=True)
        trainer.model.train()
        callback.on_train_begin(trainer.args, trainer.state, trainer.control, model=trainer.model)
        trainer.compute_loss(trainer.model, _batch(trainer, ROWS[0]))
        loads.append(torch.stack(callback._counters))
    assert loads[0].any() and torch.equal(*loads)


def _train_split_experts(rank: int, tmp_path: str) -> None:
    use_gloo_dispatch()
    with reference_kernel(), mock.patch.object(mode_setup, "apply_fsdp2_for_dp", lambda *args, **kwargs: False):
        shared, packed, padded, _ = _layouts(_model(0.5), f"{tmp_path}/{rank}", lora=True)
        for trainer in (shared, packed, padded):
            split_experts(trainer)
            # A run splits the experts first, so the adapter's wrap freezes them.
            for name, parameter in trainer.model.named_parameters():
                parameter.requires_grad_("lora_" in name)
        rows = ROWS[rank]
        expected = _step(padded, rows)
        for trainer in (shared, packed):
            _assert_same_lora_step(_step(trainer, rows), expected)


def test_two_ranks_that_split_the_experts_train_trls_step(tmp_path):
    run_gloo_ranks(_train_split_experts, 2, str(tmp_path))


def _without_prompt_weights(row):
    return row._replace(prompt_weights=None)


def _with_late_positions(row):
    positions = row.forward_kwargs["position_ids"].clone()
    positions[0, -3:] += 1
    return row._replace(forward_kwargs={**row.forward_kwargs, "position_ids": positions})


def _with_early_logits(row):
    early = row.forward_kwargs["logits_to_keep"] - 1
    return row._replace(forward_kwargs={**row.forward_kwargs, "logits_to_keep": early})


@pytest.mark.parametrize("broken", [_without_prompt_weights, _with_late_positions, _with_early_logits])
def test_the_comparison_sees_a_broken_layout(tmp_path, broken):
    shared, _, padded, _ = _layouts(_model(0.5), tmp_path)
    flatten = flat_dpo.flatten_pairs
    with mock.patch.object(flat_dpo, "flatten_pairs", lambda *args, **kwargs: broken(flatten(*args, **kwargs))):
        step = _step(shared, ROWS[0])
    with pytest.raises(AssertionError):
        _assert_same_step(step, _step(padded, ROWS[0]), VALUE_TOL)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
