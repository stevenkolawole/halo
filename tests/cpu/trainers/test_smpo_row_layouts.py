#!/usr/bin/env python
"""A flattened SMPO batch, each prompt in it twice or once, trains what the padded one trains: loss, metrics and every
gradient, on a tiny GPT-OSS over FA4's call path with a plain-torch kernel. Eager attention on the padded batch is the reference independent of it."""

import copy
import logging
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.distributed as dist
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, TrainerCallback
from transformers import modeling_flash_attention_utils as flash_utils

from halo.callbacks.moe_metrics import MoEMetricsCallback
from halo.configs.preference import SMPOConfig
from halo.data.collators.smpo import DataCollatorForSMPO
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models import segment_markers
from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.gpt_oss_sinks import neutralized_sink_value
from halo.models.attention.sdpa_flex_sliding import SDPA_FLEX_SLIDING
from halo.models.attention.selection import FLASH_MAX_HEAD_DIM, effective_attn_implementation
from halo.models.attention.tree import TREE_FAMILIES
from halo.models.introspection.config_access import text_config
from halo.trainers.preference import smpo as smpo_module
from halo.trainers.preference.moved_pairs import plan_pairs
from halo.trainers.preference.preference_rules import find_flattening_refusal
from halo.trainers.preference.smpo import SMPOTrainer
from scripts.benchmarks.reference.recording import batch_digest, count_batch, layout_digest
from tests.common.fake_cuda import efficient_attention_backward, efficient_attention_forward
from tests.common.flex_sliding import flex_sliding_kernels_on_cpu
from tests.common.gated_delta_segments import install_segment_kernel_stand_in
from tests.common.gloo import run_gloo_ranks
from tests.common.packed_flash_varlen import flash_here, install_reference_flash
from tests.common.tiny_models import (
    TINY_DENSE_ATTENTION_FAMILIES,
    TINY_DENSE_FAMILIES,
    TINY_GEMMA4_TEXT_FLEX_FAMILY,
    TINY_MINISTRAL3_VLM_FAMILY,
    TINY_MOE_FAMILIES,
    TINY_SLIDING_DENSE_FAMILIES,
    tiny_family_model,
)
from tests.common.trees import randomize_sinks, reference_varlen

FA4 = "flash_attention_4"
VOCAB = 1024
MAX_PROMPT, MAX_LENGTH = 24, 44
WINDOW = 6
# fp32 rounding of equal sums taken in another order; gradients relative to the largest entry of their own tensor.
VALUE_TOL = 2e-6
GRAD_TOL = 5e-5
# The padded step's own margin is up to 3.9e-6 from its fp64 value on the pairs of ``SPREADS``.
PADDED_VALUE_TOL = 4e-6
# A median-sized floor on the untrained model's log-probs (about -ln VOCAB), so it binds on some rejected tokens only;
# at the default -2.3 every rejected token is floored and the rejected side has no margin gradient.
CLIPS = {
    "unclipped": {"lower_clip_percentile": None, "min_log_prob": None},
    "defaults": {},
    "partial_floor": {"lower_clip_percentile": 0.1, "upper_clip_percentile": 0.9, "min_log_prob": -8.0},
}


def _words(generator: torch.Generator, count: int) -> str:
    return " ".join(f"w{i}" for i in torch.randint(3, VOCAB, (count,), generator=generator).tolist())


def _pairs() -> list[dict[str, str]]:
    """Uneven lengths, a prompt and replies over their budgets, a one-token prompt, and a prompt two pairs share."""
    generator = torch.Generator().manual_seed(0)
    lengths = [
        (9, 5, 14),
        (MAX_PROMPT + 8, 7, 3),
        (12, 40, 29),
        (1, 6, 2),
        (17, 2, 11),
        (17, 8, 8),
        (3, 1, 1),
        (20, 9, 4),
    ]
    pairs = [
        {side: _words(generator, n) for side, n in zip(("prompt", "chosen", "rejected"), counts, strict=True)}
        for counts in lengths
    ]
    pairs[5]["prompt"] = pairs[4]["prompt"]
    return [{**pair, "prompt": pair["prompt"] + " "} for pair in pairs]


def _tokenizer() -> PreTrainedTokenizerFast:
    words = ["<pad>", "<eos>", "<unk>", *(f"w{i}" for i in range(3, VOCAB))]
    tokenizer = Tokenizer(models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")


def _gpt_oss(sinks: str):
    torch.manual_seed(1234)
    overrides = {"sliding_window": WINDOW, "num_hidden_layers": 4, "initializer_range": 0.1}
    model = tiny_family_model(TINY_MOE_FAMILIES["gpt_oss"], overrides=overrides)
    randomize_sinks(model)
    for layer in model.model.layers:
        layer.self_attn.sinks.requires_grad_(False)
        if sinks == "neutralized":
            layer.self_attn.sinks.fill_(neutralized_sink_value(torch.float32))
    return model


@contextmanager
def reference_kernel() -> Iterator[list[dict]]:
    """Every attention call that reaches the stand-in for FA4's varlen kernel."""
    names = ("_loaded_implementation", "_flash_fn", "_flash_varlen_fn", "_flash_with_kvcache_fn")
    with mock.patch.multiple(flash_utils, **{name: getattr(flash_utils, name) for name in names}):
        flash_utils.lazy_import_flash_attention(FA4)
        calls: list[dict] = []
        flash_utils._flash_varlen_fn, flash_utils._flash_fn = reference_varlen(calls), None
        yield calls


@pytest.fixture(autouse=True)
def kernel_calls() -> Iterator[list[dict]]:
    pytest.importorskip("flash_attn.cute")
    with reference_kernel() as calls:
        yield calls


def _trainer(model, tmp_path, attn_implementation: str = FA4, data_collator=None, **args) -> SMPOTrainer:
    """The trainer as the script builds it, on its own copy of ``model``."""
    model = copy.deepcopy(model)
    model.config._attn_implementation = attn_implementation
    defaults = {
        "per_device_train_batch_size": 4,
        "max_length": MAX_LENGTH,
        "max_prompt_length": MAX_PROMPT,
        "loss_type": "smooth_lower_bound",
        "initial_margin": 0.2,
        "target_margin": 0.4,
        "bf16": False,
        "use_cpu": True,
        "report_to": "none",
    }
    return SMPOTrainer(
        model=model,
        args=SMPOConfig(output_dir=str(tmp_path), **(defaults | args)),
        data_collator=data_collator,
        processing_class=_tokenizer(),
        train_dataset=Dataset.from_list(_pairs()),
        parallelism_config=ParallelismConfig(),
        is_vlm=False,
    )


def _batch(trainer: SMPOTrainer, rows: Iterable[int]) -> dict[str, torch.Tensor]:
    return trainer.data_collator([trainer.train_dataset[row] for row in rows])


def _gradients(model) -> dict[str, torch.Tensor]:
    return {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


def _step(trainer: SMPOTrainer, rows: range = range(4), batch: dict[str, torch.Tensor] | None = None):
    loss, metrics, rewards = trainer.get_batch_loss_metrics(trainer.model, batch or _batch(trainer, rows))
    loss.backward()
    return {"loss": loss.detach(), "pair_rewards": rewards, **metrics}, _gradients(trainer.model)


def _assert_same_step(actual, expected, value_tol: float = VALUE_TOL) -> None:
    (values, grads), (expected_values, expected_grads) = actual, expected
    assert values.keys() == expected_values.keys() and {"logps/chosen", "logps/rejected"} < values.keys()
    for name, value in expected_values.items():
        gap = (torch.as_tensor(values[name]) - torch.as_tensor(value)).abs().max().item()
        assert gap <= value_tol * max(1.0, torch.as_tensor(value).abs().max().item()), (name, gap)
    _assert_same_gradients(grads, expected_grads)


def _assert_same_gradients(grads, expected) -> None:
    assert grads.keys() == expected.keys() and any(".mlp." in name or ".mixer." in name for name in grads)
    for name, grad in expected.items():
        gap = (grads[name] - grad).abs().max().item() / max(grad.abs().max().item(), 1e-12)
        assert gap <= GRAD_TOL, (name, gap)


@pytest.mark.parametrize("sinks", ["neutralized", "live"])
@pytest.mark.parametrize("clips", sorted(CLIPS))
def test_a_batch_without_padding_trains_the_padded_step(tmp_path, clips, sinks):
    model = _gpt_oss(sinks)
    shared = _trainer(model, tmp_path, **CLIPS[clips])
    flat = _trainer(model, tmp_path, padding_free=True, **CLIPS[clips])
    padded = _trainer(model, tmp_path, padding_free=False, **CLIPS[clips])
    eager = _trainer(model, tmp_path, "eager", **CLIPS[clips])
    trainers = (shared, flat, padded, eager)
    assert [trainer._flattens_rows for trainer in trainers] == [True, True, False, False]
    assert [trainer._shares_prompts for trainer in trainers] == [True, False, False, False]
    for rows in (range(4), range(4, 8)):
        for trainer in trainers:
            trainer.model.zero_grad(set_to_none=True)
        on_shared, on_flat, on_padded, on_eager = (_step(trainer, rows) for trainer in trainers)
        for step in (on_shared, on_flat):
            _assert_same_step(step, on_padded)
            _assert_same_step(step, on_eager)


@pytest.mark.parametrize("family", ["qwen3", "qwen3_moe", "glm4_moe_lite", "laguna", "muse_glimmer"])
def test_the_other_families_that_share_train_the_padded_step(tmp_path, family):
    torch.manual_seed(1234)
    model = tiny_family_model({**TINY_DENSE_FAMILIES, **TINY_MOE_FAMILIES}[family])
    shared, padded = (_trainer(model, tmp_path, padding_free=setting) for setting in (None, False))
    assert shared._shares_prompts and not padded._flattens_rows
    _assert_same_step(_step(shared), _step(padded))


def query_scaling_model(name: str):
    """A tiny tower with a llama-4 query scale that starts at its release's position, past every row here."""
    torch.manual_seed(1234)
    families = {"ministral3": (TINY_MINISTRAL3_VLM_FAMILY, 16384), "mistral4": (TINY_MOE_FAMILIES["mistral4"], 8192)}
    family, start = families[name]
    model = tiny_family_model(family, overrides={"vocab_size": VOCAB})
    for module in model.modules():
        rope = getattr(text_config(module.config), "rope_parameters", None) if hasattr(module, "config") else None
        if rope and "llama_4_scaling_beta" in rope:
            rope["original_max_position_embeddings"] = start
    return model


@pytest.mark.parametrize("name", ["ministral3", "mistral4"])
def test_a_query_scale_that_starts_past_the_rows_trains_the_padded_step(tmp_path, name):
    model = query_scaling_model(name)
    shared, padded = (_trainer(model, tmp_path, padding_free=setting) for setting in (None, False))
    assert shared._shares_prompts and not padded._flattens_rows
    _assert_same_step(_step(shared), _step(padded))


class _RightPaddedPrompts(DataCollatorForSMPO):
    def torch_call(self, examples):
        batch = super().torch_call(examples)
        mask = batch["prompt_attention_mask"]
        for row, length in enumerate(mask.sum(dim=1).tolist()):
            for name in ("prompt_input_ids", "prompt_attention_mask"):
                batch[name][row] = batch[name][row].roll(length - mask.size(1))
        return batch


def test_another_collator_keeps_its_padded_batches(tmp_path):
    """``padding_free: true`` scores the right-padded prompts as it scores left-padded ones."""
    model, collator = _gpt_oss("neutralized"), _RightPaddedPrompts(pad_token_id=0)
    assert not _trainer(model, tmp_path, data_collator=collator)._flattens_rows
    right, left = (_trainer(model, tmp_path, data_collator=c, padding_free=True) for c in (collator, None))
    assert not torch.equal(_batch(right, range(4))["prompt_input_ids"], _batch(left, range(4))["prompt_input_ids"])
    _assert_same_step(_step(right), _step(left))


def test_an_answer_behind_an_empty_prompt_trains_the_padded_step(tmp_path):
    """Nothing predicts such an answer's first token, least of all the sequence before it in the flattened row."""
    model = _gpt_oss("neutralized")
    trainers = [
        _trainer(model, tmp_path, padding_free=setting, **CLIPS["unclipped"]) for setting in (None, True, False)
    ]
    batch = _batch(trainers[0], range(4))
    batch["prompt_attention_mask"][1:3] = 0
    batch["prompt_input_ids"][1:3] = 0
    shared, flat, padded = (_step(trainer, batch=batch) for trainer in trainers)
    _assert_same_step(shared, padded)
    _assert_same_step(flat, padded)


def test_trainable_sinks_keep_both_copies_of_the_prompt(tmp_path):
    model = _gpt_oss("live")
    model.model.layers[0].self_attn.sinks.requires_grad_(True)
    trainer = _trainer(model, tmp_path)
    assert (trainer._flattens_rows, trainer._shares_prompts) == (True, False)


@torch.no_grad()
def test_each_answer_scores_as_its_row_run_alone(tmp_path):
    model = _gpt_oss("live")
    shared = _trainer(model, tmp_path, **CLIPS["unclipped"])
    alone = _trainer(model, tmp_path, "eager").model.eval()
    out = shared.concatenated_forward(shared.model, _batch(shared, range(8)))
    for pair, example in enumerate(shared.train_dataset.select(range(8))):
        for side in ("chosen", "rejected"):
            prompt, answer = example["prompt_input_ids"], example[f"{side}_input_ids"]
            logits = alone(input_ids=torch.tensor([prompt + answer])).logits[0, len(prompt) - 1 : -1]
            expected = logits.log_softmax(-1).gather(1, torch.tensor(answer)[:, None]).mean()
            assert out[f"{side}_logps"][pair].item() == pytest.approx(expected.item(), abs=1e-5), (pair, side)


@pytest.mark.parametrize("padding_free", [None, True])
def test_the_output_layer_sees_the_answer_predictions_only(tmp_path, padding_free):
    trainer, seen = _trainer(_gpt_oss("neutralized"), tmp_path, padding_free=padding_free), []
    trainer.model.lm_head.register_forward_pre_hook(lambda _, args: seen.append(args[0].shape[1]))
    batch = _batch(trainer, range(4))
    trainer.concatenated_forward(trainer.model, batch)
    answers = int(batch["chosen_attention_mask"].sum() + batch["rejected_attention_mask"].sum())
    prompts = int(batch["prompt_attention_mask"].sum())
    assert seen == [answers if padding_free is None else 2 * prompts + answers]


def test_a_batch_of_filler_pairs_scores_nothing(tmp_path):
    trainer = _trainer(_gpt_oss("neutralized"), tmp_path)
    out = trainer.concatenated_forward(trainer.model, _batch(trainer, range(4)), real_pairs=0)
    assert all(not value.any() for value in out.values())


def test_gradient_checkpointing_trains_the_shared_step(tmp_path):
    model = _gpt_oss("neutralized")
    plain = _trainer(model, tmp_path)
    checkpointed = _trainer(model, tmp_path, gradient_checkpointing=True)
    checkpointed.model.gradient_checkpointing_enable({"use_reentrant": False})
    for trainer in (checkpointed, plain):
        trainer.model.train()
    _assert_same_step(_step(checkpointed), _step(plain))


def test_sharing_adds_no_attention_call(tmp_path, kernel_calls):
    trainer = _trainer(_gpt_oss("neutralized"), tmp_path)
    batch = _batch(trainer, range(4))
    trainer.concatenated_forward(trainer.model, batch)
    prompt, chosen, rejected = (
        batch[f"{side}_attention_mask"].sum(dim=1) for side in ("prompt", "chosen", "rejected")
    )
    queries = int((prompt + chosen + rejected + 1).sum())
    windowed = [call for call in kernel_calls if call["window"][0] is not None]
    full = [call for call in kernel_calls if call["window"][0] is None]
    assert len(kernel_calls) == 4 and len(windowed) == len(full) == 2
    assert {call["queries"] for call in kernel_calls} == {queries}
    assert {call["keys"] for call in full} == {int((2 * prompt + chosen + rejected).sum())}
    assert {call["keys"] for call in windowed} == {queries + int((prompt - 1).clamp(max=WINDOW - 1).sum())}


def test_the_partial_floor_binds_on_some_rejected_tokens_only(tmp_path):
    """The clipped cells above compare a margin gradient on both sides only if this holds."""
    trainer = _trainer(_gpt_oss("neutralized"), tmp_path, **CLIPS["partial_floor"])
    clip, seen = type(trainer.objective).clip_log_probs, {}

    def recording(objective, logps, mask, is_chosen, cp_config=None):
        clipped = clip(objective, logps, mask, is_chosen, cp_config)
        for side, rows in (("chosen", mask & is_chosen), ("rejected", mask & ~is_chosen)):
            seen[side] = (clipped != logps)[rows].float().mean().item()
        return clipped

    trainer.objective = SimpleNamespace(
        clip_log_probs=lambda *args: recording(trainer_objective, *args),
        margin_loss=(trainer_objective := trainer.objective).margin_loss,
        chosen_sft_ratio=trainer_objective.chosen_sft_ratio,
    )
    out = trainer.concatenated_forward(trainer.model, _batch(trainer, range(4)))
    losses, _, _ = trainer_objective.margin_loss(out["chosen_logps"], out["rejected_logps"], 0.4)
    assert 0 < seen["chosen"] < 1 and 0 < seen["rejected"] < 1 and losses.max() > 0


class _StepGradients(TrainerCallback):
    """The accumulated gradient each optimizer step is about to take."""

    def __init__(self):
        self.steps = []

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        self.steps.append(_gradients(model))


def test_two_accumulated_micro_batches_step_alike(tmp_path):
    model, runs = _gpt_oss("neutralized"), []
    for padding_free in (None, True, False):
        trainer = _trainer(
            model,
            tmp_path,
            padding_free=padding_free,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=2,
            max_steps=2,
            learning_rate=1e-2,
            optim="sgd",
            logging_steps=1,
            save_strategy="no",
            train_sampling_strategy="sequential",
            **CLIPS["partial_floor"],
        )
        trainer.add_callback(recorder := _StepGradients())
        trainer.train()
        logs = [entry for entry in trainer.state.log_history if "logps/chosen" in entry]
        runs.append((recorder.steps, logs))
    *unpadded, (padded_grads, padded_logs) = runs
    for grads, logs in unpadded:
        assert len(grads) == len(padded_grads) == len(logs) == len(padded_logs) == 2
        for step, padded_step in zip(grads, padded_grads, strict=True):
            _assert_same_gradients(step, padded_step)
        for entry, padded_entry in zip(logs, padded_logs, strict=True):
            assert entry.keys() == padded_entry.keys()
            for name in entry:
                if name == "loss" or "/" in name or name == "grad_norm":
                    assert entry[name] == pytest.approx(padded_entry[name], rel=1e-5, abs=1e-5), name


@torch.no_grad()
def test_evaluation_leaves_the_filler_pairs_out_alike(tmp_path, monkeypatch):
    monkeypatch.setattr(SMPOTrainer, "eval_split_rows", lambda self, rows: rows - 1)
    model, results = _gpt_oss("neutralized"), []
    for padding_free in (None, False):
        trainer = _trainer(model, tmp_path, padding_free=padding_free)
        loss, metrics, _ = trainer.get_batch_loss_metrics(trainer.model, _batch(trainer, range(4)), train_eval="eval")
        results.append({"loss": loss, **metrics})
    for name, value in results[1].items():
        assert float(results[0][name]) == pytest.approx(float(value), rel=VALUE_TOL, abs=VALUE_TOL), name


def test_the_benchmark_records_the_padded_batch(tmp_path):
    """The reference kit digests the batch ``training_step`` receives, so the layout must be built after it and leave
    it as it came."""
    model = _gpt_oss("neutralized")
    flat, padded = _trainer(model, tmp_path), _trainer(model, tmp_path, padding_free=False)
    batch, expected = _batch(flat, range(4)), _batch(padded, range(4))
    flat.get_batch_loss_metrics(flat.model, batch)
    assert batch.keys() == expected.keys()
    for record in (batch_digest, layout_digest, count_batch):
        assert record(batch) == record(expected)


def test_a_shared_prompt_counts_once_per_answer_toward_expert_load(tmp_path):
    model, loads = _gpt_oss("neutralized"), []
    for padding_free in (None, True):
        trainer = _trainer(model, tmp_path, padding_free=padding_free)
        callback = MoEMetricsCallback(topk=model.config.num_experts_per_tok, enable_router_logits=True)
        trainer.model.train()
        callback.on_train_begin(trainer.args, trainer.state, trainer.control, model=trainer.model)
        trainer.concatenated_forward(trainer.model, _batch(trainer, range(4)))
        loads.append(torch.stack(callback._counters))
    assert loads[0].any() and torch.equal(*loads)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"is_vlm": True}, "image placeholders"),
        ({"cp_size": 2}, "fixed-length rows"),
        ({"pp_size": 2}, "fixed-length rows"),
        ({"tp_size": 2}, "unverified"),
        ({"torch_compile": True}, "torch_compile"),
        ({"neftune_noise_alpha": 5.0}, "neftune_noise_alpha"),
        ({"data_collator": _RightPaddedPrompts(pad_token_id=0)}, "pad prompts on the left"),
        ({"attn": "sdpa"}, "varlen attention kernel"),
        ({"attn": "eager"}, "varlen attention kernel"),
        ({"model_type": "gpt_neo"}, "not measured"),
        ({"family": "lfm2_moe"}, "kept apart by kernels"),
        ({"remote": True}, "not measured"),
        ({"family": "deepseek_v4"}, "index in its row"),
        ({"scale_start": 64, "max_length": 65}, "index in its row"),
        ({"scale_start": 64, "max_length": None}, "index in its row"),
        ({"scale_start": 64, "max_length": 64}, None),
        ({"balanced": True}, None),  # the router bias update counts trained tokens only
        ({}, None),
    ],
)
def test_an_unverified_run_stays_padded(change, reason):
    family = {**TINY_DENSE_FAMILIES, **TINY_MOE_FAMILIES}[change.get("family", "qwen3")]
    model = tiny_family_model(family)
    if change.get("remote"):
        model.__class__ = type("Remote", (type(model),), {"__module__": "transformers_modules.org.modeling"})
    model.config._attn_implementation = change.get("attn", FA4)
    model.config.model_type = change.get("model_type", model.config.model_type)
    if start := change.get("scale_start"):
        scale = {"llama_4_scaling_beta": 0.1, "original_max_position_embeddings": start}
        model.config.rope_parameters = {**model.config.rope_parameters, **scale}
    if change.get("balanced"):
        model.model.layers[0].balancing_biases = model.model.layers[0].expert_load_counter = None
    layout = SimpleNamespace(
        **{"cp_size": 1, "pp_size": 1, "tp_size": 1, **{k: v for k, v in change.items() if "p_size" in k}}
    )
    args = SimpleNamespace(
        torch_compile=change.get("torch_compile", False),
        neftune_noise_alpha=change.get("neftune_noise_alpha"),
        max_length=change.get("max_length", MAX_LENGTH),
    )
    refusal = find_flattening_refusal(
        model, args, layout, is_vlm=change.get("is_vlm", False), data_collator=change.get("data_collator")
    )
    assert refusal is None if reason is None else reason in refusal


def test_rank_zero_logs_the_choice(tmp_path, caplog):
    model = _gpt_oss("neutralized")
    with caplog.at_level(logging.INFO, logger="halo.trainers.preference.pair_rows"):
        _trainer(model, tmp_path)
        _trainer(model, tmp_path, "eager")
    assert "flattens each batch" in caplog.text and "each pair's prompt once" in caplog.text
    assert "forwards padded batches: padding_free requires" in caplog.text


def _gemma4(head_dims: str):
    """Gemma 4's sliding heads as wide as FlexAttention runs, its global heads either as narrow or as the release's,
    past FlashAttention's widest; a window under the rows' lengths."""
    torch.manual_seed(1234)
    overrides = {"vocab_size": VOCAB, "sliding_window": WINDOW, "initializer_range": 0.1}
    if head_dims == "wide_global":
        overrides |= {"head_dim": 32, "global_head_dim": 2 * FLASH_MAX_HEAD_DIM}
    return tiny_family_model(TINY_GEMMA4_TEXT_FLEX_FAMILY, overrides=overrides)


@pytest.mark.parametrize("head_dims", ["narrow", "wide_global"])
def test_gemma4_on_flex_sliding_trains_the_padded_step_without_padding(tmp_path, head_dims):
    """The flattened row runs every layer on the flex-sliding kernels, the padded rows (one tile or less) on SDPA."""
    model = _gemma4(head_dims)
    with flex_sliding_kernels_on_cpu() as calls:
        flat = _trainer(model, tmp_path, SDPA_FLEX_SLIDING, padding_free=True)
        padded = _trainer(model, tmp_path, SDPA_FLEX_SLIDING, padding_free=False)
        assert flat._flattens_rows and not padded._flattens_rows
        layout = SimpleNamespace(cp_size=1, pp_size=1, tp_size=1)
        args = SimpleNamespace(torch_compile=False, neftune_noise_alpha=None, max_length=MAX_LENGTH)
        refusal = find_flattening_refusal(flat.model, args, layout, is_vlm=False, data_collator=None)
        assert "varlen attention kernel" in refusal, "premise: a trainer not verified on flex-sliding stays padded"
        on_padded = _step(padded)
        assert not calls
        on_flat = _step(flat)
    on_eager = _step(_trainer(model, tmp_path, "eager", padding_free=False))
    layers = model.config.layer_types
    flex = len(layers) if head_dims == "narrow" else layers.count("sliding_attention")
    assert len(calls) == flex, "premise: the flex layers of the flattened row ran FlexAttention"
    _assert_same_step(on_flat, on_padded)
    _assert_same_step(on_flat, on_eager)
    _assert_same_step(on_padded, on_eager)


@contextmanager
def _varlen_kernel_on_cpu(budget: int) -> Iterator[list[int]]:
    """The mem-efficient kernel's stand-in under a matmul budget of ``budget`` bytes; yields each call's mask type."""
    mask_types: list[int] = []

    def forward(*args, **kwargs):
        mask_types.append(args[9])
        return efficient_attention_forward(*args, **kwargs)

    with (
        mock.patch.object(sdpa_flex_sliding, "MATMUL_GLOBAL_BUDGET_BYTES", budget),
        mock.patch.object(torch.ops.aten, "_efficient_attention_forward", forward),
        mock.patch.object(torch.ops.aten, "_efficient_attention_backward", efficient_attention_backward),
    ):
        yield mask_types


@pytest.mark.parametrize(
    ("head_dims", "budget"),
    [("narrow", None), ("wide_global", None), ("wide_global", 0)],
    ids=["narrow", "wide_global_matmul", "wide_global_varlen"],
)
def test_gemma4_on_flex_sliding_shares_prompts_and_trains_the_padded_step(tmp_path, head_dims, budget):
    """Each prompt forwarded once: the sliding layers on FlexAttention over each answer's gathered path, the wide
    global layers on matmul attention under its bounds or, past the budget, the mem-efficient kernel per answer."""
    model = _gemma4(head_dims)
    budget = sdpa_flex_sliding.MATMUL_GLOBAL_BUDGET_BYTES if budget is None else budget
    with flex_sliding_kernels_on_cpu() as calls, _varlen_kernel_on_cpu(budget) as mask_types:
        shared = _trainer(model, tmp_path, SDPA_FLEX_SLIDING)
        flat = _trainer(model, tmp_path, SDPA_FLEX_SLIDING, padding_free=True)
        assert shared._shares_prompts and flat._flattens_rows and not flat._shares_prompts
        on_shared = _step(shared)
        shared_calls, shared_types = len(calls), list(mask_types)
        on_flat = _step(flat)
    on_padded = _step(_trainer(model, tmp_path, "eager", padding_free=False))
    layers = model.config.layer_types
    globals_ = layers.count("full_attention")
    assert shared_calls == (len(layers) if head_dims == "narrow" else len(layers) - globals_)
    varlen = head_dims == "wide_global" and budget == 0
    # One call per global layer and step: nothing is checkpointed.
    assert shared_types == ([2] * globals_ if varlen else []), "premise: the bottom-right kernel ran"
    assert mask_types[len(shared_types) :] == ([1] * globals_ if varlen else [])
    _assert_same_step(on_shared, on_flat)
    _assert_same_step(on_shared, on_padded)


def test_gemma4_shares_prompts_on_flex_sliding_only(tmp_path, caplog):
    model = _gemma4("narrow")
    with caplog.at_level(logging.INFO, logger="halo.trainers.preference.pair_rows"):
        trainer = _trainer(model, tmp_path)
    assert (trainer._flattens_rows, trainer._shares_prompts) == (True, False)
    assert (
        f"prompt with both answers: tree packing is verified on ['{SDPA_FLEX_SLIDING}'] for model_type='gemma4_text'"
        in caplog.text
    )


# Pair lengths (prompt, chosen, rejected) per rank, before the EOS each answer gains. Every rank holds two pairs or more.
SPREADS = {
    "uneven": None,  # the pairs above
    "one_long_pair": [(MAX_PROMPT, 19, 19), *[(2, 2, 2)] * 7],
    "a_rank_moves_every_pair_away": [*[(2, 3, 2)] * 2, (MAX_PROMPT, 19, 19), (20, 19, 19), *[(4, 3, 5)] * 4],
    "equal": [(6, 5, 7)] * 8,
}


def _spread(name: str) -> list[dict[str, str]]:
    if SPREADS[name] is None:
        return _pairs()
    generator = torch.Generator().manual_seed(1)
    sides = ("prompt", "chosen", "rejected")
    pairs = [{side: _words(generator, n) for side, n in zip(sides, row, strict=True)} for row in SPREADS[name]]
    return [{**pair, "prompt": pair["prompt"] + " "} for pair in pairs]


def _rank_mean(grads: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The gradients as the trainer averages them, names agreed with every rank."""
    for grad in grads.values():
        dist.all_reduce(grad)
        grad /= dist.get_world_size()
    return grads


def _on_every_rank(check, *args) -> None:
    """COLLECTIVE. Every rank raises what ``check`` raised on any, where a lone raise would leave its peers a closed
    connection to report."""
    failures: list[str | None] = [None] * dist.get_world_size()
    try:
        check(*args)
        failure = None
    except AssertionError as exc:
        failure = str(exc) or "assertion failed"
    dist.all_gather_object(failures, failure)
    assert not any(failures), failures


def _trainers(tmp_path, rank: int, **args) -> tuple[SMPOTrainer, SMPOTrainer]:
    """The trainer as it runs, and the same with every pair forwarded at home. The wrap that averages gradients needs a
    GPU mesh, so the callers average them."""
    pytest.MonkeyPatch().setattr(SMPOTrainer, "_apply_dp_fsdp2", lambda *args, **kwargs: None)
    model = _gpt_oss("neutralized")
    moving, staying = (_trainer(model, f"{tmp_path}/{rank}{name}", **args) for name in ("moving", "staying"))
    assert moving._moves_pairs
    staying._moves_pairs = False
    return moving, staying


@reference_kernel()
def _moved_step_rank(rank: int, tmp_path: str, per_rank: int) -> None:
    rows = range(rank * per_rank, (rank + 1) * per_rank)
    for clips in sorted(CLIPS):
        moving, staying = _trainers(tmp_path, rank, per_device_train_batch_size=per_rank, **CLIPS[clips])
        padded = _trainer(_gpt_oss("neutralized"), f"{tmp_path}/{rank}padded", "eager", **CLIPS[clips])
        for spread in SPREADS:
            dataset = moving._prepare_dataset(Dataset.from_list(_spread(spread)), _tokenizer(), moving.args, "train")
            steps, seen = [], []
            for trainer in (moving, staying, padded):
                trainer.model.zero_grad(set_to_none=True)
                trainer.train_dataset = dataset
                hook = trainer.model.model.layers[0].mlp.register_forward_pre_hook(
                    lambda _, args: seen.append(args[0].shape[:-1].numel())
                )
                values, grads = _step(trainer, rows)
                hook.remove()
                steps.append((values, _rank_mean(grads)))
            _on_every_rank(_assert_same_step, steps[0], steps[1])
            _on_every_rank(_assert_same_step, steps[0], steps[2], PADDED_VALUE_TOL)
            forwarded = torch.tensor(seen[:2])
            slowest, total = forwarded.clone(), forwarded.clone()
            dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
            dist.all_reduce(total)
            assert total[0] == total[1]
            # On four ranks the longest of the uneven pairs alone is nearly the slowest rank's load.
            stays = spread == "equal" or (spread == "uneven" and per_rank == 2)
            assert slowest[0] == slowest[1] if stays else slowest[0] <= 0.95 * slowest[1], (spread, slowest)


@pytest.mark.parametrize("ranks", [2, 4])
def test_a_pair_forwarded_elsewhere_trains_as_at_home(tmp_path, ranks):
    run_gloo_ranks(_moved_step_rank, ranks, str(tmp_path), 8 // ranks)


class _AverageGradients(TrainerCallback):
    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        _rank_mean({name: p.grad for name, p in model.named_parameters() if p.grad is not None})


@reference_kernel()
def _moved_training_rank(rank: int, tmp_path: str) -> None:
    runs = []
    args = {
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 2,
        "max_steps": 2,
        "learning_rate": 1e-2,
        "optim": "sgd",
        "max_grad_norm": 0.0,
        "logging_steps": 1,
        "save_strategy": "no",
        "train_sampling_strategy": "sequential",
        **CLIPS["partial_floor"],
    }
    moves, real = [], smpo_module.move_pairs
    pytest.MonkeyPatch().setattr(smpo_module, "move_pairs", lambda *call: moves.append(real(*call)) or moves[-1])
    for trainer in _trainers(tmp_path, rank, **args):
        # Both micro-batches of a step leave one rank with the longer pairs.
        trainer.train_dataset = trainer.train_dataset.select([2, 1, 0, 4, 5, 7, 3, 6])
        trainer.add_callback(_AverageGradients())
        trainer.add_callback(recorder := _StepGradients())
        trainer.train()
        logs = [entry for entry in trainer.state.log_history if "logps/chosen" in entry]
        runs.append((recorder.steps, logs))
    assert [moved is not None for _, moved in moves] == [True] * 4
    (moved_grads, moved_logs), (home_grads, home_logs) = runs
    assert len(moved_grads) == len(home_grads) == 2 and len(moved_logs) == len(home_logs)
    for moved, home in zip(moved_grads, home_grads, strict=True):
        _assert_same_gradients(moved, home)
    for moved, home in zip(moved_logs, home_logs, strict=True):
        assert moved.keys() == home.keys()
        # Not ``grad_norm``: these runs log it before the callback has averaged the gradients.
        for name in moved:
            if name == "loss" or "/" in name:
                assert moved[name] == pytest.approx(home[name], rel=1e-5, abs=1e-5), name


def test_moved_pairs_accumulate_and_log_alike(tmp_path):
    run_gloo_ranks(_moved_training_rank, 2, str(tmp_path))


def _recorded(collective, name: str, calls: list[tuple]):
    def call(*args, **kwargs):
        calls.append((name, args[0].shape))
        return collective(*args, **kwargs)

    return call


@reference_kernel()
def _collectives_rank(rank: int, tmp_path: str) -> None:
    """The ranks' collectives, forward and backward."""
    patch = pytest.MonkeyPatch()
    moving, _ = _trainers(tmp_path, rank)
    calls: list[tuple] = []
    for name in ("all_reduce", "all_gather_into_tensor"):
        patch.setattr(dist, name, _recorded(getattr(dist, name), name, calls))
    expected = {
        "uneven": ["all_gather_into_tensor"] * 2 + ["all_reduce"] * 2,
        "equal": ["all_gather_into_tensor"],
    }
    for spread, names in expected.items():
        dataset = moving._prepare_dataset(Dataset.from_list(_spread(spread)), _tokenizer(), moving.args, "train")
        moving.train_dataset = dataset
        batch = _batch(moving, range(rank * 4, rank * 4 + 4))
        calls.clear()
        loss, _, _ = moving.get_batch_loss_metrics(moving.model, batch)
        loss.backward()
        assert [name for name, _ in calls] == names
        everyone = [None] * dist.get_world_size()
        dist.all_gather_object(everyone, list(calls))
        assert everyone[0] == everyone[1]
        calls.clear()
        with torch.no_grad():
            moving.get_batch_loss_metrics(moving.model, batch, train_eval="eval")
        assert calls == []
    # A rank whose last batch is short joins the planning, and nobody moves, though the other rank has the longest pairs.
    moving.train_dataset = moving._prepare_dataset(Dataset.from_list(_pairs()), _tokenizer(), moving.args, "train")
    calls.clear()
    moving.get_batch_loss_metrics(moving.model, _batch(moving, [[2, 1, 5, 7], [6, 3, 0]][rank]))[0].backward()
    assert [name for name, _ in calls] == ["all_gather_into_tensor"]


def test_every_rank_makes_the_same_collective_calls(tmp_path):
    run_gloo_ranks(_collectives_rank, 2, str(tmp_path))


@reference_kernel()
def _forwarded_rank(rank: int, tmp_path: str) -> None:
    """What the model is given over all ranks, and the expert load the trainer logs from it."""
    seen, loads = [], []
    for trainer in _trainers(tmp_path, rank):
        callback = MoEMetricsCallback(topk=trainer.model.config.num_experts_per_tok, enable_router_logits=True)
        trainer.model.train()
        callback.on_train_begin(trainer.args, trainer.state, trainer.control, model=trainer.model)
        given = []
        trainer.model.register_forward_pre_hook(
            lambda _, args, kwargs, given=given: given.append(kwargs), with_kwargs=True
        )
        trainer.concatenated_forward(trainer.model, _batch(trainer, range(rank * 4, rank * 4 + 4)))
        tokens = [tuple(pair) for pair in torch.cat([given[0]["input_ids"], given[0]["position_ids"]]).T.tolist()]
        everyone = [None] * dist.get_world_size()
        dist.all_gather_object(everyone, tokens)
        seen.append(everyone)
        loads.append(torch.stack(callback._counters))
        dist.all_reduce(loads[-1])
    moved, home = seen
    assert moved != home
    assert sorted(sum(moved, [])) == sorted(sum(home, []))
    assert loads[0].any() and torch.equal(*loads)


def test_a_moved_token_keeps_its_position_and_expert_load(tmp_path):
    run_gloo_ranks(_forwarded_rank, 2, str(tmp_path))


def test_the_plan_takes_the_longest_pairs_first():
    assert plan_pairs([9, 8, 1, 1], 2) == [[0, 3], [1, 2]]
    assert plan_pairs([9, 1, 8, 1], 2) is None
    assert plan_pairs([9, 8, 1, 0], 2) is None
    plan = plan_pairs([50, 1, 1, 1, 1, 1, 1, 1], 4)
    assert plan is None or all(plan)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


@pytest.mark.parametrize(
    ("family", "built_as"), [("qwen3", "sdpa"), ("llama", "sdpa"), ("olmo3", "sdpa_flex_sliding")]
)
def test_joined_rows_share_prompts_on_varlen_where_the_config_asks_for_sdpa(tmp_path, monkeypatch, family, built_as):
    """The choice only: tree rows on the CPU stand-in run on FA4's reference kernel (the tests above), and the GPU job
    checks the switched step's signals against shipped."""
    torch.manual_seed(1234)
    model = tiny_family_model(
        {**TINY_DENSE_FAMILIES, **TINY_DENSE_ATTENTION_FAMILIES, **TINY_SLIDING_DENSE_FAMILIES}[family]
    )
    plain = _trainer(model, tmp_path / "sdpa", "sdpa")
    assert not plain._shares_prompts and plain.model.config._attn_implementation == "sdpa"
    patched = flash_here(monkeypatch)
    varlen = _trainer(model, tmp_path / "varlen", built_as)
    assert varlen._flattens_rows and varlen._shares_prompts
    assert effective_attn_implementation(varlen.model.config) == "flash_attention_2"
    assert patched and set(patched) == {"flash_attention_2"}


def test_padded_rows_keep_sdpa(tmp_path, monkeypatch):
    torch.manual_seed(1234)
    flash_here(monkeypatch)
    trainer = _trainer(tiny_family_model(TINY_DENSE_FAMILIES["qwen3"]), tmp_path, "sdpa", padding_free=False)
    assert not trainer._flattens_rows and trainer.model.config._attn_implementation == "sdpa"


def test_a_family_without_tree_attention_flattens_and_repeats_the_prompt(tmp_path, caplog, monkeypatch):
    monkeypatch.delitem(TREE_FAMILIES, "gemma4_text")
    model = tiny_family_model(TINY_MOE_FAMILIES["gemma4_text"])
    with caplog.at_level(logging.INFO, logger="halo.trainers.preference.pair_rows"):
        trainer = _trainer(model, tmp_path)
    assert (trainer._flattens_rows, trainer._shares_prompts) == (True, False)
    assert "prompt with both answers: tree packing is not available" in caplog.text


@pytest.mark.parametrize("attn", ["sdpa", "flash_attention_2"])
def test_gated_delta_hybrids_flatten_where_their_segment_kernels_are_installed(tmp_path, monkeypatch, attn):
    """Qwen3.5's gated-delta layers keep a flattened row's documents apart through the segment-aware kernels, so SMPO
    flattens it, as KTO does, and trains what the padded batch trains."""
    install_segment_kernel_stand_in(monkeypatch)
    if attn == "flash_attention_2":
        install_reference_flash(attn_implementation=attn)
    torch.manual_seed(1234)
    model = tiny_family_model(TINY_DENSE_FAMILIES["qwen3_5"]).double()
    flat = _trainer(model, f"{tmp_path}/flat", attn)
    padded = _trainer(model, f"{tmp_path}/padded", attn, padding_free=False)
    assert flat._flattens_rows and not padded._flattens_rows
    _assert_same_step(_step(flat), _step(padded))


@pytest.mark.parametrize("attn", ["sdpa", "flash_attention_2"])
def test_mamba_hybrids_flatten_where_their_segment_conv_is_installed(tmp_path, monkeypatch, attn):
    """Nemotron-H's Mamba layers keep a flattened row's documents apart through ``seq_idx``: the conv kernel reads it
    (a per-document torch conv on CPU) and Halo's scan runs per document, so SMPO flattens it and trains the padded
    step. A host without the conv kernel keeps its padded batches."""
    monkeypatch.setattr(segment_markers, "SEQ_IDX_CONV_BACKEND", ("stand-in", lambda: True))
    if attn == "flash_attention_2":
        install_reference_flash(attn_implementation=attn)
    torch.manual_seed(1234)
    model = tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"], overrides={"vocab_size": VOCAB}).float()
    flat = _trainer(model, f"{tmp_path}/flat", attn)
    padded = _trainer(model, f"{tmp_path}/padded", attn, padding_free=False)
    assert flat._flattens_rows and not padded._flattens_rows
    _assert_same_step(_step(flat), _step(padded))
    monkeypatch.setattr(segment_markers, "SEQ_IDX_CONV_BACKEND", ("stand-in", lambda: False))
    assert not _trainer(model, f"{tmp_path}/no_conv", attn)._flattens_rows


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
