#!/usr/bin/env python
"""A flattened SMPO batch trains what the padded one trains: loss, metrics and every gradient, on a tiny GPT-OSS over
FA4's call path with a plain-torch kernel. Eager attention on the padded batch is the reference independent of it."""

import copy
import logging
from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, TrainerCallback
from transformers import modeling_flash_attention_utils as flash_utils

from halo.configs.preference import SMPOConfig
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.attention.gpt_oss_sinks import neutralized_sink_value
from halo.trainers.preference.preference_rules import find_flattening_refusal
from halo.trainers.preference.smpo import SMPOTrainer
from scripts.benchmarks.reference.recording import batch_digest, count_batch, layout_digest
from tests.common.tiny_models import TINY_DENSE_FAMILIES, TINY_MOE_FAMILIES, tiny_family_model
from tests.common.trees import randomize_sinks, reference_varlen

FA4 = "flash_attention_4"
VOCAB = 1024
MAX_PROMPT, MAX_LENGTH = 24, 44
WINDOW = 6
# fp32 rounding of equal sums taken in another order; gradients relative to the largest entry of their own tensor.
VALUE_TOL = 2e-6
GRAD_TOL = 5e-5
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


@pytest.fixture(autouse=True)
def kernel_calls(monkeypatch) -> list[dict]:
    """Every attention call that reaches the stand-in for FA4's varlen kernel."""
    pytest.importorskip("flash_attn.cute")
    for name in ("_loaded_implementation", "_flash_fn", "_flash_varlen_fn", "_flash_with_kvcache_fn"):
        monkeypatch.setattr(flash_utils, name, getattr(flash_utils, name))
    flash_utils.lazy_import_flash_attention(FA4)
    calls: list[dict] = []
    monkeypatch.setattr(flash_utils, "_flash_varlen_fn", reference_varlen(calls))
    monkeypatch.setattr(flash_utils, "_flash_fn", None)
    return calls


def _trainer(model, tmp_path, attn_implementation: str = FA4, **args) -> SMPOTrainer:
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
        processing_class=_tokenizer(),
        train_dataset=Dataset.from_list(_pairs()),
        parallelism_config=ParallelismConfig(),
        is_vlm=False,
    )


def _batch(trainer: SMPOTrainer, rows: range) -> dict[str, torch.Tensor]:
    return trainer.data_collator([trainer.train_dataset[row] for row in rows])


def _gradients(model) -> dict[str, torch.Tensor]:
    return {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


def _step(trainer: SMPOTrainer, rows: range = range(4)):
    loss, metrics, rewards = trainer.get_batch_loss_metrics(trainer.model, _batch(trainer, rows))
    loss.backward()
    return {"loss": loss.detach(), "pair_rewards": rewards, **metrics}, _gradients(trainer.model)


def _assert_same_step(actual, expected) -> None:
    (values, grads), (expected_values, expected_grads) = actual, expected
    assert values.keys() == expected_values.keys() and {"logps/chosen", "logps/rejected"} < values.keys()
    for name, value in expected_values.items():
        gap = (torch.as_tensor(values[name]) - torch.as_tensor(value)).abs().max().item()
        assert gap <= VALUE_TOL * max(1.0, torch.as_tensor(value).abs().max().item()), (name, gap)
    _assert_same_gradients(grads, expected_grads)


def _assert_same_gradients(grads, expected) -> None:
    assert grads.keys() == expected.keys() and any(".mlp.experts." in name for name in grads)
    for name, grad in expected.items():
        gap = (grads[name] - grad).abs().max().item() / max(grad.abs().max().item(), 1e-12)
        assert gap <= GRAD_TOL, (name, gap)


@pytest.mark.parametrize("sinks", ["neutralized", "live"])
@pytest.mark.parametrize("clips", sorted(CLIPS))
def test_a_flattened_batch_trains_the_padded_step(tmp_path, clips, sinks):
    model = _gpt_oss(sinks)
    flat = _trainer(model, tmp_path, **CLIPS[clips])
    padded = _trainer(model, tmp_path, padding_free=False, **CLIPS[clips])
    eager = _trainer(model, tmp_path, "eager", **CLIPS[clips])
    assert (flat._flattens_rows, padded._flattens_rows, eager._flattens_rows) == (True, False, False)
    for rows in (range(4), range(4, 8)):
        for trainer in (flat, padded, eager):
            trainer.model.zero_grad(set_to_none=True)
        step = _step(flat, rows)
        _assert_same_step(step, _step(padded, rows))
        _assert_same_step(step, _step(eager, rows))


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
    for padding_free in (None, False):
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
    (grads, logs), (padded_grads, padded_logs) = runs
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


def test_no_padding_token_reaches_the_experts(tmp_path):
    trainer, seen = _trainer(_gpt_oss("neutralized"), tmp_path), []
    trainer.model.model.layers[0].mlp.register_forward_pre_hook(
        lambda _, args: seen.append(args[0].shape[:-1].numel())
    )
    batch = _batch(trainer, range(4))
    trainer.concatenated_forward(trainer.model, batch)
    prompt, chosen, rejected = (
        int(batch[f"{side}_attention_mask"].sum()) for side in ("prompt", "chosen", "rejected")
    )
    assert seen == [2 * prompt + chosen + rejected]


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"is_vlm": True}, "image placeholders"),
        ({"cp_size": 2}, "fixed-length rows"),
        ({"pp_size": 2}, "fixed-length rows"),
        ({"tp_size": 2}, "unverified"),
        ({"torch_compile": True}, "torch_compile"),
        ({"attn": "sdpa"}, "varlen attention kernel"),
        ({"attn": "eager"}, "varlen attention kernel"),
        ({"model_type": "gpt_neo"}, "not measured"),
        ({"family": "lfm2_moe"}, "kept apart by kernels"),
        ({"remote": True}, "not measured"),
        ({"row_positions": True}, "index in its row"),
        ({"balanced": True}, "counts padding tokens"),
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
    if change.get("row_positions"):
        model.config.rope_parameters = {**model.config.rope_parameters, "llama_4_scaling_beta": 0.1}
    if change.get("balanced"):
        model.model.layers[0].balancing_biases = model.model.layers[0].expert_load_counter = None
    layout = SimpleNamespace(
        **{"cp_size": 1, "pp_size": 1, "tp_size": 1, **{k: v for k, v in change.items() if "p_size" in k}}
    )
    refusal = find_flattening_refusal(
        model, layout, is_vlm=change.get("is_vlm", False), torch_compile=change.get("torch_compile", False)
    )
    assert refusal is None if reason is None else reason in refusal


def test_rank_zero_logs_the_choice(tmp_path, caplog):
    model = _gpt_oss("neutralized")
    with caplog.at_level(logging.INFO, logger="halo.trainers.preference.smpo"):
        _trainer(model, tmp_path)
        _trainer(model, tmp_path, "eager")
    assert "flattens each batch" in caplog.text and "forwards padded batches: padding_free requires" in caplog.text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
