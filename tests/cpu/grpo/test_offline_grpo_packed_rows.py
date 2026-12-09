#!/usr/bin/env python
"""Offline GRPO flattens the rows it would otherwise forward padded: the real trainer on CPU reference flash kernels
scores, trains and evaluates as its padded path does, and every run that cannot pack keeps its path."""

import logging
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import modeling_flash_attention_utils as flash_utils

from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.segment_markers import segment_markers_for
from halo.trainers.grpo import logprob_scoring
from halo.trainers.grpo.logprob_scoring import dense_row_spans, joined_row_spans
from halo.trainers.grpo.offline import offline_rules
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.offline_grpo import make_offline_tokenizer, mixed_length_groups, offline_grpo_config
from tests.common.packed_flash_varlen import count_derivations, install_reference_flash, set_attn_implementation
from tests.common.tiny_models import TINY_DENSE_FAMILIES, TINY_MOE_FAMILIES, tiny_family_model

FA2, FA4 = "flash_attention_2", "flash_attention_4"
FAMILIES = {
    "qwen3": TINY_DENSE_FAMILIES["qwen3"],
    "muse_glimmer": TINY_DENSE_FAMILIES["muse_glimmer"],
    "gpt_oss": TINY_MOE_FAMILIES["gpt_oss"],
}
# (prompt, completion) lengths: a one-token prompt, an empty completion and both together.
ROW_LENGTHS = ((9, 4), (1, 7), (5, 0), (1, 0), (3, 1))
_FLASH_STATE = (
    "_loaded_implementation",
    "_flash_fn",
    "_flash_varlen_fn",
    "_flash_with_kvcache_fn",
    "_pad_fn",
    "_unpad_fn",
    "_process_flash_kwargs_fn",
    "_is_packed_sequence",
    "_prepare_from_posids",
    "_upad_input",
)


@pytest.fixture(autouse=True)
def _reference_flash(monkeypatch):
    for name in _FLASH_STATE:
        monkeypatch.setattr(flash_utils, name, getattr(flash_utils, name))
    install_reference_flash(attn_implementation=FA2)
    # The padded path unpads through these, which the reference kernels leave unset.
    flash_utils._pad_fn, flash_utils._unpad_fn = flash_utils._pad_input, flash_utils._unpad_input


def _model(family: str = "qwen3", attn: str = FA2):
    torch.manual_seed(0)
    model = tiny_family_model(FAMILIES[family], make_offline_tokenizer()).float()
    set_attn_implementation(model.config, attn)
    return model


def _trainer(tmp_path, model, *, batch_size: int = 2, evaluation=None, **overrides) -> OfflineGRPOTrainer:
    fields = {
        "steps": 2,
        "save_steps": 2,
        "seed": 0,
        "kl_beta": 0.0,
        "sequence_length": 64,
        "evaluate": evaluation is not None,
        "save": False,
        "per_device_train_batch_size": batch_size,
        "gradient_checkpointing": False,
        "use_chunked_grpo_logprobs": False,
        "use_cpu": True,
        "bf16": False,
    }
    return OfflineGRPOTrainer(
        model=model,
        args=offline_grpo_config(str(tmp_path), **(fields | overrides)),
        train_dataset=mixed_length_groups(8),
        eval_dataset=evaluation,
        processing_class=make_offline_tokenizer(),
        parallelism_config=ParallelismConfig(),
        moe_balancing="none",
        resume_checkpoint=None,
    )


def _batch(vocab: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    features = [
        {
            "prompt_input_ids": torch.randint(3, vocab, (prompt,), generator=generator).tolist(),
            "completion_input_ids": torch.randint(3, vocab, (completion,), generator=generator).tolist(),
            "group_id": index // 2,
            "group_size": 2,
            "advantage": 1.0 if index % 2 else -0.5,
        }
        for index, (prompt, completion) in enumerate(ROW_LENGTHS)
    ]
    return OfflineGRPODataCollatorWithPadding(pad_token_id=0)(features)


def _recorded_forwards(model) -> list[tuple[tuple[int, ...], bool]]:
    """``(shape of input_ids, whether a mask came with them)`` of every backbone forward from here on."""
    forwards = []
    model.base_model.register_forward_pre_hook(
        lambda _module, _args, kwargs: forwards.append(
            (tuple(kwargs["input_ids"].shape), kwargs.get("attention_mask") is not None)
        ),
        with_kwargs=True,
    )
    return forwards


def _loss_and_grads(trainer, batch, *, packed: bool):
    trainer._packs_rows = packed
    model = trainer.model.train()
    model.zero_grad(set_to_none=True)
    loss = trainer.compute_loss(model, batch, num_items_in_batch=torch.tensor(5.0))
    loss.backward()
    return loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("formulation", ["prob_weighted", "reinforce"])
@pytest.mark.parametrize("chunked", [False, True], ids=["full_logits", "chunked"])
def test_the_packed_loss_and_gradients_equal_the_padded_ones(tmp_path, chunked, formulation):
    trainer = _trainer(
        tmp_path,
        _model(),
        use_chunked_grpo_logprobs=chunked,
        policy_gradient_formulation=formulation,
        loss_type="dapo",
        min_log_prob=-4.0,
    )
    assert trainer._packs_rows, "the premise: the trainer packs by itself"
    batch = _batch(trainer.model.config.vocab_size)
    forwards = _recorded_forwards(trainer.model)
    padded_loss, padded = _loss_and_grads(trainer, batch, packed=False)
    packed_loss, packed = _loss_and_grads(trainer, batch, packed=True)
    real = int(batch["prompt_attention_mask"].sum() + batch["completion_attention_mask"].sum())
    width = batch["prompt_input_ids"].size(1) + batch["completion_input_ids"].size(1)
    # The one-token row with no completion takes one neighbour, so its next-token shift leaves a position.
    assert forwards == [((len(ROW_LENGTHS), width), True), ((1, real + 1), False)]
    assert padded_loss.abs() > 1e-4
    torch.testing.assert_close(packed_loss, padded_loss, rtol=1e-5, atol=1e-7)
    assert packed.keys() == padded.keys() and any(grad.abs().max() > 1e-4 for grad in padded.values())
    for name, grad in padded.items():
        torch.testing.assert_close(
            packed[name], grad, rtol=1e-3, atol=1e-6, msg=lambda text, name=name: f"{name}: {text}"
        )


@pytest.mark.parametrize("family", ["qwen3", "muse_glimmer"])
@pytest.mark.parametrize("checkpointing", [False, True], ids=["plain", "checkpointed"])
def test_a_packed_flash_step_hands_every_layer_the_varlen_set_and_trains_bitwise_as_before(
    tmp_path, monkeypatch, family, checkpointing
):
    """Without the set, every attention layer tests ``position_ids`` for packing and derives the set itself, each a
    host read, again in each checkpoint recompute."""
    trainer = _trainer(tmp_path, _model(family), use_chunked_grpo_logprobs=True, loss_type="dapo")
    assert trainer._packs_rows, "the premise: the trainer packs by itself"
    if checkpointing:
        trainer.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    batch = _batch(trainer.model.config.get_text_config().vocab_size)
    varlen_calls = []
    kernel = flash_utils._flash_varlen_fn
    monkeypatch.setattr(
        flash_utils, "_flash_varlen_fn", lambda *args, **kwargs: varlen_calls.append(1) or kernel(*args, **kwargs)
    )
    counts = count_derivations()
    loss, grads = _loss_and_grads(trainer, batch, packed=True)
    layers = trainer.model.config.get_text_config().num_hidden_layers
    assert counts == {"_is_packed_sequence": 0, "_prepare_from_posids": 0, "_upad_input": 0}
    assert len(varlen_calls) == layers * (2 if checkpointing else 1), "every layer, and every recompute"
    with monkeypatch.context() as before:
        before.setattr(logprob_scoring, "packed_row_markers", segment_markers_for)
        old_loss, old_grads = _loss_and_grads(trainer, batch, packed=True)
    assert counts["_is_packed_sequence"] == len(varlen_calls) - layers * (2 if checkpointing else 1)
    assert torch.equal(loss, old_loss)
    assert grads.keys() == old_grads.keys()
    assert all(torch.equal(grads[name], old_grads[name]) for name in grads)


def test_host_lengths_give_the_spans_the_mask_gives():
    batch = _batch(32)
    width = batch["completion_input_ids"].size(1)
    mask = torch.cat([batch["prompt_attention_mask"], batch["completion_attention_mask"]], dim=1)
    assert joined_row_spans(ROW_LENGTHS, batch["prompt_input_ids"].size(1)) == dense_row_spans(mask, width)
    with pytest.raises(ValueError, match="Row 1 has an empty"):
        joined_row_spans(((2, 1), (0, 0)), 2)


def test_bf16_logits_go_through_the_softmax_the_padded_path_uses(tmp_path):
    """Same dtype out of the scorer, so a checkpoint's reference scores keep their recorded precision."""
    trainer = _trainer(tmp_path, _model().to(torch.bfloat16))
    rows = trainer._joined_rows(_batch(trainer.model.config.vocab_size))
    settings = trainer._reference_settings()
    with torch.no_grad():
        packed = trainer._get_per_token_logps(trainer.model, *rows)
        trainer._packs_rows = False
        padded = trainer._get_per_token_logps(trainer.model, *rows)
    assert packed.dtype == padded.dtype == torch.bfloat16
    assert settings == trainer._reference_settings()


@pytest.mark.parametrize("chunked", [False, True], ids=["full_logits", "chunked"])
def test_the_construction_warm_up_runs_one_packed_pass_and_leaves_no_gradient(tmp_path, monkeypatch, chunked):
    trainer = _trainer(tmp_path, _model(), use_chunked_grpo_logprobs=chunked)
    forwards, grads = _recorded_forwards(trainer.model), []
    trainer.model.get_input_embeddings().weight.register_hook(lambda grad: grads.append(grad.shape))
    monkeypatch.setattr("halo.trainers.hidden_state_forward.barrier", lambda: None)
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "is_available", lambda: True)
        trainer._warm_packed_row_kernels()
    assert forwards == [((1, 16), False)]
    assert len(grads) == 1
    assert all(parameter.grad is None for parameter in trainer.model.parameters())


def test_a_run_with_a_reference_sweep_and_evaluation_forwards_no_padding(tmp_path):
    model = _model()
    forwards = _recorded_forwards(model)
    trainer = _trainer(tmp_path, model, evaluation=mixed_length_groups(2), kl_beta=0.1)
    swept = len(forwards)
    assert swept and trainer._packs_rows
    assert trainer.train().global_step == 2
    assert len(forwards) > swept + 2, "the steps and their evaluations forward too"
    assert all(shape[0] == 1 and not masked for shape, masked in forwards), forwards


def test_a_packed_sweep_stores_the_padded_sweeps_scores(tmp_path, monkeypatch):
    packed = _trainer(tmp_path / "packed", _model(), kl_beta=0.1)
    monkeypatch.setattr(OfflineGRPOTrainer, "_configure_row_packing", lambda self: None)
    padded = _trainer(tmp_path / "padded", _model(), kl_beta=0.1)
    assert packed._packs_rows and not padded._packs_rows
    got, want = (t._reference_storage_by_split["training"].values for t in (packed, padded))
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)


def test_a_reference_on_a_dense_backend_is_forwarded_padded(tmp_path):
    trainer = _trainer(tmp_path, _model())
    reference = _model(attn="sdpa").eval()
    forwards = _recorded_forwards(reference)
    with torch.no_grad():
        trainer._get_per_token_logps(reference, *trainer._joined_rows(_batch(reference.config.vocab_size)))
    assert [masked for _shape, masked in forwards] == [True]


def _dora_head_model():
    return get_peft_model(
        _model(), LoraConfig(r=2, target_modules=["q_proj", "lm_head"], use_dora=True, task_type="CAUSAL_LM")
    )


@pytest.mark.parametrize(
    ("build", "reason"),
    [
        (lambda: _model(attn="sdpa"), "attn_implementation='sdpa'"),
        (_dora_head_model, "DoRA"),
        (lambda: _model("gpt_oss"), "routed experts"),
    ],
    ids=["dense_backend", "dora_head", "experts"],
)
def test_a_run_that_cannot_pack_stays_padded_and_says_why(tmp_path, caplog, build, reason):
    with caplog.at_level(logging.INFO, logger="halo.trainers.grpo.offline.trainer"):
        trainer = _trainer(tmp_path, build())
    assert not trainer._packs_rows
    told = [record.getMessage() for record in caplog.records if "cannot be packed" in record.getMessage()]
    assert len(told) == 1 and reason in told[0]
    assert trainer.train().global_step == 2


def test_a_family_never_measured_packed_stays_padded():
    config = SimpleNamespace(model_type="gpt_neo", _attn_implementation=FA2)
    refusal = offline_rules.find_row_packing_refusal(SimpleNamespace(config=config), resolve_head=lambda _model: None)
    assert "not measured" in refusal


@pytest.mark.parametrize(
    ("attn", "overrides"),
    [(FA2, {"batch_size": 1}), (FA4, {"use_chunked_grpo_logprobs": True})],
    ids=["batch_of_one", "fa4_chunked_rows_run_alone"],
)
def test_a_run_that_forwards_no_padding_keeps_its_path(tmp_path, attn, overrides):
    assert not _trainer(tmp_path, _model(attn=attn), **overrides)._packs_rows


@pytest.mark.parametrize(("cp", "pipeline"), [(True, None), (False, object())], ids=["cp", "pp"])
def test_context_and_pipeline_parallel_runs_keep_their_path(monkeypatch, cp, pipeline):
    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer.args = SimpleNamespace(per_device_train_batch_size=8)
    trainer.parallelism_config = SimpleNamespace(is_cp_mode=cp)
    trainer._pp_runner = pipeline
    trainer._use_chunked_grpo_logprobs = False
    trainer._is_vlm = False
    trainer._configure_row_packing()
    assert not trainer._packs_rows


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
