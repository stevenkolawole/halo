#!/usr/bin/env python
"""Offline GRPO flattens the rows it would otherwise forward padded: the real trainer on CPU reference flash kernels
scores, trains and evaluates as its padded path does, and every run that cannot pack keeps its path."""

import logging
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import Mistral4Config, Mistral4ForCausalLM
from transformers import modeling_flash_attention_utils as flash_utils
from transformers.models.mistral4 import modeling_mistral4
from transformers.models.mistral4.modeling_mistral4 import get_llama_4_attn_scale

from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.attention.tree import install_tree_attention
from halo.trainers.grpo.offline import offline_rules
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.grpo.packed_forward import build_shared_prompt_rows
from tests.common.models import TINY_MISTRAL4_CONFIG
from tests.common.offline_grpo import make_offline_tokenizer, mixed_length_groups, offline_grpo_config
from tests.common.packed_flash_varlen import install_reference_flash, set_attn_implementation
from tests.common.tiny_models import TINY_DENSE_FAMILIES, TINY_MOE_FAMILIES, tiny_family_model

FA2, FA4 = "flash_attention_2", "flash_attention_4"
FAMILIES = {"qwen3": TINY_DENSE_FAMILIES["qwen3"], "gpt_oss": TINY_MOE_FAMILIES["gpt_oss"]}
# (prompt, completion) lengths: a one-token prompt, an empty completion and both together.
ROW_LENGTHS = ((9, 4), (1, 7), (5, 0), (1, 0), (3, 1))
# Mistral 4's llama-4 query scale steps every this many positions in these tests, so each row crosses several steps.
SCALE_STEP = 4
# The release's text config (mistralai/Mistral-Small-4-119B-2603 at a11f36be) cut to 12 layers, as the timing copy is,
# with 8 experts of width 64 and a 512-token vocabulary so a CPU forwards it. Attention and rope are the release's.
RELEASE_12_LAYERS = {
    "hidden_size": 4096,
    "num_hidden_layers": 12,
    "num_attention_heads": 32,
    "num_key_value_heads": 32,
    "head_dim": 128,
    "q_lora_rank": 1024,
    "kv_lora_rank": 256,
    "qk_nope_head_dim": 64,
    "qk_rope_head_dim": 64,
    "qk_head_dim": 128,
    "v_head_dim": 128,
    "rope_interleave": True,
    "max_position_embeddings": 1048576,
    "rope_parameters": {
        "rope_type": "yarn",
        "rope_theta": 10000.0,
        "factor": 128.0,
        "original_max_position_embeddings": 8192,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "llama_4_scaling_beta": 0.1,
    },
    "n_group": 1,
    "topk_group": 1,
    "first_k_dense_replace": 0,
    "n_shared_experts": 1,
    "norm_topk_prob": True,
    "routed_scaling_factor": 1.0,
    "rms_norm_eps": 1e-06,
    "hidden_act": "silu",
    "n_routed_experts": 8,
    "num_experts_per_tok": 4,
    "moe_intermediate_size": 64,
    "intermediate_size": 64,
    "vocab_size": 512,
    "pad_token_id": 0,
}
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
    # Tree attention, which Mistral 4's prompt sharing installs, replaces the module's registry.
    monkeypatch.setattr(modeling_mistral4, "ALL_ATTENTION_FUNCTIONS", modeling_mistral4.ALL_ATTENTION_FUNCTIONS)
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


def _batch(vocab: int, rows=ROW_LENGTHS) -> dict[str, torch.Tensor]:
    """``rows`` of ``(prompt, completion)`` lengths; rows of equal prompt length share one prompt."""
    generator = torch.Generator().manual_seed(1)
    prompts = {length: torch.randint(3, vocab, (length,), generator=generator).tolist() for length, _ in rows}
    features = [
        {
            "prompt_input_ids": prompts[prompt],
            "completion_input_ids": torch.randint(3, vocab, (completion,), generator=generator).tolist(),
            "group_id": index // 2,
            "group_size": 2,
            "advantage": 1.0 if index % 2 else -0.5,
        }
        for index, (prompt, completion) in enumerate(rows)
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
    ],
    ids=["dense_backend", "dora_head"],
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


def test_a_batch_of_one_row_keeps_its_path(tmp_path):
    assert not _trainer(tmp_path, _model(), batch_size=1)._packs_rows


def test_fa4_chunked_rows_run_alone_outside_llama_4_towers(tmp_path):
    assert not _trainer(tmp_path, _model(attn=FA4), use_chunked_grpo_logprobs=True)._packs_rows


def test_a_routed_experts_model_outside_llama_4_towers_stays_padded():
    refusal = offline_rules.find_row_packing_refusal(_model("gpt_oss"), resolve_head=lambda _model: None)
    assert "routed experts" in refusal


def test_mistral4_fa4_chunked_rows_pack_in_place_of_one_forward_per_row(tmp_path, monkeypatch):
    # No FA4 on a CPU: the warm-up's packed pass is a GPU test's to run.
    monkeypatch.setattr(OfflineGRPOTrainer, "_warm_packed_row_kernels", lambda self: None)
    model = _mistral4_model()
    set_attn_implementation(model.config, FA4)
    assert _trainer(tmp_path, model, use_chunked_grpo_logprobs=True)._packs_rows


def _mistral4_model():
    torch.manual_seed(0)
    rope = TINY_MISTRAL4_CONFIG["rope_parameters"] | {"original_max_position_embeddings": SCALE_STEP}
    model = tiny_family_model(
        TINY_MOE_FAMILIES["mistral4"], make_offline_tokenizer(), overrides={"rope_parameters": rope}
    )
    set_attn_implementation(model.float().config, FA2)
    return model


@pytest.mark.parametrize("formulation", ["prob_weighted", "reinforce"])
def test_mistral4_packed_rows_train_as_its_rows_forwarded_alone(tmp_path, formulation):
    trainer = _trainer(
        tmp_path,
        _mistral4_model(),
        use_chunked_grpo_logprobs=True,
        policy_gradient_formulation=formulation,
        loss_type="dapo",
        min_log_prob=-4.0,
    )
    assert trainer._packs_rows, "the premise: the llama-4 query scale no longer keeps Mistral 4 on the per-row path"
    batch = _batch(trainer.model.config.vocab_size)
    forwards = _recorded_forwards(trainer.model)
    alone_loss, alone = _loss_and_grads(trainer, batch, packed=False)
    per_row = len(forwards)
    packed_loss, packed = _loss_and_grads(trainer, batch, packed=True)
    real = int(batch["prompt_attention_mask"].sum() + batch["completion_attention_mask"].sum())
    assert per_row > 1 and all(shape[0] == 1 for shape, _ in forwards[:per_row]), "the per-row path is the reference"
    assert forwards[per_row:] == [((1, real + 1), False)]
    assert alone_loss.abs() > 1e-4
    torch.testing.assert_close(packed_loss, alone_loss, rtol=1e-5, atol=1e-7)
    assert packed.keys() == alone.keys() and any(grad.abs().max() > 1e-4 for grad in alone.values())
    for name, grad in alone.items():
        torch.testing.assert_close(
            packed[name], grad, rtol=1e-3, atol=1e-6, msg=lambda text, name=name: f"{name}: {text}"
        )


@pytest.mark.parametrize("scale_step", [8192, SCALE_STEP], ids=["release_rope", "scale_steps_inside_each_row"])
def test_mistral4_packed_logits_equal_each_row_forwarded_alone_on_the_12_layer_config(scale_step):
    rope = RELEASE_12_LAYERS["rope_parameters"] | {"original_max_position_embeddings": scale_step}
    torch.manual_seed(0)
    model = Mistral4ForCausalLM(Mistral4Config(**RELEASE_12_LAYERS | {"rope_parameters": rope})).float().eval()
    set_attn_implementation(model.config, FA2)
    lengths = (23, 9, 31)
    generator = torch.Generator().manual_seed(2)
    rows = [torch.randint(1, RELEASE_12_LAYERS["vocab_size"], (length,), generator=generator) for length in lengths]
    restarted = torch.cat([torch.arange(length) for length in lengths])
    if scale_step == SCALE_STEP:  # the scale differs between restarted and running positions, so the check has teeth
        running = torch.arange(sum(lengths))
        assert not torch.equal(
            get_llama_4_attn_scale(restarted[None], 0.1, scale_step),
            get_llama_4_attn_scale(running[None], 0.1, scale_step),
        )
    with torch.no_grad():
        alone = [model(input_ids=row[None], position_ids=torch.arange(len(row))[None]).logits[0] for row in rows]
        packed = model(input_ids=torch.cat(rows)[None], position_ids=restarted[None]).logits[0]
        if scale_step == SCALE_STEP:
            # Rope is relative, so the last row shifted to where running positions would put it changes its logits
            # through the query scale alone: the scale is live, and restarting positions is what keeps it.
            shifted = torch.arange(lengths[-1]) + sum(lengths[:-1])
            moved = model(input_ids=rows[-1][None], position_ids=shifted[None]).logits[0]
            assert (moved - alone[-1]).abs().max() > 1e-3, "the query scale must be live"
    for index, part in enumerate(packed.split(lengths)):
        torch.testing.assert_close(
            part, alone[index], rtol=1e-5, atol=1e-5, msg=lambda text, index=index: f"row {index}: {text}"
        )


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


# Two groups whose rows share a prompt (one with an empty completion, which keeps its own copy) and a lone row.
SHARED_ROWS = ((9, 4), (9, 7), (9, 3), (5, 2), (5, 0), (5, 6), (1, 3))


@pytest.mark.parametrize("formulation", ["prob_weighted", "reinforce"])
def test_mistral4_rows_reading_one_copy_of_their_prompt_train_as_forwarded_alone(tmp_path, formulation):
    trainer = _trainer(
        tmp_path,
        _mistral4_model(),
        batch_size=len(SHARED_ROWS),
        use_chunked_grpo_logprobs=True,
        policy_gradient_formulation=formulation,
        loss_type="dapo",
        min_log_prob=-4.0,
    )
    assert trainer._packs_rows and trainer._shares_prompts, "the premise: Mistral 4 shares prompts by itself"
    batch = _batch(trainer.model.config.vocab_size, SHARED_ROWS)
    forwards = _recorded_forwards(trainer.model)
    alone_loss, alone = _loss_and_grads(trainer, batch, packed=False)
    per_row = len(forwards)
    shared_loss, shared = _loss_and_grads(trainer, batch, packed=True)
    real = int(batch["prompt_attention_mask"].sum() + batch["completion_attention_mask"].sum())
    # Each row after its group's first drops all of its prompt but the last token: 2 rows of 8 and 1 of 4 here.
    assert forwards[per_row:] == [((1, real - 2 * 8 - 4), False)]
    torch.testing.assert_close(shared_loss, alone_loss, rtol=1e-5, atol=1e-7)
    assert shared.keys() == alone.keys() and any(grad.abs().max() > 1e-4 for grad in alone.values())
    for name, grad in alone.items():
        torch.testing.assert_close(
            shared[name], grad, rtol=1e-3, atol=1e-6, msg=lambda text, name=name: f"{name}: {text}"
        )


def test_mistral4_shared_prompt_logits_equal_each_row_forwarded_alone_on_the_12_layer_config():
    rope = RELEASE_12_LAYERS["rope_parameters"] | {"original_max_position_embeddings": SCALE_STEP}
    torch.manual_seed(0)
    model = Mistral4ForCausalLM(Mistral4Config(**RELEASE_12_LAYERS | {"rope_parameters": rope})).float().eval()
    set_attn_implementation(model.config, FA2)
    install_tree_attention(model, "gather")
    generator = torch.Generator().manual_seed(2)
    prompt = torch.randint(1, RELEASE_12_LAYERS["vocab_size"], (13,), generator=generator)
    rows = [torch.cat([prompt, torch.randint(1, 512, (length,), generator=generator)]) for length in (6, 11, 4)]
    widths = [6, 11, 4]
    shared = build_shared_prompt_rows(rows, widths, [13] * 3, [[0, 1, 2]], sliding_window=None)
    assert shared.rows.input_ids.size(1) == 13 + 6 + (1 + 11) + (1 + 4), (
        "each later row starts at the prompt's last token"
    )
    with torch.no_grad():
        alone = [
            model(input_ids=row[None]).logits[0, -1 - width : -1] for row, width in zip(rows, widths, strict=True)
        ]
        logits = model(
            input_ids=shared.rows.input_ids, position_ids=shared.rows.position_ids, **shared.rows.kwargs
        ).logits[0, shared.rows.hidden_index]
    for index, part in enumerate(logits.split(widths)):
        torch.testing.assert_close(
            part, alone[index], rtol=1e-5, atol=1e-5, msg=lambda text, index=index: f"row {index}: {text}"
        )
    assert shared.prompt_weights[:12].tolist() == [3] * 12


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
