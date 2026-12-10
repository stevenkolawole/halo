#!/usr/bin/env python
"""A KTO batch without padding, its rows at home or dealt to the ranks with room, trains what TRL's padded batch trains:
loss, every metric and every gradient. GatedDeltaNet's segment-aware kernels need a GPU, so here a layer that gets their
markers runs each document on its own."""

import copy
import itertools

import pytest
import torch
import torch.distributed as dist
import transformers
from datasets import Dataset
from fla.ops.utils import prepare_chunk_indices
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration, masking_utils
from transformers import modeling_flash_attention_utils as flash_utils
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet
from trl import KTOConfig

from halo.distributed.parallelism_config import ParallelismConfig
from halo.models import segment_markers
from halo.models.attention.backend_setup import patch_transformers_packed_sequence_probe
from halo.models.attention.selection import effective_attn_implementation
from halo.models.kept_layers import DeviceMemory
from halo.trainers.preference import flat_kto
from halo.trainers.preference.flat_kto import move_kto_rows
from halo.trainers.preference.kto import DistributedKTOTrainer
from halo.trainers.preference.moved_pairs import plan_pairs
from halo.trainers.preference.reference_graphs import REFERENCE_GRAPHS_ENV
from tests.common.gloo import run_gloo_ranks
from tests.common.host_reads import HostCopy, HostReads
from tests.common.packed_flash_varlen import install_reference_flash, set_attn_implementation
from tests.common.tiny_models import (
    TINY_DENSE_FAMILIES,
    TINY_QWEN35_CONFIG,
    TINY_QWEN35_VISION_CONFIG,
    TinyFamily,
    _composite,
    tiny_family_model,
)
from tests.cpu.trainers.test_smpo_row_layouts import _assert_same_step, _gradients, _tokenizer

FA2, BATCH, MAX_LENGTH = "flash_attention_2", 4, 48
VALUE_TOL = 1e-5
# The class the Qwen3.5 checkpoints load in. The Trainer turns use_cache off on its outer config, not on the text one.
FAMILIES = TINY_DENSE_FAMILIES | {
    "qwen3_5_composite": TinyFamily(
        _composite(
            Qwen3_5Config,
            Qwen3_5ForConditionalGeneration,
            TINY_QWEN35_CONFIG | {"use_cache": True},
            TINY_QWEN35_VISION_CONFIG,
        )
    )
}
# (prompt, answer) words. The first batch holds the long rows, and one row is cut at MAX_LENGTH.
LENGTHS = ((30, 9), (20, 12), (44, 20), (25, 3), (2, 1), (4, 6), (3, 2), (5, 4))


@pytest.fixture(autouse=True)
def segment_kernels(monkeypatch) -> list[bool]:
    """Per gated delta layer call with markers, whether fla was handed its chunk table."""
    chunk_tables = []
    _install_segment_kernels(monkeypatch, chunk_tables)
    return chunk_tables


def _install_segment_kernels(patch, chunk_tables: list[bool] | None = None) -> None:
    forward = Qwen3_5GatedDeltaNet.forward

    def per_document(self, hidden_states, cache=None, attention_mask=None, seq_idx=None, cu_seq_lens_q=None, **kwargs):
        if cu_seq_lens_q is None:
            return forward(self, hidden_states, cache, attention_mask, **kwargs)
        assert seq_idx.shape == hidden_states.shape[:2]
        lengths = cu_seq_lens_q.diff().tolist()
        bounds = torch.tensor([0, *itertools.accumulate(lengths)], dtype=cu_seq_lens_q.dtype).as_subclass(HostCopy)
        expected = prepare_chunk_indices(bounds, segment_markers.GATED_DELTA_CHUNK_SIZE)
        given = kwargs.get("chunk_indices")
        assert given is None or torch.equal(given, expected), "fla would read another chunk table than its own"
        if chunk_tables is not None:
            chunk_tables.append(given is not None)
        documents = hidden_states.split(lengths, dim=1)
        return torch.cat([forward(self, document) for document in documents], dim=1)

    patch.setattr(Qwen3_5GatedDeltaNet, "forward", per_document)
    patch.setattr(segment_markers, "GDN_SEGMENT_AWARE_BACKENDS", (("stand-in", lambda: True),))


def _rows() -> list[dict]:
    generator = torch.Generator().manual_seed(3)

    def words(count):
        return " ".join(f"w{i}" for i in torch.randint(3, 15, (count,), generator=generator).tolist())

    return [
        {"prompt": words(prompt), "completion": " " + words(answer), "label": index % 3 != 0}
        for index, (prompt, answer) in enumerate(LENGTHS)
    ]


def _trainer(path, family: str = "qwen3_5", attn: str = "sdpa", **args) -> DistributedKTOTrainer:
    if attn == FA2:
        install_reference_flash(attn_implementation=FA2)
        flash_utils._pad_fn, flash_utils._unpad_fn = flash_utils._pad_input, flash_utils._unpad_input
    torch.manual_seed(1234)
    # In fp32 the recurrence's small parameters differ by its rounding, about 5e-5 of the largest gradient.
    reference = tiny_family_model(FAMILIES[family]).double()
    policy = copy.deepcopy(reference)
    generator = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for parameter in policy.parameters():
            parameter += 0.02 * torch.randn(parameter.shape, generator=generator)
    for model in (policy, reference):
        set_attn_implementation(model.config, attn)
    kept = args.pop("kept_layers_per_step", False)
    stored = args.get("precompute_ref_log_probs", False)
    defaults = {
        "per_device_train_batch_size": BATCH,
        "per_device_eval_batch_size": BATCH,
        "max_length": MAX_LENGTH,
        "gradient_checkpointing": False,
        "bf16": False,
        "use_cpu": True,
        "report_to": "none",
        "disable_tqdm": True,
    }
    return DistributedKTOTrainer(
        model=policy,
        ref_model=None if stored else reference,
        args=KTOConfig(output_dir=str(path), **(defaults | args)),
        train_dataset=Dataset.from_list(_rows()),
        processing_class=_tokenizer(),
        parallelism_config=ParallelismConfig(),
        kept_layers_per_step=kept,
    )


def _batch(trainer, rows) -> dict[str, torch.Tensor]:
    return trainer.data_collator([trainer.train_dataset[row] for row in rows])


def _step(trainer, batch):
    trainer.model.train()
    trainer.model.zero_grad(set_to_none=True)
    trainer._metrics["train"].clear()
    trainer._total_train_tokens = 0
    loss = trainer.compute_loss(trainer.model, batch)
    loss.backward()
    trainer._record_pending_metrics()
    metrics = {name: values[-1] for name, values in trainer._metrics["train"].items()}
    return {"loss": loss.detach(), **metrics}, _gradients(trainer.model)


def _flat_and_padded(trainer, batch):
    assert trainer._flattens_rows
    flat = _step(trainer, batch)
    trainer._flattens_rows = False
    padded = _step(trainer, batch)
    trainer._flattens_rows = True
    return flat, padded


@pytest.mark.parametrize("loss_type", ["kto", "apo_zero_unpaired"])
@pytest.mark.parametrize(("family", "attn"), [("qwen3_5", "sdpa"), ("qwen3_5_composite", "sdpa"), ("qwen3", FA2)])
def test_a_batch_without_padding_trains_trls_step(tmp_path, family, attn, loss_type):
    trainer = _trainer(tmp_path, family, attn, loss_type=loss_type)
    for rows in (range(BATCH), range(BATCH, 2 * BATCH)):
        flat, padded = _flat_and_padded(trainer, _batch(trainer, rows))
        _assert_same_step(flat, padded, VALUE_TOL)


def test_rows_of_equal_width_are_told_apart(tmp_path):
    """The KL rows then hold the same answers in another order, so only their prompts differ."""
    trainer = _trainer(tmp_path)
    batch = _batch(trainer, range(BATCH, 2 * BATCH))
    with trainer._flat_forwards(batch) as answers:
        widths = [answers[f"{prefix}input_ids"].size(1) for prefix in ("", "KL_")]
    longest = [int(batch[f"{prefix}completion_mask"].sum(dim=1).max()) + 1 for prefix in ("", "KL_")]
    assert longest[0] == longest[1] == widths[0] == widths[1] - 1


@pytest.mark.parametrize("attn", ["sdpa", FA2])
@pytest.mark.parametrize("family", ["qwen3_5", "qwen3_5_composite"])
def test_stored_references_are_those_of_the_padded_sweep(tmp_path, family, attn):
    trainer = _trainer(tmp_path, family, attn, precompute_ref_log_probs=True)
    assert trainer._flattens_rows
    batch = _batch(trainer, range(BATCH))
    trainer._flattens_rows = False
    expected = trainer.compute_ref_log_probs(trainer.model, batch)
    for column, values in zip(trainer.REFERENCE_COLUMNS, expected, strict=True):
        torch.testing.assert_close(batch[column].float(), values.float(), rtol=VALUE_TOL, atol=VALUE_TOL)


def test_each_forward_takes_real_tokens_and_scores_answers_only(tmp_path):
    trainer, seen = _trainer(tmp_path), []
    for model in (trainer.model, trainer.ref_model):
        model.model.embed_tokens.register_forward_pre_hook(lambda _, args: seen.append(args[0].numel()))
        model.lm_head.register_forward_pre_hook(lambda _, args: seen.append(args[0].shape[1]))
    batch = _batch(trainer, range(BATCH))
    kept = {name: value.clone() for name, value in batch.items()}
    trainer.compute_loss(trainer.model, batch)
    sizes = [
        [int(batch[f"{prefix}{mask}"].sum()) for mask in ("attention_mask", "completion_mask")]
        for prefix in ("KL_", "")
    ]
    assert seen == sum(sizes, []) * 2
    assert batch.keys() == kept.keys() and all(torch.equal(batch[name], kept[name]) for name in kept)
    assert not trainer.model._forward_hooks and not trainer.ref_model._forward_pre_hooks


def test_a_caller_that_reads_the_logits_gets_the_padded_ones(tmp_path):
    trainer = _trainer(tmp_path)
    batch = _batch(trainer, range(BATCH))
    _, outputs = trainer.compute_loss(trainer.model, batch, return_outputs=True)
    assert outputs.logits.shape[:2] == batch["input_ids"].shape


def test_rows_stay_padded_where_they_cannot_be_joined(tmp_path, monkeypatch):
    assert not _trainer(tmp_path, "qwen3", "sdpa")._flattens_rows, "every layer would pay for a dense mask"
    assert not _trainer(tmp_path, max_length=2**14)._flattens_rows, "the joined row would pass the mask's limit"
    monkeypatch.setattr(segment_markers, "GDN_SEGMENT_AWARE_BACKENDS", (("stand-in", lambda: False),))
    assert not _trainer(tmp_path)._flattens_rows, "the torch fallback carries state across documents"


def test_an_equal_count_plan_gives_every_rank_as_many_rows():
    costs = [90, 80, 70, 60, 5, 4, 3, 2]
    plan = plan_pairs(costs, 4, equal_counts=True)
    assert sorted(sum(plan, [])) == list(range(8)) and {len(rows) for rows in plan} == {2}
    assert max(sum(costs[row] for row in rows) for rows in plan) < 170
    assert plan_pairs([9, 9, 9, 0], 2, equal_counts=True) is None


def _moved_rank(rank: int, path: str, stored: bool) -> None:
    patch = pytest.MonkeyPatch()
    _install_segment_kernels(patch)
    patch.setattr(DistributedKTOTrainer, "_apply_dp_fsdp2", lambda *args, **kwargs: None)
    trainer = _trainer(path, precompute_ref_log_probs=stored)
    assert trainer._moves_rows
    batch = _batch(trainer, range(rank * BATCH, (rank + 1) * BATCH))
    moved = move_kto_rows(batch, BATCH)
    assert moved["label"].shape == batch["label"].shape and moved.keys() == batch.keys()
    for prefix in ("", "KL_"):
        tokens = torch.stack([b[f"{prefix}attention_mask"].sum() for b in (batch, moved)])
        totals, most = tokens.clone(), tokens.clone()
        dist.all_reduce(totals)
        dist.all_reduce(most, op=dist.ReduceOp.MAX)
        assert totals[0] == totals[1] and most[1] < most[0]
    steps = []
    for moving in (True, False):
        trainer._moves_rows = moving
        values, grads = _step(trainer, batch)
        for value in (values["loss"], *grads.values()):
            dist.all_reduce(value)
            value /= dist.get_world_size()
        steps.append((values, grads))
    _assert_same_step(*steps, VALUE_TOL)


@pytest.mark.parametrize("stored", [False, True])
def test_a_step_with_moved_rows_trains_as_at_home(tmp_path, stored):
    run_gloo_ranks(_moved_rank, 2, str(tmp_path), stored)


@pytest.mark.parametrize("usable", [0, 10**15], ids=["keeps_none", "keeps_all"])
def test_kept_layers_train_as_full_checkpointing(tmp_path, usable):
    batch = None
    runs = []
    for kept in (True, False):
        trainer = _trainer(tmp_path / str(kept), gradient_checkpointing=True, kept_layers_per_step=kept)
        trainer.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        trainer._kept_layers_memory = DeviceMemory(lambda: 0, lambda: 0, lambda: None, lambda: usable, lambda: 1)
        batch = batch or _batch(trainer, range(BATCH))
        runs.append([_step(trainer, batch) for _ in range(2)])
        if kept:
            assert trainer._kept_count == (0 if usable == 0 else len(trainer._kept_layers.layers))
    for kept, plain in zip(*runs, strict=True):
        _assert_same_step(kept, plain, 0.0)


def test_kept_layers_need_flattened_checkpointed_rows(tmp_path):
    with pytest.raises(ValueError, match="kept_layers_per_step"):
        _trainer(tmp_path, gradient_checkpointing=False, kept_layers_per_step=True)


@pytest.mark.parametrize(("checkpointing", "expected"), [(True, True), (False, False)])
def test_kept_layers_are_on_by_default_where_they_can_run(tmp_path, checkpointing, expected):
    trainer = _trainer(tmp_path, gradient_checkpointing=checkpointing, kept_layers_per_step=None)
    assert trainer.kept_layers_per_step is expected


def _flash_here(monkeypatch) -> list[str]:
    """A CUDA host with FlashAttention 2, for the choice only; the kernel is the reference stand-in."""
    install_reference_flash(attn_implementation=FA2)
    flash_utils._pad_fn, flash_utils._unpad_fn = flash_utils._pad_input, flash_utils._unpad_input
    monkeypatch.setattr(flat_kto.torch.cuda, "is_available", lambda: True)
    # A faked CUDA host cannot capture the reference decoder, which the default would.
    monkeypatch.setenv(REFERENCE_GRAPHS_ENV, "0")
    monkeypatch.setattr(flat_kto, "is_flash_attn_2_available", lambda: True)
    monkeypatch.setattr(flat_kto, "supports_flash_attention", lambda: True)
    # The load's patches for FlashAttention are the GPU image's; here only the call is recorded.
    patched = []
    monkeypatch.setattr(flat_kto, "apply_family_patches", lambda config, attn: patched.append(attn))
    return patched


@pytest.mark.parametrize("family", ["qwen3_5", "qwen3"])
def test_joined_rows_run_varlen_where_the_config_asks_for_sdpa(tmp_path, monkeypatch, family):
    plain = _trainer(tmp_path / "sdpa", family, "sdpa")
    assert plain.model.config._attn_implementation == "sdpa"
    patched = _flash_here(monkeypatch)
    varlen = _trainer(tmp_path / "varlen", family, "sdpa")
    assert varlen._flattens_rows and effective_attn_implementation(varlen.model.config) == FA2
    assert patched and set(patched) == {FA2}
    if (
        family == "qwen3"
    ):  # attention only. Qwen3.5's gated delta layers on the CPU stand-ins differ by 2e-4 of dt_bias's
        # gradient between the two paths (open; the GPU job checks the row's signals against shipped).
        batch = _batch(plain, range(BATCH))
        _assert_same_step(_step(varlen, batch), _step(plain, batch), VALUE_TOL)


@pytest.mark.parametrize("loss_type", ["kto", "apo_zero_unpaired"])
@pytest.mark.parametrize(("family", "attn"), [("qwen3_5", "sdpa"), ("qwen3", FA2)])
def test_flat_logprobs_equal_the_padded_plane_bitwise(tmp_path, monkeypatch, family, attn, loss_type):
    """Scoring the flattened logits gives the padded plane's loss, metrics and gradients exactly; each of the four
    forwards (policy and reference, answers and, under `kto`, KL rows) hands TRL a stand-in, not a padded logits plane."""
    trainer = _trainer(tmp_path, family, attn, loss_type=loss_type)
    made = []
    real_stand_in = flat_kto.stand_in
    monkeypatch.setattr(flat_kto, "stand_in", lambda *args: made.append(real_stand_in(*args)) or made[-1])
    for rows in (range(BATCH), range(BATCH, 2 * BATCH)):
        batch = _batch(trainer, rows)
        monkeypatch.setenv(flat_kto.FLAT_LOGPROBS_ENV, "0")
        padded, padded_grads = _step(trainer, batch)
        assert not made
        monkeypatch.setenv(flat_kto.FLAT_LOGPROBS_ENV, "1")
        flat, flat_grads = _step(trainer, batch)
        assert len(made) == (4 if loss_type == "kto" else 2) and all(plane.size(-1) == 1 for plane in made)
        made.clear()
        assert flat.keys() == padded.keys() and "logits/chosen" in flat
        for name, value in padded.items():
            assert torch.equal(torch.as_tensor(flat[name]), torch.as_tensor(value)), name
        assert flat_grads.keys() == padded_grads.keys()
        for name, grad in padded_grads.items():
            assert torch.equal(flat_grads[name], grad), name


@pytest.mark.parametrize("loss_type", ["kto", "apo_zero_unpaired"])
@pytest.mark.parametrize(
    ("family", "attn", "stored"), [("qwen3_5", FA2, False), ("qwen3_5", "sdpa", True), ("qwen3", FA2, False)]
)
def test_the_host_layout_trains_the_device_layouts_step_bitwise(
    tmp_path, monkeypatch, segment_kernels, family, attn, stored, loss_type
):
    """Read off one host copy of the masks, with TRL's metric reads held until logging, the step's loss, every metric
    and every gradient equal those of the layout read off the device masks under TRL's own loss."""
    trainer = _trainer(tmp_path, family, attn, loss_type=loss_type, precompute_ref_log_probs=stored)
    segment_kernels.clear()
    for rows in (range(BATCH), range(BATCH, 2 * BATCH)):
        batch = _batch(trainer, rows)
        monkeypatch.setenv(flat_kto.HOST_LAYOUT_ENV, "0")
        device, device_grads = _step(trainer, batch)
        assert not any(segment_kernels), "off, the forward takes no chunk table"
        segment_kernels.clear()
        monkeypatch.setenv(flat_kto.HOST_LAYOUT_ENV, "1")
        host, host_grads = _step(trainer, batch)
        assert all(segment_kernels) and bool(segment_kernels) == (family == "qwen3_5")
        segment_kernels.clear()
        assert list(host) == list(device) and "rewards/margins" in host and "logits/rejected" in host
        for name, value in device.items():
            assert torch.equal(torch.as_tensor(host[name]), torch.as_tensor(value)), name
        assert host_grads.keys() == device_grads.keys()
        for name, grad in device_grads.items():
            assert torch.equal(host_grads[name], grad), name


def test_logged_metrics_are_the_deferred_steps_in_order(tmp_path, monkeypatch):
    """Two steps logged together average as TRL's per-step reads would, and the token count accumulates."""
    logged = {}
    for on in ("0", "1"):
        monkeypatch.setenv(flat_kto.HOST_LAYOUT_ENV, on)
        trainer = _trainer(tmp_path / on)
        trainer.model.train()
        for rows in (range(BATCH), range(BATCH, 2 * BATCH)):
            trainer.compute_loss(trainer.model, _batch(trainer, rows))
        seen = {}
        monkeypatch.setattr(transformers.Trainer, "log", lambda self, logs, *args: seen.update(logs))
        trainer.log({})
        logged[on] = seen
    assert logged["1"] == logged["0"] and logged["1"]["num_attended_tokens_seen"] > 0


@pytest.mark.parametrize("loss_type", ["kto", "apo_zero_unpaired"])
def test_a_training_step_reads_the_device_once(tmp_path, monkeypatch, segment_kernels, loss_type):
    """Qwen3.5's joined rows with kept layers, as the entry trains them: one copy of the masks to the host, and no other
    read of a device value by Halo, TRL, transformers or fla."""
    monkeypatch.setenv(flat_kto.HOST_LAYOUT_ENV, "1")
    monkeypatch.setattr(masking_utils, "_preprocess_mask_arguments", masking_utils._preprocess_mask_arguments)
    patch_transformers_packed_sequence_probe()
    read_masks = flat_kto.FlatKTOMixin._host_masks
    monkeypatch.setattr(
        flat_kto.FlatKTOMixin,
        "_host_masks",
        lambda self, inputs: {name: value.as_subclass(HostCopy) for name, value in read_masks(self, inputs).items()},
    )
    trainer = _trainer(
        tmp_path, "qwen3_5", FA2, loss_type=loss_type, gradient_checkpointing=True, kept_layers_per_step=True
    )
    trainer.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainer._kept_layers_memory = DeviceMemory(lambda: 0, lambda: 0, lambda: None, lambda: 10**15, lambda: 1)
    batch = _batch(trainer, range(BATCH))
    trainer.model.train()
    with HostReads() as reads:
        trainer.compute_loss(trainer.model, batch).backward()
    # The test's kernel stand-ins.
    outside = {"packed_flash_varlen.py", "test_kto_row_layouts.py"}
    sites = {}
    for site, count in reads.sites.items():
        read, place = site.rsplit(":", 1)[0].split(" @ ")
        if place not in outside:
            sites[f"{read} @ {place}"] = sites.get(f"{read} @ {place}", 0) + count
    assert sites == {"cpu @ flat_kto.py": 1}
    assert segment_kernels and all(segment_kernels), "every gated delta layer takes fla's chunk table from the host"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
