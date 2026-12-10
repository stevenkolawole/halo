"""SMPO's kept layers on flattened pairs: the step of full checkpointing, whatever count the memory line allows, and on
by default only where it can run. FlashAttention's varlen kernel is the plain-torch stand-in of tests/common/trees.py."""

from collections.abc import Iterator
from unittest import mock

import pytest
import torch
from transformers import modeling_flash_attention_utils as flash_utils

from halo.models.kept_layers import DeviceMemory
from tests.common.tiny_models import TINY_DENSE_FAMILY, TINY_MOE_FAMILIES, tiny_family_model
from tests.common.trees import reference_varlen
from tests.cpu.trainers import test_smpo_row_layouts as rows

FA2 = "flash_attention_2"


@pytest.fixture(autouse=True)
def stand_in_kernel() -> Iterator[list[dict]]:
    """FlashAttention 2's varlen entry point, served by the stand-in, without the package, loaded afresh."""
    calls: list[dict] = []
    names = (
        "_loaded_implementation",
        "_flash_fn",
        "_flash_varlen_fn",
        "_flash_with_kvcache_fn",
        "_pad_fn",
        "_unpad_fn",
    )

    def imports(*_args, **_kwargs):
        return None, reference_varlen(calls), None, flash_utils._pad_input, flash_utils._unpad_input

    with (
        mock.patch.multiple(flash_utils, **dict.fromkeys(names)),  # unloaded, whatever an earlier test cached
        mock.patch.object(flash_utils, "_lazy_imports", imports),
    ):
        yield calls


def _model():
    torch.manual_seed(1234)
    return tiny_family_model(TINY_DENSE_FAMILY, overrides={"num_hidden_layers": 4})


def _checkpointed(tmp_path, **args):
    trainer = rows._trainer(_model(), tmp_path, attn_implementation=FA2, gradient_checkpointing=True, **args)
    trainer.model.gradient_checkpointing_enable({"use_reentrant": False})
    trainer.model.train()
    return trainer


@pytest.mark.parametrize("usable", [0, 10**15], ids=["keeps_none", "keeps_all"])
def test_kept_layers_train_as_full_checkpointing(tmp_path, usable, stand_in_kernel):
    runs = []
    for kept in (True, False):
        trainer = _checkpointed(tmp_path / str(kept), kept_layers_per_step=kept)
        assert trainer._flattens_rows and trainer._keeps_layers is kept
        trainer._kept_layers_memory = DeviceMemory(lambda: 0, lambda: 0, lambda: None, lambda: usable, lambda: 1)
        runs.append([rows._step(trainer) for _ in range(2)])
        if kept:
            assert trainer._kept_count == (0 if usable == 0 else len(trainer._kept_layers.layers))
    assert stand_in_kernel, "the flattened pairs never reached the varlen kernel"
    for kept, plain in zip(*runs, strict=True):
        rows._assert_same_step(kept, plain, 0.0)


def test_kept_layers_are_on_by_default_where_they_can_run(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert _checkpointed(tmp_path / "on")._keeps_layers
    plain = rows._trainer(_model(), tmp_path / "off", attn_implementation=FA2, gradient_checkpointing=False)
    assert plain._flattens_rows and not plain._keeps_layers


def test_kept_layers_need_flattened_checkpointed_pairs(tmp_path):
    with pytest.raises(ValueError, match="kept_layers_per_step"):
        rows._trainer(
            _model(), tmp_path, attn_implementation=FA2, gradient_checkpointing=False, kept_layers_per_step=True
        )


@pytest.mark.parametrize(("family", "keeps"), [("gemma4_text", True), ("qwen3_moe", False)])
def test_kept_layers_are_on_by_default_for_measured_moe_families(tmp_path, monkeypatch, family, keeps):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    torch.manual_seed(1234)
    model = tiny_family_model(TINY_MOE_FAMILIES[family], overrides={"num_hidden_layers": 2})
    trainer = rows._trainer(model, tmp_path, attn_implementation=FA2, gradient_checkpointing=True)
    assert trainer._flattens_rows and trainer._keeps_layers is keeps
