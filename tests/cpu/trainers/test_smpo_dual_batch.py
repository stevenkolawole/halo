#!/usr/bin/env python
"""SMPO's step under HALO_EP_DUAL_BATCH, its pairs in two halves that take turns through every expert-parallel layer,
trains the step of one row when two ranks split a GPT-OSS's experts. A gloo exchange stands in for DeepEP."""

import os
from unittest import mock

import pytest

from halo.distributed.expert_parallel import dual_batch
from halo.trainers.parallelism import mode_setup
from tests.common.ep_gloo import use_gloo_dispatch
from tests.common.gloo import run_gloo_ranks
from tests.cpu.trainers import test_smpo_expert_parallel_layouts as expert_parallel
from tests.cpu.trainers import test_smpo_row_layouts as layouts

RANKS = 2


def _halves_train_one_row(rank: int, tmp_path: str) -> None:
    use_gloo_dispatch()
    rows = range(4 * rank, 4 * rank + 4)
    with (
        layouts.reference_kernel(),
        mock.patch.object(mode_setup, "apply_fsdp2_for_dp", lambda *args, **kwargs: False),
    ):
        model = layouts._gpt_oss("neutralized")
        one_row, halves = (layouts._trainer(model, f"{tmp_path}/{rank}{name}", padding_free=None) for name in ("one", "two"))
        for trainer in (one_row, halves):
            expert_parallel.split_experts(trainer)
        assert halves._shares_prompts and halves._moves_pairs
        # gpt-oss splits the row by default, so the reference turns it off.
        with mock.patch.dict(os.environ, {dual_batch.SWITCH: "0"}):
            expected = layouts._step(one_row, rows)
        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.object(dual_batch, "dual_layer_forward", wraps=dual_batch.dual_layer_forward) as layer_forward,
        ):
            actual = layouts._step(halves, rows)
        # Every decoder layer took both halves, so the comparison is not of one row against itself.
        assert layer_forward.call_count == len(halves.model.model.layers)
        # Both trainers hold the same rows and the same experts on this rank, so their gradients compare as they are.
        layouts._assert_same_step(actual, expected)


def test_gpt_oss_splits_by_default_and_the_switch_overrides():
    model = layouts._gpt_oss("neutralized")
    with mock.patch.object(dual_batch, "_dual_layers", return_value=[object()]):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(dual_batch.SWITCH, None)
            assert dual_batch.dual_batch_enabled(model)
        with mock.patch.dict(os.environ, {dual_batch.SWITCH: "0"}):
            assert not dual_batch.dual_batch_enabled(model)
    with mock.patch.object(dual_batch, "_dual_layers", return_value=[]):
        os.environ.pop(dual_batch.SWITCH, None)
        assert not dual_batch.dual_batch_enabled(model)
        try:
            dual_batch.install_dual_batch(model)
        except RuntimeError as error:
            assert "dual_stages" in str(error)
        else:
            raise AssertionError("install_dual_batch must refuse a model with no staged MoE layer")


def test_two_halves_train_the_step_of_one_row(tmp_path):
    pytest.importorskip("flash_attn.cute")
    run_gloo_ranks(_halves_train_one_row, RANKS, str(tmp_path))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
