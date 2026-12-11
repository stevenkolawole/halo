#!/usr/bin/env python
"""SMPO's step under HALO_EP_DUAL_BATCH, its pairs in two halves that take turns through every expert-parallel layer,
trains the step of one row when two ranks split a GPT-OSS's experts. A gloo exchange stands in for DeepEP."""

import os
from unittest import mock

import pytest

from halo.distributed.expert_parallel import dual_batch
from halo.trainers.parallelism import mode_setup
from halo.trainers.preference import smpo
from tests.common.ep_gloo import use_gloo_dispatch
from tests.common.flex_sliding import flex_sliding_kernels_on_cpu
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
        one_row, halves = (
            layouts._trainer(model, f"{tmp_path}/{rank}{name}", padding_free=None) for name in ("one", "two")
        )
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


def test_gemma_halves_are_off_by_default_and_the_switch_turns_them_on():
    staged = mock.Mock(spec=["dual_stages"])
    gemma_layer = mock.Mock(spec=["mlp", "experts"], mlp=object(), experts=staged)
    with mock.patch.object(dual_batch, "_dual_layers", return_value=[gemma_layer]):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(dual_batch.SWITCH, None)
            assert not dual_batch.dual_batch_enabled(object())
        with mock.patch.dict(os.environ, {dual_batch.SWITCH: "1"}):
            assert dual_batch.dual_batch_enabled(object())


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


def test_a_sharded_layer_takes_the_halves():
    """FSDP2 gives a sharded layer a subclass, and transformers gives that subclass a forward holding the model class's
    forward of that moment. The install must reach it (dual_loss_check_r7: the halves ran as one row under FSDP2)."""
    import torch
    from transformers.modeling_layers import GradientCheckpointingLayer

    class StagedMoE(torch.nn.Module):
        def dual_stages(self, hidden_states, *, second):
            yield

    class Layer(GradientCheckpointingLayer):
        def __init__(self):
            super().__init__()
            self.mlp = StagedMoE()

        def forward(self, hidden_states, **kwargs):
            return hidden_states

    class FSDPModule:  # stands in for torch's FSDPModule, as FSDP2's fully_shard builds the class
        pass

    backbone = torch.nn.Module()
    backbone.layers = torch.nn.ModuleList([Layer()])
    model = torch.nn.Module()
    model.model = backbone
    layer = backbone.layers[0]
    layer.__class__ = type("FSDPLayer", (FSDPModule, Layer), {})
    assert "forward" in vars(type(layer))  # transformers' wrapper, holding Layer.forward as it was

    dual_batch.install_dual_batch(model)
    with mock.patch.object(dual_batch, "dual_layer_forward", return_value="took both halves") as layer_forward:
        out = layer(torch.zeros(1, 4, 2), **{dual_batch.DUAL_BATCH_KEY: dual_batch.DualBatch(2, {}, {})})
    assert out == "took both halves" and layer_forward.call_count == 1


def test_two_halves_train_the_step_of_one_row(tmp_path):
    pytest.importorskip("flash_attn.cute")
    run_gloo_ranks(_halves_train_one_row, RANKS, str(tmp_path))


def _chunks_train_one_row(rank: int, tmp_path: str, chunks: int = 2) -> None:
    use_gloo_dispatch()
    rows = range(4 * rank, 4 * rank + 4)
    with (
        layouts.reference_kernel(),
        mock.patch.object(mode_setup, "apply_fsdp2_for_dp", lambda *args, **kwargs: False),
    ):
        model = layouts._gpt_oss("neutralized")
        one_row, split = (
            layouts._trainer(model, f"{tmp_path}/{rank}{name}", padding_free=None) for name in ("one", "chunks")
        )
        for trainer in (one_row, split):
            expert_parallel.split_experts(trainer)
        with mock.patch.dict(os.environ, {dual_batch.SWITCH: "0"}):
            expected = layouts._step(one_row, rows)
        with (
            mock.patch.dict(os.environ, {dual_batch.SWITCH: "0", dual_batch.CHUNKS: str(chunks)}),
            mock.patch.object(
                dual_batch, "chunked_layer_forward", wraps=dual_batch.chunked_layer_forward
            ) as layer_forward,
        ):
            actual = layouts._step(split, rows)
        assert layer_forward.call_count == len(split.model.model.layers)
        layouts._assert_same_step(actual, expected)


def test_chunks_train_the_step_of_one_row(tmp_path):
    pytest.importorskip("flash_attn.cute")
    run_gloo_ranks(_chunks_train_one_row, RANKS, str(tmp_path))


def _gemma4_halves_train_one_row(rank: int, tmp_path: str) -> None:
    """Gemma 4's halves: the experts sit beside a dense MLP and take their routing from the decoder layer's router."""
    from halo.models.attention.sdpa_flex_sliding import SDPA_FLEX_SLIDING  # noqa: PLC0415

    use_gloo_dispatch()
    rows = range(4 * rank, 4 * rank + 4)
    with (
        mock.patch.dict(os.environ, {dual_batch.SWITCH: "1"}),  # Gemma 4's halves are off by default
        flex_sliding_kernels_on_cpu(),
        mock.patch.object(mode_setup, "apply_fsdp2_for_dp", lambda *args, **kwargs: False),
    ):
        model = layouts._gemma4("narrow")
        one_row, halves = (
            layouts._trainer(model, f"{tmp_path}/{rank}{name}", SDPA_FLEX_SLIDING) for name in ("one", "two")
        )
        for trainer in (one_row, halves):
            expert_parallel.split_experts(trainer)
        assert halves._shares_prompts, "premise: each half gets its own tree plan"
        assert dual_batch.dual_batch_enabled(halves.model), "the switch turns Gemma 4's halves on"
        with mock.patch.dict(os.environ, {dual_batch.SWITCH: "0"}), mock.patch.object(smpo, "_halves_logged", [False]):
            with mock.patch.object(smpo.logger, "warning") as warned_off:
                expected = layouts._step(one_row, rows)
        with (
            mock.patch.object(
                dual_batch, "gemma4_dual_layer_forward", wraps=dual_batch.gemma4_dual_layer_forward
            ) as layer_forward,
            mock.patch.object(smpo, "_halves_logged", [False]),
            mock.patch.object(smpo.logger, "warning") as warned,
        ):
            actual = layouts._step(halves, rows)
        assert layer_forward.call_count == len(halves.model.model.layers)
        # The line a speed arm greps to prove the halves ran, and only when they did.
        assert any(str(call.args[0]).startswith("Halves on:") for call in warned.call_args_list)
        assert not any(str(call.args[0]).startswith("Halves on:") for call in warned_off.call_args_list)
        layouts._assert_same_step(actual, expected)


def test_gemma4_two_halves_train_the_step_of_one_row(tmp_path):
    run_gloo_ranks(_gemma4_halves_train_one_row, RANKS, str(tmp_path))


def _gemma4_halves_with_split_train_one_row(rank: int, tmp_path: str) -> None:
    """Gemma 4's halves with each half's expert rows split across the ranks (``HALO_EP_TOKEN_SPLIT``) train the step of
    one unsplit row: each half plans and holds its own copies, and both halves' copy gradients go home before the
    clip. The target is the mean, so every layer and half that is not exactly even makes a copy."""
    from halo.distributed.expert_parallel.moe_layer import layer as layer_module  # noqa: PLC0415
    from halo.distributed.expert_parallel.moe_layer import token_split  # noqa: PLC0415
    from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers  # noqa: PLC0415
    from halo.models.attention.sdpa_flex_sliding import SDPA_FLEX_SLIDING  # noqa: PLC0415
    from halo.trainers.parallelism import grad_sync  # noqa: PLC0415

    def grouped_experts(trainer) -> None:
        config = expert_parallel.EPConfig(
            ep_size=RANKS, stage_world_size=RANKS, nvlink_domain_size=RANKS, use_grouped_gemm=True,
            experts_fsdp_managed=False,
        )
        expert_parallel.apply_ep_layers(trainer.model, config)

    plan, plans = token_split.plan_token_split, []

    def recorded(every, *args, **kwargs):
        plans.append(plan(every, *args, **kwargs))
        return plans[-1]

    from halo.distributed.expert_parallel import config as ep_config_module  # noqa: PLC0415

    use_gloo_dispatch()
    rows = range(4 * rank, 4 * rank + 4)
    with (
        flex_sliding_kernels_on_cpu(),
        mock.patch.object(mode_setup, "apply_fsdp2_for_dp", lambda *args, **kwargs: False),
        mock.patch.object(smpo, "_halves_logged", [False]),
        # torch's grouped products run on CPU; the split needs the grouped path, so both arms take it.
        mock.patch.object(ep_config_module, "supports_grouped_mm", lambda: True),
    ):
        model = layouts._gemma4("narrow")
        one_row = layouts._trainer(model, f"{tmp_path}/{rank}one", SDPA_FLEX_SLIDING)
        grouped_experts(one_row)
        with mock.patch.dict(os.environ, {dual_batch.SWITCH: "0"}):
            expected = layouts._step(one_row, rows)
        with (
            mock.patch.dict(os.environ, {dual_batch.SWITCH: "1"}),
            mock.patch.object(layer_module, "TOKEN_SPLIT", True),
            mock.patch.object(grad_sync, "TOKEN_SPLIT", True),
            mock.patch.object(token_split, "_TARGET_OVER_MEAN", (1, 1)),
            mock.patch.object(token_split, "plan_token_split", recorded),
            mock.patch.object(
                dual_batch, "gemma4_dual_layer_forward", wraps=dual_batch.gemma4_dual_layer_forward
            ) as layer_forward,
        ):
            halves = layouts._trainer(model, f"{tmp_path}/{rank}two", SDPA_FLEX_SLIDING)
            grouped_experts(halves)
            values, _ = layouts._step(halves, rows)
            # The trainer's gradient sync folds the copies home before the clip; _step stops at the backward.
            token_split.fold_token_split_grads([layer for _, layer in named_ep_layers(halves.model)])
            actual = values, layouts._gradients(halves.model)
        assert layer_forward.call_count == len(halves.model.model.layers)
        # Two halves through every MoE layer, and copies made in most of them.
        assert len(plans) == 2 * len(halves.model.model.layers), len(plans)
        assert sum(bool(plan) for plan in plans) >= len(plans) // 2, plans
        layouts._assert_same_step(actual, expected)


def test_gemma4_halves_with_token_split_train_the_step_of_one_row(tmp_path):
    run_gloo_ranks(_gemma4_halves_with_split_train_one_row, RANKS, str(tmp_path))

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def _halves_agree(rank, pairs_by_rank, expected):
    assert smpo._every_rank_splits(pairs_by_rank[rank]) is expected


@pytest.mark.parametrize(
    ("pairs_by_rank", "expected"), [((1, 3), False), ((2, 3), True)], ids=["one_rank_holds_one_pair", "all_split"]
)
def test_ranks_agree_on_taking_the_halves(pairs_by_rank, expected):
    """Moved pairs can leave a rank one pair; that rank would run the joined row while its peers exchange per half
    (gemma_halves8 hung at step 4 on 8 H200s), so no rank splits."""
    run_gloo_ranks(_halves_agree, 2, pairs_by_rank, expected)
