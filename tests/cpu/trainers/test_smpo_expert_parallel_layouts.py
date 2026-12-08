#!/usr/bin/env python
"""SMPO's flattened and prompt-sharing batches train the padded step when two ranks split a GPT-OSS's experts, each with
its own number of tokens. The EP layers are the run's own; a gloo exchange stands in for DeepEP."""

from unittest import mock

import pytest
import torch
import torch.distributed as dist

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.trainers.parallelism import mode_setup
from tests.common.ep_gloo import use_gloo_dispatch
from tests.common.gloo import run_gloo_ranks
from tests.cpu.trainers import test_smpo_row_layouts as layouts

RANKS = 2


def _split_experts(trainer) -> None:
    config = EPConfig(
        ep_size=RANKS,
        stage_world_size=RANKS,
        nvlink_domain_size=RANKS,
        use_grouped_gemm=False,
        experts_fsdp_managed=False,
    )
    apply_ep_layers(trainer.model, config)


def _expert_gradients(model) -> dict[str, torch.Tensor]:
    """The banks a plain model would hold, its own share of them on an EP rank."""
    return {
        name.replace(".mlp.experts.", ".mlp."): param.grad
        for name, param in model.named_parameters()
        if name.endswith(("gate_up_proj", "gate_up_proj_bias", "down_proj", "down_proj_bias"))
    }


def _train_every_layout(rank: int, tmp_path: str) -> None:
    use_gloo_dispatch()
    rows = range(4 * rank, 4 * rank + 4)
    with (
        layouts.reference_kernel(),
        # Each rank keeps a whole model beside its experts, so its gradients are read as they are.
        mock.patch.object(mode_setup, "apply_fsdp2_for_dp", lambda *args, **kwargs: False),
    ):
        model = layouts._gpt_oss("neutralized")
        whole, *split = (
            layouts._trainer(model, tmp_path, padding_free=setting) for setting in (False, None, True, False)
        )
        tokens = []
        for trainer in split:
            _split_experts(trainer)
            _, layer = named_ep_layers(trainer.model)[0]
            layer.register_forward_pre_hook(lambda _, args: tokens.append(args[0].shape[:-1].numel()))
        assert [(trainer._flattens_rows, trainer._shares_prompts) for trainer in split] == [
            (True, True),
            (True, False),
            (False, False),
        ]
        expected = layouts._step(whole, rows)
        shared, flat, padded = (layouts._step(trainer, rows) for trainer in split)
        # The sharing trainer also forwards pairs for the other rank, so what every rank holds is compared averaged, as it
        # trains. The exchange has already summed an expert's gradient.
        assert split[0]._moves_pairs
        for trainer, (_, grads) in zip(split, (shared, flat, padded), strict=True):
            experts = {
                f"{path}.{name}" for path, ep in named_ep_layers(trainer.model) for name, _ in ep.expert_named_params()
            }
            assert experts and experts <= grads.keys()
            layouts._rank_mean({name: grad for name, grad in grads.items() if name not in experts})
        layouts._assert_same_step(shared, padded)
        layouts._assert_same_step(flat, padded)

        # Against one process holding every expert: the same values, and expert gradients summed over both ranks.
        for name, value in expected[0].items():
            torch.testing.assert_close(torch.as_tensor(shared[0][name]), torch.as_tensor(value), rtol=1e-5, atol=1e-5)
        banks, local = _expert_gradients(whole.model), _expert_gradients(split[0].model)
        assert banks.keys() == local.keys()
        for name, bank in banks.items():
            dist.all_reduce(bank)
            mine = bank.chunk(RANKS)[rank]
            assert (local[name] - mine).abs().max() <= layouts.GRAD_TOL * mine.abs().max(), name

        counts = [torch.zeros(3, dtype=torch.int64) for _ in range(RANKS)]
        dist.all_gather(counts, torch.tensor(tokens))
        assert all(one != other for one, other in zip(*(count.tolist() for count in counts), strict=True))


def test_two_ranks_that_split_the_experts_train_the_padded_step(tmp_path):
    pytest.importorskip("flash_attn.cute")
    run_gloo_ranks(_train_every_layout, RANKS, str(tmp_path))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
