#!/usr/bin/env python
"""SMPO's flattened and prompt-sharing batches train the padded step when two ranks split a GPT-OSS's experts, each with
its own number of tokens. The EP layers are the run's own; a gloo exchange stands in for DeepEP."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.distributed as dist

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.deepep import dispatcher as ep_dispatcher
from halo.distributed.expert_parallel.deepep.backends import DeepEPBackend
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.trainers.parallelism import mode_setup
from tests.common.gloo import run_gloo_ranks
from tests.cpu.trainers import test_smpo_row_layouts as layouts

RANKS = 2


class GlooBackend(DeepEPBackend):
    """DeepEP's contract over all-gathers: a rank receives each token that picked one of its experts, with the other
    picks at -1, and a combine sums what the ranks return for a token."""

    def ensure(self, num_tokens: int, num_topk: int, *, deterministic: bool) -> None:
        pass

    def _gather(self, rows: torch.Tensor, sizes: list[int]) -> torch.Tensor:
        sent = rows.new_zeros(max(sizes), rows.size(1))
        sent[: rows.size(0)] = rows
        received = [torch.empty_like(sent) for _ in sizes]
        dist.all_gather(received, sent, group=self._d.dispatch_group)
        return torch.cat([part[:size] for part, size in zip(received, sizes, strict=True)])

    def _return(self, rows: torch.Tensor, handle) -> torch.Tensor:
        total = rows.new_zeros(sum(handle.sizes), rows.size(1)).index_add_(0, handle.kept, rows)
        dist.all_reduce(total, group=self._d.dispatch_group)
        return total.split(handle.sizes)[dist.get_rank(self._d.dispatch_group)].clone()

    def dispatch_forward(self, x, topk_idx, topk_weights):
        sizes = [torch.zeros(1, dtype=torch.int64) for _ in range(self._d.ep_size)]
        dist.all_gather(sizes, torch.tensor([x.size(0)]), group=self._d.dispatch_group)
        sizes = [int(size) for size in sizes]
        config = self._d.ep_config
        picks = self._gather(topk_idx, sizes)
        mine = (picks >= config.expert_start_idx) & (picks < config.expert_end_idx)
        kept = mine.any(dim=1).nonzero().squeeze(1)
        local = torch.where(mine, picks - config.expert_start_idx, -1)[kept]
        counts = torch.bincount(local[local >= 0], minlength=config.experts_per_rank)
        handle = SimpleNamespace(sizes=sizes, kept=kept)
        tokens, weights = self._gather(x, sizes)[kept], self._gather(topk_weights, sizes)[kept]
        return tokens, local, weights, handle, tuple(counts.tolist())

    def dispatch_backward(self, grad_recv_x, grad_recv_topk_weights, handle):
        return self._return(grad_recv_x, handle), self._return(grad_recv_topk_weights, handle)

    def combine_forward(self, x, topk_weights, handle):
        return self._return(x, handle)

    def combine_backward(self, grad_combined_x, handle):
        return self._gather(grad_combined_x, handle.sizes)[handle.kept]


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
    rows = range(4 * rank, 4 * rank + 4)
    with (
        layouts.reference_kernel(),
        # Each rank keeps a whole model beside its experts, so its gradients are read as they are.
        mock.patch.object(mode_setup, "apply_fsdp2_for_dp", lambda *args, **kwargs: False),
        mock.patch.object(ep_dispatcher, "deep_ep", lambda: SimpleNamespace(topk_idx_t=torch.int64)),
        mock.patch.object(ep_dispatcher, "deep_ep_available", lambda: True),
        mock.patch.object(ep_dispatcher, "build_ep_backend", lambda dispatcher, _: GlooBackend(dispatcher)),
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
