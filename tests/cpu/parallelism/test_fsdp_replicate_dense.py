#!/usr/bin/env python
"""HALO_FSDP_REPLICATE_DENSE keeps whole parameters on every rank and averages their gradients by all-reduce: on two
ranks of a tiny GPT-OSS each rank's output and every averaged gradient equal the sharded run's, no gather runs, and the
clip counts a replicated gradient once."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

from halo.distributed.fsdp import (
    IdentityParamSet,
    apply_fsdp2_per_layer,
    complete_fsdp2_post_backward,
    fsdp2_param_groups,
    mixed_precision_policy,
    reshard_fsdp2_modules,
)
from halo.distributed.transfer_savings import EMBEDDING_ROWS_ENV, REPLICATE_DENSE_ENV, resolve_replicate_dense
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.optimizers.param_groups import decay_groups
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin
from tests.common.gloo import run_gloo_ranks
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

RANKS = 2
VOCAB = 64
MODES = {"sharded": "0", "replicated": "1", "replicated_embedding": "embedding"}
# Equal sums taken in another order, in fp32; gradients relative to the largest entry of their own tensor.
GRAD_TOL = 1e-5
EMBEDDING = "model.embed_tokens.weight"


def _whole(tensor: torch.Tensor) -> torch.Tensor:
    """COLLECTIVE for a DTensor. The whole tensor."""
    return tensor.full_tensor().detach().clone() if isinstance(tensor, DTensor) else tensor.detach().clone()


def _step(mode: str, input_ids: torch.Tensor, family: str = "gpt_oss"):
    """COLLECTIVE. One forward and backward of the same model under ``mode``; its logits and whole gradients."""
    patch = pytest.MonkeyPatch()
    patch.setenv(REPLICATE_DENSE_ENV, MODES[mode])
    # Gemma 4 scales its embedding in its own module, which the row-sharded embedding does not take.
    patch.setenv(EMBEDDING_ROWS_ENV, "0" if mode == "replicated_embedding" or family == "gemma4_text" else "1")
    torch.manual_seed(1234)
    model = tiny_family_model(TINY_MOE_FAMILIES[family], overrides={"num_hidden_layers": 2, "vocab_size": VOCAB})
    model.config._attn_implementation = "eager"
    policy = mixed_precision_policy(torch.float32, fp32_reduce=True, cast_forward_inputs=True)
    gathers = []
    real_gather = dist.all_gather_into_tensor
    patch.setattr(dist, "all_gather_into_tensor", lambda *a, **k: gathers.append(1) or real_gather(*a, **k))
    apply_fsdp2_per_layer(model, init_device_mesh("cpu", (RANKS,)), policy, False, IdentityParamSet())
    logits = model(input_ids=input_ids).logits
    logits.logsumexp(-1).sum().backward()
    complete_fsdp2_post_backward(fsdp2_param_groups(model))
    patch.undo()
    placements = {name: param.placements for name, param in model.named_parameters() if isinstance(param, DTensor)}
    grads = {name: _whole(param.grad) for name, param in model.named_parameters() if param.grad is not None}
    reshard_fsdp2_modules(model)
    return logits.detach(), grads, placements, len(gathers)


def _replicated_rank(rank: int, family: str = "gpt_oss") -> None:
    torch.manual_seed(7 + rank)
    input_ids = torch.randint(0, VOCAB, (2, 12))
    modes = ("sharded", "replicated_embedding") if family == "gemma4_text" else MODES
    steps = {mode: _step(mode, input_ids, family) for mode in modes}
    logits, grads, _, _ = steps["sharded"]
    for mode in ("replicated_embedding",) if family == "gemma4_text" else ("replicated", "replicated_embedding"):
        mode_logits, mode_grads, placements, gathers = steps[mode]
        torch.testing.assert_close(mode_logits, logits, rtol=1e-5, atol=1e-6)
        assert mode_grads.keys() == grads.keys() and EMBEDDING in grads
        for name, grad in grads.items():
            gap = (mode_grads[name] - grad).abs().max().item() / max(grad.abs().max().item(), 1e-12)
            assert gap <= GRAD_TOL, (mode, name, gap)
        replicated = {name for name, placement in placements.items() if placement == (Replicate(),)}
        assert replicated == placements.keys() - ({EMBEDDING} if mode == "replicated" else set()), mode
        if mode == "replicated":
            assert placements[EMBEDDING] == (Shard(0),)
        assert gathers == 0, f"{mode} gathered parameters"
    assert steps["sharded"][3] > 0, "the sharded run gathered nothing, so the gather count proves nothing"


def test_replicated_groups_train_the_sharded_step_without_gathering():
    run_gloo_ranks(_replicated_rank, RANKS)


def _replicated_rank_gemma4(rank: int) -> None:
    _replicated_rank(rank, "gemma4_text")


def test_replicated_gemma4_trains_the_sharded_step_without_gathering():
    run_gloo_ranks(_replicated_rank_gemma4, RANKS)


def _adamw_run(mode: str, rank: int) -> dict[str, torch.Tensor]:
    """COLLECTIVE. Whole weights after 4 AdamWBF16 steps of a bf16 tiny GPT-OSS under ``mode``, each rank on its own rows."""
    patch = pytest.MonkeyPatch()
    patch.setenv(REPLICATE_DENSE_ENV, MODES[mode])
    torch.manual_seed(1234)
    model = tiny_family_model(TINY_MOE_FAMILIES["gpt_oss"], overrides={"num_hidden_layers": 2, "vocab_size": VOCAB})
    model = model.to(torch.bfloat16)
    model.config._attn_implementation = "eager"
    policy = mixed_precision_policy(torch.bfloat16, fp32_reduce=True, cast_forward_inputs=True)
    apply_fsdp2_per_layer(model, init_device_mesh("cpu", (RANKS,)), policy, False, IdentityParamSet())
    patch.undo()
    optimizer = AdamWBF16(decay_groups(model.named_parameters(), None, 0.0), lr=1e-3)
    for step in range(4):
        torch.manual_seed(100 * step + rank)
        model(input_ids=torch.randint(0, VOCAB, (2, 12))).logits.float().logsumexp(-1).mean().backward()
        complete_fsdp2_post_backward(fsdp2_param_groups(model))
        reshard_fsdp2_modules(model)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return {name: _whole(param) for name, param in model.named_parameters()}


def _adamw_rank(rank: int) -> None:
    sharded, replicated = _adamw_run("sharded", rank), _adamw_run("replicated", rank)
    assert sharded.keys() == replicated.keys()
    # Stochastic rounding keyed by each shard's offsets: without the rounding period every weight differs here.
    differ = [name for name, weight in sharded.items() if not torch.equal(weight, replicated[name])]
    assert not differ, differ


def test_replicated_weights_take_the_sharded_rounding():
    run_gloo_ranks(_adamw_rank, RANKS)


def _clip_rank(rank: int) -> None:
    """A replicated gradient is counted once in the clip's norm; a shard of one is summed over the ranks."""
    mesh = init_device_mesh("cpu", (RANKS,))
    whole = torch.arange(1.0, 5.0)
    params = []
    for placement in (Replicate(), Shard(0)):
        param = torch.nn.Parameter(distribute_tensor(torch.zeros(4), mesh, (placement,)))
        param.grad = distribute_tensor(whole, mesh, (placement,))
        params.append(param)
    clip = SimpleNamespace(
        _get_sharded_expert_param_ids=set,
        _tp_sharded_plain_param_ids=set,
        _device_mesh=None,
    )
    shards = GradientClippingMixin._bucket_grad_shards(clip, params)
    assert [len(shards["other"]), len(shards["fsdp_full"])] == [1, 1]
    other = sum(grad.pow(2).sum() for grad in shards["other"])
    sharded = sum(grad.pow(2).sum() for grad in shards["fsdp_full"])
    dist.all_reduce(sharded)
    assert other.item() == sharded.item() == whole.pow(2).sum().item()


def test_the_clip_counts_a_replicated_gradient_once():
    run_gloo_ranks(_clip_rank, RANKS)


def test_the_switch_reads_its_three_values(monkeypatch):
    for value, mode in (("0", None), ("1", "rows"), ("embedding", "embedding")):
        monkeypatch.setenv(REPLICATE_DENSE_ENV, value)
        assert resolve_replicate_dense() == mode
    monkeypatch.setenv(REPLICATE_DENSE_ENV, "2")
    with pytest.raises(ValueError, match="expected 0, 1 or embedding"):
        resolve_replicate_dense()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
