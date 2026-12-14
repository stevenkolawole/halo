"""Starting the forward's first FSDP2 gathers at the top of a step leaves the training bitwise unchanged."""

import pytest
import torch
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.distributed.fsdp import IdentityParamSet, apply_fsdp2_per_layer
from halo.trainers.parallelism.first_gathers import first_forward_groups, start_first_gathers
from tests.common.gloo import run_gloo_ranks
from tests.common.models import TINY_QWEN3_CONFIG

STEPS = 4


def _train(rank: int, early: bool, reshard_after_forward: bool, out: str) -> None:
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG)).train()
    apply_fsdp2_per_layer(
        model, init_device_mesh("cpu", (2,)), MixedPrecisionPolicy(), reshard_after_forward, IdentityParamSet()
    )
    groups = first_forward_groups(model)
    names = {id(module): name for name, module in model.named_modules()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    generator = torch.Generator().manual_seed(1 + rank)
    losses, started = [], []
    for _ in range(STEPS):
        tokens = torch.randint(0, TINY_QWEN3_CONFIG["vocab_size"], (2, 24), generator=generator)
        if early:
            started.append(start_first_gathers(model, groups))
            pending = [module._get_fsdp_state()._fsdp_param_group._all_gather_result is not None for module in groups]
            assert all(pending) or started[-1] == 0
        loss = model(input_ids=tokens, labels=tokens).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(loss.detach())
    full = {name: param.full_tensor() for name, param in model.named_parameters()}
    if rank == 0:
        torch.save(
            {"losses": losses, "params": full, "groups": [names[id(m)] for m in groups], "started": started}, out
        )


def _run(tmp_path, early: bool, reshard_after_forward: bool) -> dict:
    out = str(tmp_path / f"early{int(early)}_reshard{int(reshard_after_forward)}.pt")
    run_gloo_ranks(_train, 2, early, reshard_after_forward, out)
    return torch.load(out)


@pytest.mark.parametrize("reshard_after_forward", [False, True], ids=["zero2", "zero3"])
def test_early_first_gathers_train_bitwise_equal(tmp_path, reshard_after_forward):
    plain, early = _run(tmp_path, False, reshard_after_forward), _run(tmp_path, True, reshard_after_forward)
    # The backbone, the first unit of layers and the output layer, in forward order (the root holds no weight here).
    assert early["groups"] == ["model", "model.layers.0", "lm_head"]
    # Lazy init happens in the first forward; every later step starts all three.
    assert early["started"] == [0] + [3] * (STEPS - 1)
    for a, b in zip(plain["losses"], early["losses"], strict=True):
        assert torch.equal(a, b)
    assert plain["params"].keys() == early["params"].keys()
    for name in plain["params"]:
        assert torch.equal(plain["params"][name], early["params"][name]), name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
