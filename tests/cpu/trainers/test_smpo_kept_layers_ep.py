"""SMPO's kept layers on an expert-parallel model, with the halves on. The EP trainer checkpoints its layers itself
(reentrant, exchanges replayed from the scope) and clears ``args.gradient_checkpointing``; kept layers read the value
as configured. Kept layers overlap the halves, checkpointed ones run them in turn, and neither changes the step."""

import os
from unittest import mock

import pytest
import torch

from halo.distributed.expert_parallel import dual_batch
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.kept_layers import DeviceMemory
from halo.trainers.parallelism import mode_setup
from halo.trainers.parallelism.ep_layers import apply_checkpointing_args
from tests.common.ep_gloo import use_gloo_dispatch
from tests.common.flex_sliding import flex_sliding_kernels_on_cpu
from tests.common.gloo import run_gloo_ranks
from tests.cpu.trainers import test_smpo_expert_parallel_layouts as expert_parallel
from tests.cpu.trainers import test_smpo_row_layouts as layouts

RANKS = 2


def _ep_checkpointed(model, folder: str, attention: str, *, kept: bool):
    """The EP trainer's order: configured with checkpointing, then the layers checkpointed by the scope and the flag
    cleared, as _configure_distributed_modes leaves it."""
    trainer = layouts._trainer(model, folder, attention, gradient_checkpointing=True)
    expert_parallel.split_experts(trainer)
    enable_scoped_gradient_checkpointing(trainer.model, gradient_checkpointing_kwargs={"use_reentrant": True})
    apply_checkpointing_args(trainer.args, {"use_reentrant": True}, enabled=False)
    with mock.patch.object(torch.cuda, "is_available", lambda: True):
        assert trainer._resolve_kept_layers(trainer.model, trainer.args), "Gemma 4 keeps layers by default"
    trainer._keeps_layers = kept
    trainer.model.train()
    return trainer


def _gemma4_kept_layers_train_as_full_checkpointing(rank: int, tmp_path: str, usable: int) -> None:
    from halo.models.attention.sdpa_flex_sliding import SDPA_FLEX_SLIDING  # noqa: PLC0415

    use_gloo_dispatch()
    rows = range(4 * rank, 4 * rank + 4)
    with (
        mock.patch.dict(os.environ, {dual_batch.SWITCH: "1"}),  # Gemma 4's halves are off by default
        flex_sliding_kernels_on_cpu(),
        mock.patch.object(mode_setup, "apply_fsdp2_for_dp", lambda *args, **kwargs: False),
    ):
        model = layouts._gemma4("narrow")
        kept, plain = (
            _ep_checkpointed(model, f"{tmp_path}/{rank}{name}", SDPA_FLEX_SLIDING, kept=keeps)
            for name, keeps in (("kept", True), ("plain", False))
        )
        kept._kept_layers_memory = DeviceMemory(lambda: 0, lambda: 0, lambda: None, lambda: usable, lambda: 1)
        assert dual_batch.dual_batch_enabled(kept.model), "premise: the halves are on, as on the row"
        # Two steps: the first keeps one layer and measures the memory line, the second keeps what it allows.
        for _ in range(2):
            expected = layouts._step(plain, rows)
            actual = layouts._step(kept, rows)
            layouts._assert_same_step(actual, expected)
        layers, count = len(kept._kept_layers.layers), kept._kept_count
        assert count == (0 if usable == 0 else layers)
        # Every layer takes the halves in the forward; a checkpointed one again in its recompute, in turn.
        assert dual_batch.entered[0] == 2 * layers - count
        assert dual_batch.overlapped[0] == count, "kept layers overlap the halves, checkpointed ones do not"


@pytest.mark.parametrize("usable", [0, 10**15], ids=["keeps_none", "keeps_all"])
def test_gemma4_kept_layers_under_expert_parallel_checkpointing(tmp_path, usable):
    run_gloo_ranks(_gemma4_kept_layers_train_as_full_checkpointing, RANKS, str(tmp_path), usable)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", *os.environ.get("PYTEST_ARGS", "").split()]))
