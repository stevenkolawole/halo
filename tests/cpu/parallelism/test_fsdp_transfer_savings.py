#!/usr/bin/env python
"""Fetching only the embedding rows a step uses, and gathering and reducing the output layer on its own, train the step
FSDP2 trains without them: SMPO's loss, signals and every rank's shard of every gradient on two ranks of a tiny
GPT-OSS, with pairs forwarded away from their rank and under each loss clip, then two clipped optimizer steps."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from datasets import Dataset
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor

from halo.distributed.fsdp import (
    IdentityParamSet,
    apply_fsdp2_per_layer,
    complete_fsdp2_post_backward,
    fsdp2_param_groups,
    mixed_precision_policy,
    reshard_fsdp2_modules,
)
from halo.distributed.transfer_savings import (
    EARLY_OUTPUT_LAYER_ENV,
    EMBEDDING_ROWS_ENV,
    keep_embedding_rows_on_their_owners,
    output_layer_for_its_own_group,
)
from halo.runtime.dtensor import to_local
from halo.trainers.preference import smpo as smpo_module
from halo.trainers.preference.smpo import SMPOTrainer
from tests.common.gloo import run_gloo_ranks
from tests.common.tiny_models import (
    TINY_DENSE_FAMILIES,
    TINY_MOE_FAMILIES,
    TINY_SLIDING_DENSE_FAMILIES,
    tiny_family_model,
)
from tests.cpu.trainers import test_smpo_row_layouts as layouts

RANKS = 2
SAVINGS = {
    "present": {},
    "embedding_rows": {EMBEDDING_ROWS_ENV: "1"},
    "early_output_layer": {EARLY_OUTPUT_LAYER_ENV: "1"},
    "both": {EMBEDDING_ROWS_ENV: "1", EARLY_OUTPUT_LAYER_ENV: "1"},
}
# Equal sums taken in another order, in fp32; gradients relative to the largest entry of their own tensor.
VALUE_TOL, GRAD_TOL = 2e-6, 1e-5
EMBEDDING, OUTPUT_LAYER = "model.embed_tokens.weight", "lm_head.weight"


def _wrapped(trainer: SMPOTrainer, mesh, switches: dict[str, str]) -> SMPOTrainer:
    """The trainer with FSDP2 over its model as the run wraps it, under ``switches``."""
    patch = pytest.MonkeyPatch()
    for name in (EMBEDDING_ROWS_ENV, EARLY_OUTPUT_LAYER_ENV):
        patch.setenv(name, switches.get(name, "0"))
    policy = mixed_precision_policy(torch.float32, fp32_reduce=True, cast_forward_inputs=True)
    apply_fsdp2_per_layer(trainer.model, mesh, policy, False, IdentityParamSet())
    patch.undo()
    return trainer


def _shards(model) -> dict[str, torch.Tensor]:
    """COLLECTIVE. This rank's shard of every gradient, once every group has reduced."""
    complete_fsdp2_post_backward(fsdp2_param_groups(model))
    grads = {name: param.grad for name, param in model.named_parameters() if param.grad is not None}
    assert all(isinstance(grad, DTensor) for grad in grads.values()), "a gradient was left unreduced"
    return {name: to_local(grad).clone() for name, grad in grads.items()}


def _step(trainer: SMPOTrainer, rows: range):
    trainer.model.zero_grad(set_to_none=True)
    loss, metrics, rewards = trainer.get_batch_loss_metrics(trainer.model, layouts._batch(trainer, rows))
    loss.backward()
    grads = _shards(trainer.model)
    reshard_fsdp2_modules(trainer.model)
    return {"loss": loss.detach(), "pair_rewards": rewards, **metrics}, grads


def _assert_same_step(actual, expected) -> None:
    (values, grads), (expected_values, expected_grads) = actual, expected
    assert values.keys() == expected_values.keys() and {"logps/chosen", "logps/rejected"} < values.keys()
    for name, value in expected_values.items():
        gap = (torch.as_tensor(values[name]) - torch.as_tensor(value)).abs().max().item()
        assert gap <= VALUE_TOL * max(1.0, torch.as_tensor(value).abs().max().item()), (name, gap)
    assert grads.keys() == expected_grads.keys() and {EMBEDDING, OUTPUT_LAYER} < grads.keys()
    for name, grad in expected_grads.items():
        assert grads[name].shape == grad.shape, name
        gap = (grads[name] - grad).abs().max().item() / max(grad.abs().max().item(), 1e-12)
        assert gap <= GRAD_TOL, (name, gap)


def _global_norm(grads: dict[str, torch.Tensor]) -> torch.Tensor:
    """COLLECTIVE. The norm a clip reads: every rank's shards together."""
    squares = sum(grad.double().pow(2).sum() for grad in grads.values())
    dist.all_reduce(squares)
    return squares.sqrt()


@layouts.reference_kernel()
def _step_rank(rank: int, tmp_path: str) -> None:
    mesh = init_device_mesh("cpu", (RANKS,))
    rows = range(rank * 4, rank * 4 + 4)
    moves, real = [], smpo_module.move_pairs
    pytest.MonkeyPatch().setattr(smpo_module, "move_pairs", lambda *call: moves.append(real(*call)) or moves[-1])
    for clips in sorted(layouts.CLIPS):
        trainers = {}
        for name, switches in SAVINGS.items():
            moving, _ = layouts._trainers(f"{tmp_path}/{clips}{name}", rank, **layouts.CLIPS[clips])
            trainers[name] = _wrapped(moving, mesh, switches)
        embedding = trainers["both"].model.get_input_embeddings()
        assert (
            embedding.weight.shape[0] == layouts.VOCAB
            and to_local(embedding.weight).shape[0] == layouts.VOCAB // RANKS
        )
        assert isinstance(trainers["both"].model.lm_head, FSDPModule)
        assert not isinstance(trainers["present"].model.lm_head, FSDPModule)
        for spread in layouts.SPREADS:
            dataset = Dataset.from_list(layouts._spread(spread))
            steps = {}
            for name, trainer in trainers.items():
                trainer.train_dataset = trainer._prepare_dataset(dataset, layouts._tokenizer(), trainer.args, "train")
                steps[name] = _step(trainer, rows)
            norm = _global_norm(steps["present"][1])
            for name in SAVINGS:
                layouts._on_every_rank(_assert_same_step, steps[name], steps["present"])
                assert _global_norm(steps[name][1]) == pytest.approx(norm.item(), rel=1e-6), (clips, spread, name)
            # A row no rank embedded keeps a zero gradient, and some row a rank embedded does not.
            used = steps["both"][1][EMBEDDING].abs().sum(1) > 0
            assert 0 < used.sum() < used.numel() or spread == "equal"
    assert any(moved is not None for _, moved in moves), "no pair was forwarded away from its rank"


def test_the_savings_train_the_step_fsdp2_trains(tmp_path):
    run_gloo_ranks(_step_rank, RANKS, str(tmp_path))


PAD = 5


def _padded_rank(rank: int) -> None:
    """The real GPT-OSS config names a padding token, and its embedding row takes no gradient."""
    mesh = init_device_mesh("cpu", (RANKS,))
    torch.manual_seed(7 + rank)
    input_ids = torch.randint(PAD + 1, layouts.VOCAB, (2, 12))
    input_ids[:, -3:] = PAD
    steps = {}
    for name in ("present", "embedding_rows"):
        torch.manual_seed(1234)
        model = tiny_family_model(
            TINY_MOE_FAMILIES["gpt_oss"], overrides={"num_hidden_layers": 2, "pad_token_id": PAD}
        )
        model.config._attn_implementation = "eager"
        assert model.get_input_embeddings().padding_idx == PAD
        model.get_input_embeddings().weight.data[PAD].normal_()
        _wrapped(SimpleNamespace(model=model), mesh, SAVINGS[name])
        logits = model(input_ids=input_ids).logits
        logits.logsumexp(-1).sum().backward()
        steps[name] = ({"logits": logits.detach()}, _shards(model))
    (values, grads), (expected_values, expected_grads) = steps["embedding_rows"], steps["present"]
    torch.testing.assert_close(values["logits"], expected_values["logits"], rtol=1e-5, atol=1e-6)
    assert grads.keys() == expected_grads.keys() and EMBEDDING in grads
    for name, grad in expected_grads.items():
        gap = (grads[name] - grad).abs().max().item() / max(grad.abs().max().item(), 1e-12)
        assert gap <= GRAD_TOL, (name, gap)
    if rank == 0:  # the padding row sits in the first rank's shard
        assert not grads[EMBEDDING][PAD].any() and grads[EMBEDDING].any()


def test_the_padding_row_takes_no_gradient():
    run_gloo_ranks(_padded_rank, RANKS)


def _full(param: torch.Tensor) -> torch.Tensor:
    """COLLECTIVE. A parameter's whole tensor."""
    return param.full_tensor().detach().clone() if isinstance(param, DTensor) else param.detach().clone()


@layouts.reference_kernel()
def _training_rank(rank: int, tmp_path: str) -> None:
    """Two optimizer steps of two micro-batches each, the gradient clipped by its norm over both ranks."""
    mesh = init_device_mesh("cpu", (RANKS,))
    args = {
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 2,
        "max_steps": 2,
        "learning_rate": 1e-2,
        "optim": "sgd",
        "max_grad_norm": 0.05,
        "logging_steps": 1,
        "save_strategy": "no",
        "train_sampling_strategy": "sequential",
        **layouts.CLIPS["partial_floor"],
    }
    runs = {}
    for name in ("present", "both"):
        moving, _ = layouts._trainers(f"{tmp_path}/{name}", rank, **args)
        trainer = _wrapped(moving, mesh, SAVINGS[name])
        trainer.train_dataset = trainer.train_dataset.select([2, 1, 0, 4, 5, 7, 3, 6])
        before = _full(trainer.model.lm_head.weight)
        trainer.train()
        reshard_fsdp2_modules(trainer.model)
        logs = [entry for entry in trainer.state.log_history if "logps/chosen" in entry]
        weights = {param_name: _full(param) for param_name, param in trainer.model.named_parameters()}
        assert not torch.equal(weights[OUTPUT_LAYER], before), "the run did not train"
        runs[name] = (logs, weights)
    (logs, weights), (expected_logs, expected_weights) = runs["both"], runs["present"]
    assert len(logs) == len(expected_logs) == 2 and weights.keys() == expected_weights.keys()
    for entry, expected in zip(logs, expected_logs, strict=True):
        assert entry.keys() == expected.keys() and "grad_norm" in entry
        assert entry["grad_norm"] > args["max_grad_norm"], "the clip did not bind"
        for key in entry:
            if key in ("loss", "grad_norm") or "/" in key:
                assert entry[key] == pytest.approx(expected[key], rel=1e-5, abs=1e-5), key
    for param_name, weight in expected_weights.items():
        torch.testing.assert_close(weights[param_name], weight, rtol=1e-5, atol=1e-6, msg=param_name)


def test_the_savings_take_the_same_clipped_optimizer_steps(tmp_path):
    run_gloo_ranks(_training_rank, RANKS, str(tmp_path))


DENSE = {**TINY_DENSE_FAMILIES, "mistral": TINY_SLIDING_DENSE_FAMILIES["mistral"]}


def _dense_rank(rank: int, family: str) -> None:
    """A dense model's step under FSDP2 with no switch set, where both savings now apply, against both off."""
    mesh = init_device_mesh("cpu", (RANKS,))
    torch.manual_seed(7 + rank)
    steps, applied = {}, {}
    for name in ("default", "off"):
        torch.manual_seed(1234)
        model = tiny_family_model(DENSE[family], overrides={"num_hidden_layers": 2})
        model.config._attn_implementation = "eager"
        input_ids = torch.randint(
            1, model.get_input_embeddings().num_embeddings, (2, 12), generator=torch.Generator().manual_seed(7 + rank)
        )
        patch = pytest.MonkeyPatch()
        for switch in (EMBEDDING_ROWS_ENV, EARLY_OUTPUT_LAYER_ENV):
            if name == "off":
                patch.setenv(switch, "0")
            else:
                patch.delenv(switch, raising=False)
        policy = mixed_precision_policy(torch.float32, fp32_reduce=True, cast_forward_inputs=True)
        apply_fsdp2_per_layer(model, mesh, policy, False, IdentityParamSet())
        patch.undo()
        applied[name] = isinstance(model.get_output_embeddings(), FSDPModule)
        logits = model(input_ids=input_ids, use_cache=False).logits
        logits.logsumexp(-1).sum().backward()
        steps[name] = (logits.detach(), _shards(model))
    tied = model.get_output_embeddings().weight is model.get_input_embeddings().weight
    assert applied == {"default": not tied, "off": False}, (family, applied)
    (logits, grads), (expected_logits, expected_grads) = steps["default"], steps["off"]
    torch.testing.assert_close(logits, expected_logits, rtol=1e-5, atol=1e-6)
    assert grads.keys() == expected_grads.keys()
    for name, grad in expected_grads.items():
        gap = (grads[name] - grad).abs().max().item() / max(grad.abs().max().item(), 1e-12)
        assert gap <= GRAD_TOL, (family, name, gap)


@pytest.mark.parametrize("family", sorted(DENSE))
def test_a_dense_model_trains_the_same_step_with_the_savings_on_by_default(family):
    run_gloo_ranks(_dense_rank, RANKS, family)


class _Tied(torch.nn.Module):
    """A model whose output layer reads its input embedding's weight, which neither saving covers."""

    def __init__(self):
        super().__init__()
        self.embed, self.head = torch.nn.Embedding(8, 4), torch.nn.Linear(4, 8, bias=False)
        self.head.weight = self.embed.weight

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.head


def test_the_savings_are_left_out_where_they_do_not_hold_unless_asked_for(monkeypatch):
    model, mesh = _Tied(), SimpleNamespace(ndim=1, size=lambda: 2)
    for name in (EMBEDDING_ROWS_ENV, EARLY_OUTPUT_LAYER_ENV):
        monkeypatch.delenv(name, raising=False)
    assert keep_embedding_rows_on_their_owners(model, mesh) is None
    assert output_layer_for_its_own_group(model) is None
    for name, apply in (
        (EMBEDDING_ROWS_ENV, lambda: keep_embedding_rows_on_their_owners(model, mesh)),
        (EARLY_OUTPUT_LAYER_ENV, lambda: output_layer_for_its_own_group(model)),
    ):
        monkeypatch.setenv(name, "1")
        with pytest.raises(ValueError, match="tied"):
            apply()
        monkeypatch.delenv(name)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
