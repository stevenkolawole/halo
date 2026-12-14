#!/usr/bin/env python
"""KTO's prompt fork (``HALO_KTO_PROMPT_FORK``): the reference runs answer row j and KL row j from one copy of prompt j,
and the policy's KL rows resume from the prompt states its answer forward records. Loss, metrics, both models' KL
log-probs and every gradient equal the unforked step's, a KL row resumed from the wrong prompt or from a stale record
is caught, and the fork refuses what it cannot serve."""

import inspect
import textwrap

import pytest
import torch
from transformers.models.qwen3_5 import modeling_qwen3_5

from halo.models import segment_markers
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.trainers.preference import flat_kto, trl_preference
from halo.trainers.preference.kto_prompt_fork import PROMPT_FORK_ENV
from halo.trainers.preference.policy_graphs import POLICY_GRAPHS_ENV
from tests.cpu.trainers.test_kto_row_layouts import FA2, _batch, _step, _trainer

# Float64 end to end with the scan in float64 too; the CPU attention stand-in runs in float32, which is what is left. A
# gradient moves with the step's KL shift, so its gaps are the KL log-probs' times the loss's slope there.
FORK_TOL = {torch.float64: 1e-7, torch.float32: 2e-4}
GRADIENT_TOL = {torch.float64: 1e-6, torch.float32: 1e-3}


def _modeling_scan(function):
    """The modeling file's own scan under any wrappers (tree attention's, a hub kernel's dispatch)."""
    seen, queue = set(), [function]
    while queue:
        found = queue.pop(0)
        if id(found) in seen or not callable(found):
            continue
        seen.add(id(found))
        code = getattr(found, "__code__", None)
        if code is not None and code.co_filename == modeling_qwen3_5.__file__ and not code.co_freevars:
            return found
        queue += [
            getattr(found, "__wrapped__", None),
            *(cell.cell_contents for cell in getattr(found, "__closure__", None) or ()),
        ]
    raise AssertionError("no modeling scan under the module's torch_chunk_gated_delta_rule")


@pytest.fixture(autouse=True)
def segment_aware_cpu_kernels(monkeypatch):
    """The real gated-delta forward, given its markers: the CPU dispatch runs the torch conv and scan per document. The
    scan's float32 casts are swapped for float64, so a float64 model leaves only summation order between layouts."""
    monkeypatch.setattr(segment_markers, "GDN_SEGMENT_AWARE_BACKENDS", (("stand-in", lambda: True),))
    scan = _modeling_scan(modeling_qwen3_5.torch_chunk_gated_delta_rule)
    source = textwrap.dedent(inspect.getsource(scan)).replace("torch.float32", "torch.float64")
    compiled = compile(source, scan.__code__.co_filename, "exec")
    code = next(const for const in compiled.co_consts if getattr(const, "co_name", None) == scan.__name__)
    monkeypatch.setattr(scan, "__code__", code)


def _fork_trainer(tmp_path, monkeypatch, mode="both", *, batch=4, dtype=torch.float64, family="qwen3_5", **args):
    monkeypatch.setenv(PROMPT_FORK_ENV, mode)
    trainer = _trainer(tmp_path, family, FA2, per_device_train_batch_size=batch, **args)
    assert trainer._prompt_fork == mode
    for model in (trainer.model, trainer.ref_model):
        model.to(dtype)
    return trainer


def _kl_width(trainer, batch) -> int:
    with trainer._flat_forwards(batch) as answers:
        return answers["KL_input_ids"].size(1)


def _scored_step(trainer, batch, monkeypatch):
    """The step, the KL log-probs (the policy's, then the reference's) and the tokens each model's forwards ran."""
    kl_width, kl_logps, tokens = _kl_width(trainer, batch), [], {"policy": [], "reference": []}
    scored = trl_preference.flat_logprobs

    def record(flat, index, row_mask, logprobs):
        values = scored(flat, index, row_mask, logprobs)
        if index.size(1) == kl_width - 1:
            kl_logps.append(values.sum(-1).detach().clone())
        return values

    monkeypatch.setattr(trl_preference, "flat_logprobs", record)
    hooks = []
    for name, model in (("policy", trainer.model), ("reference", trainer.ref_model)):
        layer = decoder_layers(backbone_with_layers(model))[0]
        hooks.append(
            layer.register_forward_pre_hook(
                lambda _, args, kwargs, name=name: tokens[name].append(
                    (args or (kwargs["hidden_states"],))[0].shape[1]
                ),
                with_kwargs=True,
            )
        )
    try:
        step = _step(trainer, batch)
    finally:
        for hook in hooks:
            hook.remove()
        monkeypatch.setattr(trl_preference, "flat_logprobs", scored)
    assert len(kl_logps) == 2, "one KL scoring per model"
    return step, kl_logps, tokens


def _unforked(trainer, batch, monkeypatch):
    mode, trainer._prompt_fork = trainer._prompt_fork, "off"
    try:
        return _scored_step(trainer, batch, monkeypatch)
    finally:
        trainer._prompt_fork = mode


def _assert_same_step(actual, expected, tol, gradient_tol) -> None:
    (values, grads), (expected_values, expected_grads) = actual, expected
    assert values.keys() == expected_values.keys()
    for name, value in expected_values.items():
        gap = (torch.as_tensor(values[name]) - torch.as_tensor(value)).abs().max().item()
        assert gap <= tol * max(1.0, abs(float(value))), (name, gap)
    assert grads.keys() == expected_grads.keys() and any(".linear_attn." in name for name in grads)
    gaps = {
        name: ((grads[name] - grad).abs().max() / grad.abs().max().clamp(min=1e-12)).item()
        for name, grad in expected_grads.items()
    }
    worst = max(gaps, key=gaps.get)
    print(f"largest gradient gap {gaps[worst]:.3g} ({worst})")
    assert gaps[worst] <= gradient_tol, (worst, gaps[worst])


def _kl_gap(actual, expected) -> float:
    return max(((a - e).abs().max() / e.abs().max()).item() for a, e in zip(actual, expected, strict=True))


def _assert_same_kl(actual, expected, tol) -> None:
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=tol, atol=tol * want.abs().max().item())


def _shared_prompt_tokens(batch) -> int:
    """Tokens of the prompts (but their last) that answer row j and KL row j share, read off the batch."""
    cores = [
        (batch[f"{prefix}attention_mask"].sum(1) - batch[f"{prefix}completion_mask"].sum(1) - 1).tolist()
        for prefix in ("", "KL_")
    ]
    shared = 0
    for row, (core, kl_core) in enumerate(zip(*cores, strict=True)):
        if core == kl_core and torch.equal(batch["input_ids"][row, :core], batch["KL_input_ids"][row, :core]):
            shared += core
    return shared


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("mode", ["both", "reference"])
@pytest.mark.parametrize("batch_size", [2, 4])
def test_a_forked_step_trains_the_unforked_step(tmp_path, monkeypatch, batch_size, mode, dtype):
    """Batches of the long rows, one of them cut at max_length, whose KL row then holds another prompt and runs whole."""
    trainer = _fork_trainer(tmp_path, monkeypatch, mode, batch=batch_size, dtype=dtype)
    tol = FORK_TOL[dtype]
    for first in range(0, 8, batch_size):
        batch = _batch(trainer, range(first, first + batch_size))
        forked, forked_kl, forked_tokens = _scored_step(trainer, batch, monkeypatch)
        flat, flat_kl, flat_tokens = _unforked(trainer, batch, monkeypatch)
        print(f"\nrows {first}+{batch_size} {mode} {dtype}: KL log-probs {_kl_gap(forked_kl, flat_kl):.3g}")
        _assert_same_step(forked, flat, tol, GRADIENT_TOL[dtype])
        _assert_same_kl(forked_kl, flat_kl, tol)
        # The policy's answer forward is the unforked one, recording beside it: its log-probs are equal bit for bit.
        for name in ("logps/chosen", "logps/rejected"):
            if name in flat[0]:
                assert torch.equal(torch.as_tensor(forked[0][name]), torch.as_tensor(flat[0][name])), name
        assert len(flat_tokens["reference"]) == 2 and forked_tokens["reference"] == [
            sum(flat_tokens["reference"]) - _shared_prompt_tokens(batch)
        ]
        if mode == "both":
            assert forked_tokens["policy"][0] == flat_tokens["policy"][1]  # the answers, as unforked
            assert forked_tokens["policy"][1] < flat_tokens["policy"][0]  # the KL rows, from their prompts' ends
        else:
            assert forked_tokens["policy"] == flat_tokens["policy"]


def test_a_kl_row_resumed_from_the_wrong_prompt_is_caught(tmp_path, monkeypatch):
    """The mutation: each KL row continues the next pair's prompt, one row off, in both models."""
    trainer = _fork_trainer(tmp_path, monkeypatch)
    batch = _batch(trainer, range(4, 8))
    good, good_kl, _ = _scored_step(trainer, batch, monkeypatch)
    resolve = flat_kto.resolve_kl_prompts

    def one_row_off(answers, kl, same):
        prompts = resolve(answers, kl, same)
        forked = [row for row, prompt in enumerate(prompts) if prompt >= 0]
        assert len(forked) > 1
        following = dict(zip(forked, forked[1:] + forked[:1], strict=True))
        return [following.get(row, -1) for row in range(len(prompts))]

    monkeypatch.setattr(flat_kto, "resolve_kl_prompts", one_row_off)
    _, wrong_kl, _ = _scored_step(trainer, batch, monkeypatch)
    print(f"\nKL log-probs one row off: {_kl_gap(wrong_kl, good_kl):.3g}")
    for model in range(2):
        with pytest.raises(AssertionError):
            _assert_same_kl(wrong_kl[model : model + 1], good_kl[model : model + 1], 1e-3)


def test_a_kl_row_resumed_from_a_stale_record_is_caught(tmp_path, monkeypatch):
    """The policy's KL rows resume from the states its previous weights recorded."""
    trainer = _fork_trainer(tmp_path, monkeypatch)
    batch = _batch(trainer, range(4))
    resume, kept = flat_kto.build_kl_resume_row, []

    def keeping(states, *args, **kwargs):
        kept.append(states)
        return resume(kept[0], *args, **kwargs)

    monkeypatch.setattr(flat_kto, "build_kl_resume_row", keeping)
    _scored_step(trainer, batch, monkeypatch)
    with torch.no_grad():
        for parameter in trainer.model.parameters():
            parameter.mul_(1.05)
    _, stale_kl, _ = _scored_step(trainer, batch, monkeypatch)
    assert len(kept) == 2 and kept[0] is not kept[1]
    monkeypatch.setattr(flat_kto, "build_kl_resume_row", resume)
    _, fresh_kl, _ = _unforked(trainer, batch, monkeypatch)
    print(f"\npolicy KL log-probs from a stale record: {_kl_gap(stale_kl[:1], fresh_kl[:1]):.3g}")
    with pytest.raises(AssertionError):
        _assert_same_kl(stale_kl[:1], fresh_kl[:1], 1e-3)


def test_padded_policy_rows_record_and_resume(tmp_path, monkeypatch):
    monkeypatch.setenv(POLICY_GRAPHS_ENV, "padded")
    trainer = _fork_trainer(tmp_path, monkeypatch)
    batch = _batch(trainer, range(4))
    forked, forked_kl, _ = _scored_step(trainer, batch, monkeypatch)
    flat, flat_kl, _ = _unforked(trainer, batch, monkeypatch)
    _assert_same_step(forked, flat, FORK_TOL[torch.float64], GRADIENT_TOL[torch.float64])
    _assert_same_kl(forked_kl, flat_kl, FORK_TOL[torch.float64])


def test_the_policy_fork_refuses_captured_policy_graphs(tmp_path, monkeypatch):
    monkeypatch.setattr(
        flat_kto.FlatKTOMixin,
        "_configure_policy_graphs",
        lambda self, _: setattr(self, "_policy_graph_mode", "captured"),
    )
    with pytest.raises(ValueError, match="records its prompt states"):
        _fork_trainer(tmp_path / "both", monkeypatch, "both")
    assert _fork_trainer(tmp_path / "reference", monkeypatch, "reference")._policy_graph_mode == "captured"


@pytest.mark.parametrize(
    ("mode", "args", "environment", "match"),
    [
        ("both", {"loss_type": "apo_zero_unpaired"}, {}, "no KL rows"),
        ("both", {}, {flat_kto.HOST_LAYOUT_ENV: "0"}, "on the host"),
        ("tree", {}, {}, "none of"),
    ],
)
def test_the_fork_refuses_what_it_cannot_serve(tmp_path, monkeypatch, mode, args, environment, match):
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv(PROMPT_FORK_ENV, mode)
    with pytest.raises(ValueError, match=match):
        _trainer(tmp_path, "qwen3_5", FA2, **args)


def test_the_fork_is_off_unless_set(tmp_path, monkeypatch):
    monkeypatch.delenv(PROMPT_FORK_ENV, raising=False)
    assert _trainer(tmp_path, "qwen3_5", FA2)._prompt_fork == "off"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
