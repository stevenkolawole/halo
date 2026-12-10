#!/usr/bin/env python
"""The flex-sliding attention on every masked causal layer: Step-3.7's full layers on FlexAttention, and Gemma 4's
head_dim-512 global layers past the matmul budget on the per-document kernel, on rows of documents and on tree rows
that share each pair's prompt. Outputs stay within SDPA's error against fp64, documents stay bitwise isolated, and
nothing compiles after the warm-up.
"""

from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.flex_attention import flex_attention
from transformers import Gemma4ForCausalLM, Gemma4TextConfig, Step3p7Config, Step3p7ForConditionalGeneration

from halo.data.collators.smpo import share_pair_prompts
from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.backend_setup import patch_sdpa_for_wide_heads
from halo.models.attention.sdpa_flex_sliding import (
    register_flex_sliding_attention,
    tree_key_bounds,
    warm_flex_sliding_kernels,
    warm_flex_tree_kernels,
)
from halo.models.attention.tree import install_tree_attention
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from tests.common.attention_stubs import causal_attention
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_GEMMA4_WIDE_HEAD_CONFIG, TINY_STEP3P7_CONFIG, TINY_STEP3P7_VISION_CONFIG
from tests.common.numerics import fro_rel_err

LAYERS = TINY_STEP3P7_CONFIG["num_hidden_layers"]
PACKINGS = ([150, 30, 90], [100, 7, 200])
GEMMA4_LAYER_TYPES = ["sliding_attention", "full_attention"]
GEMMA4_GLOBAL_LAYERS = GEMMA4_LAYER_TYPES.count("full_attention")
GEMMA4_VOCAB = TINY_GEMMA4_WIDE_HEAD_CONFIG["vocab_size"]


def _step3p7(attn: str) -> Step3p7ForConditionalGeneration:
    config = Step3p7Config(text_config=dict(TINY_STEP3P7_CONFIG), vision_config=dict(TINY_STEP3P7_VISION_CONFIG))
    config.text_config._attn_implementation = attn
    config.vision_config._attn_implementation = "sdpa"
    return Step3p7ForConditionalGeneration(config).cuda()


def _counting(function, calls: list):
    """Proof the path under test ran: a silent fallback to SDPA would reproduce the SDPA model exactly."""
    return lambda *args, **kwargs: calls.append(1) or function(*args, **kwargs)


def _packed(lengths: list[int], vocab: int = TINY_STEP3P7_CONFIG["vocab_size"]) -> dict:
    generator = torch.Generator().manual_seed(sum(lengths))
    ids = torch.randint(3, vocab, (1, sum(lengths)), generator=generator).cuda()
    position_ids = torch.cat([torch.arange(n) for n in lengths]).unsqueeze(0).cuda()
    return {"input_ids": ids, "position_ids": position_ids, "labels": ids}


def _padded(lengths: list[int], vocab: int = TINY_STEP3P7_CONFIG["vocab_size"]) -> dict:
    generator = torch.Generator().manual_seed(sum(lengths) + 1)
    seq = max(lengths)
    ids = torch.randint(3, vocab, (len(lengths), seq), generator=generator).cuda()
    attention_mask = (torch.arange(seq)[None] < torch.tensor(lengths)[:, None]).long().cuda()
    return {"input_ids": ids, "attention_mask": attention_mask, "labels": ids.masked_fill(attention_mask == 0, -100)}


def _loss_and_grads(model, batch: dict):
    model.zero_grad(set_to_none=True)
    out = model(**batch, use_cache=False)
    out.loss.backward()
    return out.loss.detach(), {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}


def _document_mask(lengths: list[int], window: int | None) -> torch.Tensor:
    document = torch.cat([torch.full((n,), i) for i, n in enumerate(lengths)]).cuda()
    pos = torch.arange(document.numel(), device="cuda")
    mask = (document[:, None] == document[None]) & (pos[None] <= pos[:, None])
    return mask & (pos[:, None] - pos[None] < window) if window else mask


def test_step3p7_matches_sdpa(batch: dict, flex_calls: int):
    """Uncompiled (fp32-exact) FlexAttention must match to fp32 round-off, with ``flex_calls`` layers on it."""
    name = register_flex_sliding_attention()
    torch.manual_seed(0)
    reference = _step3p7("sdpa").float()
    candidate = _step3p7(name).float()
    candidate.load_state_dict(reference.state_dict())
    calls = []
    with patch.object(sdpa_flex_sliding, "_compiled_flex", _counting(flex_attention, calls)):
        loss, grads = _loss_and_grads(candidate, batch)
    ref_loss, ref_grads = _loss_and_grads(reference, batch)
    assert len(calls) == flex_calls, f"{len(calls)} FlexAttention calls, want {flex_calls}"
    torch.testing.assert_close(loss, ref_loss, rtol=1e-5, atol=1e-6)
    assert grads.keys() == ref_grads.keys()
    for key in ref_grads:
        assert fro_rel_err(grads[key], ref_grads[key]) < 1e-3, key


def _errors(out, grads, expected, expected_grads):
    return [fro_rel_err(out, expected)] + [fro_rel_err(g, e) for g, e in zip(grads, expected_grads, strict=True)]


def test_real_shapes_match_fp64_no_worse_than_sdpa():
    """Within 1.5x mem-efficient SDPA's error against fp64 per-document attention. Head counts are cut to one KV head
    per call so the reference fits; the kernel's numerics do not depend on the count."""
    lengths = [1500, 900, 1200, 496]
    seq = sum(lengths)
    for group, window in ((12, 512), (8, None)):
        generator = torch.Generator(device="cuda").manual_seed(group)
        shape = {"device": "cuda", "dtype": torch.bfloat16, "generator": generator}
        q = torch.randn(1, group, seq, 128, **shape).requires_grad_()
        k = torch.randn(1, 1, seq, 128, **shape).requires_grad_()
        v = torch.randn(1, 1, seq, 128, **shape).requires_grad_()
        grad = torch.randn(1, seq, group, 128, **shape)
        mask = _document_mask(lengths, window)
        scale = 128**-0.5

        q64, k64, v64 = (t.detach().double().requires_grad_() for t in (q, k, v))
        scores = (q64 @ k64.transpose(-1, -2)) * scale
        expected = (torch.softmax(scores.masked_fill(~mask, float("-inf")), -1) @ v64).transpose(1, 2)
        expected.backward(grad.double())
        expected_grads = (q64.grad, k64.grad, v64.grad)
        del scores

        out, _ = sdpa_flex_sliding.flex_sliding_attention(
            causal_attention(group, 1, 128, scale, window),
            q,
            k,
            v,
            mask[None, None],
            scaling=scale,
            sliding_window=window,
        )
        out.backward(grad)
        flex = _errors(out, (q.grad, k.grad, v.grad), expected, expected_grads)

        q2, k2, v2 = (t.detach().clone().requires_grad_() for t in (q, k, v))
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            ref = torch.nn.functional.scaled_dot_product_attention(
                q2, k2.expand(-1, group, -1, -1), v2.expand(-1, group, -1, -1), attn_mask=mask, scale=scale
            ).transpose(1, 2)
        ref.backward(grad)
        sdpa = _errors(ref, (q2.grad, k2.grad, v2.grad), expected, expected_grads)
        for label, got, floor in zip(("output", "dq", "dk", "dv"), flex, sdpa, strict=True):
            assert got <= 1.5 * floor + 1e-4, f"window={window} {label}: flex {got:.2e} against SDPA's {floor:.2e}"


def test_documents_are_isolated_bitwise():
    """On a full and a sliding call (the premise: the perturbed document's own output moves)."""
    lengths = [700, 300, 500]
    seq, first = sum(lengths), lengths[0]
    for window in (None, 256):
        generator = torch.Generator(device="cuda").manual_seed(seq)
        shape = {"device": "cuda", "dtype": torch.bfloat16, "generator": generator}
        q, k, v = (torch.randn(1, heads, seq, 128, **shape) for heads in (8, 2, 2))
        mask = _document_mask(lengths, window)[None, None]
        with torch.no_grad():
            out, _ = sdpa_flex_sliding.flex_sliding_attention(
                causal_attention(8, 2, 128, sliding_window=window), q, k, v, mask, scaling=1.0, sliding_window=window
            )
            q[:, :, :first] += 1.0
            k[:, :, :first] -= 1.0
            v[:, :, :first] *= 2.0
            moved, _ = sdpa_flex_sliding.flex_sliding_attention(
                causal_attention(8, 2, 128, sliding_window=window),
                q,
                k,
                v,
                mask.clone(),
                scaling=1.0,
                sliding_window=window,
            )
        assert not torch.equal(moved[:, :first], out[:, :first]), "premise: the perturbed document changed"
        assert torch.equal(moved[:, first:], out[:, first:]), f"window={window}: another document moved"


def test_one_warmup_serves_a_step3p7_run():
    """The warm-up compiles a training and a forward-only graph per call the model's layers make; after it nothing
    compiles."""
    name = register_flex_sliding_attention()
    torch.manual_seed(0)
    model = _step3p7(name).to(torch.bfloat16)
    torch._dynamo.reset()
    counters = torch._dynamo.utils.counters
    counters.clear()
    warm_flex_sliding_kernels(model, dtype=torch.bfloat16)
    calls = sdpa_flex_sliding.flex_attention_calls(model)
    assert len(calls) == 2, calls  # Premise: one full and one sliding signature.
    flex = []
    with (
        patch.object(torch._dynamo.config, "error_on_recompile", True),
        patch.object(sdpa_flex_sliding, "_compiled_flex", _counting(sdpa_flex_sliding._compiled_flex, flex)),
    ):
        for batch in (_packed([300, 150, 40]), _packed([129]), _packed([700]), _padded([260, 140])):
            _loss_and_grads(model, batch)
            with torch.no_grad():
                model(**batch, use_cache=False)
    assert flex, "premise: the run took FlexAttention"
    graphs = counters["stats"]["unique_graphs"]
    assert graphs == 2 * len(calls), f"{graphs} compiled graphs; the warm-up compiles two per call"


def test_an_unwarmed_head_count_compiles_nothing():
    """On an unsharded module, a call carrying half the heads is not what the warm-up compiled: it must compile nothing
    (Dynamo raises on any compile here) and match SDPA, while the module's own call runs FlexAttention."""
    name = register_flex_sliding_attention()
    torch.manual_seed(0)
    model = _step3p7(name).to(torch.bfloat16)
    torch._dynamo.reset()
    counters = torch._dynamo.utils.counters
    counters.clear()
    warm_flex_sliding_kernels(model, dtype=torch.bfloat16)
    warmed = counters["stats"]["unique_graphs"]
    module, call = next(
        (m, c)
        for m, c in ((m, sdpa_flex_sliding._flex_call(m)) for m in model.modules())
        if c is not None and c.heads % 2 == 0 and c.kv_heads % 2 == 0
    )
    heads, kv_heads, dim, window, scaling = call.heads, call.kv_heads, call.head_dim, call.window, call.scaling
    lengths = [200, 100]
    seq = sum(lengths)
    mask = _document_mask(lengths, window)
    for tp, flex_calls in ((1, 1), (2, 0)):
        generator = torch.Generator(device="cuda").manual_seed(tp)
        shape = {"device": "cuda", "dtype": torch.bfloat16, "generator": generator}
        q = torch.randn(1, heads // tp, seq, dim, **shape).requires_grad_()
        k = torch.randn(1, kv_heads // tp, seq, dim, **shape).requires_grad_()
        v = torch.randn(1, kv_heads // tp, seq, dim, **shape).requires_grad_()
        flex = []
        with (
            patch.object(torch._dynamo.config, "error_on_recompile", True),
            patch.object(sdpa_flex_sliding, "_compiled_flex", _counting(sdpa_flex_sliding._compiled_flex, flex)),
        ):
            out, _ = sdpa_flex_sliding.flex_sliding_attention(
                module, q, k, v, mask[None, None], scaling=scaling, sliding_window=window
            )
            out.sum().backward()
        assert len(flex) == flex_calls, f"tp={tp}: {len(flex)} FlexAttention calls, want {flex_calls}"
        group = q.shape[1] // k.shape[1]
        ref = torch.nn.functional.scaled_dot_product_attention(
            q.detach(),
            k.detach().repeat_interleave(group, 1),
            v.detach().repeat_interleave(group, 1),
            attn_mask=mask,
            scale=scaling,
        ).transpose(1, 2)
        assert fro_rel_err(out.detach(), ref) < 2e-2, f"tp={tp}: differs from SDPA"
    graphs = counters["stats"]["unique_graphs"]
    assert graphs == warmed, f"{graphs} compiled graphs after the warm-up's {warmed}"


def _gemma4(attn: str) -> Gemma4ForCausalLM:
    config = Gemma4TextConfig(**TINY_GEMMA4_WIDE_HEAD_CONFIG, layer_types=GEMMA4_LAYER_TYPES)
    config._attn_implementation = attn
    return Gemma4ForCausalLM(config).cuda()


def test_gemma4_packed_globals_match_sdpa(batch: dict, varlen_calls: int):
    """Past the matmul budget (patched to 0) the global layers run the per-document kernel, ``varlen_calls`` times, and
    match SDPA, both on the mem-efficient kernel as the Gemma 4 loader pins it."""
    patch_sdpa_for_wide_heads()
    name = register_flex_sliding_attention()
    torch.manual_seed(0)
    reference = _gemma4("sdpa").float()
    candidate = _gemma4(name).float()
    candidate.load_state_dict(reference.state_dict())
    calls = []
    varlen = _counting(sdpa_flex_sliding._VarlenCausalAttention.apply, calls)
    with (
        patch.object(sdpa_flex_sliding, "MATMUL_GLOBAL_BUDGET_BYTES", 0),
        patch.object(sdpa_flex_sliding, "_compiled_flex", flex_attention),
        patch.object(sdpa_flex_sliding._VarlenCausalAttention, "apply", varlen),
    ):
        loss, grads = _loss_and_grads(candidate, batch)
    ref_loss, ref_grads = _loss_and_grads(reference, batch)
    assert len(calls) == varlen_calls, f"{len(calls)} per-document calls, want {varlen_calls}"
    torch.testing.assert_close(loss, ref_loss, rtol=1e-5, atol=1e-6)
    assert grads.keys() == ref_grads.keys()
    for key in ref_grads:
        assert fro_rel_err(grads[key], ref_grads[key]) < 1e-3, key


def test_a_warmed_gemma4_past_the_budget_runs_without_compiling():
    """After the warm-up, packed forwards and backwards and a forward-only pass leave its graphs the only ones."""
    patch_sdpa_for_wide_heads()
    name = register_flex_sliding_attention()
    torch.manual_seed(0)
    model = _gemma4(name).to(torch.bfloat16)
    torch._dynamo.reset()
    counters = torch._dynamo.utils.counters
    counters.clear()
    warm_flex_sliding_kernels(model, dtype=torch.bfloat16)
    calls = []
    with (
        patch.object(torch._dynamo.config, "error_on_recompile", True),
        patch.object(sdpa_flex_sliding, "MATMUL_GLOBAL_BUDGET_BYTES", 0),
        patch.object(
            sdpa_flex_sliding._VarlenCausalAttention,
            "apply",
            _counting(sdpa_flex_sliding._VarlenCausalAttention.apply, calls),
        ),
    ):
        for lengths in ([300, 150, 40], [129, 1, 64], [700, 5]):
            batch = _packed(lengths, GEMMA4_VOCAB)
            _loss_and_grads(model, batch)
            with torch.no_grad():
                model(**batch, use_cache=False)
    assert len(calls) == 3 * 2 * GEMMA4_GLOBAL_LAYERS, "premise: every global layer ran the per-document kernel"
    graphs = counters["stats"]["unique_graphs"]
    assert graphs == 2 * len(sdpa_flex_sliding.flex_attention_calls(model)), f"{graphs} compiled graphs"


def _rms_normed(*shape, generator) -> torch.Tensor:
    x = torch.randn(*shape, device="cuda", generator=generator)
    return (x * x.pow(2).mean(-1, keepdim=True).rsqrt()).bfloat16()


def _per_document_reference(q, k, v, rows: list[list[int]], scale: float) -> torch.Tensor:
    """On the math kernel, the only one taking fp64, which the Gemma 4 checks' process-wide SDPA pin turns off."""
    group = q.shape[1] // k.shape[1]
    out = []
    with sdpa_kernel([SDPBackend.MATH]):
        for row, lengths in enumerate(rows):
            documents, start = [], 0
            for n in lengths:
                span = slice(start, start + n)
                documents.append(
                    torch.nn.functional.scaled_dot_product_attention(
                        q[row : row + 1, :, span],
                        k[row : row + 1, :, span].repeat_interleave(group, 1),
                        v[row : row + 1, :, span].repeat_interleave(group, 1),
                        is_causal=True,
                        scale=scale,
                    )
                )
                start += n
            out.append(torch.cat(documents, dim=2))
    return torch.cat(out).transpose(1, 2)


def _packed_rows_mask(rows: list[list[int]]) -> torch.Tensor:
    return torch.stack([_document_mask(lengths, None) for lengths in rows])[:, None]


def test_gemma4_global_shapes_match_fp64_no_worse_than_sdpa():
    """Within 1.5x mem-efficient SDPA's error against fp64. Different splits, so the boundaries cross the batch. One KV
    head with its 8 query heads (Gemma 4's ratio) keeps the reference small."""
    rows = [[1500, 900, 1200, 496], [4000, 96]]
    group, seq, dim, scale = 8, 4096, 512, 1.0
    generator = torch.Generator(device="cuda").manual_seed(0)
    q = _rms_normed(2, group, seq, dim, generator=generator).requires_grad_()
    k = _rms_normed(2, 1, seq, dim, generator=generator).requires_grad_()
    v = _rms_normed(2, 1, seq, dim, generator=generator).requires_grad_()
    grad = torch.randn(2, seq, group, dim, device="cuda", generator=generator).bfloat16()
    mask = _packed_rows_mask(rows)

    q64, k64, v64 = (t.detach().double().requires_grad_() for t in (q, k, v))
    expected = _per_document_reference(q64, k64, v64, rows, scale)
    expected.backward(grad.double())
    expected_grads = (q64.grad, k64.grad, v64.grad)

    calls = []
    with (
        patch.object(sdpa_flex_sliding, "MATMUL_GLOBAL_BUDGET_BYTES", 0),
        patch.object(
            sdpa_flex_sliding._VarlenCausalAttention,
            "apply",
            _counting(sdpa_flex_sliding._VarlenCausalAttention.apply, calls),
        ),
    ):
        out, _ = sdpa_flex_sliding.flex_sliding_attention(
            causal_attention(group, 1, dim, scale), q, k, v, mask, scaling=scale
        )
    assert calls == [1], "the call must take the per-document kernel"
    out.backward(grad)
    varlen = _errors(out, (q.grad, k.grad, v.grad), expected, expected_grads)

    q2, k2, v2 = (t.detach().clone().requires_grad_() for t in (q, k, v))
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        ref = torch.nn.functional.scaled_dot_product_attention(
            q2, k2.expand(-1, group, -1, -1), v2.expand(-1, group, -1, -1), attn_mask=mask, scale=scale
        ).transpose(1, 2)
    ref.backward(grad)
    sdpa = _errors(ref, (q2.grad, k2.grad, v2.grad), expected, expected_grads)
    for label, got, floor in zip(("output", "dq", "dk", "dv"), varlen, sdpa, strict=True):
        assert got <= 1.5 * floor + 1e-4, f"{label}: per-document {got:.2e} against SDPA's {floor:.2e}"


def test_gemma4_global_documents_are_isolated_bitwise():
    """Including the second row's (the premise: the perturbed document's own output moves)."""
    rows = [[700, 300, 500], [1000, 500]]
    seq, first, group = 1500, 700, 8
    generator = torch.Generator(device="cuda").manual_seed(1)
    q = _rms_normed(2, group, seq, 512, generator=generator)
    k = _rms_normed(2, 1, seq, 512, generator=generator)
    v = _rms_normed(2, 1, seq, 512, generator=generator)
    mask = _packed_rows_mask(rows)
    with torch.no_grad(), patch.object(sdpa_flex_sliding, "MATMUL_GLOBAL_BUDGET_BYTES", 0):
        out, _ = sdpa_flex_sliding.flex_sliding_attention(causal_attention(group, 1, 512), q, k, v, mask, scaling=1.0)
        q[0, :, :first] *= 2.0
        k[0, :, :first] *= -1.0
        v[0, :, :first] += 1.0
        moved, _ = sdpa_flex_sliding.flex_sliding_attention(
            causal_attention(group, 1, 512), q, k, v, mask.clone(), scaling=1.0
        )
    assert not torch.equal(moved[0, :first], out[0, :first]), "premise: the perturbed document changed"
    assert torch.equal(moved[0, first:], out[0, first:]), "another document of the row moved"
    assert torch.equal(moved[1], out[1]), "the other row moved"


# (prompt, chosen, rejected) per pair, as SMPO's shared row holds them: a prompt longer than the window, one shorter,
# and one of a single token.
TREE_PAIRS = [(1500, 900, 1300), (300, 700, 200), (1, 500, 600)]


def _shared_row(pairs: list[tuple[int, int, int]], window: int | None) -> tuple[torch.Tensor, dict]:
    """``position_ids`` and plan of SMPO's shared row of these pairs (``share_pair_prompts``)."""
    rows = [[prompt, prompt + chosen, prompt + rejected] for prompt, chosen, rejected in pairs]
    width = max(max(row) for row in rows)
    tokens, plan = share_pair_prompts(rows, width, sliding_window=window)
    return (tokens % width)[None].cuda(), _on_cuda(plan)


def _on_cuda(plan):
    if isinstance(plan, dict):
        return {name: _on_cuda(part) for name, part in plan.items()}
    return plan.cuda() if torch.is_tensor(plan) else plan


def _tree_reference(q, k, v, plan: dict, window: int | None, scale: float) -> torch.Tensor:
    """Fp64 math SDPA over the keys gathered for each path, under the dense mask of their bounds."""
    part = plan["sliding" if window else "full"]
    first, last = tree_key_bounds(plan, part, window, q.shape[2])
    keys = torch.arange(len(part["k_index"]), device="cuda")
    mask = (keys[None] >= first[:, None]) & (keys[None] <= last[:, None])
    group = q.shape[1] // k.shape[1]
    k, v = (t.index_select(2, part["k_index"]).repeat_interleave(group, 1) for t in (k, v))
    with sdpa_kernel([SDPBackend.MATH]):
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
    return out.transpose(1, 2), mask


def test_gemma4_tree_calls_match_fp64_no_worse_than_sdpa():
    """A shared-prompt row's sliding call (head_dim 256, window 1,024) on FlexAttention and its global call (head_dim
    512, past the budget) on the bottom-right per-sequence kernel, each within 1.5x mem-efficient SDPA's error against
    fp64 under the same gathered keys."""
    patch_sdpa_for_wide_heads()
    for dim, window, group in ((256, 1024, 2), (512, None, 8)):
        _, plan = _shared_row(TREE_PAIRS, window)
        seq = int(plan["cu_seqlens_q"][-1])
        generator = torch.Generator(device="cuda").manual_seed(dim)
        q = _rms_normed(1, group, seq, dim, generator=generator).requires_grad_()
        k = _rms_normed(1, 1, seq, dim, generator=generator).requires_grad_()
        v = _rms_normed(1, 1, seq, dim, generator=generator).requires_grad_()
        grad = torch.randn(1, seq, group, dim, device="cuda", generator=generator).bfloat16()
        q64, k64, v64 = (t.detach().double().requires_grad_() for t in (q, k, v))
        expected, mask = _tree_reference(q64, k64, v64, plan, window, 1.0)
        expected.backward(grad.double())
        expected_grads = (q64.grad, k64.grad, v64.grad)

        flex_calls, varlen_calls = [], []
        module = causal_attention(group, 1, dim, 1.0, sliding_window=window)
        with (
            patch.object(sdpa_flex_sliding, "MATMUL_GLOBAL_BUDGET_BYTES", 0),
            patch.object(sdpa_flex_sliding, "_flash_sliding_kernel", lambda *_: None),  # FlexAttention under test
            patch.object(sdpa_flex_sliding, "wide_tree_flex_enabled", lambda: False),  # the per-sequence kernel
            patch.object(sdpa_flex_sliding, "_compiled_flex", _counting(flex_attention, flex_calls)),
            patch.object(
                sdpa_flex_sliding._VarlenCausalAttention,
                "apply",
                _counting(sdpa_flex_sliding._VarlenCausalAttention.apply, varlen_calls),
            ),
        ):
            out, _ = sdpa_flex_sliding.flex_sliding_attention(
                module, q, k, v, None, scaling=1.0, sliding_window=window, **{TREE_ATTENTION_KEY: plan}
            )
        assert (len(flex_calls), len(varlen_calls)) == ((1, 0) if window else (0, 1)), "the kernel under test ran"
        out.backward(grad)
        got = _errors(out, (q.grad, k.grad, v.grad), expected, expected_grads)

        part = plan["sliding" if window else "full"]
        q2, k2, v2 = (t.detach().clone().requires_grad_() for t in (q, k, v))
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
            ref = torch.nn.functional.scaled_dot_product_attention(
                q2,
                k2.index_select(2, part["k_index"]).expand(-1, group, -1, -1),
                v2.index_select(2, part["k_index"]).expand(-1, group, -1, -1),
                attn_mask=mask,
                scale=1.0,
            ).transpose(1, 2)
        ref.backward(grad)
        sdpa = _errors(ref, (q2.grad, k2.grad, v2.grad), expected, expected_grads)
        for label, error, floor in zip(("output", "dq", "dk", "dv"), got, sdpa, strict=True):
            assert error <= 1.5 * floor + 1e-4, f"head_dim {dim} {label}: {error:.2e} against SDPA's {floor:.2e}"


# A row of the size the kit's Gemma 4 SMPO row forwards per GPU (about 3,500 tokens, 4 pairs), and the long pairs above.
FLASH_ROWS = ([(500, 250, 200), (900, 400, 350), (200, 150, 120), (300, 80, 50)], TREE_PAIRS)


def _flash_kernels() -> dict:
    """FA3's and FA2's varlen kernels, each that imports: the first is the one the module picks, the second its fallback."""
    kernels = {}
    try:
        from flash_attn_interface import flash_attn_varlen_func as fa3  # noqa: PLC0415

        kernels["fa3"] = fa3
    except ImportError:
        pass
    try:
        from flash_attn import flash_attn_varlen_func as fa2  # noqa: PLC0415

        kernels["fa2"] = fa2
    except ImportError:
        pass
    assert kernels, "premise: a FlashAttention varlen kernel imports on this GPU"
    return kernels


def _flash_or_flex(q, k, v, plan, window, grad, kernel):
    """The sliding call of a shared row on a FlashAttention varlen ``kernel``, or on FlexAttention for ``None``, with
    its gradients."""
    q, k, v = (t.detach().clone().requires_grad_() for t in (q, k, v))
    module = causal_attention(q.shape[1], k.shape[1], q.shape[-1], 1.0, sliding_window=window)
    flash_calls, flex_calls = [], []
    flash = kernel is not None
    choice = (lambda *_: _counting(kernel, flash_calls)) if flash else (lambda *_: None)
    with (
        patch.object(sdpa_flex_sliding, "_flash_sliding_kernel", choice),
        patch.object(sdpa_flex_sliding, "_compiled_flex", _counting(flex_attention, flex_calls)),
    ):
        out, _ = sdpa_flex_sliding.flex_sliding_attention(
            module, q, k, v, None, scaling=1.0, sliding_window=window, **{TREE_ATTENTION_KEY: plan}
        )
    assert (len(flash_calls), len(flex_calls)) == ((1, 0) if flash else (0, 1)), "the kernel under test ran"
    out.backward(grad)
    return out, (q.grad, k.grad, v.grad)


def test_gemma4_sliding_tree_call_on_flash_matches_fp64_no_worse_than_flex():
    """A shared-prompt row's sliding call at Gemma 4's shapes (16 query and 8 KV heads of 256, window 1,024) on
    FlashAttention's varlen kernel, within 1.5x FlexAttention's error against fp64 under the same gathered keys."""
    window = 1024
    for pairs in FLASH_ROWS:
        _, plan = _shared_row(pairs, window)
        seq = int(plan["cu_seqlens_q"][-1])
        generator = torch.Generator(device="cuda").manual_seed(seq)
        q = _rms_normed(1, 16, seq, 256, generator=generator)
        k = _rms_normed(1, 8, seq, 256, generator=generator)
        v = _rms_normed(1, 8, seq, 256, generator=generator)
        grad = torch.randn(1, seq, 16, 256, device="cuda", generator=generator).bfloat16()
        q64, k64, v64 = (t.double().requires_grad_() for t in (q, k, v))
        expected, _ = _tree_reference(q64, k64, v64, plan, window, 1.0)
        expected.backward(grad.double())
        expected_grads = (q64.grad, k64.grad, v64.grad)
        flex = _errors(*_flash_or_flex(q, k, v, plan, window, grad, None), expected, expected_grads)
        for name, kernel in _flash_kernels().items():
            flash = _errors(*_flash_or_flex(q, k, v, plan, window, grad, kernel), expected, expected_grads)
            for label, got, floor in zip(("output", "dq", "dk", "dv"), flash, flex, strict=True):
                assert got <= 1.5 * floor + 1e-4, f"{name}, {seq} tokens {label}: {got:.2e} against flex {floor:.2e}"


def _mem_efficient_tree_call(q, k, v, plan, mask, grad):
    """The global call of a shared row on mem-efficient SDPA over the gathered keys, with its gradients."""
    part = plan["full"]
    group = q.shape[1] // k.shape[1]
    q, k, v = (t.detach().clone().requires_grad_() for t in (q, k, v))
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        out = torch.nn.functional.scaled_dot_product_attention(
            q,
            k.index_select(2, part["k_index"]).repeat_interleave(group, 1),
            v.index_select(2, part["k_index"]).repeat_interleave(group, 1),
            attn_mask=mask,
            scale=1.0,
        ).transpose(1, 2)
    out.backward(grad)
    return out, (q.grad, k.grad, v.grad)


def test_gemma4_wide_tree_call_on_flex_matches_fp64_no_worse_than_mem_efficient():
    """A shared-prompt row's global call at Gemma 4's shapes (16 query and 2 KV heads of 512) on FlexAttention with its
    wide tiles (SM90, SM100), within 1.5x mem-efficient SDPA's error against fp64 under the same gathered keys, under the matmul
    budget and past it."""
    if torch.cuda.get_device_capability()[0] not in sdpa_flex_sliding._WIDE_TREE_CAPABILITIES:
        return  # the route is SM90's and SM100's; elsewhere global calls keep the matmul and mem-efficient paths
    patch_sdpa_for_wide_heads()
    for pairs in FLASH_ROWS:
        _, plan = _shared_row(pairs, None)
        seq = int(plan["cu_seqlens_q"][-1])
        generator = torch.Generator(device="cuda").manual_seed(seq + 512)
        q = _rms_normed(1, 16, seq, 512, generator=generator)
        k = _rms_normed(1, 2, seq, 512, generator=generator)
        v = _rms_normed(1, 2, seq, 512, generator=generator)
        grad = torch.randn(1, seq, 16, 512, device="cuda", generator=generator).bfloat16()
        q64, k64, v64 = (t.double().requires_grad_() for t in (q, k, v))
        expected, mask = _tree_reference(q64, k64, v64, plan, None, 1.0)
        expected.backward(grad.double())
        expected_grads = (q64.grad, k64.grad, v64.grad)
        floor = _errors(*_mem_efficient_tree_call(q, k, v, plan, mask, grad), expected, expected_grads)
        for budget in (sdpa_flex_sliding.MATMUL_GLOBAL_BUDGET_BYTES, 0):
            flex_calls = []
            q2, k2, v2 = (t.detach().clone().requires_grad_() for t in (q, k, v))
            module = causal_attention(16, 2, 512, 1.0)
            with (
                patch.object(sdpa_flex_sliding, "MATMUL_GLOBAL_BUDGET_BYTES", budget),
                # The compiled kernel itself, so its SM90 tiles are what is checked.
                patch.object(
                    sdpa_flex_sliding, "_compiled_flex", _counting(sdpa_flex_sliding._compiled_flex, flex_calls)
                ),
            ):
                out, _ = sdpa_flex_sliding.flex_sliding_attention(
                    module, q2, k2, v2, None, scaling=1.0, **{TREE_ATTENTION_KEY: plan}
                )
            assert len(flex_calls) == 1, "FlexAttention took the global call"
            out.backward(grad)
            got = _errors(out, (q2.grad, k2.grad, v2.grad), expected, expected_grads)
            for label, error, bound in zip(("output", "dq", "dk", "dv"), got, floor, strict=True):
                assert error <= 1.5 * bound + 1e-4, (
                    f"{seq} tokens, budget {budget} {label}: {error:.2e} against {bound:.2e}"
                )


def test_gemma4_matmul_global_call_on_aligned_keys_matches_fp64_no_worse_than_unaligned():
    """A shared-prompt row's global call at Gemma 4's shapes on the matmul path, its gathered keys padded to whole
    16-byte rows, within 1.5x the unpadded path's error against fp64 (rows whose key count is not a multiple of 8)."""
    patch_sdpa_for_wide_heads()
    unaligned = 0
    for pairs in FLASH_ROWS:
        _, plan = _shared_row(pairs, None)
        seq = int(plan["cu_seqlens_q"][-1])
        if not len(plan["full"]["k_index"]) % 8:
            continue
        unaligned += 1
        generator = torch.Generator(device="cuda").manual_seed(seq + 8)
        q = _rms_normed(1, 16, seq, 512, generator=generator)
        k = _rms_normed(1, 2, seq, 512, generator=generator)
        v = _rms_normed(1, 2, seq, 512, generator=generator)
        grad = torch.randn(1, seq, 16, 512, device="cuda", generator=generator).bfloat16()
        q64, k64, v64 = (t.double().requires_grad_() for t in (q, k, v))
        expected, _ = _tree_reference(q64, k64, v64, plan, None, 1.0)
        expected.backward(grad.double())
        expected_grads = (q64.grad, k64.grad, v64.grad)
        errors = {}
        for alignment in (1, sdpa_flex_sliding._SCORE_KEY_ALIGNMENT):
            q2, k2, v2 = (t.detach().clone().requires_grad_() for t in (q, k, v))
            with (
                patch.object(sdpa_flex_sliding, "_SCORE_KEY_ALIGNMENT", alignment),
                patch.object(sdpa_flex_sliding, "wide_tree_flex_enabled", lambda: False),  # the matmul path
            ):
                out, _ = sdpa_flex_sliding.flex_sliding_attention(
                    causal_attention(16, 2, 512, 1.0), q2, k2, v2, None, scaling=1.0, **{TREE_ATTENTION_KEY: plan}
                )
            out.backward(grad)
            errors[alignment] = _errors(out, (q2.grad, k2.grad, v2.grad), expected, expected_grads)
        for label, got, floor in zip(("output", "dq", "dk", "dv"), errors[8], errors[1], strict=True):
            assert got <= 1.5 * floor + 1e-4, f"{seq} tokens {label}: {got:.2e} against unaligned {floor:.2e}"
    assert unaligned, "premise: a row whose key count is not a multiple of 8"


def test_gemma4_sliding_flash_matches_whole_documents_in_fp64():
    """Independent of the plan's bounds: each pair's chosen and rejected documents forwarded whole, fp64 eager attention
    with a causal window of 1,024, against the shared row's sliding call on FA3, FA2 and FlexAttention. The rejected
    runs hold fewer queries than the keys they read (their prompt sits in the chosen run), so the kernels must align
    them bottom-right under the window. Outputs at every forwarded token, within 1.5x FlexAttention's error."""
    window, heads, kv_heads, dim = 1024, 16, 8, 256
    for pairs in FLASH_ROWS:
        rows = [[prompt, prompt + chosen, prompt + rejected] for prompt, chosen, rejected in pairs]
        width = max(max(row) for row in rows)
        _, plan = _shared_row(pairs, window)
        flat_index = share_pair_prompts(rows, width, sliding_window=window)[0].cuda()
        generator = torch.Generator(device="cuda").manual_seed(width)
        padded = [
            _rms_normed(2 * len(pairs), count, width, dim, generator=generator)
            for count in (heads, kv_heads, kv_heads)
        ]
        # Fp64 eager attention per whole document, each row to its own length.
        expected = torch.zeros(2 * len(pairs), width, heads, dim, dtype=torch.float64, device="cuda")
        for row in range(2 * len(pairs)):
            prompt, chosen, rejected = rows[row % len(pairs)]
            n = chosen if row < len(pairs) else rejected
            if row >= len(pairs):  # a rejected row holds the same prompt as its chosen row
                padded[0][row, :, :prompt], padded[1][row, :, :prompt], padded[2][row, :, :prompt] = (
                    padded[0][row - len(pairs), :, :prompt],
                    padded[1][row - len(pairs), :, :prompt],
                    padded[2][row - len(pairs), :, :prompt],
                )
            q, k, v = (states[row, :, :n].double() for states in padded)
            k, v = (t.repeat_interleave(heads // kv_heads, 0) for t in (k, v))
            pos = torch.arange(n, device="cuda")
            allowed = (pos[None] <= pos[:, None]) & (pos[:, None] - pos[None] < window)
            scores = (q @ k.transpose(-1, -2)).masked_fill(~allowed, float("-inf"))
            expected[row, :n] = (scores.softmax(-1) @ v).transpose(0, 1)
        expected = expected.reshape(-1, heads, dim)[flat_index][None]

        def flat(states):
            return states.transpose(1, 2).reshape(-1, states.shape[1], dim)[flat_index].transpose(0, 1)[None]

        q, k, v = (flat(states) for states in padded)
        grad = torch.zeros(1, q.shape[2], heads, dim, device="cuda", dtype=torch.bfloat16)
        flex = fro_rel_err(_flash_or_flex(q, k, v, plan, window, grad, None)[0], expected)
        for name, kernel in _flash_kernels().items():
            got = fro_rel_err(_flash_or_flex(q, k, v, plan, window, grad, kernel)[0], expected)
            assert got <= 1.5 * flex + 1e-4, f"{name}, {q.shape[2]} tokens: {got:.2e} against flex {flex:.2e}"


def test_a_warmed_gemma4_runs_shared_prompt_rows_without_compiling():
    """After both warm-ups, tree rows forward and backward and forward-only leave the warm-up's graphs the only ones."""
    patch_sdpa_for_wide_heads()
    name = register_flex_sliding_attention()
    torch.manual_seed(0)
    model = _gemma4(name).to(torch.bfloat16)
    install_tree_attention(model, "gather")
    torch._dynamo.reset()
    counters = torch._dynamo.utils.counters
    counters.clear()
    warm_flex_sliding_kernels(model, dtype=torch.bfloat16)
    warm_flex_tree_kernels(model, dtype=torch.bfloat16)
    warmed = counters["stats"]["unique_graphs"]
    window = model.config.sliding_window
    with patch.object(torch._dynamo.config, "error_on_recompile", True):
        for pairs in ([(200, 150, 90)], [(40, 300, 129), (1, 60, 70)], [(700, 5, 400)]):
            position_ids, plan = _shared_row(pairs, window)
            ids = torch.randint(3, GEMMA4_VOCAB, position_ids.shape, device="cuda")
            batch = {"input_ids": ids, "position_ids": position_ids, TREE_ATTENTION_KEY: plan}
            model.zero_grad(set_to_none=True)
            model(**batch, use_cache=False).logits.float().pow(2).mean().backward()
            with torch.no_grad():
                model(**batch, use_cache=False)
    graphs = counters["stats"]["unique_graphs"]
    assert graphs == warmed >= 2 * len(sdpa_flex_sliding.flex_attention_calls(model)), f"{graphs} after {warmed}"


@gpu_test_main(exact_world_size=1, prefix="flex_masked_layers")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for lengths in PACKINGS:
        record_check(
            checks,
            f"step3p7_packed_matches_sdpa[{lengths}]",
            lambda: test_step3p7_matches_sdpa(_packed(lengths), flex_calls=LAYERS),
        )
    record_check(
        checks,
        "step3p7_single_document_full_layers_keep_sdpa",
        lambda: test_step3p7_matches_sdpa(_packed([300]), flex_calls=LAYERS // 2),
    )
    # Each row runs alone, so every layer calls FlexAttention once per row.
    record_check(
        checks,
        "step3p7_padded_matches_sdpa",
        lambda: test_step3p7_matches_sdpa(_padded([260, 140]), flex_calls=2 * LAYERS),
    )
    record_check(checks, "real_shapes_match_fp64_no_worse_than_sdpa", test_real_shapes_match_fp64_no_worse_than_sdpa)
    record_check(checks, "documents_are_isolated_bitwise", test_documents_are_isolated_bitwise)
    record_check(checks, "one_warmup_serves_a_step3p7_run", test_one_warmup_serves_a_step3p7_run)
    record_check(
        checks,
        "an_unwarmed_head_count_compiles_nothing",
        test_an_unwarmed_head_count_compiles_nothing,
    )
    for lengths in PACKINGS:
        record_check(
            checks,
            f"gemma4_packed_globals_match_sdpa[{lengths}]",
            lambda: test_gemma4_packed_globals_match_sdpa(
                _packed(lengths, GEMMA4_VOCAB), varlen_calls=GEMMA4_GLOBAL_LAYERS
            ),
        )
    record_check(
        checks,
        "gemma4_padded_globals_keep_sdpa",
        lambda: test_gemma4_packed_globals_match_sdpa(_padded([260, 140], GEMMA4_VOCAB), varlen_calls=0),
    )
    record_check(
        checks,
        "a_warmed_gemma4_past_the_budget_runs_without_compiling",
        test_a_warmed_gemma4_past_the_budget_runs_without_compiling,
    )
    record_check(
        checks,
        "gemma4_global_shapes_match_fp64_no_worse_than_sdpa",
        test_gemma4_global_shapes_match_fp64_no_worse_than_sdpa,
    )
    record_check(
        checks, "gemma4_global_documents_are_isolated_bitwise", test_gemma4_global_documents_are_isolated_bitwise
    )
    record_check(
        checks, "gemma4_tree_calls_match_fp64_no_worse_than_sdpa", test_gemma4_tree_calls_match_fp64_no_worse_than_sdpa
    )
    record_check(
        checks,
        "gemma4_sliding_tree_call_on_flash_matches_fp64_no_worse_than_flex",
        test_gemma4_sliding_tree_call_on_flash_matches_fp64_no_worse_than_flex,
    )
    record_check(
        checks,
        "gemma4_sliding_flash_matches_whole_documents_in_fp64",
        test_gemma4_sliding_flash_matches_whole_documents_in_fp64,
    )
    record_check(
        checks,
        "gemma4_wide_tree_call_on_flex_matches_fp64_no_worse_than_mem_efficient",
        test_gemma4_wide_tree_call_on_flex_matches_fp64_no_worse_than_mem_efficient,
    )
    record_check(
        checks,
        "gemma4_matmul_global_call_on_aligned_keys_matches_fp64_no_worse_than_unaligned",
        test_gemma4_matmul_global_call_on_aligned_keys_matches_fp64_no_worse_than_unaligned,
    )
    record_check(
        checks,
        "a_warmed_gemma4_runs_shared_prompt_rows_without_compiling",
        test_a_warmed_gemma4_runs_shared_prompt_rows_without_compiling,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
