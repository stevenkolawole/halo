#!/usr/bin/env python
"""Nemotron-H's SMPO pairs with each prompt forwarded once give the per-token log-probabilities and parameter gradients
of the same pairs with the prompt forwarded with each answer, in fp32 on CPU: the conv reads the prompt's last inputs
and the Mamba-2 scan continues from the prompt's state. A per-sequence softmax stands in for the flash varlen kernel."""

import pytest
import torch
from transformers import NemotronHConfig, NemotronHForCausalLM, PreTrainedModel
from transformers import modeling_flash_attention_utils as flash_utils
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models import segment_markers
from halo.models.attention.tree import install_tree_attention
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.trainers.preference.pair_rows import flat_row_markers, flatten_pairs
from tests.common.models import TINY_NEMOTRON_H_CONFIG

# (prompt, chosen answer, rejected answer): a one-token prompt (no shared part), one under the conv width, one across
# a scan chunk boundary (chunk 8), one across two.
PAIRS = [(1, 5, 3), (2, 4, 6), (13, 3, 9), (19, 10, 2)]


def _varlen(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q=None,
    max_seqlen_k=None,
    causal=False,
    softmax_scale=None,
    window_size=(-1, -1),
    softcap=0.0,
    dropout_p=0.0,
    deterministic=False,
    return_attn_probs=False,
):
    """Bottom-right causal softmax per sequence, more keys than queries allowed."""
    group = q.shape[1] // k.shape[1]
    outs = []
    for b in range(len(cu_seqlens_q) - 1):
        queries = q[cu_seqlens_q[b] : cu_seqlens_q[b + 1]]
        keys, values = (t[cu_seqlens_k[b] : cu_seqlens_k[b + 1]].repeat_interleave(group, 1) for t in (k, v))
        scores = torch.einsum("qhd,khd->hqk", queries, keys) * softmax_scale
        i = torch.arange(len(queries))[:, None] + len(keys) - len(queries)
        scores = scores.masked_fill(torch.arange(len(keys))[None] > i, float("-inf"))
        outs.append(torch.einsum("hqk,khd->qhd", scores.softmax(-1), values))
    return torch.cat(outs)


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setattr(
        flash_utils,
        "_lazy_imports",
        lambda *_a, **_k: (None, _varlen, None, flash_utils._pad_input, flash_utils._unpad_input),
    )
    monkeypatch.setattr(flash_utils, "_loaded_implementation", None)
    monkeypatch.setattr(PreTrainedModel, "_flash_attn_import_error", lambda self, **_k: None, raising=False)
    monkeypatch.setattr(segment_markers, "GDN_SEGMENT_AWARE_BACKENDS", ())
    for name in ("ALL_ATTENTION_FUNCTIONS", "causal_conv1d_fn", "mamba2_chunk_scan"):
        monkeypatch.setattr(nemotron_modeling, name, getattr(nemotron_modeling, name))
    apply_nemotron_h_patches()
    torch.manual_seed(0)
    model = NemotronHForCausalLM(NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)).float()
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(0.0, 0.2)
        for module in model.modules():
            if isinstance(module, nemotron_modeling.NemotronHMamba2Mixer):
                module.A_log.uniform_(-1.0, 1.0)  # decays well inside (0, 1) so the carried state matters
    model.config._attn_implementation = "flash_attention_2"
    return model


def _rows():
    generator = torch.Generator().manual_seed(1)
    width = max(prompt + max(chosen, rejected) for prompt, chosen, rejected in PAIRS)
    count = len(PAIRS)
    input_ids = torch.zeros(2 * count, width, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    labels = torch.full_like(input_ids, LABEL_IGNORE_INDEX)
    lengths = []
    for pair, (prompt, chosen, rejected) in enumerate(PAIRS):
        prompt_ids = torch.randint(2, 128, (prompt,), generator=generator)
        for row, answer in ((pair, chosen), (count + pair, rejected)):
            ids = torch.cat([prompt_ids, torch.randint(2, 128, (answer,), generator=generator)])
            input_ids[row, : len(ids)] = ids
            attention_mask[row, : len(ids)] = 1
            labels[row, prompt : len(ids)] = ids[prompt:]
        lengths.append([prompt, prompt + chosen, prompt + rejected])
    return input_ids, attention_mask, labels, lengths


def _scored(model, lengths):
    input_ids, attention_mask, labels, _ = _rows()
    row = flatten_pairs(
        input_ids,
        attention_mask,
        labels,
        lengths,
        config=model.config,
        markers=flat_row_markers(model.config),
        scored_only=True,
    )
    logits = model(**row.forward_kwargs, use_cache=False).logits[0]
    logps = torch.log_softmax(logits.float(), -1).gather(-1, row.targets[:, None])[:, 0]
    order = torch.argsort(row.sequence * 10_000 + row.column)
    return logps[order], (row.sequence * 10_000 + row.column)[order]


def test_each_prompt_forwarded_once_matches_each_prompt_forwarded_with_its_answers(model):
    _, _, _, lengths = _rows()
    logps_twice, keys_twice = _scored(model, None)
    weights = torch.randn(logps_twice.shape, generator=torch.Generator().manual_seed(2))
    (logps_twice * weights).sum().backward()
    grads_twice = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)

    install_tree_attention(model, "gather", prefix=True)
    logps_once, keys_once = _scored(model, lengths)
    assert torch.equal(keys_once, keys_twice)
    (logps_once * weights).sum().backward()
    grads_once = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}

    logp_gap = ((logps_once - logps_twice).abs().max() / logps_twice.abs().max()).item()
    grad_gap = max(
        ((grads_once[name] - grad).norm() / grad.norm().clamp(min=1e-30)).item() for name, grad in grads_twice.items()
    )
    print(f"logps rel gap {logp_gap:.2e}, worst grad rel gap {grad_gap:.2e} over {len(grads_twice)} tensors")
    assert grads_once.keys() == grads_twice.keys()
    assert logp_gap < 1e-5
    assert grad_gap < 1e-5


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
