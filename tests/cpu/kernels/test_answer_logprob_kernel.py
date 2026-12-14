#!/usr/bin/env python
"""Each judged family reads its answer log-probs with the kernel its row was measured on, and ``selective_logprobs``
routes to that kernel, falling back to the chunked path where the kernel cannot run."""

import pytest
import torch

from halo.kernels import logprobs
from halo.kernels.logprobs import LogprobKernel, selective_logprobs
from halo.models.capabilities import get_answer_logprob_kernel
from tests.common.tiny_models import TINY_DENSE_FAMILIES, TINY_MOE_FAMILIES


@pytest.mark.parametrize(
    ("families", "name", "kernel"),
    [
        (TINY_MOE_FAMILIES, "gpt_oss", LogprobKernel.TRITON),
        (TINY_MOE_FAMILIES, "gemma4_text", LogprobKernel.QUACK),
        (TINY_DENSE_FAMILIES, "qwen3_5", LogprobKernel.QUACK),
        (TINY_MOE_FAMILIES, "nemotron_h", LogprobKernel.CHUNKED),
        (TINY_MOE_FAMILIES, "mistral4", LogprobKernel.CHUNKED),
        (TINY_DENSE_FAMILIES, "muse_glimmer", LogprobKernel.CHUNKED),
    ],
)
def test_each_judged_family_reads_its_measured_kernel(families, name, kernel):
    assert get_answer_logprob_kernel(families[name].build({}).config) is kernel


@pytest.mark.parametrize("kernel", list(LogprobKernel))
def test_selective_logprobs_takes_the_named_kernel(monkeypatch, kernel):
    calls = []
    monkeypatch.setattr(logprobs, "fused_logprobs_apply", lambda logits: True)
    monkeypatch.setattr(logprobs, "fused_logprobs", lambda flat, index: calls.append("triton") or flat[:, 0].float())
    monkeypatch.setattr(logprobs, "_quack_logprobs", lambda logits, index: calls.append("quack") or logits[..., 0])
    logits, index = torch.randn(1, 3, 8), torch.zeros(1, 3, dtype=torch.long)
    selective_logprobs(logits, index, kernel=kernel)
    assert calls == ([] if kernel is LogprobKernel.CHUNKED else [kernel.value])


def test_a_kernel_that_cannot_run_falls_back_to_the_chunked_path():
    logits, index = torch.randn(1, 3, 8), torch.randint(0, 8, (1, 3))
    chunked = selective_logprobs(logits, index)
    for kernel in (LogprobKernel.TRITON, LogprobKernel.QUACK):
        assert torch.equal(selective_logprobs(logits, index, kernel=kernel), chunked)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
