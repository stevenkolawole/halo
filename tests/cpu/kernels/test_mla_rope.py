#!/usr/bin/env python
"""Mistral 4's MLA glue kernels against upstream's eager ops under ``TRITON_INTERPRET=1``, in a fresh process (the
variable is read at kernel definition), in bf16, the training dtype: outputs and the query's and key's nope gradients bit
for bit, the rotated key's head-summed gradient within bf16 rounding. The kernels round in integer ops, so the
interpreter rounds as the GPU does; fp32, whose path is GPU-only, is the GPU check's."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "MLA_GLUE_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from tests.common.mla_glue_reference import mla_glue_findings
from tests.common.triton_interpreter import interpreter_findings

findings = interpreter_findings() or mla_glue_findings("cpu", torch.bfloat16, exact=True)
print({_MARKER!r} + "|".join(findings))
"""


def test_mla_glue_kernels_equal_eager_interpreted():
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
