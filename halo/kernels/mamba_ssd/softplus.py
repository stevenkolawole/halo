# Vendored from state-spaces/mamba (mamba_ssm), commit e9594ce1c732d97440f0332fdc43170a2294dbfa, Apache-2.0,
# Copyright (c) 2024, Tri Dao, Albert Gu. Imports renamed to this package; otherwise unchanged except where noted.
import triton
import triton.language as tl
from packaging import version

TRITON3 = version.parse(triton.__version__) >= version.parse("3.0.0")


if TRITON3:
    @triton.jit
    def softplus(dt):
        return tl.math.log(tl.math.exp(dt) + 1)
else:
    @triton.jit
    def softplus(dt):
        return tl.math.log1p(tl.exp(dt))