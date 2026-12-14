"""One-pass AdamW for fp32 params (``fp32_experts`` / ``fp32_router``), meant to give the same bits as the eager step
in :meth:`halo.optimizers.adamw_bf16.AdamWBF16.step`: it reads the param, gradient and moments once and writes them
once, rounding where the eager step's kernels round."""

import torch
import triton
import triton.language as tl
from torch import Tensor

_BLOCK = 2048

# The eager step runs about ten pointwise kernels per tensor, each a full pass over memory. This kernel reads the param,
# gradient and moments once and writes them once. It reproduces the eager step's roundings, so the weights stay bitwise
# equal. Each eager kernel rounds its result to fp32, and the kernel rounds at the same points. A ``scalar + alpha * tensor``
# of the eager step is one fused multiply-add when nvcc contracts it, so the kernel can do either, chosen by
# ``ROUNDING``. A division by a host scalar is a multiplication by its fp32 reciprocal in ATen's CUDA kernel, or a true
# division, also chosen by ``ROUNDING``. The GPU check (runs/mistral4_cut12/optimizer_check) times every variant and
# keeps the one whose bits equal the eager step. Fusion is turned off at launch, so only the explicit ``tl.fma`` calls
# contract.
# Bits of a rounding variant: which eager adds were contracted to a fused multiply-add, and how a host-scalar division
# rounds. ROUNDING is the form each eager op takes on H200, read op by op (runs/mistral4_cut12/optimizer_check/perop.py).
FMA_EXP_AVG, FMA_EXP_AVG_SQ, FMA_PARAM, RECIPROCAL_DIV, RECIPROCAL_IN_DOUBLE = 1, 2, 4, 8, 16
ROUNDING = FMA_EXP_AVG | FMA_EXP_AVG_SQ | FMA_PARAM | RECIPROCAL_IN_DOUBLE


@triton.jit
def _adam_fp32_kernel(
    p_ptr,
    g_ptr,
    ea_ptr,
    easq_ptr,
    scale_ptr,
    skip_ptr,
    shadow_ptr,
    numel,
    multiplier,
    beta1,
    one_minus_beta1,
    beta2,
    one_minus_beta2,
    wd_factor,
    bc2,
    eps,
    neg_step_size,
    HAS_MULTIPLIER: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_SKIP: tl.constexpr,
    HAS_WD: tl.constexpr,
    HAS_SHADOW: tl.constexpr,
    VARIANT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    if HAS_SKIP:
        # As the eager step's flagged operands: a -0.0 gradient, decays of one and an infinite eps keep every value.
        skipped = tl.load(skip_ptr) != 0
        beta1 = tl.where(skipped, 1.0, beta1)
        beta2 = tl.where(skipped, 1.0, beta2)
        wd_factor = tl.where(skipped, 1.0, wd_factor)
        eps = tl.where(skipped, float("inf"), eps)
    # A grid of fewer programs than blocks leaves compute units to a kernel on another stream (design 2).
    for block in range(tl.program_id(0), tl.cdiv(numel, BLOCK), tl.num_programs(0)):
        offsets = block.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)  # pyright: ignore[reportAttributeAccessIssue]
        mask = offsets < numel
        g = tl.load(g_ptr + offsets, mask=mask)
        if HAS_MULTIPLIER:
            g = g * multiplier
        if HAS_SCALE:
            g = g * tl.load(scale_ptr)
        if HAS_SKIP:
            g = tl.where(skipped, -0.0, g)
        # The first moment: scaled by beta1, then plus (1 - beta1) times the gradient.
        ea = tl.load(ea_ptr + offsets, mask=mask) * beta1
        if VARIANT & 1:  # noqa: SIM108 - a constexpr branch compiles one side only
            ea = tl.fma(one_minus_beta1, g, ea)
        else:
            ea = ea + one_minus_beta1 * g
        # exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2): ATen forms value * t1 * t2 left to right.
        easq = tl.load(easq_ptr + offsets, mask=mask) * beta2
        if VARIANT & 2:  # noqa: SIM108 - a constexpr branch compiles one side only
            # As ATen's addcmul_ rounds on H200 (perop.py): the gradient squared first, then one fused multiply-add.
            easq = tl.fma(one_minus_beta2, g * g, easq)
        else:
            easq = easq + (one_minus_beta2 * g) * g
        p = tl.load(p_ptr + offsets, mask=mask)
        if HAS_WD:
            p = p * wd_factor
        # (exp_avg_sq.sqrt() / bc2_sqrt).add_(eps); bc2 is either the fp32 reciprocal or bc2_sqrt itself.
        if VARIANT & 24:  # noqa: SIM108 - a constexpr branch compiles one side only
            denom = tl.sqrt_rn(easq) * bc2
        else:
            denom = tl.div_rn(tl.sqrt_rn(easq), bc2)
        denom = denom + eps
        # The param: plus -step_size times the first moment over the denominator.
        quotient = tl.div_rn(ea, denom)
        if VARIANT & 4:  # noqa: SIM108 - a constexpr branch compiles one side only
            p = tl.fma(neg_step_size, quotient, p)
        else:
            p = p + neg_step_size * quotient
        tl.store(ea_ptr + offsets, ea, mask=mask)
        tl.store(easq_ptr + offsets, easq, mask=mask)
        tl.store(p_ptr + offsets, p, mask=mask)
        if HAS_SHADOW:
            # The forward's bf16 copy, rounded to nearest-even as ``p.to(torch.bfloat16)``; also on a skipped step, when p
            # is unchanged, so the copy always holds the weight now in memory.
            tl.store(shadow_ptr + offsets, p.to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=mask)


def fused_adam_fp32_step(
    p: Tensor,
    grad: Tensor,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
    *,
    beta1: float,
    beta2: float,
    step_size: float,
    bc2_sqrt: float,
    eps: float,
    wd_factor: float,
    grad_scale: Tensor | None,
    grad_multiplier: float,
    skip: Tensor | None = None,
    variant: int | None = None,
    programs: int | None = None,
    shadow: Tensor | None = None,
) -> None:
    """The eager fp32 step of AdamWBF16 on contiguous local tensors, in one pass; ``skip`` is the device step-skip flag.
    ``shadow``, a contiguous bf16 tensor of ``p``'s size, receives the updated ``p`` rounded to bf16 in the same pass."""
    variant = ROUNDING if variant is None else variant
    numel = p.numel()
    if not numel:
        return
    if shadow is not None and not (
        shadow.dtype == torch.bfloat16 and shadow.is_contiguous() and shadow.numel() == numel
    ):
        raise ValueError("fused_adam_fp32_step: the shadow must be a contiguous bf16 tensor of the param's size")
    # The host scalars as ATen rounds them: Python floats become fp32 operands of each kernel.
    if variant & RECIPROCAL_IN_DOUBLE:
        bc2 = 1.0 / bc2_sqrt
    elif variant & RECIPROCAL_DIV:
        bc2 = float(torch.tensor(1.0, dtype=torch.float32) / torch.tensor(bc2_sqrt, dtype=torch.float32))
    else:
        bc2 = bc2_sqrt
    _adam_fp32_kernel[(min(triton.cdiv(numel, _BLOCK), programs or triton.cdiv(numel, _BLOCK)),)](
        p,
        grad,
        exp_avg,
        exp_avg_sq,
        grad_scale if grad_scale is not None else p,
        skip if skip is not None else p,
        shadow if shadow is not None else p,
        numel,
        grad_multiplier,
        beta1,
        1.0 - beta1,
        beta2,
        1.0 - beta2,
        wd_factor,
        bc2,
        eps,
        -step_size,
        HAS_MULTIPLIER=grad_multiplier != 1.0,
        HAS_SCALE=grad_scale is not None,
        HAS_SKIP=skip is not None,
        HAS_WD=wd_factor != 1.0,
        HAS_SHADOW=shadow is not None,
        VARIANT=variant,
        BLOCK=_BLOCK,
        num_warps=8,
        enable_fp_fusion=False,
    )


def can_fuse(p_data: Tensor, grad: Tensor, exp_avg: Tensor, exp_avg_sq: Tensor) -> bool:
    tensors = (p_data, grad, exp_avg, exp_avg_sq)
    return (
        all(t.is_cuda and t.dtype == torch.float32 and t.is_contiguous() for t in tensors)
        and len({t.numel() for t in tensors}) == 1
    )
