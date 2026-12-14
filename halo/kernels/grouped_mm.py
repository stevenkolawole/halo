"""``torch.nn.functional.grouped_mm`` with a backward that materializes the broadcast (zero-stride) grads SM100+
rejects (``"Invalid strides/sizes, got [0, 0, 0]"``) and offsets cast to the int32 the kernel requires."""

import logging
import warnings

import torch
import torch.nn.functional as F
from torch.autograd import Function

from halo.env import env_str

# torch's grouped GEMM reads every operand's trailing stride as a multiple of this; a rank or width below it is refused
# with a stride error at the first matmul, not at construction.
GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
# torch's bf16 grouped GEMM (GroupMM.cu, SM 9.x and 10.x) takes a small CUTLASS tile where the rows per group (for the
# weight gradient, the weight's input width) or the output width is at most this, else a large one: two per layout.
GROUPED_MM_SMALL_TILE_DIM = 128


def grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a: bool, needs_b: bool):
    """``grad_output`` and the operands must already share a dtype, as mixed-dtype ``grouped_mm`` raises."""
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            # ``contiguous()`` keeps a 0-element broadcast grad's [0, 0] strides, and the kernel validates strides even
            # at M == 0, which an EP rank routed zero tokens reaches.
            grad_output = torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        else:
            grad_output = grad_output.contiguous()
    grad_a = F.grouped_mm(grad_output, mat_b.transpose(-2, -1), offs=offs) if needs_a else None
    grad_b = F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs) if needs_b else None
    return grad_a, grad_b


class _GroupedMMFunction(Function):
    """``aten::_grouped_mm`` registers no autocast kernel, so the output carries ``mat_a``'s dtype even
    inside the expert compute's ``autocast`` scope, and ``backward`` hands ``grad_output`` on uncast."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, offs):
        if offs is not None:
            offs = offs.to(torch.int32)
        ctx.save_for_backward(mat_a, mat_b, offs)
        return F.grouped_mm(mat_a, mat_b, offs=offs)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        )
        return grad_mat_a, grad_mat_b, None


def grouped_mm(mat_a, mat_b, *, offs=None):
    return _GroupedMMFunction.apply(mat_a, mat_b, offs)


logger = logging.getLogger(__name__)

_fp32_out_ok: dict[int, bool] = {}
_quack_fp32_ok: dict[int, bool] = {}
# Which GEMM writes fp32 masters' expert weight gradients: "quack" (QuACK's varlen-K grouped GEMM into an fp32 output,
# then torch's out_dtype, then the bf16 product and cast), "torch" (skip QuACK) or "off" (the bf16 product and cast).
WGRAD_FP32_ENV = "HALO_EXPERT_WGRAD_FP32"
_logged_wgrad_modes: set[str] = set()


def _wgrad_fp32_mode(device: torch.device | None = None) -> str:
    """An explicit value wins. Unset: "quack", except "off" on a CUDA device of compute capability 10 or above (B200,
    B300). The 8x B300 kit launch of this path hit an illegal memory access in its first step, where the same row without
    it ran on B300 (10 December), so Blackwell keeps the bf16 product and cast until a Blackwell run clears it."""
    raw = (env_str(WGRAD_FP32_ENV) or "").strip().lower()
    if raw in ("quack", "torch", "off"):
        return raw
    if device is not None and device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 10:
        mode = "off"
    else:
        mode = "quack"
    if mode not in _logged_wgrad_modes:
        _logged_wgrad_modes.add(mode)
        logger.info("Expert fp32 weight gradients: %s (%s unset)", mode, WGRAD_FP32_ENV)
    return mode


def _quack_wgrad_into(mat_a, grad_output, offs, out):
    """``out[e] = mat_a[rows of e]^T @ grad_output[rows of e]`` in fp32 through QuACK's varlen-K grouped GEMM."""
    from quack.gemm_interface import gemm as quack_gemm  # noqa: PLC0415 — optional dependency, probed per device

    cu = torch.cat([offs.new_zeros(1), offs])
    quack_gemm(mat_a.transpose(-2, -1), grad_output, out=out, cu_seqlens_k=cu, tuned=False)
    return out


def quack_wgrad_fp32_usable(device: torch.device) -> bool:
    """Whether QuACK imports here and writes an fp32 weight gradient equal to the float32 product, with an empty
    expert's slice written as zeros (``out`` is not pre-zeroed), probed once per device on a tiny product."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _quack_fp32_ok:
        try:
            gen = torch.Generator(device="cpu").manual_seed(0)
            a = torch.randn(64, 64, generator=gen).to(torch.bfloat16).to(device)
            g = torch.randn(64, 128, generator=gen).to(torch.bfloat16).to(device)
            offs = torch.tensor([64, 64], dtype=torch.int32, device=device)  # expert 1 gets no rows
            out = torch.full((2, 64, 128), float("nan"), dtype=torch.float32, device=device)
            _quack_wgrad_into(a, g, offs, out)
            ref = a.float().t() @ g.float()
            _quack_fp32_ok[index] = bool(torch.allclose(out[0], ref, rtol=1e-4, atol=1e-3)) and bool(
                (out[1] == 0).all()
            )
        except Exception:  # noqa: BLE001 — any failure of the optional path falls back to torch
            _quack_fp32_ok[index] = False
    return _quack_fp32_ok[index]


def grouped_mm_writes_fp32(device: torch.device) -> bool:
    """Whether this device's bf16 grouped GEMM writes an fp32 output (``out_dtype=torch.float32``), probed once per
    device on a tiny product. The CPU fallback refuses a dtype other than ``mat_a``'s."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _fp32_out_ok:
        try:
            a = torch.ones(16, 32, dtype=torch.bfloat16, device=device)
            g = torch.ones(32, 16, dtype=torch.bfloat16, device=device)
            offs = torch.tensor([16, 32], dtype=torch.int32, device=device)
            out = F.grouped_mm(a, g, offs=offs, out_dtype=torch.float32)
            _fp32_out_ok[index] = out.dtype == torch.float32 and bool((out == 16).all())
        except (RuntimeError, TypeError, NotImplementedError):
            _fp32_out_ok[index] = False
    return _fp32_out_ok[index]


class _GroupedMMUpcastWeight(Function):
    """``grouped_mm(mat_a, weight.to(dtype))`` for fp32 master weights, as one autograd node. The weight gradient is
    written in fp32 by the grouped GEMM itself where the device allows it, in place of a bf16 product followed by
    ``ToCopyBackward``'s cast (a full write and read of the expert weight gradient per layer and pass). The fp32 write
    skips the bf16 rounding of each gradient element, so it is nearer the float64 product than the old path; where the
    device refuses fp32 output, the old path runs and the result is bitwise the old one."""

    @staticmethod
    def forward(ctx, mat_a, weight, offs, dtype, compute_weight=None):
        if offs is not None:
            offs = offs.to(torch.int32)
        # A ready copy (the fused optimizer step's bf16 write of this weight) holds the bits the cast would make.
        compute_weight = weight.to(dtype) if compute_weight is None else compute_weight
        ctx.save_for_backward(mat_a, compute_weight, offs)
        ctx.weight_dtype = weight.dtype
        return F.grouped_mm(mat_a, compute_weight, offs=offs)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, compute_weight, offs = ctx.saved_tensors
        needs_a, needs_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        grad_a, _ = grouped_mm_grads(mat_a, compute_weight, grad_output, offs, needs_a, False)
        grad_w = None
        if needs_w:
            mode = (
                _wgrad_fp32_mode(grad_output.device)
                if ctx.weight_dtype == torch.float32 and grad_output.is_cuda
                else "off"
            )
            if mode != "off" and grad_output.numel() and any(s == 0 for s in grad_output.stride()):
                grad_output = grad_output.contiguous()
            if (
                mode == "quack"
                and grad_output.numel()
                and offs is not None
                and quack_wgrad_fp32_usable(grad_output.device)
            ):
                out = torch.empty(compute_weight.shape, dtype=torch.float32, device=grad_output.device)
                try:
                    grad_w = _quack_wgrad_into(mat_a, grad_output, offs, out)
                except Exception as error:  # noqa: BLE001 — a shape the tiny probe missed falls back for the rest of the run
                    _quack_fp32_ok[grad_output.device.index] = False
                    warnings.warn(
                        f"QuACK fp32 weight gradient failed ({error!r}); falling back to the bf16 product and cast",
                        stacklevel=2,
                    )
            if grad_w is None and mode != "off" and grouped_mm_writes_fp32(grad_output.device):
                if grad_output.numel() == 0:  # a 0-element grad keeps [0, 0] strides through contiguous()
                    grad_output = torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
                grad_w = F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs, out_dtype=torch.float32)
            elif grad_w is None:
                _, bf16_grad_w = grouped_mm_grads(mat_a, compute_weight, grad_output, offs, False, True)
                grad_w = None if bf16_grad_w is None else bf16_grad_w.to(ctx.weight_dtype)
        return grad_a, grad_w, None, None, None


def grouped_mm_upcast_weight(mat_a, weight, *, offs=None, dtype=torch.bfloat16, compute_weight=None):
    """``grouped_mm(mat_a, weight.to(dtype), offs=offs)`` whose weight gradient comes back in ``weight``'s dtype.
    ``compute_weight``, if given, is ``weight.to(dtype)`` already made (no cast is launched)."""
    return _GroupedMMUpcastWeight.apply(mat_a, weight, offs, dtype, compute_weight)
