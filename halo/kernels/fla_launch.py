"""Launch options for FLA's autotuned Triton kernels, set before a loaded model's first launch: the q/k L2 norm
(``HALO_FLA_L2NORM_FIXED_NB``) and the gated output norm (``fla_gated_norm_fixed_nb``) on one compiled kernel and one
tuned config per feature width and dtype; on every run, the torch gated chunk backward where fla refuses its Triton
kernel."""

import ast
from collections.abc import Iterable

import torch
import torch.nn as nn
from fla.modules import l2norm as fla_l2norm
from fla.modules.norm import fused_norm_gate as fla_gated_norm
from triton.runtime.autotuner import Autotuner

from halo.env import env_flag
from halo.kernels.gated_delta_backward import register_torch_gated_backward

L2NORM_FIXED_NB_ENV = "HALO_FLA_L2NORM_FIXED_NB"
GATED_NORM_FIXED_NB_FIELD = "fla_gated_norm_fixed_nb"
_L2NORM_KERNELS = ("l2norm_fwd_kernel", "l2norm_bwd_kernel")
# Only the kernels for widths up to 512 take NB; the per-row kernels above that have none.
_GATED_NORM_KERNELS = ("layer_norm_gated_fwd_kernel", "layer_norm_gated_bwd_kernel")
_FIXED_NB = 1
# One FLA NB bucket of rows (``cdiv(rows, 2048 * 32)``): the single tuned config is picked at a size a packed run reaches.
_WARM_ROWS = 2048 * 32
_WARM_DTYPES = (torch.bfloat16, torch.float16)


def triton_autotuner(kernel) -> Autotuner | None:
    """The ``triton.Autotuner`` under ``kernel``'s ``triton.heuristics`` wrappers, or ``None``."""
    while kernel is not None and not isinstance(kernel, Autotuner):
        kernel = getattr(kernel, "fn", None)
    return kernel


class _ConstantNB:
    """The launcher FLA's autotuner calls in place of the JIT function, with ``NB`` held constant; every other attribute
    reads through to the function, so the autotuner's disk-cache key is unchanged."""

    def __init__(self, fn):
        self.fn = fn

    def run(self, *args, **kwargs):
        if "NB" in kwargs:
            kwargs["NB"] = _FIXED_NB
        return self.fn.run(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.fn, name)


def uses_fla_l2norm_fixed_nb() -> bool:
    return env_flag(L2NORM_FIXED_NB_ENV, False)


# The run's ``fla_gated_norm_fixed_nb`` (ModelLoadArguments), set by :func:`configure_fla_launch` before the load.
_gated_norm_fixed_nb = True


def configure_fla_launch(*, gated_norm_fixed_nb: bool) -> None:
    """Run setup, before the model loads: whether FLA's gated output norm launches on a constant NB."""
    global _gated_norm_fixed_nb
    _gated_norm_fixed_nb = gated_norm_fixed_nb


def uses_fla_gated_norm_fixed_nb() -> bool:
    return _gated_norm_fixed_nb


def _reads_nb(jit_function, knob: str) -> bool:
    function = next(
        (node for node in ast.walk(ast.parse(jit_function.src)) if isinstance(node, ast.FunctionDef)), None
    )
    if function is None:
        raise RuntimeError(
            f"{jit_function.__name__} has no function definition in its source here, so whether it reads NB cannot be "
            f"checked; turn {knob} off or update patch_fla_l2norm_nb / patch_fla_gated_norm_nb for this fla release"
        )
    return any(
        isinstance(node, ast.Name) and node.id == "NB" for statement in function.body for node in ast.walk(statement)
    )


def _hold_nb_constant(module, names: tuple[str, ...], knob: str) -> None:
    for name in names:
        tuner = triton_autotuner(getattr(module, name, None))
        if tuner is not None and isinstance(tuner.fn, _ConstantNB):
            continue
        if tuner is None or "NB" not in tuner.keys:
            raise RuntimeError(
                f"{module.__name__}.{name} is not an autotuned FLA kernel keyed on NB here; "
                f"{knob} needs updating for this fla release, or turn it off"
            )
        if _reads_nb(tuner.fn, knob):
            raise RuntimeError(
                f"{module.__name__}.{name} reads NB in its body in this fla release, so a constant NB would change "
                f"it: turn {knob} off"
            )
        tuner.keys = [key for key in tuner.keys if key != "NB"]
        tuner.cache = {}  # picks already made were keyed on NB
        tuner.fn = _ConstantNB(tuner.fn)


def patch_fla_l2norm_nb() -> None:
    """Idempotent, on every architecture. NB leaves the tuning key of FLA's ``l2norm_fwd_kernel`` and
    ``l2norm_bwd_kernel`` and their launches get a constant one: no kernel line reads NB, yet each new value compiles and
    tunes again mid-run. A pick can change the reduction order, not the value beyond fp32 rounding. Raises where a
    kernel is not an autotuned function keyed on NB, or reads NB."""
    _hold_nb_constant(fla_l2norm, _L2NORM_KERNELS, L2NORM_FIXED_NB_ENV)


def patch_fla_gated_norm_nb() -> None:
    """:func:`patch_fla_l2norm_nb` for FLA's gated output norm, ``layer_norm_gated_fwd_kernel`` and
    ``layer_norm_gated_bwd_kernel``, with the same guarantees and refusals."""
    _hold_nb_constant(fla_gated_norm, _GATED_NORM_KERNELS, GATED_NORM_FIXED_NB_FIELD)


def _warm_l2norm_width(dim: int, device: torch.device) -> None:
    for dtype in _WARM_DTYPES:
        x = torch.randn(_WARM_ROWS, dim, device=device, dtype=dtype)
        y, rstd = fla_l2norm.l2norm_fwd(x)
        fla_l2norm.l2norm_bwd(y, rstd, x)


def warm_fla_l2norm(model: nn.Module) -> None:
    """Compile and tune the q/k L2 norm, forward and backward, at each key width and device of ``model``'s
    gated-delta-rule layers (the modules holding ``head_k_dim``), so no step does. Rank-local; a no-op without
    ``HALO_FLA_L2NORM_FIXED_NB``."""
    if not uses_fla_l2norm_fixed_nb():
        return
    layouts = set()
    for module in model.modules():
        width = getattr(module, "head_k_dim", None)
        parameter = next(module.parameters(), None)
        if width is not None and parameter is not None and parameter.device.type == "cuda":
            layouts.add((width, parameter.device))
    for width, device in sorted(layouts, key=str):
        _warm_l2norm_width(width, device)


def warm_fla_gated_norm(norms: Iterable[nn.Module]) -> None:
    """Compile and tune FLA's gated RMS norm, forward and backward, at the width, gate and weight dtype of each module
    of ``norms`` on a CUDA device (each holds ``weight``, ``eps`` and ``activation``), in every warm dtype, so no step
    does. Rank-local; a no-op without ``fla_gated_norm_fixed_nb``."""
    if not uses_fla_gated_norm_fixed_nb():
        return
    layouts = {
        (norm.weight.shape[0], norm.activation, norm.eps, norm.weight.dtype, norm.weight.device)
        for norm in norms
        if norm.weight.device.type == "cuda"
    }
    for width, activation, eps, weight_dtype, device in sorted(layouts, key=str):
        for dtype in _WARM_DTYPES:
            # A mixed-precision forward hands the kernel a weight in the activations' dtype, not the stored one.
            for launch_weight_dtype in {dtype, weight_dtype}:
                x, g = (torch.randn(_WARM_ROWS, width, device=device, dtype=dtype) for _ in range(2))
                weight = torch.ones(width, device=device, dtype=launch_weight_dtype)
                y, _mean, rstd, _residual = fla_gated_norm.layer_norm_gated_fwd(
                    x=x, g=g, weight=weight, bias=None, activation=activation, eps=eps, is_rms_norm=True
                )
                fla_gated_norm.layer_norm_gated_bwd(
                    dy=y,
                    x=x,
                    g=g,
                    weight=weight,
                    bias=None,
                    activation=activation,
                    eps=eps,
                    rstd=rstd,
                    is_rms_norm=True,
                    x_dtype=dtype,
                )


def apply_fla_launch_options() -> None:
    """Idempotent; run before a loaded model's first FLA launch: the torch gated chunk backward fla selects where it
    refuses its Triton kernel, the constant-NB q/k norm under ``HALO_FLA_L2NORM_FIXED_NB`` and the constant-NB gated
    output norm under ``fla_gated_norm_fixed_nb``."""
    register_torch_gated_backward()
    if uses_fla_l2norm_fixed_nb():
        patch_fla_l2norm_nb()
    if uses_fla_gated_norm_fixed_nb():
        patch_fla_gated_norm_nb()
