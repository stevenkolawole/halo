"""FLA's launch options through ``apply_fla_launch_options``: the constant-NB launches of the q/k norm and of the gated
output norm keep one compiled kernel and one tuned config per width."""

import ast
import inspect
import types

import pytest
import torch
import triton
import triton.language as tl
from fla.modules import l2norm as fla_l2norm
from fla.modules.norm import fused_norm_gate as fla_gated_norm
from triton.runtime.autotuner import Autotuner

from halo.kernels import fla_launch
from halo.kernels.fla_launch import (
    GATED_NORM_FIXED_NB_FIELD,
    L2NORM_FIXED_NB_ENV,
    apply_fla_launch_options,
    configure_fla_launch,
    patch_fla_gated_norm_nb,
    patch_fla_l2norm_nb,
    triton_autotuner,
)
from halo.model_loading import finalization
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.liger import fused_modules
from halo.model_loading.liger.family_specs import LigerFamilySpec
from halo.models import kernel_warmups

L2NORM_KNOB = L2NORM_FIXED_NB_ENV
_CONFIGS = [triton.Config({"BT": 8}, num_warps=1), triton.Config({"BT": 16}, num_warps=2)]


@triton.jit
def _ignores_nb(x, D: tl.constexpr, NB: tl.constexpr, BT: tl.constexpr):
    tl.store(x, tl.load(x) + D + BT)


@triton.jit
def _reads_nb(x, D: tl.constexpr, NB: tl.constexpr, BT: tl.constexpr):
    tl.store(x, tl.load(x) + NB)


def _tuner(jit_function, keys=("D", "NB")) -> Autotuner:
    return triton.autotune(configs=_CONFIGS, key=list(keys))(jit_function)


# Per patched norm: the fla module ``fla_launch`` binds, its NB-keyed kernels, the patch, and the knob.
_NORMS = {
    "l2norm": ("fla_l2norm", fla_launch._L2NORM_KERNELS, patch_fla_l2norm_nb, L2NORM_FIXED_NB_ENV),
    "gated_norm": (
        "fla_gated_norm",
        fla_launch._GATED_NORM_KERNELS,
        patch_fla_gated_norm_nb,
        GATED_NORM_FIXED_NB_FIELD,
    ),
}


def _set_knob(monkeypatch, knob: str, on: bool | None) -> None:
    """The l2norm knob through the environment (``None`` unsets it), the gated norm's through its config field (``None``
    leaves the field's default)."""
    if knob == GATED_NORM_FIXED_NB_FIELD:
        monkeypatch.setattr(fla_launch, "_gated_norm_fixed_nb", fla_launch._gated_norm_fixed_nb)
        configure_fla_launch(gated_norm_fixed_nb=True if on is None else on)
    elif on is None:
        monkeypatch.delenv(knob, raising=False)
    else:
        monkeypatch.setenv(knob, "1" if on else "0")


class _FakeNorm(types.ModuleType):
    """An fla module of autotuned kernels keyed on ``D`` and ``NB``, as FLA's NB-bucketed norms are."""

    def __init__(self, attribute: str, kernels: tuple[str, ...], patch, knob: str):
        super().__init__(f"fla.{attribute}")
        self.kernels, self.patch, self.knob = kernels, patch, knob
        for name in kernels:
            setattr(self, name, _tuner(_ignores_nb))

    def tuners(self):
        return [getattr(self, name) for name in self.kernels]


@pytest.fixture(params=sorted(_NORMS))
def fake_norm(request, monkeypatch):
    attribute, kernels, patch, knob = _NORMS[request.param]
    module = _FakeNorm(attribute, kernels, patch, knob)
    monkeypatch.setattr(fla_launch, attribute, module)
    return module


def test_install_pins_nb_out_of_the_tuning_key_and_is_idempotent(fake_norm):
    fake_norm.patch()
    wrapped = [tuner.fn for tuner in fake_norm.tuners()]
    assert all(isinstance(fn, fla_launch._ConstantNB) for fn in wrapped)
    assert all(tuner.keys == ["D"] for tuner in fake_norm.tuners())
    fake_norm.patch()
    assert [tuner.fn for tuner in fake_norm.tuners()] == wrapped


def test_a_launch_runs_with_a_constant_nb_and_reads_through(fake_norm):
    class Recorder:
        arg_names = ["x", "D", "NB", "BT"]

        def run(self, *args, **kwargs):
            return kwargs

    launcher = fla_launch._ConstantNB(Recorder())
    first, second = launcher.run(NB=1, BT=8, D=128), launcher.run(NB=57, BT=8, D=128)
    assert first == second == {"NB": 1, "BT": 8, "D": 128}
    assert launcher.arg_names == Recorder.arg_names


def test_a_kernel_reading_nb_refuses_and_stays_as_it_was(fake_norm):
    last = fake_norm.kernels[-1]
    setattr(fake_norm, last, _tuner(_reads_nb))
    with pytest.raises(RuntimeError, match=f"reads NB in its body.*turn {fake_norm.knob} off"):
        fake_norm.patch()
    assert getattr(fake_norm, last).keys == ["D", "NB"]
    assert not isinstance(getattr(fake_norm, last).fn, fla_launch._ConstantNB)


@pytest.mark.parametrize(
    "kernel", [lambda: None, lambda: _tuner(_ignores_nb, keys=("D",))], ids=["not-autotuned", "not-keyed-on-nb"]
)
def test_a_kernel_this_fla_does_not_key_on_nb_fails_loud(fake_norm, kernel):
    setattr(fake_norm, fake_norm.kernels[0], kernel())
    with pytest.raises(RuntimeError, match="not an autotuned FLA kernel keyed on NB"):
        fake_norm.patch()


@pytest.mark.parametrize("module", [fla_l2norm, fla_gated_norm], ids=["l2norm", "gated_norm"])
def test_the_locked_fla_kernels_pass_the_install_checks(module):
    """Non-vacuity: the checks above refuse a fla whose kernels do not look like these, so these must pass them."""
    (_, kernels, _, knob) = next(norm for norm in _NORMS.values() if getattr(fla_launch, norm[0]) is module)
    for name in kernels:
        tuner = triton_autotuner(getattr(module, name))
        assert "NB" in tuner.keys or isinstance(tuner.fn, fla_launch._ConstantNB)
        jit = tuner.fn.fn if isinstance(tuner.fn, fla_launch._ConstantNB) else tuner.fn
        assert not fla_launch._reads_nb(jit, knob)


@pytest.mark.parametrize("module", [fla_l2norm, fla_gated_norm], ids=["l2norm", "gated_norm"])
def test_every_kernel_the_locked_fla_buckets_by_nb_is_patched(module):
    """A kernel left off the list would compile and tune again at each new row count."""
    (_, kernels, _, _) = next(norm for norm in _NORMS.values() if getattr(fla_launch, norm[0]) is module)
    bucketed = set()
    for name, value in vars(module).items():
        tuner = triton_autotuner(value)
        if isinstance(tuner, Autotuner) and ("NB" in tuner.keys or isinstance(tuner.fn, fla_launch._ConstantNB)):
            bucketed.add(name)
    assert bucketed == set(kernels)


@pytest.mark.parametrize(("knob", "default_on"), [(L2NORM_FIXED_NB_ENV, False), (GATED_NORM_FIXED_NB_FIELD, True)])
def test_the_knob_installs_the_launch_and_off_leaves_fla_alone(monkeypatch, knob, default_on):
    fakes = {}
    for attribute, kernels, patch, norm_knob in _NORMS.values():
        fakes[norm_knob] = _FakeNorm(attribute, kernels, patch, norm_knob)
        monkeypatch.setattr(fla_launch, attribute, fakes[norm_knob])
    _set_knob(monkeypatch, next(other for other in fakes if other != knob), False)
    _set_knob(monkeypatch, knob, None)
    apply_fla_launch_options()
    assert all(tuner.keys == (["D"] if default_on else ["D", "NB"]) for tuner in fakes[knob].tuners())
    _set_knob(monkeypatch, knob, False)
    fakes[knob] = _FakeNorm(*next(norm for norm in _NORMS.values() if norm[3] == knob))
    monkeypatch.setattr(fla_launch, next(norm[0] for norm in _NORMS.values() if norm[3] == knob), fakes[knob])
    apply_fla_launch_options()
    assert all(tuner.keys == ["D", "NB"] for tuner in fakes[knob].tuners())
    _set_knob(monkeypatch, knob, True)
    apply_fla_launch_options()
    assert all(tuner.keys == ["D"] for tuner in fakes[knob].tuners())
    assert all(tuner.keys == ["D", "NB"] for other in fakes if other != knob for tuner in fakes[other].tuners())


def test_a_launch_source_without_a_function_fails_loud(fake_norm):
    last = fake_norm.kernels[-1]
    getattr(fake_norm, last).fn = types.SimpleNamespace(src="NB = 1", __name__=last)
    with pytest.raises(RuntimeError, match=f"{last} has no function definition.*turn {fake_norm.knob} off"):
        fake_norm.patch()


@pytest.mark.parametrize(
    "launcher",
    [fla_l2norm.l2norm_fwd, fla_gated_norm.layer_norm_gated_fwd, fla_gated_norm.layer_norm_gated_bwd],
    ids=["l2norm_fwd", "gated_fwd", "gated_bwd"],
)
def test_the_warm_rows_are_the_nb_bucket_the_locked_fla_computes(launcher):
    """FLA buckets rows as ``NB = cdiv(T, 2048 * 32)``: the warm size must be one bucket's worth, so a change of that
    formula fails here instead of silently warming another bucket."""
    source = ast.parse(inspect.getsource(launcher))
    (assignment,) = (
        node for node in ast.walk(source) if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "NB"
    )
    divisor = eval(compile(ast.Expression(assignment.value.args[1]), "<fla>", "eval"))  # noqa: S307
    assert assignment.value.func.attr == "cdiv" and divisor == fla_launch._WARM_ROWS


class _GatedDeltaRule(torch.nn.Module):
    def __init__(self, head_k_dim: int, device_type: str = "cuda"):
        super().__init__()
        self.head_k_dim = head_k_dim
        self._device = torch.device(device_type)

    def parameters(self, recurse=True):
        return iter([types.SimpleNamespace(device=self._device)])


@pytest.fixture
def l2norm_launches(monkeypatch):
    """Every forward and backward the warm-up launches, with the launches and their CUDA tensors replaced."""
    launches = []

    def forward(x):
        launches.append(("fwd", x.shape[-1], x.dtype))
        return x, x[:, 0]

    def backward(y, rstd, x):
        launches.append(("bwd", x.shape[-1], x.dtype))

    monkeypatch.setattr(fla_launch, "fla_l2norm", types.SimpleNamespace(l2norm_fwd=forward, l2norm_bwd=backward))
    monkeypatch.setattr(torch, "randn", lambda *shape, device, dtype: torch.zeros(shape, dtype=dtype))
    return launches


def _mixers(*widths, device_type="cuda"):
    return torch.nn.ModuleList(_GatedDeltaRule(width, device_type) for width in widths)


def test_warming_without_the_knob_launches_nothing(l2norm_launches, monkeypatch):
    monkeypatch.delenv(L2NORM_KNOB, raising=False)
    fla_launch.warm_fla_l2norm(_mixers(128))
    assert l2norm_launches == []


def test_warming_off_cuda_or_without_a_gated_delta_rule_launches_nothing(l2norm_launches, monkeypatch):
    monkeypatch.setenv(L2NORM_KNOB, "1")
    fla_launch.warm_fla_l2norm(_mixers(128, device_type="cpu"))
    fla_launch.warm_fla_l2norm(torch.nn.Linear(2, 2))
    assert l2norm_launches == []


def test_warming_runs_each_width_once_in_every_dtype_both_ways(l2norm_launches, monkeypatch):
    monkeypatch.setenv(L2NORM_KNOB, "1")
    fla_launch.warm_fla_l2norm(_mixers(128, 128, 64))
    expected = {
        (direction, width, dtype)
        for direction in ("fwd", "bwd")
        for width in (64, 128)
        for dtype in fla_launch._WARM_DTYPES
    }
    assert len(l2norm_launches) == len(expected) and set(l2norm_launches) == expected


def test_finalizing_warms_the_norm_of_the_models_own_layers(monkeypatch):
    warmed = []
    monkeypatch.setattr(finalization, "warm_fla_l2norm", warmed.append)
    model = torch.nn.Linear(2, 2)
    finalize_loaded_model(model)
    assert warmed == [model]


class _GatedNorm(torch.nn.Module):
    """A gated RMS norm whose weight claims a CUDA device without holding memory there."""

    def __init__(self, width: int, dtype=torch.bfloat16, device_type: str = "cuda", activation: str = "swish"):
        super().__init__()
        self.weight = types.SimpleNamespace(shape=(width,), dtype=dtype, device=torch.device(device_type))
        self.eps, self.activation = 1e-6, activation


@pytest.fixture
def gated_norm_launches(monkeypatch):
    """Every forward and backward the gated warm-up launches, with the launches and their CUDA tensors replaced."""
    launches = []

    def forward(*, x, g, weight, bias, activation, eps, is_rms_norm):
        assert is_rms_norm and bias is None and g.shape == x.shape
        launches.append(("fwd", x.shape, x.dtype, weight.dtype, activation))
        return x, None, x[:, 0], None

    def backward(*, dy, x, g, weight, bias, activation, eps, rstd, is_rms_norm, x_dtype):
        assert is_rms_norm and bias is None and x_dtype == x.dtype
        launches.append(("bwd", x.shape, x.dtype, weight.dtype, activation))

    fake = types.SimpleNamespace(layer_norm_gated_fwd=forward, layer_norm_gated_bwd=backward)
    monkeypatch.setattr(fla_launch, "fla_gated_norm", fake)
    monkeypatch.setattr(torch, "randn", lambda *shape, device, dtype: torch.zeros(shape, dtype=dtype))
    ones = torch.ones
    monkeypatch.setattr(torch, "ones", lambda *shape, device=None, dtype=None: ones(shape, dtype=dtype))
    return launches


def test_gated_warming_is_on_by_default_and_off_with_the_knob(gated_norm_launches, monkeypatch):
    _set_knob(monkeypatch, GATED_NORM_FIXED_NB_FIELD, False)
    fla_launch.warm_fla_gated_norm([_GatedNorm(128)])
    assert gated_norm_launches == []
    _set_knob(monkeypatch, GATED_NORM_FIXED_NB_FIELD, None)
    fla_launch.warm_fla_gated_norm([_GatedNorm(128, device_type="cpu")])
    assert gated_norm_launches == []
    fla_launch.warm_fla_gated_norm([_GatedNorm(128)])
    assert gated_norm_launches


def test_gated_warming_tunes_each_layout_once_in_every_dtype_both_ways(gated_norm_launches, monkeypatch):
    """One bucket of rows per width, gate and dtype, with the weight in the activations' dtype and in its stored one."""
    _set_knob(monkeypatch, GATED_NORM_FIXED_NB_FIELD, None)
    norms = [
        _GatedNorm(128),
        _GatedNorm(128),
        _GatedNorm(64, dtype=torch.float32),
        _GatedNorm(128, activation="sigmoid"),
    ]
    fla_launch.warm_fla_gated_norm(norms)
    rows = fla_launch._WARM_ROWS
    expected = {
        (direction, (rows, width), dtype, weight_dtype, activation)
        for width, stored, activation in (
            (128, torch.bfloat16, "swish"),
            (64, torch.float32, "swish"),
            (128, torch.bfloat16, "sigmoid"),
        )
        for dtype in fla_launch._WARM_DTYPES
        for weight_dtype in {dtype, stored}
        for direction in ("fwd", "bwd")
    }
    assert len(gated_norm_launches) == len(expected) and set(gated_norm_launches) == expected


def test_the_liger_swap_registers_the_warm_up_of_the_fused_norms(monkeypatch):
    """Both install paths, the class swap and the per-instance bind, register the warm-up, and it reaches exactly the
    norms that run fla's fused forward."""
    registered, warmed = [], []
    monkeypatch.setattr(kernel_warmups, "_warmups", registered)
    monkeypatch.setattr(fused_modules, "warm_fla_gated_norm", lambda norms: warmed.extend(norms))

    class GatedRMSNorm(torch.nn.Module):
        def __init__(self, width: int):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(width))
            self.variance_epsilon, self.activation = 1e-6, "silu"

    spec = LigerFamilySpec(model_types=("gated",), modeling_module="modeling", gated_rms_norm=("GatedRMSNorm",))
    modeling = types.ModuleType("modeling")
    modeling.GatedRMSNorm = GatedRMSNorm
    fused_modules.apply_fused_modules(modeling, spec, {"rms_norm": True})
    assert registered == [fused_modules.warm_fused_gated_rms_norms]
    swapped, bound, untouched = modeling.GatedRMSNorm(64), GatedRMSNorm(32), torch.nn.LayerNorm(16)
    registered.clear()
    model = torch.nn.ModuleList([swapped, bound, untouched])
    fused_modules.apply_fused_modules_to_model(model, spec, {"rms_norm": True})
    assert registered == [fused_modules.warm_fused_gated_rms_norms]
    kernel_warmups.warm_registered_kernels(model)
    assert warmed == [swapped, bound]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
