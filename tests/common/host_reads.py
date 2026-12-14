"""Counts, on CPU, the calls that would make the host wait for a CUDA device: reads of a tensor's values, value-sized
results (``nonzero``, boolean indexing, ``repeat_interleave`` without ``output_size``) and blocking copies from the
host. Tensors a test marks as host copies (``HostCopy``) are read freely; a non-blocking copy makes them device ones."""

import collections
import pathlib
import traceback

import torch
from torch.overrides import TorchFunctionMode

# Reads of values (``__bool__``, ``__int__``... behind ``if tensor``, ``int(tensor)``) and value-sized results.
_READS = frozenset(
    {
        "item",
        "tolist",
        "__bool__",
        "__int__",
        "__float__",
        "__index__",
        "nonzero",
        "argwhere",
        "masked_select",
        "unique",
    }
)


class HostCopy(torch.Tensor):
    """A tensor the host holds; results of ops on it are host tensors too."""


def _tensors(value) -> list[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (list, tuple)):
        return [tensor for item in value for tensor in _tensors(item)]
    return []


def _is_bool_index(index) -> bool:
    return any(tensor.dtype == torch.bool for tensor in _tensors(index))


def _names_a_device(args, kwargs) -> bool:
    """``Tensor.to``'s overloads: a device, a tensor whose device it takes (a host copy names the host), or only a
    dtype."""
    return "device" in kwargs or any(
        isinstance(arg, (torch.device, str)) or (isinstance(arg, torch.Tensor) and not isinstance(arg, HostCopy))
        for arg in args
    )


class HostReads(TorchFunctionMode):
    """``sites``: per call site (``name @ file:line`` of the first frame outside torch and this module), how many reads
    of device tensors it made."""

    def __init__(self):
        super().__init__()
        self.sites: collections.Counter[str] = collections.Counter()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = getattr(func, "__name__", "")
        result = func(*args, **kwargs)
        on_host = any(isinstance(tensor, HostCopy) for tensor in _tensors(list(args)))
        if name == "cuda" or (name == "to" and _names_a_device(args[1:], kwargs)):
            if on_host and not kwargs.get("non_blocking", False):
                self._record("blocking copy from the host")
            return result.as_subclass(torch.Tensor) if on_host and isinstance(result, torch.Tensor) else result
        if on_host:
            return result
        if name == "cpu" or name in _READS:
            self._record(name)
        elif name == "__getitem__" and _is_bool_index(args[1]):
            self._record("boolean index")
        elif name in ("index_put", "index_put_") and _is_bool_index(args[1]):
            self._record("boolean index_put")
        elif name == "repeat_interleave" and kwargs.get("output_size") is None and len(_tensors(list(args))) > 1:
            self._record("repeat_interleave")
        return result

    def _record(self, name: str) -> None:
        here = pathlib.Path(__file__).name
        frame = next(
            frame
            for frame in reversed(traceback.extract_stack()[:-2])
            if "/torch/" not in frame.filename and pathlib.Path(frame.filename).name != here
        )
        self.sites[f"{name} @ {pathlib.Path(frame.filename).name}:{frame.lineno}"] += 1
