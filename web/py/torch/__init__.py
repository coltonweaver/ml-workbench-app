"""A small PyTorch on NumPy, for running the course in a browser.

Real PyTorch has no browser build. This package has the same names, shapes,
dtypes, error messages and random numbers for the part of the API the course
uses (and the common things around it), so lesson code reads and behaves the
same: tensors with autograd, ``torch.nn``, ``torch.optim`` and a simulated
``torch.distributed``. It runs on the CPU, on one thread.
"""

from __future__ import annotations

import builtins
import contextlib
import math
import pickle
from collections.abc import Sequence
from typing import Any

import numpy as np

from . import _dtypes as _dt
from ._dtypes import (  # noqa: F401
    bfloat16, dtype, float16, float32, float64, int8, int16, int32, int64, uint8,
)
from ._engine import (  # noqa: F401
    enable_grad, inference_mode, is_grad_enabled, no_grad, set_grad_enabled,
)
from ._functions import *  # noqa: F401, F403
from ._functions import (  # noqa: F401
    abs, absolute, add, all, allclose, amax, amin, any, argmax, argmin, argsort, atan, bincount, bmm,
    broadcast_tensors, broadcast_to, cat, cdist, ceil, clamp, clamp_max, clamp_min, clip, concat, concatenate,
    cos, cosh, count_nonzero, cumprod, cumsum, diag, diagonal, div, divide, dot, einsum, equal, erf, exp, expm1,
    flip, floor, gather, greater, hstack, index_add, index_select, isclose, isfinite, isinf, isnan, less, lerp,
    log, log1p, log2, log10, log_softmax, logical_and, logical_not, logical_or, logsumexp, masked_fill,
    masked_select, max, maximum, mean, meshgrid, min, minimum, mm, mul, multiply, mv, nan_to_num, neg,
    nextafter, nonzero, norm, outer, pow, prod, reciprocal, relu, roll, round, rsqrt, scatter, scatter_add,
    searchsorted, sigmoid, sign, sin, sinh, softmax, sort, sqrt, square, stack, std, sub, subtract, sum,
    take_along_dim, tan, tanh, topk, trace, tril, triu, trunc, unique, var, vstack, where,
)
from ._random import Generator, get_rng_state, initial_seed, manual_seed, seed, set_rng_state  # noqa: F401
from ._random import default_generator as _default_generator
from ._tensor import (  # noqa: F401
    Size, Tensor, array_of as _array_of, chunk, device, matmul, split, tensor_split, wrap as _wrap,
)

__version__ = "2.16.0+browser"

bool = _dt.bool_  # noqa: A001
half, bfloat, float, double = _dt.float16, _dt.bfloat16, _dt.float32, _dt.float64  # noqa: A001
short, int, long = _dt.int16, _dt.int32, _dt.int64  # noqa: A001
inf, nan, pi, e = math.inf, math.nan, math.pi, math.e
newaxis = None
strided, contiguous_format, preserve_format = "strided", "contiguous_format", "preserve_format"

_default_dtype = _dt.float32


def get_default_dtype() -> dtype:
    return _default_dtype


def set_default_dtype(d: dtype) -> None:
    global _default_dtype
    if d.category != 2:
        raise TypeError(f"only floating-point types are supported as the default type, got {d!r}")
    _default_dtype = d


# ---- making tensors ------------------------------------------------------------------------

def _finish(a: Any, dtype: Any, device_: Any, requires_grad: Any) -> Tensor:
    if device_ is not None:
        device(device_)
    out = _wrap(a, dtype is bfloat16)
    return out.requires_grad_() if requires_grad else out


def _first(data: Any) -> Any:
    while isinstance(data, (list, tuple)) and data:
        data = data[0]
    return data


def _natural(data: Any) -> Any:
    """An array from lists, numbers, arrays or tensors, with the dtype
    PyTorch would pick: Python floats become the default dtype."""
    if isinstance(data, Tensor):
        return data._a
    if isinstance(data, (np.ndarray, np.generic)):
        return np.asarray(data)
    try:
        a = np.array(data)
    except ValueError as exc:
        raise ValueError(f"expected sequence of equal length: {exc}") from None
    if a.dtype.kind == "O":
        raise TypeError(f"can't convert {type(_first(data)).__name__} to a tensor")
    if isinstance(_first(data), (Tensor, np.ndarray, np.generic)):
        return a
    if a.dtype.kind == "f" or a.size == 0:
        return a.astype(_default_dtype.np)
    return a if a.dtype.kind == "b" else a.astype(np.int64)


def tensor(data: Any, *, dtype: Any = None, device: Any = None, requires_grad: Any = False) -> Tensor:
    """Always a copy of ``data``."""
    a = _natural(data)
    kind = dtype.np if dtype is not None else _dt.of(a.dtype).np
    if dtype is not None and dtype.category == 1 and a.dtype.kind == "f":
        a = np.trunc(a)
    return _finish(np.array(a, dtype=kind), dtype, device, requires_grad)


def as_tensor(data: Any, dtype: Any = None, device: Any = None) -> Tensor:
    """Like ``tensor``, but shares memory with an array when it can."""
    if isinstance(data, Tensor):
        return data if dtype is None else data.to(dtype)
    a = _natural(data)
    out = _finish(a if a.dtype in _dt.FROM_NUMPY else a.astype(_default_dtype.np), None, device, False)
    return out if dtype is None else out.to(dtype)


asarray = as_tensor


def from_numpy(ndarray: Any) -> Tensor:
    if not isinstance(ndarray, np.ndarray):
        raise TypeError(f"expected np.ndarray (got {type(ndarray).__name__})")
    _dt.of(ndarray.dtype)
    return _wrap(ndarray)


def _size(size: tuple[Any, ...]) -> tuple[Any, ...]:
    if not size:
        raise TypeError("received an invalid combination of arguments - got (), but expected a size")
    if len(size) == 1 and isinstance(size[0], (tuple, list)):
        size = tuple(size[0])
    return tuple(n.__index__() for n in size)


def _filled(value: Any):
    def make(*size: Any, dtype: Any = None, device: Any = None, requires_grad: Any = False,
             out: Any = None, **_: Any) -> Tensor:
        d = dtype or _default_dtype
        return _finish(np.full(_size(size), value, d.np), d, device, requires_grad)
    return make


zeros, ones, empty = _filled(0), _filled(1), _filled(0)


def full(size: Sequence[Any], fill_value: Any, *, dtype: Any = None, device: Any = None,
         requires_grad: Any = False) -> Tensor:
    value = _array_of(fill_value)
    d = dtype or {"b": _dt.bool_, "i": int64}.get(value.dtype.kind, _default_dtype)
    return _finish(np.full(_size((size,)), value, d.np), d, device, requires_grad)


def _like(value: Any):
    def make(input: Tensor, *, dtype: Any = None, device: Any = None, requires_grad: Any = False,  # noqa: A002
             memory_format: Any = None) -> Tensor:
        d = dtype or input.dtype
        return _finish(np.full(input._a.shape, value, d.np), d, device, requires_grad)
    return make


zeros_like, ones_like, empty_like = _like(0), _like(1), _like(0)


def full_like(input: Tensor, fill_value: Any, *, dtype: Any = None, device: Any = None) -> Tensor:  # noqa: A002
    return full(input._a.shape, fill_value, dtype=dtype or input.dtype, device=device)


def _whole(*values: Any) -> Any:
    return builtins.all(isinstance(v, builtins.int) for v in values)


def arange(start: Any, end: Any = None, step: Any = 1, *, dtype: Any = None, device: Any = None,
           requires_grad: Any = False) -> Tensor:
    if end is None:
        start, end = 0, start
    start, end, step = (v.item() if isinstance(v, (Tensor, np.generic)) else v for v in (start, end, step))
    whole = _whole(start, end, step)
    d = dtype or (int64 if whole else _default_dtype)
    count = builtins.max(math.ceil((end - start) / step), 0)
    a = start + step * np.arange(count, dtype=np.int64 if whole else np.float64)
    return _finish(a.astype(d.np), d, device, requires_grad)


def linspace(start: Any, end: Any, steps: Any, *, dtype: Any = None, device: Any = None,
             requires_grad: Any = False) -> Tensor:
    d = dtype or _default_dtype
    return _finish(np.linspace(start, end, steps, dtype=np.float64).astype(d.np), d, device, requires_grad)


def logspace(start: Any, end: Any, steps: Any, base: Any = 10.0, *, dtype: Any = None, device: Any = None,
             requires_grad: Any = False) -> Tensor:
    d = dtype or _default_dtype
    return _finish(np.logspace(start, end, steps, base=base).astype(d.np), d, device, requires_grad)


def eye(n: Any, m: Any = None, *, dtype: Any = None, device: Any = None, requires_grad: Any = False) -> Tensor:
    d = dtype or _default_dtype
    return _finish(np.eye(n, m, dtype=d.np), d, device, requires_grad)


# ---- random tensors ----------------------------------------------------------------------------

def rand(*size: Any, generator: Any = None, dtype: Any = None, device: Any = None,
         requires_grad: Any = False) -> Tensor:
    d = dtype or _default_dtype
    return _finish((generator or _default_generator).uniform(_size(size), d.np), d, device, requires_grad)


def randn(*size: Any, generator: Any = None, dtype: Any = None, device: Any = None,
          requires_grad: Any = False) -> Tensor:
    d = dtype or _default_dtype
    return _finish((generator or _default_generator).normal(_size(size), d.np), d, device, requires_grad)


def randint(low: Any, high: Any, size: Any = None, *, generator: Any = None, dtype: Any = None,
            device: Any = None, requires_grad: Any = False) -> Tensor:
    if size is None:
        low, high, size = 0, low, high
    d = dtype or int64
    a = (generator or _default_generator).integers(builtins.int(low), builtins.int(high), _size((size,)))
    return _finish(a.astype(d.np), d, device, requires_grad)


def randperm(n: Any, *, generator: Any = None, dtype: Any = None, device: Any = None) -> Tensor:
    d = dtype or int64
    return _finish((generator or _default_generator).permutation(n).astype(d.np), d, device, False)


def rand_like(input: Tensor, *, dtype: Any = None) -> Tensor:  # noqa: A002
    return rand(input._a.shape, dtype=dtype or input.dtype)


def randn_like(input: Tensor, *, dtype: Any = None) -> Tensor:  # noqa: A002
    return randn(input._a.shape, dtype=dtype or input.dtype)


def normal(mean: Any, std: Any = 1.0, size: Any = None, *, generator: Any = None) -> Tensor:
    if size is None:
        size = np.broadcast_shapes(_array_of(mean).shape, _array_of(std).shape)
    return randn(size, generator=generator) * std + mean


def bernoulli(input: Tensor, *, generator: Any = None) -> Tensor:  # noqa: A002
    u = (generator or _default_generator).uniform(input._a.shape, _dt.F64)
    return _wrap((u < input._a).astype(input._a.dtype))


def multinomial(input: Tensor, num_samples: Any, replacement: Any = False, *, generator: Any = None) -> Tensor:  # noqa: A002
    p = input._a
    if p.dtype.kind != "f":
        raise RuntimeError(f"multinomial only supports floating-point dtypes for input, got: {input.dtype}")
    if not np.isfinite(p).all() or (p < 0).any():
        raise RuntimeError("probability tensor contains either `inf`, `nan` or element < 0")
    if (p.sum(axis=-1) <= 0).any():
        raise RuntimeError("invalid multinomial distribution (sum of probabilities <= 0)")
    if not replacement and num_samples > p.shape[-1]:
        raise RuntimeError("cannot sample n_sample > prob_dist.size(-1) samples without replacement")
    rows = p[None] if p.ndim == 1 else p
    picks = (generator or _default_generator).multinomial(rows, num_samples, replacement)
    return _wrap(picks[0] if p.ndim == 1 else picks)


# ---- questions and settings ------------------------------------------------------------------------

def is_tensor(obj: Any) -> Any:
    return isinstance(obj, Tensor)


def is_floating_point(input: Tensor) -> Any:  # noqa: A002
    return input.is_floating_point()


def numel(input: Tensor) -> Any:  # noqa: A002
    return input.numel()


def result_type(a: Any, b: Any) -> dtype:
    from ._tensor import operands
    x, y = (a, b) if isinstance(a, Tensor) else (b, a)
    left, _, bf = operands(x, y)
    return bfloat16 if bf else _dt.of(left.dtype)


def promote_types(a: dtype, b: dtype) -> dtype:
    if a is b:
        return a
    return result_type(zeros(1, dtype=a), zeros(1, dtype=b))


class finfo:
    """The limits of a floating-point dtype."""

    def __init__(self, d: dtype) -> None:
        self.dtype = d.name
        if d is bfloat16:
            self.bits, self.eps = 16, 2.0 ** -7
            self.tiny = self.smallest_normal = 2.0 ** -126
            self.max = (2 - 2.0 ** -7) * 2.0 ** 127
        else:
            info = np.finfo(d.np)
            self.bits, self.eps, self.max = info.bits, info.eps.item(), info.max.item()
            self.tiny = self.smallest_normal = info.tiny.item()
        self.min = -self.max


class iinfo:
    def __init__(self, d: dtype) -> None:
        info = np.iinfo(d.np)
        self.bits, self.min, self.max = info.bits, info.min, info.max


def set_num_threads(n: Any) -> None:
    """There's one thread in here, whatever ``n`` says."""


def get_num_threads() -> Any:
    return 1


def use_deterministic_algorithms(mode: Any, *, warn_only: Any = False) -> None:
    """Everything here is deterministic."""


def set_printoptions(precision: Any = None, threshold: Any = None, edgeitems: Any = None, linewidth: Any = None,
                     **_: Any) -> None:
    from . import _printing
    for name, value in (("PRECISION", precision), ("THRESHOLD", threshold), ("EDGE", edgeitems), ("WIDTH", linewidth)):
        if value is not None:
            setattr(_printing, name, value)


def compile(model: Any = None, **_: Any) -> Any:  # noqa: A001
    """There's no compiler here, so the function comes back unchanged."""
    return model if model is not None else (lambda fn: fn)


@contextlib.contextmanager
def autocast(device_type: Any = "cpu", dtype: Any = None, enabled: Any = True, **_: Any):
    """Accepted so code that uses it runs; nothing is cast."""
    yield


# ---- saving ------------------------------------------------------------------------------------------

def save(obj: Any, f: Any) -> None:
    data = pickle.dumps(obj)
    if hasattr(f, "write"):
        f.write(data)
    else:
        with open(f, "wb") as out:
            out.write(data)


def load(f: Any, map_location: Any = None, *, weights_only: Any = True) -> Any:
    if hasattr(f, "read"):
        return pickle.loads(f.read())
    with open(f, "rb") as source:
        return pickle.loads(source.read())


from . import autograd, backends, cuda, linalg, nn, optim, random  # noqa: E402, F401
from .nn.parameter import Parameter as _Parameter  # noqa: E402, F401
