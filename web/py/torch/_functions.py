"""Functions of tensors: element-wise math, reductions, selection, joining.

Those that PyTorch also offers as methods are attached to Tensor at the end.
"""

from __future__ import annotations

import builtins
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from . import _dtypes as dt
from . import _kernels
from ._engine import GradMode
from ._tensor import (
    Size, Tensor, array_of, chunk, dims_of, edge, fit, floating, index_array, matmul, ndarray, needs, one_dim,
    operands, record, same_size, split, tensor_split, wrap,
)

# ---- one input, one output of the same shape ---------------------------------------


def _unary(name: str, fn: Callable[[ndarray], ndarray],
           slope: Callable[[ndarray, ndarray], ndarray | float] | None) -> Callable[..., Tensor]:
    """``slope(input, output)`` is the derivative; None means zero everywhere."""
    node = f"{name.capitalize()}Backward0"

    def op(input: Tensor) -> Tensor:  # noqa: A002 - PyTorch's argument name
        a = floating(input._a)
        with np.errstate(all="ignore"):
            value = fn(a)
        out = wrap(value, input._bf)
        if not needs(input):
            return out

        def run(g: ndarray):
            if slope is None:
                return (np.zeros_like(a),)
            with np.errstate(all="ignore"):
                return (g * slope(a, value),)
        return record(out, (input,), run, node)
    op.__name__ = op.__qualname__ = name
    return op


exp = _unary("exp", np.exp, lambda x, y: y)
expm1 = _unary("expm1", np.expm1, lambda x, y: y + 1)
log = _unary("log", np.log, lambda x, y: 1 / x)
log2 = _unary("log2", np.log2, lambda x, y: 1 / (x * math.log(2)))
log10 = _unary("log10", np.log10, lambda x, y: 1 / (x * math.log(10)))
log1p = _unary("log1p", np.log1p, lambda x, y: 1 / (x + 1))
sqrt = _unary("sqrt", np.sqrt, lambda x, y: 0.5 / y)
rsqrt = _unary("rsqrt", lambda x: 1 / np.sqrt(x), lambda x, y: -0.5 * y / x)
square = _unary("square", np.square, lambda x, y: 2 * x)
reciprocal = _unary("reciprocal", lambda x: 1 / x, lambda x, y: -y * y)
sin = _unary("sin", np.sin, lambda x, y: np.cos(x))
cos = _unary("cos", np.cos, lambda x, y: -np.sin(x))
tan = _unary("tan", np.tan, lambda x, y: 1 + y * y)
sinh = _unary("sinh", np.sinh, lambda x, y: np.cosh(x))
cosh = _unary("cosh", np.cosh, lambda x, y: np.sinh(x))
atan = _unary("atan", np.arctan, lambda x, y: 1 / (1 + x * x))
tanh = _unary("tanh", np.tanh, lambda x, y: 1 - y * y)
sigmoid = _unary("sigmoid", lambda x: 1 / (1 + np.exp(-x)), lambda x, y: y * (1 - y))
floor = _unary("floor", np.floor, None)
ceil = _unary("ceil", np.ceil, None)
trunc = _unary("trunc", np.trunc, None)
erf = _unary("erf", lambda x: _kernels.erf(x), lambda x, y: 2 / math.sqrt(math.pi) * np.exp(-x * x))


def round(input: Tensor, *, decimals: int = 0) -> Tensor:  # noqa: A001, A002
    a = input._a
    return record(wrap(np.round(a, decimals), input._bf), (input,), lambda g: (np.zeros_like(a),), "RoundBackward0")


def abs(input: Tensor) -> Tensor:  # noqa: A001, A002
    return input.__abs__()


def neg(input: Tensor) -> Tensor:  # noqa: A002
    return -input


def sign(input: Tensor) -> Tensor:  # noqa: A002
    a = input._a
    return record(wrap(np.sign(a), input._bf), (input,), lambda g: (np.zeros_like(a),), "SignBackward0")


def relu(input: Tensor) -> Tensor:  # noqa: A002
    a = input._a
    out = wrap(_kernels.gate(a, a), input._bf)
    if not needs(input):
        return out
    return record(out, (input,), lambda g: (_kernels.gate(g, a),), "ReluBackward0")


def clamp(input: Tensor, min: Any = None, max: Any = None) -> Tensor:  # noqa: A002
    if min is None and max is None:
        raise RuntimeError("torch.clamp: At least one of 'min' or 'max' must not be None")
    a = input._a
    lo, hi = (array_of(v) if isinstance(v, Tensor) else v for v in (min, max))
    if a.dtype.kind in "iu" and any(isinstance(v, float) for v in (lo, hi)):
        a = a.astype(dt.F32)
    value = a
    if lo is not None:
        value = np.maximum(value, lo)
    if hi is not None:
        value = np.minimum(value, hi)
    out = wrap(value, input._bf)
    if not needs(input):
        return out
    inside = np.ones(a.shape, bool)
    if lo is not None:
        inside &= a >= lo
    if hi is not None:
        inside &= a <= hi
    return record(out, (input,), lambda g: (fit(g * inside, a),), "ClampBackward1")


def clamp_min(input: Tensor, min: Any) -> Tensor:  # noqa: A002
    return clamp(input, min=min)


def clamp_max(input: Tensor, max: Any) -> Tensor:  # noqa: A002
    return clamp(input, max=max)


def isnan(input: Tensor) -> Tensor:  # noqa: A002
    return wrap(np.isnan(input._a))


def isinf(input: Tensor) -> Tensor:  # noqa: A002
    return wrap(np.isinf(input._a))


def isfinite(input: Tensor) -> Tensor:  # noqa: A002
    return wrap(np.isfinite(input._a))


def nan_to_num(input: Tensor, nan: float = 0.0, posinf: float | None = None,  # noqa: A002
               neginf: float | None = None) -> Tensor:
    a = input._a
    good = np.isfinite(a)
    return record(wrap(np.nan_to_num(a, nan=nan, posinf=posinf, neginf=neginf), input._bf), (input,),
                  lambda g: (g * good,), "NanToNumBackward0")


def logical_not(input: Tensor) -> Tensor:  # noqa: A002
    return wrap(np.logical_not(input._a))


def logical_and(input: Tensor, other: Tensor) -> Tensor:  # noqa: A002
    return wrap(np.logical_and(input._a, other._a))


def logical_or(input: Tensor, other: Tensor) -> Tensor:  # noqa: A002
    return wrap(np.logical_or(input._a, other._a))


# ---- two inputs -------------------------------------------------------------------------

def add(input: Any, other: Any, *, alpha: float = 1) -> Tensor:  # noqa: A002
    return input + (other if alpha == 1 else other * alpha)


def sub(input: Any, other: Any, *, alpha: float = 1) -> Tensor:  # noqa: A002
    return input - (other if alpha == 1 else other * alpha)


def mul(input: Any, other: Any) -> Tensor:  # noqa: A002
    return input * other


def div(input: Any, other: Any, *, rounding_mode: str | None = None) -> Tensor:  # noqa: A002
    if rounding_mode == "floor":
        return input // other
    if rounding_mode == "trunc":
        return trunc(input / other).to(input.dtype)
    return input / other


def pow(input: Any, exponent: Any) -> Tensor:  # noqa: A001, A002
    return input ** exponent


def _pick(name: str, fn: Callable[..., ndarray], first: Callable[..., ndarray]) -> Callable[[Tensor, Any], Tensor]:
    def op(input: Tensor, other: Any) -> Tensor:  # noqa: A002
        a, b, bf = operands(input, other)
        same_size(a, b)
        out = wrap(fn(a, b), bf)
        if not (needs(input) or needs(other)):
            return out
        # Equal entries share the gradient, as in PyTorch.
        tie, mask = np.equal(a, b) * 0.5, first(a, b)
        weight = np.where(tie > 0, tie, mask).astype(a.dtype)
        return record(out, (input, other), lambda g: (
            fit(g * weight, input._a), fit(g * (1 - weight), other._a) if isinstance(other, Tensor) else None), name)
    return op


maximum = _pick("MaximumBackward0", np.maximum, np.greater)
minimum = _pick("MinimumBackward0", np.minimum, np.less)


def where(condition: Tensor, input: Any = None, other: Any = None) -> Any:  # noqa: A002
    if input is None:
        return nonzero(condition, as_tuple=True)
    c = condition._a
    if c.dtype.kind != "b":
        raise RuntimeError(f"where expected condition to be a boolean tensor, but got a tensor with dtype {condition.dtype}")
    if isinstance(input, Tensor):
        x, y, bf = operands(input, other)
    elif isinstance(other, Tensor):
        y, x, bf = operands(other, input)
    else:
        whole = type(input) is not float and type(other) is not float
        return wrap(np.where(c, input, other).astype(dt.I64 if whole else dt.F32))
    kind = x.dtype if isinstance(x, ndarray) else y.dtype
    out = wrap(np.where(c, x, y).astype(kind), bf)
    return record(out, (input, other), lambda g: (
        fit(g * c, input._a) if isinstance(input, Tensor) else None,
        fit(g * ~c, other._a) if isinstance(other, Tensor) else None), "WhereBackward0")


def lerp(input: Tensor, end: Tensor, weight: Any) -> Tensor:  # noqa: A002
    return input + (end - input) * weight


def equal(input: Tensor, other: Tensor) -> bool:  # noqa: A002
    return input._a.shape == other._a.shape and builtins.bool(np.array_equal(input._a, other._a))


def _close(a: ndarray, b: Any, rtol: float, atol: float, equal_nan: bool) -> ndarray:
    if isinstance(b, ndarray) and a.dtype != b.dtype:
        raise RuntimeError(f"Float did not match {dt.of(b.dtype)}" if a.dtype == dt.F32 else
                           f"{dt.of(a.dtype)} did not match {dt.of(b.dtype)}")
    with np.errstate(invalid="ignore"):
        return np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=equal_nan)


def isclose(input: Tensor, other: Tensor, rtol: float = 1e-5, atol: float = 1e-8,  # noqa: A002
            equal_nan: bool = False) -> Tensor:
    same_size(input._a, other._a)
    return wrap(_close(input._a, other._a, rtol, atol, equal_nan))


def allclose(input: Tensor, other: Tensor, rtol: float = 1e-5, atol: float = 1e-8,  # noqa: A002
             equal_nan: bool = False) -> bool:
    same_size(input._a, other._a)
    return builtins.bool(np.all(_close(input._a, other._a, rtol, atol, equal_nan)))


def nextafter(input: Tensor, other: Tensor) -> Tensor:  # noqa: A002
    if not input._bf:
        return wrap(np.nextafter(input._a, other._a))
    # A bfloat16 is the top half of a float32's bits, so step in that half.
    a, b = np.broadcast_arrays(input._a, other._a)
    away = (b > a) == (a > 0)
    bits = a.view(np.int32) + np.where(away, 1 << 16, -(1 << 16))
    tiny = np.where(b > 0, 1 << 16, (1 << 16) - (1 << 31))
    stepped = np.where(a == 0, tiny, bits).astype(np.int32).view(np.float32)
    return wrap(np.where(a == b, a, stepped).astype(np.float32), True)


def _product(name: str, wanted: int) -> Callable[[Tensor, Tensor], Tensor]:
    def op(input: Tensor, mat2: Tensor) -> Tensor:  # noqa: A002
        if input._a.ndim != wanted or mat2._a.ndim != wanted:
            raise RuntimeError(f"{name}: expected {wanted}D tensors, got {input._a.ndim}D and {mat2._a.ndim}D")
        return matmul(input, mat2)
    return op


mm, bmm, dot = _product("mm", 2), _product("bmm", 3), _product("dot", 1)


def mv(input: Tensor, vec: Tensor) -> Tensor:  # noqa: A002
    return matmul(input, vec)


def outer(input: Tensor, vec2: Tensor) -> Tensor:  # noqa: A002
    return input.reshape(-1, 1) * vec2.reshape(1, -1)


def einsum(equation: str, *tensors: Any) -> Tensor:
    if len(tensors) == 1 and isinstance(tensors[0], (list, tuple)):
        tensors = tuple(tensors[0])
    spec = equation.replace(" ", "")
    left, arrow, right = spec.partition("->")
    terms = left.split(",")
    if len(terms) != len(tensors):
        raise RuntimeError(f"einsum(): fewer or more operands were provided than specified in the equation "
                           f"({len(tensors)} for {len(terms)})")
    if not arrow:
        letters = [c for c in left if c.isalpha()]
        right = ("..." if "..." in left else "") + "".join(c for c in sorted(set(letters)) if letters.count(c) == 1)
    arrays = [t._a for t in tensors]
    try:
        out = wrap(np.einsum(f"{left}->{right}", *arrays, optimize=True))
    except ValueError as exc:
        raise RuntimeError(f"einsum(): {exc}") from None
    if not builtins.any(needs(t) for t in tensors):
        return out

    def grad_of(i: int, g: ndarray) -> ndarray:
        rest = [(t, a) for j, (t, a) in enumerate(zip(terms, arrays)) if j != i]
        known = set(right) | {c for t, _ in rest for c in t}
        mine = terms[i]
        kept = "".join(c for c in mine if not c.isalpha() or c in known)
        value = np.einsum(",".join([right, *(t for t, _ in rest)]) + "->" + kept, g, *(a for _, a in rest),
                          optimize=True)
        # Letters only this input has were summed away; every entry along
        # them gets the same gradient.
        if kept != mine:
            shape = [n if c in known else 1 for c, n in zip(mine, arrays[i].shape)]
            value = np.broadcast_to(value.reshape(shape), arrays[i].shape)
        return fit(value, arrays[i])
    return record(out, tensors, lambda g: tuple(
        grad_of(i, g) if edge(t) is not None else None for i, t in enumerate(tensors)), "EinsumBackward0")


# ---- reductions -------------------------------------------------------------------------

def _axes(dim: Any, ndim: int) -> tuple[int, ...] | None:
    return None if dim is None or dim == () or dim == [] else dims_of(dim, ndim)


def _spread(g: ndarray, shape: tuple[int, ...], axes: tuple[int, ...] | None, keepdim: bool) -> ndarray:
    """Put the reduced axes back, as size 1, so g broadcasts over the input."""
    if keepdim or not shape:
        return g
    axes = tuple(range(len(shape))) if axes is None else axes
    return g.reshape(tuple(1 if i in axes else n for i, n in enumerate(shape)))


def sum(input: Tensor, dim: Any = None, keepdim: bool = False, *, dtype: Any = None) -> Tensor:  # noqa: A001, A002
    if dtype is not None:
        input = input.to(dtype)  # noqa: A001
    a = input._a
    axes = _axes(dim, a.ndim)
    whole = a.dtype.kind != "f"
    out = wrap(a.sum(axis=axes, keepdims=keepdim, dtype=dt.I64 if whole else None), input._bf)
    if whole or not needs(input):
        return out
    shape = a.shape
    return record(out, (input,), lambda g: (np.broadcast_to(_spread(g, shape, axes, keepdim), shape),),
                  "SumBackward0" if axes is None else "SumBackward1")


def mean(input: Tensor, dim: Any = None, keepdim: bool = False, *, dtype: Any = None) -> Tensor:  # noqa: A002
    if dtype is not None:
        input = input.to(dtype)  # noqa: A001
    a = input._a
    if a.dtype.kind != "f":
        raise NotImplementedError("mean(): could not infer output dtype. Input dtype must be either a floating point or "
                                  f"complex dtype. Got: {input.dtype}")
    axes = _axes(dim, a.ndim)
    count = a.size if axes is None else math.prod(a.shape[i] for i in axes)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = wrap(np.true_divide(a.sum(axis=axes, keepdims=keepdim), count), input._bf)
    if out._a.dtype != a.dtype:
        out._a = out._a.astype(a.dtype)
    if not needs(input):
        return out
    shape = a.shape
    return record(out, (input,), lambda g: (np.broadcast_to(_spread(g, shape, axes, keepdim) / count, shape),),
                  "MeanBackward0" if axes is None else "MeanBackward1")


def var(input: Tensor, dim: Any = None, unbiased: bool | None = None, keepdim: bool = False, *,  # noqa: A002
        correction: int = 1) -> Tensor:
    if isinstance(dim, builtins.bool):
        dim, unbiased = None, dim
    if unbiased is not None:
        correction = int(unbiased)
    a = input._a
    axes = _axes(dim, a.ndim)
    count = a.size if axes is None else math.prod(a.shape[i] for i in axes)
    centered = a - a.mean(axis=axes, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        value = np.true_divide((centered * centered).sum(axis=axes, keepdims=keepdim), builtins.max(count - correction, 0))
    shape = a.shape
    return record(wrap(np.asarray(value).astype(a.dtype), input._bf), (input,), lambda g: (
        _spread(g, shape, axes, keepdim) * centered * (2 / builtins.max(count - correction, 1)),), "VarBackward0")


def std(input: Tensor, dim: Any = None, unbiased: bool | None = None, keepdim: bool = False, *,  # noqa: A002
        correction: int = 1) -> Tensor:
    return sqrt(var(input, dim, unbiased, keepdim, correction=correction))


def prod(input: Tensor, dim: int | None = None, keepdim: bool = False) -> Tensor:  # noqa: A002
    a = input._a
    axes = _axes(dim, a.ndim)
    value = a.prod(axis=axes, keepdims=True, dtype=dt.I64 if a.dtype.kind != "f" else None)
    out = value if keepdim else value.reshape(tuple(
        n for i, n in enumerate(a.shape) if axes is not None and i not in axes))
    return record(wrap(out, input._bf), (input,), lambda g: (_spread(g, a.shape, axes, keepdim) * value / a,),
                  "ProdBackward0")


def norm(input: Tensor, p: Any = 2, dim: Any = None, keepdim: bool = False) -> Tensor:  # noqa: A002
    if p in ("fro", 2, 2.0, None):
        a = input._a
        axes = _axes(dim, a.ndim)
        value = np.sqrt((a * a).sum(axis=axes, keepdims=True))
        out = value if keepdim else value.reshape(() if axes is None else tuple(
            n for i, n in enumerate(a.shape) if i not in axes))

        def run(g: ndarray):
            with np.errstate(divide="ignore", invalid="ignore"):
                unit = np.where(value > 0, a / value, 0)
            return ((_spread(g, a.shape, axes, keepdim) * unit).astype(a.dtype),)
        return record(wrap(out, input._bf), (input,), run, "NormBackward0")
    if p == math.inf:
        return amax(abs(input), dim, keepdim)
    if p == 0:
        return sum((input != 0).to(input.dtype), dim, keepdim)
    return sum(abs(input) ** p, dim, keepdim) ** (1 / p)


def logsumexp(input: Tensor, dim: Any, keepdim: bool = False) -> Tensor:  # noqa: A002
    a = input._a
    axes = _axes(dim, a.ndim)
    top = a.max(axis=axes, keepdims=True)
    top = np.where(np.isfinite(top), top, 0).astype(a.dtype)
    e = np.exp(a - top)
    total = e.sum(axis=axes, keepdims=True)
    with np.errstate(divide="ignore"):
        value = np.log(total) + top
    out = value if keepdim else value.reshape(tuple(n for i, n in enumerate(a.shape) if i not in (axes or ())))
    return record(wrap(out, input._bf), (input,), lambda g: (_spread(g, a.shape, axes, keepdim) * e / total,),
                  "LogsumexpBackward0")


class _Pair(tuple):
    """What max/min/sort/topk along a dim return: values and indices."""

    def __new__(cls, values: Tensor, indices: Tensor):
        return tuple.__new__(cls, (values, indices))

    values = property(lambda self: self[0])
    indices = property(lambda self: self[1])

    def __repr__(self) -> str:
        return f"torch.return_types(\nvalues={self[0]!r},\nindices={self[1]!r})"


def _along(input: Tensor, index: ndarray, dim: int) -> Tensor:  # noqa: A002
    """take_along_axis with a gradient."""
    a = input._a

    def run(g: ndarray):
        z = np.zeros_like(a)
        np.put_along_axis(z, index, g, dim)
        return (z,)
    return record(wrap(np.take_along_axis(a, index, dim), input._bf), (input,), run, "GatherBackward0")


def _extreme(name: str, arg: Callable[..., ndarray], both: Callable[[Tensor, Any], Tensor]) -> Callable[..., Any]:
    def op(input: Tensor, dim: Any = None, keepdim: bool = False) -> Any:  # noqa: A002
        if isinstance(dim, Tensor):
            return both(input, dim)
        if dim is None:
            return (amax if name == "max" else amin)(input)
        dim = one_dim(dim, input._a.ndim)
        index = arg(input._a, axis=dim, keepdims=True)
        values = _along(input, index, dim)
        indices = wrap(index.astype(dt.I64))
        return _Pair(values, indices) if keepdim else _Pair(values.squeeze(dim), indices.squeeze(dim))
    op.__name__ = name
    return op


max = _extreme("max", np.argmax, maximum)  # noqa: A001
min = _extreme("min", np.argmin, minimum)  # noqa: A001


def _amax(name: str, fn: Callable[..., ndarray]) -> Callable[..., Tensor]:
    def op(input: Tensor, dim: Any = None, keepdim: bool = False) -> Tensor:  # noqa: A002
        a = input._a
        if a.size == 0:
            raise RuntimeError(f"{name}(): Expected reduction dim to be specified for input.numel() == 0. "
                               "Specify the reduction dim with the 'dim' argument.")
        axes = _axes(dim, a.ndim)
        value = fn(a, axis=axes, keepdims=True)
        out = value if keepdim else value.reshape(() if axes is None else tuple(
            n for i, n in enumerate(a.shape) if i not in axes))

        def run(g: ndarray):
            hit = a == value
            return ((_spread(g, a.shape, axes, keepdim) * hit / hit.sum(axis=axes, keepdims=True)).astype(a.dtype),)
        return record(wrap(out, input._bf), (input,), run, f"{name.capitalize()}Backward0")
    return op


amax, amin = _amax("amax", np.max), _amax("amin", np.min)


def argmax(input: Tensor, dim: int | None = None, keepdim: bool = False) -> Tensor:  # noqa: A002
    return wrap(np.argmax(input._a, axis=dim, keepdims=keepdim).astype(dt.I64))


def argmin(input: Tensor, dim: int | None = None, keepdim: bool = False) -> Tensor:  # noqa: A002
    return wrap(np.argmin(input._a, axis=dim, keepdims=keepdim).astype(dt.I64))


def all(input: Tensor, dim: Any = None, keepdim: bool = False) -> Tensor:  # noqa: A001, A002
    return wrap(np.all(input._a, axis=_axes(dim, input._a.ndim), keepdims=keepdim))


def any(input: Tensor, dim: Any = None, keepdim: bool = False) -> Tensor:  # noqa: A001, A002
    return wrap(np.any(input._a, axis=_axes(dim, input._a.ndim), keepdims=keepdim))


def count_nonzero(input: Tensor, dim: Any = None) -> Tensor:  # noqa: A002
    return sum(input != 0, dim)


def cumsum(input: Tensor, dim: int) -> Tensor:  # noqa: A002
    a = input._a
    dim = one_dim(dim, a.ndim)
    value = np.cumsum(a, axis=dim, dtype=dt.I64 if a.dtype.kind != "f" else a.dtype)
    return record(wrap(value, input._bf), (input,), lambda g: (
        np.flip(np.cumsum(np.flip(g, dim), axis=dim), dim),), "CumsumBackward0")


def cumprod(input: Tensor, dim: int) -> Tensor:  # noqa: A002
    return exp(cumsum(log(input), dim)) if needs(input) else wrap(np.cumprod(input._a, axis=dim), input._bf)


# ---- sorting and searching ----------------------------------------------------------------

def _order(a: ndarray, dim: int, descending: bool) -> ndarray:
    if not descending:
        return np.argsort(a, axis=dim, kind="stable")
    # Stable in descending order too: reverse, sort, reverse back.
    n = a.shape[dim]
    return np.flip(n - 1 - np.argsort(np.flip(a, dim), axis=dim, kind="stable"), dim)


def argsort(input: Tensor, dim: int = -1, descending: bool = False, stable: bool = False) -> Tensor:  # noqa: A002
    if input._a.ndim == 0:
        return wrap(np.zeros((), dt.I64))
    return wrap(_order(input._a, one_dim(dim, input._a.ndim), descending).astype(dt.I64))


def sort(input: Tensor, dim: int = -1, descending: bool = False, stable: bool = False) -> _Pair:  # noqa: A002
    dim = one_dim(dim, input._a.ndim)
    index = _order(input._a, dim, descending)
    return _Pair(_along(input, index, dim), wrap(index.astype(dt.I64)))


def topk(input: Tensor, k: int, dim: int = -1, largest: bool = True, sorted: bool = True) -> _Pair:  # noqa: A002
    dim = one_dim(dim, input._a.ndim)
    if k > input._a.shape[dim]:
        raise RuntimeError("selected index k out of range")
    index = np.take(_order(input._a, dim, largest), np.arange(k), axis=dim)
    return _Pair(_along(input, index, dim), wrap(index.astype(dt.I64)))


def nonzero(input: Tensor, *, as_tuple: bool = False) -> Any:  # noqa: A002
    found = np.nonzero(input._a)
    if as_tuple:
        return tuple(wrap(i.astype(dt.I64)) for i in found)
    return wrap(np.stack(found, axis=-1).astype(dt.I64))


def unique(input: Tensor, sorted: bool = True, return_inverse: bool = False,  # noqa: A002
           return_counts: bool = False, dim: int | None = None) -> Any:
    out = np.unique(input._a, return_inverse=return_inverse, return_counts=return_counts, axis=dim)
    if not isinstance(out, tuple):
        return wrap(out)
    return (wrap(out[0]), *(wrap(o.astype(dt.I64)) for o in out[1:]))


def bincount(input: Tensor, weights: Tensor | None = None, minlength: int = 0) -> Tensor:  # noqa: A002
    counts = np.bincount(input._a, None if weights is None else weights._a, minlength)
    return wrap(counts.astype(dt.I64) if weights is None else counts)


def searchsorted(sorted_sequence: Tensor, values: Any, *, right: bool = False) -> Tensor:
    found = np.searchsorted(sorted_sequence._a, array_of(values), "right" if right else "left")
    return wrap(np.asarray(found).astype(dt.I64))


# ---- selecting ----------------------------------------------------------------------------

def masked_fill(input: Tensor, mask: Tensor, value: Any) -> Tensor:  # noqa: A002
    a, m = input._a, mask._a
    if m.dtype.kind != "b":
        raise RuntimeError(f"masked_fill_ only supports boolean masks, but got mask with dtype {mask.dtype}")
    same_size(a, m)
    out = wrap(np.where(m, array_of(value).astype(a.dtype), a), input._bf)
    return record(out, (input, value), lambda g: (
        fit(np.where(m, np.zeros((), g.dtype), g), a), fit(g * m, value._a) if isinstance(value, Tensor) else None),
        "MaskedFillBackward0")


def masked_select(input: Tensor, mask: Tensor) -> Tensor:  # noqa: A002
    return input[mask]


def gather(input: Tensor, dim: int, index: Tensor) -> Tensor:  # noqa: A002
    a, idx = input._a, index_array(index)
    dim = one_dim(dim, a.ndim)
    if idx.ndim != a.ndim:
        raise RuntimeError("Index tensor must have the same number of dimensions as input tensor")
    bad = idx[(idx < 0) | (idx >= a.shape[dim])]
    if bad.size:
        raise RuntimeError(f"index {bad[0]} is out of bounds for dimension {dim} with size {a.shape[dim]}")
    where_ = _grid(idx, dim)

    def run(g: ndarray):
        z = np.zeros_like(a)
        np.add.at(z, where_, g)
        return (z,)
    return record(wrap(a[where_], input._bf), (input,), run, "GatherBackward0")


def _grid(index: ndarray, dim: int) -> tuple[ndarray, ...]:
    """Open-mesh indices with ``index`` along ``dim``."""
    grid = list(np.ogrid[tuple(slice(n) for n in index.shape)])
    grid[dim] = index
    return tuple(grid)


def scatter(input: Tensor, dim: int, index: Tensor, src: Any = None, *, value: Any = None) -> Tensor:  # noqa: A002
    src = value if src is None else src
    a, idx = input._a, index_array(index)
    where_ = _grid(idx, one_dim(dim, a.ndim))
    new = a.copy()
    part = tuple(slice(n) for n in idx.shape)
    new[where_] = src._a[part] if isinstance(src, Tensor) else src

    def run(g: ndarray):
        rest = g.copy()
        rest[where_] = 0
        back = None
        if isinstance(src, Tensor):
            back = np.zeros_like(src._a)
            back[part] = g[where_]
        return rest, back
    return record(wrap(new, input._bf), (input, src), run, "ScatterBackward0")


def scatter_add(input: Tensor, dim: int, index: Tensor, src: Tensor) -> Tensor:  # noqa: A002
    a, idx = input._a, index_array(index)
    where_ = _grid(idx, one_dim(dim, a.ndim))
    part = tuple(slice(n) for n in idx.shape)
    new = a.copy()
    np.add.at(new, where_, src._a[part])

    def run(g: ndarray):
        back = np.zeros_like(src._a)
        back[part] = g[where_]
        return g, back
    return record(wrap(new, input._bf), (input, src), run, "ScatterAddBackward0")


def index_select(input: Tensor, dim: int, index: Tensor) -> Tensor:  # noqa: A002
    return input[(slice(None),) * one_dim(dim, input._a.ndim) + (index,)]


def index_add(input: Tensor, dim: int, index: Tensor, source: Tensor, *, alpha: float = 1) -> Tensor:  # noqa: A002
    a, idx = input._a, index_array(index)
    where_ = (slice(None),) * one_dim(dim, a.ndim) + (idx,)
    new = a.copy()
    np.add.at(new, where_, source._a * alpha)
    return record(wrap(new, input._bf), (input, source), lambda g: (g, g[where_] * alpha), "IndexAddBackward0")


def take_along_dim(input: Tensor, indices: Tensor, dim: int) -> Tensor:  # noqa: A002
    return gather(input, dim, indices)


def flip(input: Tensor, *dims: Any) -> Tensor:  # noqa: A002
    axes = dims_of(dims[0] if len(dims) == 1 else dims, input._a.ndim)
    return record(wrap(np.flip(input._a, axes).copy(), input._bf), (input,), lambda g: (np.flip(g, axes),),
                  "FlipBackward0")


def roll(input: Tensor, shifts: Any, dims: Any = None) -> Tensor:  # noqa: A002
    back = tuple(-s for s in shifts) if isinstance(shifts, (tuple, list)) else -shifts
    return record(wrap(np.roll(input._a, shifts, dims), input._bf), (input,), lambda g: (np.roll(g, back, dims),),
                  "RollBackward0")


def tril(input: Tensor, diagonal: int = 0) -> Tensor:  # noqa: A002
    return record(wrap(np.tril(input._a, diagonal), input._bf), (input,), lambda g: (np.tril(g, diagonal),),
                  "TrilBackward0")


def triu(input: Tensor, diagonal: int = 0) -> Tensor:  # noqa: A002
    return record(wrap(np.triu(input._a, diagonal), input._bf), (input,), lambda g: (np.triu(g, diagonal),),
                  "TriuBackward0")


def diag(input: Tensor, diagonal: int = 0) -> Tensor:  # noqa: A002
    if input._a.ndim == 2:
        return input.diagonal(diagonal)
    return record(wrap(np.diag(input._a, diagonal), input._bf), (input,), lambda g: (np.diagonal(g, diagonal),),
                  "DiagBackward0")


def diagonal(input: Tensor, offset: int = 0, dim1: int = 0, dim2: int = 1) -> Tensor:  # noqa: A002
    return input.diagonal(offset, dim1, dim2)


def trace(input: Tensor) -> Tensor:  # noqa: A002
    return sum(input.diagonal())


# ---- joining ------------------------------------------------------------------------------

def cat(tensors: Sequence[Tensor], dim: int = 0) -> Tensor:
    tensors = tuple(t for t in tensors)
    if not tensors:
        raise RuntimeError("torch.cat(): expected a non-empty list of Tensors")
    # An empty 1D tensor joins anything, which makes ``out = torch.empty(0)`` loops work.
    parts = tuple(t for t in tensors if t._a.shape != (0,)) or tensors
    arrays = [t._a for t in parts]
    axis = one_dim(dim, arrays[0].ndim)
    for i, a in enumerate(arrays[1:], 1):
        if a.ndim != arrays[0].ndim:
            raise RuntimeError(f"Tensors must have same number of dimensions: got {arrays[0].ndim} and {a.ndim}")
        for d, (m, n) in enumerate(zip(arrays[0].shape, a.shape)):
            if d != axis and m != n:
                raise RuntimeError(f"Sizes of tensors must match except in dimension {axis}. Expected size {m} but "
                                   f"got size {n} for tensor number {i} in the list.")
    kind = arrays[0].dtype
    for a in arrays[1:]:
        kind = dt.promoted(np.empty(1, kind), np.empty(1, a.dtype))
    out = wrap(np.concatenate(arrays, axis=axis, dtype=kind), builtins.all(t._bf for t in parts))
    if not builtins.any(needs(t) for t in parts):
        return out
    ends = np.cumsum([a.shape[axis] for a in arrays]).tolist()
    lead = (slice(None),) * axis
    return record(out, parts, lambda g: tuple(
        fit(g[(*lead, slice(e - a.shape[axis], e))], a) for a, e in zip(arrays, ends)), "CatBackward0")


concat = concatenate = cat


def stack(tensors: Sequence[Tensor], dim: int = 0) -> Tensor:
    tensors = tuple(tensors)
    if not tensors:
        raise RuntimeError("stack expects a non-empty TensorList")
    first = tensors[0]._a.shape
    for i, t in enumerate(tensors):
        if t._a.shape != first:
            raise RuntimeError(f"stack expects each tensor to be equal size, but got {list(first)} at entry 0 and "
                               f"{list(t._a.shape)} at entry {i}")
    axis = one_dim(dim, len(first) + 1)
    kind = tensors[0]._a.dtype
    for t in tensors[1:]:
        kind = dt.promoted(np.empty(1, kind), np.empty(1, t._a.dtype))
    out = wrap(np.stack([t._a for t in tensors], axis=axis, dtype=kind), builtins.all(t._bf for t in tensors))
    lead = (slice(None),) * axis
    return record(out, tensors, lambda g: tuple(
        fit(np.asarray(g[(*lead, i)]), t._a) for i, t in enumerate(tensors)), "StackBackward0")


def vstack(tensors: Sequence[Tensor]) -> Tensor:
    return cat([t.reshape(1, -1) if t._a.ndim < 2 else t for t in tensors], 0)


def hstack(tensors: Sequence[Tensor]) -> Tensor:
    return cat(tensors, 0 if tensors[0]._a.ndim < 2 else 1)


def meshgrid(*tensors: Any, indexing: str = "ij") -> tuple[Tensor, ...]:
    if len(tensors) == 1 and isinstance(tensors[0], (list, tuple)):
        tensors = tuple(tensors[0])
    return tuple(wrap(a) for a in np.meshgrid(*(t._a for t in tensors), indexing=indexing))


def broadcast_to(input: Tensor, size: Sequence[int]) -> Tensor:  # noqa: A002
    return input.expand(*size)


def broadcast_tensors(*tensors: Tensor) -> tuple[Tensor, ...]:
    shape = np.broadcast_shapes(*(t._a.shape for t in tensors))
    return tuple(t.expand(*shape) for t in tensors)


def cdist(x1: Tensor, x2: Tensor, p: float = 2.0) -> Tensor:
    return norm(x1.unsqueeze(-2) - x2.unsqueeze(-3), p, dim=-1)


# ---- softmax and friends --------------------------------------------------------------------

def softmax(input: Tensor, dim: int, dtype: Any = None) -> Tensor:  # noqa: A002
    if dtype is not None:
        input = input.to(dtype)  # noqa: A001
    a = input._a
    if a.dtype.kind != "f":
        raise RuntimeError(f'"softmax_lastdim_kernel_impl" not implemented for \'{input.dtype.name}\'')
    dim = one_dim(dim, a.ndim)
    with np.errstate(invalid="ignore"):
        p = np.exp(a - a.max(axis=dim, keepdims=True))
        p /= p.sum(axis=dim, keepdims=True)
    return record(wrap(p, input._bf), (input,), lambda g: (
        p * (g - (g * p).sum(axis=dim, keepdims=True)),), "SoftmaxBackward0")


def log_softmax(input: Tensor, dim: int, dtype: Any = None) -> Tensor:  # noqa: A002
    if dtype is not None:
        input = input.to(dtype)  # noqa: A001
    a = input._a
    dim = one_dim(dim, a.ndim)
    with np.errstate(invalid="ignore", divide="ignore"):
        shifted = a - a.max(axis=dim, keepdims=True)
        e = np.exp(shifted)
        total = e.sum(axis=dim, keepdims=True)
        value = shifted - np.log(total)
    return record(wrap(value, input._bf), (input,), lambda g: (
        g - e / total * g.sum(axis=dim, keepdims=True),), "LogSoftmaxBackward0")


# ---- methods ------------------------------------------------------------------------------

for _name in """exp expm1 log log2 log10 log1p sqrt rsqrt square reciprocal sin cos tan sinh cosh atan tanh sigmoid
        floor ceil trunc erf round abs neg sign relu clamp clamp_min clamp_max isnan isinf isfinite nan_to_num
        logical_not logical_and logical_or add sub mul div pow maximum minimum lerp equal isclose allclose
        mm bmm dot mv outer sum mean var std prod norm logsumexp max min amax amin argmax argmin all any
        count_nonzero cumsum cumprod argsort sort topk nonzero unique bincount masked_fill masked_select gather
        scatter scatter_add index_select index_add flip roll tril triu diag trace softmax log_softmax""".split():
    setattr(Tensor, _name, globals()[_name])
Tensor.matmul = matmul
Tensor.tensor_split = tensor_split
Tensor.where = lambda self, condition, other: where(condition, self, other)
Tensor.clip, Tensor.absolute, Tensor.multiply, Tensor.divide, Tensor.subtract = clamp, abs, mul, div, sub
clip, absolute, multiply, divide, subtract = clamp, abs, mul, div, sub
greater, less = Tensor.gt, Tensor.lt

__all__ = ["Size", "GradMode", "split", "chunk", "tensor_split", "matmul"]
