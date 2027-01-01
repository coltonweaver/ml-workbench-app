"""The Tensor: a NumPy array that can remember how it was computed.

Operations follow PyTorch's names, shapes, dtypes and error messages for the
part of the API the course (and a curious learner) uses. Views share memory
as in PyTorch, because NumPy's do.
"""

from __future__ import annotations

import builtins
import math
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np

from . import _dtypes as dt
from . import _kernels
from ._engine import GradMode, Node, backward

ndarray = np.ndarray
_blank = object.__new__


class device:
    """There's one device in a browser tab: the CPU."""

    def __init__(self, type: Any = "cpu", index: int | None = None) -> None:  # noqa: A002
        name = type.type if isinstance(type, device) else str(type).split(":")[0]
        if name not in ("cpu", "meta"):
            raise RuntimeError(f"no {name} device here: this torch runs on the CPU, inside your browser")
        self.type, self.index = name, index

    def __repr__(self) -> str:
        return f"device(type='{self.type}')"

    def __str__(self) -> str:
        return self.type

    def __eq__(self, other: object) -> bool:
        return (isinstance(other, device) and other.type == self.type) or other == self.type

    def __hash__(self) -> int:
        return hash(self.type)


CPU = device("cpu")


class Size(tuple):
    """What ``x.shape`` returns: a tuple that prints like PyTorch's."""

    def __repr__(self) -> str:
        return f"torch.Size([{', '.join(map(str, self))}])"

    __str__ = __repr__

    def numel(self) -> int:
        return math.prod(self)

    def __getitem__(self, key: Any) -> Any:
        out = tuple.__getitem__(self, key)
        return Size(out) if isinstance(key, slice) else out


# ---- helpers ------------------------------------------------------------------

def wrap(a: Any, bf: bool = False) -> Tensor:
    """A tensor around an array, without copying."""
    if type(a) is not ndarray:
        a = np.asarray(a)
    t = _blank(Tensor)
    if bf and a.dtype == dt.F32:
        t._a, t._bf = dt.round_bfloat16(a), True
    else:
        t._a = a
    return t


def edge(t: Any) -> Any:
    """Where t's gradient goes: its node, itself if it's a leaf that wants
    one, or None."""
    if isinstance(t, Tensor):
        return t._node or (t if t._req else None)
    return None


def record(out: Tensor, inputs: tuple[Any, ...], run: Callable[[ndarray], Sequence[Any]], name: str) -> Tensor:
    """Attach the backward step if any input needs a gradient."""
    if GradMode.enabled:
        edges = tuple(edge(t) for t in inputs)
        if any(e is not None for e in edges):
            out._node = Node(edges, run, name)
    return out


def needs(t: Any) -> bool:
    return GradMode.enabled and isinstance(t, Tensor) and (t._node is not None or t._req)


def fit(g: ndarray, like: ndarray) -> ndarray:
    """Undo broadcasting: sum ``g`` down to ``like``'s shape and dtype."""
    shape = like.shape
    if g.shape != shape:
        lead = g.ndim - len(shape)
        axes = tuple(range(lead)) + tuple(
            i + lead for i, n in enumerate(shape) if n == 1 and g.shape[i + lead] != 1)
        g = g.sum(axis=axes, keepdims=True).reshape(shape) if axes else g.reshape(shape)
    return g if g.dtype == like.dtype else g.astype(like.dtype)


def array_of(x: Any) -> ndarray:
    """The array behind a tensor, or an array made from anything else."""
    return x._a if isinstance(x, Tensor) else np.asarray(x)


def index_array(x: Any) -> ndarray:
    a = array_of(x)
    if a.dtype.kind not in "iu":
        raise IndexError(f"tensors used as indices must be long, int, byte or bool tensors, got {dt.of(a.dtype)}")
    return a


def _scalar(y: Any) -> Any:
    """NumPy scalars count as plain numbers, as in PyTorch."""
    if type(y) in (int, float, bool):
        return y
    if isinstance(y, np.generic):
        return y.item()
    return y


def operands(x: Tensor, y: Any) -> tuple[ndarray, Any, bool]:
    """Arrays for ``x op y`` after PyTorch's type promotion, and whether the
    result is a bfloat16."""
    a = x._a
    if isinstance(y, Tensor):
        b = y._a
        if a.dtype == b.dtype and x._bf is y._bf:
            return a, b, x._bf
        return _mixed(x, y)
    if isinstance(y, ndarray):
        return operands(x, wrap(y))
    y = _scalar(y)
    if type(y) is float:
        if a.dtype.kind != "f":
            a = a.astype(dt.F32)
    elif type(y) is bool:
        y = np.bool_(y) if a.dtype.kind == "b" else int(y)
    elif type(y) is int:
        if a.dtype.kind == "b":
            a = a.astype(dt.I64)
    else:
        raise TypeError(f"unsupported operand type(s): 'Tensor' and '{type(y).__name__}'")
    return a, y, x._bf


def _mixed(x: Tensor, y: Tensor) -> tuple[ndarray, ndarray, bool]:
    a, b = x._a, y._a
    if x._bf or y._bf:
        kind = dt.promoted_with_bfloat16(x.dtype, a.ndim, y.dtype, b.ndim)
        return a.astype(kind.np, copy=False), b.astype(kind.np, copy=False), kind is dt.bfloat16
    common = dt.promoted(a, b)
    return a if a.dtype == common else a.astype(common), b if b.dtype == common else b.astype(common), False


def same_size(a: ndarray, b: Any) -> None:
    """PyTorch's message for shapes that don't broadcast."""
    if not isinstance(b, ndarray):
        return
    for back in range(1, builtins.min(a.ndim, b.ndim) + 1):
        m, n = a.shape[-back], b.shape[-back]
        if m != n and m != 1 and n != 1:
            raise RuntimeError(f"The size of tensor a ({m}) must match the size of tensor b ({n}) at "
                               f"non-singleton dimension {builtins.max(a.ndim, b.ndim) - back}")


def dims_of(dim: Any, ndim: int) -> tuple[int, ...]:
    dims = tuple(dim) if isinstance(dim, (tuple, list)) else (dim,)
    return tuple(one_dim(d, ndim) for d in dims)


def one_dim(dim: Any, ndim: int) -> int:
    dim = int(dim)
    bound = ndim or 1
    if not -bound <= dim < bound:
        raise IndexError(f"Dimension out of range (expected to be in range of [{-bound}, {bound - 1}], but got {dim})")
    return dim % bound


def shape_args(shape: tuple[Any, ...]) -> tuple[int, ...]:
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    return tuple(int(n) for n in shape)


def floating(a: ndarray) -> ndarray:
    """Integer inputs of a floating-point operation become float32."""
    return a if a.dtype.kind == "f" else a.astype(dt.F32)


# ---- the class ------------------------------------------------------------------

class Tensor:
    # Defaults live on the class, so making a tensor sets one attribute.
    _node: Node | None = None
    _req = False
    _bf = False
    _view: tuple[Tensor, Callable[[ndarray], ndarray]] | None = None
    grad: Tensor | None = None
    _a: ndarray
    __array_priority__ = 1000  # so ``array * tensor`` asks the tensor

    def __new__(cls, data: Any = (), *more: Any):
        self = object.__new__(cls)
        if more or type(data) is int:
            self._a = np.zeros((data, *more), dt.F32)
        else:
            self._a = np.array(array_of(data), dtype=dt.F32)
        return self

    # -- description

    @property
    def shape(self) -> Size:
        return Size(self._a.shape)

    def size(self, dim: int | None = None) -> Any:
        return Size(self._a.shape) if dim is None else self._a.shape[dim]

    @property
    def ndim(self) -> int:
        return self._a.ndim

    def dim(self) -> int:
        return self._a.ndim

    def numel(self) -> int:
        return self._a.size

    nelement = numel

    @property
    def dtype(self) -> dt.dtype:
        return dt.bfloat16 if self._bf else dt.of(self._a.dtype)

    @property
    def device(self) -> device:
        return CPU

    @property
    def is_leaf(self) -> bool:
        return self._node is None

    @property
    def requires_grad(self) -> bool:
        return self._node is not None or self._req

    @requires_grad.setter
    def requires_grad(self, value: bool) -> None:
        self.requires_grad_(value)

    def requires_grad_(self, requires_grad: bool = True) -> Tensor:
        if requires_grad and self._a.dtype.kind != "f":
            raise RuntimeError("only Tensors of floating point and complex dtype can require gradients")
        if not requires_grad and self._node is not None:
            raise RuntimeError("you can only change requires_grad flags of leaf variables.")
        self._req = bool(requires_grad) and self._node is None
        return self

    @property
    def grad_fn(self) -> Node | None:
        return self._node

    @property
    def data(self) -> Tensor:
        return self.detach()

    @data.setter
    def data(self, value: Tensor) -> None:
        self._a, self._bf = value._a, value._bf

    @property
    def itemsize(self) -> int:
        return self.dtype.itemsize

    def element_size(self) -> int:
        return self.dtype.itemsize

    @property
    def nbytes(self) -> int:
        return self._a.size * self.dtype.itemsize

    def is_floating_point(self) -> bool:
        return self._a.dtype.kind == "f"

    def stride(self, dim: int | None = None) -> Any:
        steps = tuple(s // self._a.itemsize for s in self._a.strides)
        return steps if dim is None else steps[dim]

    def is_contiguous(self) -> bool:
        return self._a.flags.c_contiguous

    def contiguous(self) -> Tensor:
        return self if self._a.flags.c_contiguous else self.clone()

    def __repr__(self) -> str:
        from ._printing import tensor_repr
        return tensor_repr(self)

    __str__ = __repr__

    def __format__(self, spec: str) -> str:
        if self._a.ndim == 0:
            return format(self.item(), spec)
        if spec:
            raise TypeError("unsupported format string passed to Tensor.__format__")
        return repr(self)

    # -- autograd

    def backward(self, gradient: Any = None, retain_graph: bool = False, create_graph: bool = False) -> None:
        if create_graph:
            raise NotImplementedError("this torch can't differentiate through a backward pass (create_graph=True)")
        start = edge(self)
        if start is None:
            raise RuntimeError("element 0 of tensors does not require grad and does not have a grad_fn")
        backward([(start, _seed(self, gradient))], retain_graph)

    def _accumulate(self, g: ndarray) -> None:
        """A gradient arriving at this leaf."""
        if g.shape != self._a.shape or g.dtype != self._a.dtype:
            g = fit(g, self._a)
        if self._hooks:
            for hook in self._hooks:
                changed = hook(wrap(g))
                g = g if changed is None else changed._a
        if self.grad is None:
            # Copied: the same array may be on its way to another tensor.
            self.grad = wrap(g.copy(), self._bf)
        else:
            self.grad = wrap(self.grad._a + g, self._bf)

    def _set_grad(self, g: ndarray) -> None:
        self.grad = wrap(g.copy()) if self.grad is None else wrap(self.grad._a + g)

    _hooks: list[Callable[[Any], Any]] | None = None

    def register_hook(self, hook: Callable[[Tensor], Tensor | None]) -> RemovableHandle:
        if self._node is not None:
            def on_node(g: ndarray) -> ndarray:
                changed = hook(wrap(g))
                return g if changed is None else changed._a
            hooks = self._node.hooks = self._node.hooks or []
            hooks.append(on_node)
            return RemovableHandle(lambda: hooks.remove(on_node))
        if not self._req:
            raise RuntimeError("cannot register a hook on a tensor that doesn't require gradient")
        own = self._hooks = self._hooks or []
        own.append(hook)
        return RemovableHandle(lambda: own.remove(hook))

    def retain_grad(self) -> None:
        if self._node is not None:
            self._node.tensor = self
        elif not self._req:
            raise RuntimeError("can't retain_grad on Tensor that has requires_grad=False")

    @property
    def retains_grad(self) -> bool:
        return self._node is not None and self._node.tensor is self

    def detach(self) -> Tensor:
        t = _blank(Tensor)
        t._a = self._a
        if self._bf:
            t._bf = True
        return t

    def detach_(self) -> Tensor:
        self._node, self._req, self._view = None, False, None
        return self

    def clone(self, memory_format: Any = None) -> Tensor:
        return record(wrap(self._a.copy(), self._bf), (self,), lambda g: (g,), "CloneBackward0")

    # -- conversion

    def numpy(self, force: bool = False) -> ndarray:
        if self.requires_grad and not force:
            raise RuntimeError("Can't call numpy() on Tensor that requires grad. Use tensor.detach().numpy() instead.")
        if self._bf:
            raise TypeError("Got unsupported ScalarType BFloat16")
        return self._a

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> ndarray:
        a = self.numpy()
        if dtype is not None and a.dtype != dtype:
            return a.astype(dtype)
        return a.copy() if copy else a

    def tolist(self) -> Any:
        return self._a.tolist()

    def item(self) -> Any:
        if self._a.size != 1:
            raise RuntimeError(f"a Tensor with {self._a.size} elements cannot be converted to Scalar")
        return self._a.item()

    def __float__(self) -> float:
        return float(self.item())

    def __int__(self) -> int:
        return int(self.item())

    def __index__(self) -> int:
        if self._a.size != 1 or self._a.dtype.kind not in "iub":
            raise TypeError("only integer tensors of a single element can be converted to an index")
        return int(self._a.item())

    def __bool__(self) -> bool:
        if self._a.size == 0:
            raise RuntimeError("Boolean value of Tensor with no values is ambiguous")
        if self._a.size != 1:
            raise RuntimeError("Boolean value of Tensor with more than one value is ambiguous")
        return bool(self._a.item())

    def __len__(self) -> int:
        if self._a.ndim == 0:
            raise TypeError("len() of a 0-d tensor")
        return self._a.shape[0]

    def __iter__(self) -> Iterator[Tensor]:
        if self._a.ndim == 0:
            raise TypeError("iteration over a 0-d tensor")
        return iter([self[i] for i in range(self._a.shape[0])])

    def __contains__(self, value: Any) -> bool:
        return bool(np.any(self._a == array_of(value)))

    __hash__ = object.__hash__

    def __deepcopy__(self, memo: dict[int, Any]) -> Tensor:
        if self._node is not None:
            raise RuntimeError("Only Tensors created explicitly by the user (graph leaves) support the deepcopy "
                               "protocol at the moment.")
        t = _blank(type(self))
        t._a = self._a.copy()
        t._bf, t._req = self._bf, self._req
        if self.grad is not None:
            t.grad = self.grad.__deepcopy__(memo)
        memo[id(self)] = t
        return t

    def __reduce_ex__(self, protocol: int):
        return _rebuild, (type(self), self._a, self._bf, self._req)

    def to(self, *args: Any, dtype: Any = None, device: Any = None, non_blocking: bool = False,  # noqa: A002
           copy: bool = False) -> Tensor:
        for arg in args:
            if isinstance(arg, dt.dtype):
                dtype = arg
            elif isinstance(arg, Tensor):
                dtype = arg.dtype
            elif isinstance(arg, (str, globals()["device"])):
                device = arg
        if device is not None:
            globals()["device"](device)  # raises for anything but the CPU
        if dtype is None or dtype is self.dtype:
            return self.clone() if copy else self
        if dtype is dt.bfloat16:
            out = wrap(self._a.astype(dt.F32), True)
        else:
            out = wrap(_cast(self._a, dtype.np))
        if dtype.category == 2:
            like = self._a.dtype
            record(out, (self,), lambda g: (g.astype(like),), "ToCopyBackward0")
        return out

    def type(self, dtype: Any = None) -> Any:
        return f"torch.{self.dtype.name}" if dtype is None else self.to(dtype)

    def type_as(self, other: Tensor) -> Tensor:
        return self.to(other.dtype)

    def float(self) -> Tensor:
        return self.to(dt.float32)

    def double(self) -> Tensor:
        return self.to(dt.float64)

    def half(self) -> Tensor:
        return self.to(dt.float16)

    def bfloat16(self) -> Tensor:
        return self.to(dt.bfloat16)

    def long(self) -> Tensor:
        return self.to(dt.int64)

    def int(self) -> Tensor:
        return self.to(dt.int32)

    def bool(self) -> Tensor:
        return self.to(dt.bool_)

    def cpu(self) -> Tensor:
        return self

    # -- arithmetic

    def __add__(self, other: Any) -> Tensor:
        try:
            a, b, bf = operands(self, other)
        except TypeError:
            return NotImplemented
        same_size(a, b)
        like = self._a
        return record(wrap(a + b, bf), (self, other), lambda g: (fit(g, like), _back(g, other)), "AddBackward0")

    __radd__ = __add__

    def __sub__(self, other: Any) -> Tensor:
        try:
            a, b, bf = operands(self, other)
        except TypeError:
            return NotImplemented
        if a.dtype.kind == "b":
            raise RuntimeError("Subtraction, the `-` operator, with a bool tensor is not supported. If you are "
                               "trying to invert a mask, use the `~` or `logical_not()` operator instead.")
        same_size(a, b)
        like = self._a
        return record(wrap(a - b, bf), (self, other), lambda g: (fit(g, like), _back(-g, other)), "SubBackward0")

    def __rsub__(self, other: Any) -> Tensor:
        a, b, bf = operands(self, other)
        same_size(a, b)
        like = self._a
        return record(wrap(b - a, bf), (self, other), lambda g: (fit(-g, like), _back(g, other)), "RsubBackward1")

    def __mul__(self, other: Any) -> Tensor:
        try:
            a, b, bf = operands(self, other)
        except TypeError:
            return NotImplemented
        same_size(a, b)
        out = wrap(a * b, bf)
        need_a, need_b = needs(self), needs(other)
        if not (need_a or need_b):
            return out
        like = self._a
        return record(out, (self, other), lambda g: (fit(g * b, like) if need_a else None,
                                                     _back(g * a, other) if need_b else None), "MulBackward0")

    __rmul__ = __mul__

    def __truediv__(self, other: Any) -> Tensor:
        try:
            a, b, bf = operands(self, other)
        except TypeError:
            return NotImplemented
        same_size(a, b)
        a, b = floating(a), floating(b) if isinstance(b, ndarray) else b
        with np.errstate(divide="ignore", invalid="ignore"):
            out = wrap(np.true_divide(a, b), bf)
        need_a, need_b = needs(self), needs(other)
        if not (need_a or need_b):
            return out
        like = self._a

        def run(g: ndarray):
            with np.errstate(divide="ignore", invalid="ignore"):
                return (fit(np.true_divide(g, b), like) if need_a else None,
                        _back(-g * a / (b * b), other) if need_b else None)
        return record(out, (self, other), run, "DivBackward0")

    def __rtruediv__(self, other: Any) -> Tensor:
        a, b, bf = operands(self, other)
        same_size(a, b)
        a = floating(a)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = wrap(b / a, bf)
        like = self._a

        def run(g: ndarray):
            with np.errstate(divide="ignore", invalid="ignore"):
                return fit(-g * b / (a * a), like), _back(g / a, other)
        return record(out, (self, other), run, "DivBackward0")

    def __floordiv__(self, other: Any) -> Tensor:
        a, b, bf = operands(self, other)
        with np.errstate(divide="ignore", invalid="ignore"):
            return wrap(np.floor_divide(a, b), bf)

    def __rfloordiv__(self, other: Any) -> Tensor:
        a, b, bf = operands(self, other)
        return wrap(np.floor_divide(b, a), bf)

    def __mod__(self, other: Any) -> Tensor:
        a, b, bf = operands(self, other)
        like = self._a
        return record(wrap(np.mod(a, b), bf), (self,), lambda g: (fit(g, like),), "RemainderBackward0")

    def __pow__(self, power: Any) -> Tensor:
        a, p, bf = operands(self, power)
        like = self._a
        if not isinstance(power, (Tensor, ndarray)):
            if a.dtype.kind in "iu" and p < 0:
                raise RuntimeError("Integers to negative integer powers are not allowed.")
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                out = wrap(_power(a, p), bf)

            def run(g: ndarray):
                if p == 0:
                    return (np.zeros_like(like),)
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    return (g * p * _power(a, p - 1),)
            return record(out, (self,), run, "PowBackward0")
        same_size(a, p)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            value = np.power(a, p)

        def run2(g: ndarray):
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                log = np.where(a > 0, np.log(np.where(a > 0, a, 1)), 0)
                return fit(g * p * np.power(a, p - 1), like), _back(g * value * log, power)
        return record(wrap(value, bf), (self, power), run2, "PowBackward1")

    def __rpow__(self, base: Any) -> Tensor:
        a, b, bf = operands(self, base)
        value = np.power(b, floating(a) if isinstance(b, builtins.float) else a)
        return record(wrap(value, bf), (self,), lambda g: (g * value * math.log(b),), "PowBackward1")

    def __neg__(self) -> Tensor:
        if self._a.dtype.kind == "b":
            raise RuntimeError("Negation, the `-` operator, on a bool tensor is not supported. If you are trying "
                               "to invert a mask, use the `~` or `logical_not()` operator instead.")
        return record(wrap(-self._a, self._bf), (self,), lambda g: (-g,), "NegBackward0")

    def __pos__(self) -> Tensor:
        return self

    def __abs__(self) -> Tensor:
        a = self._a
        return record(wrap(np.abs(a), self._bf), (self,), lambda g: (g * np.sign(a),), "AbsBackward0")

    def __matmul__(self, other: Any) -> Tensor:
        if not isinstance(other, Tensor):
            if isinstance(other, ndarray):
                other = wrap(other)
            else:
                return NotImplemented
        return matmul(self, other)

    def __rmatmul__(self, other: Any) -> Tensor:
        return matmul(wrap(np.asarray(other)), self)

    # -- comparisons and logic

    def __eq__(self, other: Any) -> Any:  # type: ignore[override]
        return _compare(np.equal, self, other)

    def __ne__(self, other: Any) -> Any:  # type: ignore[override]
        return _compare(np.not_equal, self, other)

    def __lt__(self, other: Any) -> Tensor:
        return _compare(np.less, self, other)

    def __le__(self, other: Any) -> Tensor:
        return _compare(np.less_equal, self, other)

    def __gt__(self, other: Any) -> Tensor:
        return _compare(np.greater, self, other)

    def __ge__(self, other: Any) -> Tensor:
        return _compare(np.greater_equal, self, other)

    eq, ne, lt, le, gt, ge = __eq__, __ne__, __lt__, __le__, __gt__, __ge__

    def __invert__(self) -> Tensor:
        if self._a.dtype.kind == "f":
            raise TypeError("ones-complement (~) is only supported for integer and boolean tensors")
        return wrap(~self._a)

    def __and__(self, other: Any) -> Tensor:
        return _bitwise(np.bitwise_and, self, other)

    def __or__(self, other: Any) -> Tensor:
        return _bitwise(np.bitwise_or, self, other)

    def __xor__(self, other: Any) -> Tensor:
        return _bitwise(np.bitwise_xor, self, other)

    def __lshift__(self, other: Any) -> Tensor:
        return _bitwise(np.left_shift, self, other)

    def __rshift__(self, other: Any) -> Tensor:
        return _bitwise(np.right_shift, self, other)

    __rand__, __ror__, __rxor__ = __and__, __or__, __xor__

    # -- indexing

    def __getitem__(self, key: Any) -> Tensor:
        a = self._a
        key, basic = _index(key)
        try:
            picked = a[key]
        except IndexError as exc:
            raise IndexError(_index_message(a, key, exc)) from None
        out = wrap(picked, False)
        if self._bf:
            out._bf = True
        if basic:
            out._view = (self, lambda whole: whole[key])

        def run(g: ndarray):
            z = np.zeros_like(a)
            if basic:
                z[key] = g
            elif isinstance(key, tuple) and len(key) == 2 and key[1] is Ellipsis and isinstance(key[0], ndarray) \
                    and key[0].dtype.kind in "iu":
                _kernels.add_rows(z, key[0], g)
            else:
                np.add.at(z, key, g)
            return (z,)
        return record(out, (self,), run, "SelectBackward0" if basic else "IndexBackward0")

    def __setitem__(self, key: Any, value: Any) -> None:
        key, _ = _index(key)
        a = self._a
        if not (GradMode.enabled and (needs(self) or needs(value))):
            v = array_of(value)
            if self._bf:
                v = dt.round_bfloat16(v)
            try:
                a[key] = v
            except IndexError as exc:
                raise IndexError(_index_message(a, key, exc)) from None
            except ValueError as exc:
                raise RuntimeError(f"shape mismatch: value tensor of shape {list(v.shape)} cannot be broadcast to "
                                   f"indexing result of shape {list(a[key].shape)}") from exc
            return
        new = a.copy()
        new[key] = array_of(value)

        def run(g: ndarray):
            rest = g.copy()
            rest[key] = 0
            return rest, (fit(np.asarray(g[key]), value._a) if isinstance(value, Tensor) else None)
        self._become(record(wrap(new, self._bf), (self, value), run, "CopySlices"))

    def _become(self, new: Tensor) -> None:
        """Take on the result of an in-place operation that autograd recorded.

        The old array is left alone, since earlier steps of the graph may
        need it. If this tensor is a view, its base changes too.
        """
        if self._req:
            raise RuntimeError("a leaf Variable that requires grad is being used in an in-place operation.")
        view = self._view
        if view is None:
            self._a, self._node = new._a, new._node
            return
        base, pick = view
        whole = base._a.copy()
        pick(whole)[...] = new._a

        def run(g: ndarray):
            rest = g.copy()
            part = pick(rest).copy()
            pick(rest)[...] = 0
            return rest, part
        base._become(record(wrap(whole, base._bf), (base, new), run, "CopySlices"))
        self._a = pick(base._a)
        self._node = Node((base._node,), lambda g: (_scatter_back(base._a, pick, g),), "ViewBackward0")

    # -- in place

    def _in_place(self, fn: Callable[..., ndarray], other: Any, result: Callable[[], Tensor]) -> Tensor:
        if needs(self) or needs(other):
            self._become(result())
            return self
        a = self._a
        b = other._a if isinstance(other, Tensor) else other if isinstance(other, ndarray) else _scalar(other)
        kind = b.dtype.kind if isinstance(b, ndarray) else "f" if type(b) is float else "i"
        if a.dtype.kind != "f" and (kind == "f" or fn is np.true_divide):
            raise RuntimeError(f"result type Float can't be cast to the desired output type {_scalar_name(self)}")
        same_size(a, b)
        if isinstance(b, ndarray):
            if np.broadcast_shapes(a.shape, b.shape) != a.shape:
                raise RuntimeError(f"output with shape {list(a.shape)} doesn't match the broadcast shape "
                                   f"{list(np.broadcast_shapes(a.shape, b.shape))}")
            if b.dtype != a.dtype:
                b = b.astype(a.dtype)
        with np.errstate(divide="ignore", invalid="ignore"):
            fn(a, b, out=a)
        if self._bf:
            a[...] = dt.round_bfloat16(a)
        return self

    def __iadd__(self, other: Any) -> Tensor:
        return self._in_place(np.add, other, lambda: self + other)

    def __isub__(self, other: Any) -> Tensor:
        return self._in_place(np.subtract, other, lambda: self - other)

    def __imul__(self, other: Any) -> Tensor:
        return self._in_place(np.multiply, other, lambda: self * other)

    def __itruediv__(self, other: Any) -> Tensor:
        return self._in_place(np.true_divide, other, lambda: self / other)

    def add_(self, other: Any, *, alpha: float = 1) -> Tensor:
        return self.__iadd__(other if alpha == 1 else other * alpha)

    def sub_(self, other: Any, *, alpha: float = 1) -> Tensor:
        return self.__isub__(other if alpha == 1 else other * alpha)

    mul_, div_ = __imul__, __itruediv__

    def addcmul_(self, t1: Tensor, t2: Tensor, *, value: float = 1) -> Tensor:
        return self.add_(t1 * t2, alpha=value)

    def addcdiv_(self, t1: Tensor, t2: Tensor, *, value: float = 1) -> Tensor:
        return self.add_(t1 / t2, alpha=value)

    def lerp_(self, end: Tensor, weight: float) -> Tensor:
        return self.add_((end - self) * weight)

    def _assign(self, make: Callable[[], Any]) -> Tensor:
        """Overwrite the values; the new ones don't depend on the old."""
        if GradMode.enabled and self._req:
            raise RuntimeError("a leaf Variable that requires grad is being used in an in-place operation.")
        self._a[...] = make()
        if self._bf:
            self._a[...] = dt.round_bfloat16(self._a)
        return self

    def copy_(self, src: Any, non_blocking: bool = False) -> Tensor:
        if needs(src) or (GradMode.enabled and self._node is not None):
            like = self._a
            source = src if isinstance(src, Tensor) else wrap(np.asarray(src))
            value = np.broadcast_to(source._a, like.shape).astype(like.dtype)
            self._become(record(wrap(value, self._bf), (source,), lambda g: (fit(g, source._a),), "CopyBackwards"))
            return self
        value = array_of(src)
        try:
            np.broadcast_to(value, self._a.shape)
        except ValueError:
            same_size(self._a, value)
            raise RuntimeError(f"The expanded size of the tensor {list(self._a.shape)} must match the existing "
                               f"size {list(value.shape)}") from None
        return self._assign(lambda: value)

    def fill_(self, value: Any) -> Tensor:
        return self._assign(lambda: array_of(value))

    def zero_(self) -> Tensor:
        return self._assign(lambda: 0)

    def fill_diagonal_(self, value: float) -> Tensor:
        def make() -> ndarray:
            a = self._a.copy()
            np.fill_diagonal(a, value)
            return a
        return self._assign(make)

    def uniform_(self, a: float = 0.0, b: float = 1.0, *, generator: Any = None) -> Tensor:
        from ._random import default_generator
        rng = generator or default_generator
        return self._assign(lambda: rng.uniform(self._a.shape, self._a.dtype, a, b))

    def normal_(self, mean: float = 0.0, std: float = 1.0, *, generator: Any = None) -> Tensor:
        from ._random import default_generator
        rng = generator or default_generator
        return self._assign(lambda: rng.normal(self._a.shape, self._a.dtype) * std + mean)

    def exponential_(self, lambd: float = 1.0, *, generator: Any = None) -> Tensor:
        from ._random import default_generator
        rng = generator or default_generator
        return self._assign(lambda: rng.exponential(self._a.shape, lambd))

    def bernoulli_(self, p: float = 0.5, *, generator: Any = None) -> Tensor:
        from ._random import default_generator
        rng = generator or default_generator
        return self._assign(lambda: rng.uniform(self._a.shape, dt.F64) < p)

    def clamp_(self, min: Any = None, max: Any = None) -> Tensor:  # noqa: A002
        if needs(self):
            self._become(self.clamp(min, max))
            return self
        return self._assign(lambda: self.clamp(min, max)._a)

    def masked_fill_(self, mask: Tensor, value: Any) -> Tensor:
        if needs(self) or needs(value):
            self._become(self.masked_fill(mask, value))
            return self
        return self._assign(lambda: self.masked_fill(mask, value)._a)

    def scatter_(self, dim: int, index: Tensor, src: Any = None, *, value: Any = None) -> Tensor:
        src = value if src is None else src
        if needs(self) or needs(src):
            self._become(self.scatter(dim, index, src))
            return self
        return self._assign(lambda: self.scatter(dim, index, src)._a)

    def index_add_(self, dim: int, index: Tensor, source: Tensor, *, alpha: float = 1) -> Tensor:
        self._become(self.index_add(dim, index, source, alpha=alpha))
        return self

    def tril_(self, diagonal: int = 0) -> Tensor:
        return self._assign(lambda: np.tril(self._a, diagonal))

    def triu_(self, diagonal: int = 0) -> Tensor:
        return self._assign(lambda: np.triu(self._a, diagonal))

    # -- shape

    def _shaped(self, a: ndarray, pick: Callable[[ndarray], ndarray], back: Callable[[ndarray], ndarray],
                name: str) -> Tensor:
        """A view (or, if NumPy had to copy, just a reshaped result)."""
        t = _blank(Tensor)
        t._a = a
        if self._bf:
            t._bf = True
        t._view = (self, pick)
        if GradMode.enabled:
            to = self._node or (self if self._req else None)
            if to is not None:
                t._node = Node((to,), lambda g: (back(g),), name)
        return t

    def view(self, *shape: Any) -> Tensor:
        if len(shape) == 1 and isinstance(shape[0], dt.dtype):
            return wrap(self._a.view(shape[0].np))
        new, old = _infer(shape_args(shape), self._a), self._a.shape
        try:
            a = np.reshape(self._a, new, copy=False)
        except ValueError:
            raise RuntimeError("view size is not compatible with input tensor's size and stride (at least one "
                               "dimension spans across two contiguous subspaces). Use .reshape(...) instead.") from None
        return self._shaped(a, lambda whole: whole.reshape(new), lambda g: g.reshape(old), "ViewBackward0")

    def reshape(self, *shape: Any) -> Tensor:
        new, old = _infer(shape_args(shape), self._a), self._a.shape
        a = self._a.reshape(new)
        out = self._shaped(a, lambda whole: whole.reshape(new), lambda g: g.reshape(old), "ViewBackward0")
        if not self._a.flags.c_contiguous and not np.may_share_memory(a, self._a):
            out._view = None
        return out

    def view_as(self, other: Tensor) -> Tensor:
        return self.view(other._a.shape)

    def reshape_as(self, other: Tensor) -> Tensor:
        return self.reshape(other._a.shape)

    def flatten(self, start_dim: int = 0, end_dim: int = -1) -> Tensor:
        shape = self._a.shape
        if not shape:
            return self.reshape(1)
        start, end = one_dim(start_dim, len(shape)), one_dim(end_dim, len(shape))
        return self.reshape(shape[:start] + (math.prod(shape[start:end + 1]),) + shape[end + 1:])

    def unflatten(self, dim: int, sizes: Sequence[int]) -> Tensor:
        dim = one_dim(dim, self._a.ndim)
        inner = _infer(tuple(sizes), np.empty(self._a.shape[dim]))
        return self.reshape(self._a.shape[:dim] + inner + self._a.shape[dim + 1:])

    def ravel(self) -> Tensor:
        return self.reshape(-1)

    def squeeze(self, dim: Any = None) -> Tensor:
        shape = self._a.shape
        drop = range(len(shape)) if dim is None else dims_of(dim, len(shape))
        return self.reshape(tuple(n for i, n in enumerate(shape) if not (i in drop and n == 1)))

    def unsqueeze(self, dim: int) -> Tensor:
        dim = one_dim(dim, self._a.ndim + 1)
        return self.reshape(self._a.shape[:dim] + (1,) + self._a.shape[dim:])

    def transpose(self, dim0: int, dim1: int) -> Tensor:
        n = self._a.ndim
        i, j = one_dim(dim0, n), one_dim(dim1, n)
        if n == 0:
            return self
        return self._shaped(self._a.swapaxes(i, j), lambda whole: whole.swapaxes(i, j),
                            lambda g: g.swapaxes(i, j), "TransposeBackward0")

    swapaxes = swapdims = transpose

    def permute(self, *dims: Any) -> Tensor:
        order = tuple(one_dim(d, self._a.ndim) for d in shape_args(dims))
        if sorted(order) != list(range(self._a.ndim)):
            raise RuntimeError(f"permute(sparse_coo): number of dimensions in the tensor input does not match the "
                               f"length of the desired ordering of dimensions i.e. input.dim() = {self._a.ndim} is "
                               f"not equal to len(dims) = {len(order)}")
        inverse = tuple(int(i) for i in np.argsort(order))
        return self._shaped(self._a.transpose(order), lambda whole: whole.transpose(order),
                            lambda g: g.transpose(inverse), "PermuteBackward0")

    def movedim(self, source: Any, destination: Any) -> Tensor:
        a = np.moveaxis(self._a, source, destination)
        return self._shaped(a, lambda whole: np.moveaxis(whole, source, destination),
                            lambda g: np.moveaxis(g, destination, source), "PermuteBackward0")

    def t(self) -> Tensor:
        if self._a.ndim > 2:
            raise RuntimeError(f"t() expects a tensor with <= 2 dimensions, but self is {self._a.ndim}D")
        return self if self._a.ndim < 2 else self.transpose(0, 1)

    @property
    def T(self) -> Tensor:  # noqa: N802
        return self.permute(*reversed(range(self._a.ndim)))

    @property
    def mT(self) -> Tensor:  # noqa: N802
        return self.transpose(-2, -1)

    def expand(self, *sizes: Any) -> Tensor:
        want = shape_args(sizes)
        lead = len(want) - self._a.ndim
        want = tuple(self._a.shape[i - lead] if n == -1 else n for i, n in enumerate(want))
        try:
            a = np.broadcast_to(self._a, want)
        except ValueError:
            raise RuntimeError(f"The expanded size of the tensor must match the existing size. Target sizes: "
                               f"{list(want)}.  Tensor sizes: {list(self._a.shape)}") from None
        like = self._a
        return self._shaped(a, lambda whole: np.broadcast_to(whole, want), lambda g: fit(g, like), "ExpandBackward0")

    def expand_as(self, other: Tensor) -> Tensor:
        return self.expand(other._a.shape)

    def repeat(self, *sizes: Any) -> Tensor:
        reps = shape_args(sizes)
        lead = len(reps) - self._a.ndim
        old = (1,) * lead + self._a.shape

        def back(g: ndarray):
            split = g.reshape(tuple(v for r, n in zip(reps, old) for v in (r, n)))
            return (split.sum(axis=tuple(range(0, 2 * len(reps), 2))).reshape(self._a.shape),)
        return record(wrap(np.tile(self._a, reps), self._bf), (self,), back, "RepeatBackward0")

    def repeat_interleave(self, repeats: Any, dim: int | None = None) -> Tensor:
        a = self._a.reshape(-1) if dim is None else self._a
        axis = 0 if dim is None else one_dim(dim, a.ndim)
        index = np.repeat(np.arange(a.shape[axis]), array_of(repeats))
        flat = self.reshape(-1) if dim is None else self
        return flat.index_select(axis, wrap(index))

    def diagonal(self, offset: int = 0, dim1: int = 0, dim2: int = 1) -> Tensor:
        a = self._a

        def pick(whole: ndarray) -> ndarray:
            d = whole.diagonal(offset, dim1, dim2)
            d.flags.writeable = whole.flags.writeable
            return d

        def back(g: ndarray) -> ndarray:
            z = np.zeros_like(a)
            pick(z)[...] = g
            return z
        return self._shaped(pick(a), pick, back, "DiagonalBackward0")

    def split(self, size: Any, dim: int = 0) -> tuple[Tensor, ...]:
        return split(self, size, dim)

    def chunk(self, chunks: int, dim: int = 0) -> tuple[Tensor, ...]:
        return chunk(self, chunks, dim)

    def unbind(self, dim: int = 0) -> tuple[Tensor, ...]:
        dim = one_dim(dim, self._a.ndim)
        lead = (slice(None),) * dim
        return tuple(self[(*lead, i)] for i in range(self._a.shape[dim]))

    def narrow(self, dim: int, start: int, length: int) -> Tensor:
        return self[(slice(None),) * one_dim(dim, self._a.ndim) + (slice(start, start + length),)]

    def select(self, dim: int, index: int) -> Tensor:
        return self[(slice(None),) * one_dim(dim, self._a.ndim) + (index,)]


# Everything else about tensors (reductions, element-wise math, selection)
# is a function of a tensor; _functions.py defines them and adds them here
# as methods.


class RemovableHandle:
    def __init__(self, remove: Callable[[], None]) -> None:
        self._remove: Callable[[], None] | None = remove

    def remove(self) -> None:
        if self._remove is not None:
            undo, self._remove = self._remove, None
            undo()

    def __enter__(self) -> RemovableHandle:
        return self

    def __exit__(self, *exc: object) -> None:
        self.remove()


# ---- pieces used by the class -----------------------------------------------------

def _rebuild(cls: type, a: ndarray, bf: bool, req: bool) -> Tensor:
    t = _blank(cls)
    t._a, t._bf, t._req = a, bf, req
    return t


def _seed(t: Tensor, gradient: Any) -> ndarray:
    if gradient is None:
        if t._a.size != 1:
            raise RuntimeError("grad can be implicitly created only for scalar outputs")
        return np.ones_like(t._a)
    g = array_of(gradient)
    if g.shape != t._a.shape:
        raise RuntimeError(f"Mismatch in shape: grad_output[0] has a shape of {Size(g.shape)} and output[0] has a "
                           f"shape of {Size(t._a.shape)}.")
    return g


def _back(g: ndarray, other: Any) -> ndarray | None:
    return fit(g, other._a) if isinstance(other, Tensor) else None


def _scatter_back(like: ndarray, pick: Callable[[ndarray], ndarray], g: ndarray) -> ndarray:
    z = np.zeros_like(like)
    pick(z)[...] = g
    return z


def _power(a: ndarray, p: Any) -> ndarray:
    if p == 1:
        return a.copy()
    if p == 2:
        return a * a
    if p == 3:
        return a * a * a
    if p == 0.5:
        return np.sqrt(a)
    if p == -1:
        return 1 / a
    if p == -0.5:
        return 1 / np.sqrt(a)
    return np.power(a, p)


def _cast(a: ndarray, to: np.dtype) -> ndarray:
    if a.dtype.kind == "f" and to.kind in "iu":
        with np.errstate(invalid="ignore"):
            return np.trunc(a).astype(np.int64, copy=False).astype(to)
    return a.astype(to)


def _compare(fn: Callable[..., ndarray], x: Tensor, y: Any) -> Any:
    if y is None or isinstance(y, (str, list, tuple, dict)):
        return NotImplemented
    b = y._a if isinstance(y, Tensor) else y if isinstance(y, ndarray) else _scalar(y)
    same_size(x._a, b)
    return wrap(fn(x._a, b))


def _bitwise(fn: Callable[..., ndarray], x: Tensor, y: Any) -> Tensor:
    b = y._a if isinstance(y, Tensor) else y
    if x._a.dtype.kind == "f" or (isinstance(b, ndarray) and b.dtype.kind == "f"):
        raise RuntimeError(f'"{fn.__name__}_cpu" not implemented for \'{_scalar_name(x)}\'')
    return wrap(fn(x._a, b))


def _infer(shape: tuple[int, ...], a: ndarray) -> tuple[int, ...]:
    """Fill in a -1, or explain why the shape doesn't fit."""
    if -1 in shape:
        known = -math.prod(shape)
        if shape.count(-1) > 1:
            raise RuntimeError("only one dimension can be inferred")
        if known and a.size % known == 0:
            return tuple(a.size // known if n == -1 else n for n in shape)
    elif math.prod(shape) == a.size:
        return shape
    raise RuntimeError(f"shape '{list(shape)}' is invalid for input of size {a.size}")


def _index(key: Any) -> tuple[Any, bool]:
    """A NumPy index from a PyTorch one, and whether it's basic (a view)."""
    if type(key) is int:
        return (key, Ellipsis), True
    parts = key if type(key) is tuple else (key,)
    basic, dots, out = True, False, []
    for p in parts:
        if isinstance(p, Tensor):
            if p._a.dtype.kind not in "iub":
                raise IndexError("tensors used as indices must be long, int, byte or bool tensors")
            if p._a.ndim == 0 and p._a.dtype.kind != "b":
                p = int(p._a)
            else:
                p, basic = p._a, False
        elif isinstance(p, (list, ndarray)):
            p, basic = np.asarray([array_of(v) for v in p] if isinstance(p, list) else p), False
            if p.size == 0:
                p = p.astype(np.int64)
        elif isinstance(p, slice):
            if any(isinstance(v, Tensor) for v in (p.start, p.stop, p.step)):
                p = slice(*(int(v) if isinstance(v, Tensor) else v for v in (p.start, p.stop, p.step)))
            if p.step is not None and p.step <= 0:
                raise ValueError("step must be greater than zero")
        elif isinstance(p, bool):
            basic = False
        elif isinstance(p, np.integer):
            p = int(p)
        elif p is Ellipsis:
            dots = True
        elif p is not None and not isinstance(p, int):
            raise TypeError(f"only integers, slices (`:`), ellipsis (`...`), None and long or byte Variables are "
                            f"valid indices (got {type(p).__name__})")
        out.append(p)
    # A trailing ... keeps a fully indexed element a 0-dimensional view.
    return tuple(out) if dots else (*out, Ellipsis), basic


def _index_message(a: ndarray, key: Any, exc: IndexError) -> str:
    parts = [k for k in key if k is not None and k is not Ellipsis]
    if len(parts) > a.ndim:
        return f"too many indices for tensor of dimension {a.ndim}"
    if Ellipsis not in key[:-1]:
        for dim, k in enumerate(parts):
            if isinstance(k, int) and not -a.shape[dim] <= k < a.shape[dim]:
                return f"index {k} is out of bounds for dimension {dim} with size {a.shape[dim]}"
    return str(exc)


# ---- matrix products -----------------------------------------------------------------

def matmul(x: Tensor, y: Tensor) -> Tensor:
    a, b = x._a, y._a
    if a.ndim == 0 or b.ndim == 0:
        raise RuntimeError(f"both arguments to matmul need to be at least 1D, but they are {a.ndim}D and {b.ndim}D")
    if a.dtype != b.dtype or x._bf is not y._bf:
        raise RuntimeError(f"expected m1 and m2 to have the same dtype, but got: {_cname(x)} != {_cname(y)}")
    inner_b = b.shape[-2] if b.ndim > 1 else b.shape[0]
    if a.shape[-1] != inner_b:
        raise RuntimeError(_matmul_message(a, b))
    bf = x._bf
    out = wrap(_kernels.matmul(a, b), bf)
    need_a, need_b = needs(x), needs(y)
    if not (need_a or need_b):
        return out

    def run(g: ndarray):
        # Vectors become one-row or one-column matrices for the formulas.
        a2 = a[None] if a.ndim == 1 else a
        b2 = b[:, None] if b.ndim == 1 else b
        g2 = g
        if a.ndim == 1:
            g2 = g2[..., None, :] if b.ndim > 1 else g2.reshape(1, 1)
        if b.ndim == 1 and a.ndim > 1:
            g2 = g2[..., None]
        ga = gb = None
        if need_a:
            ga = fit(_kernels.matmul(g2, b2.swapaxes(-1, -2)), a2).reshape(a.shape)
        if need_b:
            if b2.ndim == 2 and a2.ndim > 2:
                # One matrix applied to a batch: one product over all rows.
                gb = _kernels.matmul(a2.reshape(-1, a2.shape[-1]).T, g2.reshape(-1, g2.shape[-1]))
            else:
                gb = fit(_kernels.matmul(a2.swapaxes(-1, -2), g2), b2)
            gb = gb.reshape(b.shape)
        return ga, gb
    return record(out, (x, y), run, "MmBackward0" if a.ndim == b.ndim == 2 else "MatmulBackward0")


def _scalar_name(t: Tensor) -> str:
    return {"float32": "Float", "float64": "Double", "float16": "Half", "bfloat16": "BFloat16", "int64": "Long",
            "int32": "Int", "int8": "Char", "uint8": "Byte", "bool": "Bool"}.get(t.dtype.name, t.dtype.name)


def _cname(t: Tensor) -> str:
    return {"float32": "float", "float64": "double", "float16": "c10::Half", "bfloat16": "c10::BFloat16",
            "int64": "long", "int32": "int", "bool": "bool"}.get(t.dtype.name, t.dtype.name)


def _matmul_message(a: ndarray, b: ndarray) -> str:
    if a.ndim >= 2 and b.ndim >= 2:
        rows = math.prod(a.shape[:-1]) if b.ndim == 2 else a.shape[-2]
        if b.ndim == 2 or a.ndim == b.ndim == 2:
            return f"mat1 and mat2 shapes cannot be multiplied ({rows}x{a.shape[-1]} and {b.shape[-2]}x{b.shape[-1]})"
        return (f"Expected size for first two dimensions of batch2 tensor to be: [{b.shape[0]}, {a.shape[-1]}] but "
                f"got: [{b.shape[0]}, {b.shape[-2]}].")
    if a.ndim == b.ndim == 1:
        return f"inconsistent tensor size, expected tensor [{a.shape[0]}] and src [{b.shape[0]}] to have the same " \
               f"number of elements, but got {a.shape[0]} and {b.shape[0]} elements respectively"
    return f"size mismatch, got input {list(a.shape)}, other {list(b.shape)}"


# ---- cutting up and joining ------------------------------------------------------------

def split(x: Tensor, size: Any, dim: int = 0) -> tuple[Tensor, ...]:
    """Pieces of ``size`` along ``dim`` (or one piece per size in a list)."""
    dim = one_dim(dim, x._a.ndim)
    n = x._a.shape[dim]
    if isinstance(size, (list, tuple)):
        if builtins.sum(size) != n:
            raise RuntimeError(f"split_with_sizes expects split_sizes to sum exactly to {n} (input tensor's size at "
                               f"dimension {dim}), but got split_sizes={list(size)}")
        ends = np.cumsum(size).tolist()
        starts = [0, *ends[:-1]]
    else:
        starts = list(range(0, n, size)) or [0]
        ends = [builtins.min(s + size, n) for s in starts]
    lead = (slice(None),) * dim
    return tuple(x[(*lead, slice(s, e))] for s, e in zip(starts, ends))


def chunk(x: Tensor, chunks: int, dim: int = 0) -> tuple[Tensor, ...]:
    n = x._a.shape[one_dim(dim, x._a.ndim)]
    return split(x, builtins.max(1, -(-n // chunks)), dim)


def tensor_split(x: Tensor, sections: Any, dim: int = 0) -> tuple[Tensor, ...]:
    n = x._a.shape[one_dim(dim, x._a.ndim)]
    if isinstance(sections, int):
        sizes = [n // sections + (i < n % sections) for i in range(sections)]
    else:
        cuts = [0, *sections, n]
        sizes = [b - a for a, b in zip(cuts, cuts[1:])]
    return split(x, sizes, dim)
