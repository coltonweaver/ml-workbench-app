"""The dtypes, and PyTorch's rules for mixing them."""

from __future__ import annotations

import numpy as np


class dtype:
    __slots__ = ("name", "np", "category", "itemsize", "is_floating_point")

    def __init__(self, name: str, storage: type, category: int, itemsize: int) -> None:
        self.name, self.np, self.category, self.itemsize = name, np.dtype(storage), category, itemsize
        self.is_floating_point = category == 2

    def __repr__(self) -> str:
        return f"torch.{self.name}"

    def __reduce__(self):
        return (by_name, (self.name,))


# Categories, lowest first: bool, integer, floating point.
bool_ = dtype("bool", np.bool_, 0, 1)
uint8 = dtype("uint8", np.uint8, 1, 1)
int8 = dtype("int8", np.int8, 1, 1)
int16 = dtype("int16", np.int16, 1, 2)
int32 = dtype("int32", np.int32, 1, 4)
int64 = dtype("int64", np.int64, 1, 8)
float16 = dtype("float16", np.float16, 2, 2)
# NumPy has no bfloat16. It's kept as float32 rounded to 8 bits of mantissa
# after every operation, which gives the same values.
bfloat16 = dtype("bfloat16", np.float32, 2, 2)
float32 = dtype("float32", np.float32, 2, 4)
float64 = dtype("float64", np.float64, 2, 8)

ALL = {d.name: d for d in (bool_, uint8, int8, int16, int32, int64, float16, bfloat16, float32, float64)}
FROM_NUMPY = {d.np: d for d in ALL.values() if d is not bfloat16}

F32, F64, I64, BOOL = float32.np, float64.np, int64.np, bool_.np


def by_name(name: str) -> dtype:
    return ALL[name]


def of(array_dtype: np.dtype) -> dtype:
    try:
        return FROM_NUMPY[array_dtype]
    except KeyError:
        raise TypeError(f"can't convert np.ndarray of type {array_dtype}. The supported types are: float64, "
                        "float32, float16, int64, int32, int16, int8, uint8, and bool.") from None


def round_bfloat16(a: np.ndarray) -> np.ndarray:
    """float32 values rounded to the nearest bfloat16, ties to even."""
    bits = np.asarray(a, dtype=np.float32).view(np.uint32)
    odd = (bits >> 16) & 1
    rounded = ((bits + 0x7FFF + odd) & np.uint32(0xFFFF0000)).view(np.float32)
    return np.where(np.isnan(a), a, rounded).astype(np.float32)


_KIND = {"b": 0, "u": 1, "i": 1, "f": 2}


def promoted(a: np.ndarray, b: np.ndarray) -> np.dtype:
    """The dtype of an operation on two arrays: the higher category wins, and
    a 0-dimensional operand only counts if its category is higher."""
    ka, kb = _KIND[a.dtype.kind], _KIND[b.dtype.kind]
    if (a.ndim == 0) != (b.ndim == 0):
        if a.ndim == 0:
            return a.dtype if ka > kb else b.dtype
        return b.dtype if kb > ka else a.dtype
    if ka != kb:
        return a.dtype if ka > kb else b.dtype
    return np.promote_types(a.dtype, b.dtype)


def promoted_with_bfloat16(x: dtype, x_dims: int, y: dtype, y_dims: int) -> dtype:
    """The same rules by name, for when one side is a bfloat16."""
    if (x_dims == 0) != (y_dims == 0):
        zero, full = (x, y) if x_dims == 0 else (y, x)
        return zero if zero.category > full.category else full
    if x.category != y.category:
        return x if x.category > y.category else y
    other = y if x is bfloat16 else x
    return float32 if other is float16 else other
