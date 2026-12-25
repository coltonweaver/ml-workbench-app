"""The few loops worth care: matrix products, image windows, erf and so on.

In the browser, web/native/wasm_loops.c speeds up float32 (and, through NumPy
itself, matrix products). Elsewhere, as in tests/compare_torch.py, everything
falls back to plain NumPy."""

from __future__ import annotations

import math

import numpy as np

try:
    import wasm_loops
except ImportError:
    wasm_loops = None


def matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.ndim > 2 and b.ndim == 2:
        # One matrix applied to a batch is one product over all the rows.
        out = np.matmul(a.reshape(-1, a.shape[-1]), b)
        return out.reshape(*a.shape[:-1], b.shape[-1])
    return np.matmul(a, b)


def add_rows(into: np.ndarray, index: np.ndarray, rows: np.ndarray) -> None:
    """``into[index[...]] += rows[...]``, where an index may repeat."""
    flat = index.reshape(-1)
    if not flat.size:
        return
    rows = rows.reshape(flat.size, -1)
    order = np.argsort(flat, kind="stable")
    ordered = flat[order]
    starts = np.flatnonzero(np.concatenate(([True], ordered[1:] != ordered[:-1])))
    sums = np.add.reduceat(rows[order], starts, axis=0)
    into.reshape(into.shape[0], -1)[ordered[starts]] += sums


# erf by the rational approximations of W. J. Cody (1969), good to about
# 1e-16 relative error in double precision.
_A = (3.16112374387056560e00, 1.13864154151050156e02, 3.77485237685302021e02, 3.20937758913846947e03,
      1.85777706184603153e-1)
_B = (2.36012909523441209e01, 2.44024637934444173e02, 1.28261652607737228e03, 2.84423683343917062e03)
_C = (5.64188496988670089e-1, 8.88314979438837594e00, 6.61191906371416295e01, 2.98635138197400131e02,
      8.81952221241769090e02, 1.71204761263407058e03, 2.05107837782607147e03, 1.23033935479799725e03,
      2.15311535474403846e-8)
_D = (1.57449261107098347e01, 1.17693950891312499e02, 5.37181101862009858e02, 1.62138957456669019e03,
      3.29079923573345963e03, 4.36261909014324716e03, 3.43936767414372164e03, 1.23033935480374942e03)
_P = (3.05326634961232344e-1, 3.60344899949804439e-1, 1.25781726111229246e-1, 1.60837851487422766e-2,
      6.58749161529837803e-4, 1.63153871373020978e-2)
_Q = (2.56852019228982242e00, 1.87295284992346047e00, 5.27905102951428412e-1, 6.05183413124413191e-2,
      2.33520497626869185e-3)


def gate(x: np.ndarray, by: np.ndarray) -> np.ndarray:
    """``x`` where ``by`` is positive, else 0."""
    if wasm_loops and x.dtype == by.dtype == np.float32:
        return wasm_loops.gate(x, by)
    return np.where(by > 0, x, np.zeros((), x.dtype))


def _windows(x: np.ndarray, kernel: tuple[int, int], stride: tuple[int, int]) -> np.ndarray:
    view = np.lib.stride_tricks.sliding_window_view(x, kernel, axis=(2, 3))
    return view[:, :, ::stride[0], ::stride[1]]


def take_patches(x: np.ndarray, kernel: tuple[int, int], stride: tuple[int, int]) -> np.ndarray:
    """One row per window of ``x`` (n, channels, height, width), images first,
    then down, then across."""
    n, c, height, width = x.shape
    (kh, kw), (sh, sw) = kernel, stride
    count = n * ((height - kh) // sh + 1) * ((width - kw) // sw + 1)
    if wasm_loops and x.dtype == np.float32:
        rows = np.empty((count, c * kh * kw), np.float32)
        wasm_loops.take_patches(np.ascontiguousarray(x), rows, kh, kw, sh, sw)
        return rows
    return _windows(x, kernel, stride).transpose(0, 2, 3, 1, 4, 5).reshape(count, c * kh * kw)


def add_patches(shape: tuple[int, ...], rows: np.ndarray, kernel: tuple[int, int],
                stride: tuple[int, int]) -> np.ndarray:
    """The reverse: an array of ``shape`` with every row added in at its window."""
    out = np.zeros(shape, rows.dtype)
    (kh, kw), (sh, sw) = kernel, stride
    if wasm_loops and rows.dtype == np.float32:
        wasm_loops.add_patches(out, np.ascontiguousarray(rows), kh, kw, sh, sw)
        return out
    n, c, height, width = shape
    oh, ow = (height - kh) // sh + 1, (width - kw) // sw + 1
    rows = rows.reshape(n, oh, ow, c, kh, kw)
    for u in range(kh):
        for v in range(kw):
            out[:, :, u:u + sh * oh:sh, v:v + sw * ow:sw] += rows[:, :, :, :, u, v].transpose(0, 3, 1, 2)
    return out


def max_pool(x: np.ndarray, kernel: tuple[int, int], stride: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """The largest value in each window, and its index in its flattened plane."""
    n, c, height, width = x.shape
    (kh, kw), (sh, sw) = kernel, stride
    oh, ow = (height - kh) // sh + 1, (width - kw) // sw + 1
    if wasm_loops and x.dtype == np.float32:
        values, places = np.empty((n, c, oh, ow), np.float32), np.empty((n, c, oh, ow), np.int32)
        wasm_loops.max_pool(np.ascontiguousarray(x), values, places, kh, kw, sh, sw)
        return values, places
    flat = _windows(x, kernel, stride).reshape(n, c, oh, ow, kh * kw)
    best = flat.argmax(axis=-1)
    down, across = np.divmod(best, kw)
    places = (np.arange(oh)[:, None] * sh + down) * width + np.arange(ow) * sw + across
    return np.take_along_axis(flat, best[..., None], -1)[..., 0], places


def gelu(x: np.ndarray) -> np.ndarray:
    if wasm_loops and x.dtype == np.float32:
        return wasm_loops.gelu(x)
    return (x * 0.5 * (1 + erf(x * math.sqrt(0.5)))).astype(x.dtype, copy=False)


def gelu_slope(x: np.ndarray) -> np.ndarray:
    if wasm_loops and x.dtype == np.float32:
        return wasm_loops.gelu_slope(x)
    below = 0.5 * (1 + erf(x * math.sqrt(0.5)))
    return (below + x * np.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)).astype(x.dtype, copy=False)


def erf(x: np.ndarray) -> np.ndarray:
    if wasm_loops and x.dtype == np.float32:
        return wasm_loops.erf(x)
    v = x.astype(np.float64)
    y = np.abs(v)
    out = np.empty_like(v)

    small = y <= 0.46875
    z = np.where(small, y * y, 0)
    num, den = _A[4] * z, z
    for i in range(3):
        num, den = (num + _A[i]) * z, (den + _B[i]) * z
    out = np.where(small, v * (num + _A[3]) / (den + _B[3]), out)

    middle = ~small & (y <= 4)
    t = np.where(middle, y, 1)
    num, den = _C[8] * t, t
    for i in range(7):
        num, den = (num + _C[i]) * t, (den + _D[i]) * t
    tail = np.exp(-t * t) * (num + _C[7]) / (den + _D[7])

    large = y > 4
    t = np.where(large, np.minimum(y, 30), 5)
    z = 1 / (t * t)
    num, den = _P[5] * z, z
    for i in range(4):
        num, den = (num + _P[i]) * z, (den + _Q[i]) * z
    far = z * (num + _P[4]) / (den + _Q[4])
    far = np.exp(-t * t) * (1 / math.sqrt(math.pi) - far) / t

    out = np.where(middle, np.sign(v) * (1 - tail), out)
    out = np.where(large, np.sign(v) * (1 - far), out)
    return np.where(np.isnan(v), np.nan, out).astype(x.dtype)
