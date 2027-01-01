"""``print(tensor)`` in PyTorch's format."""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np

from . import _dtypes as dt

PRECISION, THRESHOLD, EDGE = 4, 1000, 3
WIDTH = int(os.environ.get("COLUMNS", 80))


class _Formatter:
    """One width and style for every number in the tensor."""

    def __init__(self, a: np.ndarray) -> None:
        self.floating = a.dtype.kind == "f"
        self.scientific = False
        self.whole = True
        values = a.reshape(-1)
        self.width = 1
        if not self.floating:
            self.width = max([1, *(len(str(v)) for v in values.tolist())])
            return
        real = values[np.isfinite(values) & (values != 0)].astype(np.float64)
        if not real.size:
            return
        size = np.abs(real)
        self.whole = bool(np.all(real == np.ceil(real)))
        ratio, top = size.max() / size.min(), size.max()
        self.scientific = bool(ratio > 1000 or top > 1e8 or (not self.whole and size.min() < 1e-4))
        self.width = max(len(self._text(v)) for v in real.tolist())

    def _text(self, v: Any) -> str:
        if not self.floating:
            return str(v)
        if self.scientific:
            return f"{v:.{PRECISION}e}"
        if self.whole:
            text = f"{v:.0f}"
            return text if math.isinf(v) or math.isnan(v) else text + "."
        return f"{v:.{PRECISION}f}"

    def __call__(self, v: Any) -> str:
        return self._text(v).rjust(self.width)


def _block(a: np.ndarray, indent: int, summarize: bool, fmt: _Formatter) -> str:
    if a.ndim == 0:
        return fmt(a.item())
    if a.ndim == 1:
        per_line = max(1, (WIDTH - indent) // (fmt.width + 2))
        if summarize and a.shape[0] > 2 * EDGE:
            cells = [fmt(v) for v in a[:EDGE].tolist()] + [" ..."] + [fmt(v) for v in a[-EDGE:].tolist()]
        else:
            cells = [fmt(v) for v in a.tolist()]
        lines = [", ".join(cells[i:i + per_line]) for i in range(0, len(cells), per_line)]
        return "[" + (",\n" + " " * (indent + 1)).join(lines) + "]"
    rows: list[str]
    if summarize and a.shape[0] > 2 * EDGE:
        rows = [_block(r, indent + 1, summarize, fmt) for r in a[:EDGE]] + ["..."]
        rows += [_block(r, indent + 1, summarize, fmt) for r in a[-EDGE:]]
    else:
        rows = [_block(r, indent + 1, summarize, fmt) for r in a]
    return "[" + ("," + "\n" * (a.ndim - 1) + " " * (indent + 1)).join(rows) + "]"


def _edges(a: np.ndarray) -> np.ndarray:
    """The corner values a summarized print shows, for choosing the format."""
    for axis in range(a.ndim):
        if a.shape[axis] > 2 * EDGE:
            a = np.concatenate([np.take(a, range(EDGE), axis), np.take(a, range(-EDGE, 0), axis)], axis)
    return a


def tensor_repr(t: Any) -> str:
    a = t._a
    kind = t.dtype
    suffixes = []
    prefix = "tensor("
    if a.size == 0:
        body = "[]"
        if a.ndim != 1:
            suffixes.append(f"size={tuple(a.shape)}")
        if kind is not dt.float32:
            suffixes.append(f"dtype={kind!r}")
    else:
        summarize = a.size > THRESHOLD
        body = _block(a, len(prefix), summarize, _Formatter(_edges(a) if summarize else a))
        if kind not in (dt.float32, dt.int64, dt.bool_):
            suffixes.append(f"dtype={kind!r}")
    if t._node is not None:
        suffixes.append(f"grad_fn=<{t._node.name}>")
    elif t._req:
        suffixes.append("requires_grad=True")
    out, last = prefix + body, len((prefix + body).rsplit("\n", 1)[-1])
    for s in suffixes:
        if last + len(s) + 2 > WIDTH:
            out, last = out + ",\n" + " " * len(prefix) + s, len(prefix) + len(s)
        else:
            out, last = out + ", " + s, last + len(s) + 2
    text = out + ")"
    return f"Parameter containing:\n{text}" if type(t).__name__ == "Parameter" else text
