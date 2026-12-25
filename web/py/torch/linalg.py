"""``torch.linalg``, the few functions that come up (no gradients except norm)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ._functions import norm as _norm
from ._tensor import Tensor, wrap


def norm(x: Tensor, ord: Any = None, dim: Any = None, keepdim: bool = False) -> Tensor:  # noqa: A002
    return _norm(x, 2 if ord is None else ord, dim, keepdim)


vector_norm = norm


def svd(x: Tensor, full_matrices: bool = True) -> tuple[Tensor, Tensor, Tensor]:
    return tuple(wrap(a) for a in np.linalg.svd(x.detach()._a, full_matrices=full_matrices))  # type: ignore[return-value]


def eigh(x: Tensor) -> tuple[Tensor, Tensor]:
    return tuple(wrap(a) for a in np.linalg.eigh(x.detach()._a))  # type: ignore[return-value]


def inv(x: Tensor) -> Tensor:
    return wrap(np.linalg.inv(x.detach()._a))


def solve(a: Tensor, b: Tensor) -> Tensor:
    return wrap(np.linalg.solve(a.detach()._a, b.detach()._a))


def lstsq(a: Tensor, b: Tensor) -> Any:
    class Result:
        solution = wrap(np.linalg.lstsq(a.detach()._a, b.detach()._a, rcond=None)[0])
    return Result
