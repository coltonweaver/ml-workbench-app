"""``torch.nn.utils``: clipping gradients."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import numpy as np

from .._tensor import Tensor, wrap


def clip_grad_norm_(parameters: Any, max_norm: float, norm_type: float = 2.0,
                    error_if_nonfinite: bool = False) -> Tensor:
    """Scale all gradients together so their joint norm is at most ``max_norm``.
    Returns the norm before clipping."""
    params: Iterable[Tensor] = [parameters] if isinstance(parameters, Tensor) else list(parameters)
    grads = [p.grad for p in params if p.grad is not None]
    if norm_type == math.inf:
        total = max((float(np.abs(g._a).max()) for g in grads), default=0.0)
    else:
        total = sum(float((np.abs(g._a).astype(np.float64) ** norm_type).sum()) for g in grads) ** (1 / norm_type)
    if error_if_nonfinite and not math.isfinite(total):
        raise RuntimeError("The total norm of the gradients is non-finite, so it cannot be clipped.")
    scale = max_norm / (total + 1e-6)
    if scale < 1:
        for g in grads:
            g._a *= scale
    return wrap(np.asarray(total, dtype=grads[0]._a.dtype if grads else np.float32))


def clip_grad_value_(parameters: Any, clip_value: float) -> None:
    for p in [parameters] if isinstance(parameters, Tensor) else parameters:
        if p.grad is not None:
            np.clip(p.grad._a, -clip_value, clip_value, out=p.grad._a)


def parameters_to_vector(parameters: Iterable[Tensor]) -> Tensor:
    from .._functions import cat
    return cat([p.reshape(-1) for p in parameters])
