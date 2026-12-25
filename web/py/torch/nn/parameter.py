from __future__ import annotations

from typing import Any

from .._tensor import Tensor


class Parameter(Tensor):
    """A tensor a Module trains: it requires a gradient and registers itself
    when assigned to an attribute."""

    def __new__(cls, data: Any = None, requires_grad: bool = True):
        self = object.__new__(cls)
        data = Tensor([]) if data is None else data
        self._a, self._bf = data._a, data._bf
        self._req = bool(requires_grad)
        return self
