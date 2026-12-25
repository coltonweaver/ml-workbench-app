"""Reverse-mode autograd: the record of what was computed, and the walk back."""

from __future__ import annotations

import functools
import itertools
from collections.abc import Callable, Sequence
from heapq import heappop, heappush
from typing import Any

import numpy as np

from ._steps import steps_of, with_steps

_sequence = itertools.count(1)


class GradMode:
    enabled = True


class Node:
    """One recorded operation. ``inputs`` are where its gradients go: other
    nodes, leaf tensors, or None for inputs that don't need one."""

    __slots__ = ("seq", "inputs", "run", "name", "tensor", "hooks")

    def __init__(self, inputs: tuple[Any, ...], run: Callable[[np.ndarray], Sequence[Any]], name: str) -> None:
        self.seq = next(_sequence)
        self.inputs = inputs
        self.run = run
        self.name = name
        self.tensor = None   # set by retain_grad
        self.hooks: list[Callable[[Any], Any]] | None = None

    def __repr__(self) -> str:
        return f"<{self.name}>"

    @property
    def next_functions(self) -> tuple[Any, ...]:
        return tuple((i if type(i) is Node else None, 0) for i in self.inputs)


def _freed(_: np.ndarray) -> Sequence[Any]:
    raise RuntimeError(
        "Trying to backward through the graph a second time (or directly access saved tensors after they "
        "have already been freed). Saved intermediate values of the graph are freed when you call "
        ".backward() or autograd.grad(). Specify retain_graph=True if you need to backward through the "
        "graph a second time or if you need to access saved tensors after calling backward.")


def backward(roots: Sequence[tuple[Any, np.ndarray]], retain_graph: bool = False,
             wanted: Sequence[Any] | None = None) -> dict[int, np.ndarray]:
    """Push gradients from ``roots`` ((edge, gradient) pairs) to the leaves.

    A node was always created after its inputs, so taking the newest first
    means every gradient that flows into a node has arrived before it runs.
    With ``wanted`` (edges), nothing is written to ``.grad``; the gradients
    at those edges are returned by id instead.
    """
    found: dict[int, np.ndarray] = {}
    targets = {id(e) for e in wanted} if wanted is not None else None
    pending: dict[Node, np.ndarray] = {}
    heap: list[tuple[int, Node]] = []

    def send(edge: Any, g: np.ndarray) -> None:
        if type(edge) is Node:
            if edge in pending:
                pending[edge] = pending[edge] + g
            else:
                pending[edge] = g
                heappush(heap, (-edge.seq, edge))
        elif targets is None:
            edge._accumulate(g)
        elif id(edge) in targets:
            found[id(edge)] = found[id(edge)] + g if id(edge) in found else g

    for edge, g in roots:
        send(edge, g)
    while heap:
        node = heappop(heap)[1]
        g = pending.pop(node)
        if node.hooks:
            for hook in node.hooks:
                g = hook(g)
        if node.tensor is not None and targets is None:
            node.tensor._set_grad(g)
        if targets is not None and id(node) in targets:
            found[id(node)] = found[id(node)] + g if id(node) in found else g
        for edge, gi in zip(node.inputs, node.run(g)):
            if edge is not None and gi is not None:
                send(edge, gi)
        if not retain_graph:
            node.run, node.inputs = _freed, ()
    return found


class _Mode:
    """Base of no_grad and enable_grad: a context manager and a decorator."""

    value = False

    def __init__(self, fn: Callable[..., Any] | None = None) -> None:
        self._saved: list[bool] = []

    def __new__(cls, fn: Callable[..., Any] | None = None):
        # ``@torch.no_grad`` without parentheses works too.
        self = super().__new__(cls)
        if callable(fn):
            self.__init__()
            return self(fn)
        return self

    def __enter__(self) -> None:
        self._saved.append(GradMode.enabled)
        GradMode.enabled = self.value

    def __exit__(self, *exc: object) -> None:
        GradMode.enabled = self._saved.pop()

    def __call__(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        def mode() -> _Mode:
            return set_grad_enabled(self.value) if type(self) is set_grad_enabled else type(self)()

        @functools.wraps(fn)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            with mode():
                return fn(*args, **kwargs)

        steps = steps_of(fn)
        if steps:
            def waiting(*args: Any, **kwargs: Any) -> Any:
                with mode():
                    return (yield from steps(*args, **kwargs))
            with_steps(wrapped, waiting)
        return wrapped


class no_grad(_Mode):
    """Turns recording off: ``with torch.no_grad():`` or ``@torch.no_grad()``."""


class inference_mode(_Mode):
    """Like ``no_grad``."""


class enable_grad(_Mode):
    """Turns recording back on inside a ``no_grad`` block."""

    value = True


class set_grad_enabled(_Mode):
    def __new__(cls, mode: bool):
        return object.__new__(cls)

    def __init__(self, mode: bool) -> None:
        super().__init__()
        self.value = bool(mode)
        self._before = GradMode.enabled
        GradMode.enabled = self.value

    def __enter__(self) -> None:
        self._saved.append(self._before)
        GradMode.enabled = self.value


def is_grad_enabled() -> bool:
    return GradMode.enabled
