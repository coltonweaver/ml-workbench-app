"""``torch.autograd``: gradients on request."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ._engine import backward as _run
from ._engine import enable_grad, no_grad, set_grad_enabled
from ._tensor import Tensor, _seed, edge, wrap

__all__ = ["backward", "enable_grad", "grad", "no_grad", "set_grad_enabled"]


def _list(x: Any) -> list[Any]:
    return [x] if isinstance(x, Tensor) or x is None else list(x)


def backward(tensors: Any, grad_tensors: Any = None, retain_graph: bool = False) -> None:
    tensors = _list(tensors)
    seeds = _list(grad_tensors) if grad_tensors is not None else [None] * len(tensors)
    _run([(edge(t), _seed(t, g)) for t, g in zip(tensors, seeds)], retain_graph)


def grad(outputs: Any, inputs: Any, grad_outputs: Any = None, retain_graph: bool | None = None,
         create_graph: bool = False, allow_unused: bool | None = None,
         materialize_grads: bool = False) -> tuple[Tensor | None, ...]:
    """d(outputs)/d(inputs), without touching any ``.grad``."""
    if create_graph:
        raise NotImplementedError("this torch can't differentiate through a backward pass (create_graph=True)")
    outs: Sequence[Tensor] = _list(outputs)
    ins: Sequence[Tensor] = _list(inputs)
    seeds = _list(grad_outputs) if grad_outputs is not None else [None] * len(outs)
    wanted = [edge(t) for t in ins]
    if any(e is None for e in wanted):
        raise RuntimeError("One of the differentiated Tensors does not require grad")
    if any(edge(t) is None for t in outs):
        raise RuntimeError("element 0 of tensors does not require grad and does not have a grad_fn")
    found = _run([(edge(t), _seed(t, g)) for t, g in zip(outs, seeds)], bool(retain_graph), wanted)
    result: list[Tensor | None] = []
    for t, e in zip(ins, wanted):
        g = found.get(id(e))
        if g is None and materialize_grads:
            result.append(wrap(t._a * 0))
        elif g is None:
            if not allow_unused:
                raise RuntimeError("One of the differentiated Tensors appears to not have been used in the graph. "
                                   "Set allow_unused=True if this is the desired behavior.")
            result.append(None)
        else:
            result.append(wrap(g.copy()))
    return tuple(result)
