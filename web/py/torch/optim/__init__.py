"""``torch.optim``: SGD, Adam and AdamW, with PyTorch's update formulas."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from copy import deepcopy
from typing import Any

import numpy as np

from .._engine import enable_grad
from .._tensor import Tensor, wrap


class Optimizer:
    def __init__(self, params: Iterable[Any], defaults: dict[str, Any]) -> None:
        if isinstance(params, Tensor):
            raise TypeError("params argument given to the optimizer should be an iterable of Tensors or dicts, "
                            "but got torch.FloatTensor")
        self.defaults = defaults
        self.param_groups: list[dict[str, Any]] = []
        self.state: dict[Tensor, dict[str, Any]] = {}
        groups = list(params)
        if not groups:
            raise ValueError("optimizer got an empty parameter list")
        if not isinstance(groups[0], dict):
            groups = [{"params": groups}]
        for group in groups:
            self.add_param_group(group)

    def add_param_group(self, group: dict[str, Any]) -> None:
        params = [group["params"]] if isinstance(group["params"], Tensor) else list(group["params"])
        for p in params:
            if not isinstance(p, Tensor):
                raise TypeError(f"optimizer can only optimize Tensors, but one of the params is {type(p).__name__}")
            if not p.is_leaf:
                raise ValueError("can't optimize a non-leaf Tensor")
        self.param_groups.append({**self.defaults, **group, "params": params})

    def zero_grad(self, set_to_none: bool = True) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                p.grad = None if set_to_none or p.grad is None else wrap(np.zeros_like(p.grad._a))

    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        loss = None
        if closure is not None:
            with enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    self._update(p, p.grad._a, group)
        return loss

    def _update(self, p: Tensor, g: np.ndarray, group: dict[str, Any]) -> None:
        raise NotImplementedError

    def state_dict(self) -> dict[str, Any]:
        order = [p for group in self.param_groups for p in group["params"]]
        number = {id(p): i for i, p in enumerate(order)}
        return {
            "state": {number[id(p)]: dict(s) for p, s in self.state.items()},
            "param_groups": [{**{k: v for k, v in group.items() if k != "params"},
                              "params": [number[id(p)] for p in group["params"]]} for group in self.param_groups],
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        saved = deepcopy(state_dict)
        order = [p for group in self.param_groups for p in group["params"]]
        if len(saved["param_groups"]) != len(self.param_groups):
            raise ValueError("loaded state dict has a different number of parameter groups")
        for mine, theirs in zip(self.param_groups, saved["param_groups"]):
            if len(mine["params"]) != len(theirs["params"]):
                raise ValueError("loaded state dict contains a parameter group that doesn't match the size of "
                                 "optimizer's group")
            mine.update({k: v for k, v in theirs.items() if k != "params"})
        self.state = {order[i]: s for i, s in saved["state"].items()}

    def __repr__(self) -> str:
        lines = [f"{type(self).__name__} ("]
        for i, group in enumerate(self.param_groups):
            lines.append(f"Parameter Group {i}")
            lines += [f"    {k}: {v}" for k, v in sorted(group.items()) if k != "params"]
        return "\n".join([*lines, ")"])


def _store(p: Tensor, new: np.ndarray) -> None:
    p._a[...] = new
    if p._bf:
        from .._dtypes import round_bfloat16
        p._a[...] = round_bfloat16(p._a)


class SGD(Optimizer):
    def __init__(self, params: Iterable[Any], lr: float = 1e-3, momentum: float = 0.0, dampening: float = 0.0,
                 weight_decay: float = 0.0, nesterov: bool = False, *, maximize: bool = False) -> None:
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        super().__init__(params, {"lr": lr, "momentum": momentum, "dampening": dampening,
                                  "weight_decay": weight_decay, "nesterov": nesterov, "maximize": maximize})

    def _update(self, p: Tensor, g: np.ndarray, group: dict[str, Any]) -> None:
        if group["maximize"]:
            g = -g
        if group["weight_decay"]:
            g = g + group["weight_decay"] * p._a
        if group["momentum"]:
            state = self.state.setdefault(p, {})
            if state.get("momentum_buffer") is None:
                state["momentum_buffer"] = wrap(g.copy())
            else:
                buf = state["momentum_buffer"]._a
                buf *= group["momentum"]
                buf += (1 - group["dampening"]) * g
            buf = state["momentum_buffer"]._a
            g = g + group["momentum"] * buf if group["nesterov"] else buf
        _store(p, p._a - float(group["lr"]) * g)


class Adam(Optimizer):
    """With ``decoupled`` weight decay this is AdamW."""

    decoupled = False

    def __init__(self, params: Iterable[Any], lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.0, amsgrad: bool = False, *, maximize: bool = False,
                 **_: Any) -> None:
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        for i, beta in enumerate(betas):
            if not 0 <= beta < 1:
                raise ValueError(f"Invalid beta parameter at index {i}: {beta}")
        super().__init__(params, {"lr": lr, "betas": tuple(betas), "eps": eps, "weight_decay": weight_decay,
                                  "amsgrad": amsgrad, "maximize": maximize})

    def _update(self, p: Tensor, g: np.ndarray, group: dict[str, Any]) -> None:
        lr, (b1, b2), decay = float(group["lr"]), group["betas"], group["weight_decay"]
        if group["maximize"]:
            g = -g
        x = p._a
        state = self.state.get(p)
        if not state:
            state = self.state[p] = {"step": wrap(np.zeros((), np.float32)), "exp_avg": wrap(np.zeros_like(x)),
                                     "exp_avg_sq": wrap(np.zeros_like(x))}
        state["step"]._a += 1
        t = float(state["step"]._a)
        if decay:
            if self.decoupled:
                x = x * (1 - lr * decay)
            else:
                g = g + decay * x
        m, v = state["exp_avg"]._a, state["exp_avg_sq"]._a
        m += (g - m) * (1 - b1)
        v *= b2
        v += (1 - b2) * g * g
        top = v
        if group["amsgrad"]:
            best = state.setdefault("max_exp_avg_sq", wrap(np.zeros_like(x)))._a
            np.maximum(best, v, out=best)
            top = best
        denom = np.sqrt(top) / math.sqrt(1 - b2 ** t) + group["eps"]
        _store(p, x - (lr / (1 - b1 ** t)) * (m / denom))


class AdamW(Adam):
    decoupled = True

    def __init__(self, params: Iterable[Any], lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 1e-2, amsgrad: bool = False, *, maximize: bool = False,
                 **_: Any) -> None:
        super().__init__(params, lr, betas, eps, weight_decay, amsgrad, maximize=maximize)


class RMSprop(Optimizer):
    def __init__(self, params: Iterable[Any], lr: float = 1e-2, alpha: float = 0.99, eps: float = 1e-8,
                 weight_decay: float = 0.0, momentum: float = 0.0) -> None:
        super().__init__(params, {"lr": lr, "alpha": alpha, "eps": eps, "weight_decay": weight_decay,
                                  "momentum": momentum})

    def _update(self, p: Tensor, g: np.ndarray, group: dict[str, Any]) -> None:
        if group["weight_decay"]:
            g = g + group["weight_decay"] * p._a
        state = self.state.setdefault(p, {})
        sq = state.setdefault("square_avg", wrap(np.zeros_like(p._a)))._a
        sq *= group["alpha"]
        sq += (1 - group["alpha"]) * g * g
        step = g / (np.sqrt(sq) + group["eps"])
        if group["momentum"]:
            buf = state.setdefault("momentum_buffer", wrap(np.zeros_like(p._a)))._a
            buf *= group["momentum"]
            buf += step
            step = buf
        _store(p, p._a - float(group["lr"]) * step)


from . import lr_scheduler  # noqa: E402, F401
