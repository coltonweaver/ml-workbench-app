"""Compares the browser's torch (web/py/torch) with real PyTorch.

    uv run --project python python web/tests/compare_torch.py

Every case runs once in each, in its own process, and the results have to
agree: values, dtypes, shapes, gradients, printed text and error types.
"""

from __future__ import annotations

import math
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

WEB = Path(__file__).resolve().parents[1]


def cases() -> dict[str, Any]:  # noqa: C901, PLR0915 - a flat list reads best
    import torch
    import torch.nn as nn
    import torch.nn.functional as F  # noqa: N812

    out: dict[str, Any] = {}

    def plain(v: Any) -> Any:
        if isinstance(v, torch.Tensor):
            kind = str(v.dtype)
            return (kind, tuple(v.shape), v.detach().to(torch.float32 if "float16" in kind else v.dtype).numpy().copy())
        if isinstance(v, (tuple, list)):
            return [plain(x) for x in v]
        if isinstance(v, torch.Size):
            return tuple(v)
        return v

    def case(name: str, fn: Any) -> None:
        assert name not in out, name
        torch.manual_seed(0)
        try:
            out[name] = plain(fn())
        except Exception as exc:  # noqa: BLE001 - the type is the result
            out[name] = f"raises {type(exc).__name__}"

    def x(*shape: int, dtype: Any = torch.float32, seed: int = 0, grad: bool = True) -> Any:
        g = torch.Generator().manual_seed(seed + 17)
        t = torch.randn(shape, generator=g, dtype=dtype)
        return t.requires_grad_() if grad else t

    def grads(fn: Any, *inputs: Any) -> list[Any]:
        """The result, and the gradient of a random-looking weighting of it."""
        y = fn(*inputs)
        weights = torch.arange(1, y.numel() + 1, dtype=y.dtype).reshape(y.shape) / y.numel()
        (y * weights).sum().backward()
        return [y, *(t.grad for t in inputs if t.requires_grad)]

    # Element-wise
    for name in ("exp log1p sqrt sin cos tanh sigmoid relu abs neg square floor ceil round sign erf expm1 "
                 "reciprocal rsqrt trunc").split():
        fn = getattr(torch, name)
        start = (lambda t: t.abs() + 0.1) if name in ("sqrt", "rsqrt", "log1p") else (lambda t: t)
        case(f"unary {name}", lambda fn=fn, start=start: grads(lambda t: fn(start(t)), x(3, 4)))
        case(f"unary {name} f64", lambda fn=fn, start=start: grads(lambda t: fn(start(t)), x(3, 4, dtype=torch.float64)))
    case("log", lambda: grads(lambda t: (t.abs() + 0.5).log(), x(3, 4)))
    case("log2 log10", lambda: grads(lambda t: (t.abs() + 0.5).log2() + (t.abs() + 0.5).log10(), x(3, 4)))
    for name in ("gelu", "silu", "elu", "leaky_relu", "softplus", "logsigmoid"):
        case(f"F.{name}", lambda name=name: grads(getattr(F, name), x(5, 7)))
    case("gelu tanh", lambda: grads(lambda t: F.gelu(t, approximate="tanh"), x(5, 7)))
    case("clamp", lambda: grads(lambda t: t.clamp(-0.5, 0.5), x(4, 4)))
    case("clamp min", lambda: grads(lambda t: t.clamp(min=0.1) + t.clamp_max(0.3), x(4, 4)))

    # Arithmetic, broadcasting, dtypes
    for shape_a, shape_b in (((3, 4), (3, 4)), ((3, 4), (4,)), ((2, 1, 4), (3, 1)), ((3, 1), (1, 5)), ((), (3,))):
        for name, op in {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b,
                         "div": lambda a, b: a / (b.abs() + 1), "max": torch.maximum, "min": torch.minimum,
                         "pow": lambda a, b: (a.abs() + 0.5) ** b}.items():
            case(f"{name} {shape_a} {shape_b}", lambda op=op, a=shape_a, b=shape_b: grads(op, x(*a), x(*b, seed=1)))
    for p in (2, 3, 0.5, -1, -0.5, 1, 0, 2.5):
        case(f"pow {p}", lambda p=p: grads(lambda t: (t.abs() + 0.2) ** p, x(6)))
    case("scalars", lambda: grads(lambda t: 2 - t + 3 / (t + 5) - (1 - t) * 0.5 + 2 ** t, x(5)))
    kinds = [torch.bool, torch.uint8, torch.int8, torch.int32, torch.int64, torch.float16, torch.bfloat16,
             torch.float32, torch.float64]
    for a in kinds:
        for b in kinds:
            case(f"dtype {a} * {b}", lambda a=a, b=b: torch.ones(2, dtype=a) * torch.ones(2, dtype=b))
            case(f"dtype {a} * 0-dim {b}", lambda a=a, b=b: torch.ones(2, dtype=a) * torch.ones((), dtype=b))
        case(f"dtype {a} + 1", lambda a=a: torch.ones(2, dtype=a) + 1)
        case(f"dtype {a} * 1.5", lambda a=a: torch.ones(2, dtype=a) * 1.5)
        case(f"dtype {a} / 2", lambda a=a: torch.ones(2, dtype=a) / 2)
        case(f"dtype sum {a}", lambda a=a: torch.ones(2, dtype=a).sum())
        case(f"dtype mean {a}", lambda a=a: torch.ones(2, dtype=a).mean())
    case("int ops", lambda: [torch.arange(-5, 6) // 3, torch.arange(-5, 6) % 3, torch.arange(5) ** 2, -torch.arange(3)])
    case("casts", lambda: [torch.tensor([1.7, -1.7, 0.0]).long(), torch.tensor([1.7, 0.0]).bool(),
                           torch.tensor([300]).to(torch.int8), torch.tensor([1, 2]).float()])
    case("comparisons", lambda: [x(4) > 0, x(4) == x(4), torch.arange(3) != 1, x(4) <= 0.1, ~(x(4) > 0)])
    case("int add_ float", lambda: torch.arange(3).add_(1.5))
    case("wrong shapes", lambda: torch.ones(3) + torch.ones(4))
    case("numpy mix", lambda: torch.ones(3) * np.float64(2.5))

    # Matrix products
    for a, b in (((3, 4), (4, 5)), ((4,), (4, 5)), ((3, 4), (4,)), ((4,), (4,)), ((2, 3, 4), (4, 5)),
                 ((2, 3, 4), (2, 4, 5)), ((2, 1, 3, 4), (5, 4, 2)), ((2, 3, 4), (4,)), ((4,), (2, 4, 3)),
                 ((32, 2, 23, 16), (32, 2, 16, 23)), ((130, 70), (70, 90))):
        case(f"matmul {a} {b}", lambda a=a, b=b: grads(torch.matmul, x(*a), x(*b, seed=1)))
        case(f"matmul f64 {a} {b}", lambda a=a, b=b: grads(
            torch.matmul, x(*a, dtype=torch.float64), x(*b, seed=1, dtype=torch.float64)))
    case("matmul transposed", lambda: grads(lambda a, b: a.T @ b.transpose(0, 1), x(6, 3), x(5, 6, seed=1)))
    case("matmul bad", lambda: torch.ones(2, 3) @ torch.ones(2, 3))
    case("matmul dtypes", lambda: torch.ones(2, 3) @ torch.ones(3, 2, dtype=torch.float64))
    for eq, shapes in (("ij,jk->ik", ((3, 4), (4, 5))), ("bqhd,bkhd->bhqk", ((2, 3, 2, 4), (2, 5, 2, 4))),
                       ("ij->ji", ((3, 4),)), ("ij->", ((3, 4),)), ("i,j->ij", ((3,), (4,))), ("bij,j->bi", ((2, 3, 4), (4,))),
                       ("ii->i", ((3, 3),)), ("abc,ab->c", ((2, 3, 4), (2, 3)))):
        case(f"einsum {eq}", lambda eq=eq, s=shapes: grads(
            lambda *t: torch.einsum(eq, *t), *(x(*n, seed=i) for i, n in enumerate(s))) if eq != "ii->i"
            else torch.einsum(eq, x(3, 3)))

    # Reductions
    for dim in (None, 0, 1, -1, (0, 2)):
        for keep in (False, True):
            kw = {} if dim is None else {"dim": dim, "keepdim": keep}
            if dim is None and keep:
                continue
            for name in ("sum", "mean", "var", "std", "amax", "amin", "norm", "logsumexp"):
                if name == "logsumexp" and dim is None:
                    continue
                case(f"{name} {dim} {keep}", lambda name=name, kw=kw: grads(lambda t: getattr(t, name)(**kw), x(3, 4, 5)))
    case("var biased", lambda: grads(lambda t: t.var(-1, unbiased=False), x(3, 5)))
    case("max dim", lambda: [*x(3, 4).max(1), *x(3, 4).min(0, keepdim=True), x(3, 4).max(), x(3, 4).argmax(), x(3, 4).argmax(1)])
    case("max dim grad", lambda: grads(lambda t: t.max(1).values, x(3, 4)))
    case("amax ties", lambda: grads(lambda t: t.amax(), torch.ones(4).requires_grad_()))
    case("cumsum", lambda: grads(lambda t: t.cumsum(1), x(3, 4)))
    case("prod", lambda: grads(lambda t: t.prod(1), x(3, 4)))
    case("norm zero", lambda: grads(lambda t: t.norm(dim=1), torch.zeros(2, 3).requires_grad_()))
    case("all any", lambda: [(x(3, 4) > 0).all(1), (x(3, 4) > 0).any(), (x(3) > -9).all()])
    case("softmax", lambda: grads(lambda t: t.softmax(-1), x(3, 4)))
    case("softmax 0", lambda: grads(lambda t: torch.softmax(t, dim=0), x(3, 4)))
    case("log_softmax", lambda: grads(lambda t: t.log_softmax(-1), x(3, 4)))

    # Shapes and views
    case("views", lambda: grads(lambda t: t.view(4, 3).transpose(0, 1).reshape(2, 6).unsqueeze(1).squeeze(1).flatten(), x(3, 4)))
    case("permute", lambda: grads(lambda t: t.permute(2, 0, 1), x(2, 3, 4)))
    case("expand repeat", lambda: grads(lambda t: t.expand(2, 3, 4) * t.repeat(2, 1, 1), x(3, 4)))
    case("view of transpose", lambda: torch.ones(3, 4).T.view(12))
    case("bad reshape", lambda: torch.ones(3, 4).reshape(5, 2))
    case("diagonal", lambda: grads(lambda t: t.diagonal(offset=-1, dim1=-2, dim2=-1), x(2, 5, 5)))
    case("tril triu", lambda: grads(lambda t: t.tril() - t.triu(1), x(4, 5)))
    case("roll flip", lambda: grads(lambda t: torch.roll(t, (1, -2), (0, 1)) + t.flip(0), x(4, 5)))
    case("split chunk", lambda: [*torch.arange(10).split(4), *torch.arange(10).chunk(3), *torch.tensor_split(torch.arange(10), 3)])
    case("unbind", lambda: grads(lambda t: t.unbind(1)[2] * t.unbind(0)[1][:3], x(3, 4)))
    case("cat stack", lambda: grads(lambda a, b: torch.cat([torch.stack([a, b], 1).flatten(1), a, b], 1), x(3, 4), x(3, 4, seed=1)))
    case("cat dtypes", lambda: torch.cat([torch.ones(2), torch.ones(2, dtype=torch.int64)]))

    # Indexing
    idx = torch.tensor([2, 0, 0, 1])
    for name, get in {
        "int": lambda t: t[1], "neg": lambda t: t[-1, ..., 0], "slice": lambda t: t[:, 1:3], "step": lambda t: t[::2, None],
        "tensor": lambda t: t[idx], "two": lambda t: t[idx, idx], "col": lambda t: t[:, idx], "list": lambda t: t[[0, 2]],
        "mask": lambda t: t[t[:, :, 0].detach() > 0], "mixed": lambda t: t[idx[:, None], torch.tensor([[0, 1]])],
        "int tensor": lambda t: t[torch.tensor(2)], "mid": lambda t: t[:, idx, 1:],
    }.items():
        case(f"index {name}", lambda get=get: grads(get, x(3, 4, 5)))
    case("index errors", lambda: torch.ones(3)[5])
    case("index too many", lambda: torch.ones(3)[0, 0])
    case("index float", lambda: torch.ones(3)[torch.tensor([0.0])])

    def assign(kind: str) -> Any:
        t = x(3, 4) * 1
        if kind == "row":
            t[1] = 0
        elif kind == "value":
            t[:, 1] = x(3, seed=3)
        elif kind == "add":
            t[0] += 2 * x(4, seed=3)
        elif kind == "mask":
            t[t > 0] = 0.5
        elif kind == "whole":
            t += 1
            t *= x(4, seed=4)
        return t
    for kind in ("row", "value", "add", "mask", "whole"):
        def through(kind: str = kind) -> Any:
            a, b = x(3, 4), x(3, seed=3)
            t = a * 1
            if kind == "row":
                t[1] = 0
            elif kind == "value":
                t[:, 1] = b
            elif kind == "add":
                t[0] += 2 * a[1]
            elif kind == "mask":
                t[t > 0] = 0.5
            else:
                t += 1
                t *= a
            (t * torch.arange(12.0).reshape(3, 4)).sum().backward()
            return [t, a.grad, b.grad]
        case(f"assign {kind}", through)
        case(f"assign only {kind}", lambda kind=kind: assign(kind))

    def shared() -> Any:
        a = torch.zeros(3, 4)
        a[1].fill_(2)
        a.view(12)[0] = 7
        a.T[3] += 1
        return a
    case("views share memory", shared)

    def leaf() -> Any:
        a = x(3)
        a += 1
        return a
    case("in place on a leaf", leaf)
    case("gather", lambda: grads(lambda t: t.gather(1, torch.tensor([[0, 0], [2, 3], [1, 1]])), x(3, 4)))
    case("scatter", lambda: grads(lambda t, s: t.scatter(1, torch.tensor([[0, 1], [2, 3], [1, 0]]), s), x(3, 4), x(3, 2, seed=1)))
    case("scatter_add", lambda: grads(lambda t, s: t.scatter_add(0, torch.tensor([[0, 1], [2, 1]]), s), x(3, 2), x(2, 2, seed=1)))
    case("masked_fill", lambda: grads(lambda t: t.masked_fill(torch.ones(4, 4).triu(1).bool(), -2.0), x(4, 4)))
    case("where", lambda: grads(lambda a, b: torch.where(a > 0, a * 2, b), x(3, 4), x(4, seed=1)))
    case("sorting", lambda: [*torch.tensor([3.0, 1, 2, 1]).sort(), *torch.tensor([3.0, 1, 2]).sort(descending=True),
                             torch.tensor([3, 1, 2]).argsort(), *torch.tensor([3.0, 1, 2]).topk(2),
                             torch.tensor([1.0, 1, 2]).argsort(descending=True, stable=True)])
    case("topk grad", lambda: grads(lambda t: t.topk(2, dim=-1).values, x(3, 5)))
    case("unique etc", lambda: [torch.tensor([3, 1, 3]).unique(), torch.bincount(torch.tensor([0, 2, 2])),
                                torch.nonzero(torch.tensor([0, 2, 2]))])

    # Layers and losses
    y = torch.tensor([1, 0, 3, 3])
    for red in ("mean", "sum", "none"):
        case(f"cross_entropy {red}", lambda red=red: grads(lambda t: F.cross_entropy(t, y, reduction=red), x(4, 5)))
    case("cross_entropy ignore", lambda: grads(lambda t: F.cross_entropy(t, torch.tensor([1, -100, 3, -100])), x(4, 5)))
    case("cross_entropy ignore none", lambda: grads(
        lambda t: F.cross_entropy(t, torch.tensor([1, -100, 3, -100]), reduction="none"), x(4, 5)))
    case("cross_entropy weight", lambda: grads(
        lambda t: F.cross_entropy(t, y, weight=torch.tensor([1.0, 2, 3, 4, 5]), label_smoothing=0.0), x(4, 5)))
    case("cross_entropy smooth", lambda: grads(lambda t: F.cross_entropy(t, y, label_smoothing=0.1), x(4, 5)))
    case("cross_entropy 3d", lambda: grads(lambda t: F.cross_entropy(t, torch.tensor([[1, 0, 2], [2, 2, 1]])), x(2, 4, 3)))
    case("cross_entropy soft", lambda: grads(lambda t: F.cross_entropy(t, x(4, 5, seed=3, grad=False).softmax(-1)), x(4, 5)))
    case("cross_entropy bad", lambda: F.cross_entropy(torch.zeros(2, 3), torch.tensor([0, 3])))
    case("losses", lambda: [grads(lambda t: fn(t, x(4, 5, seed=2, grad=False)), x(4, 5)) for fn in (
        F.mse_loss, F.l1_loss, F.smooth_l1_loss)])
    case("bce", lambda: grads(lambda t: F.binary_cross_entropy_with_logits(t, (x(4, 5, seed=2, grad=False) > 0).float()), x(4, 5)))
    case("kl", lambda: grads(lambda t: F.kl_div(t.log_softmax(-1), x(4, 5, seed=2, grad=False).softmax(-1),
                                                reduction="batchmean"), x(4, 5)))
    case("layer_norm", lambda: grads(lambda t, w, b: F.layer_norm(t, (5,), w, b), x(2, 4, 5), x(5, seed=1), x(5, seed=2)))
    for stride, padding in ((1, 0), (2, 1), ((1, 2), (0, 2))):
        case(f"conv2d {stride} {padding}", lambda s=stride, p=padding: grads(
            lambda t, w, b: F.conv2d(t, w, b, stride=s, padding=p), x(2, 3, 9, 10), x(4, 3, 3, 2, seed=1), x(4, seed=2)))
    case("conv2d one image", lambda: grads(lambda t, w: F.conv2d(t, w), x(3, 9, 9), x(4, 3, 3, 3, seed=1)))
    case("max_pool2d", lambda: grads(lambda t: F.max_pool2d(t, 2), x(2, 3, 7, 8)))
    case("max_pool2d overlap", lambda: grads(lambda t: F.max_pool2d(t, 3, stride=2, padding=1), x(2, 3, 7, 8)))
    case("avg_pool2d", lambda: grads(lambda t: F.avg_pool2d(t, 2), x(2, 3, 6, 8)))
    case("pad", lambda: grads(lambda t: F.pad(t, (1, 2, 0, 1)), x(2, 3)))
    case("normalize", lambda: grads(lambda t: F.normalize(t, dim=-1), x(3, 4)))
    case("cosine", lambda: grads(lambda a, b: F.cosine_similarity(a, b, dim=-1), x(3, 4), x(3, 4, seed=1)))
    case("sdpa", lambda: grads(lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True),
                               x(2, 5, 4), x(2, 5, 4, seed=1), x(2, 5, 4, seed=2)))
    case("one_hot", lambda: F.one_hot(torch.tensor([0, 2, 1]), 4))
    case("embedding", lambda: grads(lambda w: F.embedding(torch.tensor([[1, 1], [0, 3]]), w), x(4, 6)))
    case("embedding float", lambda: F.embedding(torch.tensor([1.0]), torch.ones(2, 2)))

    # Whole models and optimizers
    def train(make: Any) -> Any:
        torch.manual_seed(5)
        net = nn.Sequential(nn.Linear(6, 16), nn.LayerNorm(16), nn.GELU(), nn.Linear(16, 8), nn.Tanh(), nn.Linear(8, 3))
        opt = make(net.parameters())
        losses = []
        for step in range(12):
            data, target = x(20, 6, seed=step, grad=False), torch.arange(20) % 3
            loss = F.cross_entropy(net(data), target)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            losses.append(loss.item())
        return [torch.tensor(losses), *net.parameters(), list(net.state_dict())]
    for name, make in {
        "SGD": lambda p: torch.optim.SGD(p, lr=0.1), "SGD momentum": lambda p: torch.optim.SGD(p, 0.05, 0.9, weight_decay=0.01),
        "SGD nesterov": lambda p: torch.optim.SGD(p, 0.05, 0.9, nesterov=True), "Adam": lambda p: torch.optim.Adam(p, 0.01),
        "Adam decay": lambda p: torch.optim.Adam(p, 0.01, weight_decay=0.1), "AdamW": lambda p: torch.optim.AdamW(p, 0.01),
        "RMSprop": lambda p: torch.optim.RMSprop(p, 0.01),
    }.items():
        case(f"train {name}", lambda make=make: train(make))

    def schedule(make: Any) -> list[float]:
        opt = torch.optim.SGD([x(1)], lr=0.5)
        sched, rates = make(opt), []
        for _ in range(8):
            rates.append(opt.param_groups[0]["lr"])
            opt.step()
            sched.step()
        return torch.tensor(rates)  # type: ignore[return-value]
    lrs = torch.optim.lr_scheduler
    case("schedules", lambda: [schedule(lambda o: lrs.CosineAnnealingLR(o, 6)), schedule(lambda o: lrs.StepLR(o, 3)),
                               schedule(lambda o: lrs.LambdaLR(o, lambda e: 1 / (1 + e))), schedule(lambda o: lrs.ExponentialLR(o, 0.5))])

    # Autograd's own API
    def hidden() -> Any:
        a = x(3)
        b = a * 2
        b.retain_grad()
        (b ** 2).sum().backward()
        return [a.grad, b.grad]
    case("retain_grad", hidden)
    case("autograd.grad", lambda: torch.autograd.grad((x_ := x(3, 3)).pow(2).sum(), x_))

    def twice() -> Any:
        a = x(3)
        b = (a * a).sum()
        b.backward()
        b.backward()
    case("backward twice", twice)
    case("backward vector", lambda: x(3).mul(2).backward())
    case("no_grad", lambda: [torch.no_grad()(lambda: (x(2) * 2).requires_grad)(), (x(2) * 2).requires_grad])
    case("numpy of a graph", lambda: (x(2) * 2).numpy())
    case("item", lambda: [torch.tensor(2.5).item(), int(torch.tensor(3)), float(torch.tensor([1.5]))])

    # Making tensors, and printing them
    case("making", lambda: [torch.tensor([1, 2]), torch.tensor([1.0, 2]), torch.tensor([True]), torch.tensor(np.ones(2)),
                            torch.tensor([[1, 2.5]]), torch.arange(3), torch.arange(0.0, 1, 0.25), torch.arange(1, 10, 3),
                            torch.linspace(0, 1, 5), torch.logspace(-1, 1, 3), torch.eye(2, 3), torch.full((2,), 3),
                            torch.full((2,), 3.0), torch.zeros(2, dtype=torch.long), torch.ones_like(torch.arange(2)),
                            torch.empty(0), torch.tensor([])])
    for name, make in {
        "floats": lambda: torch.tensor([1.5, -2.25, 1000.125]), "whole": lambda: torch.tensor([1.0, 2.0, 30.0]),
        "small": lambda: torch.tensor([1e-6, 1.0]), "big": lambda: torch.tensor([1e10, 1.0]), "ints": lambda: torch.arange(-3, 30),
        "bools": lambda: torch.tensor([[True, False]]), "f64": lambda: torch.ones(2, 2, dtype=torch.float64) / 3,
        "3d": lambda: x(2, 3, 2, grad=False), "long": lambda: torch.arange(2000), "wide": lambda: x(40, 40, grad=False),
        "0d": lambda: torch.tensor(3.14159), "nan": lambda: torch.tensor([float("nan"), 1.0, float("inf")]),
        "grad": lambda: x(2) * 2, "leaf": lambda: x(2), "empty": lambda: torch.empty(0, 3), "int8": lambda: torch.ones(2, dtype=torch.int8),
        "param": lambda: nn.Parameter(torch.ones(2)), "zeros": lambda: torch.zeros(3), "0d int": lambda: torch.tensor(7),
        "long line": lambda: x(30, grad=False), "f16": lambda: torch.ones(2, dtype=torch.bfloat16) / 3,
    }.items():
        case(f"print {name}", lambda make=make: repr(make()))
    case("print modules", lambda: repr(nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.LayerNorm(3), nn.Dropout(0.1), nn.Embedding(4, 5),
                                                     nn.Conv2d(1, 2, 3, padding=1), nn.GELU(), nn.MaxPool2d(2))))
    case("format", lambda: f"{torch.tensor(3.14159):.2f} {torch.tensor(5):d} {torch.ones(2).shape} {torch.device('cpu')}")
    case("bfloat16 rounding", lambda: torch.tensor([1.0039, 3.14159, 1e-3, 65504.0, 1 + 3 / 256]).to(torch.bfloat16))
    case("bfloat16 math", lambda: (torch.tensor([1.1, 2.2, 3.3]).bfloat16() * 1.7 + 0.3) @ torch.tensor([0.1, 0.2, 0.3]).bfloat16())
    case("float16 math", lambda: (torch.tensor([1.1, 2.2, 3.3]).half() * 1.7 + 0.3).sum())
    ends = torch.tensor([9.0, -9.0, 9.0, -9.0, 1.0])
    for kind in (torch.bfloat16, torch.float16, torch.float32):
        case(f"nextafter {kind}", lambda kind=kind: torch.nextafter(
            torch.tensor([1.0, 1.0, -1.0, 0.0, 1.0], dtype=kind), ends.to(kind)))
    case("finfo", lambda: [torch.finfo(torch.bfloat16).max, torch.finfo(torch.float16).eps, torch.finfo(torch.float32).tiny])
    return out


def agree(a: Any, b: Any) -> bool:
    if isinstance(a, tuple) and len(a) == 3 and isinstance(a[2], np.ndarray):
        if not (isinstance(b, tuple) and a[:2] == b[:2]):
            return False
        close = 1e-10 if "float64" in a[0] else 2e-2 if "float16" in a[0] else 2e-5
        x, y = a[2], b[2]
        return bool(np.allclose(x, y, rtol=close, atol=close, equal_nan=True)) if x.dtype.kind == "f" else np.array_equal(x, y)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(agree(p, q) for p, q in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-6)
    return a == b


def main() -> int:
    if len(sys.argv) == 3:
        if sys.argv[1] == "browser":
            sys.path.insert(0, str(WEB / "py"))
        Path(sys.argv[2]).write_bytes(pickle.dumps(cases()))
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        results = []
        procs = [(p := Path(tmp) / which, subprocess.Popen([sys.executable, __file__, which, str(p)]))
                 for which in ("browser", "real")]
        for path, proc in procs:
            if proc.wait():
                return 1
            results.append(pickle.loads(path.read_bytes()))
    ours, real = results
    bad = [name for name in real if not agree(ours.get(name), real[name])]
    for name in bad:
        print(f"--- {name}\n  browser: {str(ours.get(name))[:700]}\n  real:    {str(real[name])[:700]}")
    print(f"{len(real) - len(bad)} of {len(real)} cases agree")
    return bool(bad)


if __name__ == "__main__":
    raise SystemExit(main())
