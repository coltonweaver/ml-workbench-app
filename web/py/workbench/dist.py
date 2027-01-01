"""Run a function on several ranks that talk through torch.distributed, to
simulate a multi-GPU job.

    from workbench.dist import launch
    results = launch(my_worker, world_size=4, args=(config,))

``my_worker(rank, world_size, *args)`` must be defined in a file, because each
rank imports it fresh. Whatever it returns comes back in a list ordered by
rank.

The Mac app starts real processes. A browser tab has none, so here the ranks
take turns in one interpreter, each with its own copy of your modules, its own
random numbers and its own gradients switch. A rank runs until it has to wait
for another. ``network`` then says what the messages of the last launch would
have cost on a real network.
"""

from __future__ import annotations

import ast
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import os
import pickle
import random
import sys
import traceback
from collections.abc import Callable, Sequence
from types import CodeType, FunctionType, TracebackType
from typing import Any

import numpy as np

_CALL, _MARK = "_wait_call", "_wait_mark"
# These look at the frame that calls them, so they can't be called through ours.
_BY_FRAME = {"super", "locals", "globals", "vars", "dir", "eval", "exec"}
_QUICK = {"abs", "bool", "divmod", "enumerate", "float", "getattr", "hasattr", "id", "int", "isinstance", "len",
          "list", "print", "range", "repr", "reversed", "round", "set", "str", "tuple", "type", "zip"}
_INTERNAL = (os.path.join("torch", "_steps.py"), os.path.join("workbench", "dist.py"),
             os.path.join("torch", "distributed", "__init__.py"))


class Network:
    """The last launch's traffic. ``sent`` is bytes by rank; ``seconds`` is how
    long the messages would take with 10 GB/s and 5 µs latency per link."""

    sent: list[int] = []
    seconds: float = 0.0

    def __repr__(self) -> str:
        return f"Network(sent={self.sent}, seconds={self.seconds:.3g})"


network = Network()


# ---- making functions that can wait -----------------------------------------------------

def _own_nodes(node: ast.AST):
    """The nodes in a function's own body, not in functions nested in it."""
    for child in ast.iter_child_nodes(node):
        yield child
        if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef, ast.GeneratorExp)):
            yield from _own_nodes(child)


class _Waitable(ast.NodeTransformer):
    """Turns every call inside a function into ``yield from _wait_call(...)``,
    so whichever one has to wait for a message can stop the whole rank."""

    def __init__(self, tree: ast.Module) -> None:
        stored = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        stored |= {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        stored |= {n.arg for n in ast.walk(tree) if isinstance(n, ast.arg)}
        self.direct = _BY_FRAME | (_QUICK - stored)
        self.inside = False
        self.helpers: list[ast.stmt] = []
        self.count = 0

    def _elsewhere(self, node: Any) -> Any:
        """Visit a part that isn't in the function's own body."""
        saved, self.inside = self.inside, False
        out = self.generic_visit(node)
        self.inside = saved
        return out

    visit_Lambda = visit_GeneratorExp = visit_AsyncFunctionDef = _elsewhere

    def visit_ClassDef(self, node: ast.ClassDef) -> Any:
        saved, self.inside = self.inside, False
        node.body = [self.visit(n) for n in node.body]
        self.inside = saved
        return node

    def visit_arg(self, node: ast.arg) -> Any:
        return node   # annotations are evaluated somewhere else

    def visit_AnnAssign(self, node: ast.AnnAssign) -> Any:
        node.target = self.visit(node.target)
        node.value = node.value and self.visit(node.value)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> Any:
        node.args.defaults = [self.visit(d) for d in node.args.defaults]
        node.args.kw_defaults = [d and self.visit(d) for d in node.args.kw_defaults]
        node.decorator_list = [self.visit(d) for d in node.decorator_list]
        if any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in _own_nodes(node)):
            return self._elsewhere_body(node)
        saved = self.inside, self.helpers, self.count
        self.inside, self.helpers, self.count = True, [], 0
        body = [self.visit(n) for n in node.body]
        if self.count:
            start = 1 if ast.get_docstring(node, clean=False) is not None else 0
            # ``global`` and ``nonlocal`` have to come before the names are used
            while start < len(body) and isinstance(body[start], (ast.Global, ast.Nonlocal)):
                start += 1
            node.body = body[:start] + self.helpers + body[start:]
            node.decorator_list.append(ast.copy_location(ast.Name(_MARK, ast.Load()), node))
        self.inside, self.helpers, self.count = saved
        return node

    def _elsewhere_body(self, node: ast.FunctionDef) -> Any:
        saved, self.inside = self.inside, False
        node.body = [self.visit(n) for n in node.body]
        self.inside = saved
        return node

    def visit_Call(self, node: ast.Call) -> Any:
        self.generic_visit(node)
        if not self.inside or (isinstance(node.func, ast.Name) and node.func.id in self.direct):
            return node
        self.count += 1
        made = ast.Call(ast.Name(_CALL, ast.Load()), [node.func, *node.args], node.keywords)
        return self._at(ast.YieldFrom(made), node)

    def _comprehension(self, node: Any) -> Any:
        """A comprehension can't wait, so one that calls something becomes a
        helper function with a loop."""
        if not self.inside or any(isinstance(n, ast.NamedExpr) for n in ast.walk(node)) \
                or any(g.is_async for g in node.generators):
            return self._elsewhere(node)
        first = self.visit(node.generators[0].iter)
        before, outer = self.count, self.helpers
        self.helpers = []
        name = f"_wait_loop_{node.lineno}_{node.col_offset}"
        out = ast.Name("_wait_out", ast.Load())
        if isinstance(node, ast.DictComp):
            empty: ast.expr = ast.Dict([], [])
            keep: ast.stmt = ast.Assign([ast.Subscript(out, self.visit(node.key), ast.Store())], self.visit(node.value))
        else:
            empty = ast.List([], []) if isinstance(node, ast.ListComp) else ast.Call(ast.Name("set", ast.Load()), [], [])
            empty.ctx = ast.Load()
            add = "append" if isinstance(node, ast.ListComp) else "add"
            keep = ast.Expr(ast.Call(ast.Attribute(out, add, ast.Load()), [self.visit(node.elt)], []))
        body = keep
        for i, g in reversed(list(enumerate(node.generators))):
            for test in reversed(g.ifs):
                body = ast.If(self.visit(test), [body], [])
            over = ast.Name("_wait_over", ast.Load()) if i == 0 else self.visit(g.iter)
            body = ast.For(g.target, over, [body], [])
        inner, self.helpers = self.helpers, outer
        if self.count == before:   # nothing in it can wait: rebuild it as it was
            node.generators[0].iter = first
            return node
        make = ast.FunctionDef(
            name, ast.arguments([], [ast.arg("_wait_over")], None, [], [], None, []),
            [*inner, ast.Assign([ast.Name("_wait_out", ast.Store())], empty), body, ast.Return(out)],
            [ast.Name(_MARK, ast.Load())], None, None, [])
        self.helpers.append(self._at(make, node))
        called = ast.Call(ast.Name(_CALL, ast.Load()), [ast.Name(name, ast.Load()), first], [])
        return self._at(ast.YieldFrom(called), node)

    visit_ListComp = visit_SetComp = visit_DictComp = _comprehension

    @staticmethod
    def _at(made: Any, node: ast.AST) -> Any:
        for n in ast.walk(made):
            if "lineno" in n._attributes and not hasattr(n, "lineno"):
                ast.copy_location(n, node)
        return made


_compiled: dict[str, tuple[bytes, CodeType]] = {}


class _RankLoader(importlib.machinery.SourceFileLoader):
    def get_code(self, fullname: str) -> CodeType:
        source = self.get_data(self.path)
        known = _compiled.get(self.path)
        if known is None or known[0] != source:
            tree = ast.parse(source, self.path)
            tree = ast.fix_missing_locations(_Waitable(tree).visit(tree))
            known = _compiled[self.path] = source, compile(tree, self.path, "exec")
        return known[1]

    def exec_module(self, module: Any) -> None:
        from torch._steps import call, pausable
        setattr(module, _CALL, call)
        setattr(module, _MARK, pausable)
        super().exec_module(module)


class _Finder(importlib.abc.MetaPathFinder):
    """Loads files in the learner's folder in the form that can wait."""

    def __init__(self, folders: list[str]) -> None:
        self.folders = tuple(f + os.sep for f in folders)

    def owns(self, module: Any) -> bool:
        file = getattr(module, "__file__", None)
        return bool(file) and os.path.abspath(file).startswith(self.folders)

    def find_spec(self, name: str, path: Any, target: Any = None) -> Any:
        spec = importlib.machinery.PathFinder.find_spec(name, path, target)
        if spec is None or not (spec.origin or "").endswith(".py") or not os.path.abspath(spec.origin).startswith(self.folders):
            return None
        return importlib.util.spec_from_file_location(
            name, spec.origin, loader=_RankLoader(name, spec.origin),
            submodule_search_locations=spec.submodule_search_locations)

    def take(self) -> dict[str, Any]:
        """Removes the learner's modules from ``sys.modules`` and returns them."""
        taken = {n: m for n, m in list(sys.modules.items()) if self.owns(m)}
        for name in taken:
            del sys.modules[name]
        return taken


# ---- the ranks -------------------------------------------------------------------------------

class _Rank:
    """One rank: what it's running, and all that a process would have to itself."""

    def __init__(self, world: Any, rank: int, finder: _Finder) -> None:
        import torch
        self.rank, self.finder = rank, finder
        self.here = (world, rank)
        self.modules: dict[str, Any] = {}
        self.steps: Any = None
        self.waiting: str | None = None
        self.done, self.result = False, b""
        self.grad, self.dtype = True, torch.float32
        self.rng = vars(torch.Generator())
        self.numpy_rng = np.random.RandomState().get_state(legacy=False)
        self.python_rng = random.Random().getstate()

    def _swap(self) -> None:
        import torch
        import torch.distributed as dist
        from torch._engine import GradMode
        dist._here, self.here = self.here, dist._here
        GradMode.enabled, self.grad = self.grad, GradMode.enabled
        dtype = torch.get_default_dtype()
        torch.set_default_dtype(self.dtype)
        self.dtype = dtype
        rng = torch.random.default_generator
        rng.__dict__, self.rng = self.rng, rng.__dict__
        state = np.random.get_state(legacy=False)
        np.random.set_state(self.numpy_rng)
        self.numpy_rng = state
        python = random.getstate()
        random.setstate(self.python_rng)
        self.python_rng = python

    def turn(self, begin: Callable[[], Any] | None = None) -> None:
        """Runs until the rank has to wait or is done."""
        self._swap()
        sys.modules.update(self.modules)
        try:
            if begin is not None:
                self.steps = begin()
            self.waiting = next(self.steps)
        except StopIteration as end:
            self.done, self.result, self.waiting = True, pickle.dumps(end.value), None
        finally:
            self.modules = self.finder.take()
            self._swap()

    def where(self) -> str:
        """The line of the learner's file that is waiting."""
        found, steps = "", self.steps
        while steps is not None:
            frame = getattr(steps, "gi_frame", None)
            if frame is not None and frame.f_code.co_filename.startswith(self.finder.folders):
                name = os.path.relpath(frame.f_code.co_filename, self.finder.folders[0])
                found = f" ({name}, line {frame.f_lineno})"
            steps = getattr(steps, "gi_yieldfrom", None)
        return found


def _without_ours(tb: TracebackType | None) -> TracebackType | None:
    """A traceback with only the frames that would be there without the turns."""
    frames = []
    while tb is not None:
        if not tb.tb_frame.f_code.co_filename.endswith(_INTERNAL):
            frames.append(tb)
        tb = tb.tb_next
    out = None
    for kept in reversed(frames):
        out = TracebackType(out, kept.tb_frame, kept.tb_lasti, kept.tb_lineno)
    return out


def _home(fn: Any) -> tuple[str, str]:
    """The folder and module that a rank imports ``fn`` from. A file that was
    run, not imported, calls itself ``__main__``, so the name comes from its
    path."""
    if isinstance(fn, FunctionType) and fn.__qualname__ == fn.__name__ != "<lambda>":
        path, workspace = os.path.abspath(fn.__code__.co_filename), os.environ.get("HOME", "/workspace")
        if os.path.exists(path):
            root = workspace if path.startswith(workspace + os.sep) else None
            name = os.path.relpath(path, root)[:-3].replace(os.sep, ".") if root else fn.__module__
            if name != "__main__":
                return os.path.dirname(path), name
    raise ValueError(f"launch needs a function defined at the top level of a file, such as m08/collectives.py, "
                     f"because each rank imports it fresh; got {getattr(fn, '__qualname__', fn)!r}")


def launch(fn: Callable[..., Any], world_size: int, args: Sequence[Any] = (), timeout: float = 120,
           threads: int = 1) -> list[Any]:
    """Run ``fn(rank, world_size, *args)`` on ``world_size`` ranks and return
    their results by rank. Raises RuntimeError with the first failing rank's
    traceback."""
    from torch._steps import call
    from torch.distributed import World

    folder, module = _home(fn)
    if world_size < 1:
        raise ValueError(f"world_size must be at least 1, not {world_size}")
    finder = _Finder(list(dict.fromkeys([os.environ.get("HOME", "/workspace"), folder])))
    sent = pickle.dumps(tuple(args))
    world = World(world_size)
    ranks = [_Rank(world, r, finder) for r in range(world_size)]

    def begin(rank: int) -> Callable[[], Any]:
        def steps() -> Any:
            mine = getattr(importlib.import_module(module), fn.__name__)
            return call(mine, rank, world_size, *pickle.loads(sent))
        return steps

    before = finder.take()
    sys.meta_path.insert(0, finder)
    try:
        moved = True
        while not all(r.done for r in ranks):
            if not moved:
                raise RuntimeError(_stuck(ranks))
            moved = False
            for r in ranks:
                if r.done:
                    continue
                posted, first = world.posted, r.steps is None
                try:
                    r.turn(begin(r.rank) if first else None)
                except BaseException as exc:
                    if not isinstance(exc, Exception):
                        raise
                    exc.__traceback__ = _without_ours(exc.__traceback__)
                    text = "".join(traceback.format_exception_only(exc)).strip()
                    failure = RuntimeError(f"rank {r.rank} failed: {text}")
                    failure.started_by = exc   # the runner points the editor there
                    raise failure from exc
                # Only a new message or receive can set another rank free.
                moved |= first or world.posted != posted
    finally:
        for r in ranks:
            if r.steps is not None and not r.done:
                r.steps.close()
        sys.meta_path.remove(finder)
        finder.take()
        sys.modules.update(before)
        network.sent, network.seconds = list(world.sent), max(world.clock)
    return [pickle.loads(r.result) for r in ranks]


def _stuck(ranks: list[_Rank]) -> str:
    lines = [f"  {r.waiting}{r.where()}" if not r.done else f"  rank {r.rank} has returned" for r in ranks]
    return "deadlock: no rank can go on\n" + "\n".join(lines)
