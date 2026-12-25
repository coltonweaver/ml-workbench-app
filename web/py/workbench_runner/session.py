"""Running code: the learner's file, a snippet from a lesson, a scratch cell.

Everything runs in one namespace, like a notebook. A file runs with fresh
copies of the learner's modules, so an edit to ``m01/engine.py`` is picked up
by everything that imports it.

The lessons' examples build on each other: 2.7 trains on the ``words`` that 2.1
loaded. A page gets closed and reopened, so nothing can count on what an
earlier lesson left behind. Each lesson therefore has a setup, which brings
back the names its examples need, and an example that needs an earlier one of
the same lesson runs that first.
"""

from __future__ import annotations

import ast
import builtins
import linecache
import os
import symtable
import sys
import traceback
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from types import CodeType, ModuleType, TracebackType
from typing import Any

import numpy as np

from .events import Stream, emit, muted

WORKSPACE = "/workspace"
LONG = 200  # a list with more items is shown in brief

namespace: dict[str, Any] = {}
# Which file the namespace holds, whether files changed since, and which
# lesson's setup has run.
_loaded: str | None = None
_stale = True
_prepared: str | None = None


def columns(count: int) -> None:
    """How many characters fit across the page, for whatever prints a table of
    numbers. A width the learner sets lasts until the page's own changes."""
    if os.environ.get("COLUMNS") == str(count):
        return
    os.environ["COLUMNS"] = str(count)  # torch looks here when it's imported
    np.set_printoptions(linewidth=count)
    if torch := sys.modules.get("torch"):
        torch.set_printoptions(linewidth=count)


def changed() -> None:
    """The page wrote a file."""
    global _stale
    _stale = True


def reset() -> None:
    """Back to an empty namespace, as after a restart."""
    global _loaded, _stale, _prepared
    namespace.clear()
    take_learner_modules()
    _loaded, _stale, _prepared = None, True, None


def _is_learner_module(name: str, module: ModuleType | None) -> bool:
    file = getattr(module, "__file__", None)
    return bool(file) and os.path.abspath(file).startswith(WORKSPACE + os.sep)


def take_learner_modules() -> dict[str, ModuleType]:
    """Forget every module loaded from the workspace; returns them."""
    taken = {n: m for n, m in list(sys.modules.items()) if _is_learner_module(n, m)}
    for name in taken:
        del sys.modules[name]
    linecache.clearcache()
    return taken


@contextmanager
def streams() -> Iterator[None]:
    saved = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = Stream("stdout"), Stream("stderr")
    try:
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        sys.stdout, sys.stderr = saved


def _frames(tb: TracebackType | None, tests: str | None) -> TracebackType | None:
    """The traceback without what called the learner's code: this package, or
    pytest up to its first frame in the folder ``tests``."""
    here = os.path.dirname(os.path.abspath(__file__))
    while tb is not None:
        file = os.path.abspath(tb.tb_frame.f_code.co_filename)
        if file.startswith((WORKSPACE, tests)) if tests else os.path.dirname(file) != here:
            break
        tb = tb.tb_next
    return tb


def described(exc: BaseException, tests: str | None = None) -> dict[str, Any]:
    """An error as the page shows it."""
    lines = traceback.format_exception(type(exc), exc, _frames(exc.__traceback__, tests))
    text = "".join(lines).replace(WORKSPACE + os.sep, "")
    name, message = type(exc).__name__, str(exc).replace(WORKSPACE + os.sep, "")
    # Where to put the cursor: the deepest frame in the learner's own files. An
    # error in a rank of ``launch`` happened inside that rank.
    where = None
    exc = getattr(exc, "started_by", exc)
    for frame in traceback.extract_tb(exc.__traceback__):
        if frame.filename.startswith(WORKSPACE + os.sep):
            where = {"file": frame.filename[len(WORKSPACE) + 1:], "line": frame.lineno}
    if isinstance(exc, SyntaxError) and (exc.filename or "").startswith(WORKSPACE + os.sep):
        where = {"file": exc.filename[len(WORKSPACE) + 1:], "line": exc.lineno}
    return {"type": "error", "ename": name, "evalue": message, "traceback": text, "where": where}


def _guarded(run: Any) -> str:
    with streams():
        try:
            run()
        except SystemExit:
            return "ok"
        except BaseException as exc:  # noqa: BLE001 - shown to the learner
            sys.stdout.flush()
            emit(described(exc))
            return "error"
    return "ok"


def _load(path: str) -> None:
    """Run the learner's file in the namespace."""
    global _loaded, _stale
    full = os.path.join(WORKSPACE, path)
    take_learner_modules()
    # Names stay available to snippets even if a later line of the file fails.
    namespace.update({"__name__": "__main__", "__file__": full, "__builtins__": builtins})
    _loaded, _stale = None, True
    with open(full, encoding="utf-8") as f:
        source = f.read()
    exec(compile(source, full, "exec"), namespace)
    _loaded, _stale = path, False


def run_file(path: str) -> str:
    return _guarded(lambda: _load(path))


def _brief(values: list[Any]) -> str:
    """The start and end of a long list: nobody reads 1,500 losses."""
    parts = [*map(repr, values[:4]), "…", repr(values[-1])]
    return f"[{', '.join(parts)}]  ({len(values):,} items)"


def _show(value: Any, label: str | None) -> None:
    import workbench
    if value is None or isinstance(value, workbench.Handle):  # a handle is already on screen
        return
    builtins._ = value
    try:
        text = _brief(value) if isinstance(value, list) and len(value) > LONG else repr(value)
    except Exception as exc:  # noqa: BLE001 - a broken __repr__ is the learner's to see
        text = f"<{type(value).__name__}: its repr failed with {type(exc).__name__}: {exc}>"
    if len(text) > 20_000:
        text = text[:20_000] + " …"
    sys.stdout.flush()
    emit({"type": "result", "text": text, "label": label})


def _cell(source: str, name: str) -> list[tuple[CodeType, bool, str]]:
    """One code object per top-level statement, and whether it's an
    expression whose value should be shown."""
    # Each cell gets its own file name, so tracebacks can quote its lines.
    linecache.cache[name] = (len(source), None, source.splitlines(True), name)
    out = []
    for node in ast.parse(source, name).body:
        shown = isinstance(node, ast.Expr)
        tree: ast.AST = ast.Expression(node.value) if shown else ast.Module([node], [])
        out.append((compile(tree, name, "eval" if shown else "exec"), shown,
                    ast.get_source_segment(source, node) or ""))
    return out


def _run_cell(source: str, name: str, show: bool = True) -> None:
    for code, shown, text in _cell(source, name):
        value = eval(code, namespace)  # noqa: S307 - it's the learner's code
        if shown and show:
            _show(value, text)


def _names(source: str) -> tuple[set[str], set[str]]:
    """The global names a piece of code reads, and the ones it defines."""
    table = symtable.symtable(source, "<names>", "exec")
    reads, defines = set(), set()
    tables = [table]
    while tables:
        t = tables.pop()
        tables += t.get_children()
        for symbol in t.get_symbols():
            if t is table and (symbol.is_assigned() or symbol.is_imported() or symbol.is_namespace()):
                defines.add(symbol.get_name())
            if symbol.is_referenced() and (t is table or symbol.is_global()):
                reads.add(symbol.get_name())
    return reads, defines


def _earlier(source: str, before: list[str]) -> list[str]:
    """The earlier examples that define something ``source`` needs and the
    namespace doesn't have."""
    wanted = {n for n in _names(source)[0] if n not in namespace and not hasattr(builtins, n)}
    out: list[str] = []
    for example in reversed(before):
        try:
            reads, defines = _names(example)
        except SyntaxError:
            continue
        if wanted & defines:
            out.insert(0, example)
            wanted -= defines
            wanted |= {n for n in reads if n not in namespace and not hasattr(builtins, n)}
    return out


def _prepare(path: str | None, lesson: str | None, setup: str | None) -> None:
    global _prepared
    if not namespace:
        namespace.update({"__name__": "__main__", "__builtins__": builtins})
    if path and (_stale or _loaded != path):
        _load(path)
    if lesson and lesson != _prepared:
        if setup:
            _run_cell(setup, "<setup>", show=False)
        _prepared = lesson


def execute(source: str, path: str | None = None, lesson: str | None = None,
            setup: str | None = None) -> str:
    """Run a scratch cell, showing the value of each expression."""
    def run() -> None:
        _prepare(path, lesson, setup)
        _run_cell(source, "<scratch>")
    return _guarded(run)


def run_snippet(source: str, path: str | None = None, lesson: str | None = None,
                setup: str | None = None, before: Iterable[str] = ()) -> str:
    """A lesson's example. ``before`` is the lesson's earlier ones."""
    def run() -> None:
        _prepare(path, lesson, setup)
        with muted():
            for example in _earlier(source, list(before)):
                _run_cell(example, "<earlier example>")
        _run_cell(source, "<example>")
    return _guarded(run)


def rerun(callback: str, prompt: str) -> str:
    """An instrument asked for its function again, on new text."""
    import workbench
    return _guarded(lambda: workbench.rerun(callback, prompt))
