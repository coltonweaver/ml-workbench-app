"""Running code: the learner's file, a snippet from a lesson, a scratch cell.

A file always runs with fresh copies of the learner's modules, so an edit to
``m01/engine.py`` is picked up by everything that imports it. Its globals stay
around as the namespace that snippets run in.
"""

from __future__ import annotations

import ast
import builtins
import linecache
import os
import sys
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from types import CodeType, ModuleType, TracebackType
from typing import Any

from .events import Stream, emit

WORKSPACE = "/workspace"

namespace: dict[str, Any] = {}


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


def _learner_frames(tb: TracebackType | None) -> TracebackType | None:
    """The traceback from the first frame that isn't this package's."""
    here = os.path.dirname(os.path.abspath(__file__))
    while tb is not None and os.path.dirname(os.path.abspath(tb.tb_frame.f_code.co_filename)) == here:
        tb = tb.tb_next
    return tb


def emit_error(exc: BaseException) -> None:
    tb = _learner_frames(exc.__traceback__)
    lines = traceback.format_exception(type(exc), exc, tb)
    text = "".join(lines).replace(WORKSPACE + os.sep, "")
    name, message = type(exc).__name__, str(exc)
    # Where to put the cursor: the deepest frame in the learner's own files. An
    # error in a rank of ``launch`` happened inside that rank.
    where = None
    exc = getattr(exc, "started_by", exc)
    for frame in traceback.extract_tb(exc.__traceback__):
        if frame.filename.startswith(WORKSPACE + os.sep):
            where = {"file": frame.filename[len(WORKSPACE) + 1:], "line": frame.lineno}
    if isinstance(exc, SyntaxError) and (exc.filename or "").startswith(WORKSPACE + os.sep):
        where = {"file": exc.filename[len(WORKSPACE) + 1:], "line": exc.lineno}
    emit({"type": "error", "ename": name, "evalue": message, "traceback": text, "where": where})


def _guarded(run: Any) -> str:
    with streams():
        try:
            run()
        except SystemExit:
            return "ok"
        except BaseException as exc:  # noqa: BLE001 - shown to the learner
            sys.stdout.flush()
            emit_error(exc)
            return "error"
    return "ok"


def _load(path: str) -> None:
    global namespace
    full = os.path.join(WORKSPACE, path)
    take_learner_modules()
    with open(full, encoding="utf-8") as f:
        source = f.read()
    fresh = {"__name__": "__main__", "__file__": full, "__builtins__": builtins}
    # Names stay available to snippets even if a later line of the file fails.
    namespace = fresh
    exec(compile(source, full, "exec"), fresh)


def run_file(path: str) -> str:
    return _guarded(lambda: _load(path))


def _show(value: Any, label: str | None) -> None:
    if value is None:
        return
    builtins._ = value
    try:
        text = repr(value)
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


def _run_cell(source: str, name: str = "<scratch>") -> None:
    if not namespace:
        namespace.update({"__name__": "__main__", "__builtins__": builtins})
    for code, shown, text in _cell(source, name):
        value = eval(code, namespace)  # noqa: S307 - it's the learner's code
        if shown:
            _show(value, text)


def execute(source: str) -> str:
    """Run a cell in the current namespace, showing each expression's value."""
    return _guarded(lambda: _run_cell(source))


def run_snippet(source: str, path: str | None) -> str:
    """A lesson's example: load the learner's file first so its names are
    there, quietly, then run the example against it."""
    def run() -> None:
        if path:
            _load(path)
        _run_cell(source, "<example>")
    return _guarded(run)


def rerun(callback: str, prompt: str) -> str:
    """An instrument asked for its function again, on new text."""
    import workbench
    return _guarded(lambda: workbench.rerun(callback, prompt))
