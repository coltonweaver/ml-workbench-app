"""Editor completions and call signatures.

The Mac app asks Jedi, which is too big and slow to start for a page. This
looks at two things instead: the syntax tree of what's being typed (names in
scope, the learner's own classes) and the real objects behind its imports,
which are already loaded. Nothing of the learner's runs for a completion.
"""

from __future__ import annotations

import ast
import builtins
import importlib
import inspect
import keyword
import os
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

WORKSPACE = "/workspace"
MAX_COMPLETIONS = 40
DOC_CHARS = 400
# Only these are imported for a completion. Anything else has to be loaded
# already; importing is running code.
SAFE = {"collections", "contextlib", "copy", "dataclasses", "functools", "itertools", "json", "math",
        "numpy", "random", "re", "statistics", "time", "torch", "typing", "workbench"}

_last_good: dict[str | None, ast.Module] = {}


# ---- what a name can stand for ---------------------------------------------

@dataclass
class Real:
    """An object that exists: a module, a NumPy function, a builtin."""
    value: Any


@dataclass
class Instance:
    """Something made by calling a class or a function."""
    of: Any  # a Real class or a Class


@dataclass
class Function:
    """A function in the learner's code."""
    node: ast.FunctionDef | ast.AsyncFunctionDef
    method: bool = False


@dataclass
class Class:
    """A class in the learner's code."""
    node: ast.ClassDef
    home: "Source"


@dataclass
class Source:
    """One of the learner's files, read but never run."""
    tree: ast.Module
    names: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.names = {name: value for name, value in _bindings(self.tree.body)}

    def get(self, name: str) -> Any:
        return resolve(self.names[name], self, {}) if name in self.names else None


# ---- reading code ----------------------------------------------------------

def _bindings(body: list[ast.stmt]) -> Iterator[tuple[str, Any]]:
    """(name, what defines it) for a block, nested blocks included but not
    nested functions and classes."""
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield node.name, node
        elif isinstance(node, ast.Import):
            for alias in node.names:
                yield (alias.asname or alias.name.split(".")[0],
                       ("module", alias.name if alias.asname else alias.name.split(".")[0]))
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    yield from ((n, ("from", node.module, n)) for n in _public(node.module or ""))
                else:
                    yield alias.asname or alias.name, ("from", node.module or "", alias.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    yield target.id, node.value
                else:
                    yield from ((n, None) for n in _targets(target))
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            yield from ((n, None) for n in _targets(node.target))
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    yield from ((n, None) for n in _targets(item.optional_vars))
        for part in ("body", "orelse", "finalbody"):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                yield from _bindings([s for s in getattr(node, part, []) if isinstance(s, ast.stmt)])
        for handler in getattr(node, "handlers", []):
            yield from _bindings(handler.body)


def _targets(target: ast.expr) -> Iterator[str]:
    for node in ast.walk(target):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            yield node.id


def _public(module: str) -> list[str]:
    found = _module(module)
    if isinstance(found, Real):
        return list(getattr(found.value, "__all__", None) or [n for n in dir(found.value) if n[0] != "_"])
    return [n for n in found.names if n[0] != "_"] if isinstance(found, Source) else []


def _module(name: str) -> Real | Source | None:
    path = os.path.join(WORKSPACE, *name.split(".")) + ".py"
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            text = f.read()
        try:
            return Source(ast.parse(text))
        except SyntaxError:
            return None
    if name not in sys.modules and name.split(".")[0] in SAFE:
        try:
            importlib.import_module(name)
        except ImportError:
            return None
    return Real(sys.modules[name]) if name in sys.modules else None


def parse(source: str, line: int, path: str | None) -> ast.Module:
    """The tree of code that's still being typed: without the current line if
    that's what doesn't parse, else as it was when it last did."""
    lines = source.split("\n")
    here = lines[line - 1] if line <= len(lines) else ""
    indent = here[:len(here) - len(here.lstrip())]
    for attempt in (lines, [*lines[:line - 1], indent + "pass", *lines[line:]]):
        try:
            tree = ast.parse("\n".join(attempt))
        except (SyntaxError, ValueError):
            continue
        _last_good[path] = tree
        return tree
    return _last_good.get(path) or ast.Module([], [])


# ---- from expressions to objects -------------------------------------------

def resolve(definition: Any, home: Source, scope: dict[str, Any], depth: int = 0) -> Any:
    """What a binding or an expression stands for, or None if that would take
    running it."""
    if definition is None or depth > 12:
        return None
    if isinstance(definition, (Real, Instance, Function, Class, Source)):
        return definition
    if isinstance(definition, tuple):
        if definition[0] == "self":
            return resolve(definition[1], definition[2], {}, depth + 1)
        if definition[0] == "module":
            return _module(definition[1])
        module = _module(definition[1])
        if module is not None and (found := member(module, definition[2], depth + 1)) is not None:
            return found
        return _module(f"{definition[1]}.{definition[2]}")
    if isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return Function(definition)
    if isinstance(definition, ast.ClassDef):
        return Class(definition, home)
    if isinstance(definition, ast.Name):
        if definition.id in scope:
            inner = {k: v for k, v in scope.items() if k != definition.id}
            return resolve(scope[definition.id], home, inner, depth + 1)
        if definition.id in home.names:
            return resolve(home.names[definition.id], home, {}, depth + 1)
        return Real(getattr(builtins, definition.id)) if hasattr(builtins, definition.id) else None
    if isinstance(definition, ast.Attribute):
        base = resolve(definition.value, home, scope, depth + 1)
        return member(base, definition.attr, depth + 1)
    if isinstance(definition, ast.Call):
        return _result(resolve(definition.func, home, scope, depth + 1))
    if isinstance(definition, ast.Constant):
        return Instance(Real(type(definition.value)))
    for kind, made in ((ast.List, list), (ast.ListComp, list), (ast.Dict, dict), (ast.DictComp, dict),
                       (ast.Set, set), (ast.Tuple, tuple), (ast.JoinedStr, str)):
        if isinstance(definition, kind):
            return Instance(Real(made))
    if isinstance(definition, ast.BinOp):  # arrays and tensors stay what they are
        left = resolve(definition.left, home, scope, depth + 1)
        right = resolve(definition.right, home, scope, depth + 1)
        return next((s for s in (left, right) if isinstance(s, Instance) and _is_array(s)), left or right)
    if isinstance(definition, ast.Subscript):
        base = resolve(definition.value, home, scope, depth + 1)
        return base if isinstance(base, Instance) and _is_array(base) else None
    return None


def _is_array(thing: Instance) -> bool:
    return isinstance(thing.of, Class) or getattr(thing.of, "value", None) in _array_types()


def _array_types() -> list[type]:
    out: list[type] = []
    if "numpy" in sys.modules:
        out.append(sys.modules["numpy"].ndarray)
    if "torch" in sys.modules:
        out.append(sys.modules["torch"].Tensor)
    return out


def _result(called: Any) -> Any:
    """What calling this gives. NumPy's and torch's functions nearly all
    return arrays, and a guess is worth more here than nothing."""
    if isinstance(called, Class) or (isinstance(called, Real) and isinstance(called.value, type)):
        return Instance(called)
    if isinstance(called, Real) and callable(called.value):
        home = (getattr(called.value, "__module__", None) or type(called.value).__module__ or "").split(".")[0]
        owner = getattr(called.value, "__objclass__", None)
        for array in _array_types():
            if owner is array or home == array.__module__.split(".")[0]:
                return Instance(Real(array))
    return None


def member(thing: Any, name: str, depth: int = 0) -> Any:
    if isinstance(thing, Source):
        return resolve(thing.names[name], thing, {}, depth + 1) if name in thing.names else None
    if isinstance(thing, Real):
        try:
            return Real(inspect.getattr_static(thing.value, name)
                        if isinstance(thing.value, type) else getattr(thing.value, name))
        except (AttributeError, ImportError):  # NumPy loads some parts when asked, and not all came along
            return None
    if isinstance(thing, (Class, Instance)):
        found = _class_members(thing.of if isinstance(thing, Instance) else thing, isinstance(thing, Instance))
        value = found.get(name)
        return resolve(value, value[2], {}, depth + 1) if isinstance(value, tuple) else value
    return None


def _class_members(cls: Any, instance: bool, depth: int = 0) -> dict[str, Any]:
    """Name to what it stands for, own names before inherited ones."""
    if isinstance(cls, Real):
        out = {}
        for name in dir(cls.value):
            try:
                out[name] = Real(inspect.getattr_static(cls.value, name))
            except AttributeError:
                continue
        return out
    if not isinstance(cls, Class) or depth > 6:
        return {}
    out: dict[str, Any] = {}
    for node in cls.node.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out[node.name] = Function(node, method=instance)
            me = node.args.args[0].arg if node.args.args else None
            for inner in ast.walk(node) if instance and me else ():
                for target in getattr(inner, "targets", None) or [getattr(inner, "target", None)]:
                    for part in ast.walk(target) if target is not None else ():
                        if (isinstance(part, ast.Attribute) and isinstance(part.value, ast.Name)
                                and part.value.id == me and isinstance(part.ctx, ast.Store)):
                            value = inner.value if part is target and isinstance(inner, ast.Assign) else None
                            out.setdefault(part.attr, ("self", value, cls.home))
        else:
            for name, value in _bindings([node]):
                out[name] = resolve(value, cls.home, {}) or ("self", None, cls.home)
    for base in cls.node.bases:
        for name, value in _class_members(resolve(base, cls.home, {}), instance, depth + 1).items():
            out.setdefault(name, value)
    return out


# ---- where the cursor is ---------------------------------------------------

def _scope(tree: ast.Module, home: Source, line: int) -> dict[str, Any]:
    """The local names of the functions around ``line``, inner ones last."""
    out: dict[str, Any] = {}

    def visit(body: list[ast.stmt], cls: ast.ClassDef | None) -> None:
        for node in body:
            if not node.lineno <= line <= max(node.end_lineno or node.lineno, _block_end(body, node)):
                continue
            if isinstance(node, ast.ClassDef):
                visit(node.body, node)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = node.args
                names = [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]
                for i, arg in enumerate(a for a in names if a is not None):
                    out[arg.arg] = Instance(Class(cls, home)) if cls and i == 0 else _annotated(arg)
                out.update(_bindings(node.body))
                visit(node.body, None)
            else:
                for part in ("body", "orelse", "finalbody"):
                    visit([s for s in getattr(node, part, []) if isinstance(s, ast.stmt)], cls)

    def _block_end(body: list[ast.stmt], node: ast.stmt) -> int:
        """Blank lines after a block still belong to it while typing."""
        after = body[body.index(node) + 1:]
        return after[0].lineno - 1 if after else 1 << 30

    def _annotated(arg: ast.arg) -> Any:
        return ast.Call(arg.annotation, [], []) if isinstance(arg.annotation, (ast.Name, ast.Attribute)) else None

    visit(tree.body, None)
    return out


_CHAIN = re.compile(r"(?:[A-Za-z_]\w*\s*\.\s*)*[A-Za-z_]?\w*$")


def _code_only(text: str) -> str | None:
    """The line up to the cursor with strings blanked, or None if the cursor
    is inside a string or a comment."""
    out, quote, i = [], None, 0
    while i < len(text):
        c = text[i]
        if quote:
            if c == "\\":
                out.append("  ")
                i += 2
                continue
            if text.startswith(quote, i):
                out.append(quote)
                i += len(quote)
                quote = None
                continue
            out.append(" ")
        elif c in "\"'":
            quote = c * 3 if text.startswith(c * 3, i) else c
            out.append(quote)
            i += len(quote)
            continue
        elif c == "#":
            return None
        else:
            out.append(c)
        i += 1
    return None if quote else "".join(out)


# ---- the two answers -------------------------------------------------------

def complete(source: str, line: int, column: int, path: str | None = None,
             namespace: dict[str, Any] | None = None) -> dict[str, Any]:
    """Completions at ``line`` (from 1) and ``column`` (from 0), and the
    signature of the call around it. ``namespace`` holds the live names of a
    scratch cell."""
    lines = source.split("\n")
    line = max(1, min(line, len(lines)))
    text = _code_only(lines[line - 1][:column])
    if text is None:
        return {"completions": [], "signatures": []}
    tree = parse(source, line, path)
    home = Source(tree)
    for name, value in (namespace or {}).items():
        home.names.setdefault(name, Real(value))
    scope = _scope(tree, home, line)
    return {"completions": _completions(text, tree, home, scope),
            "signatures": _signatures(lines, line, column, home, scope)}


def _completions(text: str, tree: ast.Module, home: Source, scope: dict[str, Any]) -> list[dict[str, Any]]:
    typed = re.search(r"\w*$", text).group()
    before = text[:len(text) - len(typed)].rstrip()
    imported = re.match(r"\s*from\s+([\w.]+)\s+import\b", text)
    if re.match(r"\s*(?:def|class|import|from|as)$", before) and not imported:
        found: dict[str, Any] = {}
    elif imported:
        module = _module(imported[1])
        found = {n: member(module, n) for n in _public(imported[1])}
    elif before.endswith("."):
        chain = _CHAIN.search(before[:-1])
        owner = _expression(chain.group() if chain else "", before[:-1], home, scope)
        found = _members(owner) or _seen_attributes(tree, chain.group() if chain else "")
    elif not typed:
        return []
    else:
        found = {**dict.fromkeys(keyword.kwlist), **{n: Real(getattr(builtins, n)) for n in dir(builtins)},
                 **home.names, **scope}
    names = [n for n in found if n.startswith(typed) and n != typed]
    if not typed.startswith("_"):
        names = [n for n in names if not n.startswith("_")]
    if not names and len(typed) > 1:  # forgive capitals
        names = [n for n in found if n.lower().startswith(typed.lower()) and n != typed and n[0] != "_"]
    # The learner's own names first, then what they imported, then the rest.
    names.sort(key=lambda n: (n not in scope, n not in home.names, keyword.iskeyword(n), n.lower()))
    return [_describe(n, found[n], typed, home, scope, detailed=i < 8)
            for i, n in enumerate(names[:MAX_COMPLETIONS])]


def _expression(chain: str, before: str, home: Source, scope: dict[str, Any]) -> Any:
    """The object left of a dot: a name chain, or a call or string before it."""
    if chain:
        try:
            return resolve(ast.parse(chain.strip(), mode="eval").body, home, scope)
        except SyntaxError:
            return None
    for start in range(len(before)):  # the longest suffix that is an expression
        if start and (before[start - 1].isalnum() or before[start - 1] in "_."):
            continue
        try:
            return resolve(ast.parse(before[start:].strip(), mode="eval").body, home, scope)
        except (SyntaxError, ValueError):
            continue
    return None


def _members(thing: Any) -> dict[str, Any]:
    if isinstance(thing, Source):
        return {n: member(thing, n) for n in thing.names}
    if isinstance(thing, Real) and not isinstance(thing.value, type):
        return {n: found for n in dir(thing.value) if (found := member(thing, n)) is not None}
    if isinstance(thing, Instance):
        return _class_members(thing.of, True)
    if isinstance(thing, (Real, Class)):
        return _class_members(thing, False)
    return {}


def _seen_attributes(tree: ast.Module, chain: str) -> dict[str, Any]:
    """For a parameter nobody can know the type of: what the file already
    asks it for, then what it asks others for."""
    same, other = {}, {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            (same if ast.unparse(node.value) == chain else other)[node.attr] = None
    return {**same, **other}


def _describe(name: str, value: Any, typed: str, home: Source, scope: dict[str, Any],
              detailed: bool) -> dict[str, Any]:
    out = {"name": name, "complete": name[len(typed):], "type": "name", "signature": None, "doc": None}
    if keyword.iskeyword(name):
        out["type"] = "keyword"
        return out
    if not isinstance(value, (Real, Instance, Function, Class, Source)):
        value = resolve(value, home, scope)
    if isinstance(value, Class) or (isinstance(value, Real) and isinstance(value.value, type)):
        out["type"] = "class"
    elif isinstance(value, Source) or (isinstance(value, Real) and inspect.ismodule(value.value)):
        out["type"] = "module"
    elif isinstance(value, Function) or (isinstance(value, Real) and callable(_unwrapped(value.value))):
        out["type"] = "function"
    if detailed and out["type"] in ("function", "class"):
        params, out["doc"] = _call_shape(value)
        if params is not None:
            out["signature"] = f"{name}({', '.join(params)})"
    return out


def _unwrapped(value: Any) -> Any:
    return value.__func__ if isinstance(value, (staticmethod, classmethod)) else value


def _call_shape(thing: Any) -> tuple[list[str] | None, str | None]:
    """(parameters as written, first paragraph of the docs)."""
    if isinstance(thing, Class):
        init = _class_members(thing, True).get("__init__")
        params = _call_shape(init)[0] if init else []
        return params, _paragraph(ast.get_docstring(thing.node))
    if isinstance(thing, Function):
        params = _written(thing.node.args)
        return params[1:] if thing.method else params, _paragraph(ast.get_docstring(thing.node))
    if isinstance(thing, Real):
        value = _unwrapped(thing.value)
        if not callable(value):
            return None, None
        doc = inspect.getdoc(value) or ""
        try:
            params = [str(p).split(":")[0] if p.annotation is not p.empty and p.default is p.empty
                      else _without_annotation(p) for p in inspect.signature(value).parameters.values()]
            if params and params[0] == "self" and not isinstance(thing.value, type):
                params = params[1:]
        except (TypeError, ValueError):
            # NumPy's compiled functions say it on the first line of their docs.
            first = re.match(r"\s*[\w.]+\((.*?)\)\s*(?:->.*)?\n", doc)
            params = _split(first[1]) if first else None
        doc = re.sub(r"\A\s*[\w.]+\(.*?\)[^\n]*\n+", "", doc)
        return params, _paragraph(doc)
    return None, None


def _without_annotation(p: inspect.Parameter) -> str:
    return str(p.replace(annotation=p.empty))


def _written(args: ast.arguments) -> list[str]:
    plain = [a.arg for a in [*args.posonlyargs, *args.args]]
    defaults = [None] * (len(plain) - len(args.defaults)) + [ast.unparse(d) for d in args.defaults]
    out = [n if d is None else f"{n}={d}" for n, d in zip(plain, defaults)]
    if args.vararg:
        out.append("*" + args.vararg.arg)
    elif args.kwonlyargs:
        out.append("*")
    out += [a.arg if d is None else f"{a.arg}={ast.unparse(d)}" for a, d in zip(args.kwonlyargs, args.kw_defaults)]
    if args.kwarg:
        out.append("**" + args.kwarg.arg)
    return out


def _split(text: str) -> list[str]:
    """Splits "a, b=(1, 2), *" at its own commas."""
    out, depth, part = [], 0, ""
    for c in text:
        depth += (c in "([{") - (c in ")]}")
        if c == "," and depth == 0:
            out.append(part.strip())
            part = ""
        else:
            part += c
    return [p for p in [*out, part.strip()] if p]


def _paragraph(doc: str | None) -> str | None:
    first = " ".join((doc or "").strip().split("\n\n", 1)[0].split())
    return (first[:DOC_CHARS] + "…" if len(first) > DOC_CHARS else first) or None


def _signatures(lines: list[str], line: int, column: int, home: Source, scope: dict[str, Any]) -> list[dict[str, Any]]:
    """The innermost call the cursor is in, looking back a few lines."""
    text = ""
    for i in range(line - 1, max(-1, line - 12), -1):
        part = _code_only(lines[i][:column] if i == line - 1 else lines[i])
        text = (part if part is not None else re.sub(r"#.*", "", lines[i])) + ("\n" + text if text else "")
        depth, index, at = 0, 0, len(text)
        while at > 0:
            at -= 1
            c = text[at]
            if c in ")]}":
                depth += 1
            elif c in "([{":
                if depth == 0:
                    break
                depth -= 1
            elif c == "," and depth == 0:
                index += 1
        else:
            continue
        if text[at] != "(":
            return []
        chain = _CHAIN.search(text[:at]).group().strip()
        if not chain or re.search(r"\bdef\s+\w*$|\bclass\s+\w*$", text[:at]) or keyword.iskeyword(chain):
            return []
        thing = _expression(chain, chain, home, scope)
        params, doc = _call_shape(thing)
        if params is None:
            return []
        argument = _argument(text[at + 1:])
        named = [p.split("=")[0].strip("* ") for p in params]
        if argument in named:
            index = named.index(argument)
        else:
            star = next((k for k, p in enumerate(params) if p.startswith("*")), None)
            index = min(index, star if star is not None else len(params) - 1)
        return [{"name": chain.split(".")[-1], "params": params, "index": max(index, 0), "doc": doc}]
    return []


def _argument(text: str) -> str | None:
    """The keyword of the argument being typed, if it has one."""
    parts = _split(text)
    found = re.match(r"(\w+)\s*=(?!=)", parts[-1]) if parts and not text.rstrip().endswith(",") else None
    return found[1] if found else None
