"""Functions that can stop halfway and wait.

A browser tab gives Python one thread and no processes, so the ranks of
torch.distributed take turns in one interpreter. A rank that waits for a
message has to pause in the middle of whatever it is doing, and generators
can do that. A function that may wait is written as one:

    @pausable
    def recv(tensor, src):
        while no_message():
            yield reason
        ...

Called normally it runs like any function, and fails if it would have to
wait. ``yield from call(recv, tensor, 0)`` lets it wait. ``workbench.dist``
rewrites the learner's own functions this way for ``launch``.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Generator
from types import BuiltinFunctionType, FunctionType, MethodType
from typing import Any

Steps = Generator[Any, None, Any]


def pausable(steps: Callable[..., Steps]) -> Callable[..., Any]:
    @functools.wraps(steps)
    def run(*args: Any, **kwargs: Any) -> Any:
        return finish(steps(*args, **kwargs))
    return with_steps(run, steps)


def with_steps(fn: Callable[..., Any], steps: Callable[..., Steps]) -> Callable[..., Any]:
    """Marks ``steps`` as the version of ``fn`` that can wait."""
    # functools.wraps copies attributes, so the mark says whose it is.
    fn.__steps__ = (fn, steps)
    return fn


def finish(running: Steps) -> Any:
    try:
        reason = next(running)
    except StopIteration as done:
        return done.value
    running.close()
    raise RuntimeError(
        f"{reason}, but this rank can't pause here. In the browser, ranks take turns, and one can only wait inside "
        "your own functions and methods: not in a lambda, a generator, or a function that a library calls for you.")


def steps_of(fn: Any) -> Callable[..., Steps] | None:
    """The version of ``fn`` that can wait, if it has one."""
    kind = type(fn)
    if kind is BuiltinFunctionType:
        return None
    if kind is FunctionType:
        owner, steps = fn.__dict__.get("__steps__", (None, None))
        return steps if owner is fn else None
    if kind is MethodType:
        steps = steps_of(fn.__func__)
        return steps and functools.partial(steps, fn.__self__)
    if isinstance(fn, type):
        if type(fn).__call__ is type.__call__ and steps_of(fn.__init__):
            return functools.partial(_construct, fn)
        return None
    if kind is functools.partial:
        steps = steps_of(fn.func)
        return steps and functools.partial(steps, *fn.args, **fn.keywords)
    called = getattr(kind, "__call__", None)
    steps = steps_of(called) if type(called) is FunctionType else None
    return steps and functools.partial(steps, fn)


def _construct(cls: type, *args: Any, **kwargs: Any) -> Steps:
    self = cls.__new__(cls) if cls.__new__ is object.__new__ else cls.__new__(cls, *args, **kwargs)
    if isinstance(self, cls):
        yield from steps_of(type(self).__init__)(self, *args, **kwargs)
    return self


def call(fn: Any, /, *args: Any, **kwargs: Any) -> Steps:
    steps = steps_of(fn)
    if steps is None:
        return fn(*args, **kwargs)
    return (yield from steps(*args, **kwargs))
