"""One way out: JSON events to whoever set ``sink`` (the worker, a test)."""

from __future__ import annotations

import io
import json
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

# A runaway print loop shouldn't fill the phone's memory.
MAX_STREAM = 400_000

sink: Callable[[str], None] = print
_muted = False


def emit(event: dict[str, Any]) -> None:
    if not _muted:
        sink(json.dumps(event, separators=(",", ":"), ensure_ascii=False))


@contextmanager
def muted() -> Iterator[None]:
    """Nothing goes out, for code that only runs for the names it defines."""
    global _muted
    sys.stdout.flush()
    before, _muted = _muted, True
    try:
        yield
        sys.stdout.flush()
    finally:
        _muted = before


class Stream(io.TextIOBase):
    """stdout or stderr as events, batched so a chatty loop stays cheap."""

    def __init__(self, name: str, every: float = 0.05) -> None:
        self.name = name
        self._every = every
        self._parts: list[str] = []
        self._last = 0.0
        self._sent = 0

    def writable(self) -> bool:
        return True

    def isatty(self) -> bool:
        return False

    def write(self, text: str) -> int:
        if not isinstance(text, str):
            raise TypeError(f"write() argument must be str, not {type(text).__name__}")
        if self._sent < MAX_STREAM:
            self._parts.append(text)
            self._sent += len(text)
            if self._sent >= MAX_STREAM:
                self._parts.append("\n… output cut here\n")
        if time.monotonic() - self._last >= self._every:
            self.flush()
        return len(text)

    def flush(self) -> None:
        if self._parts:
            text = "".join(self._parts)
            self._parts.clear()
            emit({"type": "stream", "name": self.name, "text": text})
        self._last = time.monotonic()
