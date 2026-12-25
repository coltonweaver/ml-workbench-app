"""Runs a lesson's hidden tests with pytest.

The Mac app gives every check a fresh process. Here a check borrows the one
interpreter: the learner's modules are set aside and imported again, global
random state is put back to what a new process would have, and everything is
restored afterwards.
"""

from __future__ import annotations

import io
import os
import random
import sys
from contextlib import redirect_stderr, redirect_stdout
from typing import Any

from .session import WORKSPACE, described, take_learner_modules

# Plugins that need a terminal, a debugger or a cache folder.
_WITHOUT = ("cacheprovider", "debugging", "faulthandler", "pastebin", "junitxml", "doctest", "stepwise")


class _Collector:
    """Collects one record per test, like the sidecar's pytest plugin."""

    def __init__(self, folder: str) -> None:
        self.folder = folder
        self.tests: list[dict[str, Any]] = []
        self.error: dict[str, Any] | None = None

    def pytest_exception_interact(self, call: Any, report: Any) -> None:
        """The tests couldn't be loaded, so none of them ran: the learner's
        file has an error, or no longer has what they import from it."""
        if report.when == "collect":
            exc = call.excinfo.value
            self.error = described(exc.__cause__ or exc, self.folder)

    def pytest_runtest_logreport(self, report: Any) -> None:
        if report.when == "call":
            outcome = report.outcome
        elif report.skipped:
            outcome = "skipped"
        elif report.failed:
            outcome = "error"
        else:
            return
        self.tests.append({
            "nodeid": report.nodeid,
            "outcome": outcome,
            "duration": round(report.duration, 4),
            "message": None if report.passed else _message(report),
        })


def _message(report: Any) -> str | None:
    crash = getattr(report.longrepr, "reprcrash", None)
    if crash is not None:
        return crash.message
    if report.longrepr is not None:
        return str(report.longrepr).strip().splitlines()[-1]
    return None


def _fresh_random_state() -> list[Any]:
    """Seeds the global generators as a new process would; returns what puts
    the old state back."""
    import numpy as np
    restore: list[Any] = [lambda s=random.getstate(): random.setstate(s),
                          lambda s=np.random.get_state(): np.random.set_state(s)]
    random.seed()
    np.random.seed()
    torch = sys.modules.get("torch")
    if torch is not None:
        restore.append(lambda s=torch.get_rng_state(): torch.set_rng_state(s))
        torch.manual_seed(torch.random.DEFAULT_SEED)
    return restore


def check(tests: str) -> dict[str, Any]:
    """``tests`` is the path of a test file. Returns the same report as the
    sidecar's ``TestRun``."""
    import pytest

    folder = os.path.dirname(tests)
    collector = _Collector(folder)
    output = io.StringIO()
    saved_modules, saved_path = take_learner_modules(), list(sys.path)
    restore = _fresh_random_state()
    before = set(sys.modules)
    if WORKSPACE not in sys.path:
        sys.path.insert(0, WORKSPACE)
    try:
        with redirect_stdout(output), redirect_stderr(output):
            code = int(pytest.main(
                ["-q", "--no-header", "--rootdir", folder,
                 *(a for name in _WITHOUT for a in ("-p", f"no:{name}")), tests],
                plugins=[collector]))
    finally:
        take_learner_modules()
        for name in set(sys.modules) - before:
            if (getattr(sys.modules[name], "__file__", None) or "").startswith(folder + os.sep):
                del sys.modules[name]
        sys.modules.update(saved_modules)
        sys.path[:] = saved_path
        for undo in restore:
            undo()
    outcome = {0: "passed", 1: "failed", 5: "no_tests"}.get(code, "error")
    return {
        "outcome": outcome,
        "exit_code": code,
        "tests": collector.tests,
        "passed": sum(t["outcome"] == "passed" for t in collector.tests),
        "failed": sum(t["outcome"] in ("failed", "error") for t in collector.tests),
        "output": output.getvalue().replace(WORKSPACE + os.sep, ""),
        "error": collector.error,
    }
