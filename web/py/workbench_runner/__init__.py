"""The Python half of the page's worker: runs the learner's files and
snippets, runs a lesson's hidden tests and answers completion requests.

It plays the part of the Mac app's sidecar and Jupyter kernel, in one
interpreter. Everything it has to say goes out through ``events.emit``.
"""

try:
    import wasm_loops  # noqa: F401 - swaps in NumPy's fast loops
except ImportError:
    pass  # not in a browser

from .checks import check
from .completion import complete
from .session import changed, columns, execute, rerun, reset, run_file, run_snippet

__all__ = ["changed", "check", "columns", "complete", "execute", "rerun", "reset", "run_file", "run_snippet"]
