"""The Python half of the page's worker: runs the learner's files and
snippets, runs a lesson's hidden tests and answers completion requests.

It plays the part of the Mac app's sidecar and Jupyter kernel, in one
interpreter. Everything it has to say goes out through ``events.emit``.
"""

from .checks import check
from .completion import complete
from .session import execute, rerun, run_file, run_snippet

__all__ = ["check", "complete", "execute", "rerun", "run_file", "run_snippet"]
