"""Prints {lesson id: planted bugs} for tests/lessons.mjs."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from workbench_sidecar.lessons import Catalog  # noqa: E402

catalog = Catalog(str(ROOT / "content"))
print(json.dumps({l.id: l.mutants for m in catalog.modules for l in m.lessons}))
