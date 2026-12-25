"""Answers web/tests/state.mjs with the Mac app's own Python.

Reads one JSON case per line and writes one JSON result per line. A case is a
record, when the session started, and steps to take on it.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from workbench_sidecar import lessons, review  # noqa: E402
from workbench_sidecar.tutor import build_context  # noqa: E402

catalog = lessons.Catalog(str(ROOT / "content"))
for m in catalog.modules:
    for l in m.lessons:
        l.stub = None  # only the record matters here


def main() -> None:
    clock = [""]
    lessons._now = review._now = lambda: clock[0]
    for line in sys.stdin:
        case = json.loads(line)
        with tempfile.TemporaryDirectory() as ws:
            path = Path(ws) / "progress.json"
            path.write_text(json.dumps(case["progress"]))
            service = lessons.LessonService(catalog, ws)
            reviews = review.ReviewService(catalog, ws, review.parse_time(case["session"]))
            errors = []
            for step in case["steps"]:
                clock[0] = step["at"]
                try:
                    if step["do"] == "open":
                        service.open(step["lesson"])
                    elif step["do"] == "predict":
                        service.predict(step["lesson"], step["value"], step.get("confidence"))
                    elif step["do"] == "check":
                        service.record_check(step["lesson"], step["report"])
                    elif step["do"] == "answer":
                        queue = reviews.queue()
                        if queue:
                            options = queue[0]["options"]
                            value = step["value"] % len(options) if options else step["value"]
                            reviews.answer(queue[0]["id"], str(value))
                    errors.append(False)
                except lessons.ContentError:
                    errors.append(True)
            progress = lessons.Progress(ws)
            asked = case["asked"]
            detail = service.detail(asked["lesson"])
            context = build_context(lesson=detail, code=asked["code"], problem=asked["problem"],
                                    mistakes=progress.data["mistakes"], tensor=asked["tensor"])
            print(json.dumps({
                "lesson": {k: detail[k] for k in ("hook", "build", "explain", "predict")},
                "context": context,
                "progress": progress.data,
                "errors": errors,
                "queue": [[c["id"], c["mistakes"], c["last_message"], c["context"] is not None]
                          for c in reviews.queue(progress)],
                "score": reviews.score(progress),
            }))


if __name__ == "__main__":
    main()
