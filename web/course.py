"""Turns content/ and the Python packages into what the page loads.

    course/lessons.json   modules and lessons: front matter, Markdown, stubs
    course/tests.json     {lesson id: {file name: source}} hidden tests
    course/python.json    {path: source} for workbench, torch and the runner

Lesson text that only makes sense on the Mac (its GPU, separate processes, a
training run of several minutes) has a web wording in ``web/content``; see
``overrides`` below.
"""

from __future__ import annotations


import sys
from pathlib import Path
from typing import Any

import yaml

from runtime import write_json

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
CONTENT = ROOT / "content"

sys.path.insert(0, str(ROOT / "python"))
from workbench_sidecar.lessons import Catalog, Lesson, Module  # noqa: E402


def python_sources() -> dict[str, str]:
    """The course's ``workbench`` package with the web's own files on top."""
    out: dict[str, str] = {}
    for root in (ROOT / "python" / "workbench", WEB / "py"):
        base = root.parent if root.name == "workbench" else root
        for path in sorted(root.rglob("*")):
            if path.suffix in (".py", ".txt") and "__pycache__" not in path.parts:
                out[path.relative_to(base).as_posix()] = path.read_text(encoding="utf-8")
    return out


def lesson_json(lesson: Lesson) -> dict[str, Any]:
    def problem(p: Any) -> dict[str, Any]:
        return {"kind": p.kind, "prompt": p.prompt.strip(), "options": p.options,
                "answer": p.answer, "tolerance": p.tolerance}

    return {
        "id": lesson.id,
        "title": lesson.title,
        "module": lesson.module_id,
        "file": lesson.file,
        "stub": Path(lesson.stub).read_text(encoding="utf-8") if lesson.stub else None,
        "tests": lesson.tests,
        "concepts": lesson.concepts,
        "predict": problem(lesson.predict),
        "warmups": [{"problem": problem(w.problem), "explain": w.explain} for w in lesson.warmups],
        **{name: lesson.sections.get(name) for name in ("hook", "build", "explain", "stretch")},
    }


def module_json(module: Module) -> dict[str, Any]:
    return {"id": module.id, "number": module.number, "title": module.title,
            "summary": module.summary.strip(), "lessons": [lesson_json(l) for l in module.lessons]}


def pack(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    catalog = Catalog(str(CONTENT))
    write_json(out / "lessons.json", {"modules": [module_json(m) for m in catalog.modules]})
    write_json(out / "tests.json", {
        lesson.id: {lesson.tests: Path(lesson.tests_path).read_text(encoding="utf-8")}
        for module in catalog.modules for lesson in module.lessons
    })
    write_json(out / "python.json", python_sources())
