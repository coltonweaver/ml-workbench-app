"""Turns content/ and the Python packages into what the page loads.

    course/lessons.json   modules and lessons: front matter, Markdown, stubs
    course/tests.json     {lesson id: {file name: source}} hidden tests
    course/python.json    {path: source} for workbench, torch and the runner

Text and examples that only make sense on the Mac (its GPU, separate
processes, a training run of several minutes) are changed on the way, as
``content/web.yaml`` says.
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


def edited(text: str, edits: list[dict[str, str]], where: str) -> str:
    for edit in edits:
        found = text.count(edit["find"])
        if found != 1:
            raise SystemExit(f"web/content/web.yaml: {where} has this text {found} times:\n{edit['find']}")
        text = text.replace(edit["find"], edit["replace"])
    return text


def lesson_json(lesson: Lesson, web: dict[str, Any]) -> dict[str, Any]:
    def problem(p: Any) -> dict[str, Any]:
        return {"kind": p.kind, "prompt": p.prompt.strip(), "options": p.options,
                "answer": p.answer, "tolerance": p.tolerance}

    edits = web.get("edits", [])

    def changed(name: str, text: str | None) -> str | None:
        here = [e for e in edits if e["in"] == name]
        return edited(text or "", here, f"{lesson.id} {name}") if here else text

    predict = problem(lesson.predict)
    predict["prompt"] = changed("predict", predict["prompt"])
    return {
        "id": lesson.id,
        "title": lesson.title,
        "module": lesson.module_id,
        "file": lesson.file,
        "stub": Path(lesson.stub).read_text(encoding="utf-8") if lesson.stub else None,
        "also": [{"path": path, "stub": text} for path, text in web.get("also", {}).items()],
        "tests": lesson.tests,
        "concepts": lesson.concepts,
        "predict": predict,
        "warmups": [{"problem": problem(w.problem), "explain": w.explain} for w in lesson.warmups],
        "setup": web.get("setup"),
        **{name: changed(name, lesson.sections.get(name)) for name in ("hook", "build", "explain", "stretch")},
    }


def module_json(module: Module, web: dict[str, Any]) -> dict[str, Any]:
    summary = edited(module.summary.strip(), web.pop(module.id, {}).get("edits", []), f"{module.id} summary")
    return {"id": module.id, "number": module.number, "title": module.title, "summary": summary,
            "lessons": [lesson_json(l, web.pop(l.id, {})) for l in module.lessons]}


def pack(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    catalog = Catalog(str(CONTENT))
    web = yaml.safe_load((WEB / "content" / "web.yaml").read_text(encoding="utf-8"))
    write_json(out / "lessons.json", {"modules": [module_json(m, web) for m in catalog.modules]})
    if web:
        raise SystemExit(f"web/content/web.yaml: no such lessons: {', '.join(web)}")
    write_json(out / "tests.json", {
        lesson.id: {lesson.tests: Path(lesson.tests_path).read_text(encoding="utf-8")}
        for module in catalog.modules for lesson in module.lessons
    })
    write_json(out / "python.json", python_sources())
