"""Assembles the artifact in web/dist.

    python3 web/build.py            everything
    python3 web/build.py --quick    skip the Python runtime if it's already there
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import course
import runtime

WEB = Path(__file__).resolve().parent
DIST = WEB / "dist"
WORKER = {"js/python/worker.js", "js/python/boot.js"}  # these load in the worker, not the page


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    rt = DIST / "rt"
    if not (args.quick and (rt / "manifest.json").exists()):
        shutil.rmtree(rt, ignore_errors=True)
        extensions = runtime.pack(WEB / ".cache", rt)
        lock = {"info": {"arch": "wasm32", "platform": "emscripten_5_0_3", "abi_version": "2026_0",
                         "python": "3.14.2", "version": runtime.VERSION}, "packages": {}}
        runtime.write_json(rt / "manifest.json", {"extensions": extensions, "lock": lock})
    course.pack(DIST / "course")
    for part in (WEB / "app").iterdir():
        if part.is_dir():
            shutil.rmtree(DIST / part.name, ignore_errors=True)
    shutil.copytree(WEB / "app", DIST, dirs_exist_ok=True)
    preload(DIST / "index.html")
    describe(rt / "manifest.json")


def preload(page: Path) -> None:
    """Names every module in the page, so the browser asks for them all at
    once instead of one import after another."""
    modules = sorted(p.relative_to(DIST).as_posix() for p in (DIST / "js").rglob("*.js"))
    links = "".join(f'<link rel="modulepreload" href="{m}">\n' for m in modules if m not in WORKER)
    page.write_text(page.read_text().replace("</head>", f"{links}</head>"))


def describe(path: Path) -> None:
    """Records the hash of each file that Python starts from, and how much
    they are together."""
    manifest = json.loads(path.read_text())
    names = ["pyodide.asm.mjs", "pyodide.asm.wasm", "stdlib.json", "site.json", *manifest["extensions"].values(),
             "../course/python.json", "../course/tests.json"]
    contents = {name: (path.parent / name).read_bytes() for name in names}
    manifest["hashes"] = {name: hashlib.sha256(data).hexdigest()[:20] for name, data in contents.items()}
    manifest["size"] = sum(map(len, contents.values()))
    runtime.write_json(path, manifest)


if __name__ == "__main__":
    main()
