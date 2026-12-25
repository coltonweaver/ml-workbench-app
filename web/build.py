"""Assembles the artifact in web/dist.

    python3 web/build.py            everything
    python3 web/build.py --quick    skip the Python runtime if it's already there
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import course
import runtime

WEB = Path(__file__).resolve().parent
DIST = WEB / "dist"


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
    shutil.copytree(WEB / "app", DIST, dirs_exist_ok=True)
    write_sizes(rt / "manifest.json")


def write_sizes(path: Path) -> None:
    """Records how much the page downloads before Python is ready."""
    manifest = json.loads(path.read_text())
    counted = [DIST / "rt" / n for n in ("pyodide.asm.wasm", "stdlib.json", "site.json", *manifest["extensions"].values())]
    counted += [DIST / "course" / n for n in ("python.json", "tests.json")]
    manifest["size"] = sum(p.stat().st_size for p in counted)
    runtime.write_json(path, manifest)


if __name__ == "__main__":
    main()
