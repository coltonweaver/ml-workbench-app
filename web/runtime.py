"""Packs the Python runtime for the artifact.

The artifact host serves text, JSON, JavaScript and WebAssembly. It doesn't
serve archives (zip, whl) or .py files, and a page can't fetch binaries from
a CDN. So the packages in the official Pyodide release are unpacked here:

    rt/pyodide.mjs, pyodide.asm.mjs, pyodide.asm.wasm   as released
    rt/stdlib.json      {path: source} for the standard library
    rt/site.json        {path: source} for NumPy, pytest and what they need
    rt/ext/*.wasm       NumPy's compiled modules (they are WebAssembly already)
                        and ours, native/wasm_loops.wasm

``app/js/python/boot.js`` puts them back into Pyodide's file system.
"""

from __future__ import annotations

import fnmatch
import hashlib
import io
import json
import tarfile
import urllib.request
import zipfile
from pathlib import Path

VERSION = "314.0.8"
RELEASE = f"https://github.com/pyodide/pyodide/releases/download/{VERSION}/pyodide-{VERSION}.tar.bz2"

# File in the release: sha256. The build refuses anything else.
FILES = {
    "pyodide.mjs":
        "1bb8cc14f9405aaa7cd4e00c12edd0a8539de9cc026618d6ee5a9663f367dc70",
    "pyodide.asm.mjs":
        "22514b8be6980e28a02c8b1d6387ce8dfe666fc4edf8d547cff5dce29ff4d972",
    "pyodide.asm.wasm":
        "e14d49ceca9b4a0e274ea918f3a898de2d3880b6e5573a6cfe1a2267ecc70329",
    "python_stdlib.zip":
        "2bd3394a145bfbbe5bbc9d9d6ab9136abbb986c6fef6c142b3a2962227aa5c28",
    "numpy-2.4.6-cp314-cp314-pyemscripten_2026_0_wasm32.whl":
        "a292c1f5d7d8a2208cd5e94fc467604c131cabcd2fc14fed6eefde121e7fabdf",
    "pytest-9.0.2-py3-none-any.whl":
        "88b9f5fbf0e425844c0909772952a8c43d5aacbd33e5b9ef821bc6a4c7e53b82",
    "pluggy-1.6.0-py3-none-any.whl":
        "d9d6b776793b43137ea724291c466154764491db5fe6a4d8197a84b0cf592c7d",
    "iniconfig-2.3.0-py3-none-any.whl":
        "7a5425ae2eda9988c8a841e386dd74f4ce6333bbba40e926cb7ad5153396c077",
    "packaging-26.1-py3-none-any.whl":
        "565acbbea54da30348b6d68b6a54373e6f777987db9f1db6966b4b3a5060d303",
    "pygments-2.20.0-py3-none-any.whl":
        "6e0fd0e83d3e725a668aa73110112ffe67e59feb4516eeff3a0b8c12a236462f",
}

# Standard library modules that can't work in a browser tab or that nothing
# in the course imports.
STDLIB_DROP = [
    "_pyrepl/*", "multiprocessing/*", "concurrent/futures/process.py", "pydoc.py", "pydoc_data/*",
    "mailbox.py", "imaplib.py", "ftplib.py", "smtplib.py", "poplib.py", "wsgiref/*", "xmlrpc/*",
    "xml/dom/*", "xml/sax/*", "sqlite3/*", "dbm/*", "ensurepip/*", "venv/*", "idlelib/*", "turtle*",
    "tkinter/*", "curses/*", "_pyio.py", "pickletools.py", "optparse.py", "ntpath.py", "nturl2path.py",
    "socketserver.py", "webbrowser.py", "test/*", "*/test/*", "*/tests/*",
]
# Text encodings kept; the rest are tables for old code pages.
ENCODINGS_KEEP = {
    "__init__", "aliases", "ascii", "utf_8", "utf_8_sig", "utf_16", "utf_16_be", "utf_16_le", "utf_32",
    "utf_32_be", "utf_32_le", "latin_1", "cp1252", "cp437", "charmap", "idna", "punycode",
    "raw_unicode_escape", "unicode_escape", "undefined", "hex_codec", "base64_codec",
}
SITE_DROP = [
    "*/tests/*", "numpy/f2py/*", "numpy/_pyinstaller/*", "numpy/doc/*", "numpy/conftest.py",
    "numpy/distutils/*", "numpy/_core/include/*", "numpy/random/_examples/*",
]
# Pygments has a lexer per language; pytest only colors Python and diffs.
PYGMENTS_KEEP = {
    "lexers": {"__init__", "_mapping", "python", "diff"},
    "formatters": {"__init__", "_mapping", "terminal"},
    "styles": {"__init__", "_mapping", "default"},
}


def fetch(cache: Path) -> dict[str, bytes]:
    """The pinned files, from ``cache`` or streamed out of the release."""
    cache.mkdir(parents=True, exist_ok=True)
    missing = [n for n in FILES if not (cache / n).exists()]
    if missing:
        print(f"downloading {RELEASE} for {', '.join(missing)}")
        with urllib.request.urlopen(RELEASE) as response, tarfile.open(fileobj=response, mode="r|bz2") as tar:
            for member in tar:
                name = member.name.rsplit("/", 1)[-1]
                if name in missing and member.isfile():
                    (cache / name).write_bytes(tar.extractfile(member).read())
                    missing.remove(name)
                    if not missing:
                        break
        if missing:
            raise SystemExit(f"the release has no {missing}")
    out = {}
    for name, digest in FILES.items():
        data = (cache / name).read_bytes()
        got = hashlib.sha256(data).hexdigest()
        if got != digest:
            raise SystemExit(f"{name}: sha256 {got}, expected {digest}")
        out[name] = data
    return out


def dropped(path: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(path, p) for p in patterns)


def stdlib(archive: bytes) -> dict[str, str]:
    out = {}
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        for name in z.namelist():
            if not name.endswith(".py") or dropped(name, STDLIB_DROP):
                continue
            if name.startswith("encodings/") and Path(name).stem not in ENCODINGS_KEEP:
                continue
            out[name] = z.read(name).decode("utf-8")
    return out


def wheel(archive: bytes, sources: dict[str, str], extensions: dict[str, bytes]) -> None:
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        for name in z.namelist():
            if name.endswith(".so"):
                extensions[name] = z.read(name)
                continue
            # Package metadata stays: pytest finds itself through it.
            keep = name.endswith(".py") or name.endswith(("dist-info/METADATA", "entry_points.txt"))
            if not keep or dropped(name, SITE_DROP):
                continue
            parts = Path(name).parts
            if parts[0] == "pygments" and len(parts) == 3 and parts[1] in PYGMENTS_KEEP:
                if Path(name).stem not in PYGMENTS_KEEP[parts[1]]:
                    continue
            out = z.read(name).decode("utf-8")
            sources[name] = out


def pack(cache: Path, out: Path) -> dict[str, str]:
    """Writes the runtime into ``out`` and returns {extension module path:
    served file}."""
    files = fetch(cache)
    (out / "ext").mkdir(parents=True, exist_ok=True)
    for name in ("pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm"):
        (out / name).write_bytes(files[name])
    write_json(out / "stdlib.json", stdlib(files["python_stdlib.zip"]))
    sources: dict[str, str] = {}
    extensions: dict[str, bytes] = {}
    for name, data in files.items():
        if name.endswith(".whl"):
            wheel(data, sources, extensions)
    suffix = next(n for n in extensions if n.endswith(".so")).split(".", 1)[1]
    extensions[f"wasm_loops.{suffix}"] = (Path(__file__).parent / "native/wasm_loops.wasm").read_bytes()
    write_json(out / "site.json", sources)
    served = {}
    for name, data in extensions.items():
        short = Path(name).name.split(".", 1)[0] + ".wasm"
        (out / "ext" / short).write_bytes(data)
        served[name] = f"ext/{short}"
    return served


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
