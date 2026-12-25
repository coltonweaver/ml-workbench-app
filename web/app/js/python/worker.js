// The page's Python, off the main thread. One request at a time: Python has
// one thread here, and stopping it means ending this worker.
import { boot, WORKSPACE } from "./boot.js";

const RT = new URL("../../rt/", import.meta.url).href;
const post = (message) => self.postMessage(message);

// Downloads count toward the progress bar by their size on disk, which the
// manifest knows even when the server compresses them.
let loaded = 0;
let total = 0;

const fetchPlain = self.fetch.bind(self);

function count(bytes) {
  loaded += bytes;
  if (total) post({ type: "progress", loaded, total });
}

// Pyodide fetches its engine, a third of the download, on its own. Let it, but
// count along.
self.fetch = async (resource, options) => {
  const response = await fetchPlain(resource, { ...options, cache: "force-cache" });
  if (!response.ok || !String(resource.url ?? resource).endsWith(".wasm")) return response;
  const { status, headers } = response;
  const counted = response.body.pipeThrough(new TransformStream({
    transform(chunk, controller) {
      count(chunk.length);
      controller.enqueue(chunk);
    },
  }));
  return new Response(counted, { status, headers });
};

async function read(path) {
  // A restart after Stop reads everything again, from the browser's cache.
  const response = await fetchPlain(new URL(path, RT), { cache: "force-cache" });
  if (!response.ok) throw new Error(`${path}: the server answered ${response.status}`);
  const chunks = [];
  let size = 0;
  for (const reader = response.body.getReader(); ; ) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    size += value.length;
    count(value.length);
  }
  const bytes = new Uint8Array(size);
  let at = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, at);
    at += chunk.length;
  }
  return bytes;
}

const json = async (path) => JSON.parse(new TextDecoder().decode(await read(path)));

async function start() {
  const began = performance.now();
  const manifest = await json("manifest.json");
  total = manifest.size;
  const tests = json("../course/tests.json");
  const pyodide = await boot(
    {
      indexURL: RT,
      manifest,
      json,
      bytes: read,
      emptyZip: (bytes) => URL.createObjectURL(new Blob([bytes])),
    },
    { onStage: (stage) => post({ type: "stage", stage }) },
  );
  const { FS } = pyodide;
  FS.mkdirTree(WORKSPACE);
  pyodide.globals.set("_send", (text) => post({ type: "event", id: current, event: JSON.parse(text) }));
  pyodide.runPython(`
import os, sys
sys.path.insert(0, ${JSON.stringify(WORKSPACE)})
os.chdir(${JSON.stringify(WORKSPACE)})
import workbench_runner
workbench_runner.events.sink = _send
del _send
`);
  const runner = pyodide.pyimport("workbench_runner");
  for (const [lesson, files] of Object.entries(await tests)) {
    FS.mkdirTree(`/course/${lesson}`);
    for (const [name, source] of Object.entries(files)) FS.writeFile(`/course/${lesson}/${name}`, source);
  }
  post({ type: "ready", ms: Math.round(performance.now() - began) });
  return { FS, runner, pyodide };
}

let current = null;
const ready = start();
ready.catch((error) => post({ type: "failed", message: String(error?.message ?? error) }));

// Files that Python itself writes (a trained model, a critique) go to the page,
// which keeps them for the next visit.
const TOO_BIG = 20 << 20;
const known = new Map(); // path: size and time of the version the page has

function written(FS) {
  const files = {};
  const visit = (folder) => {
    for (const name of FS.readdir(folder)) {
      if (name === "." || name === ".." || name === "__pycache__" || name.endsWith(".py")) continue;
      const full = `${folder}/${name}`;
      const { mode, size, mtime } = FS.stat(full);
      if (FS.isDir(mode)) {
        visit(full);
        continue;
      }
      const version = `${size}|${+mtime}`;
      if (known.get(full) === version || size > TOO_BIG) continue;
      known.set(full, version);
      files[full.slice(WORKSPACE.length + 1)] = FS.readFile(full);
    }
  };
  visit(WORKSPACE);
  if (Object.keys(files).length) post({ type: "files", files });
}

function writeFile(FS, path, content) {
  const full = `${WORKSPACE}/${path}`;
  if (content === null) {
    if (FS.analyzePath(full).exists) FS.unlink(full);
    known.delete(full);
    return;
  }
  const folder = full.slice(0, full.lastIndexOf("/"));
  FS.mkdirTree(folder);
  if (path.endsWith(".py") && folder !== WORKSPACE && !FS.analyzePath(`${folder}/__init__.py`).exists) {
    FS.writeFile(`${folder}/__init__.py`, "");
  }
  FS.writeFile(full, content);
  if (!path.endsWith(".py")) {
    const { size, mtime } = FS.stat(full);
    known.set(full, `${size}|${+mtime}`);
  }
}

const actions = {
  /** @param {Record<string, string | Uint8Array | null>} files path: content, or null to delete */
  write({ FS, runner }, { files }) {
    for (const [path, content] of Object.entries(files)) writeFile(FS, path, content);
    runner.changed();
  },
  run: ({ runner }, { path }) => runner.run_file(path),
  // An argument that's missing goes in as undefined, which is None to Python; null isn't.
  execute: ({ runner }, { source, path, lesson, setup }) =>
    runner.execute(source, path ?? undefined, lesson ?? undefined, setup ?? undefined),
  snippet: ({ runner, pyodide }, { source, path, lesson, setup, before }) =>
    runner.run_snippet(source, path ?? undefined, lesson ?? undefined, setup ?? undefined, pyodide.toPy(before ?? [])),
  rerun: ({ runner }, { callback, prompt }) => runner.rerun(callback, prompt),
  check: ({ runner }, { lesson, tests }) => plain(runner.check(`/course/${lesson}/${tests}`)),
  complete: ({ runner }, { source, line, column, path, scratch }) =>
    plain(runner.complete(source, line, column, path ?? undefined, scratch ? runner.session.namespace : undefined)),
};
const RUNS = new Set(["run", "execute", "snippet", "rerun", "check"]);

function plain(proxy) {
  const value = proxy.toJs({ dict_converter: Object.fromEntries });
  proxy.destroy();
  return value;
}

self.onmessage = async ({ data }) => {
  const python = await ready.catch(() => null);
  if (!python) return post({ type: "done", id: data.id, error: "Python didn't start" });
  current = data.id;
  try {
    if (data.columns) python.runner.columns(data.columns);
    const result = actions[data.type](python, data);
    if (RUNS.has(data.type)) written(python.FS);
    post({ type: "done", id: data.id, result });
  } catch (error) {
    post({ type: "done", id: data.id, error: String(error?.message ?? error) });
  } finally {
    current = null;
  }
};
