// The page's Python, off the main thread. One request at a time: Python has
// one thread here, and stopping it means ending this worker.
import { boot, WORKSPACE } from "./boot.js";

const RT = new URL("../../rt/", import.meta.url).href;
const post = (message) => self.postMessage(message);

// Downloads count toward the progress bar by their size on disk, which the
// manifest knows even when the server compresses them.
let loaded = 0;
let total = 0;

async function read(path) {
  const response = await fetch(new URL(path, RT));
  if (!response.ok) throw new Error(`${path}: the server answered ${response.status}`);
  const chunks = [];
  let size = 0;
  for (const reader = response.body.getReader(); ; ) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    size += value.length;
    loaded += value.length;
    post({ type: "progress", loaded, total });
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
  const tests = json("../course/tests.json");
  pyodide.globals.set("_send", (text) => post({ type: "event", id: current, event: JSON.parse(text) }));
  pyodide.runPython(`
import sys
sys.path.insert(0, ${JSON.stringify(WORKSPACE)})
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

const actions = {
  /** @param {Record<string, string | null>} files path: text, or null to delete */
  write({ FS }, { files }) {
    for (const [path, text] of Object.entries(files)) {
      const full = `${WORKSPACE}/${path}`;
      if (text === null) {
        if (FS.analyzePath(full).exists) FS.unlink(full);
        continue;
      }
      const folder = full.slice(0, full.lastIndexOf("/"));
      FS.mkdirTree(folder);
      if (folder !== WORKSPACE && !FS.analyzePath(`${folder}/__init__.py`).exists) FS.writeFile(`${folder}/__init__.py`, "");
      FS.writeFile(full, text);
    }
  },
  run: ({ runner }, { path }) => runner.run_file(path),
  execute: ({ runner }, { source }) => runner.execute(source),
  snippet: ({ runner }, { source, path }) => runner.run_snippet(source, path ?? null),
  rerun: ({ runner }, { callback, prompt }) => runner.rerun(callback, prompt),
  check: ({ runner }, { lesson, tests }) => plain(runner.check(`/course/${lesson}/${tests}`)),
  complete: ({ runner }, { source, line, column, path }) => plain(runner.complete(source, line, column, path ?? null)),
};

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
    post({ type: "done", id: data.id, result: actions[data.type](python, data) });
  } catch (error) {
    post({ type: "done", id: data.id, error: String(error?.message ?? error) });
  } finally {
    current = null;
  }
};
