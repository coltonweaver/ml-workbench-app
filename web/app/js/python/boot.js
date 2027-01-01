// Starts Pyodide from the files that runtime.py packed. Used by the worker in
// the page and by the tests in Node; `source` says how to read a served file.

const PYTHON = "/lib/python3.14";
export const SITE = `${PYTHON}/site-packages`;
export const WORKSPACE = "/workspace";

// The end-of-archive record of a zip with nothing in it. Pyodide always
// installs a standard library archive; ours is written as plain files.
const EMPTY_ZIP = new Uint8Array(22);
EMPTY_ZIP.set([0x50, 0x4b, 0x05, 0x06]);

function writeAll(FS, root, files) {
  const made = new Set();
  for (const [path, content] of Object.entries(files)) {
    const full = `${root}/${path}`;
    const folder = full.slice(0, full.lastIndexOf("/"));
    if (!made.has(folder)) {
      FS.mkdirTree(folder);
      made.add(folder);
    }
    FS.writeFile(full, content);
  }
}

/**
 * @param {{ manifest: object, json: (path: string) => Promise<object>,
 *           bytes: (path: string) => Promise<Uint8Array>,
 *           module?: (path: string) => Promise<object>,
 *           indexURL: string, emptyZip: (bytes: Uint8Array) => string }} source
 * @param {{ stdout?: Function, stderr?: Function }} options
 */
export async function boot(source, options = {}) {
  const extensions = Object.entries(source.manifest.extensions);
  // Everything is requested at once; the wasm engine starts compiling while
  // the rest arrives.
  const engine = source.module?.("pyodide.asm.mjs");
  const stdlib = source.json("stdlib.json");
  const site = source.json("site.json");
  const compiled = Promise.all(extensions.map(([, served]) => source.bytes(served)));
  const course = source.json("../course/python.json");
  const { loadPyodide } = await import(`${source.indexURL}pyodide.mjs`);
  return loadPyodide({
    indexURL: source.indexURL,
    createPyodideModule: (await engine)?.default,
    stdLibURL: source.emptyZip(EMPTY_ZIP),
    lockFileContents: source.manifest.lock,
    // Pyodide's default path has only the archive, not the plain folder.
    env: { HOME: WORKSPACE, PYTHONPATH: PYTHON, PYTHONDONTWRITEBYTECODE: "1" },
    fsInit: async (FS) => {
      writeAll(FS, PYTHON, await stdlib);
      writeAll(FS, SITE, await site);
      writeAll(FS, SITE, await course);
      const binaries = await compiled;
      extensions.forEach(([path], i) => FS.writeFile(`${SITE}/${path}`, binaries[i]));
    },
    stdout: options.stdout,
    stderr: options.stderr,
  });
}
