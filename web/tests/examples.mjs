// Runs every example in the lessons the way "Try it" does, each one on its own
// in a fresh notebook, with the reference solutions as the learner's files.
//
//   node web/tests/examples.mjs                    all lessons
//   node web/tests/examples.mjs 3.8 5              lesson 3.8 and module 5
//   node web/tests/examples.mjs 5 --keep /tmp/ck   reuse the models saved there
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { DIST, start } from "./node-python.mjs";

const ROOT = fileURLToPath(new URL("../../", import.meta.url));
const args = process.argv.slice(2);
const verbose = args.includes("-v") && args.splice(args.indexOf("-v"), 1);
const at = args.indexOf("--keep");
const keep = at >= 0 ? args.splice(at, 2)[1] : null;
const { modules } = JSON.parse(readFileSync(join(DIST, "course/lessons.json"), "utf8"));
const events = [];
const py = await start({ stdout: () => {}, stderr: () => {} });
const { FS } = py;
FS.mkdirTree("/workspace");
py.globals.set("_send", (text) => events.push(JSON.parse(text)));
py.runPython("import os, sys; sys.path.insert(0, '/workspace'); os.chdir('/workspace'); import workbench_runner; workbench_runner.events.sink = _send");
const runner = py.pyimport("workbench_runner");

for (const m of modules) {
  const folder = readdirSync(join(ROOT, "content")).find((d) => d.startsWith(`${m.id}-`));
  FS.mkdirTree(`/workspace/${m.id}`);
  FS.writeFile(`/workspace/${m.id}/__init__.py`, "");
  const dir = join(ROOT, "content", folder, "solutions");
  for (const f of readdirSync(dir)) if (f.endsWith(".py")) FS.writeFile(`/workspace/${m.id}/${f}`, readFileSync(join(dir, f)));
}

if (keep) {
  mkdirSync(keep, { recursive: true });
  for (const f of readdirSync(keep)) FS.writeFile(`/workspace/${f}`, readFileSync(join(keep, f)));
}

// WebAssembly memory only grows, so this is the most any example needed so far.
const heap = () => String(Math.round(py._module.HEAP8.length / 2 ** 20)).padStart(4);

let bad = 0;
for (const module of modules) {
  for (const lesson of module.lessons) {
    if (args.length && !args.includes(String(module.number)) && !args.includes(lesson.id)) continue;
    const examples = ["hook", "build", "explain", "stretch"].flatMap((part) =>
      [...(lesson[part] ?? "").matchAll(/^```python\n([\s\S]*?)^```/gm)].map(([, source]) => ({ part, source })));
    examples.forEach(({ part, source }, i) => {
      runner.reset();
      events.length = 0;
      const t = performance.now();
      const outcome = runner.run_snippet.callKwargs(source, { path: lesson.file, lesson: lesson.id, setup: lesson.setup ?? null, before: py.toPy(examples.slice(0, i).map((e) => e.source)) });
      const seconds = ((performance.now() - t) / 1000).toFixed(1);
      const shown = events.filter((e) => e.type === "display" && !e.update).map((e) => Object.keys(e.data)[0].match(/workbench\.(\w+)/)?.[1]);
      bad += outcome !== "ok";
      console.log(`${outcome === "ok" ? "ok  " : "FAIL"} ${lesson.id.padEnd(5)} ${part.padEnd(8)} ${String(i + 1).padStart(2)}  ${seconds.padStart(6)} s  ${heap()} MB  ${shown.join(" ")}`);
      const error = events.find((e) => e.type === "error");
      if (error) console.log(`      ${error.ename}: ${error.evalue}`.slice(0, 300));
      if (verbose) for (const e of events) {
        if (e.type === "result") console.log(`      ${e.label} = ${e.text}`.slice(0, 400));
        if (e.type === "stream") console.log(`      ${e.text}`.slice(0, 700).replaceAll("\n", "\n      "));
        if (e.type === "error") console.log(e.traceback.slice(-1500).replace(/^/gm, "      "));
      }
    });
  }
}
if (keep) {
  for (const f of FS.readdir("/workspace")) if (f.endsWith(".pt")) writeFileSync(join(keep, f), FS.readFile(`/workspace/${f}`));
}
console.log(bad ? `${bad} failed` : "all good");
process.exit(bad ? 1 : 0);
