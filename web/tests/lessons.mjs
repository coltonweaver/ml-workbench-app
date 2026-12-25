// Checks every lesson the way python/tests/test_content.py does, but in the
// page's Python: the solution passes the hidden tests, the stub fails, and
// every planted bug is caught.
//
//   node web/tests/lessons.mjs                 all lessons
//   node web/tests/lessons.mjs 3 5.4           module 3 and lesson 5.4
//   node web/tests/lessons.mjs --only solution
import { readFileSync, readdirSync, existsSync } from "node:fs";
import { basename, join } from "node:path";
import { fileURLToPath } from "node:url";
import { execFileSync } from "node:child_process";
import { DIST, start } from "./node-python.mjs";

const ROOT = fileURLToPath(new URL("../../", import.meta.url));
const args = process.argv.slice(2);
const at = args.indexOf("--only");
const only = at >= 0 ? args.splice(at, 2)[1] : null;
const verbose = args.includes("-v") && args.splice(args.indexOf("-v"), 1);

const { modules } = JSON.parse(readFileSync(join(DIST, "course/lessons.json"), "utf8"));
const tests = JSON.parse(readFileSync(join(DIST, "course/tests.json"), "utf8"));
// Planted bugs aren't shipped to the page, so they come from the source.
const mutants = JSON.parse(execFileSync("python3", [join(ROOT, "web/tests/mutants.py")], { encoding: "utf8" }));
const folders = Object.fromEntries(readdirSync(join(ROOT, "content")).filter((d) => /^m\d\d-/.test(d)).map((d) => [Number(d.slice(1, 3)), join(ROOT, "content", d)]));

const py = await start({ stdout: () => {}, stderr: () => {} });
const { FS } = py;
FS.mkdirTree("/workspace");
py.runPython("import sys; sys.path.insert(0, '/workspace'); import workbench_runner");
const check = py.runPython(`
import json
from workbench_runner import check
lambda path: json.dumps(check(path))
`);

function workspace(module) {
  py.runPython("import shutil, os\nfor d in os.listdir('/workspace'): shutil.rmtree('/workspace/'+d, ignore_errors=True)");
  for (const m of modules) {
    if (m.number > module.number || !m.lessons.length) continue;
    const pkg = `/workspace/${m.lessons[0].file.split("/")[0]}`;
    FS.mkdirTree(pkg);
    FS.writeFile(`${pkg}/__init__.py`, "");
    const dir = join(folders[m.number], "solutions");
    for (const f of readdirSync(dir)) if (f.endsWith(".py")) FS.writeFile(`${pkg}/${f}`, readFileSync(join(dir, f)));
  }
}

let bad = 0;
function run(lesson, what, wanted, change) {
  if (only && !what.startsWith(only)) return;
  change?.();
  const dir = `/course/${lesson.id}`;
  FS.mkdirTree(dir);
  for (const [name, source] of Object.entries(tests[lesson.id])) FS.writeFile(`${dir}/${name}`, source);
  const t = performance.now();
  const report = JSON.parse(check(`${dir}/${lesson.tests}`));
  const ms = Math.round(performance.now() - t);
  const ok = report.outcome === wanted;
  bad += !ok;
  console.log(`${ok ? "ok  " : "FAIL"} ${lesson.id.padEnd(5)} ${what.padEnd(60).slice(0, 60)} ${String(ms).padStart(7)} ms${ok ? "" : `  ${report.outcome}, wanted ${wanted}`}`);
  if (!ok || verbose) console.log(report.output.slice(-6000).replace(/^/gm, "      "));
}

for (const module of modules) {
  for (const lesson of module.lessons) {
    if (args.length && !args.includes(String(module.number)) && !args.includes(lesson.id)) continue;
    workspace(module);
    run(lesson, "solution passes", "passed");
    const stub = lesson.stub ?? readFileSync(join(folders[module.number], "stubs", basename(lesson.file)), "utf8");
    run(lesson, "stub fails", "failed", () => FS.writeFile(`/workspace/${lesson.file}`, stub));
    for (const m of mutants[lesson.id] ?? []) {
      workspace(module);
      const target = `/workspace/${m.file}`;
      const source = FS.readFile(target, { encoding: "utf8" });
      if (!source.includes(m.replace[0])) throw new Error(`mutant ${m.name}: text not found in the solution`);
      run(lesson, `mutant caught: ${m.name}`, "failed", () => FS.writeFile(target, source.replaceAll(m.replace[0], () => m.replace[1])));
    }
  }
}
console.log(bad ? `${bad} failed` : "all good");
process.exit(bad ? 1 : 0);
