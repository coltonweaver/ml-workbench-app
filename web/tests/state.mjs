// Checks the page's record keeping against the Mac app's Python on random
// histories, and that merging two records never loses anything.
//
//     node web/tests/state.mjs
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { describe } from "../app/js/state/context.js";
import { index } from "../app/js/state/course.js";
import * as progress from "../app/js/state/progress.js";
import * as review from "../app/js/state/review.js";
import { parseStamp, stamp } from "../app/js/state/time.js";

const here = (path) => new URL(path, import.meta.url);
const course = index(JSON.parse(readFileSync(here("../dist/course/lessons.json"), "utf8")));

let seed = 7;
const random = () => {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
const int = (n) => Math.floor(random() * n);
const pick = (list) => list[int(list.length)];

const DAY = 86_400_000;
const start = Date.parse("2026-11-01T09:00:00Z");
const at = (ms) => stamp(new Date(ms));

function guess(problem) {
  if (random() < 0.5 && problem.answer != null) return String(problem.answer);
  if (problem.kind === "choice") return String(int((problem.options?.length ?? 3) + 1)); // sometimes not an option
  return pick(["3", "0.5", "-2", "1e3", "", "maybe", "250"]);
}

function steps(lessons, from, count) {
  const out = [];
  let ms = from;
  for (let i = 0; i < count; i++) {
    ms += 1000 * (1 + int(4000));
    const lesson = pick(lessons);
    const kind = random();
    if (kind < 0.2) out.push({ do: "open", lesson: lesson.id, at: at(ms) });
    else if (kind < 0.45) {
      out.push({ do: "predict", lesson: lesson.id, value: guess(lesson.predict), at: at(ms), ...(random() < 0.7 ? { confidence: pick([0.5, 0.7, 0.9, 0.75, 1.5]) } : {}) });
    } else if (kind < 0.9) {
      const passed = random() < 0.35;
      const tests = [1, 2, 3].slice(int(3)).map((n) => ({
        nodeid: `test_${lesson.id}.py::test_${n}`, outcome: passed ? "passed" : pick(["failed", "error", "passed"]), message: passed ? null : `test ${n} says no`,
      }));
      out.push({ do: "check", lesson: lesson.id, report: { outcome: passed ? "passed" : "failed", tests }, at: at(ms) });
    } else out.push({ do: "answer", value: int(4), at: at(ms) });
  }
  return out;
}

function apply(record, session, list) {
  const errors = [];
  for (const step of list) {
    const lesson = course.byId.get(step.lesson);
    try {
      if (step.do === "open") record = progress.open(record, step.lesson, step.at);
      if (step.do === "predict") record = progress.predict(record, lesson, step.value, step.confidence ?? null, step.at);
      if (step.do === "check") record = progress.check(record, lesson, step.report, step.at).progress;
      if (step.do === "answer") {
        const [card] = review.queue(course, record, session);
        const value = card?.problem.options ? step.value % card.problem.options.length : step.value;
        if (card) record = review.answer(course, record, card.id, value, step.at).progress;
      }
      errors.push(false);
    } catch {
      errors.push(true);
    }
  }
  return { record, errors };
}

const cases = Array.from({ length: 250 }, (_, i) => {
  const lessons = Array.from({ length: 1 + int(8) }, () => pick(course.lessons.slice(0, 12 + int(49))));
  const session = start + DAY * (1 + int(3)) + int(DAY);
  // Some histories happen before the session, some during it.
  // And the learner asks the tutor about one of the lessons.
  const asked = {
    lesson: pick(lessons).id, code: pick(["x = 1\n", "def f():\n    return 'é…'\n", "#".repeat(20_010)]),
    problem: pick([null, "AssertionError: 3 != 4", "E ".repeat(4000)]), tensor: pick([null, { mean: 0.25, name: "values", shape: [2, 3] }]), // in order, as Python writes it
  };
  return { progress: progress.EMPTY, session: at(session), steps: steps(lessons, start + int(3 * DAY), i % 60), asked };
});

const python = spawnSync("python3", [here("state_reference.py").pathname], {
  input: cases.map((c) => JSON.stringify(c)).join("\n"), encoding: "utf8", maxBuffer: 1 << 28,
});
assert.equal(python.status, 0, python.stderr);
const expected = python.stdout.trim().split("\n").map((line) => JSON.parse(line));

// The Mac writes an entry for a lesson it only looked at; the page doesn't.
const tidy = (record) => JSON.parse(JSON.stringify({
  lessons: Object.fromEntries(Object.entries(record.lessons)
    .filter(([, e]) => e.status !== "new" || e.attempts || e.prediction)
    .map(([id, e]) => [id, { ...e, prediction: e.prediction && { ...e.prediction, value: canonical(id, e.prediction.value) } }])
    .sort(([a], [b]) => (a < b ? -1 : 1))),
  mistakes: record.mistakes,
  reviews: record.reviews ?? {},
}));
const canonical = (id, value) => (course.byId.get(id).predict.kind === "number" ? String(Number(value)) : value);
const near = (a, b) => a === b || (a != null && b != null && Math.abs(a - b) < 1e-12);

let queued = 0;
cases.forEach((c, i) => {
  const { record, errors } = apply(c.progress, parseStamp(c.session), c.steps);
  const want = expected[i];
  assert.deepEqual(errors, want.errors, `case ${i}: refused steps`);
  assert.deepEqual(tidy(record), tidy(want.progress), `case ${i}: record`);
  const queue = review.queue(course, record, parseStamp(c.session)).map((q) => [q.id, q.mistakes, q.message, q.context !== null]);
  assert.deepEqual(queue, want.queue, `case ${i}: queue`);
  queued += queue.length;
  const got = review.score(course, record);
  for (const key of ["count", "correct", "rated", "brier", "overconfidence"]) assert.ok(near(got[key], want.score[key]), `case ${i}: ${key}`);
  assert.ok(near(got.hitRate, want.score.hit_rate));
  assert.deepEqual(got.buckets.map((b) => [b.confidence, b.count]), want.score.buckets.map((b) => [b.confidence, b.count]));
  assert.deepEqual(got.history.map((h) => h.lesson), want.score.history.map((h) => h.lesson));

  // The tutor hears the same about it, but for wording that only fits the Mac.
  const { lesson: id, ...asked } = c.asked;
  const { predict, ...text } = want.lesson;
  const lesson = { ...course.byId.get(id), ...text, predict: { ...course.byId.get(id).predict, prompt: predict.prompt } };
  assert.equal(describe({ lesson, progress: record, ...asked }), want.context.replace("prediction: 1e3", "prediction: 1000"), `case ${i}: the tutor's context for ${id}`);

  // A record survives the trip through JSON, and merging is safe in any order.
  const back = progress.read(JSON.parse(JSON.stringify(record)), course);
  assert.deepEqual(tidy(back), tidy(record));
  const cut = int(c.steps.length + 1);
  const a = apply(c.progress, parseStamp(c.session), c.steps.slice(0, cut)).record;
  const b = apply(a, parseStamp(c.session), c.steps.slice(cut)).record;
  const other = apply(c.progress, parseStamp(c.session), steps(course.lessons.slice(0, 6), start, 20)).record;
  assert.deepEqual(progress.merge(a, b), progress.merge(b, a), "order doesn't matter");
  assert.deepEqual(tidy(progress.merge(a, b)), tidy(progress.merge(b, b)), "a later record contains the earlier one");
  const both = progress.merge(b, other);
  assert.deepEqual(both, progress.merge(other, b));
  assert.deepEqual(progress.merge(both, other), both, "merging again changes nothing");
  for (const id of Object.keys(b.lessons)) if (b.lessons[id].status === "passed") assert.equal(both.lessons[id].status, "passed");
});
assert.ok(queued > 50, `only ${queued} warm-ups came up in all cases`);

assert.equal(review.conceptName("kv-cache"), "KV cache");
assert.equal(progress.read({ hello: 1 }, course), null);
console.log(`${cases.length} histories agree with the Mac app (${queued} warm-ups)`);
