// The app: what the learner can do, and what happens to the record, the files
// and Python when they do it. Views read the signals and call the functions.
import { batch, computed, signal } from "../../vendor/ui.js";
import { Python } from "../python/client.js";
import { index } from "./course.js";
import { remembered } from "./device.js";
import * as files from "./files.js";
import { coding, columns, go, home, pose, reading } from "./layout.js";
import * as progress from "./progress.js";
import * as review from "./review.js";
import { Run, clear, perform, runs, show } from "./runs.js";
import { document, flush } from "./storage.js";

/** @type {ReturnType<typeof index>} */
export let course;
let record; // the document that holds the learner's progress

export function setUp(data) {
  course = index(data);
  files.setUp(course);
  record = document("progress", { empty: progress.EMPTY, read: (d) => progress.read(d, course), merge: progress.merge });
  if (!course.byId.has(lessonId.peek())) {
    lessonId.value = null;
    home.value = true;
  }
}

// The record

export const learner = computed(() => record.value.value);
export const lessonId = remembered("lesson", null);
export const lesson = computed(() => course.byId.get(lessonId.value) ?? null);
export const entry = computed(() => (lesson.value ? progress.entry(learner.value, lesson.value.id) : null));
export const passed = computed(() => entry.value?.status === "passed");
/** Code stays locked until the learner has said what they expect. */
export const locked = computed(() => !entry.value?.prediction && !passed.value);

/** The lesson to go on with: one that's started, or else the first new one. */
export const next = computed(() => {
  const status = (l) => progress.status(learner.value, l.id);
  const started = course.lessons.filter((l) => status(l) === "in_progress");
  const recent = started.find((l) => l.id === lessonId.value);
  return recent ?? started[0] ?? course.lessons.find((l) => status(l) === "new") ?? null;
});

export function openLesson(id) {
  batch(() => {
    if (lessonId.peek() !== id) {
      lessonId.value = id;
      reading.value = "lesson";
      report.value = null;
    }
    record.set(progress.open(record.value.peek(), id));
    coding.value = false;
    home.value = false;
  });
}

export function predict(value, confidence) {
  record.set(progress.predict(record.value.peek(), lesson.peek(), value, confidence));
}

/** Joins a progress.json from the Mac app. @returns {boolean} whether it was one */
export function importProgress(data) {
  const theirs = progress.read(data, course);
  if (theirs) record.set(progress.merge(record.value.peek(), theirs));
  return Boolean(theirs);
}
export const exportProgress = () => record.value.peek();

// Warm-ups. A session starts when the page opens, or when the learner comes
// back to it after some hours.

const BREAK = 3 * 3_600_000;
export const session = signal(Date.now());
let away = null;

window.document.addEventListener("visibilitychange", () => {
  if (window.document.hidden) {
    away = Date.now();
    files.save();
    flush();
  } else if (away && Date.now() - away > BREAK) {
    session.value = Date.now();
  }
});
window.addEventListener("pagehide", () => {
  files.save();
  flush();
});
// The learner may go on in another window of the page.
window.addEventListener("blur", () => files.save());

export const warmups = computed(() => review.queue(course, learner.value, session.value));
export const score = computed(() => review.score(course, learner.value));
/** The result of the warm-up answered last, until the learner moves on. */
export const warmupResult = signal(null);

export function answerWarmup(id, value) {
  const { progress: after, result } = review.answer(course, record.value.peek(), id, value);
  batch(() => {
    warmupResult.value = result;
    record.set(after);
  });
}

// Python

const everything = async () => {
  await files.ownLoaded;
  return { ...files.own.peek(), ...files.forPython() };
};
export const python = new Python(everything, (written) => {
  for (const [path, bytes] of Object.entries(written)) files.writeOwn(path, bytes);
});
export const ready = computed(() => python.status.value.phase === "ready");
const toPython = (path, content) => python.request("write", { files: { [path]: content } }).catch(() => {});
files.whenWritten(toPython);

const context = (l) => ({ path: l.file, lesson: l.id, setup: l.setup });

/** Runs and shows `run`, unless Python is busy. `run.done` settles when it ends. */
function start(run, type, payload, { instead = null, went } = {}) {
  if (python.busy.peek()) return null;
  show(run, instead);
  run.done = perform(run, python, type, { ...payload, columns: columns.peek() }, went);
  return run;
}

/** The last thing that ran from the code page: its file, or a check. */
export const latest = signal(null);

export function runFile() {
  const l = lesson.peek();
  if (!l || locked.peek() || python.busy.peek()) return;
  files.save();
  if (pose.peek() === "stand") reading.value = "output";
  latest.value = start(new Run("file", l.file, { lesson: l.id, path: l.file }), "run", { path: l.file });
}

/**
 * Runs a lesson's example.
 * @param {string} source as it reads now, perhaps with changed numbers
 * @param {string[]} before the lesson's earlier examples, which it may need
 * @param {Run | null} instead the run of the same example this one replaces
 */
export function runExample(source, before, instead = null) {
  const l = lesson.peek();
  if (!l || locked.peek()) return null;
  files.save();
  const run = new Run("example", source.split("\n").find((line) => line.trim()) ?? "", { lesson: l.id, source });
  run.slot = instead?.slot ?? run.id;
  return start(run, "snippet", { source, before, ...context(l) }, { instead });
}

export function runScratch(source) {
  const l = lesson.peek();
  files.save();
  const run = new Run("scratch", source.split("\n")[0], { lesson: l?.id, source });
  return start(run, "execute", { source, ...(l && !locked.peek() ? context(l) : {}) });
}

/** An instrument asks its own function again, with new text. */
export function rerunInstrument(callback, prompt) {
  return start(new Run("rerun", `“${prompt}”`), "rerun", { callback, prompt });
}

/** The report of the last check of the lesson that's open. */
export const report = signal(null);
/** Set for a moment when a lesson is passed for the first time. */
export const celebrating = signal(false);

export function check() {
  const l = lesson.peek();
  if (!l || locked.peek() || python.busy.peek()) return;
  files.save();
  if (pose.peek() === "stand") reading.value = "output";
  const run = new Run("check", `Check ${l.id}`, { lesson: l.id });
  const went = (found) => {
    const result = progress.check(record.value.peek(), l, found);
    run.report = found;
    run.newlyPassed = result.passed;
    batch(() => {
      if (lesson.peek() === l) report.value = found;
      record.set(result.progress);
      if (result.passed) celebrating.value = true;
    });
    return found.outcome === "passed";
  };
  latest.value = start(run, "check", { lesson: l.id, tests: l.tests }, { went });
}

export function stop() {
  python.stop();
}

export const clearOutput = () => {
  clear();
  latest.value = null;
};

export async function addOwnFile(path, content) {
  toPython(path, content);
  await files.writeOwn(path, content);
}

/** Part of the lesson to bring into view: "predict", "check" or "reflect". */
export const scrollTo = signal(null);
export function toPrediction() {
  go("lesson");
  scrollTo.value = "predict";
}

/** A question for the tutor to be asked, perhaps about an instrument's tensor. */
export const question = signal(null);
export function askAbout(text, tensor = null) {
  question.value = { text, tensor };
  go("tutor");
}

// A tap on a traceback goes to its line.

export const target = signal(null);
export function goToLine(path, line) {
  target.value = { path, line };
  go("code");
}

/** The last thing that went wrong in this lesson, for the tutor. */
export const lastProblem = computed(() => {
  for (const run of runs.value) {
    if (run.lesson !== lessonId.value || run.status.value === "running") continue;
    const error = run.error ?? run.report?.error;
    if (error) return error.traceback;
    const failing = run.report?.tests.filter((t) => t.outcome === "failed" || t.outcome === "error") ?? [];
    if (failing.length) return failing.map((t) => `${t.nodeid.split("::").at(-1)}: ${t.message ?? "failed"}`).join("\n");
    if (run.kind === "check" || run.kind === "file") return null; // it went right
  }
  return null;
});
