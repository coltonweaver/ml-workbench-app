// The learner's record, in the format of the Mac app's progress.json, so a
// record can move between the two. Everything here is a plain function from
// one record to the next; saving is storage.js's job.
import { parseStamp, stamp } from "./time.js";

/**
 * @typedef {{ value: string, submitted_at: string, confidence?: number }} Prediction
 * @typedef {{ status: "new" | "in_progress" | "passed", attempts: number, prediction: Prediction | null,
 *             opened_at?: string, passed_at?: string }} Entry
 * @typedef {{ lesson: string, concepts: string[], test: string, message: string | null, attempt: number, at: string }} Mistake
 * @typedef {{ warmup: string, value: string, correct: boolean, at: string }} Answer
 * @typedef {{ lessons: Record<string, Entry>, mistakes: Mistake[],
 *             reviews?: Record<string, { history: Answer[], cleared_at?: string }> }} Progress
 * @typedef {{ kind: "choice" | "number" | "text", prompt: string, options: string[] | null, answer: any, tolerance: number }} Problem
 */

/** @type {Progress} */
export const EMPTY = Object.freeze({ lessons: {}, mistakes: [], reviews: {} });
const NEW = Object.freeze({ status: "new", attempts: 0, prediction: null });
const RANK = { new: 0, in_progress: 1, passed: 2 };
// Documents have a size limit, and nobody reviews last year's mistakes.
const MAX_MISTAKES = 500;
const MAX_MESSAGE = 500;

/** @returns {Entry} */
export const entry = (progress, id) => progress.lessons[id] ?? NEW;
export const status = (progress, id) => entry(progress, id).status ?? "new";

const withEntry = (progress, id, changes) => ({
  ...progress,
  lessons: { ...progress.lessons, [id]: { ...entry(progress, id), ...changes } },
});

export function open(progress, id, now = stamp()) {
  return status(progress, id) === "new" ? withEntry(progress, id, { status: "in_progress", opened_at: now }) : progress;
}

// Problems

const number = (value) => {
  const text = String(value).trim().replace(",", ".").replace("−", "-");
  return /^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i.test(text) ? Number(text) : NaN;
};

/** Right, wrong, or null for free text. @param {Problem} problem */
export function grade(problem, value) {
  if (problem.kind === "choice") return String(value).trim() === String(problem.answer);
  if (problem.kind === "number") {
    const v = number(value);
    if (Number.isNaN(v)) return false;
    const a = Number(problem.answer);
    return Math.abs(v - a) <= (a ? problem.tolerance * Math.abs(a) : problem.tolerance);
  }
  return null;
}

/** An answer as text: the option's words, not its index. @param {Problem} problem */
export function display(problem, value) {
  if (problem.kind === "choice") return problem.options?.[Number(value)] ?? String(value);
  return String(value);
}

/** What's wrong with an answer before it's graded, or null. @param {Problem} problem */
export function invalid(problem, value) {
  const text = String(value ?? "").trim();
  if (!text) return problem.kind === "choice" ? "Pick one of the options." : "Write your answer first.";
  if (problem.kind === "number" && Number.isNaN(number(text))) return `“${text}” isn't a number.`;
  if (problem.kind === "choice" && !(/^\d+$/.test(text) && Number(text) < problem.options.length)) {
    return "Pick one of the options.";
  }
  return null;
}

/** Records a prediction. There is one per lesson, and it stays. */
export function predict(progress, lesson, value, confidence = null, now = stamp()) {
  const problem = invalid(lesson.predict, value);
  if (problem) throw new Error(problem);
  if (entry(progress, lesson.id).prediction) throw new Error("A prediction is already recorded for this lesson.");
  const text = String(value).trim();
  /** @type {Prediction} */
  const prediction = { value: lesson.predict.kind === "number" ? String(number(text)) : text, submitted_at: now };
  if (confidence != null && lesson.predict.kind !== "text") {
    if (!(confidence > 0 && confidence <= 1)) throw new Error("Confidence is a chance between 0 and 1.");
    prediction.confidence = confidence;
  }
  return withEntry(progress, lesson.id, { prediction });
}

/** How the prediction turned out. Known only once the lesson is passed. */
export function feedback(progress, lesson) {
  const { prediction, status } = entry(progress, lesson.id);
  if (status !== "passed" || !prediction) return null;
  return {
    correct: grade(lesson.predict, prediction.value),
    yours: display(lesson.predict, prediction.value),
    answer: lesson.predict.kind === "text" ? null : display(lesson.predict, lesson.predict.answer),
  };
}

/**
 * Records a run of the hidden tests.
 * @returns {{ progress: Progress, passed: boolean }} `passed` on the first pass only
 */
export function check(progress, lesson, report, now = stamp()) {
  const before = entry(progress, lesson.id);
  const attempts = (before.attempts ?? 0) + 1;
  if (report.outcome === "passed") {
    const first = before.status !== "passed";
    const changes = first ? { attempts, status: "passed", passed_at: now } : { attempts };
    return { progress: withEntry(progress, lesson.id, changes), passed: first };
  }
  const mistakes = report.tests
    .filter((test) => test.outcome === "failed" || test.outcome === "error")
    .map((test) => ({
      lesson: lesson.id,
      concepts: lesson.concepts,
      test: test.nodeid.split("::").at(-1),
      message: test.message?.slice(0, MAX_MESSAGE) ?? null,
      attempt: attempts, // one run can fail several tests
      at: now,
    }));
  return {
    progress: { ...withEntry(progress, lesson.id, { attempts }), mistakes: [...progress.mistakes, ...mistakes].slice(-MAX_MISTAKES) },
    passed: false,
  };
}

// Merging. The same record is written from the folded phone, the Mac and an
// imported file. A merge never loses a pass, a prediction or a mistake, and
// gives the same record whichever side comes first.

const earliest = (a, b) => {
  if (!a || !b) return a ?? b;
  const [x, y] = [parseStamp(a), parseStamp(b)];
  return x === y ? (a < b ? a : b) : x < y ? a : b;
};
const latest = (a, b) => (!a || !b ? a ?? b : earliest(a, b) === a ? b : a);

const union = (a, b, key) => {
  const seen = new Map();
  for (const item of [...a, ...b]) if (!seen.has(key(item))) seen.set(key(item), item);
  return [...seen.values()].sort((x, y) => (parseStamp(x.at) ?? 0) - (parseStamp(y.at) ?? 0) || (key(x) < key(y) ? -1 : 1));
};

function mergeEntries(a = NEW, b = NEW) {
  const prediction = !a.prediction || !b.prediction ? a.prediction ?? b.prediction ?? null
    : earliest(a.prediction.submitted_at, b.prediction.submitted_at) === a.prediction.submitted_at ? a.prediction : b.prediction;
  const out = {
    status: RANK[a.status] >= RANK[b.status] ? a.status : b.status,
    attempts: Math.max(a.attempts ?? 0, b.attempts ?? 0),
    prediction,
  };
  const opened = earliest(a.opened_at, b.opened_at);
  const passed = earliest(a.passed_at, b.passed_at);
  if (opened) out.opened_at = opened;
  if (passed) out.passed_at = passed;
  return out;
}

function mergeReviews(a, b) {
  if (!a || !b) return a ?? b;
  const out = { history: union(a.history ?? [], b.history ?? [], (h) => `${h.at}|${h.warmup}|${h.value}`) };
  const cleared = latest(a.cleared_at, b.cleared_at);
  if (cleared) out.cleared_at = cleared;
  return out;
}

const mergeMaps = (a = {}, b = {}, merge) =>
  Object.fromEntries([...new Set([...Object.keys(a), ...Object.keys(b)])].sort().map((k) => [k, merge(a[k], b[k])]));

/** @param {Progress} a @param {Progress} b @returns {Progress} */
export function merge(a, b) {
  return {
    lessons: mergeMaps(a.lessons, b.lessons, mergeEntries),
    mistakes: union(a.mistakes ?? [], b.mistakes ?? [], (m) => `${m.at}|${m.lesson}|${m.attempt}|${m.test}`).slice(-MAX_MISTAKES),
    reviews: mergeMaps(a.reviews, b.reviews, mergeReviews),
  };
}

/**
 * A record from somewhere else: an older version of the page, or the Mac's
 * progress.json. Drops whatever doesn't fit; null if it isn't a record at all.
 */
export function read(data, course) {
  if (typeof data !== "object" || data === null || typeof data.lessons !== "object" || data.lessons === null) return null;
  const lessons = {};
  for (const [id, e] of Object.entries(data.lessons)) {
    if (!course.byId.has(id) || typeof e !== "object" || e === null || !(e.status in RANK)) continue;
    const p = e.prediction;
    lessons[id] = {
      status: e.status,
      attempts: Number.isInteger(e.attempts) ? e.attempts : 0,
      prediction: p && p.value != null && !invalid(course.byId.get(id).predict, p.value)
        ? { value: String(p.value), submitted_at: String(p.submitted_at ?? ""),
            ...(p.confidence > 0 && p.confidence <= 1 ? { confidence: Number(p.confidence) } : {}) }
        : null,
      ...(parseStamp(e.opened_at) != null ? { opened_at: e.opened_at } : {}),
      ...(parseStamp(e.passed_at) != null ? { passed_at: e.passed_at } : {}),
    };
  }
  const mistakes = (Array.isArray(data.mistakes) ? data.mistakes : [])
    .filter((m) => m && course.byId.has(m.lesson) && parseStamp(m.at) != null)
    .map((m) => ({
      lesson: m.lesson,
      concepts: (Array.isArray(m.concepts) ? m.concepts : []).map(String),
      test: String(m.test ?? ""),
      message: m.message == null ? null : String(m.message),
      ...(m.attempt == null ? {} : { attempt: Number(m.attempt) }),
      at: m.at,
    }));
  const reviews = {};
  for (const [concept, r] of Object.entries(data.reviews ?? {})) {
    if (!r || !Array.isArray(r.history)) continue;
    reviews[concept] = {
      history: r.history.filter((h) => h && parseStamp(h.at) != null)
        .map((h) => ({ warmup: String(h.warmup), value: String(h.value), correct: Boolean(h.correct), at: h.at })),
      ...(parseStamp(r.cleared_at) != null ? { cleared_at: r.cleared_at } : {}),
    };
  }
  return { lessons, mistakes, reviews };
}
