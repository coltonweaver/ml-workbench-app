// The review queue and the prediction score, both computed from the record.
// The rules are the Mac app's (python/workbench_sidecar/review.py), and
// web/tests/state.mjs checks the two against each other.
//
// A concept missed in two separate checks comes back as one short problem in
// a later session. A right answer clears it until two new misses; a wrong one
// keeps it queued, with a different problem next time. Problems come only
// from lessons the learner has opened, so a warm-up never gives one away.
import { display, entry, grade, invalid, status } from "./progress.js";
import { parseStamp, stamp } from "./time.js";

const REPEATED = 2; // separate failed checks
const MAX_WARMUPS = 3;
export const CONFIDENCE = [
  { level: 0.5, label: "Guessing" },
  { level: 0.7, label: "Fairly sure" },
  { level: 0.9, label: "Sure" },
];

/** Failed checks per concept since it was last cleared, before `before` (ms). */
function misses(progress, before) {
  const runs = new Map();
  for (const m of progress.mistakes) {
    const at = parseStamp(m.at);
    if (at === null || at >= before) continue;
    for (const concept of m.concepts ?? []) {
      const cleared = parseStamp(progress.reviews?.[concept]?.cleared_at);
      if (cleared !== null && at <= cleared) continue;
      if (!runs.has(concept)) runs.set(concept, new Map());
      // Records from before attempts were numbered: the time is the run.
      const run = `${m.lesson}|${m.attempt ?? m.at}`;
      if (!runs.get(concept).has(run)) runs.get(concept).set(run, m);
    }
  }
  return [...runs].map(([concept, byRun]) => {
    let last = null;
    for (const m of byRun.values()) if (!last || parseStamp(m.at) > parseStamp(last.at)) last = m;
    return { concept, runs: byRun.size, at: parseStamp(last.at), message: last.message };
  });
}

/** Every problem that can review a concept, in the course's order. */
function problems(course, progress, concept) {
  const out = [];
  for (const lesson of course.lessons) {
    if (!lesson.concepts.includes(concept) || status(progress, lesson.id) === "new") continue;
    lesson.warmups.forEach((w, i) => out.push({ id: `${concept}|${lesson.id}|${i}`, lesson, problem: w.problem, explain: w.explain }));
    if (lesson.predict.kind !== "text") {
      out.push({ id: `${concept}|${lesson.id}|p`, lesson, problem: lesson.predict, explain: null });
    }
  }
  return out;
}

/** The warm-ups due, given when this session started (ms). */
export function queue(course, progress, session) {
  const due = misses(progress, session)
    .filter((m) => m.runs >= REPEATED)
    .sort((a, b) => b.runs - a.runs || b.at - a.at);
  const cards = [];
  for (const { concept, runs, message } of due) {
    const all = problems(course, progress, concept);
    if (!all.length) continue;
    const answered = progress.reviews?.[concept]?.history?.length ?? 0;
    const { id, lesson, problem } = all[answered % all.length];
    cards.push({
      id, concept, lesson, problem, mistakes: runs, message,
      context: id.endsWith("|p") ? lesson.hook : null, // a prediction needs its lesson's setup
    });
    if (cards.length === MAX_WARMUPS) break;
  }
  return cards;
}

/** Grades a warm-up and records the answer. */
export function answer(course, progress, id, value, now = stamp()) {
  const concept = id.split("|", 1)[0];
  const found = problems(course, progress, concept).find((p) => p.id === id);
  if (!found) throw new Error("That warm-up isn't in the queue any more.");
  const wrong = invalid(found.problem, value);
  if (wrong) throw new Error(wrong);
  const text = String(value).trim();
  const correct = grade(found.problem, text) === true;
  const before = progress.reviews?.[concept] ?? { history: [] };
  const review = { ...before, history: [...before.history, { warmup: id, value: text, correct, at: now }] };
  if (correct) review.cleared_at = now;
  return {
    progress: { ...progress, reviews: { ...progress.reviews, [concept]: review } },
    result: {
      id, concept, correct, lesson: found.lesson, explain: found.explain,
      yours: display(found.problem, text), answer: display(found.problem, found.problem.answer),
    },
  };
}

// The prediction score: every prediction whose lesson is passed, since only
// then is the answer out.

export function score(course, progress) {
  const graded = [];
  for (const lesson of course.lessons) {
    const e = entry(progress, lesson.id);
    if (e.status !== "passed" || !e.prediction || lesson.predict.kind === "text") continue;
    graded.push({
      lesson: lesson.id,
      correct: grade(lesson.predict, e.prediction.value),
      confidence: e.prediction.confidence ?? null,
      at: parseStamp(e.prediction.submitted_at) ?? -Infinity,
    });
  }
  graded.sort((a, b) => a.at - b.at || 0);
  return calibration(graded);
}

const mean = (values) => values.reduce((a, b) => a + b, 0) / values.length;

export function calibration(graded) {
  const rated = graded.filter((g) => g.confidence != null);
  const buckets = [];
  for (const { level } of CONFIDENCE) {
    const members = rated.filter((g) => nearest(g.confidence) === level);
    if (members.length) buckets.push({ confidence: level, count: members.length, hitRate: mean(members.map((g) => Number(g.correct))) });
  }
  let hits = 0;
  const history = graded.map((g, i) => ({ ...g, hitRate: (hits += Number(g.correct)) / (i + 1) }));
  return {
    count: graded.length,
    correct: hits,
    hitRate: graded.length ? hits / graded.length : null,
    rated: rated.length,
    brier: rated.length ? mean(rated.map((g) => (g.confidence - Number(g.correct)) ** 2)) : null,
    // More sure than right when positive.
    overconfidence: rated.length ? mean(rated.map((g) => g.confidence)) - mean(rated.map((g) => Number(g.correct))) : null,
    buckets,
    history,
  };
}

const nearest = (confidence) =>
  CONFIDENCE.map((c) => c.level).reduce((a, b) => (Math.abs(b - confidence) < Math.abs(a - confidence) ? b : a));

/** One sentence on how well calibrated the learner is. */
export function verdict({ count, correct, rated, overconfidence }) {
  if (!count) return "Your score starts once you've passed a lesson you made a prediction for.";
  if (overconfidence === null || rated < 5) {
    return `Right ${correct} of ${count}. Say how sure you are when you predict, and after five you'll see how well calibrated you are.`;
  }
  const points = Math.round(Math.abs(overconfidence) * 100);
  if (points <= 10) return `Well calibrated: your confidence is within ${points} points of how often you're right.`;
  return overconfidence > 0
    ? `Overconfident: your confidence runs ${points} points above how often you're right.`
    : `Underconfident: you're right ${points} points more often than your confidence says.`;
}

const ACRONYMS = new Set(["kv", "mlp", "gpt", "cnn", "gpu", "sft", "dpo", "ddp", "ttft", "int8", "int4", "fp16", "bf16", "gelu"]);

/** "kv-cache" as "KV cache". */
export function conceptName(concept) {
  const name = concept.split("-").map((word) => (ACRONYMS.has(word) ? word.toUpperCase() : word)).join(" ");
  return name[0].toUpperCase() + name.slice(1);
}
