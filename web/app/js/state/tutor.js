// The tutor: Claude, asked through the artifact on the learner's own account.
import { batch, effect, signal } from "../../vendor/ui.js";
import { RULES, describe } from "./context.js";
import * as files from "./files.js";
import { remembered } from "./storage.js";
import * as bench from "./workbench.js";

const MAX_TURNS = 40;

/** null until we know; false where Claude can't be asked. */
export const available = signal(null);
let sample = null;
export async function connect() {
  sample = (await window.claude?.use("sample")) ?? null;
  available.value = Boolean(sample);
}

/** @type {import("../../vendor/ui.js").Signal<{ role: "user" | "assistant", text: string }[]>} */
export const turns = remembered("chat", []);
/** The answer as it is written, or null when nothing is. */
export const answer = signal(null);
export const trouble = signal(null);
let current = null;

const WORDS = {
  not_granted: "The tutor needs your permission to ask Claude. Reload the page to be asked again.",
  sampling_disabled: "Claude isn't available for this account.",
  rate_limited: "That's a lot of questions at once, or your usage limit. Wait a moment and ask again.",
  session_expired: "Your Claude session has ended. Sign in again, then ask once more.",
  refused: "Claude declined to answer this one. Try putting it differently.",
  prompt_too_large: "This conversation has grown too long. Start a new one.",
  empty_completion: "No answer came back. Try asking in a simpler way.",
};

export async function ask(text, tensor = null) {
  const question = text.trim() || (tensor ? "Explain this tensor." : "");
  if (!question || !sample || current) return;
  files.save();
  const lesson = bench.lesson.peek();
  const context = describe({
    lesson, tensor, progress: bench.learner.peek(), problem: bench.lastProblem.peek(),
    code: lesson ? files.text(lesson.file) : null,
    also: (lesson?.also ?? []).filter((f) => files.edited(f.path)).map((f) => ({ path: f.path, text: files.text(f.path) })),
  });
  const before = turns.peek().slice(-MAX_TURNS);
  while (before[0]?.role === "assistant") before.shift();
  const abort = new AbortController();
  current = abort;
  batch(() => {
    turns.value = [...before, { role: "user", text: question }];
    answer.value = "";
    trouble.value = null;
  });
  let reply = "";
  try {
    const result = await sample([
      { role: "user", content: RULES },
      ...before.map((turn) => ({ role: turn.role, content: turn.text })),
      { role: "user", content: context ? `${context}\n\n${question}` : question },
    ], { cache: false, signal: abort.signal, onText: (update) => (answer.value = update.text) });
    reply = result.text;
    if (result.truncated) trouble.value = "That answer was cut short.";
  } catch (error) {
    reply = error?.text ?? "";
    if (error?.code !== "cancelled") trouble.value = WORDS[error?.code] ?? "The answer broke off. Ask again in a moment.";
  }
  current = null;
  batch(() => {
    if (reply) turns.value = [...turns.peek(), { role: "assistant", text: reply }];
    answer.value = null;
  });
}

export const stop = () => current?.abort();

export function startOver() {
  stop();
  turns.value = [];
  trouble.value = null;
}

// "Ask the tutor" buttons elsewhere in the page.
effect(() => {
  const asked = bench.question.value;
  if (!asked || available.value === null) return;
  bench.question.value = null;
  if (available.peek()) queueMicrotask(() => ask(asked.text, asked.tensor));
});
