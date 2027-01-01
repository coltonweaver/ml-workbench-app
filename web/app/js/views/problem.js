// A question with one answer: a lesson's prediction or a warm-up.
import { html, useId } from "../../vendor/ui.js";
import { inline } from "../markdown.js";
import { CONFIDENCE } from "../state/review.js";
import { Icon } from "./icons.js";

export const Prompt = ({ problem }) => problem.prompt.split(/\n\s*\n/).map((text) =>
  html`<p class="prompt">${inline(text.replace(/\s*\n\s*/g, " "))}</p>`);

/**
 * @param {{ problem: import("../state/progress.js").Problem, value: string, onChange: (value: string) => void, onSubmit?: () => void }} props
 */
export function AnswerField({ problem, value, onChange, onSubmit }) {
  const id = useId();
  if (problem.kind === "choice") {
    return html`<div class="options" role="radiogroup" aria-label="Options">
      ${problem.options.map((option, i) => html`<label class="option">
        <input type="radio" name=${id} checked=${value === String(i)} onChange=${() => onChange(String(i))} />
        <span>${inline(option)}</span>
      </label>`)}
    </div>`;
  }
  const submit = (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      event.currentTarget.blur();
      onSubmit?.();
    }
  };
  if (problem.kind === "text") {
    return html`<textarea class="field" rows="3" aria-label="Your answer" value=${value} onInput=${(e) => onChange(e.currentTarget.value)} />`;
  }
  // The phone's number pad has no minus sign.
  const negative = value.trim().startsWith("-");
  return html`<div class="number-field">
    <button type="button" class="button quiet square" aria-label=${negative ? "Make it positive" : "Make it negative"}
      onClick=${() => onChange(negative ? value.trim().slice(1) : `-${value.trim()}`)}>±</button>
    <input class="field" inputmode="decimal" enterkeyhint="done" autocomplete="off" aria-label="Your answer, a number"
      placeholder="A number" value=${value} onInput=${(e) => onChange(e.currentTarget.value)} onKeyDown=${submit} />
  </div>`;
}

/** How sure the learner is, which the prediction score needs. */
export function Confidence({ value, onChange }) {
  return html`<fieldset class="confidence">
    <legend>How sure are you?</legend>
    <div class="segments">
      ${CONFIDENCE.map(({ level, label }) => html`<button type="button" class="segment" aria-pressed=${value === level}
        onClick=${() => onChange(value === level ? null : level)}>
        <span>${label}</span><small>${level * 100}%</small>
      </button>`)}
    </div>
  </fieldset>`;
}

/** Whether an answer was right: an icon and words, never color alone. */
export const Verdict = ({ correct, right, wrong }) => html`<p class="verdict" data-correct=${correct}>
  <${Icon} name=${correct ? "check" : "cross"} size=${18} />${correct ? right : wrong}
</p>`;
