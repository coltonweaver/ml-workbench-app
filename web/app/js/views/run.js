// One run's output: text, values, errors, instruments and test results.
import { html, useState } from "../../vendor/ui.js";
import { Instrument } from "../instruments/instrument.js";
import { inline } from "../markdown.js";
import { go } from "../state/layout.js";
import * as bench from "../state/workbench.js";
import { Icon } from "./icons.js";

const LINES = 14;

export const seconds = (ms) => (ms < 950 ? `${Math.max(0.01, ms / 1000).toFixed(2)} s` : ms < 99_500 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms / 60_000)} min`);

/** Output that can be long: the start of it, and a way to see the rest. */
function Long({ text, kind, tail }) {
  const [open, setOpen] = useState(false);
  const lines = text.replace(/\n$/, "").split("\n");
  const cut = !open && lines.length > LINES + 3;
  const shown = !cut ? lines : tail ? lines.slice(-LINES) : lines.slice(0, LINES);
  return html`<div class="long">
    <pre class="out" data-kind=${kind}>${shown.join("\n")}</pre>
    ${cut && html`<button type="button" class="link" onClick=${() => setOpen(true)}>Show all ${lines.length.toLocaleString("en")} lines</button>`}
  </div>`;
}

function Problem({ part }) {
  const [open, setOpen] = useState(false);
  const { ename, evalue, where, traceback } = part;
  return html`<div class="problem" role="alert">
    <p class="problem-title"><${Icon} name="cross" size=${18} /><span><strong>${ename}</strong>${evalue && `: ${evalue}`}</span></p>
    <div class="row">
      ${where && html`<button type="button" class="button small" onClick=${() => bench.goToLine(where.file, where.line)}>
        ${where.file.split("/").at(-1)}, line ${where.line}</button>`}
      <button type="button" class="button small quiet" aria-expanded=${open} onClick=${() => setOpen(!open)}>
        ${open ? "Hide traceback" : "Traceback"}</button>
      <button type="button" class="button small quiet" onClick=${() => bench.askAbout("Why do I get this error?")}>Ask the tutor</button>
    </div>
    ${open && html`<pre class="out" data-kind="stderr">${traceback}</pre>`}
  </div>`;
}

/** The hidden tests' names say what they check: test_path_length as "Path length". */
const testName = (nodeid) => {
  const [name, parameters] = nodeid.split("::").at(-1).split("[");
  const words = name.replace(/^test_/, "").replaceAll("_", " ");
  return words[0].toUpperCase() + words.slice(1) + (parameters ? ` (${parameters.replace("]", "")})` : "");
};

export function Report({ report, brief = false }) {
  const failing = report.tests.filter((t) => t.outcome === "failed" || t.outcome === "error");
  const shown = brief ? failing : [...failing, ...report.tests.filter((t) => !failing.includes(t))];
  if (!report.tests.length) {
    return report.error ? html`<${Problem} part=${report.error} />`
      : html`<${Long} text=${report.output || "The tests didn't run."} kind="stderr" tail />`;
  }
  return html`<ul class="tests">
    ${shown.map((test) => {
      const passed = test.outcome === "passed";
      return html`<li data-outcome=${passed ? "passed" : test.outcome === "skipped" ? "skipped" : "failed"}>
        <${Icon} name=${passed ? "check" : test.outcome === "skipped" ? "minus" : "cross"} size=${18} />
        <div><span>${testName(test.nodeid)}<span class="sr"> ${passed ? "passed" : "failed"}</span></span>
          ${test.message && html`<pre class="out" data-kind="message">${test.message}</pre>`}</div>
      </li>`;
    })}
  </ul>`;
}

/** "3 of 5 checks passed". */
export const tally = (report) => (report.outcome === "passed" ? `All ${report.passed} checks passed`
  : report.tests.length ? `${report.failed} of ${report.passed + report.failed} checks failing` : "The checks couldn't run");

/** Everything a run has shown so far. */
export function Parts({ run }) {
  run.version.value; // eslint-disable-line no-unused-expressions -- redraw when output arrives
  const status = run.status.value;
  if (run.report) return html`<${Report} report=${run.report} />`;
  return html`<div class="parts">
    ${run.parts.map((part, i) => {
      if (part.kind === "text") return html`<${Long} key=${i} text=${part.text} kind=${part.name} tail=${status === "running"} />`;
      if (part.kind === "result") {
        return html`<div class="result" key=${i}>
          ${part.label && part.label !== part.text && run.kind !== "scratch" && html`<code class="result-label">${part.label.split("\n")[0]}</code>`}
          <${Long} text=${part.text} kind="result" /></div>`;
      }
      if (part.kind === "error") return html`<${Problem} key=${i} part=${part} />`;
      // By place, not by id, so that an instrument keeps its state when its code runs again.
      return html`<${Instrument} key=${`${part.type}-${i}`} part=${part} />`;
    })}
    ${status === "stopped" && html`<p class="note">Stopped. Python started over, so names from earlier runs are gone.</p>`}
    ${status === "ok" && !run.parts.length && html`<p class="note">${run.kind === "file" ? "It ran without printing anything." : "Done, nothing to show."}</p>`}
  </div>`;
}

export function CheckButton() {
  return html`<button type="button" class="button small" disabled=${bench.locked.value || Boolean(bench.python.busy.value)} onClick=${bench.check}>
    <${Icon} name="check" size=${18} />Check</button>`;
}

/** What a run is doing or how it went, in a few words; `brief` leaves the details to what's below. */
export function Status({ run, brief = false }) {
  run.version.value; // eslint-disable-line no-unused-expressions
  const status = run.status.value;
  const loading = bench.python.status.value;
  if (status === "running") {
    const percent = loading.phase === "loading" && loading.total ? `${Math.round((100 * loading.loaded) / loading.total)}%` : null;
    const wait = percent ? (brief ? percent : `Python is loading, ${percent}`)
      : loading.phase !== "ready" ? (brief ? "Starting" : "Python is starting") : run.kind === "check" ? "Checking" : "Running";
    return html`<span class="status" data-status="running"><span class="spinner" />${wait}</span>`;
  }
  if (run.report) {
    const passed = run.report.outcome === "passed";
    return html`<span class="status" data-status=${passed ? "ok" : "error"}><${Icon} name=${passed ? "check" : "cross"} size=${18} />${
      !brief ? tally(run.report) : passed ? "Passed" : "Failing"}</span>`;
  }
  return html`<span class="status" data-status=${status}>
    ${status === "error" ? html`<${Icon} name="cross" size=${18} />${brief ? "Error" : run.error?.ename ?? "Failed"}` : status === "stopped" ? "Stopped" : `Ran in ${seconds(run.ms)}`}
  </span>`;
}

/** A passed lesson, wherever the learner happens to be. */
export function PassedNote({ run }) {
  if (run.status.value === "running" || !run.newlyPassed) return null;
  return html`<div class="passed-note"><p>${inline("You've passed this lesson.")}</p>
    <button type="button" class="button accent small" onClick=${() => {
      go("lesson");
      bench.scrollTo.value = "reflect";
    }}>See what you built</button></div>`;
}
