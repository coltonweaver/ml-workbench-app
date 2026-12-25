// Everything that ran this visit, newest first, and a place to try a line.
import { html, useSignal } from "../../vendor/ui.js";
import { remembered } from "../state/device.js";
import { pose, visible } from "../state/layout.js";
import { runs } from "../state/runs.js";
import * as bench from "../state/workbench.js";
import { SmallEditor } from "./example.js";
import { Icon } from "./icons.js";
import { CheckButton, Parts, PassedNote, Status } from "./run.js";

const OPEN = 3; // newer runs show their output, older ones wait for a tap

const TITLES = {
  file: (run) => html`<code>${run.title.split("/").at(-1)}</code>`,
  check: () => "Check",
  rerun: (run) => run.title,
};

function RunCard({ run, open }) {
  const toggled = useSignal(null);
  const shown = toggled.value ?? open;
  const time = new Date(run.at).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  return html`<article class="run" data-status=${run.status.value}>
    <header><button type="button" class="run-title" aria-expanded=${shown} onClick=${() => (toggled.value = !shown)}>
      <${Icon} name=${shown ? "down" : "right"} size=${16} />
      <span class="run-name">${(TITLES[run.kind] ?? (() => html`<code>${run.title}</code>`))(run)}</span>
      <${Status} run=${run} brief /><time>${time}</time></button></header>
    ${shown && html`<${PassedNote} run=${run} /><${Parts} run=${run} />`}
  </article>`;
}

export function OutputPage() {
  const list = runs.value;
  const shown = visible.value.has("output");
  return html`<div class="output-page">
    <div class="feed">
      <header class="page-head"><h1>Output</h1><span class="spring" />
        ${pose.value === "rail" && bench.lesson.value && html`<${CheckButton} />`}
        ${list.length > 0 && html`<button type="button" class="button small quiet" disabled=${Boolean(bench.python.busy.value)} onClick=${bench.clearOutput}>Clear</button>`}
      </header>
      ${!list.length && html`<p class="empty">What your code prints, draws and gets wrong shows up here. Run your file, or an example in the lesson.</p>`}
      ${shown && list.map((run, i) => html`<${RunCard} key=${run.slot ?? run.id} run=${run} open=${i < OPEN} />`)}
    </div>
    <${Scratch} />
  </div>`;
}

const text = remembered("line", ""); // not run yet

/** One line, or a few, run in the same session as the file. */
function Scratch() {
  const busy = Boolean(bench.python.busy.value);
  const locked = bench.lesson.value && bench.locked.value;
  const run = () => {
    if (!text.peek().trim() || busy || locked) return;
    if (bench.runScratch(text.peek())) text.value = "";
  };
  return html`<div class="composer">
    <${SmallEditor} label="Try some Python" hint=${locked ? "Unlocks once you've predicted" : "Try a line of Python"} text=${text.value}
      onChange=${(value) => (text.value = value)} onRun=${run} />
    <button type="button" class="button accent icon-only" aria-label="Run this line" disabled=${!text.value.trim() || busy || locked} onClick=${run}>
      <${Icon} name="play" /></button>
  </div>`;
}
