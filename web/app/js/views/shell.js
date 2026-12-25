// The frame around the pages: bars, dock or rail, the line at the hinge.
import { html, signal, useRef } from "../../vendor/ui.js";
import { coding, go, home, keyboardTop, pose, reading, screen, setSplit, split, typing, visible } from "../state/layout.js";
import * as bench from "../state/workbench.js";
import { CodePage, openFile, path } from "./code.js";
import { Confetti } from "./confetti.js";
import { Menu, menu } from "./files.js";
import { HomePage } from "./home.js";
import { Icon } from "./icons.js";
import { LessonPage } from "./lesson.js";
import { OutputPage } from "./output.js";
import { TutorPage } from "./tutor.js";

const READING = [["lesson", "Lesson"], ["output", "Output"], ["tutor", "Tutor"]];

export function App() {
  const pages = visible.value;
  const style = `--split:${split.value}px;--middle:${screen.value.hinge}px;--clear:${typing.value ? `${keyboardTop.value}px` : "100%"}`;
  const page = (name, content) => html`<section class="page" data-page=${name} hidden=${!pages.has(name)}>${content}</section>`;
  return html`<div class="app" data-pose=${pose.value} data-home=${home.value} data-typing=${typing.value} data-pages=${[...pages].join(" ")} style=${style}>
    <${Bars} />
    ${page("home", html`<${HomePage} />`)}
    ${page("lesson", html`<${LessonPage} />`)}
    ${page("output", html`<${OutputPage} />`)}
    ${page("tutor", html`<${TutorPage} />`)}
    ${page("code", html`<${CodePage} />`)}
    <${Hinge} />
    <${Dock} />
    <${Menu} />
    <${Confetti} />
  </div>`;
}

const Contents = () => html`<button type="button" class="button icon-only quiet" aria-label="All lessons" onClick=${() => go("home")}><${Icon} name="contents" /></button>`;
const More = () => html`<button type="button" class="button icon-only quiet" aria-label="Files" onClick=${() => (menu.value = true)}><${Icon} name="more" /></button>`;

function Bars() {
  const lesson = bench.lesson.value;
  if (home.value || !lesson || pose.value === "rail") return null;
  if (pose.value === "fold") {
    return html`<header class="bar"><${Contents} />
      ${coding.value ? html`<${FileName} lesson=${lesson} /><${CheckButton} />`
        : html`<div class="bar-title"><span>${lesson.id}</span> ${lesson.title}</div>`}
      <${More} /></header>`;
  }
  return html`
    <header class="bar" data-side="reading"><${Contents} />
      <div class="tabs" role="tablist" aria-label="Reading side">${READING.map(([name, label]) => html`<button type="button" role="tab"
        aria-selected=${reading.value === name} onClick=${() => go(name)}><${Icon} name=${name} size=${20} /><span>${label}</span></button>`)}</div></header>
    <header class="bar" data-side="code"><${FileName} lesson=${lesson} /><${CheckButton} /><${RunButton} /><${More} /></header>`;
}

function FileName({ lesson }) {
  const all = [lesson.file, ...lesson.also.map((f) => f.path)];
  if (all.length === 1) return html`<div class="bar-title"><code>${lesson.file.split("/").at(-1)}</code></div>`;
  return html`<div class="bar-title tabs" role="tablist" aria-label="Files">${all.map((file) => html`<button type="button" role="tab"
    aria-selected=${path.value === file} onClick=${() => (openFile.value = file)}><code>${file.split("/").at(-1)}</code></button>`)}</div>`;
}

function CheckButton() {
  const busy = Boolean(bench.python.busy.value);
  const locked = bench.locked.value;
  return html`<button type="button" class="button small" disabled=${locked || busy} onClick=${bench.check}>
    <${Icon} name="check" size=${18} />Check</button>`;
}

/** What the Run button says and does now. */
function runState() {
  const status = bench.python.status.value;
  const share = status.phase === "loading" ? (status.total ? status.loaded / status.total : 0) : null;
  if (status.phase === "failed") return { icon: "again", label: "Reload", act: () => bench.python.start(), share: null };
  if (bench.locked.value) return { icon: "lock", label: "Predict first", act: bench.toPrediction, share };
  if (bench.python.busy.value) return { icon: "stop", label: "Stop", act: bench.stop, share };
  return { icon: "play", label: share === null ? "Run" : `${Math.round(share * 100)}%`, act: bench.runFile, share };
}

function RunButton() {
  const { icon, label, act, share } = runState();
  return html`<button type="button" class="button accent small run-button" onClick=${act} title="⌘↩">
    <${Icon} name=${icon} size=${18} />${label === "Predict first" ? "Run" : label}
    ${share !== null && html`<span class="fill" style=${`width:${share * 100}%`} />`}</button>`;
}

/** The outer screen's way around: a dock, or a rail when it's on its side. */
function Dock() {
  if (home.value || typing.value || (pose.value !== "fold" && pose.value !== "rail")) return null;
  const { icon, label, act, share } = runState();
  const now = coding.value ? "code" : reading.value;
  const item = (name, text) => html`<button type="button" class="dock-item" aria-current=${now === name ? "page" : undefined} onClick=${() => go(name)}>
    <${Icon} name=${name} /><span>${text}</span></button>`;
  const circle = 2 * Math.PI * 25;
  return html`<nav class="dock" aria-label="Pages">
    ${pose.value === "rail" && html`<${Contents} />`}
    ${item("lesson", "Lesson")}${item("code", "Code")}
    <button type="button" class="dock-run" data-kind=${icon} aria-label=${label} onClick=${act}>
      <span class="disc"><${Icon} name=${icon} size=${24} />
        ${share !== null && html`<svg class="ring" viewBox="0 0 54 54" aria-hidden="true"><circle cx="27" cy="27" r="25"
          stroke-dasharray=${`${share * circle} ${circle}`} /></svg>`}</span>
      <span>${label === "Predict first" ? "Predict" : label}</span></button>
    ${item("output", "Output")}${item("tutor", "Tutor")}
  </nav>`;
}

const dragging = signal(false);

/** The line between the halves of an open phone. Drag it, or tap it twice to put it back on the hinge. */
function Hinge() {
  const last = useRef(0);
  if (home.value || typing.value || (pose.value !== "book" && pose.value !== "stand")) return null;
  const across = pose.value === "book";
  const start = (event) => {
    event.preventDefault();
    if (event.timeStamp - last.current < 350) setSplit(null);
    last.current = event.timeStamp;
    const target = event.currentTarget;
    target.setPointerCapture(event.pointerId);
    dragging.value = true;
    const from = across ? event.clientX : event.clientY;
    const offset = split.peek() - from;
    const move = (e) => {
      const at = across ? e.clientX : e.clientY;
      if (Math.abs(at - from) > 3 || dragging.moved) {
        dragging.moved = true;
        setSplit(at + offset);
      }
    };
    const end = () => {
      target.removeEventListener("pointermove", move);
      dragging.value = false;
      dragging.moved = false;
    };
    target.addEventListener("pointermove", move);
    target.addEventListener("pointerup", end, { once: true });
    target.addEventListener("pointercancel", end, { once: true });
  };
  const nudge = (event) => {
    const step = { ArrowLeft: -20, ArrowUp: -20, ArrowRight: 20, ArrowDown: 20 }[event.key];
    if (step) setSplit(split.peek() + step);
  };
  const { width, height } = screen.value;
  return html`<div class="hinge" role="separator" tabindex="0" aria-label="Resize the two halves" aria-orientation=${across ? "vertical" : "horizontal"}
    aria-valuenow=${Math.round((100 * split.value) / (across ? width : height))} data-dragging=${dragging.value} onPointerDown=${start} onKeyDown=${nudge}><span /></div>`;
}
