// Code in a lesson that runs where it stands. Its numbers can be turned: drag
// one sideways and the result follows.
import { html, useLayoutEffect, useMemo, useRef, useSignal } from "../../vendor/ui.js";
import { numbers, paint, stepOf, turned } from "../editor/colors.js";
import { createEditor } from "../editor/editor.js";
import * as bench from "../state/workbench.js";
import { Icon } from "./icons.js";
import { Parts, Status, seconds } from "./run.js";

const PIXELS_PER_STEP = 9;
const LIVE = 400; // ms; a faster example runs while a number is being turned

/**
 * Colored code, a block per line so that long lines wrap under their own indentation.
 * @param {{ text: string, onTurn?: (event: PointerEvent, number: object) => void, onNudge?: Function }} props
 */
export function Code({ text, onTurn, onNudge }) {
  const lines = useMemo(() => {
    const turnable = onTurn ? numbers(text) : [];
    const spans = paint(text);
    let start = 0;
    let next = 0;
    return text.split("\n").map((line) => {
      const end = start + line.length;
      const pieces = [];
      let at = start;
      for (; next < spans.length && spans[next].from < end; next++) {
        const { kind } = spans[next];
        const [from, to] = [Math.max(spans[next].from, start), Math.min(spans[next].to, end)];
        if (from > at) pieces.push(text.slice(at, from));
        const number = turnable.findIndex((n) => n.from === from && n.to === to);
        pieces.push(number < 0 ? html`<span class=${`py-${kind}`}>${text.slice(from, to)}</span>`
          : { index: number, literal: text.slice(from, to), from, to });
        at = to;
        if (spans[next].to > end) break; // a long string goes on in the next line
      }
      if (at < end) pieces.push(text.slice(at, end));
      start = end + 1;
      return { indent: /^ */.exec(line)[0].length, pieces };
    });
  }, [text, Boolean(onTurn)]);
  return html`<pre class="code"><code>${lines.map(({ indent, pieces }) => html`<span class="line" style=${`--in:${indent}`}>${
    pieces.map((piece) => (piece.literal === undefined ? piece
      : html`<span key=${`n${piece.index}`} class="py-number turn" role="slider" tabindex="0" aria-label="A number in the example"
          aria-valuenow=${Number(piece.literal)} aria-valuetext=${piece.literal}
          onPointerDown=${(event) => onTurn(event, piece)} onKeyDown=${(event) => onNudge(event, piece)}>${piece.literal}</span>`))}</span>`)}</code></pre>`;
}

/** A CodeMirror that belongs to a component. */
export function SmallEditor({ text, label, hint, onChange, onRun, focus = false }) {
  const holder = useRef();
  const latest = useRef({});
  latest.current = { onChange, onRun };
  const editor = useRef();
  useLayoutEffect(() => {
    editor.current = createEditor(holder.current, {
      label, hint, small: true,
      onChange: (value) => latest.current.onChange?.(value),
      onRun: () => latest.current.onRun?.(),
    });
    editor.current.show("example", text);
    if (focus) editor.current.view.focus();
    return () => editor.current.view.destroy();
  }, []);
  // Before another key can arrive: a newer text in the editor would be lost to this one.
  useLayoutEffect(() => editor.current.show("example", text), [text]);
  return html`<div class="small-editor" ref=${holder} />`;
}

/** @param {{ source: string, before: string[] }} props `before` holds the lesson's earlier examples */
export function Example({ source, before }) {
  const text = useSignal(source);
  const editing = useSignal(false);
  const run = useSignal(null); // the last one
  const shown = useSignal(null); // the one on screen: the last that has something to show
  const turning = useRef(null);
  const locked = bench.locked.value;
  const busy = bench.python.busy.value;
  const changed = text.value.trimEnd() !== source.trimEnd();

  const start = () => {
    const next = bench.runExample(text.peek(), before, run.peek());
    if (!next) return;
    run.value = next;
    shown.value ??= next;
    next.done.then(() => {
      if (run.peek() !== next) return;
      shown.value = next;
      // The number moved on while this ran.
      if (turning.current && text.peek() !== next.source && next.ms < LIVE) start();
    });
  };

  const change = (number, literal) => {
    const now = text.peek();
    const end = number.from + turning.current.length;
    text.value = now.slice(0, number.from) + literal + now.slice(end);
    turning.current.length = literal.length;
  };

  const turn = (event, number) => {
    if (event.button || locked) return;
    event.preventDefault();
    const target = event.currentTarget;
    target.setPointerCapture(event.pointerId);
    const literal = text.peek().slice(number.from, number.to);
    const step = stepOf(literal);
    turning.current = { length: literal.length, steps: 0 };
    target.classList.add("turning");
    const move = (e) => {
      const steps = Math.round((e.clientX - event.clientX) / PIXELS_PER_STEP);
      if (steps === turning.current.steps) return;
      turning.current.steps = steps;
      change(number, turned(literal, step, steps));
      if (run.peek()?.status.peek() !== "running" && (run.peek()?.ms ?? 0) < LIVE && bench.ready.peek()) start();
    };
    const end = () => {
      target.removeEventListener("pointermove", move);
      target.classList.remove("turning");
      const moved = turning.current.steps !== 0;
      turning.current = null;
      if (!moved) return;
      const running = run.peek()?.status.peek() === "running" ? run.peek().done : Promise.resolve();
      running.then(() => run.peek()?.source !== text.peek() && start());
    };
    target.addEventListener("pointermove", move);
    target.addEventListener("pointerup", end, { once: true });
    target.addEventListener("pointercancel", end, { once: true });
  };

  const nudge = (event, number) => {
    const direction = { ArrowUp: 1, ArrowRight: 1, ArrowDown: -1, ArrowLeft: -1 }[event.key];
    if (!direction || locked) return;
    event.preventDefault();
    const literal = text.peek().slice(number.from, number.to);
    turning.current = { length: literal.length };
    change(number, turned(literal, stepOf(literal), direction));
    turning.current = null;
    if (!bench.python.busy.peek()) start();
  };

  const current = run.value;
  const running = current?.status.value === "running";
  return html`<figure class="example" data-locked=${locked}>
    ${editing.value
      ? html`<${SmallEditor} label="Example" text=${text.value} focus onChange=${(value) => (text.value = value)} onRun=${start} />`
      : html`<${Code} text=${text.value} onTurn=${turn} onNudge=${nudge} />`}
    <div class="example-bar">
      ${running
        ? html`<button type="button" class="button small" onClick=${bench.stop}><${Icon} name="stop" size=${18} />Stop</button>`
        : html`<button type="button" class="button small" disabled=${locked || Boolean(busy)} onClick=${start}>
            <${Icon} name=${locked ? "lock" : "play"} size=${18} />${current ? "Run again" : "Run"}</button>`}
      <button type="button" class="button small quiet" disabled=${locked} onClick=${() => (editing.value = !editing.value)}>
        ${editing.value ? "Done" : "Edit"}</button>
      ${changed && html`<button type="button" class="button small quiet" onClick=${() => (text.value = source.trimEnd())}>Reset</button>`}
      <span class="spring" />
      ${running ? html`<${Status} run=${current} />` : current && current.status.value === "ok" && html`<span class="status">${seconds(current.ms)}</span>`}
    </div>
    ${shown.value && html`<div class="example-output"><${Parts} run=${shown.value} /></div>`}
  </figure>`;
}
