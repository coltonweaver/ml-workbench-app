// The learner's file: the editor, the last run under it, and the row of keys
// that a phone's keyboard lacks.
import { computed, html, signal, useEffect, useLayoutEffect, useRef } from "../../vendor/ui.js";
import { stepOf, turned } from "../editor/colors.js";
import * as editing from "../editor/editor.js";
import { Stopped } from "../python/client.js";
import * as files from "../state/files.js";
import { go, keyboardTop, pose, setKeyboardTop, touch, typing, visible } from "../state/layout.js";
import * as bench from "../state/workbench.js";
import { Icon } from "./icons.js";
import { Parts, PassedNote, Status } from "./run.js";

/** The file in the editor: the lesson's own, or a second one it asks for. */
export const openFile = signal(null);
export const path = computed(() => {
  const lesson = bench.lesson.value;
  if (!lesson) return null;
  return lesson.also.some((f) => f.path === openFile.value) ? openFile.value : lesson.file;
});
const text = computed(() => path.value && files.text(path.value));

let editor = null;
const hints = signal({ completions: [], signatures: [] });
const number = signal(null); // the one at the cursor

// Completions come from Python itself, when it has nothing else to do.

let asked = 0;
let timer = 0;
function suggest(view, typed) {
  const id = (asked += 1);
  clearTimeout(timer);
  if (!typed) hints.value = { ...hints.peek(), completions: [] };
  if (!view.hasFocus || !path.peek()?.endsWith(".py")) {
    hints.value = { completions: [], signatures: [] };
    return;
  }
  timer = setTimeout(async () => {
    if (!bench.ready.peek() || bench.python.busy.peek()) {
      hints.value = { completions: [], signatures: [] };
      return;
    }
    const { head } = view.state.selection.main;
    const line = view.state.doc.lineAt(head);
    const found = await bench.python.request("complete", {
      source: view.state.doc.toString(), line: line.number, column: head - line.from, path: path.peek(),
    }).catch((error) => (error instanceof Stopped ? null : console.warn("No completions:", error)));
    if (id !== asked || !found) return;
    hints.value = { signatures: found.signatures, completions: typed ? found.completions : [] };
  }, 70);
}

function accept() {
  const [first] = hints.peek().completions;
  if (!first) return false;
  editing.complete(editor.view, first);
  return true;
}

const leave = () => editor.view.contentDOM.blur();

// The keyboard brings another layout with it. iOS scrolls to where a field was
// when it got the focus, so a tap lays the page out first and focuses then.
function makeRoom(event) {
  const { view } = editor;
  if (!touch.peek() || view.hasFocus || event.button) return;
  const at = view.posAtCoords({ x: event.clientX, y: event.clientY }, false);
  event.preventDefault();
  event.stopPropagation();
  typing.value = true;
  queueMicrotask(() => {
    view.dispatch({ selection: { anchor: at }, scrollIntoView: true });
    view.focus();
    typing.value = view.hasFocus;
  });
}

export function CodePage() {
  const holder = useRef();
  useLayoutEffect(() => {
    let blurred = 0;
    holder.current.addEventListener("mousedown", makeRoom, true);
    editor = editing.createEditor(holder.current, {
      label: "Your code",
      onChange: (value) => files.type(editor.path, value),
      onFocus: (focused) => {
        clearTimeout(blurred);
        if (focused) typing.value = touch.peek();
        else blurred = setTimeout(() => (typing.value = false), 80);
      },
      onUpdate: (view, typed) => {
        number.value = view.hasFocus ? editing.numberAtCursor(view.state) : null;
        suggest(view, typed);
      },
      onTab: accept,
      onRun: bench.runFile,
      onCheck: bench.check,
    });
  }, []);

  // Before another key can arrive: a newer text in the editor would be lost to this one.
  const [now, content] = [path.value, text.value];
  useLayoutEffect(() => {
    if (now) editor.show(now, content);
  }, [now, content]);

  const target = bench.target.value;
  const shown = visible.value.has("code");
  useEffect(() => {
    if (!target || !shown) return;
    bench.target.value = null;
    if (target.path === path.peek()) editor.goTo(target.line, true);
  }, [target, shown]);

  const problem = bench.latest.value?.status.value === "error" ? bench.latest.value.error?.where : null;
  useEffect(() => {
    if (problem?.file === path.peek()) editor.markError(problem.line);
  }, [problem]);

  // The editor just moved clear of the keyboard; keep the cursor in it.
  const isTyping = typing.value;
  useEffect(() => {
    if (isTyping) requestAnimationFrame(() => editor.view.dispatch({ scrollIntoView: true }));
  }, [isTyping, keyboardTop.value]);

  return html`<div class="code-page">
    <${Other} />
    <div class="editor" ref=${holder} />
    <${Drawer} />
    <${Hints} />
    ${isTyping && html`<${Keys} />`}
  </div>`;
}

/** Another window or device changed this file too, and this version is the newer. */
function Other() {
  const file = path.value;
  const older = files.kept.value[file]?.find((version) => version.lost);
  if (!older) return null;
  return html`<div class="notice"><p>This file was also changed in another window or on another device. You see the newer version.</p>
    <button type="button" class="button small" onClick=${() => files.swap(file, older)}>Use the older one</button>
    <button type="button" class="button small quiet" onClick=${() => files.settle(file, older)}>Keep this one</button></div>`;
}

const closed = signal(null); // the run whose drawer was closed

function Drawer() {
  const run = bench.latest.value;
  const beside = visible.value.has("output") || pose.value === "stand" || pose.value === "rail";
  if (!run || run.lesson !== bench.lessonId.value || beside || typing.value || closed.value === run) return null;
  return html`<section class="drawer" aria-label="Last run">
    <header><${Status} run=${run} /><span class="spring" />
      <button type="button" class="button icon-only quiet" aria-label="Open in output" onClick=${() => go("output")}><${Icon} name="wide" size=${20} /></button>
      <button type="button" class="button icon-only quiet" aria-label="Close" onClick=${() => (closed.value = run)}><${Icon} name="cross" size=${20} /></button>
    </header>
    <div class="drawer-body"><${PassedNote} run=${run} /><${Parts} run=${run} /></div>
  </section>`;
}

function Hints() {
  const { completions, signatures } = hints.value;
  const signature = signatures[0];
  return html`
    ${signature && html`<p class="signature"><span>${signature.name}(</span>${signature.params.map((param, i) =>
      html`<span data-now=${i === signature.index}>${param}${i < signature.params.length - 1 ? ", " : ""}</span>`)}<span>)</span></p>`}
    ${completions.length > 0 && !typing.value && html`<div class="suggestions"><${Suggestions} /></div>`}`;
}

const Suggestions = () => hints.value.completions.slice(0, 12).map((item) => html`<button type="button" class="chip" data-type=${item.type}
  onMouseDown=${(e) => e.preventDefault()} onClick=${() => editing.complete(editor.view, item)}>${item.name}</button>`);

// The key row

const SYMBOLS = ["(", ")", "[", "]", ":", "=", "_", ".", ",", '"', "'", "+", "-", "*", "/", "@", "#", "{", "}", "<", ">", "%"];
const NAMES = { "(": "Open parenthesis", ")": "Close parenthesis", "[": "Open bracket", "]": "Close bracket", ":": "Colon", "=": "Equals", _: "Underscore", ".": "Dot", ",": "Comma", '"': "Quote", "'": "Apostrophe", "+": "Plus", "-": "Minus", "*": "Times", "/": "Divided by", "@": "At", "#": "Hash", "{": "Open brace", "}": "Close brace", "<": "Less than", ">": "Greater than", "%": "Percent" };

/** A key that acts on a tap, and again and again while it's held. */
function Key({ label, name, act, hold = false, children }) {
  const timer = useRef(0);
  const repeated = useRef(false);
  const release = () => clearTimeout(timer.current);
  const press = () => {
    repeated.current = false;
    if (!hold) return;
    const again = () => {
      repeated.current = true;
      act();
      timer.current = setTimeout(again, 55);
    };
    timer.current = setTimeout(again, 380);
  };
  return html`<button type="button" class="key" aria-label=${name} onPointerDown=${press} onPointerUp=${release} onPointerCancel=${release}
    onPointerLeave=${release} onClick=${() => !repeated.current && act()}>${children ?? label}</button>`;
}

const run = (command) => () => command(editor.view);
const arrow = (step) => () => {
  const { view } = editor;
  const { main } = view.state.selection;
  const range = step === "up" || step === "down" ? view.moveVertically(main, step === "down") : view.moveByChar(main, step === "right");
  view.dispatch({ selection: { anchor: range.head }, scrollIntoView: true });
};

function Keys() {
  const turn = number.value;
  const strip = useRef();
  const suggested = hints.value.completions.length > 0;
  useEffect(() => {
    if (strip.current) strip.current.scrollLeft = 0; // new suggestions start at the left
  }, [suggested, Boolean(turn)]);
  const tab = () => accept() || editing.commands.indentMore(editor.view);
  return html`<div class="keys" onMouseDown=${(e) => e.preventDefault()}>
    <${Grip} />
    <button type="button" class="key" aria-label="Hide the keyboard" onClick=${leave}><${Icon} name="hide" /></button>
    <div class="key-strip" ref=${strip}>
      ${suggested && html`<${Suggestions} />`}
      ${turn && !suggested && html`<${Turner} at=${turn} />`}
      <${Key} name="Indent" act=${tab}><span class="wide-key">tab</span><//>
      <${Key} name="Unindent" act=${run(editing.commands.indentLess)}><${Icon} name="left" size=${18} /><//>
      ${SYMBOLS.map((symbol) => html`<${Key} key=${symbol} label=${symbol} name=${NAMES[symbol]} act=${() => editing.type(editor.view, symbol)} />`)}
      <${Key} name="Left" hold act=${arrow("left")}>←<//>
      <${Key} name="Right" hold act=${arrow("right")}>→<//>
      <${Key} name="Up" hold act=${arrow("up")}>↑<//>
      <${Key} name="Down" hold act=${arrow("down")}>↓<//>
      <${Key} name="Undo" act=${run(editing.commands.undo)}><${Icon} name="undo" size=${20} /><//>
      <${Key} name="Redo" act=${run(editing.commands.redo)}><${Icon} name="redo" size=${20} /><//>
    </div>
    <button type="button" class="key run-key" aria-label="Run" disabled=${bench.locked.value || Boolean(bench.python.busy.value)}
      onClick=${() => {
        leave();
        bench.runFile();
      }}><${Icon} name="play" /></button>
  </div>`;
}

/** Drags the row to where this phone's keyboard really starts. */
function Grip() {
  const start = (event) => {
    event.preventDefault();
    const target = event.currentTarget;
    target.setPointerCapture(event.pointerId);
    const offset = keyboardTop.peek() - event.clientY;
    const move = (e) => setKeyboardTop(e.clientY + offset);
    target.addEventListener("pointermove", move);
    const end = () => target.removeEventListener("pointermove", move);
    target.addEventListener("pointerup", end, { once: true });
    target.addEventListener("pointercancel", end, { once: true });
  };
  return html`<div class="grip" role="separator" aria-label="Drag to fit your keyboard" onPointerDown=${start}><span /></div>`;
}

/** The number at the cursor, to be turned like a dial. */
function Turner({ at }) {
  const start = (event) => {
    event.preventDefault();
    const target = event.currentTarget;
    target.setPointerCapture(event.pointerId);
    const step = stepOf(at.text);
    let length = at.text.length;
    let last = 0;
    const move = (e) => {
      const steps = Math.round((e.clientX - event.clientX) / 9);
      if (steps === last) return;
      last = steps;
      const literal = turned(at.text, step, steps);
      editing.replace(editor.view, { from: at.from, to: at.from + length }, literal);
      length = literal.length;
    };
    target.addEventListener("pointermove", move);
    const end = () => target.removeEventListener("pointermove", move);
    target.addEventListener("pointerup", end, { once: true });
    target.addEventListener("pointercancel", end, { once: true });
  };
  return html`<div class="turner" role="slider" tabindex="-1" aria-label="The number at the cursor. Drag to change it."
    aria-valuenow=${Number(at.text)} onPointerDown=${start}><${Icon} name="left" size=${16} />${at.text}<${Icon} name="right" size=${16} /></div>`;
}
