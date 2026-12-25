// The code editor: CodeMirror, set up for Python and for a finger.
import {
  Compartment, Decoration, EditorSelection, EditorState, EditorView, GutterMarker, Prec, RangeSet, StateEffect, StateField, Transaction, ViewPlugin,
  bracketMatching, closeBrackets, closeBracketsKeymap, defaultKeymap, gutterLineClass, highlightActiveLine, highlightActiveLineGutter,
  history, historyKeymap, indentLess, indentMore, indentUnit, keymap, lineNumbers, placeholder, python, redo, syntaxTree, toggleComment, undo,
} from "../../vendor/editor.js";
import { numbers, paint } from "./colors.js";

const marks = new Map();
const mark = (kind) => {
  if (!marks.has(kind)) marks.set(kind, Decoration.mark({ class: `py-${kind}` }));
  return marks.get(kind);
};

const colors = ViewPlugin.fromClass(class {
  constructor(view) {
    this.decorations = this.paint(view);
  }
  update(update) {
    if (update.docChanged || update.viewportChanged || syntaxTree(update.startState) !== syntaxTree(update.state)) {
      this.decorations = this.paint(update.view);
    }
  }
  paint(view) {
    const text = view.state.doc.toString();
    const tree = syntaxTree(view.state);
    return Decoration.set(view.visibleRanges.flatMap(({ from, to }) =>
      paint(text, tree, from, to).map((s) => mark(s.kind).range(s.from, s.to))));
  }
}, { decorations: (plugin) => plugin.decorations });

// A long line wraps under its own indentation, so the shape of the code
// survives a narrow page.
const hangs = new Map();
const hang = (columns) => {
  if (!hangs.has(columns)) {
    hangs.set(columns, Decoration.line({ attributes: { style: `text-indent:-${columns}ch;padding-left:calc(${columns}ch + 6px)` } }));
  }
  return hangs.get(columns);
};
const hanging = ViewPlugin.fromClass(class {
  constructor(view) {
    this.decorations = this.measure(view);
  }
  update(update) {
    if (update.docChanged || update.viewportChanged) this.decorations = this.measure(update.view);
  }
  measure(view) {
    const out = [];
    for (const { from, to } of view.visibleRanges) {
      for (let at = from; at <= to;) {
        const line = view.state.doc.lineAt(at);
        out.push(hang(/^ */.exec(line.text)[0].length + 2).range(line.from));
        at = line.to + 1;
      }
    }
    return Decoration.set(out);
  }
}, { decorations: (plugin) => plugin.decorations });

// The line an error came from, until the next edit.
const setError = StateEffect.define();
const errorLine = Decoration.line({ class: "cm-error-line" });
const errorNumber = new (class extends GutterMarker {
  elementClass = "cm-error-number";
})();
const errors = StateField.define({
  create: () => null,
  update(line, transaction) {
    for (const effect of transaction.effects) if (effect.is(setError)) return effect.value;
    return transaction.docChanged ? null : line;
  },
  provide: (field) => [
    EditorView.decorations.from(field, (line) => ({ state: { doc } }) =>
      (line && line <= doc.lines ? Decoration.set(errorLine.range(doc.line(line).from)) : Decoration.none)),
    gutterLineClass.compute([field, "doc"], (state) => {
      const line = state.field(field);
      const at = line && line <= state.doc.lines ? state.doc.line(line).from : null;
      return at === null ? RangeSet.empty : RangeSet.of([errorNumber.range(at)]);
    }),
  ],
});

// Phones like to turn quotes and dashes into typographic ones.
const PLAIN = { "“": '"', "”": '"', "„": '"', "‘": "'", "’": "'", "–": "-", "—": "--", "…": "..." };
const plain = EditorView.inputHandler.of((view, from, to, text) => {
  if (!/[“”„‘’–—…]/.test(text)) return false;
  const insert = text.replace(/[“”„‘’–—…]/g, (c) => PLAIN[c]);
  view.dispatch({ changes: { from, to, insert }, selection: { anchor: from + insert.length }, userEvent: "input.type", scrollIntoView: true });
  return true;
});

const forCode = { spellcheck: "false", autocorrect: "off", autocapitalize: "off", autocomplete: "off", translate: "no", "data-gramm": "false" };
const forProse = { spellcheck: "true", autocorrect: "on", autocapitalize: "sentences" };

/**
 * @param {HTMLElement} parent
 * @param {{ label: string, small?: boolean, hint?: string, onChange?: (text: string) => void, onFocus?: (focused: boolean) => void,
 *           onUpdate?: (view: EditorView, typed: boolean) => void, onTab?: () => boolean, onRun?: () => void, onCheck?: () => void }} options
 */
export function createEditor(parent, options) {
  const editable = new Compartment();
  const command = (run) => () => {
    run?.();
    return Boolean(run);
  };
  const extensions = [
    options.small ? [] : [lineNumbers(), highlightActiveLineGutter(), highlightActiveLine()],
    options.hint ? placeholder(options.hint) : [], history(), indentUnit.of("    "), EditorState.tabSize.of(4),
    EditorView.lineWrapping, hanging, errors, plain, editable.of(EditorView.editable.of(true)),
    EditorView.contentAttributes.of({ "aria-label": options.label }),
    Prec.high(keymap.of([
      { key: "Tab", run: (view) => options.onTab?.() || indentMore(view), shift: indentLess },
      { key: "Mod-Enter", run: command(options.onRun), shift: command(options.onCheck) },
      { key: "Mod-/", run: toggleComment },
    ])),
    keymap.of([...closeBracketsKeymap, ...historyKeymap, ...defaultKeymap]),
    EditorView.updateListener.of((update) => {
      if (update.focusChanged) options.onFocus?.(update.view.hasFocus);
      const typed = update.docChanged && !update.transactions.some((t) => t.annotation(Transaction.remote));
      if (typed) options.onChange?.(update.state.doc.toString());
      if (update.docChanged || update.selectionSet || update.focusChanged) {
        options.onUpdate?.(update.view, update.transactions.some((t) => t.isUserEvent("input") || t.isUserEvent("delete")));
      }
    }),
  ];
  const forPython = [python(), closeBrackets(), bracketMatching(), colors, EditorView.contentAttributes.of(forCode)];
  const fresh = (path, text) => EditorState.create({
    doc: text, extensions: [extensions, path.endsWith(".md") ? EditorView.contentAttributes.of(forProse) : forPython],
  });
  const view = new EditorView({ parent, state: fresh("", "") });
  if (!options.small) keepCursorInSight(view);
  const states = new Map(); // each file keeps its cursor, its undo history and its place on the page
  let open = null;

  return {
    view,
    get path() {
      return open;
    },
    /** Shows a file, or brings in a newer version of the one that's open. */
    show(path, text) {
      if (path !== open) {
        if (open !== null) states.set(open, { state: view.state, scroll: view.scrollSnapshot() });
        open = path;
        const before = states.get(path);
        view.setState(before?.state ?? fresh(path, text));
        if (before) view.dispatch({ effects: before.scroll });
        else view.scrollDOM.scrollTop = 0;
      }
      const { doc } = view.state;
      const now = doc.toString();
      if (now === text) return;
      // Only what differs, so the cursor stays with its line.
      let start = 0;
      while (start < now.length && now[start] === text[start]) start++;
      let end = 0;
      while (end < Math.min(now.length, text.length) - start && now.at(-1 - end) === text.at(-1 - end)) end++;
      view.dispatch({
        changes: { from: start, to: now.length - end, insert: text.slice(start, text.length - end) },
        annotations: Transaction.remote.of(true),
      });
    },
    lock(locked) {
      view.dispatch({ effects: editable.reconfigure(EditorView.editable.of(!locked)) });
    },
    goTo(line, isError = false) {
      const { from } = view.state.doc.line(Math.min(Math.max(1, line), view.state.doc.lines));
      view.dispatch({
        selection: { anchor: from }, effects: [EditorView.scrollIntoView(from, { y: "center" }), ...(isError ? [setError.of(line)] : [])],
      });
    },
    markError(line) {
      view.dispatch({ effects: setError.of(line) });
    },
  };
}

/** Scrolls along when the editor gets shorter: output below it, a keyboard, the hinge. */
function keepCursorInSight(view) {
  let height = 0;
  new ResizeObserver(() => {
    const before = height;
    height = view.scrollDOM.clientHeight;
    if (!height || height >= before) return;
    const cursor = view.coordsAtPos(view.state.selection.main.head);
    if (!cursor) return;
    const at = cursor.bottom - view.scrollDOM.getBoundingClientRect().top;
    if (at > height && at <= before) view.scrollDOM.scrollTop += at - height + 6;
  }).observe(view.scrollDOM);
}

// What the key row does

const PAIRS = { "(": ")", "[": "]", "{": "}", '"': '"', "'": "'" };

/** Types `text` at the cursor. An opening bracket or quote brings its partner. */
export function type(view, text) {
  const { state } = view;
  const close = PAIRS[text];
  view.dispatch(state.changeByRange((range) => {
    const after = state.sliceDoc(range.to, range.to + 1);
    if (range.empty && after === text && Object.values(PAIRS).includes(text)) { // step over the closing one
      return { range: EditorSelection.cursor(range.to + 1) };
    }
    if (close && (!range.empty || !/[\w"']/.test(after))) {
      const inside = state.sliceDoc(range.from, range.to);
      return {
        changes: { from: range.from, to: range.to, insert: text + inside + close },
        range: EditorSelection.range(range.from + 1, range.from + 1 + inside.length),
      };
    }
    return { changes: { from: range.from, to: range.to, insert: text }, range: EditorSelection.cursor(range.from + text.length) };
  }), { userEvent: "input.type", scrollIntoView: true });
}

export const commands = { indentMore, indentLess, undo, redo, toggleComment };

/** Replaces the word being typed with a completion. */
export function complete(view, { name, type: kind }) {
  const { head } = view.state.selection.main;
  const before = view.state.sliceDoc(Math.max(0, head - 80), head);
  const from = head - /\w*$/.exec(before)[0].length;
  const call = kind === "function" && !/^\s*(from|import)\b/.test(view.state.doc.lineAt(head).text)
    && view.state.sliceDoc(head, head + 1) !== "(";
  view.dispatch({
    changes: { from, to: head, insert: name + (call ? "()" : "") },
    selection: { anchor: from + name.length + (call ? 1 : 0) },
    userEvent: "input.complete", scrollIntoView: true,
  });
}

/** The number the cursor is on or next to. @returns {{ from: number, to: number, text: string } | null} */
export function numberAtCursor(state) {
  const { main } = state.selection;
  const line = state.doc.lineAt(main.head);
  if (!main.empty || !/\d/.test(line.text)) return null;
  const at = main.head - line.from;
  const found = numbers(line.text).find((n) => n.from <= at && at <= n.to);
  return found ? { from: line.from + found.from, to: line.from + found.to, text: line.text.slice(found.from, found.to) } : null;
}

export function replace(view, { from, to }, insert) {
  view.dispatch({ changes: { from, to, insert }, selection: { anchor: from + insert.length }, userEvent: "input.type" });
}
