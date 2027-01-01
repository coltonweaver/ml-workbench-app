// What web/app/vendor/editor.js exports.
export { closeBrackets, closeBracketsKeymap, deleteBracketPair } from "@codemirror/autocomplete";
export {
  defaultKeymap, history, historyKeymap, indentLess, indentMore, insertNewlineAndIndent, redo, redoDepth,
  toggleComment, undo, undoDepth, cursorCharLeft, cursorCharRight, cursorLineUp, cursorLineDown,
} from "@codemirror/commands";
export { pythonLanguage, python } from "@codemirror/lang-python";
export { bracketMatching, HighlightStyle, indentUnit, syntaxHighlighting, syntaxTree } from "@codemirror/language";
export { Annotation, Compartment, EditorSelection, EditorState, Prec, RangeSet, StateEffect, StateField, Transaction } from "@codemirror/state";
export {
  Decoration, EditorView, GutterMarker, gutterLineClass, highlightActiveLine, highlightActiveLineGutter, keymap, lineNumbers, placeholder, ViewPlugin,
} from "@codemirror/view";
export { highlightTree, tagHighlighter, tags } from "@lezer/highlight";
