// Python in color, the same in the editor and in the lessons' examples.
import { pythonLanguage } from "../../vendor/editor.js";

const KEYWORDS = new Set(("False None True and as assert async await break class continue def del elif else except " +
  "finally for from global if import in is lambda match case nonlocal not or pass raise return try while with yield").split(" "));
const BUILTINS = new Set(("abs all any bool bytes callable chr classmethod dict dir divmod enumerate filter float format frozenset " +
  "getattr hasattr hash hex id input int isinstance issubclass iter len list map max min next object open ord pow print " +
  "property range repr reversed round set setattr slice sorted staticmethod str sum super tuple type vars zip").split(" "));

/** @typedef {{ from: number, to: number, kind: string }} Span */

/**
 * The colored pieces of `text` between two offsets, in order, never overlapping.
 * @returns {Span[]}
 */
export function paint(text, tree = pythonLanguage.parser.parse(text), from = 0, to = text.length) {
  // One kind per character; a node inside another paints over it.
  const kinds = new Array(to - from).fill("");
  const color = (node, kind) => {
    for (let i = Math.max(node.from, from); i < Math.min(node.to, to); i++) kinds[i - from] = kind;
  };
  tree.iterate({
    from, to,
    enter(node) {
      const { name } = node;
      if (name === "Comment") color(node, "comment");
      else if (name === "String" || name === "FormatString") color(node, "string");
      else if (name === "FormatReplacement") color(node, "");
      else if (name === "Number") color(node, "number");
      else if (name === "Boolean" || name === "None") color(node, "constant");
      else if (KEYWORDS.has(name)) color(node, "keyword");
      else if (name === "Decorator") {
        color(node, "decorator");
        return false;
      } else if (name === "VariableName" || name === "PropertyName") color(node, named(node, text));
      return undefined;
    },
  });
  const spans = [];
  for (let i = 0; i < kinds.length;) {
    let end = i + 1;
    while (end < kinds.length && kinds[end] === kinds[i]) end++;
    if (kinds[i]) spans.push({ from: from + i, to: from + end, kind: kinds[i] });
    i = end;
  }
  return spans;
}

function named(node, text) {
  const word = text.slice(node.from, node.to);
  const parent = node.node.parent;
  if (node.name === "VariableName") {
    if (parent?.name === "FunctionDefinition" || parent?.name === "ClassDefinition") return "definition";
    if (word === "self" || word === "cls") return "self";
    // `lr` in f(lr=0.1) names a parameter, even if it's also a builtin.
    if (parent?.name === "ArgList" && node.node.nextSibling?.name === "AssignOp") return "";
    if (BUILTINS.has(word)) return "builtin";
  }
  const whole = node.name === "PropertyName" ? parent : node.node;
  const called = whole?.parent?.name === "CallExpression" && whole.parent.from === whole.from;
  if (/^[A-Z]\w*[a-z]/.test(word)) return "type";
  return called ? "call" : "";
}

/** The numbers written in a piece of code, which a finger can turn. */
export function numbers(text) {
  const out = [];
  pythonLanguage.parser.parse(text).iterate({
    enter(node) {
      if (node.name === "Number" && /^(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i.test(text.slice(node.from, node.to))) {
        out.push({ from: node.from, to: node.to });
      }
    },
  });
  return out;
}

/** One step of a number's size, in its own notation: 0.05 goes by 0.01, 300 by 100. */
export function stepOf(literal) {
  const [digits, exponent] = literal.toLowerCase().split("e");
  const decimals = digits.split(".")[1]?.length ?? 0;
  if (exponent) return Number(`1e${Number(exponent) - decimals}`);
  if (decimals) return 10 ** -decimals;
  const value = Number(digits);
  return value < 20 ? 1 : 10 ** Math.floor(Math.log10(value / 2));
}

/** `literal` moved by `steps` of size `step`, written the way it was. Never below zero. */
export function turned(literal, step, steps) {
  const decimals = Math.max(literal.split(/e/i)[0].split(".")[1]?.length ?? 0, step < 1 ? Math.round(-Math.log10(step)) : 0);
  const value = Math.max(0, Number(literal) + step * steps);
  if (/e/i.test(literal)) return String(Number(value.toPrecision(6)));
  return /\./.test(literal) ? value.toFixed(Math.max(1, decimals)) : String(Math.round(value));
}
