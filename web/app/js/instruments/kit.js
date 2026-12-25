// What the instruments share: numbers as text, axes, sizes and colors.
import { signal, useLayoutEffect, useState } from "../../vendor/ui.js";

/** Four decimals at most, and powers of ten for the very large and small. */
export function format(value) {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  const size = Math.abs(value);
  if (size !== 0 && (size < 1e-3 || size >= 1e5)) {
    const [digits, exponent] = value.toExponential(2).split("e");
    return `${Number(digits)}e${Number(exponent)}`.replace("-", "−");
  }
  return String(Number(value.toFixed(4))).replace("-", "−");
}

/** Whitespace that can be seen. */
export const visibleToken = (token) => (token === "" ? "∅" : token.replaceAll("\n", "⏎").replaceAll("\t", "⇥").replace(/^ | $/g, "·").replace(/^ +$/, "␣"));

/**
 * An axis: from numbers to pixels and back.
 * @param {[number, number]} domain @param {[number, number]} range
 */
export function axis([min, max], [from, to], log = false) {
  const [a, b] = log ? [Math.log10(min), Math.log10(max)] : [min, max];
  const span = b - a || 1;
  const at = (value) => from + (((log ? Math.log10(value) : value) - a) / span) * (to - from);
  at.invert = (pixel) => {
    const v = a + ((pixel - from) / (to - from)) * span;
    return log ? 10 ** v : v;
  };
  at.domain = [min, max];
  return at;
}

/** Round values to label an axis with. */
export function ticks([min, max], count, log = false) {
  if (log) {
    const [a, b] = [Math.ceil(Math.log10(min) - 1e-9), Math.floor(Math.log10(max) + 1e-9)];
    const step = Math.max(1, Math.ceil((b - a + 1) / count));
    const out = [];
    for (let e = a; e <= b; e += step) out.push(10 ** e);
    if (out.length >= 2) return out;
    // Less than two powers of ten: 1, 2 and 5 of each.
    const fine = [];
    for (let e = Math.floor(Math.log10(min)); e <= Math.ceil(Math.log10(max)); e++) {
      for (const m of [1, 2, 5]) if (m * 10 ** e >= min * 0.999 && m * 10 ** e <= max * 1.001) fine.push(m * 10 ** e);
    }
    return fine.length ? fine : [min, max];
  }
  const rough = (max - min) / Math.max(1, count) || 1;
  const size = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * size).find((s) => s >= rough);
  const out = [];
  for (let v = Math.ceil(min / step - 1e-9) * step; v <= max + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return out;
}

/** A tick's label: short, since it sits in a narrow margin. */
export function tickLabel(value) {
  const size = Math.abs(value);
  if (size >= 1e9) return `${format(value / 1e9)}B`;
  if (size >= 1e6) return `${format(value / 1e6)}M`;
  if (size >= 1e4) return `${format(value / 1e3)}k`;
  return format(value);
}

/** The smallest and largest of the finite numbers in some lists, with room around them. */
export function extent(lists, { log = false, pad = 0.04, zero = false } = {}) {
  let min = Infinity;
  let max = -Infinity;
  for (const list of lists) {
    for (const v of list) {
      if (v === null || v === undefined || !Number.isFinite(v) || (log && v <= 0)) continue;
      if (v < min) min = v;
      if (v > max) max = v;
    }
  }
  if (min > max) return log ? [1, 10] : [0, 1];
  if (zero) min = Math.min(0, min);
  if (log) {
    const room = Math.max(0.03, Math.log10(max / min) * pad);
    return [min / 10 ** room, max * 10 ** room];
  }
  const room = (max - min) * pad || Math.abs(max) * 0.1 || 1;
  return [zero && min === 0 ? 0 : min - room, max + room];
}

/** How wide an element is, as it changes. @returns {number} 0 until it's on screen */
export function useWidth(ref) {
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    const measure = () => {
      const { paddingLeft, paddingRight } = getComputedStyle(ref.current);
      setWidth(Math.max(0, Math.floor(ref.current.clientWidth - parseFloat(paddingLeft) - parseFloat(paddingRight))));
    };
    measure();
    // In the next frame, since what gets drawn can change the sizes around it.
    const observer = new ResizeObserver(() => requestAnimationFrame(() => ref.current && measure()));
    observer.observe(ref.current);
    return () => observer.disconnect();
  }, []);
  return width;
}

/** Goes up when the page turns light or dark; a canvas has to be drawn again. */
export const theme = signal(0);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => (theme.value += 1));
new MutationObserver(() => (theme.value += 1)).observe(document.documentElement, { attributeFilter: ["data-theme"] });

const probe = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
/** A CSS color as [red, green, blue], as it is in the theme that's on. */
export function rgb(name) {
  const element = document.createElement("i");
  element.style.color = `var(${name})`;
  document.body.append(element);
  probe.fillStyle = getComputedStyle(element).color;
  element.remove();
  probe.fillRect(0, 0, 1, 1);
  return [...probe.getImageData(0, 0, 1, 1).data.slice(0, 3)];
}

/** A color between two or more others. @param {number[][]} stops @param {number} t 0 to 1 */
export function mix(stops, t) {
  const at = Math.min(1, Math.max(0, t)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(at));
  return stops[i].map((v, c) => Math.round(v + (stops[i + 1][c] - v) * (at - i)));
}
export const css = ([r, g, b]) => `rgb(${r} ${g} ${b})`;

/** Follows a finger or mouse over an element, with positions inside it. */
export function useProbe(onMove, { hover = true } = {}) {
  const send = (event) => {
    const box = event.currentTarget.getBoundingClientRect();
    onMove({ x: event.clientX - box.left, y: event.clientY - box.top, width: box.width, height: box.height });
  };
  return {
    onPointerDown: (event) => {
      if (event.pointerType !== "mouse") event.currentTarget.setPointerCapture(event.pointerId);
      send(event);
    },
    onPointerMove: (event) => {
      if (event.buttons || (hover && event.pointerType !== "touch")) send(event);
    },
    onPointerLeave: (event) => hover && event.pointerType !== "touch" && !event.buttons && onMove(null),
  };
}
