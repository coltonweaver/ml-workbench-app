// Tables of numbers as color: the map itself, its scale, and labels that
// appear when there's room for them.
import { html, useEffect, useRef } from "../../vendor/ui.js";
import { format, mix, rgb, theme, useProbe } from "./kit.js";

const LETTER = 7.9; // a 13px mono character

/** Zero to `max` in one hue; or, with both signs, blue through gray to red. @returns {(v: number | null) => number[]} */
export function scale(min, max, { log = false } = {}) {
  theme.value; // eslint-disable-line no-unused-expressions -- the colors depend on it
  const empty = rgb("--zero");
  if (min < 0 && max > 0) {
    const most = Math.max(-min, max);
    const stops = [rgb("--minus"), rgb("--zero"), rgb("--plus")];
    return (v) => (v === null ? empty : mix(stops, 0.5 + v / most / 2));
  }
  const stops = [rgb("--low"), rgb("--high")];
  const span = max - min || 1;
  return (v) => (v === null ? empty : mix(stops, log ? Math.log1p(v - min) / Math.log1p(span) : (v - min) / span));
}

/** What the colors of `scale` stand for. */
export function Scale({ min, max }) {
  const both = min < 0 && max > 0;
  const most = Math.max(-min, max);
  return html`<div class="scale"><span>${format(both ? -most : min)}</span>
    <i style=${both ? "--from:var(--minus);--mid:var(--zero);--to:var(--plus)" : "--from:var(--low);--to:var(--high)"} data-both=${both} />
    <span>${format(both ? most : max)}</span></div>`;
}

/** One cell per number, drawn crisp at any size. */
export function Cells({ values, color, width, height, label }) {
  const canvas = useRef();
  const [rows, columns] = [values.length, values[0]?.length ?? 0];
  useEffect(() => {
    if (!rows || !columns) return;
    const element = canvas.current;
    element.width = columns;
    element.height = rows;
    const context = element.getContext("2d");
    const image = context.createImageData(columns, rows);
    values.forEach((row, r) => row.forEach((v, c) => image.data.set([...color(v), 255], 4 * (r * columns + c))));
    context.putImageData(image, 0, 0);
  });
  return html`<canvas class="cells" ref=${canvas} style=${`width:${width}px;height:${height}px`} role="img" aria-label=${label} />`;
}

/**
 * A heatmap with labels and a cell to read. Labels show when they fit, else every few.
 * @param {{ values: (number | null)[][], color: (v: number | null) => number[], rows?: string[] | null, columns?: string[] | null,
 *   width: number, least?: number, most?: number, at: [number, number] | null, onPick: (at: [number, number] | null) => void,
 *   numbers?: boolean, label: string }} props `least` and `most` bound the size of a cell, in px
 */
export function Heatmap({ values, color, rows, columns, width, least = 0, most = 44, at, onPick, numbers = false, label }) {
  const [count, across] = [values.length, values[0]?.length ?? 0];
  const names = (list, length) => list ?? Array.from({ length }, (_, i) => String(i));
  const [rowNames, columnNames] = [names(rows, count), names(columns, across)];
  const longest = (list) => Math.max(1, ...list.map((n) => [...n].length));
  const left = Math.min(150, Math.ceil(longest(rowNames) * LETTER) + 8);
  const cell = Math.max(least, Math.min(most, (width - left - 2) / across));
  const tall = numbers || cell > 26 ? Math.min(cell, 34) : Math.max(cell, Math.min(count <= 24 ? 18 : 0, 18));
  const [w, h] = [cell * across, tall * count];
  const every = (needed, size) => [1, 2, 5, 10, 20, 50].find((k) => k * size >= needed) ?? 100;
  const skipColumns = every(longest(columnNames) * LETTER + 3, cell);
  const skipRows = every(15, tall);
  const top = 20;
  const probe = useProbe((p) => onPick(p && [
    Math.min(count - 1, Math.max(0, Math.floor(p.y / tall))), Math.min(across - 1, Math.max(0, Math.floor(p.x / cell)))]));
  const show = numbers && cell >= 40 && tall >= 24;
  return html`<div class="heat" style=${`padding:${top}px 0 0 ${left}px;width:${left + w + 1}px`}>
    <div class="heat-map" style=${`width:${w}px;height:${h}px`} ...${probe}>
      <${Cells} values=${values} color=${color} width=${w} height=${h} label=${label} />
      ${at && at[0] < count && at[1] < across && html`<i class="cursor" style=${`left:${at[1] * cell}px;top:${at[0] * tall}px;width:${cell}px;height:${tall}px`} />`}
      ${show && values.map((row, r) => row.map((v, c) => {
        const [red, green, blue] = color(v);
        const light = (0.299 * red + 0.587 * green + 0.114 * blue) > 140;
        return html`<span class="cell-number" style=${`left:${c * cell}px;top:${r * tall}px;width:${cell}px;height:${tall}px;color:${light ? "#141413" : "#fff"}`}>${short(v)}</span>`;
      }))}
    </div>
    ${columnNames.map((name, c) => c % skipColumns === 0 && html`<span class="heat-column" key=${`c${c}`} data-on=${at?.[1] === c} style=${`left:${left + (c + 0.5) * cell}px`}>${name}</span>`)}
    ${rowNames.map((name, r) => r % skipRows === 0 && html`<span class="heat-row" key=${`r${r}`} data-on=${at?.[0] === r} style=${`top:${top + (r + 0.5) * tall}px;width:${left - 6}px`}>${name}</span>`)}
  </div>`;
}

const short = (v) => (v === null ? "—" : Math.abs(v) >= 100 ? String(Math.round(v)) : String(Number(v.toFixed(2)))).replace("-", "−");

