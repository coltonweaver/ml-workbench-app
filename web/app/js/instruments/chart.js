// Lines and points on one pair of axes. Slide a finger along it to read values.
import { html, useRef, useState } from "../../vendor/ui.js";
import { axis, extent, format, tickLabel, ticks, useProbe, useWidth } from "./kit.js";

const LETTER = 7.3; // width of a 13px digit, near enough
const MANY = 8; // more series than this: read the one under the finger, not all of them

/**
 * @typedef {{ name: string, kind?: "line" | "scatter", x: (number | null)[], y: (number | null)[], color: string, dashed?: boolean, faint?: boolean }} Series
 * @param {{ series: Series[], height?: number, logX?: boolean, logY?: boolean, xLabel?: string, yLabel?: string,
 *   xDomain?: [number, number], yDomain?: [number, number], zero?: boolean, legend?: boolean, label?: string,
 *   children?: (axes: { x: Function, y: Function }) => any, under?: (axes: { x: Function, y: Function }) => any,
 *   onProbe?: (x: number | null) => void, probe?: number | null, fixed?: number, left?: number }} props
 *   `under` and `children` draw below and above the series; `fixed` is a width and `left` a margin to line up with something else
 */
export function Chart({
  series, height = 190, logX = false, logY = false, xLabel, yLabel, xDomain, yDomain, zero = false, legend, label, children, under, onProbe, probe, fixed, left: margin,
}) {
  const box = useRef();
  const measured = useWidth(box);
  const width = fixed ?? measured;
  const [own, setOwn] = useState(null);
  const [level, setLevel] = useState(null); // how high the finger is, in px
  const at = probe === undefined ? own : probe;
  const domains = {
    x: xDomain ?? extent(series.map((s) => s.x), { log: logX, pad: series.some((s) => s.kind === "scatter") ? 0.04 : 0 }),
    y: yDomain ?? extent(series.map((s) => s.y), { log: logY, zero, pad: 0.06 }),
  };
  const bottom = 24;
  const top = 8;
  const yTicks = ticks(domains.y, Math.max(2, Math.floor(height / 48)), logY);
  const left = margin ?? Math.max(26, 10 + LETTER * Math.max(...yTicks.map((t) => tickLabel(t).length)));
  const inside = margin === 0; // no margin for the labels: they go on the lines
  const x = axis(domains.x, [left, Math.max(left + 1, width - 10)], logX);
  const y = axis(domains.y, [height - bottom, top], logY);
  const xTicks = ticks(domains.x, Math.max(2, Math.floor((width - left) / 74)), logX);

  const move = (position) => {
    const next = position && width ? Math.min(domains.x[1], Math.max(domains.x[0], x.invert(position.x))) : null;
    setLevel(position?.y ?? null);
    if (onProbe) onProbe(next);
    else setOwn(next);
  };
  const handlers = useProbe(move);
  const read = at === null ? null : series.map((s) => nearest(s, at, logX));
  const snapped = read?.find(Boolean)?.x ?? at;
  const named = legend ?? series.length > 1;
  const many = series.length > MANY;
  const far = (i) => (read[i] ? Math.abs(y(read[i].y) - (level ?? 0)) : Infinity);
  const only = many && read ? series.reduce((best, _, i) => (far(i) < far(best) ? i : best), 0) : null;
  const listed = !many ? series.filter((s) => !s.faint) : only === null ? [series[0], series.at(-1)] : [series[only]];
  return html`<div class="chart" ref=${box}>
    ${(named || yLabel || read) && html`<div class="legend">
      ${read ? html`<span class="reading">${xLabel ? `${xLabel} ` : ""}${format(snapped)}</span>` : yLabel && html`<span class="reading">${yLabel}</span>`}
      ${(named || read) && listed.map((s) => {
        const value = read?.[series.indexOf(s)];
        return html`<span class="entry"><i data-kind=${s.kind ?? "line"} data-dashed=${Boolean(s.dashed)} style=${`--color:${s.color}`} />${named && s.name}${read && html` <b>${value ? format(value.y) : "—"}</b>`}</span>`;
      })}${many && !read && html`<span>and ${series.length - 2} between</span>`}</div>`}
    ${width > 0 && html`<svg width=${width} height=${height} role="img" aria-label=${label ?? `${yLabel ?? "Values"} against ${xLabel ?? "x"}`} ...${handlers}>
      ${yTicks.map((t) => html`<g key=${`y${t}`}><line class="grid" x1=${left} x2=${width - 10} y1=${y(t)} y2=${y(t)} />
        <text class="tick" x=${inside ? 2 : left - 7} y=${y(t) + (inside ? -4 : 4.5)} text-anchor=${inside ? "start" : "end"}>${tickLabel(t)}</text></g>`)}
      ${xTicks.map((t) => html`<text key=${`x${t}`} class="tick" x=${Math.min(width - 10 - (LETTER * tickLabel(t).length) / 2, Math.max(left + 3, x(t)))} y=${height - 6} text-anchor="middle">${tickLabel(t)}</text>`)}
      ${under?.({ x, y, width, height, left, bottom, top })}
      ${series.map((s, i) => (s.kind === "scatter"
        ? html`<g key=${i}>${s.x.map((v, j) => (drawable(v, s.y[j], logX, logY) ? html`<circle class="dot" cx=${x(v)} cy=${y(s.y[j])} r="4.5" style=${`fill:${s.color}`} />` : null))}</g>`
        : html`<path key=${i} class="series" data-faint=${Boolean(s.faint) || (only !== null && only !== i)} d=${path(s, x, y, logX, logY)} style=${`stroke:${s.color}`} stroke-dasharray=${s.dashed ? "5 4" : undefined} />`))}
      ${children?.({ x, y, width, height, left, bottom, top })}
      ${read && html`<line class="cross" x1=${x(snapped)} x2=${x(snapped)} y1=${top} y2=${height - bottom} />
        ${read.map((v, i) => v && !series[i].faint && (only === null || only === i) && drawable(v.x, v.y, logX, logY) && html`<circle key=${i} class="dot" cx=${x(v.x)} cy=${y(v.y)} r="5" style=${`fill:${series[i].color}`} />`)}`}
    </svg>`}
    ${xLabel && html`<p class="axis-label">${xLabel}</p>`}
  </div>`;
}

const drawable = (x, y, logX, logY) => Number.isFinite(x) && Number.isFinite(y) && x !== null && y !== null && !(logX && x <= 0) && !(logY && y <= 0);

function path(s, x, y, logX, logY) {
  let d = "";
  let pen = "M";
  for (let i = 0; i < s.x.length; i++) {
    if (!drawable(s.x[i], s.y[i], logX, logY)) {
      if (s.y[i] !== undefined) pen = "M"; // a gap in the data is a gap in the line
      continue;
    }
    d += `${pen}${x(s.x[i]).toFixed(1)} ${y(s.y[i]).toFixed(1)}`;
    pen = "L";
  }
  return d;
}

/** The point of a series closest to `at` along x. */
function nearest(s, at, log) {
  let best = null;
  let distance = Infinity;
  const place = (v) => (log ? Math.log(v) : v);
  for (let i = 0; i < s.x.length; i++) {
    if (s.x[i] === null || s.y[i] === null || s.y[i] === undefined || (log && s.x[i] <= 0)) continue;
    const d = Math.abs(place(s.x[i]) - place(at));
    if (d < distance) {
      distance = d;
      best = { x: s.x[i], y: s.y[i] };
    }
  }
  return best;
}
