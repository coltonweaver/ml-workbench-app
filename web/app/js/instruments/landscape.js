// A loss surface over one or two knobs, with the path an optimizer took.
// Touch it anywhere to read the value and the slope there.
import { html, useEffect, useMemo, useRef, useState } from "../../vendor/ui.js";
import { Chart } from "./chart.js";
import { axis, css, format, mix, rgb, theme, tickLabel, ticks, useProbe, useWidth } from "./kit.js";

export const Landscape = ({ data }) => (data.dims === 1 ? html`<${Curve} data=${data} />` : html`<${Surface} data=${data} />`);

function Curve({ data }) {
  const [at, setAt] = useState(null);
  const { x: xs, line, path, labels } = data;
  const reading = at === null ? null : slopeAt(xs, line, at);
  return html`
    <${Chart} height=${230} xLabel=${labels[0]} onProbe=${setAt} probe=${null} legend=${path.length > 0} label=${`f over ${labels[0]}`}
      series=${[
        { name: "f", color: "var(--s2)", x: xs, y: line },
        ...(path.length ? [{ name: "path", color: "var(--s1)", x: path.map((p) => p[0]), y: path.map((p) => p[1]), kind: "line" }] : []),
      ]}>${({ x, y, left, width }) => html`
        ${path.map(([px, py], i) => px !== null && py !== null && html`<circle key=${i} class="dot" cx=${x(px)} cy=${y(py)}
          r=${i === 0 || i === path.length - 1 ? 5.5 : 4} style=${`fill:${i === 0 ? "var(--surface)" : "var(--s1)"};stroke:${i === 0 ? "var(--s1)" : "var(--surface)"}`} />`)}
        ${reading && html`<${Tangent} reading=${reading} x=${x} y=${y} from=${left} to=${width - 10} />`}`}<//>
    <p class="note reading-line">${reading
      ? html`${labels[0]} = <b>${format(reading.x)}</b>, f = <b>${format(reading.f)}</b>, slope <b>${format(reading.slope)}</b>`
      : "Touch the curve to read its slope."}</p>`;
}

/** The value between two samples, and the slope of the line through them. */
function slopeAt(xs, values, at) {
  const step = xs[1] - xs[0];
  const i = Math.min(xs.length - 2, Math.max(0, Math.floor((at - xs[0]) / step)));
  const [a, b] = [values[i], values[i + 1]];
  if (a === null || b === null) return null;
  const f = a + ((at - xs[i]) / step) * (b - a);
  // Centered on the reading: a wider step where there is one.
  const [before, after] = [values[i - 1] ?? a, values[i + 2] ?? b];
  const span = (i > 0 && values[i - 1] !== null ? 1 : 0) + 1 + (i + 2 < xs.length && values[i + 2] !== null ? 1 : 0);
  return { x: at, f, slope: (after - before) / (span * step) };
}

function Tangent({ reading, x, y, from, to }) {
  const [cx, cy] = [x(reading.x), y(reading.f)];
  const dx = (x(reading.x + 1) - x(reading.x)) || 1;
  const dy = y(reading.f + reading.slope) - y(reading.f);
  const length = 70 / Math.hypot(dx, dy);
  const clip = (v) => Math.min(to, Math.max(from, v));
  const [x1, x2] = [clip(cx - dx * length), clip(cx + dx * length)];
  return html`<line class="tangent" x1=${x1} y1=${cy + ((x1 - cx) * dy) / dx} x2=${x2} y2=${cy + ((x2 - cx) * dy) / dx} />
    <circle class="dot" cx=${cx} cy=${cy} r="6" style="fill:var(--ink)" />`;
}

// Two knobs: a map with height as color, in bands so that the shape shows.

const BANDS = 14;

function Surface({ data }) {
  const box = useRef();
  const canvas = useRef();
  const width = useWidth(box);
  const [at, setAt] = useState(null);
  const { x: xs, y: ys, grid, path, labels } = data;
  const dark = theme.value; // redraw when it changes

  const range = useMemo(() => {
    const all = grid.flat().filter((v) => v !== null);
    return [Math.min(...all), Math.max(...all)];
  }, [grid]);

  const left = 46;
  const bottom = 24;
  const inner = Math.min(width - 6, 460); // `width` is without the margin
  const height = Math.round(inner * 0.86);
  const x = axis([xs[0], xs.at(-1)], [0, inner]);
  const y = axis([ys[0], ys.at(-1)], [height, 0]);

  const value = (px, py) => {
    const u = Math.min(xs.length - 1.0001, Math.max(0, (x.invert(px) - xs[0]) / (xs[1] - xs[0])));
    const v = Math.min(ys.length - 1.0001, Math.max(0, (y.invert(py) - ys[0]) / (ys[1] - ys[0])));
    const [i, j] = [Math.floor(u), Math.floor(v)];
    const [a, b, c, d] = [grid[j][i], grid[j][i + 1], grid[j + 1][i], grid[j + 1][i + 1]];
    if (a === null || b === null || c === null || d === null) return null;
    const [s, t] = [u - i, v - j];
    const [across, up] = [xs[1] - xs[0], ys[1] - ys[0]];
    return {
      x: xs[0] + u * across, y: ys[0] + v * up,
      f: (a * (1 - s) + b * s) * (1 - t) + (c * (1 - s) + d * s) * t,
      slope: [((b - a) * (1 - t) + (d - c) * t) / across, ((c - a) * (1 - s) + (d - b) * s) / up],
    };
  };

  useEffect(() => {
    if (inner <= 0) return;
    const scale = Math.min(2, window.devicePixelRatio || 1);
    const [w, h] = [Math.round(inner * scale), Math.round(height * scale)];
    const element = canvas.current;
    element.width = w;
    element.height = h;
    const context = element.getContext("2d");
    const image = context.createImageData(w, h);
    const stops = [rgb("--low"), rgb("--high")];
    const bands = Array.from({ length: BANDS }, (_, i) => mix(stops, i / (BANDS - 1)));
    const empty = rgb("--zero");
    const [low, high] = range;
    // The same bilinear reading as above, unrolled: this is every pixel.
    for (let row = 0, to = 0; row < h; row++) {
      const v = Math.min(ys.length - 1.0001, (1 - (row + 0.5) / h) * (ys.length - 1));
      const j = Math.floor(v);
      const t = v - j;
      const [near, far] = [grid[j], grid[j + 1]];
      for (let column = 0; column < w; column++, to += 4) {
        const u = Math.min(xs.length - 1.0001, ((column + 0.5) / w) * (xs.length - 1));
        const i = Math.floor(u);
        const s = u - i;
        const [a, b, c, d] = [near[i], near[i + 1], far[i], far[i + 1]];
        let color = empty;
        if (a !== null && b !== null && c !== null && d !== null) {
          const f = (a * (1 - s) + b * s) * (1 - t) + (c * (1 - s) + d * s) * t;
          // Square root: a bowl's floor gets as many bands as its walls.
          color = bands[Math.min(BANDS - 1, Math.floor(Math.sqrt((f - low) / (high - low || 1)) * BANDS))];
        }
        image.data[to] = color[0];
        image.data[to + 1] = color[1];
        image.data[to + 2] = color[2];
        image.data[to + 3] = 255;
      }
    }
    context.putImageData(image, 0, 0);
  }, [grid, inner, height, dark]);

  const probe = useProbe((p) => setAt(p && { x: p.x, y: p.y }));
  const reading = at && value(at.x, at.y);
  const steps = path.filter((p) => p[0] !== null && p[1] !== null);
  const line = steps.map((p, i) => `${i ? "L" : "M"}${x(p[0]).toFixed(1)} ${y(p[1]).toFixed(1)}`).join("");
  let arrow = null;
  if (reading) {
    const [dx, dy] = [-reading.slope[0] * (inner / (xs.at(-1) - xs[0])), reading.slope[1] * (height / (ys.at(-1) - ys[0]))];
    const length = Math.hypot(dx, dy);
    if (length > 0) arrow = [(dx / length) * 40, (dy / length) * 40];
  }
  const here = reading && [x(reading.x), y(reading.y)];
  return html`
    <div class="map" ref=${box} style=${`padding-left:${left}px;padding-bottom:${bottom}px`}>
      <canvas ref=${canvas} style=${`width:${Math.max(0, inner)}px;height:${Math.max(0, height)}px`} />
      ${inner > 0 && html`<svg width=${inner} height=${height} style=${`left:${left}px`} role="img"
          aria-label=${`Height over ${labels[0]} and ${labels[1]}, from ${format(range[0])} to ${format(range[1])}`} ...${probe}>
        ${ticks([xs[0], xs.at(-1)], Math.max(2, inner / 70)).map((t) => html`<text class="tick" x=${x(t)} y=${height + 18} text-anchor="middle">${tickLabel(t)}</text>`)}
        ${ticks([ys[0], ys.at(-1)], Math.max(2, height / 56)).map((t) => html`<text class="tick" x="-8" y=${y(t) + 4.5} text-anchor="end">${tickLabel(t)}</text>`)}
        ${steps.length > 1 && html`<path class="walk-edge" d=${line} /><path class="walk" d=${line} />`}
        ${steps.map((p, i) => html`<circle key=${i} class="step" data-first=${i === 0} data-last=${i === steps.length - 1 && i > 0} cx=${x(p[0])} cy=${y(p[1])} r=${i === 0 || i === steps.length - 1 ? 6 : 3} />`)}
        ${here && html`<g transform=${`translate(${here[0]} ${here[1]})`}>
          ${arrow && html`<g class="downhill"><line x2=${arrow[0]} y2=${arrow[1]} /><path d="M-9-6L0 0L-9 6" transform=${`translate(${arrow[0]} ${arrow[1]}) rotate(${(Math.atan2(arrow[1], arrow[0]) * 180) / Math.PI})`} /></g>`}
          <circle class="here" r="6" /></g>`}
      </svg>`}
    </div>
    <div class="scale"><span>${format(range[0])}</span><i style=${`--from:${css(rgb("--low"))};--to:${css(rgb("--high"))}`} /><span>${format(range[1])}</span></div>
    <p class="note reading-line">${reading
      ? html`${labels[0]} = <b>${format(reading.x)}</b>, ${labels[1]} = <b>${format(reading.y)}</b>: <b>${format(reading.f)}</b>. Gradient <b>(${format(reading.slope[0])}, ${format(reading.slope[1])})</b>`
      : steps.length > 1 ? "The path starts at the ring. Touch the map to see which way is downhill." : "Touch the map to see which way is downhill."}</p>`;
}
