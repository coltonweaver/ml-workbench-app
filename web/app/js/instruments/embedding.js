import { html, useRef, useState } from "../../vendor/ui.js";
import { axis, extent, format, useProbe, useWidth, visibleToken } from "./kit.js";
import { color } from "./plot.js";

const NAMED = 80; // more points than this and the names would only get in the way

/** Rows of a matrix as points in two dimensions, each with its name. */
export function Embedding({ data }) {
  const box = useRef();
  const width = useWidth(box);
  const [at, setAt] = useState(null);
  const { points, labels, classes, method, explained_variance: explained, dim } = data;
  const height = Math.round(Math.min(420, Math.max(240, width * 0.86)));
  const named = points.length <= NAMED;
  const kinds = [...new Set(classes)];
  const legend = kinds.length > 1;

  // The same scale on both axes: distances are what the picture is for.
  const [dx, dy] = [extent([points.map((p) => p[0])], { pad: 0.07 }), extent([points.map((p) => p[1])], { pad: 0.07 })];
  const unit = Math.min(width / (dx[1] - dx[0]), height / (dy[1] - dy[0]));
  const middle = ([a, b], size) => [(a + b) / 2 - size / unit / 2, (a + b) / 2 + size / unit / 2];
  const x = axis(middle(dx, width), [0, width]);
  const y = axis(middle(dy, height), [height, 0]);

  const probe = useProbe((p) => {
    if (!p) return setAt(null);
    let best = 0;
    points.forEach((q, i) => {
      if (Math.hypot(x(q[0]) - p.x, y(q[1]) - p.y) < Math.hypot(x(points[best][0]) - p.x, y(points[best][1]) - p.y)) best = i;
    });
    return setAt(best);
  });
  const picked = at !== null && at < points.length ? at : null;
  const variance = explained?.length === 2 ? `, which keeps ${Math.round(100 * explained[0])}% + ${Math.round(100 * explained[1])}% of the variance` : "";
  return html`<div ref=${box}>
    ${legend && html`<div class="legend">${kinds.map((kind, i) => html`<span class="entry"><i data-kind="scatter" style=${`--color:${color(i)}`} />${kind}</span>`)}</div>`}
    ${width > 0 && html`<svg class="embedding" width=${width} height=${height} role="img" aria-label=${`${points.length} points in two dimensions`} ...${probe}>
      <line class="grid" x1=${x(0)} x2=${x(0)} y1="0" y2=${height} /><line class="grid" y1=${y(0)} y2=${y(0)} x1="0" x2=${width} />
      ${points.map((p, i) => html`<circle key=${i} class="dot" data-on=${i === picked} cx=${x(p[0])} cy=${y(p[1])} r=${i === picked ? 7 : named ? 4.5 : 3.5}
        style=${`fill:${color(kinds.indexOf(classes[i]))}`} />`)}
      ${named && points.map((p, i) => html`<text key=${`t${i}`} class="point-name" x=${x(p[0])} y=${y(p[1]) - 8} text-anchor="middle">${visibleToken(labels[i])}</text>`)}
    </svg>`}
    <p class="note reading-line">${picked === null
      ? `${points.length} rows of ${dim} numbers, ${method.toUpperCase()} down to two${variance}.`
      : html`<b>${visibleToken(labels[picked])}</b>${legend && ` (${classes[picked]})`} at (${format(points[picked][0])}, ${format(points[picked][1])})`}</p>
  </div>`;
}
