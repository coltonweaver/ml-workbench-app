// Who was busy when: a lane per device or request, a bar for each stretch of
// work, and what else changed over the same time underneath.
import { html, useEffect, useMemo, useRef, useState } from "../../vendor/ui.js";
import { Chart } from "./chart.js";
import { axis, css, format, rgb, theme, tickLabel, ticks, useProbe, useWidth } from "./kit.js";

const LETTER = 7.3;
const WAITING = new Set(["queued", "waiting", "idle"]); // not work, so not in a color
const words = (name) => name.replaceAll("_", " ");

export function Timeline({ data }) {
  const box = useRef();
  const canvas = useRef();
  const width = useWidth(box);
  const [zoom, setZoom] = useState(1);
  const [at, setAt] = useState(null); // the span that was touched
  const [time, setTime] = useState(null);
  const { lanes, spans, unit, metrics, below } = data;
  const kinds = useMemo(() => [...new Set(spans.map((s) => s.kind))], [spans]);
  const working = kinds.filter((kind) => !WAITING.has(kind));
  const fill = (kind) => (WAITING.has(kind) || working.indexOf(kind) > 5 ? "--idle" : `--s${working.indexOf(kind) + 1}`);
  const [from, to] = useMemo(() => [Math.min(0, ...spans.map((s) => s.start)), Math.max(...spans.map((s) => s.end), 0) || 1], [spans]);
  const busy = useMemo(() => spans.reduce((sum, s) => sum + (WAITING.has(s.kind) ? 0 : s.end - s.start), 0) / ((to - from) * lanes.length || 1), [spans]);

  const tall = lanes.length <= 10 ? 30 : lanes.length <= 24 ? 18 : 9;
  const gap = tall > 12 ? 4 : 1.5;
  const left = Math.min(96, 12 + LETTER * Math.max(...lanes.map((l) => l.length), 3));
  const inner = Math.max(0, (width - left) * zoom - 8);
  const height = lanes.length * tall;
  const x = axis([from, to], [0, inner]);
  const every = Math.max(1, Math.ceil(16 / tall));
  const picked = at !== null && at < spans.length ? at : null;

  useEffect(() => {
    if (!inner) return;
    const dots = Math.min(2, window.devicePixelRatio || 1);
    const element = canvas.current;
    element.width = Math.round(inner * dots);
    element.height = Math.round(height * dots);
    const context = element.getContext("2d");
    context.scale(dots, dots);
    const fills = new Map(kinds.map((kind) => [kind, css(rgb(fill(kind)))]));
    const [ink, line] = [css(rgb("--ink")), css(rgb("--line"))];
    context.fillStyle = line;
    for (let i = every; i < lanes.length; i += every) context.fillRect(0, i * tall - 0.25, inner, 0.5);
    context.font = "600 13px system-ui, sans-serif";
    context.textBaseline = "middle";
    spans.forEach((span, i) => {
      const [a, b] = [x(span.start), x(span.end)];
      const w = Math.max(1, b - a - (b - a > 4 ? 1 : 0));
      context.globalAlpha = picked === null || picked === i ? 1 : 0.45;
      context.fillStyle = fills.get(span.kind);
      context.beginPath();
      context.roundRect(a, span.lane * tall + gap / 2, w, tall - gap, Math.min(4, w / 3, tall / 4));
      context.fill();
      if (span.label && tall >= 18 && context.measureText(span.label).width + 8 < w) {
        context.fillStyle = "#fff";
        context.fillText(span.label, a + 5, span.lane * tall + tall / 2 + 0.5);
      }
    });
    context.globalAlpha = 1;
    if (picked !== null) {
      const span = spans[picked];
      context.strokeStyle = ink;
      context.lineWidth = 1.5;
      context.strokeRect(x(span.start), span.lane * tall + gap / 2, Math.max(2, x(span.end) - x(span.start)), tall - gap);
    }
  }, [data, inner, picked, theme.value]);

  const probe = useProbe((p) => {
    if (!p) return;
    const lane = Math.floor(p.y / tall);
    const when = x.invert(p.x);
    setTime(when);
    // A finger is wider than most bars: the nearest one in the lane.
    let best = null;
    let distance = 14;
    spans.forEach((span, i) => {
      if (span.lane !== lane) return;
      const d = when < span.start ? x(span.start) - p.x : when > span.end ? p.x - x(span.end) : 0;
      if (d < distance) [best, distance] = [i, d];
    });
    setAt(best);
  });
  const span = picked === null ? null : spans[picked];
  const named = kinds.length > 1 || kinds[0];
  return html`<div class="timeline" ref=${box}>
    ${Object.keys(metrics).length > 0 && html`<dl class="stats run-stats">${Object.entries(metrics).map(([name, value]) => html`<div><dt>${words(name)}</dt><dd>${format(Number(value.toPrecision(4)))}</dd></div>`)}</dl>`}
    ${named && html`<div class="legend">${kinds.map((kind) => html`<span class="entry"><i data-kind="bar" style=${`--color:var(${fill(kind)})`} />${kind ?? "other"}</span>`)}</div>`}
    ${width > 0 && html`<div class="lanes">
      <div class="lane-names" style=${`width:${left}px;height:${height}px`}>${lanes.map((lane, i) => i % every === 0 && html`<span style=${`top:${(i + (every > 1 ? 0 : 0.5)) * tall}px`} data-top=${every > 1}>${lane}</span>`)}</div>
      <div class="lane-view">
        <canvas ref=${canvas} style=${`width:${inner}px;height:${height}px`} role="img" aria-label=${`${spans.length} spans on ${lanes.length} lanes over ${format(to)} ${unit}`} ...${probe} />
        <svg width=${inner + 8} height="22" aria-hidden="true">${ticks([from, to], Math.max(2, inner / 80)).map((t) => html`<text class="tick" x=${Math.min(inner - 4, Math.max(8, x(t)))} y="16" text-anchor="middle">${tickLabel(t)}</text>`)}</svg>
        ${below.map((series) => html`<div class="under" key=${series.name}><p class="note">${series.name}</p>
          <${Chart} height=${88} fixed=${inner + 8} left=${0} zero label=${series.name} xDomain=${[from, to]} probe=${time} onProbe=${setTime}
            series=${[{ ...series, color: "var(--s1)" }]} /></div>`)}
      </div></div>`}
    <div class="row">${spans.length > 24 && html`<div class="choices" role="group" aria-label="Zoom">${[1, 3, 10].map((k) => html`<button type="button" class="button small" aria-pressed=${zoom === k} onClick=${() => setZoom(k)}>${k}×</button>`)}</div>`}
      ${lanes.length <= 24 && html`<span class="note">Busy ${Math.round(100 * busy)}% of the time</span>`}</div>
    <p class="note reading-line">${span
      ? html`<b>${lanes[span.lane]}</b>${(span.label || span.kind) && html`, <b>${[span.kind, span.label].filter(Boolean).join(" ")}</b>`}: ${format(span.start)} to ${format(span.end)} ${unit}, <b>${format(span.end - span.start)} ${unit}</b>`
      : `Touch a bar to read it. Time runs in ${unit === "s" ? "seconds" : unit === "ms" ? "milliseconds" : `${unit}s`}.`}</p>
  </div>`;
}
