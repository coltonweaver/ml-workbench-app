// A training run as it happens: loss, gradient sizes, learning rate, speed.
import { html, useMemo, useState } from "../../vendor/ui.js";
import { Chart } from "./chart.js";
import { color } from "./plot.js";

const NOISY = 150; // more points than this and the trend is easier to see smoothed

/** A running average that forgets: each point is a tenth new. */
function smooth({ x, y }) {
  let mean = y[0];
  return { x, y: y.map((v) => (mean = 0.9 * mean + 0.1 * v)) };
}

export function Training({ data }) {
  const [wanted, setWanted] = useState(null);
  const [at, setAt] = useState(null);
  const { points, stride, done } = data;
  const steps = useMemo(() => points.map((p) => p.step), [points]);
  const pick = (key) => points.map((p) => p[key] ?? null);
  /** Only the steps that have it, so that a value logged now and then is still a line. */
  const kept = (values) => {
    const at = values.flatMap((v, i) => (v === null || v === undefined ? [] : [i]));
    return { x: at.map((i) => steps[i]), y: at.map((i) => values[i]) };
  };
  if (!points.length) return html`<p class="note">Waiting for the first step.</p>`;

  const last = points.at(-1);
  const loss = kept(pick("loss"));
  const validation = kept(pick("val_loss"));
  const best = validation.y.reduce((b, v, i) => (v < validation.y[b] ? i : b), 0);
  const speeds = kept(pick("tokens_per_sec"));
  const recent = speeds.y.slice(-20);
  const speed = recent.length ? recent.reduce((a, b) => a + b, 0) / recent.length : null;

  const smoothed = wanted ?? loss.y.length > NOISY;
  const even = (values) => (smoothed && values.y.length > 20 ? smooth(values) : values);
  const main = [
    ...(loss.y.length ? smoothed
      ? [{ name: "train", color: color(0), ...loss, faint: true }, { name: "train", color: color(0), ...smooth(loss) }]
      : [{ name: "train", color: color(0), ...loss }] : []),
    ...(validation.y.length ? [{ name: "validation", color: color(1), ...validation }] : []),
  ];
  const layers = [...new Set(points.flatMap((p) => Object.keys(p.grad_norms ?? {})))];
  const metrics = [...new Set(points.flatMap((p) => Object.keys(p.metrics ?? {})))];
  const domain = [steps[0], Math.max(last.step, steps[0] + 1)];
  const shared = { xDomain: domain, probe: at, onProbe: setAt };
  const panel = (title, props) => html`<div class="panel" key=${title}><p class="chart-title">${title}</p><${Chart} height=${130} label=${title} ...${shared} ...${props} /></div>`;
  return html`
    <dl class="stats run-stats">
      <div><dt>Step</dt><dd>${last.step.toLocaleString("en")}</dd></div>
      ${loss.y.length > 0 && html`<div><dt>Loss</dt><dd>${loss.y.at(-1).toFixed(3)}</dd></div>`}
      ${validation.y.length > 0 && html`<div><dt>Best validation</dt><dd>${validation.y[best].toFixed(3)}</dd><small>step ${validation.x[best].toLocaleString("en")}</small></div>`}
      ${speed !== null && html`<div><dt>Tokens a second</dt><dd>${Math.round(speed).toLocaleString("en")}</dd></div>`}
    </dl>
    ${main.length > 0 && html`<${Chart} height=${210} xLabel="step" yLabel="loss" series=${main} legend ...${shared} />`}
    <div class="row">${loss.y.length > 20 && html`<button type="button" class="button small" aria-pressed=${smoothed} onClick=${() => setWanted(!smoothed)}>Smooth</button>`}
      ${!done && html`<span class="note">Drawn as it trains</span>`}
      ${stride > 1 && html`<span class="note">Every ${stride} logged steps</span>`}</div>
    <div class="panels">
      ${layers.length > 0 && panel("Gradient norm by layer", {
        logY: true, legend: true,
        series: layers.map((name, i) => ({ name, color: layers.length > 6 ? depth(i, layers.length) : color(i), ...even(kept(points.map((p) => p.grad_norms?.[name]))) })),
      })}
      ${points.some((p) => p.lr !== undefined) && panel("Learning rate", { zero: true, series: [{ name: "learning rate", color: color(0), ...kept(pick("lr")) }] })}
      ${metrics.map((name) => panel(name, { series: [{ name, color: color(0), ...even(kept(points.map((p) => p.metrics?.[name]))) }] }))}
      ${speeds.y.length > 1 && panel("Tokens a second", { zero: true, series: [{ name: "tokens a second", color: color(0), ...even(speeds) }] })}
    </div>`;
}

/** Many layers in order get one hue, first to last. */
const depth = (i, count) => `color-mix(in oklab, var(--high) ${Math.round(20 + (80 * i) / (count - 1))}%, var(--low))`;
