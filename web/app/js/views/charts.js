// The two charts of the prediction score.
import { html } from "../../vendor/ui.js";
import { Chart } from "../instruments/chart.js";

/** How often the learner was right, at each level of confidence. */
export function Calibration({ buckets }) {
  const percent = (v) => Math.round(v * 100);
  return html`<figure><figcaption class="chart-title">How often you're right when you say you're sure</figcaption>
    <${Chart} height=${200} xLabel="how sure you were, %" yLabel="right, %" xDomain=${[45, 95]} yDomain=${[0, 104]} legend
      series=${[
        { name: "you", kind: "scatter", color: "var(--s1)", x: buckets.map((b) => percent(b.confidence)), y: buckets.map((b) => percent(b.hitRate)) },
        { name: "perfectly calibrated", color: "var(--ink-2)", dashed: true, x: [45, 50, 70, 90, 95], y: [45, 50, 70, 90, 95] },
      ]} /></figure>`;
}

export function RunningScore({ history }) {
  return html`<figure><figcaption class="chart-title">Share of predictions you got right so far</figcaption>
    <${Chart} height=${150} xLabel="prediction" yLabel="right, %" yDomain=${[0, 104]}
      series=${[{ name: "right", color: "var(--s1)", x: history.map((_, i) => i + 1), y: history.map((h) => Math.round(h.hitRate * 100)) }]} /></figure>`;
}
