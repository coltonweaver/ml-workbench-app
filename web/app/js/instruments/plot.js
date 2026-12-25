import { html } from "../../vendor/ui.js";
import { Chart } from "./chart.js";

/** The fixed order of series colors; the seventh and on share gray and are told apart by name. */
export const color = (i) => (i < 6 ? `var(--s${i + 1})` : "var(--ink-2)");

export function Plot({ data }) {
  return html`<${Chart} height=${230} logX=${data.log_x} logY=${data.log_y} xLabel=${data.x_label} yLabel=${data.y_label}
    series=${data.series.map((s, i) => ({ ...s, color: color(i) }))} />`;
}
