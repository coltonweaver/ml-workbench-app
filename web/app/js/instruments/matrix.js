import { html, useMemo, useRef, useState } from "../../vendor/ui.js";
import { Heatmap, Scale, scale } from "./heat.js";
import { format, theme, useWidth, visibleToken } from "./kit.js";

/** A heatmap of any table: counts, similarities, the effect of a patch. */
export function Matrix({ data }) {
  const box = useRef();
  const width = useWidth(box);
  const [at, setAt] = useState(null);
  const { values, rows, cols, log_scale: log } = data;
  const [min, max] = useMemo(() => {
    const all = values.flat().filter((v) => v !== null);
    return all.length ? [Math.min(...all), Math.max(...all)] : [0, 1];
  }, [values]);
  const color = useMemo(() => scale(min, max, { log }), [min, max, log, theme.value]);
  const picked = at && at[0] < values.length && at[1] < values[0].length ? at : null;
  const name = (list, i, word) => (list ? html`<b>${visibleToken(list[i])}</b>` : html`${word} <b>${i}</b>`);
  return html`<div ref=${box}>
    ${width > 0 && html`<${Heatmap} values=${values} color=${color} rows=${rows?.map(visibleToken)} columns=${cols?.map(visibleToken)}
      width=${width} at=${picked} onPick=${setAt} numbers=${values[0].length <= 8 && values.length <= 12}
      label=${`${values.length} by ${values[0].length} values from ${format(min)} to ${format(max)}`} />`}
    <${Scale} min=${min} max=${max} />
    <p class="note reading-line">${picked
      ? html`${name(rows, picked[0], "row")}, ${name(cols, picked[1], "column")}: <b>${format(values[picked[0]][picked[1]])}</b>`
      : "Touch a cell to read it."}</p>
  </div>`;
}
