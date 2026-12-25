// Where each token looks. Pick a head, then tap a token in the text to see
// what it attends to, or read the whole table.
import { html, useMemo, useRef, useState } from "../../vendor/ui.js";
import * as bench from "../state/workbench.js";
import { Icon } from "../views/icons.js";
import { Cells, Heatmap, scale } from "./heat.js";
import { css, format, theme, useWidth, visibleToken } from "./kit.js";

export function Attention({ data }) {
  const box = useRef();
  const width = useWidth(box);
  const { tokens, layers, callback, prompt } = data;
  const [picked, setPicked] = useState({ layer: layers.length - 1, head: 0 });
  const [at, setAt] = useState(null);
  const layer = Math.min(picked.layer, layers.length - 1);
  const { heads } = layers[layer];
  const head = Math.min(picked.head, heads.length - 1);
  const weights = heads[head];
  const color = useMemo(() => scale(0, 1), [theme.value]);
  const query = Math.min(at?.[0] ?? tokens.length - 1, tokens.length - 1);
  const key = at && at[1] < tokens.length ? at[1] : weights[query].indexOf(Math.max(...weights[query]));
  const names = tokens.map(visibleToken);
  return html`<div class="attention" ref=${box}>
    ${callback && html`<${Prompt} callback=${callback} prompt=${prompt} />`}
    ${layers.length > 1 && html`<div class="choices" role="group" aria-label="Layer">${layers.map(({ name }, i) => html`<button type="button" class="button small"
      aria-pressed=${i === layer} onClick=${() => setPicked({ layer: i, head })}>${name}</button>`)}</div>`}
    ${heads.length > 1 && html`<div class="heads" role="group" aria-label="Head">${heads.map((h, i) => html`<button type="button" aria-pressed=${i === head}
        onClick=${() => setPicked({ layer, head: i })}>
      <${Cells} values=${h} color=${color} width=${64} height=${64} label="" /><span>head ${i}</span></button>`)}</div>`}
    <p class="tokens" aria-label="Tokens">${names.map((name, i) => {
      const [r, g, b] = color(weights[query][i]);
      const ink = 0.299 * r + 0.587 * g + 0.114 * b > 140 ? "#141413" : "#fff";
      return html`<button type="button" class="token" aria-pressed=${i === query} aria-label=${`${name}, weight ${format(weights[query][i])}`}
        style=${`background:${css([r, g, b])};color:${ink}`} onClick=${() => setAt([i, i === query ? key : weights[i].indexOf(Math.max(...weights[i]))])}>${name}</button>${tokens[i].includes("\n") && html`<br />`}`;
    })}</p>
    ${width > 0 && html`<${Heatmap} values=${weights} color=${color} rows=${names} columns=${names} width=${Math.min(width, 440)}
      at=${[query, key]} onPick=${(cell) => cell && setAt(cell)} label=${`Attention of ${layers[layer].name}, head ${head}`} />`}
    <p class="note reading-line"><b>${names[query]}</b> (${query}) looks at <b>${names[key]}</b> (${key}) with weight <b>${format(weights[query][key])}</b>. Each row adds up to 1.</p>
  </div>`;
}

function Prompt({ callback, prompt }) {
  const [text, setText] = useState(prompt ?? "");
  const [trouble, setTrouble] = useState(null);
  const busy = Boolean(bench.python.busy.value);
  const submit = (event) => {
    event.preventDefault();
    if (!text) return;
    setTrouble(null);
    const run = bench.rerunInstrument(callback, text);
    run?.done.then(() => setTrouble(run.error ? run.error.evalue : null));
  };
  return html`<form class="ask-again" onSubmit=${submit}>
      <textarea class="field" rows="1" aria-label="Text for the model" value=${text} onInput=${(e) => setText(e.currentTarget.value)} />
      <button class="button square" aria-label="Run the model on this text" disabled=${busy || !text}><${Icon} name="play" /></button>
    </form>
    ${trouble && html`<p class="note" role="alert" data-tone="warn">${trouble}</p>`}`;
}
