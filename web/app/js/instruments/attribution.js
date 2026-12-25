// Which parts of the model, at which tokens, pushed the answer up or down.
import { html, useMemo, useRef, useState } from "../../vendor/ui.js";
import { Heatmap, Scale, scale } from "./heat.js";
import { format, theme, useWidth, visibleToken } from "./kit.js";

export function Attribution({ data }) {
  const box = useRef();
  const width = useWidth(box);
  const { tokens, target, graph } = data;
  const [view, setView] = useState("graph");
  const names = tokens.map(visibleToken);
  return html`<div class="attribution" ref=${box}>
    ${target && html`<p class="note">What led to <b>${visibleToken(target.token)}</b> after token ${target.pos}, <b>${names[target.pos] ?? ""}</b></p>`}
    ${graph && html`<div class="choices" role="group" aria-label="View">
      <button type="button" class="button small" aria-pressed=${view === "graph"} onClick=${() => setView("graph")}>Graph</button>
      <button type="button" class="button small" aria-pressed=${view === "table"} onClick=${() => setView("table")}>Table</button></div>`}
    ${width > 0 && (graph && view === "graph" ? html`<${Paths} data=${data} names=${names} width=${width} />` : html`<${Table} data=${data} names=${names} width=${width} />`)}
  </div>`;
}

function Table({ data, names, width }) {
  const { values, components } = data;
  const [at, setAt] = useState(null);
  const [min, max] = useMemo(() => {
    const all = values.flat().filter((v) => v !== null);
    return all.length ? [Math.min(...all), Math.max(...all)] : [0, 1];
  }, [values]);
  const color = useMemo(() => scale(min, max), [min, max, theme.value]);
  const picked = at && at[0] < components.length && at[1] < names.length ? at : null;
  // Rows from the output down to the embedding, as in the graph.
  const flipped = values.toReversed();
  const labels = components.toReversed();
  return html`<div class="scroller"><${Heatmap} values=${flipped} color=${color} rows=${labels} columns=${names} width=${width} least=${20} at=${picked} onPick=${(cell) => cell && setAt(cell)}
      label=${`Attribution of ${components.length} components at ${names.length} tokens`} /></div>
    <${Scale} min=${min} max=${max} />
    <p class="note reading-line">${picked ? html`<b>${labels[picked[0]]}</b> at <b>${names[picked[1]]}</b> (${picked[1]}): <b>${format(flipped[picked[0]][picked[1]])}</b>`
      : "Touch a cell to read it. Red pushed the answer up, blue pushed it down."}</p>`;
}

/** Tokens left to right, components bottom to top, a line for each effect that passes between them. */
function Paths({ data, names, width }) {
  const { components, graph } = data;
  const { nodes, edges } = graph;
  const [picked, setPicked] = useState(null);
  const used = [...new Set(nodes.map((n) => n.pos))].sort((a, b) => a - b);
  const levels = [...new Set(nodes.map((n) => n.component))].sort((a, b) => a - b);
  const left = Math.min(110, 16 + 8.2 * Math.max(...levels.map((c) => components[c].length)));
  const step = Math.max(38, Math.min(90, (width - left - 10) / used.length));
  const rise = 62;
  const w = left + step * used.length + 4;
  const h = rise * levels.length + 40;
  const x = (node) => left + step * (used.indexOf(node.pos) + 0.5);
  const y = (node) => 26 + rise * (levels.length - 1 - levels.indexOf(node.component));
  const strongest = Math.max(1e-9, ...nodes.map((n) => Math.abs(n.effect)));
  const heaviest = Math.max(1e-9, ...edges.map((e) => Math.abs(e.weight)));
  const on = (edge) => picked === null || edge.source === picked || edge.target === picked;
  const near = picked === null ? null : new Set([picked, ...edges.filter(on).flatMap((e) => [e.source, e.target])]);
  const title = (node) => `${components[node.component]} at ${names[node.pos]} (${node.pos})`;
  const links = picked === null ? [] : edges.filter(on).sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight)).slice(0, 5);
  return html`<div class="scroller"><svg width=${w} height=${h} role="group" aria-label="Attribution graph">
      ${levels.map((c) => html`<text key=${c} class="tick" x=${left - 10} y=${y({ component: c }) + 4.5} text-anchor="end">${components[c]}</text>
        <line class="grid" x1=${left} x2=${w} y1=${y({ component: c })} y2=${y({ component: c })} />`)}
      ${used.map((pos) => html`<text key=${pos} class="tick token-name" x=${x({ pos })} y=${h - 14} text-anchor="middle">${names[pos]}</text>`)}
      ${edges.map((edge, i) => {
        const [a, b] = [nodes[edge.source], nodes[edge.target]];
        const middle = (y(a) + y(b)) / 2;
        const d = a.component === b.component ? `M${x(a)} ${y(a)}Q${(x(a) + x(b)) / 2} ${y(a) - 26} ${x(b)} ${y(b)}` : `M${x(a)} ${y(a)}C${x(a)} ${middle} ${x(b)} ${middle} ${x(b)} ${y(b)}`;
        return html`<path key=${i} class="flow" data-off=${!on(edge)} data-sign=${edge.weight < 0 ? "minus" : "plus"} d=${d} stroke-width=${1 + (4 * Math.abs(edge.weight)) / heaviest} />`;
      })}
      ${nodes.map((node, i) => html`<g key=${i} class="part" role="button" tabindex="0" aria-pressed=${picked === i} aria-label=${`${title(node)}, ${format(node.effect)}`}
          data-off=${near !== null && !near.has(i)} data-sign=${node.effect < 0 ? "minus" : "plus"}
          onClick=${() => setPicked(picked === i ? null : i)} onKeyDown=${(e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), setPicked(picked === i ? null : i))}>
        <circle class="reach" cx=${x(node)} cy=${y(node)} r="20" /><circle class="dot" cx=${x(node)} cy=${y(node)} r=${5 + (9 * Math.abs(node.effect)) / strongest} /></g>`)}
    </svg></div>
    <p class="note reading-line">${picked === null ? "Tap a circle to follow its connections. Bigger means a larger effect; red up, blue down."
      : html`<b>${title(nodes[picked])}</b>: <b>${format(nodes[picked].effect)}</b>`}</p>
    ${links.length > 0 && html`<ul class="links">${links.map((edge) => html`<li>${edge.source === picked ? html`to ${title(nodes[edge.target])}` : html`from ${title(nodes[edge.source])}`} <b>${format(edge.weight)}</b></li>`)}</ul>`}`;
}
