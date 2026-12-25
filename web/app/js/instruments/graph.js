// A computation graph that computes itself: values forward, then gradients
// backward, a node at a time. It grows down the page on a narrow screen and
// across it on a wide one, and scrolls along with the step.
import { html, useEffect, useMemo, useRef, useState } from "../../vendor/ui.js";
import { Icon } from "../views/icons.js";
import { format, useWidth } from "./kit.js";

const NODE = { width: 104, height: 64 };
const GAP = { along: 34, across: 14 }; // between layers, and between the nodes of one
const LANE = 10; // the room a long edge gets where it passes a layer
const EDGE = 12;

/**
 * Puts nodes in layers, inputs first, and finds each a place across its layer.
 * An input sits right before whatever uses it. An edge that skips layers takes
 * a narrow lane through each, so that it goes around the nodes there.
 * @param {number} thick the size of a node across the layers
 * @returns {{ depth: number, size: number, nodes: Map<number, { layer: number, at: number }>, edges: { layer: number, at: number }[][] }}
 *   `at` is the middle of a node or lane; each edge is the places it goes through
 */
function arrange({ nodes, edges, order }, thick) {
  const inputs = new Map(nodes.map((n) => [n.id, []]));
  const uses = new Map(nodes.map((n) => [n.id, []]));
  for (const [from, to] of edges) {
    inputs.get(to).push(from);
    uses.get(from).push(to);
  }
  const depth = new Map();
  for (const id of order) depth.set(id, 1 + Math.max(-1, ...inputs.get(id).map((i) => depth.get(i))));
  for (const id of order) {
    if (!inputs.get(id).length && uses.get(id).length) depth.set(id, Math.min(...uses.get(id).map((u) => depth.get(u))) - 1);
  }

  const layers = [];
  const place = (layer, size) => {
    const item = { layer, size, at: 0, before: [], after: [] };
    (layers[layer] ??= []).push(item);
    return item;
  };
  const items = new Map(order.map((id) => [id, place(depth.get(id), thick)]));
  const chains = edges.map(([from, to]) => {
    const chain = [items.get(from)];
    for (let layer = depth.get(from) + 1; layer < depth.get(to); layer++) chain.push(place(layer, LANE));
    chain.push(items.get(to));
    chain.slice(1).forEach((item, i) => {
      item.before.push(chain[i]);
      chain[i].after.push(item);
    });
    return chain;
  });

  // Each item wants to be level with its neighbors. Give it that, in order and
  // without overlaps, layer by layer, there and back a few times.
  const settle = (layer, side) => {
    const wish = new Map(layer.map((item, i) => {
      const near = side ? item[side] : [];
      return [item, near.length ? near.reduce((sum, n) => sum + n.at, 0) / near.length : side ? item.at : i];
    }));
    layer.sort((a, b) => wish.get(a) - wish.get(b));
    layer.forEach((item, i) => {
      const previous = layer[i - 1];
      const least = previous ? previous.at + (previous.size + item.size) / 2 + GAP.across : -Infinity;
      item.at = Math.max(wish.get(item), least);
    });
    const shift = layer.reduce((sum, item) => sum + wish.get(item) - item.at, 0) / layer.length;
    for (const item of layer) item.at += shift;
  };
  layers.forEach((layer) => settle(layer, null));
  for (let pass = 0; pass < 8; pass++) {
    if (pass % 2) for (const layer of layers.toReversed()) settle(layer, "after");
    else for (const layer of layers) settle(layer, "before");
  }
  const all = layers.flat();
  const low = Math.min(...all.map((i) => i.at - i.size / 2));
  for (const item of all) item.at -= low;
  return { depth: layers.length, size: Math.max(...all.map((i) => i.at + i.size / 2)), nodes: items, edges: chains };
}

function phase(step, count, backward) {
  if (!step) return "Nothing computed yet";
  if (step < count) return `Forward: value ${step} of ${count}`;
  if (step === count) return backward ? "Forward is done. Backward starts at the output." : "Values only. Call backward() to see gradients.";
  if (step < 2 * count) return `Backward: gradient ${step - count} of ${count}`;
  return "All values and gradients";
}

export function Graph({ data }) {
  const box = useRef();
  const width = useWidth(box);
  const { order, nodes, edges, has_backward: backward } = data;
  const count = nodes.length;
  const last = backward ? 2 * count : count;
  const [at, setAt] = useState(null); // null: the end, wherever that is
  const [playing, setPlaying] = useState(false);
  const step = Math.min(at ?? last, last);
  const down = width < 560;
  const [thick, long] = down ? [NODE.width, NODE.height] : [NODE.height, NODE.width];
  const plan = useMemo(() => arrange(data, thick), [data, thick]);

  // When each node gets its value and its gradient, in steps.
  const rank = useMemo(() => new Map(order.map((id, i) => [id, i])), [data]);
  const current = !step ? null : step <= count ? order[step - 1] : order[2 * count - step];
  const finished = step === last;

  useEffect(() => {
    if (!playing) return undefined;
    if (step >= last) {
      setPlaying(false);
      return undefined;
    }
    const timer = setTimeout(() => setAt(step + 1), 550);
    return () => clearTimeout(timer);
  }, [playing, step, last]);

  const along = long + GAP.along;
  const needs = { across: plan.size + 2 * EDGE, along: plan.depth * along - GAP.along + 2 * EDGE };
  const [w, h] = down ? [Math.max(needs.across, width), needs.along] : [Math.max(needs.along, width), needs.across];
  const start = { across: ((down ? w : h) - plan.size) / 2, along: ((down ? h : w) - needs.along) / 2 + EDGE };
  const middle = ({ at }) => start.across + at;
  const near = ({ layer }) => start.along + layer * along;
  const corner = (id) => {
    const item = plan.nodes.get(id);
    const [side, far] = [middle(item) - thick / 2, near(item)];
    return down ? { x: side, y: far } : { x: far, y: side };
  };
  const line = (chain) => {
    const point = (across, far) => (down ? `${across} ${far}` : `${far} ${across}`);
    let d = `M${point(middle(chain[0]), near(chain[0]) + long)}`;
    chain.slice(1).forEach((item, i) => {
      const [from, to] = [near(chain[i]) + long, near(item)];
      const half = (from + to) / 2;
      d += `C${point(middle(chain[i]), half)} ${point(middle(item), half)} ${point(middle(item), to)}`;
      if (i < chain.length - 2) d += `L${point(middle(item), to + long)}`;
    });
    return d;
  };

  // Keep the node being computed in view.
  useEffect(() => {
    if (current === null || !width || at === null) return;
    const { x, y } = corner(current);
    const view = box.current;
    const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    view.scrollTo({
      left: x + NODE.width / 2 - view.clientWidth / 2, top: y + NODE.height / 2 - view.clientHeight / 2,
      behavior: calm ? "auto" : "smooth",
    });
  }, [current, width, at]);

  const move = (to) => {
    setPlaying(false);
    setAt(Math.min(last, Math.max(0, to)));
  };
  return html`
    <div class="graph" ref=${box}>
      ${width > 0 && html`<svg width=${w} height=${h} role="img" aria-label=${`Computation graph with ${count} nodes. ${phase(step, count, backward)}`}>
        ${plan.edges.map((chain, i) => html`<path key=${i} class="edge" d=${line(chain)} data-on=${!finished && edges[i][1] === current} />`)}
        ${nodes.map((node) => {
          const { x, y } = corner(node.id);
          const value = step > rank.get(node.id);
          const gradient = backward && step > count + (count - 1 - rank.get(node.id));
          return html`<g key=${node.id} class="node" data-on=${!finished && node.id === current} transform=${`translate(${x} ${y})`}>
            <rect width=${NODE.width} height=${NODE.height} rx="10" />
            <text class="node-name" x="10" y="19">${[node.label, node.op].filter(Boolean).join("  ") || "input"}</text>
            <text class="node-value" x="10" y="37">${value ? format(node.data) : "·"}</text>
            <text class="node-grad" x="10" y="54">${gradient ? `grad ${format(node.grad)}` : value && backward ? "grad ·" : ""}</text>
          </g>`;
        })}
      </svg>`}
    </div>
    <div class="player">
      <button type="button" class="button icon-only quiet" aria-label="Step back" disabled=${!step} onClick=${() => move(step - 1)}><${Icon} name="left" /></button>
      <button type="button" class="button icon-only" aria-label=${playing ? "Pause" : "Play"} onClick=${() => {
        if (!playing && step >= last) setAt(0);
        setPlaying(!playing);
      }}><${Icon} name=${playing ? "pause" : "play"} /></button>
      <button type="button" class="button icon-only quiet" aria-label="Step forward" disabled=${step >= last} onClick=${() => move(step + 1)}><${Icon} name="right" /></button>
      <input type="range" min="0" max=${last} value=${step} aria-label="Step" aria-valuetext=${phase(step, count, backward)}
        onInput=${(e) => move(Number(e.currentTarget.value))} />
    </div>
    <p class="note">${phase(step, count, backward)}</p>`;
}
