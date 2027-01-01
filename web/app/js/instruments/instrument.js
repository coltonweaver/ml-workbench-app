// A picture of what the learner's code computed, sent by `workbench.show_*`.
import { html, useState } from "../../vendor/ui.js";
import { available } from "../state/tutor.js";
import * as bench from "../state/workbench.js";
import { Icon } from "../views/icons.js";
import { Attention } from "./attention.js";
import { Attribution } from "./attribution.js";
import { Embedding } from "./embedding.js";
import { Features } from "./features.js";
import { Graph } from "./graph.js";
import { Images } from "./images.js";
import { Landscape } from "./landscape.js";
import { Matrix } from "./matrix.js";
import { Plot } from "./plot.js";
import { Timeline } from "./timeline.js";
import { Training } from "./training.js";

const KINDS = {
  attention: { view: Attention, title: "Attention" },
  attribution: { view: Attribution, title: "Attribution" },
  embedding: { view: Embedding, title: "Embeddings" },
  features: { view: Features, title: "Features" },
  graph: { view: Graph, title: "Computation graph" },
  images: { view: Images, title: "Images" },
  landscape: { view: Landscape, title: "Landscape" },
  matrix: { view: Matrix, title: "Matrix" },
  plot: { view: Plot, title: "Plot" },
  timeline: { view: Timeline, title: "Timeline" },
  training: { view: Training, title: "Training run" },
};

/** @param {{ part: { type: string, data: import("../../vendor/ui.js").Signal<any> } }} props */
export function Instrument({ part }) {
  const data = part.data.value;
  const kind = KINDS[part.type];
  if (!kind) return html`<p class="note">This view can't draw a ${part.type}.</p>`;
  return html`<figure class="instrument" data-type=${part.type}>
    <figcaption><span class="instrument-title">${data.title || kind.title}</span>
      ${available.value && data.explain?.length > 0 && html`<${Explain} tensors=${data.explain} />`}</figcaption>
    <${kind.view} data=${data} />
  </figure>`;
}

function Explain({ tensors }) {
  const [open, setOpen] = useState(false);
  const ask = (tensor) => {
    setOpen(false);
    bench.askAbout(`Explain the ${tensor.name}.`, tensor);
  };
  if (tensors.length === 1) return html`<button type="button" class="button small quiet" onClick=${() => ask(tensors[0])}>Explain</button>`;
  return html`<span class="explain"><button type="button" class="button small quiet" aria-expanded=${open} onClick=${() => setOpen(!open)}>
      Explain<${Icon} name="down" size=${16} /></button>
    ${open && html`<span class="explain-menu">${tensors.map((tensor) => html`<button type="button" class="button small" onClick=${() => ask(tensor)}>${tensor.name}</button>`)}</span>`}</span>`;
}
