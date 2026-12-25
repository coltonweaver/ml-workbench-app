// What a model's features respond to: the text where each fires hardest, and
// the tokens it makes more or less likely.
import { html, useMemo, useState } from "../../vendor/ui.js";
import { Icon } from "../views/icons.js";
import { css, format, mix, rgb, theme, visibleToken } from "./kit.js";

const SHOWN = 6; // examples, until asked for more

const name = (feature) => (feature.label ? `${feature.id} · ${feature.label}` : `Feature ${feature.id}`);
const share = (density) => (density === null ? "" : `, fires on ${density < 0.001 ? "under 0.1" : Number((100 * density).toPrecision(2))}% of tokens`);

export function Features({ data }) {
  const { features } = data;
  const [at, setAt] = useState(0);
  const [picking, setPicking] = useState(false);
  const [words, setWords] = useState("");
  const [all, setAll] = useState(false);
  const found = useMemo(() => {
    const wanted = words.trim().toLowerCase();
    return features.map((_, i) => i).filter((i) => {
      const f = features[i];
      return !wanted || String(f.id) === wanted || f.label?.toLowerCase().includes(wanted)
        || f.examples.some((e) => e.tokens.join("").toLowerCase().includes(wanted));
    });
  }, [features, words]);
  if (!features.length) return html`<p class="note">No features to show.</p>`;
  const index = Math.min(at, features.length - 1);
  const feature = features[index];
  const open = (i) => {
    setAt((i + features.length) % features.length);
    setPicking(false);
    setAll(false);
  };
  theme.value; // eslint-disable-line no-unused-expressions
  const stops = [rgb("--zero"), rgb("--s1")];
  const examples = all ? feature.examples : feature.examples.slice(0, SHOWN);
  return html`
    <div class="feature-bar">
      <button type="button" class="button icon-only quiet" aria-label="Previous feature" onClick=${() => open(index - 1)}><${Icon} name="left" /></button>
      <button type="button" class="feature-name" aria-expanded=${picking} onClick=${() => setPicking(!picking)}>
        <strong>${name(feature)}</strong><small>${index + 1} of ${features.length}</small></button>
      <button type="button" class="button icon-only quiet" aria-label="Next feature" onClick=${() => open(index + 1)}><${Icon} name="right" /></button>
    </div>
    ${picking && html`<div class="feature-list">
      <input class="field" type="search" placeholder="Number, name or text it fires on" aria-label="Find a feature" value=${words} onInput=${(e) => setWords(e.currentTarget.value)} />
      <ul>${found.slice(0, 200).map((i) => html`<li><button type="button" aria-current=${i === index} onClick=${() => open(i)}>
        <span>${name(features[i])}</span><small>max ${format(features[i].max_act)}</small></button></li>`)}</ul>
      ${!found.length && html`<p class="note">No feature matches.</p>`}</div>`}
    <p class="note">Strongest activation ${format(feature.max_act)}${share(feature.density)}.</p>
    <div class="contexts">${examples.map((example) => html`<p class="tokens">${example.tokens.map((token, i) => {
      const act = example.acts[i] ?? 0;
      const color = mix(stops, feature.max_act ? act / feature.max_act : 0);
      const ink = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2] > 140 ? "#141413" : "#fff";
      return html`<span class="token" title=${format(act)} data-peak=${i === example.highlight} style=${act > 0 ? `background:${css(color)};color:${ink}` : ""}>${token.replaceAll("\n", "⏎").replaceAll(" ", "\u00a0")}</span>`;
    })}<small>${format(example.acts[example.highlight] ?? 0)}</small></p>`)}</div>
    ${feature.examples.length > SHOWN && !all && html`<button type="button" class="link" onClick=${() => setAll(true)}>All ${feature.examples.length} examples</button>`}
    ${(feature.up.length > 0 || feature.down.length > 0) && html`<dl class="effects">
      <div><dt>Makes more likely</dt><dd>${feature.up.map((t) => html`<span class="token">${visibleToken(t.token)} <small>${format(t.value)}</small></span>`)}</dd></div>
      <div><dt>Makes less likely</dt><dd>${feature.down.map((t) => html`<span class="token">${visibleToken(t.token)} <small>${format(t.value)}</small></span>`)}</dd></div></dl>`}`;
}
