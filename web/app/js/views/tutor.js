// A conversation with the tutor.
import { html, useEffect, useRef } from "../../vendor/ui.js";
import { Blocks, parse } from "../markdown.js";
import { remembered } from "../state/device.js";
import * as tutor from "../state/tutor.js";
import * as bench from "../state/workbench.js";
import { Code } from "./example.js";
import { Icon } from "./icons.js";

const Answer = ({ text }) => html`<${Blocks} blocks=${parse(text)} code=${(block) => (/^py/.test(block.language)
  ? html`<${Code} text=${block.text} />` : html`<pre class="code"><code>${block.text}</code></pre>`)} />`;

const draft = remembered("question", ""); // not sent yet

export function TutorPage() {
  const list = useRef();
  const turns = tutor.turns.value;
  const answer = tutor.answer.value;
  const busy = answer !== null;
  const lesson = bench.lesson.value;

  // Follow the answer, unless the reader has scrolled up.
  const follow = useRef(true);
  useEffect(() => {
    if (follow.current) list.current.scrollTop = list.current.scrollHeight;
  }, [turns, answer]);

  const send = (text) => {
    if (busy || !text.trim()) return;
    follow.current = true;
    draft.value = "";
    tutor.ask(text);
  };

  if (tutor.available.value === false) {
    return html`<div class="tutor-page"><div class="talk"><header class="page-head"><h1>Tutor</h1></header>
      <p class="empty">The tutor asks Claude, which this view can't do. Open the page in Claude, signed in, to talk to it.</p></div></div>`;
  }
  const suggestions = [
    "Give me a hint, not the answer",
    ...(bench.lastProblem.value ? ["Why is this failing?"] : []),
    lesson ? "Explain the problem in this lesson" : "Where should I start?",
  ];
  return html`<div class="tutor-page">
    <div class="talk" ref=${list} onScroll=${(e) => {
      const { scrollTop, scrollHeight, clientHeight } = e.currentTarget;
      follow.current = scrollHeight - scrollTop - clientHeight < 60;
    }}>
      <header class="page-head"><h1>Tutor</h1>
        ${turns.length > 0 && html`<button type="button" class="button small quiet" onClick=${tutor.startOver}>New conversation</button>`}</header>
      ${!turns.length && html`<p class="empty">Coaches, doesn't hand out answers. It sees your file, your prediction and the last thing that failed.</p>`}
      ${turns.map((turn, i) => html`<div class="turn-${turn.role}" key=${i}>${turn.role === "user" ? turn.text : html`<${Answer} text=${turn.text} />`}</div>`)}
      ${busy && html`<div class="turn-assistant" aria-live="polite">${answer ? html`<${Answer} text=${answer} />` : html`<p class="note"><span class="spinner" />Thinking</p>`}</div>`}
      ${tutor.trouble.value && html`<p class="note" role="alert" data-tone="warn">${tutor.trouble.value}</p>`}
      ${!busy && html`<div class="ideas">${suggestions.map((text) => html`<button type="button" class="button small" onClick=${() => send(text)}>${text}</button>`)}</div>`}
    </div>
    <form class="composer" onSubmit=${(e) => {
      e.preventDefault();
      send(draft.value);
    }}>
      <textarea class="field" rows="1" placeholder="Ask about your code" aria-label="Your question" value=${draft.value}
        onInput=${(e) => (draft.value = e.currentTarget.value)}
        onKeyDown=${(e) => {
          if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
            e.preventDefault();
            send(draft.value);
          }
        }} />
      ${busy ? html`<button type="button" class="button icon-only" aria-label="Stop" onClick=${tutor.stop}><${Icon} name="stop" /></button>`
        : html`<button class="button accent icon-only" aria-label="Send" disabled=${!draft.value.trim() || !tutor.available.value}><${Icon} name="up" /></button>`}
    </form>
  </div>`;
}
