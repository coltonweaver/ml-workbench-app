// The front of the book: where to go on, what's due, and the contents.
import { html, useSignal } from "../../vendor/ui.js";
import { Blocks, parse } from "../markdown.js";
import * as progress from "../state/progress.js";
import { conceptName, verdict } from "../state/review.js";
import * as bench from "../state/workbench.js";
import { Calibration, RunningScore } from "./charts.js";
import { Code } from "./example.js";
import { Icon, Mark } from "./icons.js";
import { AnswerField, Prompt, Verdict } from "./problem.js";
import { menu } from "./files.js";

const greeting = (hour) => (hour < 5 ? "Up late" : hour < 12 ? "Good morning" : hour < 18 ? "Good afternoon" : "Good evening");

export function HomePage() {
  const { lessons } = bench.course;
  const passed = lessons.filter((l) => progress.status(bench.learner.value, l.id) === "passed").length;
  return html`<div class="home">
    <div class="front">
      <header class="greeting">
        <div class="brand"><${Mark} size=${30} /><span class="spring" />
          <button type="button" class="button icon-only quiet" aria-label="Files and settings" onClick=${() => (menu.value = true)}><${Icon} name="more" /></button></div>
        <h1>${greeting(new Date().getHours())}</h1>
        ${passed ? html`<p>${passed} of ${lessons.length} lessons passed</p>
          <div class="meter" role="img" aria-label=${`${passed} of ${lessons.length}`}><span style=${`width:${(100 * passed) / lessons.length}%`} /></div>`
          : html`<p>From a single derivative to training at scale, one lesson at a time.</p>`}
      </header>
      <${Continue} />
      <${Warmups} started=${passed > 0 || Object.keys(bench.learner.value.lessons).length > 0} />
      <${Score} />
    </div>
    <nav class="contents" aria-label="Lessons">
      ${bench.course.modules.map((module) => html`<${Module} key=${module.id} module=${module} />`)}
    </nav>
  </div>`;
}

function Continue() {
  const next = bench.next.value;
  if (!next) return html`<p class="note">That's every lesson. The warm-ups will keep coming.</p>`;
  const fresh = progress.status(bench.learner.value, next.id) === "new";
  const due = fresh && bench.warmups.value.length > 0;
  return html`<button type="button" class="continue" disabled=${due} onClick=${() => bench.openLesson(next.id)}>
    <span><small>${due ? "Do today's warm-ups first" : fresh ? "Start" : "Continue"}</small>
      <strong>${next.id} ${next.title}</strong></span>
    <${Icon} name="right" />
  </button>`;
}

// Warm-ups

function Warmups({ started }) {
  const cards = bench.warmups.value;
  const result = bench.warmupResult.value;
  if (!started && !cards.length) return null;
  return html`<section class="warmups"><h2>Warm-ups</h2>
    <p class="note">${cards.length ? "Concepts you've missed more than once. One short problem each."
      : result ? "That's all for today."
        : "Nothing to review. A concept you miss in two separate checks comes back here as a short problem next session."}</p>
    ${result && html`<${Result} result=${result} />`}
    ${cards.map((card) => html`<${Warmup} key=${card.id} card=${card} />`)}
  </section>`;
}

function Warmup({ card }) {
  const value = useSignal("");
  const problem = useSignal(null);
  const submit = (event) => {
    event?.preventDefault();
    const wrong = progress.invalid(card.problem, value.peek());
    problem.value = wrong;
    if (!wrong) bench.answerWarmup(card.id, value.peek());
  };
  return html`<form class="card" onSubmit=${submit} novalidate>
    <header class="card-head"><strong>${conceptName(card.concept)}</strong>
      <small>Missed in ${card.mistakes} checks · ${card.lesson.id} ${card.lesson.title}</small></header>
    ${card.context && html`<details><summary>The setup from lesson ${card.lesson.id}</summary>
      <${Blocks} blocks=${parse(card.context)} code=${(block) => html`<${Code} text=${block.text} />`} /></details>`}
    <${Prompt} problem=${card.problem} />
    <${AnswerField} problem=${card.problem} value=${value.value} onSubmit=${submit} onChange=${(v) => {
      value.value = v;
      problem.value = null;
    }} />
    <div class="row"><button class="button accent">Answer</button></div>
    ${problem.value && html`<p class="note" role="alert" data-tone="warn">${problem.value}</p>`}
    ${card.message && html`<p class="note">Last time: <code>${card.message.split("\n")[0]}</code></p>`}
  </form>`;
}

function Result({ result }) {
  const { correct, yours, answer, explain, lesson, concept } = result;
  return html`<div class="card" role="status">
    <header class="card-head"><strong>${conceptName(concept)}</strong></header>
    <${Verdict} correct=${correct} right="Right" wrong="Not quite" />
    <p>You said <strong>${yours}</strong>${correct ? "." : html`; the answer is <strong>${answer}</strong>.`}</p>
    ${explain && html`<${Blocks} blocks=${parse(explain)} code=${(block) => html`<${Code} text=${block.text} />`} />`}
    <p class="note">${correct ? "Cleared until you miss it again." : "It stays in your queue, with a different problem next time."}</p>
    ${!correct && html`<div class="row"><button type="button" class="button small" onClick=${() => bench.openLesson(lesson.id)}>Revisit ${lesson.id} ${lesson.title}</button></div>`}
  </div>`;
}

// The score

function Score() {
  const score = bench.score.value;
  if (!score.count) return null;
  return html`<section class="score"><h2>Prediction score</h2>
    <p class="note">${verdict(score)}</p>
    <dl class="stats">
      <div><dt>Right</dt><dd>${Math.round(score.hitRate * 100)}%</dd><small>${score.correct} of ${score.count}</small></div>
      ${score.brier !== null && html`<div><dt>Brier score</dt><dd>${score.brier.toFixed(2)}</dd><small>0 is perfect, 0.25 is always saying 50%</small></div>`}
    </dl>
    ${score.rated >= 5 && html`<${Calibration} buckets=${score.buckets} />`}
    ${score.count >= 5 && html`<${RunningScore} history=${score.history} />`}
  </section>`;
}

// The contents

function Module({ module }) {
  const status = (lesson) => progress.status(bench.learner.value, lesson.id);
  const here = bench.next.value?.module === module.id;
  const toggled = useSignal(null);
  const open = toggled.value ?? here;
  return html`<section class="module" data-open=${open}>
    <button type="button" class="module-title" aria-expanded=${open} onClick=${() => (toggled.value = !open)}>
      <span class="module-number">${module.number}</span>
      <span class="module-name">${module.title}
        <span class="dots" role="img" aria-label=${`${module.lessons.filter((l) => status(l) === "passed").length} of ${module.lessons.length} passed`}>
          ${module.lessons.map((lesson) => html`<i data-status=${status(lesson)} />`)}</span></span>
      <${Icon} name=${open ? "up" : "down"} size=${18} />
    </button>
    ${open && html`<p class="module-summary">${module.summary}</p>
      <ol class="lessons">${module.lessons.map((lesson) => html`<li><button type="button" onClick=${() => bench.openLesson(lesson.id)}
          data-status=${status(lesson)} aria-current=${bench.lessonId.value === lesson.id}>
        <span class="lesson-id">${lesson.id}</span><span>${lesson.title}</span>
        ${status(lesson) === "passed" ? html`<${Icon} name="check" size=${18} /><span class="sr">passed</span>`
          : status(lesson) === "in_progress" ? html`<span class="started">Started</span>` : null}
      </button></li>`)}</ol>`}
  </section>`;
}
