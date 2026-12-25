// A lesson: the problem, a prediction, the build, the check, and only then
// the name of what was built.
import { html, useEffect, useMemo, useRef } from "../../vendor/ui.js";
import { Blocks, parse } from "../markdown.js";
import { neighbor } from "../state/course.js";
import { remembered } from "../state/device.js";
import { go, pose, single, visible } from "../state/layout.js";
import * as progress from "../state/progress.js";
import { CONFIDENCE, conceptName } from "../state/review.js";
import * as bench from "../state/workbench.js";
import { Code, Example } from "./example.js";
import { More } from "./files.js";
import { Icon } from "./icons.js";
import { AnswerField, Confidence, Prompt, Verdict } from "./problem.js";
import { Report, Status, tally } from "./run.js";

const STAGES = [["read", "Read"], ["predict", "Predict"], ["build", "Build"], ["check", "Check"], ["reflect", "Reflect"]];
const places = remembered("places", {}); // where the reader was in each lesson
const drafts = remembered("drafts", {}); // answers not locked in yet

export function LessonPage() {
  const lesson = bench.lesson.value;
  return lesson && html`<${Lesson} key=${lesson.id} lesson=${lesson} />`;
}

/** The Markdown of a section, with its Python as examples that run. */
function Section({ source, examples }) {
  const blocks = useMemo(() => parse(source), [source]);
  return html`<${Blocks} blocks=${blocks} code=${(block) => {
    const at = examples.indexOf(block.text);
    return at < 0 ? html`<${Code} text=${block.text} />`
      : html`<${Example} source=${block.text} before=${examples.slice(0, at)} />`;
  }} />`;
}

const python = (source) => parse(source ?? "").flatMap(function find(block) {
  if (block.kind === "code" && block.language === "python") return [block.text];
  return block.items?.flat().flatMap(find) ?? [];
});

function Lesson({ lesson }) {
  const page = useRef();
  const passed = bench.passed.value;
  const locked = bench.locked.value;
  const examples = useMemo(() => ["hook", "build", "explain", "stretch"].flatMap((s) => python(lesson[s])), [lesson]);

  // Back to where the reader was; a new lesson starts at the top.
  const shown = visible.value.has("lesson");
  const placed = useRef(false);
  useEffect(() => {
    if (!shown) return undefined;
    const scroller = page.current.parentElement;
    if (!placed.current || !scroller.scrollTop) scroller.scrollTop = places.peek()[lesson.id] ?? 0;
    placed.current = true;
    let timer = 0;
    const note = () => {
      clearTimeout(timer);
      timer = setTimeout(() => {
        if (scroller.clientHeight) places.value = { ...places.peek(), [lesson.id]: Math.round(scroller.scrollTop) };
      }, 400);
    };
    scroller.addEventListener("scroll", note, { passive: true });
    return () => {
      clearTimeout(timer);
      scroller.removeEventListener("scroll", note);
    };
  }, [shown, lesson]);

  const target = bench.scrollTo.value;
  useEffect(() => {
    if (!target || !shown) return;
    bench.scrollTo.value = null;
    show(page.current, target);
  }, [target, shown]);

  return html`<article class="lesson" ref=${page}>
    <header>
      <p class="kicker">Lesson ${lesson.id}</p>
      <h1>${lesson.title}</h1>
      ${pose.value === "rail" && html`<${More} />`}
    </header>
    <${Track} page=${page} />
    <section data-stage="read"><${Section} source=${lesson.hook} examples=${examples} /></section>
    <section data-stage="predict"><h2>Predict</h2><${Prediction} lesson=${lesson} /></section>
    <section data-stage="build" class=${locked ? "waiting" : ""}>
      <h2>Build</h2>
      <${Section} source=${lesson.build} examples=${examples} />
      ${single.value && html`<button type="button" class="button wide" onClick=${() => go("code")}>
        <${Icon} name="code" />Open ${lesson.file.split("/").at(-1)}</button>`}
    </section>
    <section data-stage="check"><h2>Check</h2><${Check} lesson=${lesson} /></section>
    <section data-stage="reflect">
      <h2>Reflect</h2>
      ${passed ? html`<${Reflection} lesson=${lesson} examples=${examples} />`
        : html`<p class="note">What you built has a name. It's here once your code passes.</p>`}
    </section>
    <${Neighbors} lesson=${lesson} />
  </article>`;
}

function show(page, stage) {
  const section = page.querySelector(`section[data-stage="${stage}"]`);
  const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  section?.scrollIntoView({ block: "start", behavior: calm ? "auto" : "smooth" });
}

/** The five steps of a lesson: how far the learner is, and a way to each. */
function Track({ page }) {
  const track = useRef();
  const passed = bench.passed.value;
  const done = { read: true, predict: !bench.locked.value, build: passed, check: passed, reflect: passed };
  useEffect(() => {
    const scroller = page.current.parentElement;
    const mark = () => {
      if (!page.current || !scroller.clientHeight) return; // on another page
      const line = scroller.getBoundingClientRect().top + 120;
      let now = "read";
      for (const section of page.current.querySelectorAll("section[data-stage]")) {
        if (section.getBoundingClientRect().top <= line) now = section.dataset.stage;
      }
      if (scroller.scrollTop + scroller.clientHeight >= scroller.scrollHeight - 8 && scroller.scrollTop) now = "reflect";
      for (const step of track.current.children) step.toggleAttribute("data-now", step.dataset.stage === now);
    };
    scroller.addEventListener("scroll", mark, { passive: true });
    // Also at the start, back from another page, and when the phone is opened.
    const observer = new ResizeObserver(() => requestAnimationFrame(mark));
    observer.observe(page.current);
    return () => {
      observer.disconnect();
      scroller.removeEventListener("scroll", mark);
    };
  }, []);
  return html`<nav class="track" aria-label="Steps of this lesson" ref=${track}>
    ${STAGES.map(([stage, label]) => html`<button type="button" data-stage=${stage} data-done=${done[stage]}
      onClick=${() => show(page.current, stage)}>${label}</button>`)}
  </nav>`;
}

function Prediction({ lesson }) {
  const { prediction } = bench.entry.value;
  const draft = drafts.value[lesson.id] ?? { value: "", confidence: null };
  const change = (changes) => (drafts.value = { ...drafts.peek(), [lesson.id]: { ...draft, problem: null, ...changes } });
  const problem = lesson.predict;
  if (prediction) {
    const sure = CONFIDENCE.find((c) => c.level === prediction.confidence);
    return html`<div class="card">
      <${Prompt} problem=${problem} />
      <p class="locked-in"><${Icon} name="lock" size=${18} /><span>You said <strong>${progress.display(problem, prediction.value)}</strong>${
        prediction.confidence ? `, ${sure?.label.toLowerCase() ?? "with a chance of"} (${Math.round(prediction.confidence * 100)}%)` : ""}</span></p>
    </div>`;
  }
  if (bench.passed.value) return html`<div class="card"><${Prompt} problem=${problem} /><p class="note">You passed this lesson without a prediction.</p></div>`;
  const submit = (event) => {
    event?.preventDefault();
    const wrong = progress.invalid(problem, draft.value);
    if (wrong) return change({ problem: wrong });
    bench.predict(draft.value, draft.confidence);
    const { [lesson.id]: _, ...rest } = drafts.peek();
    drafts.value = rest;
    return undefined;
  };
  return html`<form class="card" onSubmit=${submit} novalidate>
    <${Prompt} problem=${problem} />
    <${AnswerField} problem=${problem} value=${draft.value} onChange=${(value) => change({ value })} />
    ${problem.kind !== "text" && html`<${Confidence} value=${draft.confidence} onChange=${(confidence) => change({ confidence })} />`}
    <button class="button accent wide">Lock in prediction</button>
    <p class="note" role=${draft.problem ? "alert" : undefined} data-tone=${draft.problem ? "warn" : ""}>
      ${draft.problem ?? "Running code unlocks once you've said what you expect."}</p>
  </form>`;
}

function Check({ lesson }) {
  const { attempts } = bench.entry.value;
  const locked = bench.locked.value;
  const report = bench.report.value;
  const busy = bench.python.busy.value;
  const run = bench.latest.value;
  const checking = busy === "check" && run?.kind === "check";
  return html`<div class="card">
    <p>The hidden tests run your <code>${lesson.file}</code>.${attempts > 0 && ` ${attempts} ${attempts === 1 ? "attempt" : "attempts"} so far.`}</p>
    <button type="button" class=${`button wide ${bench.passed.value ? "" : "accent"}`} disabled=${locked || Boolean(busy)} onClick=${bench.check}>
      <${Icon} name=${locked ? "lock" : "check"} />${attempts ? "Check again" : "Check"}</button>
    ${checking ? html`<${Status} run=${run} />` : report && html`<p class="verdict" data-correct=${report.outcome === "passed"}>
      <${Icon} name=${report.outcome === "passed" ? "check" : "cross"} size=${18} />${tally(report)}</p>
      ${report.outcome !== "passed" && html`<${Report} report=${report} brief />
        <button type="button" class="button small quiet" onClick=${() => bench.askAbout("Why is my check failing?")}>Ask the tutor</button>`}`}
  </div>`;
}

function Reflection({ lesson, examples }) {
  const feedback = progress.feedback(bench.learner.value, lesson);
  return html`
    ${feedback && html`<div class="card">
      ${feedback.correct === null ? html`<p>Compare your prediction with what you found.</p>`
        : html`<${Verdict} correct=${feedback.correct} right="Your prediction was right" wrong="Your prediction was off" />`}
      <p>You said <strong>${feedback.yours}</strong>.${feedback.answer !== null && !feedback.correct && html` The answer: <strong>${feedback.answer}</strong>.`}</p>
    </div>`}
    <p class="concepts"><span>What you built:</span>${lesson.concepts.map((concept) => html`<span class="concept">${conceptName(concept)}</span>`)}</p>
    <${Section} source=${lesson.explain} examples=${examples} />
    ${lesson.stretch && html`<h3>Stretch</h3><${Section} source=${lesson.stretch} examples=${examples} />`}`;
}

function Neighbors({ lesson }) {
  const [before, after] = [neighbor(bench.course, lesson, -1), neighbor(bench.course, lesson, 1)];
  const due = bench.warmups.value.length > 0 && after && progress.status(bench.learner.value, after.id) === "new";
  return html`<nav class="neighbors" aria-label="Other lessons">
    ${after && html`<button type="button" class=${`button wide ${bench.passed.value ? "accent" : ""}`}
      onClick=${() => (due ? go("home") : bench.openLesson(after.id))}>
      ${due ? "Next: today's warm-ups" : html`Next: ${after.id} ${after.title}`}<${Icon} name="right" size=${18} /></button>`}
    ${before && html`<button type="button" class="button wide quiet" onClick=${() => bench.openLesson(before.id)}>
      <${Icon} name="left" size=${18} />${before.id} ${before.title}</button>`}
  </nav>`;
}
