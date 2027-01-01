// The sheet behind the "more" button: this lesson's files, files of the
// learner's own, the record from the Mac, and a copy of everything.
import { html, signal, useEffect, useRef, useSignal } from "../../vendor/ui.js";
import * as files from "../state/files.js";
import { forgetKeyboard, moved } from "../state/layout.js";
import { sync } from "../state/storage.js";
import * as bench from "../state/workbench.js";
import { zip } from "../zip.js";
import { Icon } from "./icons.js";

const open = signal(false);
const downloads = signal(null);
window.claude?.use("downloads").then((found) => (downloads.value = found));

const SAVED = {
  connecting: "Looking for your saved work.",
  saving: "Saving.",
  saved: "Saved with this artifact. Only you can see it.",
  device: "Saved on this device only.",
};

const size = (content) => {
  const bytes = typeof content === "string" ? new Blob([content]).size : content.length;
  return bytes < 1000 ? `${bytes} bytes` : bytes < 1e6 ? `${Math.round(bytes / 1000)} KB` : `${(bytes / 1e6).toFixed(1)} MB`;
};

/** "Dec 30, 1:46 PM", all on one line. */
const when = (at) => new Date(at).toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }).replaceAll(" ", "\u00a0");

/** Puts files from the phone where the lessons look for them. */
async function add(list) {
  const said = [];
  for (const file of list) {
    if (file.size > 20e6) {
      said.push(`${file.name} is over 20 MB, too big to keep here.`);
      continue;
    }
    const known = files.paths().find((path) => path.split("/").at(-1) === file.name);
    if (file.name === "progress.json") {
      let data = null;
      try {
        data = JSON.parse(await file.text());
      } catch { /* said below */ }
      said.push(bench.importProgress(data) ? "Your record from the Mac is in." : "That progress.json isn't a record this course can read.");
    } else if (known) {
      files.write(known, await file.text());
      said.push(`${known} now holds your copy.`);
    } else if (/\.(txt|md|csv|json|py)$/i.test(file.name)) {
      await bench.addOwnFile(file.name, await file.text());
      said.push(`Added ${file.name}.`);
    } else said.push(`${file.name} isn't a kind of file the lessons use.`);
  }
  return said.join(" ");
}

export const More = () => html`<button type="button" class="button icon-only quiet" aria-label="Files" onClick=${() => (open.value = true)}><${Icon} name="more" /></button>`;

export const Menu = () => open.value && html`<${Sheet} />`;

/** One of the lesson's files, and the ways back: to how it began, or to a version put aside. */
function LessonFile({ path, say }) {
  const sure = useSignal(false);
  const restart = () => {
    files.restart(path);
    sure.value = false;
    say(`${path} is back to its start.`);
  };
  const swap = (version) => {
    files.swap(path, version);
    say("Swapped. The one that was here is kept in its place.");
  };
  const versions = files.kept.value[path] ?? [];
  return html`<h3><code>${path}</code></h3>
    ${sure.value
      ? html`<p>This puts back the file the lesson starts with. Your version is kept here, to swap back in.</p>
        <div class="row"><button type="button" class="button accent small" onClick=${restart}>Start it over</button>
          <button type="button" class="button small quiet" onClick=${() => (sure.value = false)}>Cancel</button></div>`
      : html`<div class="row"><button type="button" class="button small" disabled=${!files.edited(path)} onClick=${() => (sure.value = true)}>
          <${Icon} name="again" size=${18} />Start this file over</button></div>`}
    ${versions.length > 0 && html`<ul class="own">${versions.map((version) => html`<li>
      <${Icon} name="file" size=${18} /><span>Your version from ${when(version.at)}</span>
      <button type="button" class="button small" onClick=${() => swap(version)}>Swap</button>
      <button type="button" class="button icon-only quiet" aria-label=${`Delete your version from ${when(version.at)}`} onClick=${() => files.forget(path, version)}><${Icon} name="trash" size=${18} /></button></li>`)}</ul>`}`;
}

function Sheet() {
  const sheet = useRef();
  const picker = useRef();
  const said = useSignal(null);
  const lesson = bench.lesson.value;
  const close = () => (open.value = false);
  useEffect(() => {
    const before = document.activeElement;
    sheet.current.focus();
    const key = (event) => event.key === "Escape" && close();
    window.addEventListener("keydown", key);
    return () => {
      window.removeEventListener("keydown", key);
      before?.focus?.({ preventScroll: true });
    };
  }, []);

  const save = async () => {
    try {
      const data = zip({ ...files.own.peek(), ...files.changed(), "progress.json": `${JSON.stringify(bench.exportProgress(), null, 2)}\n` });
      await downloads.peek().save({ filename: "ml-workbench.zip", data });
      said.value = "Saved a copy.";
    } catch (error) {
      if (error?.code !== "declined") said.value = "That didn't work here. Try again in a moment.";
    }
  };
  const mine = Object.entries(files.own.value);
  return html`<div class="veil" onClick=${(e) => e.target === e.currentTarget && close()}>
    <section class="sheet" role="dialog" aria-modal="true" aria-label="Files" tabindex="-1" ref=${sheet}>
      <header><h2>Files</h2><button type="button" class="button icon-only quiet" aria-label="Close" onClick=${close}><${Icon} name="cross" /></button></header>
      <p class="note">${SAVED[sync.value]}</p>

      ${lesson && [lesson.file, ...lesson.also.map((f) => f.path)].map((path) =>
        html`<${LessonFile} key=${path} path=${path} say=${(text) => (said.value = text)} />`)}

      <h3>Bring files in</h3>
      <p class="note">A text to train on, your .py files, or the Mac app's progress.json from ~/ml-workbench.</p>
      <input type="file" multiple hidden ref=${picker} onChange=${async ({ currentTarget: input }) => {
        said.value = await add([...input.files]);
        input.value = ""; // the same file can be picked again
      }} />
      <div class="row"><button type="button" class="button small" onClick=${() => picker.current.click()}><${Icon} name="add" size=${18} />Add files</button>
        ${downloads.value && html`<button type="button" class="button small" onClick=${save}><${Icon} name="save" size=${18} />Save a copy of everything</button>`}</div>
      ${said.value && html`<p class="note" role="status">${said.value}</p>`}

      <div class="row share"><claude-share hidden><button type="button" class="button small">Share this page</button></claude-share>
        <claude-comment hidden><button type="button" class="button small">Comments</button></claude-comment></div>

      ${moved.value && html`<h3>The row of keys</h3>
        <p class="note">You moved the one above the keyboard. If it's out of reach now, put it back.</p>
        <div class="row"><button type="button" class="button small" onClick=${forgetKeyboard}>Put it back</button></div>`}

      ${mine.length > 0 && html`<h3>Kept on this device</h3><ul class="own">${mine.map(([path, content]) => html`<li>
        <${Icon} name="file" size=${18} /><span>${path}</span><small>${size(content)}</small>
        <button type="button" class="button icon-only quiet" aria-label=${`Delete ${path}`} onClick=${() => bench.addOwnFile(path, null)}><${Icon} name="trash" size=${18} /></button></li>`)}</ul>`}
    </section>
  </div>`;
}
