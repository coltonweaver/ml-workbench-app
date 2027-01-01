// What Python has run this visit: each run's output, in order, newest first.
import { signal } from "../../vendor/ui.js";
import { Stopped } from "../python/client.js";

const KEPT = 30;
const MIME = /^application\/vnd\.workbench\.(\w+)\+json$/;

/**
 * One piece of output.
 * @typedef {{ kind: "text", name: "stdout" | "stderr", text: string }
 *   | { kind: "result", text: string, label: string | null }
 *   | { kind: "error", ename: string, evalue: string, traceback: string, where: { file: string, line: number } | null }
 *   | { kind: "instrument", id: string, type: string, data: import("../../vendor/ui.js").Signal<any> }} Part
 */

/** @type {import("../../vendor/ui.js").Signal<Run[]>} */
export const runs = signal([]);
const instruments = new Map(); // display id: the instrument, so a later run can update it
let count = 0;

export class Run {
  /** @type {Part[]} */
  parts = [];
  /** Goes up when `parts` changes, at most once a frame. */
  version = signal(0);
  /** @type {import("../../vendor/ui.js").Signal<"running" | "ok" | "error" | "stopped">} */
  status = signal("running");
  /** For a check: the tests' report, and whether it passed the lesson. */
  report = null;
  newlyPassed = false;
  ms = 0;
  #frame = 0;

  /** @param {"file" | "example" | "scratch" | "check" | "rerun"} kind */
  constructor(kind, title, details = {}) {
    this.id = `run-${(count += 1)}`;
    this.kind = kind;
    this.title = title;
    this.at = Date.now();
    this.began = performance.now();
    Object.assign(this, details);
  }

  receive(event) {
    const last = this.parts.at(-1);
    if (event.type === "stream") {
      if (last?.kind === "text" && last.name === event.name) last.text += event.text;
      else this.parts.push({ kind: "text", name: event.name, text: event.text });
    } else if (event.type === "result") {
      this.parts.push({ kind: "result", text: event.text, label: event.label });
    } else if (event.type === "error") {
      const { ename, evalue, traceback, where } = event;
      this.parts.push({ kind: "error", ename, evalue, traceback, where });
    } else if (event.type === "display") {
      this.#display(event);
    }
    this.#frame ||= requestAnimationFrame(() => {
      this.#frame = 0;
      this.version.value += 1;
    });
  }

  #display({ display_id: id, update, data }) {
    const [mime] = Object.keys(data).filter((key) => MIME.test(key));
    if (!mime) {
      if (data["text/plain"] && !update) this.parts.push({ kind: "result", text: data["text/plain"], label: null });
      return;
    }
    const known = instruments.get(id);
    if (known) {
      known.data.value = data[mime];
      return;
    }
    const part = { kind: "instrument", id, type: MIME.exec(mime)[1], data: signal(data[mime]) };
    instruments.set(id, part);
    this.parts.push(part);
  }

  get instruments() {
    return this.parts.filter((part) => part.kind === "instrument");
  }

  get error() {
    return this.parts.find((part) => part.kind === "error") ?? null;
  }

  finish(status) {
    this.ms = performance.now() - this.began;
    this.status.value = status;
    this.version.value += 1;
  }
}

/** Adds a run to the feed, or puts it in the place of an earlier one. */
export function show(run, instead = null) {
  const list = runs.peek();
  const place = instead ? list.indexOf(instead) : -1;
  const next = place < 0 ? [run, ...list] : list.with(place, run);
  for (const gone of [...next.slice(KEPT), ...(place < 0 ? [] : [instead])]) forget(gone);
  runs.value = next.slice(0, KEPT);
}

function forget(run) {
  for (const part of run.instruments) instruments.delete(part.id);
}

export function clear() {
  for (const run of runs.peek()) forget(run);
  runs.value = [];
}

/**
 * Sends a request to Python and collects what comes back in `run`.
 * @param {(result: any) => boolean} went whether the result is a good one
 */
export async function perform(run, python, type, payload, went = (result) => result !== "error") {
  try {
    const result = await python.request(type, payload, (event) => run.receive(event));
    run.finish(went(result) ? "ok" : "error");
    return result;
  } catch (error) {
    if (!(error instanceof Stopped)) {
      run.receive({ type: "error", ename: "The Python session failed", evalue: error.message, traceback: error.message, where: null });
    }
    run.finish(error instanceof Stopped ? "stopped" : "error");
    return null;
  }
}
