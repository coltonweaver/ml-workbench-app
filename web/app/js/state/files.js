// The learner's code: one file per lesson or group of lessons, as on the Mac.
// A file that hasn't been touched isn't stored; it reads as the lesson's stub.
import { signal } from "../../vendor/ui.js";
import { deviceFiles, remembered } from "./device.js";
import { document } from "./storage.js";

/** @typedef {{ text: string, at: number }} File  `at` is the time of the last edit, in ms */

// The version of each file that this device and the database last agreed on.
// An older copy that differs from it was edited somewhere we hadn't seen.
const agreed = remembered("agreed", {});
/**
 * Versions put aside, to go back to. `lost` marks one that gave way to a newer
 * edit on another device; the others the learner put aside themselves.
 */
export const kept = remembered("kept", {});

function mergeFiles(mine, theirs) {
  const files = {};
  const lost = {};
  const seen = {};
  for (const path of [...new Set([...Object.keys(mine.files), ...Object.keys(theirs.files)])].sort()) {
    const [a, b] = [mine.files[path], theirs.files[path]];
    files[path] = !a || !b ? a ?? b : a.at === b.at ? (a.text >= b.text ? a : b) : a.at > b.at ? a : b;
    if (b) seen[path] = b.at;
    const loser = files[path] === a ? b : a;
    if (a && b && a.text !== b.text && loser.at !== agreed.peek()[path]) lost[path] = { ...loser, lost: true };
  }
  agreed.value = { ...agreed.peek(), ...seen };
  if (Object.keys(lost).length) kept.value = { ...kept.peek(), ...lost };
  return { files };
}

const kind = {
  empty: { files: {} },
  read(data) {
    if (typeof data?.files !== "object" || data.files === null) return null;
    return { files: Object.fromEntries(Object.entries(data.files)
      .filter(([, f]) => typeof f?.text === "string")
      .map(([path, f]) => [path, { text: f.text, at: Number(f.at) || 0 }])) };
  },
  merge: mergeFiles,
  before: () => save(), // what's being typed counts too
};

const modules = new Map(); // module id: its document
const stubs = new Map(); // path: the text a file starts with

export function setUp(course) {
  for (const module of course.modules) modules.set(module.id, document(`files-${module.id}`, kind));
  for (const lesson of course.lessons) {
    if (lesson.stub) stubs.set(lesson.file, lesson.stub);
    for (const { path, stub } of lesson.also) stubs.set(path, stub);
  }
}

/** Called with a file's path and text whenever it changes here. */
let written = () => {};
export const whenWritten = (callback) => (written = callback);

const home = (path) => modules.get(path.split("/")[0]);

/** @returns {File | null} */
export const edited = (path) => home(path)?.value.value.files[path] ?? null;
export const stub = (path) => stubs.get(path) ?? "";
export const text = (path) => edited(path)?.text ?? stub(path);

export function write(path, text) {
  const document = home(path);
  if (!document) throw new Error(`${path} isn't one of the course's files`);
  const { files } = document.value.peek();
  if (text === (files[path]?.text ?? stub(path))) return;
  // Later than what it replaces, even if that came from a device whose clock is ahead.
  const at = Math.max(Date.now(), (files[path]?.at ?? 0) + 1);
  document.set({ files: { ...files, [path]: { text, at } } });
  written(path, text);
}

// Typing is saved when it pauses, and before anything runs.

let typing = null;
let pause = 0;

export function type(path, text) {
  if (typing && typing.path !== path) save();
  typing = { path, text };
  clearTimeout(pause);
  pause = setTimeout(save, 500);
}

export function save() {
  clearTimeout(pause);
  if (!typing) return;
  const { path, text } = typing;
  typing = null;
  write(path, text);
}

/** Trades places between a file and the version put aside. */
export function swap(path) {
  const { [path]: other, ...rest } = kept.peek();
  if (!other) return;
  const current = text(path);
  kept.value = { ...rest, [path]: { text: current, at: Date.now() } };
  write(path, other.text);
}

export function dismiss(path) {
  const { [path]: _, ...rest } = kept.peek();
  kept.value = rest;
}

/** Back to the lesson's stub. The learner's version is kept, to swap in again. */
export function restart(path) {
  save();
  const file = edited(path);
  if (!file) return;
  kept.value = { ...kept.peek(), [path]: file };
  write(path, stub(path));
}

/** Only what the learner wrote. */
export const changed = () => Object.fromEntries([...modules.values()].flatMap((document) =>
  Object.entries(document.value.peek().files).filter(([path, f]) => f.text !== stub(path)).map(([path, f]) => [path, f.text])));

/** The course's files as they are now, so any of them can be imported. */
export function forPython() {
  const out = Object.fromEntries(stubs);
  for (const document of modules.values()) {
    for (const [path, file] of Object.entries(document.value.peek().files)) out[path] = file.text;
  }
  return out;
}

export const paths = () => [...stubs.keys()];

// Files of the learner's own, such as a text to train on, and ones their code
// writes, such as a trained model. They can be too big for the database, and
// are easy to make again, so they stay on this device.

/** @type {import("../../vendor/ui.js").Signal<Record<string, Uint8Array | string>>} */
export const own = signal({});
export const ownLoaded = deviceFiles.all().then((found) => (own.value = { ...found, ...own.peek() }));

export async function writeOwn(path, content) {
  const { [path]: _, ...rest } = own.peek();
  own.value = content === null ? rest : { ...rest, [path]: content };
  return deviceFiles.set(path, content);
}
