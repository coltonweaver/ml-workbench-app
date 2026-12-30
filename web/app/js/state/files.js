// The learner's code: one file per lesson or group of lessons, as on the Mac.
// A file that hasn't been touched isn't stored; it reads as the lesson's stub.
import { signal } from "../../vendor/ui.js";
import { deviceFiles, local, remembered } from "./device.js";
import { document } from "./storage.js";

/**
 * A version of a file: when it was made, in ms, and by which visit to the
 * page, on this device or another. `knows` is what that visit had seen of the
 * file by then: the time of the last version from each visit.
 * @typedef {{ text: string, at: number, by: string | null, knows: Record<string, number> }} File
 */

const VISIT = Math.random().toString(36).slice(2, 10);
const MOST = 20; // visits that a version keeps track of

/** Whether `newer` was made with `older` in view, so that nothing is lost with that one. */
function follows(newer, older) {
  if (!older.by) return true; // from before versions said who made them
  const times = Object.values(newer.knows);
  const forgotten = times.length < MOST ? 0 : Math.min(...times);
  return older.at <= (newer.knows[older.by] ?? forgotten);
}

function together(a, b) {
  const knows = { ...a };
  for (const [visit, at] of Object.entries(b)) knows[visit] = Math.max(at, knows[visit] ?? 0);
  return Object.fromEntries(Object.entries(knows).sort(([v, x], [w, y]) => y - x || (v < w ? -1 : 1)).slice(0, MOST));
}

/**
 * Versions put aside, to go back to: by path, the latest first. `lost` marks
 * one that gave way to a newer version made without it, in another window or
 * on another device. The learner put the others aside.
 * @type {import("../../vendor/ui.js").Signal<Record<string, (File & { lost?: boolean })[]>>}
 */
export const kept = remembered("versions", Object.fromEntries(
  // The page used to keep one per file here, and marked most as lost by mistake.
  Object.entries(local.get("kept") ?? {}).map(([path, { text, at }]) => [path, [{ text, at, by: null, knows: {} }]]),
));

const latest = () => local.news("versions") ?? kept.peek(); // another window may have changed them
local.follow("versions", () => (kept.value = latest()));

const same = (a, b) => a.at === b.at && a.by === b.by && a.text === b.text;

function putAside(path, version) {
  const { [path]: list = [], ...rest } = latest();
  kept.value = { ...rest, [path]: list.some((other) => same(other, version)) ? list : [version, ...list] };
}

/** Puts something else, or nothing, where a version put aside was. */
function replace(path, version, ...others) {
  const { [path]: list = [], ...rest } = latest();
  kept.value = { ...rest, [path]: list.flatMap((other) => (same(other, version) ? others : [other])) };
}

/** The version that counts and the other one. Every device has to come to the same answer. */
function inOrder(a, b) {
  const later = a.at - b.at || (a.text < b.text ? -1 : a.text > b.text ? 1 : 0) || ((a.by ?? "") < (b.by ?? "") ? -1 : 1);
  return later > 0 ? [a, b] : [b, a];
}

function mergeFiles(mine, theirs) {
  const files = { ...mine.files, ...theirs.files };
  for (const path of Object.keys(files)) {
    const [a, b] = [mine.files[path], theirs.files[path]];
    if (!a || !b) {
      files[path] = a ?? b;
      continue;
    }
    const [newer, older] = inOrder(a, b);
    if (newer.text !== older.text && !follows(newer, older)) putAside(path, { ...older, lost: true });
    files[path] = { ...newer, knows: together(newer.knows, older.knows) };
  }
  return { files };
}

const kind = {
  empty: { files: {} },
  read(data) {
    if (typeof data?.files !== "object" || data.files === null) return null;
    return { files: Object.fromEntries(Object.entries(data.files)
      .filter(([, f]) => typeof f?.text === "string")
      .map(([path, f]) => [path, { text: f.text, at: Number(f.at) || 0, by: f.by ?? null, knows: f.knows ?? {} }])) };
  },
  merge: mergeFiles,
  before: () => save(), // what's being typed counts too
};

const modules = new Map(); // module id: its document
const stubs = new Map(); // path: the text a file starts with

/** Called with a file's path and text whenever it changes, here or elsewhere. */
let written = () => {};
export const whenWritten = (callback) => (written = callback);

export function setUp(course) {
  for (const module of course.modules) {
    const saved = document(`files-${module.id}`, kind);
    modules.set(module.id, saved);
    let before = saved.value.peek().files;
    saved.value.subscribe(({ files }) => {
      const changed = Object.entries(files).filter(([path, file]) => file.text !== before[path]?.text);
      before = files;
      for (const [path, file] of changed) written(path, file.text);
    });
  }
  for (const lesson of course.lessons) {
    if (lesson.stub) stubs.set(lesson.file, lesson.stub);
    for (const { path, stub } of lesson.also) stubs.set(path, stub);
  }
}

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
  const knows = together(files[path]?.knows ?? {}, { [VISIT]: at });
  document.set({ files: { ...files, [path]: { text, at, by: VISIT, knows } } });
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

/** Trades places between a file and a version put aside. */
export function swap(path, version) {
  save();
  replace(path, version, edited(path) ?? { text: stub(path), at: Date.now(), by: null, knows: {} });
  write(path, version.text);
}

/** The learner goes on without a lost version. It stays among those put aside. */
export const settle = (path, version) => replace(path, version, { ...version, lost: false });

export const forget = (path, version) => replace(path, version);

/** Back to the lesson's stub. The learner's version is put aside, to swap in again. */
export function restart(path) {
  save();
  const file = edited(path);
  if (!file) return;
  putAside(path, file);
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
