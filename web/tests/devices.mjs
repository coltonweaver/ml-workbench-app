// The learner's files through random histories: three devices with up to two
// windows of the page each, which open, close, fall asleep, lose the network
// and don't agree on the time, against a stand-in for the artifact's database
// that takes its time as well. No word that was typed may get lost, and a page
// may only call a version lost if it holds something that the newer one lacks.
//
//     node web/tests/devices.mjs            300 histories
//     node web/tests/devices.mjs 5000       more of them
//     node web/tests/devices.mjs 1 1234     those with this seed, step by step
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const [count = 300, only] = process.argv.slice(2).map(Number);
const PATH = "m01/slope.py";
const COURSE = { modules: [{ id: "m01" }], lessons: [{ file: PATH, stub: "stub", also: [] }] };

// Every visit to the page gets modules of its own, with its own window, clock,
// timers and luck.

const APP = fileURLToPath(new URL("../app/", import.meta.url));
const folder = mkdtempSync(join(tmpdir(), "devices-"));
process.on("exit", () => rmSync(folder, { recursive: true, force: true }));
const PARTS = ["js/state/device.js", "js/state/storage.js", "js/state/files.js", "vendor/ui.js"].map((path) => [path, readFileSync(join(APP, path), "utf8")]);
globalThis.visits = [];

async function visit(around) {
  const n = globalThis.visits.push(around) - 1;
  const root = join(folder, String(n));
  for (const part of ["js/state", "vendor"]) mkdirSync(join(root, part), { recursive: true });
  writeFileSync(join(root, "package.json"), '{"type":"module"}');
  for (const [path, source] of PARTS) {
    const own = path.startsWith("vendor") ? "" : `const { ${Object.keys(around).join(", ")} } = globalThis.visits[${n}];\n`;
    writeFileSync(join(root, path), own + source);
  }
  const load = (path) => import(pathToFileURL(join(root, path)).href);
  await (await load("js/state/device.js")).load();
  return { files: await load("js/state/files.js"), storage: await load("js/state/storage.js"), ui: await load("vendor/ui.js") };
}

const settled = () => new Promise((resolve) => setImmediate(resolve));

/** Time, chance, and what the database holds. */
class World {
  now = Date.parse("2026-12-30T20:00:00Z");
  queue = [];
  stored = {}; // document: JSON
  pages = new Set();
  words = []; // all that were typed
  notices = 0;
  wrong = null; // the first notice that wasn't true

  constructor(seed, tell) {
    this.seed = seed;
    this.tell = tell;
  }

  random() {
    this.seed = (this.seed + 0x6d2b79f5) | 0;
    let t = Math.imul(this.seed ^ (this.seed >>> 15), 1 | this.seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  between(low, high) { return low + this.random() * (high - low); }
  pick(list) { return list[Math.floor(this.random() * list.length)]; }
  log(who, what, text = "") {
    if (this.tell) console.log(new Date(this.now).toISOString().slice(11, 23), who, what, text && JSON.stringify(text));
  }

  after(delay, act) {
    const item = { time: this.now + delay, act };
    const i = this.queue.findIndex((other) => other.time > item.time);
    this.queue.splice(i < 0 ? this.queue.length : i, 0, item);
    return item;
  }
  async wait(delay) {
    const end = this.now + delay;
    while (this.queue.length && this.queue[0].time <= end) {
      const { time, act } = this.queue.shift();
      this.now = time;
      act();
      await settled();
    }
    this.now = end;
  }
}

/** One window of the page. */
class Page {
  asleep = false;
  online = true;
  gone = false;
  held = []; // what a page asleep will do when it wakes
  listener = null;
  heard = 0; // when the last news gets here
  missed = false;

  static async open(world, device) {
    const page = new Page();
    Object.assign(page, { world, device, name: `${device.name}, visit ${globalThis.visits.length}:` });
    const { notes } = device;
    const localStorage = new Proxy({
      getItem: (key) => notes.get(key) ?? null,
      setItem: (key, value) => page.gone || page.note(key, value),
      removeItem: (key) => void notes.delete(key),
    }, {
      ownKeys: () => [...notes.keys()],
      getOwnPropertyDescriptor: (_, key) => ({ value: notes.get(key), enumerable: true, configurable: true }),
      get: (own, key) => own[key] ?? notes.get(key),
    });
    const ears = { storage: [], visibilitychange: [] };
    const addEventListener = (type, listener) => ears[type].push(listener);
    page.tell = (type, event) => ears[type].forEach((listener) => listener(event));
    page.document = { hidden: false, addEventListener };
    const claude = { use: async (name) => ({ db: { collection: () => page.collection() }, user: { id: async () => "u_1" } })[name] };
    const { files, storage, ui } = await visit({
      window: { localStorage, claude, location: { origin: "" }, document: page.document, addEventListener },
      Math: Object.assign(Object.create(Math), { random: () => world.random() }),
      Date: { now: () => Math.round(world.now + device.ahead) },
      setTimeout: (act, delay) => world.after(delay, () => {
        if (page.asleep) page.held.push(act);
        else if (!page.gone) act();
      }),
      clearTimeout: (item) => item && (item.act = () => {}),
      console: { info() {}, warn() {} },
    });
    Object.assign(page, { files, storage });
    files.setUp(COURSE);
    files.whenWritten((_, text) => (page.python = text));
    page.python = files.text(PATH);
    ui.effect(() => (page.editor = files.text(PATH)));
    page.read();
    world.pages.add(page);
    world.log(page.name, "opens with", page.editor);
    storage.connect();
    await settled();
    return page;
  }

  get aside() { return this.files.kept.peek()[PATH] ?? []; }

  /** The device's other windows hear what one writes there, unless they're asleep: some browsers tell them later, some never. */
  note(key, newValue) {
    const { world, device } = this;
    if (device.notes.get(key) === newValue) return;
    device.notes.set(key, newValue);
    for (const other of world.pages) {
      if (other === this || other.device !== device) continue;
      const hear = () => other.tell("storage", { key, newValue });
      world.after(world.between(1, 20), () => {
        if (!other.asleep) return other.gone || hear();
        if (world.random() < 0.5) other.held.push(hear);
      });
    }
  }

  /** Checks each notice against what the page held before the merge, and holds after it. */
  read() {
    const { world } = this;
    const known = new Set(); // by text; the ones from an earlier visit or another window don't count again
    const first = (version) => {
      const { device } = this;
      device.told ??= new Set();
      const id = JSON.stringify([version.text, version.at, version.by]);
      return !device.told.has(id) && device.told.add(id);
    };
    this.files.kept.subscribe(() => {
      for (const version of this.aside) {
        if (known.has(version)) continue;
        known.add(version);
        if (!version.lost || !first(version)) continue;
        world.notices += 1;
        world.log(this.name, "says this was lost:", version.text);
        const before = this.files.text(PATH).split(" ");
        queueMicrotask(() => {
          const after = this.files.text(PATH).split(" ");
          if (version.text.split(" ").every((word) => before.includes(word) && after.includes(word))) {
            world.wrong ??= `${this.name} calls ${JSON.stringify(version.text)} lost, but ${JSON.stringify(after.join(" "))} has all of it`;
          }
        });
      }
    });
  }

  collection() {
    return {
      onSnapshot: (next) => {
        this.listener = next;
        next({ metadata: { fromCache: true, hasPendingWrites: false }, docs: [] });
        this.news(this.world.between(20, 800));
      },
      doc: (name) => ({ set: (data) => this.set(name, JSON.stringify(data)) }),
    };
  }

  /** What the database holds now gets here in a while, after any news before it. */
  news(delay) {
    const { world } = this;
    const docs = Object.entries(world.stored).map(([id, data]) => ({ id, exists: true, data: () => JSON.parse(data) }));
    this.heard = Math.max(this.heard, world.now + delay);
    world.after(this.heard - world.now, () => {
      if (this.gone || !this.listener) return;
      if (this.asleep || !this.online) this.missed = true;
      else this.listener({ metadata: { fromCache: false, hasPendingWrites: false }, docs });
    });
  }
  catchUp() {
    if (this.missed) this.news(this.world.between(50, 5000));
    this.missed = false;
  }

  set(name, data) {
    const { world } = this;
    return new Promise((resolve, reject) => {
      const fail = () => reject(Object.assign(new Error("no answer"), { code: "unavailable" }));
      if (!this.online) return void world.after(world.between(500, 4000), fail);
      world.after(world.between(5, 400), () => {
        if (this.gone && world.random() < 0.5) return; // the page closed before it was out
        world.stored[name] = data;
        for (const page of world.pages) page.news(world.between(5, 1500));
        world.after(world.between(5, 400), world.random() < 0.05 ? fail : resolve);
      });
    });
  }

  // What the learner does

  /** Turns to this window, and away from the one they used last on this device. */
  async use() {
    const { device, world } = this;
    const last = device.last;
    device.last = this;
    if (!last || last === this || last.asleep || last.gone) return;
    last.files.save();
    await world.wait(world.between(30, 300));
  }
  type(word) {
    this.world.words.push(word);
    this.editor += ` ${word}`;
    this.world.log(this.name, "typed", this.editor);
    this.files.type(PATH, this.editor);
  }
  leave() {
    this.files.save();
    this.storage.flush();
  }
  sleep() {
    this.world.log(this.name, "falls asleep");
    this.leave();
    this.asleep = this.document.hidden = true;
  }
  wake() {
    this.world.log(this.name, "wakes up");
    this.asleep = this.document.hidden = false;
    this.tell("visibilitychange");
    for (const act of this.held.splice(0)) act();
    this.catchUp();
  }
  close() {
    this.world.log(this.name, "closes");
    this.leave();
    this.gone = true;
    this.world.pages.delete(this);
  }
  turn(online) {
    this.world.log(this.name, online ? "is online again" : "goes offline");
    this.online = online;
    if (online) this.catchUp();
  }
}

/** @param {{ turns?: boolean, plain?: boolean }} rules `turns`: one device at a time, given time to catch up. `plain`: only typing. */
async function play(seed, { turns, plain }) {
  const world = new World(seed, Boolean(only));
  const devices = ["laptop", "phone", "desktop"].map((name) => ({ name, notes: new Map(), ahead: turns ? 0 : world.between(-4000, 4000) }));
  const open = () => [...world.pages];
  const on = (device) => open().filter((page) => page.device === device);
  const use = (device) => (on(device).length ? world.pick(on(device)).wake() : Page.open(world, device));

  for (let step = 0; step < 40; step++) {
    const awake = open().filter((page) => !page.asleep);
    const chance = world.random();
    if (turns && (!awake.length || chance < 0.06)) {
      await world.wait(15_000);
      for (const page of awake) world.random() < 0.5 ? page.close() : page.sleep();
      await use(world.pick(devices));
      await world.wait(10_000);
      continue;
    }
    if (turns && chance < 0.2) {
      // To another window on the same device. This one stays open, or it doesn't.
      const page = world.pick(awake);
      const others = on(page.device).filter((other) => other !== page);
      page.files.save();
      if (chance < 0.09) page.close();
      else if (chance < 0.12) page.sleep();
      if (!others.length) await Page.open(world, page.device);
      else if (others[0].asleep) others[0].wake();
      await world.wait(world.between(30, 300));
      continue;
    }
    if (!turns) {
      const other = world.pick(devices);
      if (!awake.length) { await use(other); continue; }
      if (chance < 0.08 && on(other).length < 2) { await Page.open(world, other); continue; }
      const page = world.pick(open());
      if (chance < 0.12) { page.close(); continue; }
      if (chance < 0.2) { page.asleep ? page.wake() : page.sleep(); continue; }
      if (chance < 0.26) { page.turn(!page.online); continue; }
    }
    const page = world.pick(awake);
    await page.use();
    const older = page.aside.find((version) => version.lost);
    if (chance > 0.9 && older) {
      world.log(page.name, "keeps the newer one");
      page.files.settle(PATH, older);
    } else if (chance > 0.93 && !plain && page.aside.length) {
      const version = world.pick(page.aside);
      world.log(page.name, "swaps in", version.text);
      page.files.swap(PATH, version);
    } else if (chance > 0.86 && !plain) {
      world.log(page.name, "starts over");
      page.files.restart(PATH);
    } else {
      for (let i = world.between(1, 7); i >= 1; i--) {
        page.type(`w${world.words.length}`);
        await world.wait(world.pick([120, 300, 600, 900]));
      }
    }
    await world.wait(world.pick([200, 700, 1600, 2300, 6000, 60_000]));
  }

  // At the end they are all online, with time to catch up. One may close right
  // after its last words, and leave them to another window or the next visit.
  for (const page of open()) {
    if (page.asleep) page.wake();
    if (!page.online) page.turn(true);
  }
  await world.wait(20_000);
  if (world.random() < 0.5 && open().length) {
    const page = world.pick(open());
    page.type(`w${world.words.length}`);
    page.close();
    await world.wait(10_000);
  }
  for (const device of devices) if (!on(device).length) await Page.open(world, device);
  await world.wait(300_000);
  const texts = [JSON.parse(world.stored["files-m01"] ?? "null")?.files[PATH].text ?? "stub", ...open().map((page) => page.files.text(PATH))];
  const left = new Set([...texts, ...open().flatMap((page) => page.aside.map((version) => version.text))].join(" ").split(" "));
  const lost = world.words.filter((word) => !left.has(word));
  const behind = open().filter((page) => page.python !== page.files.text(PATH));
  return {
    world,
    errors: [
      new Set(texts).size > 1 && `They don't agree: ${JSON.stringify(texts)}`,
      lost.length && `Lost without a word: ${lost.join(" ")}`,
      behind.length && `${behind[0].name} its Python has ${JSON.stringify(behind[0].python)}, not ${JSON.stringify(behind[0].files.text(PATH))}`,
      plain && world.wrong && `Not true: ${world.wrong}`,
      turns && world.notices && `One device at a time, and still ${world.notices} notices`,
    ].filter(Boolean),
  };
}

const kinds = { "one device at a time": { turns: true }, "all at once, only typing": { plain: true }, "all at once": {} };
const total = { histories: 0, words: 0, notices: 0, failed: 0 };
for (const [kind, rules] of Object.entries(kinds)) {
  for (let i = 0; i < count / 3; i++) {
    const seed = only ?? i;
    if (only) console.log(`\n${kind}`);
    const { world, errors } = await play(seed, rules);
    total.histories += 1;
    total.words += world.words.length;
    total.notices += world.notices;
    if (!errors.length) continue;
    total.failed += 1;
    if (total.failed <= 5) console.log(`FAIL seed ${seed}, ${kind}\n     ${errors.join("\n     ").slice(0, 1500)}`);
  }
}
console.log(`${total.histories} histories, ${total.words} words typed, ${total.notices} versions lost and put aside: ${total.failed ? `${total.failed} failed` : "all good"}`);
process.exit(total.failed ? 1 : 0);
