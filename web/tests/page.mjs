// Uses the page the way a person holding the phone does: a real browser, with
// touch, at the size of each pose.
//
//     node web/tests/page.mjs                    everything
//     node web/tests/page.mjs lesson             what has "lesson" in its name
//     node web/tests/page.mjs --shots folder     also saves a picture of each step
//
// Needs Playwright with its Chromium.
import assert from "node:assert/strict";
import { mkdirSync, readFileSync, readdirSync } from "node:fs";
import { createRequire } from "node:module";
import { cpus } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { DIST, host } from "./host.mjs";
import { look } from "./look.mjs";

const { chromium } = createRequire(import.meta.url)("playwright");

// What Safari leaves a page on an iPhone Duo, less the 48 px bar that Claude
// puts above an artifact, and the whole screen.
const SIZES = {
  folded: [382, 532], "folded, whole screen": [466, 678], sideways: [678, 292],
  "sideways, whole screen": [678, 466], open: [951, 495], "open, whole screen": [951, 669], standing: [669, 777], "standing, whole screen": [669, 951],
};
const POSES = { folded: "fold", sideways: "rail", open: "book", standing: "stand" };

const args = process.argv.slice(2);
const at = args.indexOf("--shots");
const shots = at < 0 ? null : args.splice(at, 2)[1];
if (shots) mkdirSync(shots, { recursive: true });

const { modules } = JSON.parse(readFileSync(join(DIST, "course/lessons.json"), "utf8"));
const lessons = modules.flatMap((m) => m.lessons);

/** The solutions of a module's lessons, as the page would have saved them. */
function solved(number) {
  const content = fileURLToPath(new URL("../../content", import.meta.url));
  const id = `m${String(number).padStart(2, "0")}`;
  const folder = join(content, readdirSync(content).find((d) => d.startsWith(id)), "solutions");
  const files = Object.fromEntries(readdirSync(folder).filter((f) => f.endsWith(".py") && f !== "__init__.py")
    .map((f) => [`${id}/${f}`, { text: readFileSync(join(folder, f), "utf8"), at: 1 }]));
  return { [`files-${id}`]: { files } };
}

const server = await host();
const browser = await chromium.launch();

/** Stands in for Claude around the page: a tutor, downloads, and a database that several pages can share. */
function claude(answers) {
  const listeners = [];
  window.asked = [];
  window.heard = (docs) => listeners.forEach((next) => next({
    metadata: { fromCache: false, hasPendingWrites: false },
    docs: docs.map(([id, data]) => ({ id, exists: true, data: () => data })),
  }));
  const has = {
    user: { id: async () => "u_1" },
    db: {
      collection: () => ({
        onSnapshot(next) {
          listeners.push(next);
          window.watchDocuments();
        },
        doc: (id) => ({ set: (data) => window.setDocument(id, data) }),
      }),
    },
    sample: async (messages, { onText, signal }) => {
      window.asked.push(messages);
      const answer = answers[(window.asked.length - 1) % answers.length];
      let text = "";
      for (const word of answer.split(/(?<= )/)) {
        if (signal.aborted) throw Object.assign(new Error("stopped"), { code: "cancelled", text });
        text += word;
        onText({ text });
        await new Promise((resolve) => setTimeout(resolve, 12));
      }
      return { text };
    },
    downloads: { save: async ({ filename, data }) => (window.saved = { filename, bytes: data.length ?? data.size }) },
  };
  window.claude = { use: async (name) => has[name] ?? null };
}

/** One page, and what a person can do with it. */
class Phone {
  /** `beside`: another window on the same device. */
  static async open({ size = "folded", theme = "light", finger = true, saved = {}, answers = null, database = null, before = null, beside = null } = {}) {
    const [width, height] = SIZES[size];
    const context = beside?.context ?? await browser.newContext({ viewport: { width, height }, hasTouch: finger, isMobile: finger, colorScheme: theme });
    if (!beside) {
      await context.addInitScript((entries) => {
        for (const [name, value] of Object.entries(entries)) {
          if (localStorage.getItem(`workbench:${name}`) === null) localStorage.setItem(`workbench:${name}`, JSON.stringify(value));
        }
      }, saved);
    }
    const page = await context.newPage();
    await page.setViewportSize({ width, height });
    if (answers) {
      const documents = database ?? new Map();
      documents.watching ??= new Set();
      const tell = () => Promise.all([...documents.watching].map((p) => p.evaluate((docs) => window.heard(docs), [...documents]).catch(() => {})));
      await page.exposeFunction("watchDocuments", () => {
        documents.watching.add(page);
        setTimeout(tell, 20);
      });
      await page.exposeFunction("setDocument", (id, data) => {
        documents.set(id, data);
        setTimeout(tell, 20);
      });
      await page.addInitScript(claude, answers);
    }
    const phone = new Phone();
    Object.assign(phone, { page, context, size, theme, finger, trouble: [], label: "" });
    page.on("console", (m) => ["error", "warning"].includes(m.type()) && phone.trouble.push(`${m.type()}: ${m.text().slice(0, 300)}`));
    page.on("pageerror", (e) => phone.trouble.push(`uncaught: ${(e.stack ?? String(e)).slice(0, 600)}`));
    await before?.(page);
    await page.goto(server.url);
    await page.locator(".app").waitFor();
    return phone;
  }

  /** Checks what's on screen and takes its picture. */
  async sees(what, options) {
    await this.page.waitForTimeout(250); // drawers have risen, fonts have loaded
    if (shots) await this.page.screenshot({ path: join(shots, `${this.label} - ${what}.png`.replaceAll(/[^\w .-]/g, "")) });
    const found = await this.page.evaluate(look, options);
    assert.deepEqual(found, [], `${what} (${this.size}, ${this.theme})`);
  }

  tap(selector, options) {
    const target = typeof selector === "string" ? this.page.locator(`${selector} >> visible=true`).first() : selector;
    return this.finger ? target.tap(options) : target.click(options);
  }

  button(name) {
    return this.page.getByRole("button", { name, exact: typeof name === "string" }).locator("visible=true").first();
  }

  /** The Check in the bar or beside the output; a lesson has two more. */
  async check() {
    await this.tap(this.page.locator(".button.small", { hasText: /^Check$/ }).locator("visible=true").first());
    await this.ended();
  }

  async hold(size) {
    this.size = size;
    const [width, height] = SIZES[size];
    await this.page.setViewportSize({ width, height });
    await this.page.waitForTimeout(120);
  }

  /** Goes to a page of the lesson, by the dock or the tabs. */
  async go(name) {
    const single = ["fold", "rail"].includes(await this.page.locator(".app").getAttribute("data-pose"));
    if (single) await this.tap(this.page.locator(".dock-item", { hasText: name }));
    else if (name !== "Code") await this.tap(this.page.getByRole("tab", { name }));
  }

  async start(id) {
    const lesson = lessons.find((l) => l.id === id);
    const row = this.page.locator(".lessons button", { hasText: lesson.title });
    if (!(await row.isVisible())) await this.tap(this.page.locator(".module-title").nth(modules.findIndex((m) => m.lessons.includes(lesson))));
    await this.tap(row);
  }

  async predict(value) {
    const section = this.page.locator('section[data-stage="predict"]');
    if (typeof value === "number") await this.tap(section.locator(".option").nth(value));
    else await section.locator("input, textarea").first().fill(value);
    await this.tap(section.locator(".segment").nth(1));
    await this.tap(this.button("Lock in prediction"));
  }

  /** The text of the editor on the code page. */
  code(change) {
    return this.page.evaluate(async (text) => {
      const { EditorView } = await import("/vendor/editor.js");
      const view = EditorView.findFromDOM(document.querySelector(".editor .cm-editor"));
      if (text !== null) view.dispatch({ changes: { from: 0, to: view.state.doc.length, insert: text }, userEvent: "input.paste" });
      return view.state.doc.toString();
    }, change ?? null);
  }

  async ready() {
    await this.page.evaluate(async () => {
      const { python } = await import("/js/state/workbench.js");
      await new Promise((resolve) => python.status.subscribe((s) => s.phase === "ready" && resolve()));
    });
  }

  /** Runs the file and waits for it to end. */
  async run() {
    const run = this.page.locator(".run-button, .dock-run").first();
    await this.tap(run);
    await this.ended();
  }

  async ended() {
    await this.page.evaluate(async () => {
      const { python } = await import("/js/state/workbench.js");
      await new Promise((resolve) => setTimeout(resolve, 30));
      await new Promise((resolve) => python.busy.subscribe((b) => !b && resolve()));
    });
    await this.page.waitForTimeout(50);
  }

  async close() {
    assert.deepEqual(this.trouble, []);
    await this.context.close();
  }
}

const SLOPE = `def cost(w):
    return 0.5 * (w - 7) ** 2 + 45.5


def slope(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)
`;
const predicted = { lessons: { "1.1": { status: "in_progress", attempts: 0, prediction: { value: "3", confidence: 0.7, submitted_at: "2026-01-05T09:00:00+00:00" } } }, mistakes: [], reviews: {} };
const inLesson = (id, more = {}) => ({ lesson: id, home: false, ...more });

const scenarios = {};

// A lesson from start to finish, in each pose.
for (const [size, theme] of [["folded", "light"], ["sideways", "dark"], ["open", "dark"], ["standing", "light"]]) {
  scenarios[`a lesson, ${size}`] = async (phone) => {
    const { page } = phone;
    assert.equal(await page.locator(".app").getAttribute("data-pose"), POSES[size]);
    await phone.sees("home");
    await phone.tap(".continue");
    await phone.sees("lesson");
    await phone.predict("3");
    await phone.go("Code");
    await phone.sees("code");

    // The line the lesson wants written, by hand.
    await phone.tap(page.locator(".editor .cm-line", { hasText: "raise NotImplementedError" }));
    await page.locator(".keys").waitFor();
    assert.ok(await page.evaluate(() => {
      const caret = getSelection().getRangeAt(0).getBoundingClientRect();
      const { bottom } = document.querySelector(".editor").getBoundingClientRect();
      return caret.bottom <= bottom + 1 && caret.top >= 0 && bottom < innerHeight * 0.6;
    }), "the cursor is in sight above the keyboard");
    await phone.sees("typing");
    await page.keyboard.press("End");
    for (let i = 0; i < 'raise NotImplementedError("Lesson 1.1: write slope()")'.length; i++) await page.keyboard.press("Backspace");
    await page.keyboard.type("return ");
    await phone.tap(page.locator(".key[aria-label='Open parenthesis']"));
    await page.keyboard.type("f(x + h) - f(x - h)");
    await phone.tap(page.locator(".key[aria-label='Close parenthesis']"));
    await page.keyboard.type(" / (2 * h)");
    assert.match(await phone.code(), /\n {4}return \(f\(x \+ h\) - f\(x - h\)\) \/ \(2 \* h\)\n/);
    await phone.tap(".run-key");
    await phone.ended();
    await page.getByText(/^Ran in|^0\.\d+ s$/).first().waitFor();
    await phone.sees("ran");
    assert.ok(await page.locator(".editor .cm-line", { hasText: "return (f(x + h)" }).evaluate((line) =>
      line.getBoundingClientRect().bottom <= line.closest(".cm-scroller").getBoundingClientRect().bottom + 1), "the output didn't cover the line that ran");

    await phone.check();
    await page.getByText("You've passed this lesson.").first().waitFor();
    await page.waitForTimeout(600);
    await phone.sees("passed");
    await phone.tap(phone.button("See what you built"));
    await page.getByText("Your prediction was right").waitFor();
    await page.waitForTimeout(700); // the page scrolls there
    await phone.sees("reflect");

    const example = page.locator('section[data-stage="build"] .example').first();
    await phone.tap(example.getByRole("button", { name: "Run" }));
    await example.locator(".example-output").getByText("2.99999").waitFor();
    await phone.sees("example");

    await phone.tap(page.locator(".neighbors .accent"));
    await page.getByRole("heading", { name: "Walking downhill" }).waitFor();
    assert.equal(await page.locator('.page[data-page="lesson"]').evaluate((p) => p.scrollTop), 0, "a new lesson starts at its top");
    await phone.tap(phone.button("All lessons"));
    await page.getByText("1 of 61 lessons passed").waitFor();
    await phone.sees("home after a lesson");
    await phone.tap(phone.button("Files"));
    await phone.sees("files");
  };
  Object.assign(scenarios[`a lesson, ${size}`], { size, theme });
}

scenarios["opening the phone mid-work"] = async (phone) => {
  const { page } = phone;
  const lesson = page.locator('.page[data-page="lesson"]');
  await lesson.evaluate((p) => (p.scrollTop = 300));
  await page.waitForTimeout(600);
  await phone.go("Code");
  await phone.tap(page.locator(".editor .cm-line", { hasText: "raise NotImplementedError" }));
  await page.keyboard.press("End");
  await page.keyboard.type("  # halfway");
  await phone.hold("open");
  assert.equal(await page.locator(".app").getAttribute("data-pose"), "book");
  assert.ok(await page.evaluate(() => document.activeElement.matches(".editor .cm-content")), "still typing");
  await page.keyboard.type(" there");
  assert.match(await phone.code(), /# halfway there\n/);
  await phone.tap(".key[aria-label='Hide the keyboard']");
  await page.locator(".bar").first().waitFor();
  assert.ok(Math.abs(await lesson.evaluate((p) => p.scrollTop) - 300) < 30, "the lesson is where it was");
  await phone.hold("standing");
  assert.equal(await page.locator(".app").getAttribute("data-pose"), "stand");
  assert.match(await phone.code(), /# halfway there\n/);

  // The line between the halves can be dragged, and tapped twice to go back.
  const hinge = page.locator(".hinge");
  const middle = async () => {
    const { y, height } = await hinge.boundingBox();
    return y + height / 2;
  };
  const near = async (wanted, why) => assert.ok(Math.abs((await middle()) - wanted) < 3, `${why}: at ${await middle()}, not ${wanted}`);
  const start = await middle();
  await page.mouse.move(334, start);
  await page.mouse.down();
  await page.mouse.move(334, start + 100, { steps: 5 });
  await page.mouse.up();
  await near(start + 100, "dragged");
  await phone.hold("folded");
  await phone.hold("standing");
  await near(start + 100, "it stays where it was put");
  await hinge.focus();
  await page.keyboard.press("ArrowUp");
  await near(start + 80, "moved with a key");
  await page.waitForTimeout(400);
  await page.mouse.click(334, start + 80, { clickCount: 2, delay: 20 });
  await near(start, "back on the hinge");
};
scenarios["opening the phone mid-work"].saved = { ...inLesson("1.1"), progress: predicted };

scenarios["errors, their lines, and Stop"] = async (phone) => {
  const { page } = phone;
  await phone.ready();
  await phone.code(`${"# a line\n".repeat(30)}def broken(x):\n    return x / 0\n\nbroken(3)\n${"# another\n".repeat(30)}`);
  await phone.run();
  await page.getByText("ZeroDivisionError").first().waitFor();
  await phone.sees("error");
  await phone.go("Output");
  await phone.sees("error in the output");
  await phone.tap(phone.button("slope.py, line 32"));
  const line = page.locator(".cm-error-line >> visible=true");
  await line.waitFor();
  assert.equal(await line.innerText(), "    return x / 0");
  assert.ok(await line.evaluate((l) => {
    const [a, b] = [l.getBoundingClientRect(), l.closest(".cm-scroller").getBoundingClientRect()];
    return a.top >= b.top && a.bottom <= b.bottom;
  }), "the line is in sight");

  await phone.code("import time\nwhile True:\n    print('round and round')\n    time.sleep(0.05)\n");
  await phone.tap(".dock-run");
  await page.getByText("round and round").first().waitFor();
  await phone.sees("running");
  await phone.tap(".dock-run");
  await page.getByText("Stopped.").first().waitFor();
  await phone.code("print('back in ' + 'business')\n");
  await phone.run();
  await page.getByText("back in business").first().waitFor();

  // What's typed on the output page runs in the same session as the file.
  await phone.code("found = 41\n");
  await phone.run();
  await phone.go("Output");
  await phone.tap(".composer .cm-content");
  await page.keyboard.type("found + 1");
  await phone.tap(page.getByRole("button", { name: "Run this line" }));
  await page.locator(".run").first().getByText("42", { exact: true }).waitFor();
  await phone.sees("a line of Python");
};
scenarios["errors, their lines, and Stop"].saved = { ...inLesson("1.1", { coding: true }), progress: predicted };

scenarios["completions, the key row and numbers that turn"] = async (phone) => {
  const { page } = phone;
  await phone.ready();
  await phone.code("import numpy as np\n\nrate = 0.10\n\n");
  await phone.tap(page.locator(".editor .cm-line").last());
  await page.keyboard.type("np.linsp");
  await phone.tap(page.locator(".key-strip .chip", { hasText: "linspace" }));
  assert.match(await phone.code(), /np\.linspace\(\)/);
  await page.locator(".signature", { hasText: "linspace(" }).waitFor();
  await phone.sees("signature");
  await page.keyboard.type("0, 1, 5");
  await page.locator('.signature [data-now="true"]', { hasText: "num" }).waitFor();

  // The number at the cursor turns like a dial.
  await phone.tap(page.locator(".editor .cm-line", { hasText: "rate" }), { position: { x: 90, y: 10 } });
  const dial = page.locator(".turner");
  await dial.waitFor();
  const drag = async (target, dx) => {
    const { x, y, width, height } = await target.boundingBox();
    await page.mouse.move(x + width / 2, y + height / 2);
    await page.mouse.down();
    await page.mouse.move(x + width / 2 + dx, y + height / 2, { steps: 6 });
    await page.mouse.up();
  };
  await drag(dial, 45);
  assert.match(await phone.code(), /rate = 0\.15\n/);

  // The row can be moved to where this phone's keyboard starts.
  await page.locator(".fit").waitFor();
  const before = (await page.locator(".keys").boundingBox()).y;
  const grip = await page.locator(".grip").boundingBox();
  await page.mouse.move(grip.x + 12, grip.y + 20);
  await page.mouse.down();
  await page.mouse.move(grip.x + 12, grip.y + 60, { steps: 4 });
  await page.mouse.up();
  assert.ok(Math.abs((await page.locator(".keys").boundingBox()).y - before - 40) < 3);
  assert.equal(await page.locator(".fit").count(), 0, "no more advice about it");

  // And in an example, turning a number runs it again.
  await phone.tap(".key[aria-label='Hide the keyboard']");
  await phone.code(SLOPE);
  await phone.go("Lesson");
  const example = page.locator('section[data-stage="build"] .example').first();
  await phone.tap(example.getByRole("button", { name: "Run" }));
  await example.getByText("2.99999").waitFor();
  await drag(example.locator(".turn").first(), 45);
  await example.getByText("slope(cost, 15)").first().waitFor();
  await example.getByText(/^(7\.99999|8\.0000)/).waitFor();
  await phone.sees("turned");
  await phone.tap(example.getByRole("button", { name: "Reset" }));
  assert.match(await example.locator(".code").innerText(), /slope\(cost, 10\)/);

  await phone.tap(phone.button("Files"));
  await phone.tap(phone.button("Put it back"));
  await phone.tap(phone.button("Close"));
  await phone.go("Code");
  await phone.tap(page.locator(".editor .cm-line").first());
  assert.ok(Math.abs((await page.locator(".keys").boundingBox()).y - before) < 3);
};
scenarios["completions, the key row and numbers that turn"].saved = { ...inLesson("1.1", { coding: true }), progress: predicted };

scenarios["files in and out"] = async (phone) => {
  const { page } = phone;
  const files = () => phone.tap(phone.button("Files"));
  await phone.code(SLOPE);
  await page.waitForTimeout(600); // typing is saved when it pauses
  await files();
  await phone.tap(phone.button("Start this file over"));
  await phone.sees("sure");
  await phone.tap(phone.button("Start it over"));
  assert.match(await phone.code(), /raise NotImplementedError/);
  await phone.sees("started over");
  await phone.tap(phone.button("Close"));
  await phone.code("# a new start\n");
  await page.waitForTimeout(2200); // long enough for it to be saved, and to hear back
  await files();
  await phone.tap(page.locator(".own li", { hasText: "Your version from" }).getByRole("button", { name: "Swap" }));
  assert.equal(await phone.code(), SLOPE);
  await phone.tap(phone.button(/^Delete your version from/));
  await page.locator(".own li").waitFor({ state: "detached" });

  const [name, text] = ["diary.txt", "Dear diary, today I trained a model.\n"];
  const own = `${SLOPE}\n# from my laptop\n`;
  const record = { lessons: { "1.1": { status: "passed", attempts: 3, prediction: null }, "1.2": { status: "passed", attempts: 1, prediction: null } }, mistakes: [], reviews: {} };
  await page.locator('input[type="file"]').setInputFiles([
    { name, mimeType: "text/plain", buffer: Buffer.from(text) },
    { name: "slope.py", mimeType: "text/x-python", buffer: Buffer.from(own) },
    { name: "progress.json", mimeType: "application/json", buffer: Buffer.from(JSON.stringify(record)) },
    { name: "photo.heic", mimeType: "image/heic", buffer: Buffer.from("x") },
  ]);
  await page.getByText("Added diary.txt.").waitFor();
  await page.getByText("m01/slope.py now holds your copy.").waitFor();
  await page.getByText("Your record from the Mac is in.").waitFor();
  await page.getByText("photo.heic isn't a kind of file").waitFor();
  await phone.sees("added");
  await phone.tap(phone.button("Save a copy of everything"));
  await page.getByText("Saved a copy.").waitFor();
  assert.equal(await page.evaluate(() => window.saved.filename), "ml-workbench.zip");
  await phone.tap(phone.button("Close"));
  assert.equal(await phone.code(), own);

  // Python finds the file, and files that Python writes are kept here.
  await phone.ready();
  await phone.code("print(open('diary.txt').read().split()[-1])\nopen('notes.txt', 'w').write('kept')\n");
  await phone.run();
  await page.getByText("model.").first().waitFor();
  await page.reload();
  await page.locator(".app").waitFor();
  await files();
  await page.locator(".own li", { hasText: "notes.txt" }).waitFor();
  await phone.tap(phone.button("Delete diary.txt"));
  await page.locator(".own li", { hasText: "diary.txt" }).waitFor({ state: "detached" });
  await phone.tap(phone.button("Close"));
  await phone.tap(phone.button("All lessons"));
  await page.getByText("2 of 61 lessons passed").waitFor();
};
Object.assign(scenarios["files in and out"], { saved: { ...inLesson("1.1", { coding: true }), progress: predicted }, answers: ["Hm."] });

scenarios["one record on two devices"] = async (phone) => {
  const { page } = phone;
  const { database } = scenarios["one record on two devices"];
  const mac = await Phone.open({ size: "open", finger: false, saved: { ...inLesson("1.1"), progress: predicted }, answers: ["Hm."], database });
  mac.label = phone.label;
  await phone.ready();
  await phone.code(SLOPE);
  await phone.check();
  await page.getByText("You've passed this lesson.").first().waitFor();
  await mac.page.getByText("Your prediction was right").waitFor({ timeout: 8000 });
  assert.equal(await mac.code(), SLOPE, "the file came along");

  // Edited on both before either heard of the other.
  await mac.code(`${SLOPE}# on the Mac\n`);
  await phone.code(`${SLOPE}# on the phone\n`);
  const told = await Promise.any([phone, mac].map((device) =>
    device.page.getByText("This file was also changed").waitFor({ timeout: 9000 }).then(() => device)));
  assert.match(await told.code(), /# on the phone\n$/, "the newer edit shows");
  await told.sees("two versions");
  await told.button("Use the older one").click();
  assert.match(await told.code(), /# on the Mac\n$/);
  await mac.page.waitForFunction(async () => (await import("/js/state/files.js")).text("m01/slope.py").endsWith("# on the Mac\n"), null, { timeout: 9000 });
  await phone.page.waitForFunction(async () => (await import("/js/state/files.js")).text("m01/slope.py").endsWith("# on the Mac\n"), null, { timeout: 9000 });
  await mac.close();
};
Object.assign(scenarios["one record on two devices"], {
  saved: { ...inLesson("1.1", { coding: true }), progress: predicted }, answers: ["Hm."], database: new Map(),
});

// Two windows on one computer: each has what was typed in the other right away.
scenarios["two windows at once"] = async (one) => {
  const two = await Phone.open({ ...scenarios["two windows at once"], beside: one });
  two.label = one.label;
  const words = ["# one", ", two", ", three", ", four"];
  for (const [i, word] of words.entries()) {
    const { page } = [one, two][i % 2];
    await page.locator(".editor .cm-line").last().click();
    await page.keyboard.press("ControlOrMeta+End");
    await page.keyboard.type(word, { delay: 30 });
    await page.evaluate(() => window.dispatchEvent(new Event("blur"))); // which pages without a real window don't get
    await page.waitForTimeout(60);
  }
  for (const { page } of [one, two]) {
    assert.equal(await page.locator(".notice").count(), 0);
    assert.equal(await page.locator(".editor .cm-line").last().innerText(), words.join(""));
  }
  await two.ready();
  await one.code(SLOPE);
  await one.page.goto(`${server.url}course/tests.json`); // before the pause that saves it
  await two.check();
  await two.page.getByText("You've passed this lesson.").first().waitFor();
  assert.equal(await two.code(), SLOPE);
  assert.deepEqual(two.trouble, []);
};
Object.assign(scenarios["two windows at once"], {
  size: "open", finger: false, saved: { ...inLesson("1.1"), progress: predicted }, answers: ["Hm."], database: new Map(),
});

// The database reports every save back, and by then there's more in the editor.
scenarios["typing while it saves"] = async (phone) => {
  const { page } = phone;
  const { database } = scenarios["typing while it saves"];
  const saves = [];
  const set = database.set.bind(database);
  database.set = (name, data) => {
    if (name === "files-m01") saves.push(data.files["m01/slope.py"].text);
    return set(name, data);
  };
  await phone.ready();
  await page.locator(".editor .cm-line").last().click();
  await page.keyboard.press("ControlOrMeta+End");
  const words = [" # the slope", " is how far", " f moves", " when x", " moves by one", " step"];
  await page.keyboard.press("Enter");
  for (const word of words) {
    await page.keyboard.type(word, { delay: 90 });
    await page.waitForTimeout(650);
    assert.equal(await page.locator(".notice").count(), 0);
  }
  await page.waitForTimeout(2500);
  assert.equal(await page.locator(".notice").count(), 0, "it knows its own saves");
  const text = await phone.code();
  assert.ok(text.endsWith(words.join("")), text);
  assert.equal(saves.at(-1), text);
  assert.ok(saves.length > 1 && saves.some((save) => save !== text && text.startsWith(save)), "some saves went out while typing");
};
Object.assign(scenarios["typing while it saves"], {
  size: "open", finger: false, saved: { ...inLesson("1.1"), progress: predicted }, answers: ["Hm."], database: new Map(),
});

// What was written on another device has to reach this one's Python, not only its editor.
scenarios["a file from another device"] = async (phone) => {
  const { page } = phone;
  const { database } = scenarios["a file from another device"];
  await phone.ready();
  await page.locator(".editor .cm-line", { hasText: "raise NotImplementedError" }).waitFor();
  database.set("files-m01", { files: { "m01/slope.py": { text: SLOPE, at: Date.now(), by: "mac", knows: { mac: Date.now() } } } });
  await page.evaluate((docs) => window.heard(docs), [...database]);
  await page.locator(".editor .cm-line", { hasText: "return (f(x + h)" }).waitFor();
  await phone.check();
  await page.getByText("You've passed this lesson.").first().waitFor({ timeout: 5000 });
};
Object.assign(scenarios["a file from another device"], {
  saved: { ...inLesson("1.1", { coding: true }), progress: predicted }, answers: ["Hm."], database: new Map(),
});

const missed = (lesson, attempt, concepts) => ({
  lesson, attempt, test: "test_central_difference", concepts, message: "assert 3.1 == 3.0", at: `2026-01-0${attempt}T09:00:00+00:00`,
});
scenarios["warm-ups and the score"] = async (phone) => {
  const { page } = phone;
  assert.ok(await page.locator(".continue").isDisabled(), "the warm-up comes first");
  await phone.sees("due");
  const cards = page.locator(".warmups form");
  const due = () => page.evaluate(async () => (await import("/js/state/workbench.js")).warmups.value.map((card) => card.problem));
  const answer = async (value) => {
    const card = cards.first();
    if (await card.locator(".option").count()) await phone.tap(card.locator(".option").nth(value));
    else await card.locator("input").first().fill(String(value));
    await phone.tap(card.getByRole("button", { name: "Answer" }));
    await page.locator(".warmups [role=status]").waitFor();
  };
  const [first, ...others] = await due();
  await answer(first.options ? (first.answer + 1) % first.options.length : 1234);
  await phone.sees("wrong");
  assert.equal(await cards.count(), 1 + others.length, "a miss comes back as another problem");
  assert.notEqual((await due())[0].prompt, first.prompt);
  for (let [problem] = await due(); problem; [problem] = await due()) {
    await answer(problem.answer);
    await phone.sees("right");
  }
  assert.ok(await page.locator(".continue").isEnabled());
  await page.locator(".score svg").first().waitFor();
};
Object.assign(scenarios["warm-ups and the score"], {
  theme: "dark",
  saved: {
    progress: {
      lessons: Object.fromEntries(lessons.slice(0, 7).map((l, i) => [l.id, {
        status: "passed", attempts: 2,
        prediction: { value: String(i % 3 ? l.predict.answer ?? 1 : 0), confidence: [0.5, 0.7, 0.9][i % 3], submitted_at: `2026-01-0${i + 1}T08:00:00+00:00` },
      }])),
      mistakes: [missed("1.1", 1, lessons[0].concepts), missed("1.1", 2, lessons[0].concepts)], reviews: {},
    },
  },
});

scenarios["the tutor"] = async (phone) => {
  const { page } = phone;
  await phone.ready();
  await phone.code("def slope(f, x, h=1e-5):\n    return f(x + h) - f(x)\n");
  await phone.go("Tutor");
  await phone.go("Code");
  await phone.check();
  await phone.go("Tutor");
  await phone.sees("tutor");
  await phone.tap(page.getByRole("button", { name: "Why is this failing?" }));
  await page.getByText("divide by how far you moved").waitFor();
  await page.locator(".turn-assistant pre.code").waitFor();
  await phone.sees("answer");
  const [messages] = await page.evaluate(() => window.asked);
  const said = messages.at(-1).content;
  for (const part of ["## Lesson 1.1", "Their prediction: 3", "return f(x + h) - f(x)", "### Last error or test failure"]) assert.ok(said.includes(part), part);
  assert.ok(!said.includes("### Explain"), "no spoilers before the lesson is passed");
  await phone.tap(".composer textarea");
  await page.keyboard.type("And which way is it off?");
  await page.keyboard.press("Enter");
  await phone.tap(phone.button("Stop"));
  await phone.button("Send").waitFor();
  assert.equal(await page.evaluate(() => window.asked[1].length), 4, "the conversation goes along");
  assert.equal(await page.getByText("broke off").count(), 0);
  await phone.tap(phone.button("New conversation"));
  assert.equal(await page.locator(".turn-user").count(), 0);
};
Object.assign(scenarios["the tutor"], {
  saved: { ...inLesson("1.1", { coding: true }), progress: predicted },
  answers: ["You take the change in `f`, but you never divide by how far you moved. What would this print?\n\n```python\nprint(slope(lambda x: 2 * x, 1.0))\n```\n\n- Try it by hand first.\n- Then **run** it."],
});

scenarios["Python that doesn't arrive"] = async (phone) => {
  const { page } = phone;
  const again = page.getByRole("button", { name: "Reload", exact: true });
  await again.waitFor();
  await phone.sees("failed");
  phone.trouble.length = 0; // the failed download is what this is about
  await page.unroute("**/rt/site.json");
  await phone.tap(again);
  await phone.ready();
  await phone.code("print(6 * 7)\n");
  await phone.run();
  await page.getByText("42", { exact: true }).first().waitFor();
};
Object.assign(scenarios["Python that doesn't arrive"], {
  saved: { ...inLesson("1.1", { coding: true }), progress: predicted },
  before: (page) => page.route("**/rt/site.json", (route) => route.abort()),
});

// The Claude app gives the page the whole screen and lays its own bar over it.
scenarios["under the Claude app's bar"] = async (phone) => {
  const { page, context } = phone;
  const devtools = await context.newCDPSession(page);
  for (const [size, pose, top, right, bottom] of [
    ["folded, whole screen", "fold", 100, 0, 34], ["sideways, whole screen", "rail", 44, 59, 21],
    ["open, whole screen", "book", 68, 0, 21], ["standing, whole screen", "stand", 78, 0, 21],
  ]) {
    await devtools.send("Emulation.setSafeAreaInsetsOverride", { insets: { top, topMax: top, right, rightMax: right, bottom, bottomMax: bottom, left: 0, leftMax: 0 } });
    await phone.hold(size);
    assert.equal(await page.locator(".app").getAttribute("data-pose"), pose);
    const [width, height] = SIZES[size];
    const clear = async (what) => {
      await phone.sees(`${what}, ${pose}`);
      const covered = await page.evaluate(([width, height]) => [...document.querySelectorAll("button, textarea, .bar, .cm-line")].filter((el) => {
        const scrolls = el.closest(".lesson, .home, .cm-scroller, .feed, .talk, .sheet");
        const { left, right, top, bottom } = el.getBoundingClientRect();
        return el.checkVisibility() && !scrolls && right > left && (right > width || bottom > height);
      }).map((el) => el.outerHTML.slice(0, 90)), [width - right, height - bottom]);
      assert.deepEqual(covered, [], `${what}, ${pose}`);
      assert.ok(await page.evaluate((top) => document.elementsFromPoint(innerWidth / 2, top - 4).every((el) => !el.closest(".page, .bar, .dock")), top), `${what} runs under the bar, ${pose}`);
    };
    for (const name of ["Lesson", "Code", "Output"]) {
      await phone.go(name);
      await clear(name);
    }
    if (pose === "stand" || pose === "book") {
      const { x, y, width: w, height: h } = await page.locator(".hinge").boundingBox();
      const off = pose === "book" ? x + w / 2 - width / 2 : y + h / 2 - height / 2;
      assert.ok(Math.abs(off) < 2, `the line is ${off}px off the hinge, ${pose}`);
    }
    await phone.go("Code");
    await phone.tap(page.locator(".editor .cm-line").last());
    await page.locator(".keys").waitFor();
    await phone.sees(`typing, ${pose}`);
    await phone.tap(".key[aria-label='Hide the keyboard']");
  }
};
scenarios["under the Claude app's bar"].saved = { ...inLesson("1.1", { coding: true }), progress: predicted };

// When Safari quits, it clears what a page in a frame has stored, but not its
// caches. And whatever the browser, Python is only downloaded once.
scenarios["a second visit, after Safari has quit"] = async (phone) => {
  const { page, context } = phone;
  let bytes = 0;
  context.on("response", (response) => (bytes += response.url().startsWith(server.url) ? Number(response.headers()["content-length"]) : 0));
  const downloaded = () => {
    const megabytes = bytes / 1e6;
    bytes = 0;
    return megabytes;
  };
  await phone.tap(".continue");
  await phone.predict("3");
  await phone.go("Code");
  await phone.ready();
  assert.ok(downloaded() > 25);
  await phone.code("open('notes.txt', 'w').write('kept')\nprint('written')\n");
  await phone.run();
  await page.getByText("written").first().waitFor();
  await phone.code("while True:\n    pass\n");
  await phone.tap(".dock-run");
  await phone.tap(phone.button("Stop"));
  await phone.ready();
  assert.ok(downloaded() < 0.1);
  await phone.go("Output");
  await phone.tap(".composer .cm-content");
  await page.keyboard.type("1 + 1");
  await phone.go("Code");
  await page.waitForTimeout(600); // typing is saved when it pauses

  await context.addInitScript(() => localStorage.clear());
  await page.reload();
  await page.locator('.app[data-pages="code"]').waitFor();
  assert.equal(await phone.code(), "while True:\n    pass\n");
  await phone.ready();
  assert.ok(downloaded() < 2);
  await phone.code("print(open('notes.txt').read())\n");
  await phone.run();
  await page.getByText("kept", { exact: true }).first().waitFor();
  await phone.go("Output");
  await phone.tap(page.getByRole("button", { name: "Run this line" }));
  await page.locator(".run").first().getByText("2", { exact: true }).waitFor();
};

scenarios["a second file"] = async (phone) => {
  const { page } = phone;
  for (const size of ["folded", "standing", "open"]) {
    await phone.hold(size);
    await phone.go("Code");
    await phone.tap(page.getByRole("tab", { name: "critique.md" }));
    await phone.sees("critique");
    await phone.tap(page.getByRole("tab", { name: /\.py$/ }));
  }
  await phone.tap(page.getByRole("tab", { name: "critique.md" }));
  await phone.code("# What I found\n\nHead 3 copies.\n");
  await page.waitForTimeout(600);
  await phone.ready();
  assert.equal(await page.evaluate(async () => {
    const { text } = await import("/js/state/files.js");
    return text("m05/critique.md");
  }), "# What I found\n\nHead 3 copies.\n");
};
scenarios["a second file"].saved = {
  ...inLesson("5.10"), progress: { lessons: { "5.10": { status: "in_progress", attempts: 0, prediction: { value: "0", confidence: null } } }, mistakes: [], reviews: {} },
};

// One lesson for each kind of instrument that draws in a few seconds.
const DRAWN = { "1.2": "landscape", "1.5": "graph", "2.2": "matrix", "7.7": "timeline" };
for (const [id, kind] of Object.entries(DRAWN)) {
  scenarios[`the ${kind} in ${id}`] = async (phone) => {
    const { page } = phone;
    await phone.ready();
    const examples = page.locator(".example");
    for (let i = 0; i < await examples.count(); i++) {
      await phone.tap(examples.nth(i).getByRole("button", { name: "Run", exact: true }));
      await phone.ended();
      if (await page.locator(`.instrument[data-type="${kind}"]`).count()) break;
    }
    const drawing = page.locator(`.instrument[data-type="${kind}"]`).first();
    await drawing.scrollIntoViewIfNeeded();
    assert.ok(await drawing.locator("svg, canvas").count());
    for (const size of ["folded", "sideways", "open", "standing"]) {
      await phone.hold(size);
      await drawing.scrollIntoViewIfNeeded();
      await phone.sees(size);
    }
    assert.equal(await page.locator(".problem").count(), 0);
  };
  const number = Number(id.split(".")[0]);
  Object.assign(scenarios[`the ${kind} in ${id}`], {
    theme: number % 2 ? "light" : "dark",
    saved: {
      ...inLesson(id), ...Object.assign({}, ...Array.from({ length: number }, (_, i) => solved(i + 1))),
      progress: { lessons: { [id]: { status: "in_progress", attempts: 0, prediction: { value: "0", confidence: null } } }, mistakes: [], reviews: {} },
    },
  });
}

scenarios["a keyboard and a mouse"] = async (phone) => {
  const { page } = phone;
  await phone.ready();
  await page.locator(".editor .cm-line", { hasText: "raise NotImplementedError" }).click();
  assert.equal(await page.locator(".keys").count(), 0, "no key row beside a real keyboard");
  await page.keyboard.press("End");
  await page.keyboard.press("Enter");
  await page.keyboard.type("sorte");
  await page.locator(".suggestions .chip", { hasText: "sorted" }).waitFor();
  await page.keyboard.press("Tab");
  assert.match(await phone.code(), /sorted\(\)/);
  await phone.code("print('by keyboard')\n");
  await page.keyboard.press("ControlOrMeta+Enter");
  await page.getByText("by keyboard", { exact: true }).first().waitFor();
  await page.keyboard.press("ControlOrMeta+Shift+Enter");
  await page.getByText("ImportError: cannot import name").first().waitFor(); // the tests couldn't load
  await phone.sees("not loading");
  await phone.code(SLOPE.replace("/ (2 * h)", "/ h"));
  await page.keyboard.press("ControlOrMeta+Shift+Enter");
  await page.locator(".tests [data-outcome=failed]").first().waitFor();
  await phone.sees("failing");
  await phone.code("def slope(f, x, h=1e-5):\n    return 2 * (x\n");
  await page.keyboard.press("ControlOrMeta+Shift+Enter");
  await phone.button("slope.py, line 2").waitFor();
};
Object.assign(scenarios["a keyboard and a mouse"], { size: "open", finger: false, saved: { ...inLesson("1.1"), progress: predicted } });

// Every lesson, before and after it's passed.
const half = Math.ceil(lessons.length / 2);
for (const [name, part] of [["the first half", lessons.slice(0, half)], ["the second half", lessons.slice(half)]]) {
  scenarios[`every lesson's page, ${name}`] = async (phone) => {
    const { page } = phone;
    const found = [];
    for (const size of ["folded", "sideways", "open", "standing"]) {
      await phone.hold(size);
      for (const lesson of part) {
        await page.evaluate(async (id) => (await import("/js/state/workbench.js")).openLesson(id), lesson.id);
        await page.locator(".lesson h1", { hasText: lesson.title }).waitFor();
        const trouble = await page.evaluate(look, { only: ["sideways", "small", "markdown"], everything: true });
        found.push(...trouble.map((t) => `${lesson.id} ${size}: ${t}`));
      }
    }
    assert.deepEqual(found, []);
  };
  scenarios[`every lesson's page, ${name}`].saved = {
    progress: { lessons: Object.fromEntries(part.map((l) => [l.id, { status: "passed", attempts: 1, prediction: { value: "0", confidence: 0.7 } }])), mistakes: [], reviews: {} },
  };
}

scenarios["every size, light and dark"] = async (phone) => {
  const { page } = phone;
  const trouble = [];
  await phone.ready();
  await phone.code("def slope(f, x, h=1e-5):\n    return f(x + h) - f(x)\n\nprint(slope(abs, 3))\nundefined\n");
  await phone.run();
  await phone.check();
  await phone.go("Tutor");
  await phone.tap(page.getByRole("button", { name: "Give me a hint, not the answer" }));
  await page.getByText("Then run it.").waitFor();
  for (const theme of ["light", "dark"]) {
    await page.emulateMedia({ colorScheme: theme });
    phone.theme = theme;
    for (const size of Object.keys(SIZES)) {
      await phone.hold(size);
      for (const name of ["Lesson", "Code", "Output", "Tutor"]) {
        await phone.go(name);
        await phone.sees(`${name} ${size} ${theme}`).catch((error) => trouble.push(error.message));
      }
    }
  }
  assert.deepEqual(trouble, []);
};
Object.assign(scenarios["every size, light and dark"], {
  saved: { ...inLesson("1.1", { coding: true }), progress: predicted },
  answers: ["Look at `f(x + h)`.\n\n```python\nprint(slope(lambda x: 2 * x, 1.0))\n```\n\nThen run it."],
});

// Several at a time: each has a browser context of its own.
const wanted = Object.entries(scenarios).filter(([name]) => args.every((word) => name.includes(word)));
let failed = 0;
const next = wanted[Symbol.iterator]();
await Promise.all(Array.from({ length: Math.min(4, cpus().length) }, async () => {
  for (const [name, scenario] of next) {
    const start = performance.now();
    let phone = null;
    let error = null;
    try {
      phone = await Phone.open(scenario);
      phone.label = name;
      phone.page.setDefaultTimeout(20_000);
      await scenario(phone);
      await phone.close();
    } catch (e) {
      error = e;
      failed += 1;
      if (shots) await phone?.page.screenshot({ path: join(shots, `${name} - FAILED.png`) }).catch(() => {});
      await phone?.context.close().catch(() => {});
    }
    console.log(`${error ? "FAIL" : "ok  "} ${name}  ${((performance.now() - start) / 1000).toFixed(1)} s`);
    if (error) console.log(`     ${(error.stack ?? String(error)).split("\n").slice(0, 30).join("\n     ")}\n     ${(phone?.trouble ?? []).join("\n     ")}`);
  }
}));
await browser.close();
server.close();
console.log(failed ? `${failed} of ${wanted.length} failed` : `all ${wanted.length} passed`);
process.exitCode = failed ? 1 : 0;
