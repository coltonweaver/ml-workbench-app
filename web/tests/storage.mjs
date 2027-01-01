// The saved record against a stand-in for the artifact's database: nothing is
// written before the first answer, two devices' work is merged, and code that
// loses to a newer version is put aside. devices.mjs goes on from here.
//
//     node web/tests/storage.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const stored = new Map();
const listeners = new Set();
let writes = 0;
let answering = false;

const shuffled = (value) => (value && typeof value === "object" && !Array.isArray(value)
  ? Object.fromEntries(Object.entries(value).reverse().map(([k, v]) => [k, shuffled(v)])) : value);
const snapshot = (fromCache = false) => ({
  metadata: { fromCache, hasPendingWrites: false },
  docs: [...stored].map(([id, data]) => ({ id, exists: true, data: () => shuffled(data) })), // key order isn't promised
});
const tell = () => listeners.forEach((next) => next(snapshot()));
const db = {
  collection(path) {
    assert.equal(path, "data/users/u_1");
    return {
      onSnapshot(next) {
        next(snapshot(true));
        listeners.add((s) => answering && next(s));
      },
      doc: (id) => ({
        async set(data) {
          assert.ok(answering, "wrote before the database answered");
          writes += 1;
          stored.set(id, JSON.parse(JSON.stringify(data)));
          tell();
        },
      }),
    };
  },
};
globalThis.window = {
  claude: { use: async (name) => ({ db, user: { id: async () => "u_1" } })[name] ?? null },
  addEventListener() {},
  document: { addEventListener() {} },
};

const { index } = await import("../app/js/state/course.js");
const storage = await import("../app/js/state/storage.js");
const files = await import("../app/js/state/files.js");
const progress = await import("../app/js/state/progress.js");
const course = index(JSON.parse(readFileSync(new URL("../dist/course/lessons.json", import.meta.url), "utf8")));
files.setUp(course);
const record = storage.document("progress", { empty: progress.EMPTY, read: (d) => progress.read(d, course), merge: progress.merge });

/** What the Mac saves, having seen `last`. */
const version = (text, at, last) => ({ text, at, by: "mac", knows: { ...last?.knows, mac: at } });
const settle = () => new Promise((resolve) => setTimeout(resolve, 1700));
const slope = "m01/slope.py";

// Another device has been here before.
stored.set("progress", { lessons: { "1.1": { status: "passed", attempts: 2, prediction: null } }, mistakes: [], reviews: {} });
stored.set("files-m01", { files: { [slope]: version("from the Mac", 1000) } });

// This one starts before the database answers, and gets some work in.
record.set(progress.open(record.value.value, "1.2"));
files.write(slope, "typed on the phone");
await storage.connect();
await settle();
assert.equal(writes, 0);
assert.equal(storage.sync.value, "connecting");

answering = true;
tell();
assert.deepEqual(Object.keys(record.value.value.lessons), ["1.1", "1.2"]);
assert.equal(files.text(slope), "typed on the phone", "the newer edit wins");
assert.deepEqual(files.kept.value[slope].map((v) => [v.text, v.lost]), [["from the Mac", true]], "and the other version is put aside");
await settle();
assert.equal(storage.sync.value, "saved");
assert.equal(writes, 2, "one write per changed document");
assert.equal(stored.get("files-m01").files[slope].text, "typed on the phone");

// The Mac picks up from there: nothing is lost, since it had seen our version.
files.forget(slope, files.kept.value[slope][0]);
stored.set("files-m01", { files: { [slope]: version("continued on the Mac", Date.now() + 5000, stored.get("files-m01").files[slope]) } });
tell();
assert.equal(files.text(slope), "continued on the Mac");
assert.deepEqual(files.kept.value[slope], []);

// Our own save comes back when there's more already.
files.write(slope, "typed on");
await settle();
files.write(slope, "typed on and on");
assert.equal(stored.get("files-m01").files[slope].text, "typed on");
tell();
assert.equal(files.text(slope), "typed on and on");
assert.deepEqual(files.kept.value[slope], []);

// Edits on both sides at once: the later one wins, the other can be swapped in.
files.write("m01/descent.py", "mine");
stored.set("files-m01", { files: { ...stored.get("files-m01").files, "m01/descent.py": version("theirs", Date.now() + 9000) } });
tell();
assert.equal(files.text("m01/descent.py"), "theirs");
files.swap("m01/descent.py", files.kept.value["m01/descent.py"][0]);
assert.equal(files.text("m01/descent.py"), "mine");
assert.deepEqual(files.kept.value["m01/descent.py"].map((v) => [v.text, v.lost]), [["theirs", undefined]]);
await settle();
assert.equal(stored.get("files-m01").files["m01/descent.py"].text, "mine");

const before = writes;
tell();
tell();
await settle();
assert.equal(writes, before, "nothing new, nothing written");
assert.equal(files.text("m01/nn.py"), course.byId.get("1.8").stub, "an untouched file reads as its stub");
console.log("storage ok");
process.exit(0);
