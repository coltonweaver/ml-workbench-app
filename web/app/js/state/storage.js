// Where the learner's documents live: a copy on this device, written at once,
// and one in the artifact's database, private to the learner, so the record
// follows them from the folded phone to the Mac. The two are merged, never
// overwritten, and nothing goes to the database before it has been read. The
// page's windows on one device share the first copy, and merge what they find.
import { signal } from "../../vendor/ui.js";
import { local } from "./device.js";

/**
 * How well the record is kept: "connecting" while the database hasn't
 * answered, "device" if there is none for this visit, then "saving" or "saved".
 */
export const sync = signal("connecting");

const documents = new Map();
let collection = null; // the database side, once it has answered

/** JSON with sorted keys: the database keeps them in an order of its own. */
const canonical = (value) => JSON.stringify(value, (_, v) =>
  v && typeof v === "object" && !Array.isArray(v) ? Object.fromEntries(Object.entries(v).sort(([a], [b]) => (a < b ? -1 : 1))) : v);

class Document {
  /** @param {{ empty: any, read: (data: any) => any, merge: (mine: any, theirs: any) => any, before?: () => void }} kind */
  constructor(name, kind) {
    this.name = name;
    this.kind = kind;
    this.value = signal(kind.read(local.get(name)) ?? kind.empty);
    this.remote = undefined; // what the database holds, as JSON; undefined until it has said
    this.timer = 0;
    this.saving = false;
    this.failures = 0;
    local.follow(name, () => {
      kind.before?.();
      this.take(this.value.peek());
      if (!this.timer) this.schedule(4000); // the other window saves it, unless it's closed by then
    });
  }

  set(next) {
    if (next === this.value.peek()) return;
    this.take(next);
    this.schedule();
  }

  /** Makes this the device's copy, along with what another window has put there. */
  take(next) {
    const mine = this.value.peek();
    const theirs = this.kind.read(local.news(this.name));
    if (theirs) next = this.kind.merge(next, theirs);
    if (canonical(next) !== canonical(theirs ?? mine)) local.set(this.name, next);
    if (canonical(next) !== canonical(mine)) this.value.value = next;
  }

  /** The database's copy arrived. @param {any | null} data null if it has none */
  received(data) {
    this.kind.before?.();
    const theirs = data && this.kind.read(data);
    this.remote = theirs ? canonical(theirs) : null;
    if (theirs) this.take(this.kind.merge(this.value.peek(), theirs));
    if (!this.timer) this.schedule();
  }

  get behind() {
    if (this.remote === undefined) return false;
    const mine = canonical(this.value.peek());
    return mine !== this.remote && !(this.remote === null && mine === canonical(this.kind.empty));
  }

  schedule(delay = 1500) {
    if (!collection || !this.behind) return;
    sync.value = "saving";
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.save(), delay);
  }

  async save() {
    clearTimeout(this.timer);
    this.timer = 0;
    if (!collection || this.saving || !this.behind) return;
    this.saving = true;
    const data = this.value.peek();
    try {
      await collection.doc(this.name).set(data);
      this.remote = canonical(data);
      this.failures = 0;
    } catch (error) {
      this.failures += 1;
      if (["revoked", "not_granted", "capability_disabled", "invalid_argument", "quota_exceeded"].includes(error?.code)) {
        console.warn(`Saving ${this.name} failed:`, error);
        collection = null;
        sync.value = "device";
      }
    }
    this.saving = false;
    if (!collection) return;
    if (this.behind) this.schedule(Math.min(60_000, 2000 * 2 ** this.failures));
    else if (![...documents.values()].some((d) => d.behind)) sync.value = "saved";
  }
}

/** A document of the learner's. Call it once per name, before `connect`. */
export function document(name, kind) {
  documents.set(name, new Document(name, kind));
  return documents.get(name);
}

/** Joins the artifact's database, if this visit has one. */
export async function connect() {
  const gone = () => {
    collection = null;
    sync.value = "device";
  };
  const late = setTimeout(() => sync.peek() === "connecting" && (sync.value = "device"), 10_000);
  const [db, user] = await Promise.all([window.claude?.use("db"), window.claude?.use("user")]);
  const id = await user?.id();
  if (!db || !id) {
    clearTimeout(late);
    return gone();
  }
  const mine = db.collection(`data/users/${id}`);
  mine.onSnapshot(
    (snapshot) => {
      if (snapshot.metadata.fromCache || snapshot.metadata.hasPendingWrites) return;
      clearTimeout(late);
      collection = mine;
      const found = new Map(snapshot.docs.map((doc) => [doc.id, doc.data()]));
      for (const document of documents.values()) document.received(found.get(document.name) ?? null);
      if (![...documents.values()].some((d) => d.behind)) sync.value = "saved";
    },
    (error) => {
      console.warn("The database closed:", error);
      gone();
    },
  );
}

/** Saves what's waiting now: the page is about to be put away. */
export function flush() {
  for (const document of documents.values()) document.save();
}
