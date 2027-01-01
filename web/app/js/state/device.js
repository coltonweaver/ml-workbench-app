// What this device remembers. An artifact is a page in a frame, and Safari
// clears the localStorage and IndexedDB of those when it quits, but not their
// caches. So everything goes in a cache, and small things in localStorage as
// well, which is written at once even if the page is being closed. That's also
// where windows of the page side by side hear from each other.
import { effect, signal } from "../../vendor/ui.js";

const PREFIX = "workbench:";
const NOTES = "notes/";
const FILES = "files/";

const notes = new Map(); // name: JSON
let cache = null;

const address = (path) => `${window.location.origin}/device/${encodeURIComponent(path)}`;
const pathOf = (request) => decodeURIComponent(new URL(request.url).pathname.slice("/device/".length));

async function readCache() {
  cache = await window.caches.open("device");
  const requests = (await cache.keys()).filter((request) => pathOf(request).startsWith(NOTES));
  await Promise.all(requests.map(async (request) => {
    const text = await (await cache.match(request)).text();
    notes.set(pathOf(request).slice(NOTES.length), text);
  }));
}

/** Reads what the last visit left. The rest of the page waits for it, but not for long. */
export async function load() {
  await Promise.race([
    readCache().catch((error) => console.info("Nothing can be cached here:", error)),
    new Promise((resolve) => setTimeout(resolve, 2000)),
  ]);
  try {
    // What's here is as new as the cache's, or newer.
    for (const [key, text] of Object.entries(window.localStorage)) {
      if (key.startsWith(PREFIX)) keep(key.slice(PREFIX.length), text);
    }
  } catch { /* not lent to us */ }
}

// One write at a time; only the newest version of each path waits.
const waiting = new Map();
let writing = false;

async function put(path, content) {
  if (!cache) return;
  waiting.set(path, content);
  if (writing) return;
  writing = true;
  for (const [path, content] of waiting) {
    waiting.delete(path);
    try {
      await (content === null ? cache.delete(address(path)) : cache.put(address(path), new Response(content)));
    } catch (error) {
      console.info(`${path} wasn't cached:`, error);
    }
  }
  writing = false;
}

function keep(name, text) {
  if (notes.get(name) === text) return;
  notes.set(name, text);
  put(NOTES + name, text);
}

/** Small values, kept as JSON. */
export const local = {
  get(name) {
    try {
      return JSON.parse(notes.get(name) ?? "null");
    } catch {
      return null;
    }
  },
  set(name, value) {
    const text = JSON.stringify(value);
    keep(name, text);
    try {
      window.localStorage.setItem(PREFIX + name, text);
    } catch {
      // Full, or not lent to us. An old value must not pass for a new one.
      try {
        window.localStorage.removeItem(PREFIX + name);
      } catch { /* not lent to us */ }
    }
  },
  /** What another window of the page on this device has made of it since this one last looked, or null. */
  news(name) {
    try {
      const text = window.localStorage.getItem(PREFIX + name);
      if (text === null || text === notes.get(name)) return null;
      keep(name, text);
      return JSON.parse(text);
    } catch {
      return null; // not lent to us
    }
  },
  /** Calls `act` when there may be news of it. */
  follow(name, act) {
    window.addEventListener("storage", (event) => event.key === PREFIX + name && act());
    // A window that's put away may hear nothing.
    window.document.addEventListener("visibilitychange", () => window.document.hidden || act());
  },
};

/** A signal that remembers its value on this device. */
export function remembered(name, initial) {
  const value = signal(local.get(name) ?? initial);
  effect(() => local.set(name, value.value));
  return value;
}

/** Files: text as a string, anything else as bytes. */
export const deviceFiles = {
  /** @returns {Promise<Record<string, Uint8Array | string>>} */
  async all() {
    const found = {};
    for (const request of (await cache?.keys()) ?? []) {
      const path = pathOf(request);
      if (!path.startsWith(FILES)) continue;
      const response = await cache.match(request);
      const text = response.headers.get("content-type")?.startsWith("text/");
      found[path.slice(FILES.length)] = text ? await response.text() : new Uint8Array(await response.arrayBuffer());
    }
    return found;
  },
  /** @param {string} path @param {Uint8Array | string | null} content null deletes it */
  set: (path, content) => put(FILES + path, content),
};
