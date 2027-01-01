// The page's side of Python: one worker, one request at a time.
import { signal } from "../../vendor/ui.js";
import { shelf } from "./files.js";

/**
 * @typedef {{ phase: "loading", loaded: number, total: number }
 *   | { phase: "starting" } | { phase: "ready" } | { phase: "failed", message: string }} Status
 */

/** Stop was pressed: the request ended with the worker. */
export class Stopped extends Error {}

export class Python {
  /** @type {import("../../vendor/ui.js").Signal<Status>} */
  status = signal({ phase: "loading", loaded: 0, total: 0 });
  /** The type of request that is running, or null. */
  busy = signal(null);
  #worker = null;
  #waiting = new Map(); // id: { type, resolve, reject, onEvent }
  #next = 1;
  #files;
  #onFiles;
  // Held on to, since a private window in Safari forgets what the worker kept
  // as soon as nobody has it open.
  #shelf = shelf();

  /**
   * @param {() => Promise<Record<string, string | Uint8Array>>} files what the workspace should hold at a start
   * @param {(files: Record<string, Uint8Array>) => void} onFiles files that Python wrote
   */
  constructor(files, onFiles) {
    this.#files = files;
    this.#onFiles = onFiles;
  }

  start() {
    this.#worker?.terminate();
    this.status.value = { phase: "loading", loaded: 0, total: 0 };
    const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
    this.#worker = worker;
    worker.onmessage = ({ data }) => worker === this.#worker && this.#received(data);
    worker.onerror = (event) => {
      event.preventDefault?.();
      if (worker === this.#worker) this.status.value = { phase: "failed", message: event.message || "The Python worker didn't load." };
    };
    this.#files().then((files) => worker === this.#worker && this.#send("write", { files }));
  }

  #received(message) {
    switch (message.type) {
      case "progress": {
        const { loaded, total } = message;
        // The first file is the one that says how much there is.
        if (total) this.status.value = loaded < total ? { phase: "loading", loaded, total } : { phase: "starting" };
        break;
      }
      case "ready":
        this.status.value = { phase: "ready" };
        break;
      case "failed":
        this.status.value = { phase: "failed", message: message.message };
        break;
      case "files":
        this.#onFiles(message.files);
        break;
      case "event":
        this.#waiting.get(message.id)?.onEvent?.(message.event);
        break;
      case "done": {
        const request = this.#waiting.get(message.id);
        this.#waiting.delete(message.id);
        if (!request) break;
        this.#update();
        if (message.error !== undefined) request.reject(new Error(message.error));
        else request.resolve(message.result);
      }
    }
  }

  #update() {
    const current = [...this.#waiting.values()].find((r) => r.type !== "write" && r.type !== "complete");
    this.busy.value = current?.type ?? null;
  }

  #send(type, payload, onEvent) {
    const id = this.#next++;
    return new Promise((resolve, reject) => {
      this.#waiting.set(id, { type, resolve, reject, onEvent });
      this.#update();
      this.#worker.postMessage({ id, type, ...payload });
    });
  }

  /** @param {(event: object) => void} [onEvent] output, as it comes */
  request(type, payload, onEvent) {
    return this.#send(type, payload, onEvent);
  }

  /** Ends whatever is running. Python has no way to be interrupted here, so this is a new one. */
  stop() {
    const waiting = [...this.#waiting.values()];
    this.#waiting.clear();
    this.busy.value = null;
    this.start();
    for (const request of waiting) request.reject(new Stopped());
  }
}
