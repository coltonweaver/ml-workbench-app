// The files that Python starts from, 30 MB of them. The host tells browsers to
// ask again every time, and Safari then downloads it all at each visit and
// each Stop. So they are kept on this device, each under the hash of what's in
// it: a new version of the page downloads only what changed.

export const RT = new URL("../../rt/", import.meta.url).href;

const fetchPlain = self.fetch.bind(self);

async function download(path) {
  const response = await fetchPlain(new URL(path, RT), { cache: "force-cache" });
  if (!response.ok) throw new Error(`${path}: the server answered ${response.status}`);
  return response;
}

/** @returns {Promise<Cache | null>} where they're kept; null if the browser won't lend us the room */
export async function shelf() {
  try {
    return await self.caches.open("python");
  } catch {
    return null;
  }
}

/** @param {(loaded: number, total: number) => void} onProgress in bytes */
export async function open(onProgress) {
  const cache = await shelf();
  const manifest = await (await download("manifest.json")).json();
  const place = (path) => `${self.location.origin}/kept/${manifest.hashes[path]}`;
  const keeping = [];
  let loaded = 0;

  /** One file, perhaps still on its way. */
  async function response(path) {
    const kept = await cache?.match(place(path)).catch(() => null);
    const { body, headers } = kept ?? (await download(path));
    const as = { headers: { "content-type": headers.get("content-type") } };
    const chunks = [];
    const watched = new TransformStream({
      transform(chunk, controller) {
        loaded += chunk.length;
        onProgress(loaded, manifest.size);
        if (!kept) chunks.push(chunk);
        controller.enqueue(chunk);
      },
      flush() {
        if (!kept && cache) keeping.push(cache.put(place(path), new Response(new Blob(chunks), as)));
      },
    });
    return new Response(body.pipeThrough(watched), as);
  }

  const bytes = async (path) => new Uint8Array(await (await response(path)).arrayBuffer());
  return {
    manifest,
    response,
    bytes,
    json: async (path) => (await response(path)).json(),
    async module(path) {
      const url = URL.createObjectURL(new Blob([await bytes(path)], { type: "text/javascript" }));
      return import(url).finally(() => URL.revokeObjectURL(url));
    },
    /**
     * Settles once everything is kept. If there's no room, or it takes long,
     * the next start downloads it again.
     */
    kept: () => Promise.race([Promise.allSettled(keeping), new Promise((resolve) => setTimeout(resolve, 2000))]),
    /** Lets go of what only an earlier version of the page used. */
    async tidy() {
      const wanted = new Set(Object.keys(manifest.hashes).map(place));
      for (const request of (await cache?.keys()) ?? []) if (!wanted.has(request.url)) await cache.delete(request);
    },
  };
}
