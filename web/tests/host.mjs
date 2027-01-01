// Serves web/dist the way the artifact host does: the same kinds of file
// refused, the same content policy, nothing for the browser to reuse.
//
//     node web/tests/host.mjs 8000        to open the page yourself
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { extname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";

export const DIST = fileURLToPath(new URL("../dist", import.meta.url));

const TYPES = {
  ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".json": "application/json",
  ".wasm": "application/wasm", ".woff2": "font/woff2", ".txt": "text/plain", ".md": "text/markdown",
};
const POLICY = [
  "default-src 'none'", "script-src 'self' 'unsafe-inline' 'unsafe-eval' blob: https://cdn.jsdelivr.net/npm/",
  "worker-src 'self' blob:", "style-src 'self' 'unsafe-inline'", "font-src 'self' data:", "img-src 'self' data: blob:", "connect-src 'self' blob:",
].join("; ");

/** @returns {Promise<{ url: string, close: () => void }>} */
export function host(port = 0, root = DIST) {
  const server = createServer(async (request, response) => {
    const path = normalize(decodeURIComponent(new URL(request.url, "http://host").pathname));
    const file = join(root, path.endsWith("/") ? `${path}index.html` : path);
    const type = TYPES[extname(file)];
    if (!type) return response.writeHead(415).end();
    try {
      const body = await readFile(file);
      response.writeHead(200, { "content-type": type, "content-length": body.length, "content-security-policy": POLICY, "cache-control": "private, no-cache, no-transform" });
      response.end(body);
    } catch {
      response.writeHead(404).end();
    }
  });
  return new Promise((resolve) => server.listen(port, "127.0.0.1", () =>
    resolve({ url: `http://127.0.0.1:${server.address().port}/`, close: () => server.close() })));
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const { url } = await host(Number(process.argv[2] ?? 8000));
  console.log(`${url}  (Ctrl-C stops it)`);
}
