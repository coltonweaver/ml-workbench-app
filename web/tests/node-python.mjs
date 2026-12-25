// Boots the packed runtime in Node, the way the page's worker does.
import { readFile, writeFile, mkdtemp } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { writeFileSync, mkdtempSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { boot } from "../app/js/python/boot.js";

export const DIST = fileURLToPath(new URL("../dist/", import.meta.url));

export async function start(options = {}) {
  const rt = join(DIST, "rt/");
  const json = async (path) => JSON.parse(await readFile(join(rt, path), "utf8"));
  const source = {
    indexURL: rt,
    manifest: await json("manifest.json"),
    json,
    bytes: async (path) => new Uint8Array(await readFile(join(rt, path))),
    emptyZip: (bytes) => {
      const path = join(mkdtempSync(join(tmpdir(), "wb-")), "empty.zip");
      writeFileSync(path, bytes);
      return path;
    },
  };
  return boot(source, options);
}
