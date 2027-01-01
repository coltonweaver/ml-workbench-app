// The Markdown that lessons and the tutor use, as elements. Text stays text:
// nothing in it can become markup.
import { html } from "../vendor/ui.js";

/**
 * @typedef {{ kind: "heading" | "paragraph" | "quote", text: string }
 *   | { kind: "list", ordered: boolean, start: number, items: Block[][] }
 *   | { kind: "code", text: string, language: string }
 *   | { kind: "table", rows: string[][] } | { kind: "rule" }} Block
 */

const ITEM = /^(\s*)(?:([-*+])|(\d{1,3})[.)])\s+(.*)$/;

/** @returns {Block[]} */
export function parse(source) {
  const lines = source.replaceAll("\t", "    ").split("\n");
  const blocks = [];
  let i = 0;
  const starts = (line) => /^\s*(```|#{1,6} |> ?|\||([-*_] *){3,}$)/.test(line) || ITEM.test(line);
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) {
      i++;
    } else if (/^\s*```/.test(line)) {
      const [, indent, language] = /^(\s*)```\s*([\w+-]*)/.exec(line);
      const text = [];
      for (i++; i < lines.length && !/^\s*```\s*$/.test(lines[i]); i++) text.push(lines[i].startsWith(indent) ? lines[i].slice(indent.length) : lines[i]);
      i++;
      blocks.push({ kind: "code", text: text.join("\n"), language });
    } else if (/^\s*#{1,6} /.test(line)) {
      blocks.push({ kind: "heading", text: line.replace(/^\s*#+ +/, "").replace(/ +#+$/, "") });
      i++;
    } else if (/^\s*([-*_] *){3,}$/.test(line) && !ITEM.test(line)) {
      blocks.push({ kind: "rule" });
      i++;
    } else if (/^\s*>/.test(line)) {
      const text = [];
      for (; i < lines.length && /^\s*>/.test(lines[i]); i++) text.push(lines[i].replace(/^\s*> ?/, ""));
      blocks.push({ kind: "quote", text: text.join(" ") });
    } else if (/^\s*\|/.test(line)) {
      const rows = [];
      for (; i < lines.length && /^\s*\|/.test(lines[i]); i++) {
        const cells = lines[i].trim().replace(/^\||\|$/g, "").split("|").map((cell) => cell.trim());
        if (!cells.every((cell) => /^[-: ]+$/.test(cell))) rows.push(cells);
      }
      blocks.push({ kind: "table", rows });
    } else if (ITEM.test(line)) {
      const [, indent, , number] = ITEM.exec(line);
      const list = { kind: "list", ordered: number !== undefined, start: Number(number ?? 1), items: [] };
      while (i < lines.length) {
        const item = ITEM.exec(lines[i]);
        if (!item || item[1].length !== indent.length || (item[3] !== undefined) !== list.ordered) break;
        // The item runs on while lines are indented further than its marker.
        const body = [item[4]];
        const depth = lines[i].length - item[4].length;
        for (i++; i < lines.length; i++) {
          const blank = !lines[i].trim();
          if (blank && !(lines[i + 1] ?? "").startsWith(" ".repeat(indent.length + 1))) break;
          if (!blank && !lines[i].startsWith(" ".repeat(indent.length + 1))) break;
          body.push(lines[i].slice(Math.min(depth, /^ */.exec(lines[i])[0].length)));
        }
        list.items.push(parse(body.join("\n")));
        while (i < lines.length && !lines[i].trim() && ITEM.test(lines[i + 1] ?? "")) i++;
      }
      blocks.push(list);
    } else {
      const text = [line.trim()];
      for (i++; i < lines.length && lines[i].trim() && !starts(lines[i]); i++) text.push(lines[i].trim());
      blocks.push({ kind: "paragraph", text: text.join(" ") });
    }
  }
  return blocks;
}

const INLINE = /(`+)(.+?)\1|\*\*(.+?)\*\*|(?<![\w*])\*(?![\s*])(.+?)(?<![\s*])\*(?![\w*])|(?<![\w_])_(?![\s_])(.+?)(?<![\s_])_(?![\w_])|\[([^\]]+)\]\((https:\/\/[^\s)]+)\)/;

/** Bold, italic, code and links inside a line of text. */
export function inline(text) {
  const out = [];
  let rest = text;
  for (let m = INLINE.exec(rest); m; m = INLINE.exec(rest)) {
    if (m.index) out.push(rest.slice(0, m.index));
    if (m[1]) out.push(html`<code>${m[2].trim()}</code>`);
    else if (m[3]) out.push(html`<strong>${inline(m[3])}</strong>`);
    else if (m[4] ?? m[5]) out.push(html`<em>${inline(m[4] ?? m[5])}</em>`);
    else out.push(html`<a href=${m[7]} target="_blank" rel="noopener">${inline(m[6])}</a>`);
    rest = rest.slice(m.index + m[0].length);
  }
  if (rest) out.push(rest);
  return out;
}

/**
 * @param {{ blocks: Block[], code: (block: Block & { kind: "code" }) => any }} props `code` draws a code block
 */
export function Blocks({ blocks, code }) {
  return blocks.map((block) => {
    switch (block.kind) {
      case "heading": return html`<h4>${inline(block.text)}</h4>`;
      case "paragraph": return html`<p>${inline(block.text)}</p>`;
      case "quote": return html`<blockquote>${inline(block.text)}</blockquote>`;
      case "rule": return html`<hr />`;
      case "code": return code(block);
      case "table": return html`<div class="table"><table>
        <thead><tr>${block.rows[0]?.map((cell) => html`<th>${inline(cell)}</th>`)}</tr></thead>
        <tbody>${block.rows.slice(1).map((row) => html`<tr>${row.map((cell) => html`<td>${inline(cell)}</td>`)}</tr>`)}</tbody>
      </table></div>`;
      case "list": {
        // An item that is one paragraph needs no paragraph of its own.
        const items = block.items.map((item) => html`<li>${item.length && item[0].kind === "paragraph"
          ? [inline(item[0].text), html`<${Blocks} blocks=${item.slice(1)} code=${code} />`]
          : html`<${Blocks} blocks=${item} code=${code} />`}</li>`);
        return block.ordered ? html`<ol start=${block.start}>${items}</ol>` : html`<ul>${items}</ul>`;
      }
      default: return null;
    }
  });
}
