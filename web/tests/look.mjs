// What a person would trip over in the page as it stands: something that
// scrolls sideways, a target too small for a finger, text too small or too
// faint to read, Markdown that wasn't rendered, a mark left in the wrong place.

/**
 * Runs in the page.
 * @param {{ only?: string[], everything?: boolean }} [options] `everything` also looks outside the visible part
 * @returns {string[]} one line per problem
 */
export function look({ only = ["sideways", "fingers", "small", "faint", "markdown", "stale"], everything = false } = {}) {
  const found = new Set();
  const name = (el) => {
    const words = (el.getAttribute("aria-label") ?? el.textContent ?? "").trim().replace(/\s+/g, " ").slice(0, 40);
    return `<${el.tagName.toLowerCase()} class="${el.getAttribute("class") ?? ""}"> ${words}`;
  };
  const root = document.querySelector(".veil") ?? document.body;
  const { innerWidth: width, innerHeight: height } = window;

  /** The part of an element that its scrolling ancestors let through. */
  const visible = (el, rect = el.getBoundingClientRect()) => {
    let { left, top, right, bottom } = rect;
    for (let up = el.parentElement; up; up = up.parentElement) {
      if (getComputedStyle(up).overflow === "visible") continue;
      const box = up.getBoundingClientRect();
      [left, top, right, bottom] = [Math.max(left, box.left), Math.max(top, box.top), Math.min(right, box.right), Math.min(bottom, box.bottom)];
    }
    [left, top, right, bottom] = [Math.max(left, 0), Math.max(top, 0), Math.min(right, width), Math.min(bottom, height)];
    return { width: right - left, height: bottom - top };
  };
  const shown = (el) => el.checkVisibility({ visibilityProperty: true }) && (everything || (visible(el).width > 2 && visible(el).height > 2));

  if (only.includes("sideways")) {
    if (document.documentElement.scrollWidth > width) found.add(`the page is ${document.documentElement.scrollWidth}px wide on a ${width}px screen`);
    const boxes = root.querySelectorAll(".page, .feed, .talk, .front, .contents, .lesson, .sheet, .drawer-body, .card, .example, .example-output, .bar, .dock, .editor .cm-scroller, .instrument");
    for (const box of boxes) {
      if (shown(box) && box.scrollWidth > box.clientWidth + 1 && getComputedStyle(box).overflowX !== "visible") found.add(`${name(box)} scrolls sideways by ${box.scrollWidth - box.clientWidth}px`);
    }
    for (const el of root.querySelectorAll(".lesson *, .feed *, .talk *, .home *, .sheet *")) {
      if (el.closest("svg, .table, .cm-editor, .sr, [data-scrolls]") || !shown(el)) continue;
      const { right, left } = el.getBoundingClientRect();
      const edge = el.closest(".page, .sheet").getBoundingClientRect();
      if (right > edge.right + 1 || left < edge.left - 1) found.add(`${name(el)} sticks out of its page`);
    }
  }

  if (only.includes("fingers")) {
    const small = matchMedia("(pointer: coarse)").matches ? 43.5 : 0;
    for (const el of root.querySelectorAll("button, input:not([type=radio], [type=file]), textarea, summary, .option")) {
      if (!shown(el)) continue;
      const rect = el.getBoundingClientRect();
      const seen = visible(el, rect);
      if (seen.width < rect.width - 1 || seen.height < rect.height - 1) continue; // half scrolled away
      const more = getComputedStyle(el, "::after");
      const [x, y] = more.content !== "none" && more.position === "absolute"
        ? [Math.max(0, -parseFloat(more.left)), Math.max(0, -parseFloat(more.top))] : [0, 0];
      if (rect.width + 2 * x < small || rect.height + 2 * y < small) found.add(`${name(el)} is ${Math.round(rect.width + 2 * x)}×${Math.round(rect.height + 2 * y)}px to a finger`);
    }
  }

  const texts = [];
  if (["small", "faint", "markdown"].some((c) => only.includes(c))) {
    const walk = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    for (let node = walk.nextNode(); node; node = walk.nextNode()) {
      const el = node.parentElement;
      if (node.data.trim() && !el.closest("style, script, .sr") && shown(el)) texts.push([el, node.data]);
    }
  }
  if (only.includes("small")) {
    for (const [el] of texts) {
      const size = parseFloat(getComputedStyle(el).fontSize);
      if (size < 12.9) found.add(`${name(el)} is ${size}px text`);
    }
  }
  if (only.includes("markdown")) {
    for (const [el, text] of texts) {
      if (!el.closest("code, pre, .cm-editor, .turn-user, .out") && /\*\*|```|\]\(|(^|\s)`|<\/?\w+>/.test(text)) found.add(`Markdown shows through in "${text.trim().slice(0, 80)}"`);
    }
  }

  if (only.includes("faint")) {
    const canvas = new OffscreenCanvas(1, 1).getContext("2d", { willReadFrequently: true });
    const cache = new Map();
    /** Any CSS color as [r, g, b, a], 0 to 255 and 0 to 1. */
    const color = (css) => {
      if (!cache.has(css)) {
        canvas.clearRect(0, 0, 1, 1);
        canvas.fillStyle = css;
        canvas.fillRect(0, 0, 1, 1);
        const [r, g, b, a] = canvas.getImageData(0, 0, 1, 1).data;
        cache.set(css, [r, g, b, a / 255]);
      }
      return cache.get(css);
    };
    const over = ([r, g, b, a], below) => [r, g, b].map((v, i) => v * a + below[i] * (1 - a));
    const light = (rgb) => rgb.map((v) => v / 255).map((v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4))
      .reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0);
    for (const [el] of texts) {
      if (el.closest(":disabled, [data-locked=true], .cm-lineNumbers, [aria-hidden=true]")) continue;
      const style = getComputedStyle(el);
      const ink = color(el.closest("svg") ? style.fill : style.color).slice();
      const layers = [];
      let below = null;
      for (let up = el; up && !below; up = up.parentElement) {
        const s = getComputedStyle(up);
        if (s.backgroundImage !== "none") break; // drawn on: not for this check
        const [r, g, b, a] = color(s.backgroundColor);
        if (a === 1) below = [r, g, b];
        else if (a > 0) layers.unshift([r, g, b, a]);
        ink[3] *= Number(s.opacity);
      }
      if (!below) continue;
      for (const layer of layers) below = over(layer, below);
      const [a, b] = [light(over(ink, below)), light(below)].sort((x, y) => y - x);
      const ratio = (a + 0.05) / (b + 0.05);
      const size = parseFloat(style.fontSize);
      const large = size >= 24 || (size >= 18.66 && Number(style.fontWeight) >= 700);
      if (ratio < (large ? 3 : 4.5) - 0.05) found.add(`${name(el)} has a contrast of ${ratio.toFixed(2)}`);
    }
  }

  if (only.includes("stale")) {
    for (const editor of root.querySelectorAll(".cm-editor")) {
      const line = editor.querySelector(".cm-line");
      const number = [...editor.querySelectorAll(".cm-lineNumbers .cm-gutterElement")].find((el) => el.offsetHeight);
      if (!number || !shown(line)) continue;
      const off = number.getBoundingClientRect().top - line.getBoundingClientRect().top;
      if (Math.abs(off) > 1) found.add(`the line numbers are ${off}px below their lines`);
    }
    const page = root.querySelector(".page:has(.track)");
    if (page && shown(page) && !page.scrollTop) {
      const now = page.querySelector(".track [data-now]")?.dataset.stage;
      if (now !== "read") found.add(`the lesson is at its top, but marked as "${now}"`);
    }
  }
  return [...found];
}
