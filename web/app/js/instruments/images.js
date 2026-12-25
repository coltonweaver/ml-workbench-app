import { html, useEffect, useRef, useState } from "../../vendor/ui.js";
import { format } from "./kit.js";

/** One image, a canvas pixel for each of its own. */
function Picture({ image, size }) {
  const canvas = useRef();
  const { width, height, channels, pixels } = image;
  useEffect(() => {
    const element = canvas.current;
    element.width = width;
    element.height = height;
    const bytes = Uint8Array.fromBase64?.(pixels) ?? Uint8Array.from(atob(pixels), (c) => c.charCodeAt(0));
    const context = element.getContext("2d");
    const out = context.createImageData(width, height);
    for (let i = 0; i < width * height; i++) {
      for (let c = 0; c < 3; c++) out.data[4 * i + c] = bytes[channels * i + (channels === 3 ? c : 0)];
      out.data[4 * i + 3] = 255;
    }
    context.putImageData(out, 0, 0);
  }, [image]);
  return html`<canvas class="cells" ref=${canvas} style=${`width:${size}px;height:${Math.round((size * height) / width)}px`} role="img" aria-label=${image.label ?? "image"} />`;
}

const SIZES = [["Small", 60], ["Medium", 98], ["Large", 150]];

export function Images({ data }) {
  const { images } = data;
  const [size, setSize] = useState(images.length > 24 ? 0 : 1);
  const [open, setOpen] = useState(null);
  const image = open === null ? null : images[open];
  return html`
    <div class="images" style=${`--size:${SIZES[size][1]}px`}>${images.map((each, i) => html`<button type="button" key=${i} aria-pressed=${i === open} onClick=${() => setOpen(i === open ? null : i)}>
      <${Picture} image=${each} size=${SIZES[size][1]} />${each.label !== null && html`<span>${each.label}</span>`}</button>`)}</div>
    ${image && html`<div class="image-open"><${Picture} image=${image} size=${Math.max(160, Math.min(256, 8 * image.width))} />
      <p class="note">${image.label !== null && html`<b>${image.label}</b><br />`}${image.width} × ${image.height}${image.channels === 3 ? ", color" : ""}<br />values ${format(image.range[0])} to ${format(image.range[1])}</p></div>`}
    <div class="choices" role="group" aria-label="Size">${SIZES.map(([name], i) => html`<button type="button" class="button small" aria-pressed=${i === size} onClick=${() => setSize(i)}>${name}</button>`)}</div>`;
}
