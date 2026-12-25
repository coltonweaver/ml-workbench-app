// Line icons on a 24-unit grid, drawn for this page.
import { html } from "../../vendor/ui.js";

const LINES = {
  contents: "M4 6.500h.01M4 12h.01M4 17.500h.01M8.500 6.500H20M8.500 12H20M8.500 17.500H20",
  lesson: "M12 6.800C10 5.300 7.200 4.700 3.500 4.700v12.900c3.700 0 6.500.600 8.500 2.100 2-1.500 4.800-2.100 8.500-2.100V4.700c-3.700 0-6.500.600-8.500 2.100zM12 6.800v12.900",
  code: "M8 7l-5 5 5 5M16 7l5 5-5 5M13.700 4.500l-3.400 15",
  output: "M3 12.500h4l3-7.500 4 14 2.800-6.500H21",
  tutor: "M20.500 11.600a8 8 0 0 1-11.700 7.100L4 20l1.400-4.500A8 8 0 1 1 20.500 11.600z",
  lock: "M6 11h12v9H6zM8.500 11V8a3.500 3.500 0 0 1 7 0v3",
  check: "M5 12.700l4.600 4.600L19.200 7",
  cross: "M6.500 6.500l11 11M17.500 6.500l-11 11",
  right: "M9.500 5.500L16 12l-6.500 6.500",
  left: "M14.500 5.500L8 12l6.500 6.500",
  down: "M5.500 9.500L12 16l6.500-6.500",
  up: "M5.500 14.500L12 8l6.500 6.500",
  undo: "M8.500 6L4 10.500 8.500 15M4.500 10.500H14a5.500 5.500 0 0 1 0 11h-2",
  redo: "M15.500 6l4.500 4.500-4.500 4.500M19.500 10.500H10a5.500 5.500 0 0 0 0 11h2",
  again: "M5 12a7 7 0 1 0 2.400-5.300M7.600 3v3.900h3.900",
  save: "M12 4v11.500M7 11l5 5 5-5M5 20h14",
  add: "M12 5v14M5 12h14",
  minus: "M5 12h14",
  trash: "M5 7h14M9.500 7V4.500h5V7M7 7l.8 12.500h8.400L17 7M10.500 10.500v5.500M13.500 10.500v5.500",
  edit: "M14.500 5.500l4 4L8.500 19.500H4.500v-4zM12.500 7.500l4 4",
  wide: "M14 4.500h5.500V10M19.500 4.500L13 11M10 19.500H4.500V14M4.500 19.500L11 13",
  hide: "M3.500 5h17v9.500h-17zM7 8.300h.01M10.300 8.300h.01M13.700 8.300h.01M17 8.300h.01M8.500 11.500h7M9 17.500l3 3 3-3",
  file: "M6.500 3.500h7l4 4v13h-11zM13 3.500V8h4.500",
  pin: "M9 4h6M10 4v6l-3 3.500h10L14 10V4M12 13.500V20",
};
const FILLED = {
  play: "M8.200 5.200v13.600L19 12z",
  stop: "M7 7h10v10H7z",
  pause: "M8 6h2.500v12H8zM13.500 6H16v12h-2.500z",
  more: "M5 10.300a1.700 1.700 0 1 0 0 3.400 1.700 1.700 0 0 0 0-3.400zM12 10.300a1.700 1.700 0 1 0 0 3.400 1.700 1.700 0 0 0 0-3.400zM19 10.300a1.700 1.700 0 1 0 0 3.400 1.700 1.700 0 0 0 0-3.400z",
};

/** @param {{ name: keyof LINES | keyof FILLED, size?: number }} props */
export function Icon({ name, size = 22 }) {
  const line = LINES[name];
  return html`<svg class="icon" width=${size} height=${size} viewBox="0 0 24 24" aria-hidden="true">
    ${line
      ? html`<path d=${line} fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" />`
      : html`<path d=${FILLED[name]} fill="currentColor" stroke="currentColor" stroke-width="1.2" stroke-linejoin="round" />`}
  </svg>`;
}

/** The app's mark: a ball at the bottom of a valley, where every lesson is headed. */
export function Mark({ size = 28 }) {
  return html`<svg class="mark" width=${size} height=${size} viewBox="0 0 32 32" aria-hidden="true">
    <path d="M4 5.500C5.800 17.500 9.800 27 16 27S26.200 17.500 28 5.500" fill="none" stroke="currentColor" stroke-width="2.600" stroke-linecap="round" />
    <circle cx="16" cy="20.400" r="4.200" fill="var(--accent)" />
  </svg>`;
}
