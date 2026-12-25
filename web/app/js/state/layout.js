// How the page lies on the phone. Four poses, one set of pages:
//
//   fold   the outer screen: one page at a time and a dock
//   rail   the outer screen on its side: the dock becomes a rail
//   book   open, hinge upright: reading on the left page, code on the right
//   stand  open, hinge across: reading on top, code and controls below
//
// Opening or closing the phone changes only which pages show. Each stays where
// it was, with its scroll position, cursor and half-typed answer.
import { computed, signal } from "../../vendor/ui.js";
import { remembered } from "./device.js";

/** Nothing you tap sits closer to the hinge than half of this. */
export const GUTTER = 40;

const TOUCH = window.matchMedia("(pointer: coarse)");

function hinge() {
  const segments = window.viewport?.segments ?? window.visualViewport?.segments;
  if (segments?.length !== 2) return null;
  const [a, b] = segments;
  return b.left >= a.right
    ? { pose: "book", at: (a.right + b.left) / 2 }
    : { pose: "stand", at: (a.bottom + b.top) / 2 };
}

function measure() {
  const { innerWidth: width, innerHeight: height } = window;
  const style = getComputedStyle(document.documentElement);
  const [top, right, bottom, left] = ["top", "right", "bottom", "left"].map((side) => parseFloat(style.getPropertyValue(`--inset-${side}`)) || 0);
  const [free, tall] = [width - left - right, height - top - bottom];
  const real = hinge();
  // Safari keeps the hinge to itself unless a flag is on, so go by shape. The
  // hinge is halfway across the screen; on an upright page it is a little
  // above the middle, since the bars at the top belong to the screen too.
  // In the Claude app they lie over the page, so it is the whole screen.
  const pose = real?.pose
    ?? (free >= 820 && free > 1.15 * tall ? "book"
      : free >= 600 && tall >= 620 ? "stand"
        : tall < 430 && free >= 540 ? "rail" : "fold");
  const whole = top > 0;
  const at = real?.at ?? (pose === "book" ? width / 2 : height * (whole ? 0.5 : 0.46));
  return { pose, width, height, whole, hinge: at };
}

export const screen = signal(measure());
export const pose = computed(() => screen.value.pose);
export const touch = signal(TOUCH.matches);

/** A text field in the code page has the keyboard. */
export const typing = signal(false);
/** Where the keyboard starts, if the browser says so. */
const seen = signal(null);

const update = () => {
  const next = measure();
  const last = screen.peek();
  // A page made shorter by the keyboard is still the same pose.
  if (typing.peek() && next.width === last.width && next.height < last.height - 120) {
    seen.value = next.height;
    return;
  }
  seen.value = null;
  if (Object.keys(next).some((key) => next[key] !== last[key])) screen.value = next;
};
window.addEventListener("resize", update);
// The event can come before the last size of an unfolding; this can't.
new ResizeObserver(() => requestAnimationFrame(update)).observe(document.documentElement);
window.viewport?.addEventListener?.("segmentschange", update);
navigator.devicePosture?.addEventListener("change", update);
TOUCH.addEventListener("change", () => (touch.value = TOUCH.matches));

// Which page shows. `reading` is the one that shares the open phone with the
// code; `coding` says which of the two a folded phone shows.

/** @type {import("../../vendor/ui.js").Signal<boolean>} */
export const home = remembered("home", true);
/** @type {import("../../vendor/ui.js").Signal<"lesson" | "output" | "tutor">} */
export const reading = remembered("reading", "lesson");
export const coding = remembered("coding", false);

export const single = computed(() => pose.value === "fold" || pose.value === "rail");
/** The pages on screen. */
export const visible = computed(() => {
  if (home.value) return new Set(["home"]);
  if (pose.value === "rail" && coding.value) return new Set(["code", "output"]);
  if (single.value) return new Set([coding.value ? "code" : reading.value]);
  return new Set([reading.value, "code"]);
});

/** @param {"home" | "lesson" | "code" | "output" | "tutor"} page */
export function go(page) {
  home.value = page === "home";
  if (page === "home") return;
  if (page === "code") coding.value = true;
  else {
    reading.value = page;
    coding.value = false;
  }
}

/** How many characters of output fit on a line, so that arrays print to that width. */
export const columns = computed(() => {
  const { pose, width } = screen.value;
  const page = pose === "book" ? split.value - 20 : pose !== "rail" ? width : (width - 68) * (coding.value ? 0.45 : 1);
  return Math.min(100, Math.max(28, Math.floor((page - 72) / LETTER)));
});
const LETTER = 7.25; // of the output's 14.5px type, in px

// The line between the two halves of an open phone. It starts on the hinge and
// can be dragged; each pose remembers its own.

const splits = remembered("splits", {});
export const split = computed(() => {
  const { pose, hinge, width, height } = screen.value;
  const whole = pose === "book" ? width : height;
  const kept = splits.value[pose];
  return kept ? Math.round(Math.min(0.75, Math.max(0.25, kept)) * whole) : hinge;
});
/** @param {number | null} at in px; null puts it back on the hinge */
export function setSplit(at) {
  const { pose, width, height } = screen.peek();
  const { [pose]: _, ...rest } = splits.peek();
  splits.value = at === null ? rest : { ...rest, [pose]: at / (pose === "book" ? width : height) };
}

// Typing. iOS slides its keyboard over the page without telling a page in a
// frame, so the editor moves into the part that stays clear: the visual
// viewport where it says so, else a share of the height that fits the pose.
// That's a guess on the safe side, more so if there are bars above the page.
// The key row can be dragged down to sit right on the keyboard.

const KEYBOARD_TOP = { fold: 0.36, rail: 0.36, book: 0.37, stand: 0.54 };
const ON_WHOLE_SCREEN = { fold: 0.46, rail: 0.42, book: 0.39, stand: 0.54 };
const tops = remembered("keyboard", {});
window.visualViewport?.addEventListener("resize", () => {
  const { height, offsetTop } = window.visualViewport;
  seen.value = window.innerHeight - height > 120 ? height + offsetTop : null;
});
export const keyboardTop = computed(() => {
  const { pose, height, whole } = screen.value;
  return Math.round(seen.value ?? height * (tops.value[pose] ?? (whole ? ON_WHOLE_SCREEN : KEYBOARD_TOP)[pose]));
});
export function setKeyboardTop(at) {
  const { pose, height } = screen.peek();
  tops.value = { ...tops.peek(), [pose]: Math.min(0.95, Math.max(0.25, at / height)) };
}
/** Whether the key row still sits where it was guessed to fit. */
export const guessed = computed(() => seen.value === null && !tops.value[pose.value]);
export const moved = computed(() => Object.keys(tops.value).length > 0);
export const forgetKeyboard = () => (tops.value = {});
