// A lesson passed.
import { html, useEffect, useRef } from "../../vendor/ui.js";
import { celebrating } from "../state/workbench.js";

const PIECES = 90;
const SECONDS = 2.6;

export function Confetti() {
  const canvas = useRef();
  const on = celebrating.value;
  useEffect(() => {
    if (!on) return undefined;
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      celebrating.value = false;
      return undefined;
    }
    const { width, height } = canvas.current.getBoundingClientRect();
    const scale = Math.min(2, window.devicePixelRatio);
    canvas.current.width = width * scale;
    canvas.current.height = height * scale;
    const pen = canvas.current.getContext("2d");
    const style = getComputedStyle(canvas.current);
    const colors = ["--accent", "--blue", "--check", "--explain", "--predict"].map((name) => style.getPropertyValue(name));
    const pieces = Array.from({ length: PIECES }, (_, i) => ({
      x: width * (0.2 + 0.6 * Math.random()), y: -20 - 60 * Math.random(),
      dx: 90 * (Math.random() - 0.5), dy: height * (0.35 + 0.35 * Math.random()),
      size: 5 + 5 * Math.random(), turn: 6 * Math.random(), spin: 5 * (Math.random() - 0.5), color: colors[i % colors.length],
    }));
    let frame = 0;
    let began = null;
    const draw = (now) => {
      began ??= now;
      const t = (now - began) / 1000;
      pen.setTransform(scale, 0, 0, scale, 0, 0);
      pen.clearRect(0, 0, width, height);
      pen.globalAlpha = Math.min(1, Math.max(0, (SECONDS - t) * 2));
      for (const p of pieces) {
        pen.save();
        pen.translate(p.x + p.dx * t + 14 * Math.sin(3 * t + p.turn), p.y + p.dy * t);
        pen.rotate(p.turn + p.spin * t);
        pen.fillStyle = p.color;
        pen.fillRect(-p.size / 2, -p.size / 3, p.size, p.size / 1.6);
        pen.restore();
      }
      if (t < SECONDS) frame = requestAnimationFrame(draw);
      else celebrating.value = false;
    };
    frame = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(frame);
  }, [on]);
  return on ? html`<canvas class="confetti" ref=${canvas} aria-hidden="true" />` : null;
}
