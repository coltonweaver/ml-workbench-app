// Times in the format of the Mac app's progress.json: 2026-12-25T09:30:00-0800.

/** @param {Date} [date] */
export function stamp(date = new Date()) {
  const two = (n) => String(Math.floor(Math.abs(n))).padStart(2, "0");
  const offset = -date.getTimezoneOffset();
  return `${date.getFullYear()}-${two(date.getMonth() + 1)}-${two(date.getDate())}` +
    `T${two(date.getHours())}:${two(date.getMinutes())}:${two(date.getSeconds())}` +
    `${offset < 0 ? "-" : "+"}${two(offset / 60)}${two(offset % 60)}`;
}

/** @returns {number | null} milliseconds, or null for anything else than a stamp */
export function parseStamp(text) {
  const m = /^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:Z|([+-]\d\d):?(\d\d))$/.exec(text ?? "");
  if (!m) return null;
  const ms = Date.parse(m[1] + (m[2] ? `${m[2]}:${m[3]}` : "Z"));
  return Number.isNaN(ms) ? null : ms;
}
