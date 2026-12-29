// Small helpers for the pictures: a canvas in CSS pixels, the theme's colors, axis ticks, numbers,
// the tooltip and saving files.

/** Size a canvas to its box at the screen's resolution. Returns { ctx, w, h } in CSS pixels. */
export function fit(canvas, w, h, scale = Math.min(window.devicePixelRatio || 1, 3)) {
  canvas.width = Math.max(1, Math.round(w * scale));
  canvas.height = Math.max(1, Math.round(h * scale));
  const ctx = canvas.getContext("2d");
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h, scale };
}

/** The theme's colors, from the page's CSS variables. */
export function theme() {
  const s = getComputedStyle(document.documentElement);
  const v = (n) => s.getPropertyValue(n).trim();
  return {
    card: v("--card"), text: v("--text"), muted: v("--muted"), faint: v("--faint"), line: v("--line"), soft: v("--line-soft"),
    accent: v("--accent"), well: v("--well"), rest: v("--rest"), edge: v("--edge"), halo: v("--halo"), x: v("--x"), y: v("--y"), z: v("--z"), font: v("--font") || "sans-serif",
  };
}

// ── axes and numbers ──

/** Round ticks over [lo, hi], about n of them. */
export function ticks(lo, hi, n) {
  const raw = Math.max(hi - lo, 1e-30) / n;
  const p = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * p).find((s) => s >= raw * 0.999) || raw;
  const out = [];
  for (let k = Math.ceil(lo / step - 1e-9); k * step <= hi * (1 + 1e-9); k++) out.push(+(k * step).toPrecision(10));
  return out;
}

/** The next round number at or above v. */
export function roundUp(v) {
  const p = 10 ** Math.floor(Math.log10(v));
  return ([1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find((m) => m * p >= v * 0.9999) || 10) * p;
}

const SUP = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
/** A number with `d` figures: 0.0123, 12.3, 1.2 × 10⁻⁵. */
export function num(v, d = 3) {
  if (!Number.isFinite(v)) return "none";
  if (v === 0) return "0";
  const e = Math.floor(Math.log10(Math.abs(v)) + 1e-9);
  if (e < -3 || e > 5) return `${(v / 10 ** e).toPrecision(Math.max(1, d - 1)).replace(/\.0+$/, "")} × 10${String(e).split("").map((c) => SUP[c]).join("")}`;
  return String(+v.toPrecision(d));
}
export const pct = (v) => (v >= 0.0995 ? `${(100 * v).toFixed(0)} %` : v >= 0.00095 ? `${(100 * v).toFixed(1)} %` : v > 0 ? "< 0.1 %" : "0 %");

// ── the tooltip: one for the page ──

/** Show the tooltip at the pointer: `rows` [[label, value], …], `title` above them. */
export function tip(ev, title, rows) {
  const el = document.getElementById("tip");
  const parts = [];
  if (title) { const t = document.createElement("b"); t.textContent = title; parts.push(t); }
  for (const [label, value] of rows) {
    const r = document.createElement("div");
    const v = document.createElement("strong"), l = document.createElement("span");
    v.textContent = value; l.textContent = label;
    r.append(l, v);
    parts.push(r);
  }
  el.replaceChildren(...parts);
  el.hidden = false;
  const b = el.getBoundingClientRect();
  let x = ev.clientX + 16, y = ev.clientY + 16;
  if (x + b.width > innerWidth - 8) x = ev.clientX - b.width - 12;
  if (y + b.height > innerHeight - 8) y = ev.clientY - b.height - 12;
  el.style.transform = `translate(${Math.round(Math.max(4, x))}px, ${Math.round(Math.max(4, y))}px)`;
}
export function noTip() { document.getElementById("tip").hidden = true; }

/** Every element with data-tip shows it while pointed at or focused. */
export function wireTips() {
  let on = null;
  // (data-rows: a small table, as tip() takes it, data-tip above it)
  const show = (el) => {
    on = el;
    const b = el.getBoundingClientRect(), rows = JSON.parse(el.dataset.rows ?? "[]");
    tip({ clientX: b.left - 4, clientY: b.bottom - 8 }, rows.length ? el.dataset.tip : "", rows);
    if (!rows.length) document.getElementById("tip").textContent = el.dataset.tip;
    place(b.left, b.bottom, b.top);
  };
  const place = (x, y, top) => { const el = document.getElementById("tip"), b = el.getBoundingClientRect(); el.style.transform = `translate(${Math.round(Math.max(8, Math.min(innerWidth - b.width - 8, x)))}px, ${Math.round(y > 0.75 * innerHeight ? top - b.height - 8 : y + 8)}px)`; };
  document.addEventListener("pointerover", (e) => { const el = e.target.closest?.("[data-tip]"); if (el === on) return; if (on) { on = null; noTip(); } if (el) show(el); });
  document.addEventListener("focusin", (e) => { const el = e.target.closest?.(".info[data-tip]"); if (el) show(el); });
  document.addEventListener("focusout", () => { if (on) { on = null; noTip(); } });
  document.addEventListener("pointerdown", () => { if (on) { on = null; noTip(); } });
}

/** Hand bytes to the browser as a file to save. */
export function download(name, bytes, type = "application/octet-stream") {
  const url = URL.createObjectURL(bytes instanceof Blob ? bytes : new Blob([bytes], { type }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
