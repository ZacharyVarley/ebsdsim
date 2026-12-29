// The backscattered electrons (the engine's electrons()): energy loss, depth and direction. One figure
// shares its axes: the map of energy loss (across) against depth (down), the energy spectrum above it and
// the depth profile beside it. Every number is the engine's; this interpolates between its nodes to draw.

import { fit, theme, ticks, roundUp, num, pct, tip, noTip, download } from "./plot.js";
import { colors, css } from "./colormaps.js";

export const KINDS = { elastic: "last elastic", thermal_no_loss: "last thermal, no later loss", thermal: "last thermal", turning: "maximum" };
const RANGES = { all: "all energies", "2k": "energy loss below 2 keV", "2pct": "energy loss below 2 %" };
const TINY = 1e-300;
// the map's color goes with this power of the density, so that its weak parts stay visible
const POWER = 0.4;
const sum = (a) => { let s = 0; for (const v of a) s += v; return s; };

/** Position of x between the rising nodes: [index, fraction] (clamped to the ends). */
function between(nodes, x) {
  if (x <= nodes[0]) return [0, 0];
  let lo = 0, hi = nodes.length - 1;
  if (x >= nodes[hi]) return [hi - 1, 1];
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (nodes[m] <= x) lo = m; else hi = m; }
  return [lo, (x - nodes[lo]) / (nodes[hi] - nodes[lo])];
}

/** The same for an energy loss. The first node stands for the electrons that lost nothing, a peak
 *  of its own: it fills its cell and is not blended into the next. */
function atLoss(d, e) {
  if (e < d.loss_width_ev[0]) return [0, 0];
  const [k, u] = between(d.loss_ev, e);
  return k ? [k, u] : [1, 0];
}

/** What the pictures need for one depth and one energy range. */
function select(d, kind, range) {
  const beam = 1000 * d.beam_kv;
  const lmax = range === "2k" ? Math.min(2000, beam) : range === "2pct" ? 0.02 * beam : beam;
  const G = d.loss_ev.length;
  // the share of each node's cell that lies in the range
  const f = new Float64Array(G);
  let at = 0;
  for (let k = 0; k < G; k++) { const w = d.loss_width_ev[k]; f[k] = Math.max(0, Math.min(1, (lmax - at) / w)); at += w; }
  // electrons per node, and per eV
  const nc = d.cos.length, na = d.azimuth_deg.length;
  const exitW = new Float64Array(nc * na);
  for (let c = 0; c < nc; c++) for (let a = 0; a < na; a++) exitW[c * na + a] = d.cos_weight[c] * 2 * Math.PI / na;
  const node = d.exit.map((r) => { let s = 0; for (let i = 0; i < r.length; i++) s += r[i] * exitW[i]; return s; });
  const perEv = node.map((v, k) => v / d.loss_width_ev[k]);
  const total = sum(node.map((v, k) => v * f[k]));
  const polar = new Float64Array(nc * na);
  for (let k = 0; k < G; k++) if (f[k]) for (let i = 0; i < polar.length; i++) polar[i] += f[k] * d.exit[k][i];
  const s = { lmax, node, perEv, total, back: sum(node), polar, specMax: Math.max(...perEv.slice(1).filter((_, k) => d.loss_ev[k + 1] <= lmax), 1e-12) };
  const D = d.depth[kind];
  if (!D) return s;
  const n = D.z_nm.length;
  // log of the density per eV and nm at the nodes (straight lines in it: the profiles are near exponentials)
  const lg = D.density.map((r, k) => Float64Array.from(r, (v, j) => Math.log(Math.max(v / d.loss_width_ev[k] / D.dz_nm[j], TINY))));
  const each = new Float64Array(n);
  for (let k = 0; k < G; k++) if (f[k]) for (let j = 0; j < n; j++) each[j] += f[k] * D.density[k][j];
  const all = sum(each);
  let cum = 0, z98 = D.z_nm[n - 1], edge = 0;
  const cumAt = [0], cumZ = [0];
  for (let j = 0; j < n; j++) {
    edge += D.dz_nm[j];
    const next = cum + each[j];
    if (cum < 0.97 * all && next >= 0.97 * all) z98 = edge - D.dz_nm[j] * (1 - (0.97 * all - cum) / each[j]);
    cum = next;
    cumAt.push(cum / all); cumZ.push(edge);
  }
  s.depth = { z: D.z_nm, lg, prof: Float64Array.from(each, (v, j) => v / D.dz_nm[j]), mean: sum(Array.from(each, (v, j) => v * D.z_nm[j])) / all, zmax: roundUp(z98), cumAt, cumZ, all };
  return s;
}

const depthAt = (S, d, loss, z) => {
  const [k, u] = atLoss(d, loss), [j, v] = between(S.depth.z, z), L = S.depth.lg;
  return Math.exp((1 - u) * ((1 - v) * L[k][j] + v * L[k][j + 1]) + u * ((1 - v) * L[k + 1][j] + v * L[k + 1][j + 1]));
};
const lineAt = (nodes, vals, x) => { const [k, u] = between(nodes, x); return (1 - u) * vals[k] + u * vals[k + 1]; };
const profAt = (S, z) => { const [j, v] = between(S.depth.z, z), p = S.depth.prof; return Math.exp((1 - v) * Math.log(Math.max(p[j], TINY)) + v * Math.log(Math.max(p[j + 1], TINY))); };

// ── the joint figure ──

/** Draw it into a w × h box at the context's origin; returns the plot boxes for the pointer. */
function drawJoint(ctx, w, h, d, S, t, map, scale) {
  const small = w < 620;
  const left = 66, bottom = 50, gap = 22, top = 30;
  const pw = Math.max(small ? 90 : 150, Math.min(240, 0.2 * w)), sh = Math.max(80, Math.min(210, 0.24 * h));
  const m = { x0: left, x1: w - pw - gap - 14, y0: top + sh + gap, y1: h - bottom };
  const sp = { x0: m.x0, x1: m.x1, y0: top, y1: top + sh };
  const pr = { x0: m.x1 + gap, x1: w - 14, y0: m.y0, y1: m.y1 };
  const inEv = S.lmax < 1000;
  const X = (ev) => m.x0 + (ev / S.lmax) * (m.x1 - m.x0);
  const text = (s, x, y, { align = "left", color = t.muted, size = 14, weight = 400 } = {}) => {
    ctx.font = `${weight} ${size}px ${t.font}`; ctx.fillStyle = color; ctx.textAlign = align; ctx.fillText(s, x, y);
  };
  const upright = (s, x, y) => { ctx.save(); ctx.translate(x, y); ctx.rotate(-Math.PI / 2); text(s, 0, 0, { align: "center" }); ctx.restore(); };
  const line = (x0, y0, x1, y1, color, width = 1, dash = []) => {
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash); ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke(); ctx.setLineDash([]);
  };
  const crisp = (v) => Math.round(v) + 0.5;
  ctx.textBaseline = "alphabetic";

  // the spectrum, above
  const smax = 1.12 * S.specMax;
  const SY = (v) => sp.y1 - Math.min(1, v / smax) * (sp.y1 - sp.y0);
  text("Energy spectrum", sp.x0, 16, { color: t.text, weight: 600, size: 15 });
  for (const v of ticks(0, smax * 1000, sh > 130 ? 4 : 2)) {
    const y = crisp(SY(v / 1000));
    line(sp.x0, y, sp.x1, y, v ? t.soft : t.line);
    text(String(v), sp.x0 - 8, y + 4.5, { align: "right", size: 13 });
  }
  upright("Yield / keV", 14, (sp.y0 + sp.y1) / 2);
  ctx.save();
  ctx.beginPath(); ctx.rect(sp.x0, sp.y0 - 2, sp.x1 - sp.x0, sp.y1 - sp.y0 + 3); ctx.clip();
  const w0 = d.loss_width_ev[0];
  const path = () => {
    ctx.beginPath();
    ctx.moveTo(X(w0), SY(S.perEv[1]));
    for (let k = 1; k < d.loss_ev.length; k++) { ctx.lineTo(X(d.loss_ev[k]), SY(S.perEv[k])); if (d.loss_ev[k] > S.lmax) break; }
  };
  path(); ctx.lineTo(X(Math.max(d.loss_ev.at(-1), S.lmax)), sp.y1); ctx.lineTo(X(w0), sp.y1); ctx.closePath();
  ctx.globalAlpha = 0.16; ctx.fillStyle = t.accent; ctx.fill(); ctx.globalAlpha = 1;
  path(); ctx.strokeStyle = t.accent; ctx.lineWidth = 2; ctx.lineJoin = "round"; ctx.stroke();
  // the zero-loss peak: far above the rest, cut at the top and named
  const spike = Math.max(2.5, X(w0) - X(0));
  ctx.fillStyle = t.accent; ctx.fillRect(X(0), SY(S.perEv[0]), spike, sp.y1 - SY(S.perEv[0]));
  ctx.restore();
  if (S.perEv[0] > smax) {
    ctx.strokeStyle = t.card; ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.moveTo(X(0) - 3, sp.y0 + 12); ctx.lineTo(X(0) + spike + 3, sp.y0 + 7); ctx.stroke();
    text(`Zero loss: ${pct(S.node[0] / S.back)}`, X(0) + spike + 9, sp.y0 + 13);
  }
  line(sp.x0, crisp(sp.y1), sp.x1, crisp(sp.y1), t.line);

  const box = { m, sp, pr, X, inv: (x) => ((x - m.x0) / (m.x1 - m.x0)) * S.lmax, smax };
  const P = S.depth;
  if (!P) return box;
  // the map
  const k = Math.min(scale, 1.5);
  const iw = Math.max(2, Math.round((m.x1 - m.x0) * k)), ih = Math.max(2, Math.round((m.y1 - m.y0) * k));
  const img = new ImageData(iw, ih);
  const R = colors(map);
  const zs = Array.from({ length: ih }, (_, r) => between(P.z, ((r + 0.5) / ih) * P.zmax));
  const n = P.z.length;
  // (the zero-loss column is far above the rest and would flatten it: the scale leaves it out)
  let top1 = -Infinity;
  for (let g = 1; g < d.loss_ev.length; g++) if (g === 1 || d.loss_ev[g] <= S.lmax) for (let j = 0; j < n; j++) if (P.z[j] <= P.zmax) top1 = Math.max(top1, P.lg[g][j]);
  const col = new Float64Array(n), end = sum(d.loss_width_ev);
  for (let x = 0; x < iw; x++) {
    const e = ((x + 0.5) / iw) * S.lmax, [g, u] = atLoss(d, Math.min(e, end));
    for (let j = 0; j < n; j++) col[j] = (1 - u) * P.lg[g][j] + u * P.lg[g + 1][j] - top1;
    for (let y = 0; y < ih; y++) {
      const [j, v] = zs[y];
      const q = e > end ? 0 : 3 * Math.round(255 * Math.min(1, Math.exp(POWER * ((1 - v) * col[j] + v * col[j + 1])))), o = 4 * (y * iw + x);
      img.data[o] = R[q]; img.data[o + 1] = R[q + 1]; img.data[o + 2] = R[q + 2]; img.data[o + 3] = 255;
    }
  }
  const off = new OffscreenCanvas(iw, ih);
  off.getContext("2d").putImageData(img, 0, 0);
  ctx.drawImage(off, m.x0, m.y0, m.x1 - m.x0, m.y1 - m.y0);
  const Y = (z) => m.y0 + (z / P.zmax) * (m.y1 - m.y0);
  for (const z of ticks(0, P.zmax, Math.max(3, Math.min(8, (m.y1 - m.y0) / 70)))) {
    text(String(z), m.x0 - 8, Y(z) + 4.5, { align: "right", size: 13 });
    line(pr.x0, crisp(Y(z)), pr.x1, crisp(Y(z)), z ? t.soft : t.line);
  }
  const u = inEv ? 1 : 1000;
  for (const e of ticks(0, S.lmax / u, Math.max(3, Math.min(10, (m.x1 - m.x0) / 90)))) {
    const x = X(e * u);
    text(String(e), x, m.y1 + 19, { align: "center", size: 13 });
    line(crisp(x), m.y1, crisp(x), m.y1 + 4, t.line);
  }
  text(`Energy loss, ${inEv ? "eV" : "keV"}`, (m.x0 + m.x1) / 2, h - 9, { align: "center" });
  upright("Depth, nm", 14, (m.y0 + m.y1) / 2);

  // the depth profile, beside it
  const pmax = 1.08 * Math.max(...P.prof);
  const PX = (v) => pr.x0 + (v / pmax) * (pr.x1 - pr.x0);
  const pts = Array.from({ length: 200 }, (_, i) => { const z = (i / 199) * P.zmax; return [PX(profAt(S, z)), Y(z)]; });
  ctx.beginPath(); ctx.moveTo(pr.x0, m.y0); for (const p of pts) ctx.lineTo(...p); ctx.lineTo(pr.x0, m.y1); ctx.closePath();
  ctx.globalAlpha = 0.16; ctx.fillStyle = t.accent; ctx.fill(); ctx.globalAlpha = 1;
  ctx.beginPath(); pts.forEach((p, i) => (i ? ctx.lineTo(...p) : ctx.moveTo(...p))); ctx.strokeStyle = t.accent; ctx.lineWidth = 2; ctx.stroke();
  line(crisp(pr.x0), pr.y0, crisp(pr.x0), pr.y1, t.line);
  for (const v of ticks(0, pmax, small ? 1 : 2)) text(num(v), PX(v), pr.y1 + 19, { align: v ? "center" : "left", size: 13 });
  text("Yield / nm", (pr.x0 + pr.x1) / 2, h - 9, { align: "center" });
  // the mean depth, across both
  const ym = Y(P.mean);
  if (P.mean < P.zmax) {
    line(m.x0, crisp(ym), m.x1, crisp(ym), "rgba(255,255,255,.65)", 1.5, [6, 4]);
    line(pr.x0, crisp(ym), pr.x1, crisp(ym), t.muted, 1.5, [6, 4]);
    text(`Mean ${num(P.mean)} nm`, pr.x1, ym - 7, { align: "right", color: t.text, weight: 600 });
  }
  if (pr.x1 - pr.x0 > 100) text("Depth profile", pr.x0, pr.y0 - 9, { color: t.text, weight: 600, size: 15 });
  // the scale of the map, in the free corner
  const vmax = Math.exp(top1);
  if (!small) {
    const bw = pr.x1 - pr.x0, by = sp.y0 + 8;
    text("Yield / (keV nm)", pr.x0, 16);
    const g = ctx.createLinearGradient(pr.x0, 0, pr.x1, 0);
    for (let i = 0; i <= 24; i++) g.addColorStop(i / 24, css(map, i / 24));
    ctx.fillStyle = g; ctx.fillRect(pr.x0, by, bw, 12);
    const peak = vmax * 1000, p10 = 10 ** Math.floor(Math.log10(peak));
    let last = -99;
    for (const v of [0, p10 / 100, p10 / 10, p10 / 2, p10, 2 * p10, 5 * p10]) {
      const x = pr.x0 + (v / peak) ** POWER * bw;
      if (x - last < 46 || x > pr.x1 - 12) continue;
      line(crisp(x), by + 12, crisp(x), by + 16, t.muted);
      text(num(v, 2), x, by + 31, { align: v ? "center" : "left", size: 13 });
      last = x;
    }
  }
  return { ...box, Y, zInv: (y) => ((y - m.y0) / (m.y1 - m.y0)) * P.zmax, PX, vmax };
}

// ── the exit directions ──

/** The hemisphere above the sample as an equal-area disc: the surface normal in the middle, the
 *  surface at the rim, forward (azimuth 0) to the right; mirrored about the plane of incidence. */
function drawPolar(ctx, w, h, d, S, t, map, scale) {
  const text = (s, x, y, { align = "center", color = t.muted, size = 13, weight = 400, halo = false } = {}) => {
    ctx.font = `${weight} ${size}px ${t.font}`; ctx.textAlign = align;
    if (halo) { ctx.lineWidth = 3; ctx.lineJoin = "round"; ctx.strokeStyle = "rgba(0,0,0,.6)"; ctx.strokeText(s, x, y); ctx.lineWidth = 1; }
    ctx.fillStyle = color; ctx.fillText(s, x, y);
  };
  const foot = 48;
  const R = Math.max(40, Math.min((w - 2 * 66) / 2, (h - foot - 8) / 2));
  const cx = w / 2, cy = 4 + R;
  const nc = d.cos.length, na = d.azimuth_deg.length;
  const vmax = Math.max(...S.polar);
  const valueAt = (cos, az) => {
    const [c, u] = between(d.cos, cos), [a, v] = between(d.azimuth_deg, Math.abs(az));
    const q = (i, j) => S.polar[i * na + j];
    // (where hardly any electron leaves, the sum over angular terms can end just below zero)
    return Math.max(0, (1 - u) * ((1 - v) * q(c, a) + v * q(c, a + 1)) + u * ((1 - v) * q(c + 1, a) + v * q(c + 1, a + 1)));
  };
  // (radius r: 1 − cos θ = r², equal areas for equal solid angles)
  const dirAt = (x, y) => { const px = (x - cx) / R, py = (cy - y) / R, r2 = px * px + py * py; return r2 > 1 ? null : { cos: 1 - r2, az: Math.atan2(py, px) * 180 / Math.PI }; };
  const k = Math.min(scale, 2), n = Math.round(2 * R * k);
  const img = new ImageData(n, n), C = colors(map);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const px = (x + 0.5) / n * 2 - 1, py = 1 - (y + 0.5) / n * 2, r2 = px * px + py * py;
    const r = Math.sqrt(r2), edge = (1 - r) * n / 2;
    if (edge < -1) continue;
    const q = 3 * Math.round(255 * Math.min(1, valueAt(Math.max(0, 1 - r2), Math.atan2(py, px) * 180 / Math.PI) / vmax)), o = 4 * (y * n + x);
    img.data[o] = C[q]; img.data[o + 1] = C[q + 1]; img.data[o + 2] = C[q + 2]; img.data[o + 3] = 255 * Math.max(0, Math.min(1, edge + 0.5));
  }
  const off = new OffscreenCanvas(n, n);
  off.getContext("2d").putImageData(img, 0, 0);
  ctx.drawImage(off, cx - R, cy - R, 2 * R, 2 * R);
  ctx.lineWidth = 1;
  for (const deg of [30, 60]) {
    const r = R * Math.sqrt(1 - Math.cos(deg * Math.PI / 180));
    ctx.strokeStyle = "rgba(255,255,255,.35)"; ctx.beginPath(); ctx.arc(cx, cy, r, 0, 2 * Math.PI); ctx.stroke();
    text(`${deg}°`, cx, cy - r + 15, { color: "#fff", halo: true });
  }
  // the beam's source: opposite to forward, at the tilt from the normal
  const rb = R * Math.sqrt(1 - Math.cos(d.tilt_deg * Math.PI / 180));
  ctx.lineWidth = 4; ctx.strokeStyle = "rgba(0,0,0,.6)"; ctx.beginPath(); ctx.arc(cx - rb, cy, 5.5, 0, 2 * Math.PI); ctx.stroke();
  ctx.lineWidth = 2; ctx.strokeStyle = "#fff"; ctx.stroke();
  text("Beam", cx - R - 9, cy + 4, { align: "right", size: 14 });
  text("Forward", cx + R + 9, cy + 4, { align: "left", size: 14 });
  // the scale
  const bw = Math.min(2 * R, 220), bx = cx - bw / 2, by = cy + R + 13;
  const g = ctx.createLinearGradient(bx, 0, bx + bw, 0);
  for (let i = 0; i <= 24; i++) g.addColorStop(i / 24, css(map, i / 24));
  ctx.fillStyle = g; ctx.fillRect(bx, by, bw, 10);
  text("0", bx, by + 26, { align: "left" });
  text("Yield / sr", bx + bw / 2, by + 26, { size: 14 });
  text(num(vmax, 2), bx + bw, by + 26, { align: "right" });
  return { dirAt, valueAt };
}

// ── the view ──

const $ = (id) => document.getElementById(id);

export class ElectronsView {
  constructor() {
    this.d = null;
    this.kind = "elastic";
    this.range = "all";
    this.map = "viridis";
    this.used = "elastic";
    this.name = "";
    this.band = null; // an energy bin pointed at in the table
    this.memo = new Map();
    this.joint = $("el-joint");
    this.over = document.createElement("canvas");
    this.joint.append(this.over);
    $("el-depth").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b && !b.disabled) { this.kind = b.dataset.kind; this.draw(); } });
    $("el-range").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) { this.range = b.dataset.range; this.draw(); } });
    $("el-csv").addEventListener("click", () => this.saveCsv());
    $("el-png").addEventListener("click", () => this.savePng());
    this.joint.addEventListener("pointermove", (e) => this.hoverJoint(e));
    this.joint.addEventListener("pointerleave", () => { noTip(); this.cross(); });
    $("el-polar").addEventListener("pointermove", (e) => this.hoverPolar(e));
    $("el-polar").addEventListener("pointerleave", noTip);
    let wait = 0;
    const again = () => { cancelAnimationFrame(wait); wait = requestAnimationFrame(() => this.drawPictures()); };
    new ResizeObserver(again).observe(this.joint);
    new ResizeObserver(again).observe($("el-polar"));
  }

  /** New numbers: `d` electrons()'s, `name` the crystal's, `used` the depth the pattern takes. */
  show(d, name, used) {
    if (d !== this.d) { this.memo.clear(); this.d = d; }
    this.name = name;
    if (used !== this.used) { this.used = used; this.kind = d.depth[used] ? used : "thermal"; }
    this.draw();
  }

  /** The color map (colormaps.js MAPS). */
  setMap(name) { this.map = name; this.drawPictures(); }

  /** The numbers beside the pictures: [label, value]. */
  numbers() {
    const d = this.d, S = this.S;
    // (over all energies the engine gives it; for a part of them it comes from the map)
    const mean = (this.range === "all" && d.mean_depth_nm?.[this.kind]) || S.depth?.mean;
    return [
      ["Backscatter yield", num(d.electrons_back)],
      ["Yield, energy loss below 2 %", num(d.share_last2)],
      [`Mean depth, ${KINDS[this.kind]}`, S.depth ? `${num(mean)} nm` : "none"],
      ["Elastic mean free path", `${num(d.mean_free_path_nm.elastic)} nm`],
      ["Inelastic mean free path", `${num(d.mean_free_path_nm.loss)} nm`],
    ];
  }

  get S() {
    const key = `${this.kind}/${this.range}`;
    if (!this.memo.has(key)) this.memo.set(key, select(this.d, this.kind, this.range));
    return this.memo.get(key);
  }

  draw() {
    const d = this.d;
    if (!d) return;
    if (!d.depth[this.kind]) this.kind = "elastic";
    for (const b of $("el-depth").children) { b.setAttribute("aria-pressed", String(b.dataset.kind === this.kind)); b.disabled = !d.depth[b.dataset.kind]; }
    for (const b of $("el-range").children) b.setAttribute("aria-pressed", String(b.dataset.range === this.range));
    const body = document.createElement("tbody");
    body.append(...this.numbers().map(([label, value]) => {
      const r = document.createElement("tr"), l = document.createElement("th"), v = document.createElement("td");
      l.scope = "row"; l.textContent = label; v.textContent = value;
      r.append(l, v);
      return r;
    }));
    $("el-facts").replaceChildren(body);
    this.table();
    this.drawPictures();
  }

  drawPictures() {
    if (!this.d || !this.joint.offsetParent) return;
    const t = theme(), S = this.S;
    const first = this.joint.querySelector("canvas"), r = first.getBoundingClientRect(), w = Math.floor(r.width), h = Math.floor(r.height);
    if (w > 240 && h > 240) {
      const c = fit(first, w, h);
      this.box = drawJoint(c.ctx, w, h, this.d, S, t, this.map, c.scale);
      this.size = [w, h];
      this.cross();
    }
    const q = $("el-polar").getBoundingClientRect();
    if (q.width > 80 && q.height > 80) {
      const c = fit($("el-polar").querySelector("canvas"), q.width, q.height);
      this.polar = drawPolar(c.ctx, q.width, q.height, this.d, S, t, this.map, c.scale);
    }
  }

  /** The marks over the joint figure: the pointer's crosshair and the energy bin pointed at. */
  cross(x = null, y = null) {
    const b = this.box;
    if (!b) return;
    const [w, h] = this.size;
    const { ctx } = fit(this.over, w, h);
    const t = theme();
    if (this.band) {
      const x0 = b.X(Math.max(0, 1000 * (this.d.beam_kv - this.band.kv))), x1 = Math.min(b.m.x1, b.X(1000 * (this.d.beam_kv - this.band.kv_low)));
      if (x0 < b.m.x1) for (const [p, c] of [[b.sp, t.muted], [b.m, "#fff"]]) { ctx.strokeStyle = c; ctx.lineWidth = 1.5; ctx.strokeRect(Math.round(x0) + 0.5, p.y0 + 0.5, Math.round(x1 - x0), p.y1 - p.y0 - 1); }
    }
    const seg = (x0, y0, x1, y1, color) => { ctx.strokeStyle = color; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke(); };
    if (x !== null) { const q = Math.round(x) + 0.5; seg(q, b.sp.y0, q, b.sp.y1, t.muted); seg(q, b.m.y0, q, b.m.y1, "rgba(255,255,255,.75)"); }
    if (y !== null) { const q = Math.round(y) + 0.5; seg(b.m.x0, q, b.m.x1, q, "rgba(255,255,255,.75)"); seg(b.pr.x0, q, b.pr.x1, q, t.muted); }
  }

  hoverJoint(ev) {
    const b = this.box, d = this.d;
    if (!b || !d) return;
    const r = this.over.getBoundingClientRect();
    const x = ev.clientX - r.left, y = ev.clientY - r.top;
    const S = this.S;
    const inX = x >= b.m.x0 && x <= b.m.x1, inMapY = y >= b.m.y0 && y <= b.m.y1;
    const lossText = (e) => (e < 1000 ? `${Math.round(e)} eV` : `${(e / 1000).toFixed(2)} keV`);
    if (inX && inMapY && S.depth) {
      const e = b.inv(x), z = b.zInv(y);
      this.cross(x, y);
      tip(ev, "", [["Energy loss", lossText(e)], ["Energy", `${(d.beam_kv - e / 1000).toFixed(2)} keV`], ["Depth", `${num(z)} nm`], ["Yield / (keV nm)", num(1000 * depthAt(S, d, e, z))]]);
    } else if (inX && y >= b.sp.y0 - 4 && y <= b.sp.y1 + 4) {
      const e = b.inv(x);
      this.cross(x, null);
      if (e <= d.loss_width_ev[0]) tip(ev, "", [["Energy loss", `below ${d.loss_width_ev[0]} eV`], ["Yield", num(S.node[0])], ["Share", pct(S.node[0] / S.back)]]);
      else {
        let cum = 0, at = 0;
        for (let k = 0; k < S.node.length; k++) { const w = d.loss_width_ev[k]; cum += S.node[k] * Math.max(0, Math.min(1, (e - at) / w)); at += w; }
        tip(ev, "", [["Energy loss", lossText(e)], ["Yield / keV", num(1000 * lineAt(d.loss_ev, S.perEv, e))], ["Share below", pct(cum / S.back)]]);
      }
    } else if (S.depth && x >= b.pr.x0 && x <= b.pr.x1 && inMapY) {
      const z = b.zInv(y), P = S.depth;
      this.cross(null, y);
      tip(ev, "", [["Depth", `${num(z)} nm`], ["Yield / nm", num(profAt(S, z))], ["Share above", pct(lineAt(P.cumZ, P.cumAt, z))]]);
    } else { noTip(); this.cross(); }
  }

  hoverPolar(ev) {
    if (!this.polar) return;
    const r = $("el-polar").getBoundingClientRect();
    const q = this.polar.dirAt(ev.clientX - r.left, ev.clientY - r.top);
    if (!q) { noTip(); return; }
    tip(ev, "", [["Polar angle", `${(Math.acos(q.cos) * 180 / Math.PI).toFixed(0)}°`], ["Azimuth", `${Math.abs(q.az).toFixed(0)}°`], ["Yield / sr", num(this.polar.valueAt(q.cos, q.az))]]);
  }

  table() {
    const d = this.d, top = Math.max(...d.bins.map((b) => b.weight));
    const depths = (k) => { const v = d.bins.map((b) => b.escape_nm?.[k]), digits = Math.max(...v.map((x) => x ?? 0)) < 10 ? 2 : 1; return v.map((x) => (x == null ? "" : x.toFixed(digits))); };
    const ways = ["elastic", "thermal_no_loss", "thermal"].map((k) => [k, depths(k)]);
    const head = document.createElement("thead");
    head.innerHTML = `<tr><th></th><th class="w"></th><th></th><th colspan="2">Escape path, nm</th></tr><tr><th>keV</th><th class="w">Share</th><th data-k="elastic">elastic</th><th data-k="thermal_no_loss">no loss</th><th data-k="thermal">thermal</th></tr>`;
    for (const th of head.querySelectorAll("[data-k]")) {
      th.dataset.tip = `Mean path from the ${KINDS[th.dataset.k]} collision to the surface, along the exit direction, nm`;
      if (th.dataset.k === this.used) th.classList.add("used");
    }
    const body = document.createElement("tbody");
    body.append(...d.bins.map((b, i) => {
      const tr = document.createElement("tr");
      const td = (s, cls = "") => { const c = document.createElement("td"); c.textContent = s; if (cls) c.className = cls; tr.append(c); return c; };
      td(`${num(b.kv)} to ${num(b.kv_low)}`);
      const w = td("", "w");
      const bar = document.createElement("i"), val = document.createElement("span");
      bar.style.width = `${(50 * b.weight / top).toFixed(1)}%`;
      val.textContent = pct(b.weight);
      w.append(bar, val);
      for (const [k, v] of ways) td(v[i], this.used === k ? "used" : "");
      tr.addEventListener("pointerenter", () => { this.band = b; this.cross(); });
      tr.addEventListener("pointerleave", () => { this.band = null; this.cross(); });
      return tr;
    }));
    $("el-bins").replaceChildren(head, body);
  }

  fileName() { return `${(this.name || "crystal").replace(/[\\/:*?"<>|]/g, "_")}_${this.d.beam_kv}kV_electrons`; }

  /** Everything the pictures show, one value to a row. */
  saveCsv() {
    const d = this.d;
    if (!d) return;
    const f = (v) => (v === "" ? "" : String(+Number(v).toPrecision(7)));
    const out = [
      `# ebsdsim electrons: ${this.name}, beam ${d.beam_kv} kV, tilt ${d.tilt_deg} deg, band gap ${d.gap_ev} eV`,
      `# backscatter yield ${f(d.electrons_back)}, with an energy loss below 2 percent ${f(d.share_last2)}`,
      `# mean free path elastic ${f(d.mean_free_path_nm.elastic)} nm, inelastic ${f(d.mean_free_path_nm.loss)} nm`,
      "# values per incoming electron. spectrum: per eV. depth_*: per eV and nm. exit: per eV and steradian. bin_share: share. bin_escape_depth_*: nm along the exit direction",
      "table,energy_lost_ev,depth_nm,angle_from_normal_deg,azimuth_deg,value",
    ];
    const S = this.S;
    d.loss_ev.forEach((e, k) => out.push(`spectrum,${f(e)},,,,${f(S.perEv[k])}`));
    for (const [k, D] of Object.entries(d.depth)) if (D) D.density.forEach((row, g) => row.forEach((v, j) => out.push(`depth_${k},${f(d.loss_ev[g])},${f(D.z_nm[j])},,,${f(v / d.loss_width_ev[g] / D.dz_nm[j])}`)));
    const na = d.azimuth_deg.length;
    d.exit.forEach((row, g) => row.forEach((v, i) => out.push(`exit,${f(d.loss_ev[g])},,${f(Math.acos(d.cos[Math.floor(i / na)]) * 180 / Math.PI)},${f(d.azimuth_deg[i % na])},${f(v / d.loss_width_ev[g])}`)));
    for (const b of d.bins) {
      const e = 1000 * (d.beam_kv - b.kv);
      out.push(`bin_share,${f(e)},,,,${f(b.weight)}`);
      for (const k of ["elastic", "thermal_no_loss", "thermal"]) if (b.escape_nm?.[k] != null) out.push(`bin_escape_depth_${k},${f(e)},,,,${f(b.escape_nm[k])}`);
    }
    download(`${this.fileName()}.csv`, out.join("\n") + "\n", "text/csv");
  }

  /** Both pictures side by side, with the numbers. */
  savePng() {
    const d = this.d;
    if (!d) return;
    const t = theme(), W = 1500, H = 860, jw = 1060;
    const cv = document.createElement("canvas");
    const { ctx, scale } = fit(cv, W, H, 2);
    ctx.fillStyle = t.card; ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = t.text; ctx.font = `600 20px ${t.font}`; ctx.textAlign = "left";
    ctx.fillText(`${this.name}, ${d.beam_kv} kV, tilt ${d.tilt_deg}°`, 26, 38);
    ctx.fillStyle = t.muted; ctx.font = `15px ${t.font}`;
    ctx.fillText(`Depth: ${KINDS[this.kind]}, ${RANGES[this.range]}`, 26, 62);
    ctx.save(); ctx.translate(22, 84); drawJoint(ctx, jw, H - 104, d, this.S, t, this.map, scale); ctx.restore();
    ctx.save(); ctx.translate(jw + 44, 114);
    const w = W - jw - 74;
    ctx.fillStyle = t.text; ctx.font = `600 15px ${t.font}`; ctx.fillText("Backscatter direction distribution", 0, -14);
    drawPolar(ctx, w, 400, d, this.S, t, this.map, scale);
    this.numbers().forEach(([label, value], i) => {
      const y = 460 + 34 * i;
      ctx.fillStyle = t.muted; ctx.font = `15px ${t.font}`; ctx.textAlign = "left"; ctx.fillText(label, 0, y);
      ctx.fillStyle = t.text; ctx.textAlign = "right"; ctx.fillText(value, w, y);
    });
    ctx.restore();
    cv.toBlob((b) => download(`${this.fileName()}.png`, b), "image/png");
  }
}
