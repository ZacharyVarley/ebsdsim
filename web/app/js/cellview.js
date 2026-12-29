// The crystal's cells, 1 to 10 along each of a, b and c: turned, zoomed and moved with the mouse, with the
// lattice vectors, the angles between them and the elements named over the picture (gpuview.js draws it).

import { lookFrom, mul, applyT, orthonormal, arcball, Frames, farthest, pictureSize, wireRotation } from "./rotate.js";
import { CellPainter, MOST_ATOMS, rgb } from "./gpuview.js";
import { theme } from "./plot.js";

const NS = "http://www.w3.org/2000/svg";
export const MOST_CELLS = 10;
const PARAMETERS = ["a", "b", "c", "alpha", "beta", "gamma"];
// each angle: its name, the two lattice vectors it is between, its index in the cell
const ANGLES = [["α", 1, 2, "alpha"], ["β", 0, 2, "beta"], ["γ", 0, 1, "gamma"]];
const ZOOM = 0.92;
const fmt = (v, d) => (Math.abs(v - Math.round(v)) < 1e-9 ? String(Math.round(v)) : v.toFixed(d));

export class CellView {
  /** `well`: the element the picture sits in; `onRotate(rot)` hears of every rotation the user makes. `lead()`: the
   *  rotation of the view that this one is locked to (none: it has a first view of its own). */
  constructor(well, onRotate = null, lead = null) {
    this.well = well;
    this.onRotate = onRotate;
    this.lead = lead;
    this.canvas = document.createElement("canvas");
    this.canvas.className = "globe-canvas";
    this.over = document.createElementNS(NS, "svg");
    this.over.setAttribute("class", "over cell-over");
    this.legend = document.createElement("div");
    this.legend.className = "cell-legend";
    well.append(this.canvas, this.over, this.legend);
    this.painter = null;
    this.info = null;
    this.cells = [1, 1, 1];
    this.cell = null;
    this.rot = null;
    this.zoom = ZOOM;
    this.pan = [0, 0];
    this.highlight = null;
    this.frames = new Frames((rough) => this.frame(rough));
    wireRotation(this.canvas, {
      at: (ev) => {
        const r = this.canvas.getBoundingClientRect();
        const rad = 0.5 * Math.min(r.width, r.height) * Math.min(this.zoom, 1.2);
        return arcball((ev.clientX - r.left - r.width / 2 - this.pan[0]) / rad, (r.top + r.height / 2 + this.pan[1] - ev.clientY) / rad);
      },
      rotate: (T) => { if (this.rot) { this.rot = orthonormal(mul(this.rot, T)); this.frames.request(true); this.told(); } },
      zoom: (f, ev) => {
        const z = Math.max(0.3, Math.min(60, this.zoom * f)), k = z / this.zoom;
        const r = this.canvas.getBoundingClientRect();
        const p = [ev.clientX - r.left - r.width / 2, ev.clientY - r.top - r.height / 2];
        // (the point under the mouse stays there)
        this.pan = this.pan.map((v, i) => p[i] - (p[i] - v) * k);
        this.zoom = z;
        this.frames.request(true);
      },
      pan: (dx, dy) => { this.pan = [this.pan[0] + dx, this.pan[1] + dy]; this.frames.request(true); },
      reset: () => this.reset(),
      dragging: (on) => { if (on) this.well.dataset.drag = "1"; else { delete this.well.dataset.drag; this.frames.request(false); } },
    });
    new ResizeObserver(() => this.refresh()).observe(well);
  }

  /** Draw with this device (null: none). */
  use(device) {
    this.painter = device ? new CellPainter(this.canvas, device) : null;
    if (this.painter && this.info) this.painter.load(this.info);
    this.refresh();
  }

  /** A new crystal: `info` the engine's account of its cell (cellInfo), `cell` its lattice parameters (Å,
   *  degrees), or nulls. */
  show(info, cell) {
    const other = !this.info || !info;
    this.info = info;
    this.cell = cell;
    if (info) this.painter?.load(info);
    this.setCells(this.cells);
    if (info && (other || !this.rot)) this.reset();
    else this.refresh();
    this.legend.replaceChildren();
    if (!info) return;
    // each element once
    const seen = new Map();
    for (const s of info.sites) if (!seen.has(s.symbol)) seen.set(s.symbol, s.colour);
    for (const [sym, col] of seen) {
      const chip = document.createElement("span");
      chip.innerHTML = `<i style="background:${col}"></i>`;
      chip.append(sym);
      this.legend.append(chip);
    }
  }

  /** The cells along a, b and c, fewer when that would be more atoms than are drawn. Returns them. */
  setCells(cells) {
    cells = cells.map((n) => Math.max(1, Math.min(MOST_CELLS, Math.round(n) || 1)));
    const atoms = this.info ? this.info.atoms.length / 4 : 1;
    while (atoms * cells[0] * cells[1] * cells[2] > MOST_ATOMS && Math.max(...cells) > 1) { const m = Math.max(...cells); cells = cells.map((n) => (n === m ? n - 1 : n)); }
    this.cells = cells;
    if (this.info) {
      // the middle, and the radius that holds every atom
      const B = this.info.basis, at = (f) => [0, 1, 2].map((i) => f[0] * B[0][i] + f[1] * B[1][i] + f[2] * B[2][i]);
      this.middle = at(cells.map((n) => n / 2));
      let r = 0;
      for (let k = 0; k < 8; k++) r = Math.max(r, Math.hypot(...at([0, 1, 2].map((i) => cells[i] * (((k >> i) & 1) - 0.5)))));
      this.radius = r + Math.max(...this.info.sites.map((s) => s.ball));
    }
    this.refresh();
    return cells;
  }

  refresh() { this.frames.request(false); }

  told() { if (this.onRotate && this.rot) this.onRotate(this.rot); }

  /** Take a rotation from elsewhere (a linked view). */
  setRotation(rot) {
    if (!this.info) return;
    this.rot = rot.slice();
    this.frames.request(true);
  }

  /** The first view: from in front, a little to the right and above, c up (locked to another: turned as that is). */
  reset() {
    this.zoom = ZOOM;
    this.pan = [0, 0];
    this.rot = !this.info ? null : this.lead ? this.lead().slice() : this.lookFromCell([2.6, 1.1, 0.95]);
    this.refresh();
    if (!this.lead) this.told();
  }

  /** R for a viewer at a direction given in lattice components, c up on the screen. */
  lookFromCell(f) {
    const B = this.info.basis;
    return lookFrom([0, 1, 2].map((i) => f[0] * B[0][i] + f[1] * B[1][i] + f[2] * B[2][i]), B[2]);
  }

  /** Look along lattice vector k (0 a, 1 b, 2 c), toward the cell from its tip. */
  lookAlong(k) {
    if (!this.info) return;
    // (looking along c, b points up)
    const B = this.info.basis;
    this.rot = lookFrom(B[k], k === 2 ? B[1] : B[2]);
    this.zoom = ZOOM;
    this.pan = [0, 0];
    this.refresh();
    this.told();
  }

  /** Pick out a lattice parameter ("a" … "gamma"), a site (its index), or nothing (null). */
  pick(what) {
    if (this.highlight === what) return;
    this.highlight = what;
    this.refresh();
  }

  frame(rough) {
    const r = this.well.getBoundingClientRect();
    if (!this.well.offsetParent || Math.min(r.width, r.height) < 24) return;
    const on = !!(this.painter && this.info && this.rot);
    this.canvas.hidden = !on;
    if (!on) { this.over.replaceChildren(); return; }
    const t = theme();
    const [width, height] = pictureSize(r.width, r.height, rough);
    const reach = 0.5 * Math.min(r.width, r.height) * this.zoom, k = width / r.width, scale = reach / this.radius;
    this.pan = this.pan.map((v, i) => { const most = farthest(i ? r.height : r.width, reach); return Math.max(-most, Math.min(most, v)); });
    const hl = this.highlight;
    this.painter.draw({
      rot: this.rot, basis: this.info.basis, cells: this.cells, middle: this.middle, radius: this.radius, scale: scale * k, at: this.pan.map((v) => v * k),
      highlight: typeof hl === "number" ? 16 + hl : PARAMETERS.indexOf(hl) + 1, width, height,
      look: { back: rgb(t.well), edge: rgb(t.edge), pick: rgb(t.accent), axes: [t.x, t.y, t.z].map(rgb) },
    });
    this.drawOverlay(r.width, r.height, scale, t);
  }

  /** a, b and c at the ends of the edges from the origin, and the angle picked out. */
  drawOverlay(w, h, scale, t) {
    const B = this.info.basis, hl = this.highlight, ball = Math.max(...this.info.sites.map((s) => s.ball));
    // a point (Å, Cartesian) on the screen, as the painter draws it
    const at = (p) => { const v = applyT(this.rot, p.map((c, i) => c - this.middle[i])); return [w / 2 + this.pan[0] + v[0] * scale, h / 2 + this.pan[1] - v[1] * scale]; };
    const o = at([0, 0, 0]);
    const els = [];
    const el = (tag, attrs, text) => {
      const e = document.createElementNS(NS, tag);
      for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, typeof v === "number" ? v.toFixed(1) : v);
      if (text !== undefined) e.textContent = text;
      els.push(e);
    };
    const len = (v) => Math.hypot(...v);
    ["a", "b", "c"].forEach((name, k) => {
      const tip = at(B[k].map((v) => v * this.cells[k]));
      const dx = tip[0] - o[0], dy = tip[1] - o[1], n = Math.max(Math.hypot(dx, dy), 1e-6);
      const on = hl === name;
      // past the atom at the tip, along the edge
      const past = ball * scale + 15;
      el("text", { x: tip[0] + (dx / n) * past, y: tip[1] + (dy / n) * past + 5, class: "edge-label", style: `fill:${on ? t.accent : [t.x, t.y, t.z][k]}` }, on && this.cell ? `${name} = ${fmt(this.cell[k], 4)} Å` : name);
    });
    for (const [name, i, j, key] of ANGLES) {
      if (hl !== key) continue;
      const u = B[i], v = B[j], lu = len(u);
      const uh = u.map((c) => c / lu), along = v[0] * uh[0] + v[1] * uh[1] + v[2] * uh[2];
      const across = v.map((c, m) => c - along * uh[m]), lw = len(across);
      if (lw < 1e-9) continue;
      const wh = across.map((c) => c / lw), angle = Math.atan2(lw, along), r = 0.24 * Math.min(lu, len(v));
      const arc = (s, q) => at([0, 1, 2].map((m) => q * r * (Math.cos(s) * uh[m] + Math.sin(s) * wh[m])));
      el("polyline", { points: Array.from({ length: 17 }, (_, s) => arc((s / 16) * angle, 1).map((c) => c.toFixed(1)).join(",")).join(" "), class: "angle" });
      const mid = arc(angle / 2, 1.5);
      el("text", { x: mid[0], y: mid[1] + 5, class: "angle-label" }, `${name} = ${fmt(this.cell[PARAMETERS.indexOf(key)], 2)}°`);
    }
    this.over.setAttribute("viewBox", `0 0 ${w} ${h}`);
    this.over.replaceChildren(...els);
  }
}
