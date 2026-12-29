// A master pattern in one of four projections (gpuview.js draws it): this holds each projection's
// rotation and zoom, maps the mouse to them, and draws the crystal's axes and its equator over it.
//
//   globe          the sphere seen from outside (orthographic), lit
//   lambert        the view's upper and lower hemispheres as equal-area squares, side by side
//   stereographic  … as stereographic discs (angles kept, areas not)
//   joint          the whole sphere in one square: the upper Lambert square in the middle (a
//                  diamond), the lower one's four triangles folded out into the corners
//
// The rotation R takes view directions (x right, y up, z toward the viewer) into the crystal's
// frame. The flat projections start with R = 1: the upper hemisphere is the crystal's, x to the
// right and y up, the lower one seen from above (through the sphere), as the master's sheets are.

import { IDENTITY, lookFrom, mul, applyT, orthonormal, arcball, Frames, farthest, pictureSize, wireRotation } from "./rotate.js";
import { PatternPainter, rgb } from "./gpuview.js";
import { theme } from "./plot.js";

const NS = "http://www.w3.org/2000/svg";
const AXES = ["x", "y", "z"];
export const PROJECTIONS = ["globe", "lambert", "stereographic", "joint"];
const FIRST = {
  globe: { rot: lookFrom([1.0, 0.55, 0.85]), zoom: 0.86 },
  lambert: { rot: IDENTITY, zoom: 0.9 },
  stereographic: { rot: IDENTITY, zoom: 0.9 },
  joint: { rot: IDENTITY, zoom: 0.9 },
};
const SQ = Math.sqrt(Math.PI / 2);
// a CSS pixel's width on a 96 dpi screen, mm
const MM_PER_PX = 25.4 / 96;

// ── the projections' maps (gpuview.js's, for the pointer and the marks over the picture) ──

/** A unit direction → its Lambert square coordinates in [−1, 1]² (by |z|). */
function toSquare(v) {
  const ax = Math.abs(v[0]), ay = Math.abs(v[1]);
  const xn = Math.sqrt(Math.max((Math.PI / 2) * (ax * ax + ay * ay) / (1 + Math.abs(v[2])), 0));
  let u = xn, w = xn;
  if (ax >= ay) w = (4 * xn / Math.PI) * Math.atan2(ay, Math.max(ax, 1e-30));
  else u = (4 * xn / Math.PI) * Math.atan2(ax, Math.max(ay, 1e-30));
  return [(u / SQ) * (v[0] < 0 ? -1 : 1), (w / SQ) * (v[1] < 0 ? -1 : 1)];
}

/** Lambert square coordinates → the direction on the upper (or lower) hemisphere. */
function fromSquare([px, py], lower) {
  const xa = Math.abs(px) * SQ, ya = Math.abs(py) * SQ;
  const xn = Math.max(xa, ya), yn = Math.min(xa, ya);
  let v = [0, 0, 1];
  if (xn > 0) {
    const r = (2 * xn / Math.PI) * Math.sqrt(Math.max(Math.PI - xn * xn, 0));
    const ang = (Math.PI * yn) / (4 * xn);
    let hx = r * Math.cos(ang), hy = r * Math.sin(ang);
    if (xa < ya) [hx, hy] = [hy, hx];
    v = [hx * (px < 0 ? -1 : 1), hy * (py < 0 ? -1 : 1), 1 - (2 * xn * xn) / Math.PI];
  }
  if (lower) v[2] = -v[2];
  const n = Math.hypot(...v);
  return v.map((c) => c / n);
}

/** Where each panel of a projection lies in a w × h picture: [{ x, y, half, lower }] (pixels, the
 *  upper hemisphere's first), as the kernel lays them out: the layout scales about the picture's
 *  middle by `zoom`, then moves by `pan` (shorter sides). `shown` (the flat projections): 0 both
 *  hemispheres, 1 the upper, 2 the lower. */
function panels(projection, w, h, zoom, pan = [0, 0], shown = 0) {
  const m = Math.min(w, h);
  const cx = w / 2 + pan[0] * m, cy = h / 2 + pan[1] * m;
  if ((projection === "lambert" || projection === "stereographic") && shown === 0) {
    // side by side (one above the other in a narrow window)
    const wide = 1.5 * w >= h;
    const half = 0.5 * (wide ? Math.min(w / 2, h) : Math.min(w, h / 2)) * zoom;
    const dx = wide ? 1.05 * half : 0, dy = wide ? 0 : 1.14 * half;
    return [{ x: cx - dx, y: cy - dy, half, lower: false }, { x: cx + dx, y: cy + dy, half, lower: true }];
  }
  return [{ x: cx, y: cy, half: 0.5 * m * zoom, lower: shown === 2 && projection !== "globe" && projection !== "joint" }];
}

/** The globe in one square of a stereogram, as a panel. */
const inEye = (eye, { zoom, pan }) => ({ x: eye.x + 2 * eye.half * pan[0], y: eye.y + 2 * eye.half * pan[1], half: eye.half * zoom, lower: false });

/** A view direction → its place in the panels: { panel, q (panel coordinates, y up), near (on the
 *  globe's visible side) }. */
function forward(projection, v) {
  switch (projection) {
    case "globe": return { panel: 0, q: [v[0], v[1]], near: v[2] >= 0 };
    case "lambert": return { panel: v[2] < 0 ? 1 : 0, q: toSquare(v), near: true };
    case "stereographic": { const k = 1 / (1 + Math.abs(v[2])); return { panel: v[2] < 0 ? 1 : 0, q: [v[0] * k, v[1] * k], near: true }; }
    default: {
      let [u, w] = toSquare(v);
      if (v[2] < 0) {
        // the lower square's triangle, folded out across the upper square's edge
        if (u >= Math.abs(w)) u = 2 - u;
        else if (u <= -Math.abs(w)) u = -2 - u;
        else if (w >= Math.abs(u)) w = 2 - w;
        else w = -2 - w;
      }
      return { panel: 0, q: [(u - w) / 2, (u + w) / 2], near: true };
    }
  }
}

/** Panel coordinates (y up) → the view direction there, or null outside the projection. */
function inverse(projection, lower, q) {
  const r = Math.hypot(q[0], q[1]);
  switch (projection) {
    case "globe": {
      // past the rim: the arcball's sheet, so that a drag can start beside the globe
      return arcball(q[0], q[1]);
    }
    case "lambert":
      if (Math.max(Math.abs(q[0]), Math.abs(q[1])) > 1) return null;
      return fromSquare(q, lower);
    case "stereographic": {
      if (r > 1) return null;
      const r2 = r * r;
      return [(2 * q[0]) / (1 + r2), (2 * q[1]) / (1 + r2), ((1 - r2) / (1 + r2)) * (lower ? -1 : 1)];
    }
    default: {
      if (Math.max(Math.abs(q[0]), Math.abs(q[1])) > 1) return null;
      const u = q[0] + q[1], w = q[1] - q[0];
      if (Math.abs(u) <= 1 && Math.abs(w) <= 1) return fromSquare([u, w], false);
      let s = [u, -2 - w];
      if (u > 1) s = [2 - u, w];
      else if (u < -1) s = [-2 - u, w];
      else if (w > 1) s = [u, 2 - w];
      return fromSquare(s.map((c) => Math.max(-1, Math.min(1, c))), true);
    }
  }
}

/** A crystal direction in words: an axis when it is one, else its components. */
function dirName(c) {
  for (let k = 0; k < 3; k++) {
    if (Math.abs(Math.abs(c[k]) - 1) < 2e-4) return `${c[k] < 0 ? "−" : "+"}${AXES[k]}`;
  }
  return `[${c.map((v) => v.toFixed(2)).join(" ")}]`;
}

export class MasterView {
  /** `well`: the element the canvas and its overlay sit in; `onRotate(rot)` hears of every
   *  rotation the user makes. */
  constructor(well, onRotate = null) {
    this.well = well;
    this.painter = null;
    this.map = "gray";
    this.onRotate = onRotate;
    // the flat projections' poles stay where they are (a drag does not rotate them; control-
    // scroll still spins them about the north pole)
    this.locked = true;
    this.canvas = document.createElement("canvas");
    this.canvas.className = "globe-canvas";
    this.over = document.createElementNS(NS, "svg");
    this.over.setAttribute("class", "over globe-over");
    well.append(this.canvas, this.over);
    this.projection = "globe";
    this.state = Object.fromEntries(PROJECTIONS.map((p) => [p, { rot: FIRST[p].rot.slice(), zoom: FIRST[p].zoom, pan: [0, 0] }]));
    // what is shown of the sphere: the hemispheres (flat projections: 0 both, 1 upper, 2 lower)
    // and whether it is I(d) − I(−d)
    this.shown = 0;
    this.difference = false;
    // the bounding normals of the fundamental sector, and whether it alone is shown
    this.sector = [];
    this.onlySector = false;
    // the globe as a stereogram: the eyes' separation and the distance to the screen (mm)
    this.stereo = { on: false, dist: 500, ipd: 60, swap: false };
    this.alive = false; // whether there is a pattern
    this.frames = new Frames((rough) => this.frame(rough));
    wireRotation(this.canvas, {
      at: (ev) => (this.isLocked() ? null : this.dirAt(ev)),
      rotate: (T) => { const s = this.state[this.projection]; s.rot = orthonormal(mul(s.rot, T)); this.frames.request(true); this.told(); },
      // zoom about the pointer: the point under it stays under it
      zoom: (f, ev) => {
        const s = this.state[this.projection], { x, y, m } = this.frameAt(ev);
        const z = Math.max(0.3, Math.min(40, s.zoom * f)), k = z / s.zoom;
        s.pan = [x / m - (x / m - s.pan[0]) * k, y / m - (y / m - s.pan[1]) * k];
        s.zoom = z;
        this.frames.request(true);
      },
      pan: (dx, dy) => {
        const s = this.state[this.projection], { m } = this.frameAt();
        s.pan = [s.pan[0] + dx / m, s.pan[1] + dy / m];
        this.frames.request(true);
      },
      reset: () => this.reset(),
      dragging: (on) => { if (on) this.well.dataset.drag = "1"; else { delete this.well.dataset.drag; this.frames.request(false); } },
    });
    new ResizeObserver(() => this.refresh()).observe(well);
  }

  /** Draw with this device (null: none). */
  use(device) { this.painter = device ? new PatternPainter(this.canvas, device) : null; this.refresh(); }

  /** A pattern to show: the engine's simulatedSheets() and sector(), or null for none. */
  load(sheets, sector = []) {
    this.alive = !!(sheets && this.painter);
    this.sector = sector;
    if (this.alive) this.painter.load(sheets);
    this.refresh();
  }

  /** The color map (colormaps.js MAPS). */
  setMap(name) { this.map = name; this.refresh(); }

  /** Draw again (the well changed, or the theme). */
  refresh() { this.frames.request(false); }

  isLocked() { return this.locked && this.projection !== "globe"; }

  setLocked(on) {
    this.locked = !!on;
    this.well.dataset.locked = this.isLocked() ? "1" : "0";
  }

  /** The rotation shown now. */
  get rot() { return this.state[this.projection].rot; }

  /** Take a rotation from elsewhere (a linked view): not in a locked flat projection. */
  setRotation(rot) {
    if (this.isLocked()) return;
    this.state[this.projection].rot = rot.slice();
    this.frames.request(true);
  }

  told() { if (this.onRotate) this.onRotate(this.state[this.projection].rot); }

  /** The hemispheres shown (flat projections: 0 both, 1 upper, 2 lower) and whether the picture
   *  is the upper hemisphere less the lower one's inversion. */
  setShown(shown, difference) {
    this.shown = shown;
    this.difference = !!difference;
    this.refresh();
  }

  /** Show the fundamental sector alone, or all of the sphere. */
  setSector(on) { this.onlySector = !!on; this.refresh(); }

  /** The globe as a stereogram (or not): two views side by side, as far apart as the eyes
   *  (a screen pixel taken to be 0.265 mm), each rotated from the other by the angle the eyes
   *  have on the sphere at `dist` mm. */
  setStereo(on, dist, ipd, swap) {
    this.stereo = { on: !!on, dist, ipd, swap: !!swap };
    this.refresh();
  }

  /** In a stereogram: the squares of the two views, [{ x, y (their middles), half }] (left eye first, as drawn), in
   *  the pane's pixels, and each one's rotation about the screen's vertical. The globe is zoomed and moved in them. */
  stereoLayout(w, h) {
    const { dist, ipd, swap } = this.stereo;
    const sep = ipd / MM_PER_PX;
    // each as wide as the separation, no wider (they would overlap)
    const half = 0.5 * Math.min(0.98 * sep, w / 2, h);
    const phi = (swap ? -1 : 1) * (ipd / dist) / 2;
    return [{ x: w / 2 - sep / 2, y: h / 2, half, yaw: -phi }, { x: w / 2 + sep / 2, y: h / 2, half, yaw: phi }];
  }

  /** The square of a stereogram that is nearer to x. */
  eyeAt(x, w, h) {
    const [a, b] = this.stereoLayout(w, h);
    return Math.abs(x - a.x) <= Math.abs(x - b.x) ? a : b;
  }

  /** The pointer from the middle of the picture (the nearer of a stereogram's two), and the picture's shorter side,
   *  which pans are measured in (pixels). */
  frameAt(ev = null) {
    const r = this.canvas.getBoundingClientRect();
    const px = ev ? ev.clientX - r.left : r.width / 2, py = ev ? ev.clientY - r.top : r.height / 2;
    const eye = this.isStereo() ? this.eyeAt(px, r.width, r.height) : null;
    return eye ? { x: px - eye.x, y: py - eye.y, m: 2 * eye.half } : { x: px - r.width / 2, y: py - r.height / 2, m: Math.min(r.width, r.height) };
  }

  isStereo() { return this.stereo.on && this.projection === "globe"; }

  setProjection(p) {
    if (!PROJECTIONS.includes(p)) return;
    this.projection = p;
    this.well.dataset.projection = p;
    this.well.dataset.locked = this.isLocked() ? "1" : "0";
    this.refresh();
  }

  /** A new master: back to the whole picture (zoom and pan; the rotation is kept). */
  resetLayout() {
    for (const k of PROJECTIONS) { this.state[k].zoom = FIRST[k].zoom; this.state[k].pan = [0, 0]; }
  }

  /** The projection's first view. */
  reset() {
    this.state[this.projection] = { rot: FIRST[this.projection].rot.slice(), zoom: FIRST[this.projection].zoom, pan: [0, 0] };
    this.refresh();
    this.told();
  }

  /** Look along a crystal direction (e.g. [0, 0, 1]: down onto the north pole; in a flat
   *  projection, that direction at the upper panel's centre). */
  lookAlong(d) {
    this.state[this.projection].rot = lookFrom(d);
    this.refresh();
    this.told();
  }

  size() {
    const r = this.over.getBoundingClientRect();
    return { w: r.width, h: r.height };
  }

  /** The view direction under the pointer (or null). */
  dirAt(ev) {
    const r = this.canvas.getBoundingClientRect();
    const x = ev.clientX - r.left, y = ev.clientY - r.top;
    const s = this.state[this.projection];
    if (this.isStereo()) {
      const p = inEye(this.eyeAt(x, r.width, r.height), s);
      return inverse("globe", false, [(x - p.x) / p.half, (p.y - y) / p.half]);
    }
    const ps = panels(this.projection, r.width, r.height, s.zoom, s.pan, this.shown);
    // the upper panel's where the pointer is in it, else the lower's
    let p = ps[0];
    if (ps.length > 1) {
      const q0 = [(x - ps[0].x) / ps[0].half, (ps[0].y - y) / ps[0].half];
      const inside = this.projection === "lambert" ? Math.max(Math.abs(q0[0]), Math.abs(q0[1])) <= 1 : Math.hypot(...q0) <= 1;
      if (!inside) p = ps[1];
    }
    return inverse(this.projection, p.lower, [(x - p.x) / p.half, (p.y - y) / p.half]);
  }

  frame(rough) {
    const { w, h } = this.size();
    if (!this.well.offsetParent || Math.min(w, h) < 24) return;
    this.canvas.hidden = !this.alive;
    if (!this.alive) { this.over.replaceChildren(); return; }
    const [width, height] = pictureSize(w, h, rough), k = width / w, t = theme();
    const s = this.state[this.projection], eyes = this.isStereo() ? this.stereoLayout(w, h) : null;
    // (some of the picture stays in its pane)
    const side = eyes ? [2 * eyes[0].half, 2 * eyes[0].half] : [w, h], m = Math.min(...side);
    const ps = panels(this.projection, ...side, s.zoom, [0, 0], this.shown);
    s.pan = s.pan.map((v, i) => { const most = farthest(side[i], Math.max(...ps.map((p) => Math.abs((i ? p.y : p.x) - side[i] / 2) + p.half))) / m; return Math.max(-most, Math.min(most, v)); });
    const { rot, zoom, pan } = s;
    const all = { mode: PROJECTIONS.indexOf(this.projection), shown: this.shown, difference: this.difference, map: this.map, back: rgb(t.well), rest: rgb(t.rest), edge: rgb(t.accent), sector: this.onlySector ? this.sector : [], width, height };
    this.over.setAttribute("viewBox", `0 0 ${w} ${h}`);
    if (!eyes) {
      this.painter.draw({ ...all, parts: [{ box: [0, 0, width, height], rot }], zoom, pan });
      this.over.replaceChildren(...this.overlay(rot, panels(this.projection, w, h, zoom, pan, this.shown), [0, 0, w, h], t));
      return;
    }
    // one globe for each eye, each in its own square
    const parts = eyes.map((e) => {
      const c = Math.cos(e.yaw), n = Math.sin(e.yaw), d = e.half;
      return { rot: mul(rot, [c, 0, -n, 0, 1, 0, n, 0, c]), panel: inEye(e, s), at: [e.x - d, e.y - d, 2 * d, 2 * d] };
    });
    this.painter.draw({ ...all, parts: parts.map((q) => ({ rot: q.rot, box: q.at.map((v) => v * k) })), zoom, pan });
    this.over.replaceChildren(...parts.map((q) => {
      const g = document.createElementNS(NS, "svg");
      for (const [i, name] of ["x", "y", "width", "height"].entries()) g.setAttribute(name, q.at[i].toFixed(1));
      g.setAttribute("viewBox", q.at.map((v) => v.toFixed(1)).join(" "));
      g.append(...this.overlay(q.rot, [q.panel], q.at, t));
      return g;
    }));
  }

  /** The crystal's x, y and z (and, on the flat projections, −x, −y and −z), and its equator, as
   *  elements of the overlay: the projection's panels `ps` in the pane [left, top, width, height]. */
  overlay(rot, ps, [x0, y0, w, h], t) {
    const projection = this.projection, x1 = x0 + w, y1 = y0 + h;
    const visible = (x, y) => x >= x0 && x <= x1 && y >= y0 && y <= y1;
    // (the one hemisphere on show: a pole on the other falls on this panel's lower, so not drawn)
    const single = ps.length === 1 && ps[0].lower !== undefined && projection !== "globe" && projection !== "joint";
    const els = [];
    const el = (tag, attrs, text) => {
      const e = document.createElementNS(NS, tag);
      // (a label stays inside the pane)
      if (tag === "text") { attrs.x = Math.max(x0 + 10, Math.min(x1 - 10, attrs.x)); attrs.y = Math.max(y0 + 14, Math.min(y1 - 6, attrs.y)); }
      for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, typeof v === "number" ? v.toFixed(1) : v);
      if (text !== undefined) e.textContent = text;
      els.push(e);
      return e;
    };
    const at = (f, s = 1) => { const p = ps[Math.min(f.panel, ps.length - 1)]; return [p.x + f.q[0] * p.half * s, p.y - f.q[1] * p.half * s]; };
    const onShow = (f) => !single || (f.panel === 1) === ps[0].lower;
    // the equator: crystal (cos t, sin t, 0) in the view, in runs that do not jump (between
    // panels, or across a fold) and, on the globe, stay on one side
    const runs = [];
    let run = null, last = null;
    // (every degree: the corners of a square are at 45)
    for (let i = 0; i <= 360; i++) {
      const s = (i / 360) * 2 * Math.PI;
      const f = forward(projection, applyT(rot, [Math.cos(s), Math.sin(s), 0]));
      if (!onShow(f)) { run = null; last = null; continue; }
      const xy = at(f);
      const jump = last && (last.f.panel !== f.panel || last.f.near !== f.near || Math.hypot(xy[0] - last.xy[0], xy[1] - last.xy[1]) > 0.3 * ps[Math.min(f.panel, ps.length - 1)].half);
      if (!run || jump) {
        if (run && last && last.f.near !== f.near && last.f.panel === f.panel) run.pts.push(xy);
        run = { near: f.near, pts: [] };
        runs.push(run);
      }
      run.pts.push(xy);
      last = { f, xy };
    }
    // (seen along its axis it is the rim, of both hemispheres)
    const edge = (v) => ps.length > 1 && Math.abs(v[2]) < 1e-6;
    if (edge([rot[0], rot[1], rot[2]]) && edge([rot[3], rot[4], rot[5]])) runs.push(...runs.map((r) => ({ near: r.near, pts: r.pts.map(([x, y]) => [x + ps[1].x - ps[0].x, y + ps[1].y - ps[0].y]) })));
    for (const r of runs) if (r.pts.length > 1) el("polyline", { points: r.pts.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" "), class: r.near ? "eq near" : "eq far" });
    for (let k = 0; k < 3; k++) {
      // axis k in the view: row k of R
      const v = [rot[3 * k], rot[3 * k + 1], rot[3 * k + 2]];
      const name = AXES[k], colour = t[name];
      if (projection === "globe") {
        const p = ps[0];
        const far = v[2] < 0 ? " far" : "";
        // (what leaves the globe out of sight has no name in sight)
        if (!visible(p.x + v[0] * p.half, p.y - v[1] * p.half)) continue;
        if (Math.hypot(v[0], v[1]) < 0.08) {
          // an axis that points at the viewer (or away) shows as a dot at the globe's centre
          el("circle", { cx: p.x, cy: p.y, r: 3, class: `axis-dot${far}`, style: `fill:${colour}` });
          el("text", { x: p.x + 8, y: p.y - 6, class: `axis-label${far}`, style: `fill:${colour}` }, name);
        } else {
          el("line", { x1: p.x + v[0] * p.half, y1: p.y - v[1] * p.half, x2: p.x + v[0] * p.half * 1.22, y2: p.y - v[1] * p.half * 1.22, class: `axis${far}`, style: `stroke:${colour}` });
          // (the name a little past the end, or on the line where that would be out of the pane)
          const dx = v[0] * p.half, dy = -v[1] * p.half, room = (c, d, lo, hi) => (d > 0 ? (hi - c) / d : d < 0 ? (lo - c) / d : Infinity);
          const out = Math.max(1, Math.min(1.33, room(p.x, dx, x0 + 10, x1 - 10), room(p.y, dy, y0 + 10, y1 - 10)));
          el("text", { x: p.x + dx * out, y: p.y + dy * out + 4, class: `axis-label${far}`, style: `fill:${colour}` }, name);
        }
        continue;
      }
      // the flat projections: each pole where it falls, the negative one hollow
      for (const sgn of [1, -1]) {
        const f = forward(projection, v.map((c) => sgn * c));
        // (on a fold's edge a pole falls in two places, or four: the corners of the joint square)
        if (!onShow(f)) continue;
        for (const [x, y] of edge(v) ? [0, 1].map((panel) => at({ ...f, panel })) : [at(f)]) {
          if (!visible(x, y)) continue;
          el("circle", { cx: x, cy: y, r: 3.2, class: sgn > 0 ? "pole" : "pole neg", style: sgn > 0 ? `fill:${colour}` : `stroke:${colour}` });
          el("text", { x: x + 7, y: y - 6, class: `axis-label beside${sgn < 0 ? " neg" : ""}`, style: `fill:${colour}` }, sgn > 0 ? name : `−${name}`);
        }
      }
    }
    // what is at each panel's centre
    if (projection !== "globe") {
      const c = [rot[2], rot[5], rot[8]];
      ps.forEach((p, i) => {
        if (p.x < x0 || p.x > x1) return;
        const low = ps.length === 1 ? p.lower : i === 1;
        const text = projection === "joint" ? `${dirName(c)} center, ${dirName(c.map((v) => -v))} corners` : `${low ? "South" : "North"} ${dirName(low ? c.map((v) => -v) : c)}`;
        el("text", { x: p.x, y: Math.min(y1 - 8, p.y + p.half + 20), class: "panel-label" }, text);
      });
    }
    return els;
  }
}
