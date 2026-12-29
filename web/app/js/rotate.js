// Rotating a view with the mouse: rotations as 9 numbers, row-major, each taking view directions
// (x right, y up, z toward the viewer) into the frame of what is shown. A drag rotates the view so
// that the point under the pointer stays under it (an arcball).

import { slow } from "./gpuview.js";

export const IDENTITY = [1, 0, 0, 0, 1, 0, 0, 0, 1];

/** R for a viewer at direction `d` (the shown frame), `up` pointing up on the screen (or, when
 *  the viewer looks along it, the frame's y, else its x). */
export function lookFrom(d, up = [0, 0, 1]) {
  const n = Math.hypot(...d);
  const zv = d.map((c) => c / n);
  const un = Math.hypot(...up);
  up = up.map((c) => c / un);
  if (Math.abs(up[0] * zv[0] + up[1] * zv[1] + up[2] * zv[2]) > 0.98) up = Math.abs(zv[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  const k = up[0] * zv[0] + up[1] * zv[1] + up[2] * zv[2];
  let yv = up.map((c, i) => c - k * zv[i]);
  const yn = Math.hypot(...yv);
  yv = yv.map((c) => c / yn);
  const xv = [yv[1] * zv[2] - yv[2] * zv[1], yv[2] * zv[0] - yv[0] * zv[2], yv[0] * zv[1] - yv[1] * zv[0]];
  // columns: the view's axes in the shown frame
  return [xv[0], yv[0], zv[0], xv[1], yv[1], zv[1], xv[2], yv[2], zv[2]];
}

export const mul = (a, b) => {
  const o = new Array(9);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) o[3 * i + j] = a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j];
  return o;
};

/** R v, and Rᵀ v (a shown direction into the view's frame). */
export const apply = (R, v) => [R[0] * v[0] + R[1] * v[1] + R[2] * v[2], R[3] * v[0] + R[4] * v[1] + R[5] * v[2], R[6] * v[0] + R[7] * v[1] + R[8] * v[2]];
export const applyT = (R, v) => [R[0] * v[0] + R[3] * v[1] + R[6] * v[2], R[1] * v[0] + R[4] * v[1] + R[7] * v[2], R[2] * v[0] + R[5] * v[1] + R[8] * v[2]];

/** The rotation that spins a view by angle t about its own z (the axis toward the viewer: in a
 *  flat projection, its north pole), applied on the right: R' = R · spinZ(t). */
export const spinZ = (t) => axisAngle([0, 0, 1], t);

/** Rotation by angle t about the unit axis u. */
function axisAngle(u, t) {
  const [x, y, z] = u;
  const c = Math.cos(t), s = Math.sin(t), C = 1 - c;
  return [c + x * x * C, x * y * C - z * s, x * z * C + y * s, y * x * C + z * s, c + y * y * C, y * z * C - x * s, z * x * C - y * s, z * y * C + x * s, c + z * z * C];
}

/** The rotation that takes unit vector a onto unit vector b (the short way). */
export function between(a, b) {
  const ax = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const s = Math.hypot(...ax);
  const c = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  if (s < 1e-9) return IDENTITY.slice();
  return axisAngle(ax.map((v) => v / s), Math.atan2(s, c));
}

/** Back onto the rotations (Gram–Schmidt on the rows): a long drag accumulates rounding. */
export function orthonormal(m) {
  const r0 = [m[0], m[1], m[2]];
  let n = Math.hypot(...r0);
  r0.forEach((v, i) => { r0[i] = v / n; });
  const d = m[3] * r0[0] + m[4] * r0[1] + m[5] * r0[2];
  const r1 = [m[3] - d * r0[0], m[4] - d * r0[1], m[5] - d * r0[2]];
  n = Math.hypot(...r1);
  r1.forEach((v, i) => { r1[i] = v / n; });
  const r2 = [r0[1] * r1[2] - r0[2] * r1[1], r0[2] * r1[0] - r0[0] * r1[2], r0[0] * r1[1] - r0[1] * r1[0]];
  return [...r0, ...r1, ...r2];
}

/** A point of the arcball under (x, y), in units of the ball's radius from its centre (y up):
 *  on the ball, or on the hyperbolic sheet past it. */
export function arcball(x, y) {
  const r2 = x * x + y * y;
  const z = r2 <= 0.5 ? Math.sqrt(1 - r2) : 0.5 / Math.sqrt(r2);
  const n = Math.hypot(x, y, z);
  return [x / n, y / n, z / n];
}

/** Frames of a picture: at most one for each of the browser's, whatever is asked for in between; rough
 *  (half the pixels each way) while the mouse moves on a card that takes long, sharp once it rests.
 *  `draw(rough)` draws one. */
export class Frames {
  constructor(draw) {
    this.draw = draw;
    this.waiting = false;
    this.fine = 0;
    this.rough = false;
  }

  request(rough = false) {
    this.rough = rough;
    clearTimeout(this.fine);
    if (rough) this.fine = setTimeout(() => this.request(false), 140);
    if (this.waiting) return;
    this.waiting = true;
    const go = () => { this.waiting = false; this.draw(this.rough && slow()); };
    // (a page nobody sees gets no frames)
    if (document.hidden) setTimeout(go, 0); else requestAnimationFrame(go);
  }
}

/** The canvas size for a well: its pixels (half each way when rough), the longer side at most 2560. */
export function pictureSize(w, h, rough) {
  const k = Math.min(Math.min(window.devicePixelRatio || 1, 2) * (rough ? 0.5 : 1), 2560 / Math.max(w, h, 1));
  return [Math.max(32, Math.round(w * k)), Math.max(32, Math.round(h * k))];
}

/** The largest pan (pixels) that keeps some of a picture in its pane: `side` the pane's, `reach` how far the
 *  picture goes from its middle. */
export const farthest = (side, reach) => side / 2 + reach - Math.min(60, reach);

// Whether Ctrl is down. A wheel event cannot tell: browsers report a pinch on a trackpad as a wheel with Ctrl.
let control = false;
for (const type of ["keydown", "keyup", "pointermove"]) window.addEventListener(type, (ev) => { control = ev.ctrlKey; }, true);
window.addEventListener("blur", () => { control = false; });

/** The mouse and the fingers on `el`. A drag turns the view, with shift or the right button it moves it; scrolling
 *  or a pinch zooms about the pointer; scrolling with Ctrl twists it about the axis toward the viewer; a
 *  double-click resets it. `at(ev)` gives the unit direction under the pointer in the view's frame (null: a drag
 *  moves, as in a locked view), `rotate(R)` takes the rotation to apply on the right (R' = R · rotate), `zoom(f, ev)`
 *  a factor and where, `pan(dx, dy)` pixels. */
export function wireRotation(el, { at, rotate, zoom, pan, reset, dragging }) {
  const down = new Map(); // the pointers that are down, and where each was last
  let from = null; // the direction under the one that turns the view
  let moved = 0;
  el.addEventListener("pointerdown", (ev) => {
    if (ev.button !== 0 && ev.button !== 2) return;
    try { el.setPointerCapture(ev.pointerId); } catch { /* a pointer the browser does not track */ }
    if (!down.size) moved = 0;
    down.set(ev.pointerId, [ev.clientX, ev.clientY]);
    from = down.size > 1 || ev.shiftKey || ev.button === 2 ? null : at(ev);
    dragging(true);
  });
  el.addEventListener("pointermove", (ev) => {
    const last = down.get(ev.pointerId);
    if (!last) return;
    const now = [ev.clientX, ev.clientY], dx = now[0] - last[0], dy = now[1] - last[1];
    moved += Math.hypot(dx, dy);
    down.set(ev.pointerId, now);
    if (down.size > 1) {
      // two fingers: what is under each stays there
      const o = [...down].find(([id]) => id !== ev.pointerId)[1], apart = (p) => Math.max(Math.hypot(p[0] - o[0], p[1] - o[1]), 1);
      pan(dx / 2, dy / 2);
      zoom(apart(now) / apart(last), { clientX: (now[0] + o[0]) / 2, clientY: (now[1] + o[1]) / 2 });
      return;
    }
    if (!from) { pan(dx, dy); return; }
    const p = at(ev);
    if (!p) return;
    // the point that was under the last pointer is under this one: R' p = R p₀
    rotate(between(p, from));
    from = p;
  });
  const end = (ev) => {
    if (!down.delete(ev.pointerId)) return;
    const rest = [...down.values()][0];
    from = rest ? at({ clientX: rest[0], clientY: rest[1] }) : null;
    if (!rest) dragging(false);
  };
  el.addEventListener("pointerup", end);
  el.addEventListener("pointercancel", end);
  // (the browser's menu is for a click, not for a drag)
  el.addEventListener("contextmenu", (ev) => { if (moved > 3) ev.preventDefault(); });
  el.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    const dy = ev.deltaY * (ev.deltaMode === 1 ? 33 : 1);
    if (ev.ctrlKey && control) rotate(spinZ(dy * 0.0006));
    // (a pinch comes as 100 times the logarithm of its scale)
    else zoom(Math.exp(-dy * (ev.ctrlKey ? 0.01 : 0.0015)), ev);
  }, { passive: false });
  el.addEventListener("dblclick", reset);
}
