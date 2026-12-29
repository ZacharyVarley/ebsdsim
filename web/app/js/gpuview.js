// Pictures drawn straight to a canvas by the graphics card: the crystal's cells (every atom an
// instance of one ball, every edge of one rod) and a master pattern in four projections. They use
// the engine's WebGPU device, but no engine call: turning a view never waits for a simulation.

import { colors } from "./colormaps.js";

const SAMPLES = 4;
/** The most atoms drawn. */
export const MOST_ATOMS = 500000;

const CELL = /* wgsl */`
struct U {
  // the view's rotation, crystal ← view (rows)
  rot: array<vec4f, 3>,
  // the lattice vectors (Å, Cartesian), and the middle of all cells
  basis: array<vec4f, 3>,
  middle: vec4f,
  // the cells along a, b and c, and the atoms of one cell
  cells: vec4u,
  // screen units per Å across and up, the rods' radius (Å), 1 / the depth of the scene (Å⁻¹)
  view: vec4f,
  // where the middle is on the screen, and what to pick out: 0 nothing; 1, 2, 3 the edge a, b or c;
  // 4, 5, 6 the angle α, β or γ; 16 + k the atoms of site k
  at: vec4f,
  back: vec4f,
  edge: vec4f,
  pick: vec4f,
  axes: array<vec4f, 3>,
};
// an atom's place in the cell and its ball's radius (Å); its first part and how many there are
struct Atom { p: vec4f, parts: vec4u };
// what a place holds: a color and the share of the ball up to its end, clockwise; the site
struct Part { c: vec4f, site: vec4u };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> atoms: array<Atom>;
@group(0) @binding(2) var<storage, read> parts: array<Part>;

fn seen(p: vec3f) -> vec3f {
  let d = p - u.middle.xyz;
  return vec3f(
    u.rot[0].x * d.x + u.rot[1].x * d.y + u.rot[2].x * d.z,
    u.rot[0].y * d.x + u.rot[1].y * d.y + u.rot[2].y * d.z,
    u.rot[0].z * d.x + u.rot[1].z * d.y + u.rot[2].z * d.z);
}
fn cart(f: vec3f) -> vec3f { return f.x * u.basis[0].xyz + f.y * u.basis[1].xyz + f.z * u.basis[2].xyz; }
fn depth(z: f32) -> f32 { return 0.5 - z * u.view.w; }
fn screen(p: vec3f) -> vec4f { return vec4f(p.xy * u.view.xy + u.at.xy, depth(p.z), 1.0); }

// light from the upper left; far things fade into the background
fn lit(base: vec3f, n: vec3f, z: f32, dim: f32) -> vec4f {
  let light = normalize(vec3f(-0.4, 0.55, 0.75));
  let shine = pow(max(dot(n, normalize(light + vec3f(0.0, 0.0, 1.0))), 0.0), 40.0);
  let c = base * (0.36 + 0.68 * max(dot(n, light), 0.0)) + vec3f(0.28 * shine);
  return vec4f(mix(c, u.back.rgb, max(0.42 * clamp(depth(z), 0.0, 1.0), dim)), 1.0);
}

struct Ball {
  @builtin(position) at: vec4f,
  @location(0) @interpolate(linear, sample) q: vec2f,
  @location(1) @interpolate(flat) ball: vec4f,
  @location(2) @interpolate(flat) parts: vec2u,
};
@vertex fn ball_at(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> Ball {
  let a = atoms[i % u.cells.w];
  let c = i / u.cells.w;
  let m = u.cells.xyz + 1u;
  let f = a.p.xyz + vec3f(vec3u(c % m.x, (c / m.x) % m.y, c / (m.x * m.y)));
  var o: Ball;
  // (an atom at 0 is there again at the far end, the others are not)
  if (any(f > vec3f(u.cells.xyz) + 1e-4)) { o.at = vec4f(0.0, 0.0, -1.0, 1.0); return o; }
  let p = seen(cart(f));
  let q = vec2f(f32(v & 1u), f32(v >> 1u)) * 2.0 - 1.0;
  o.at = screen(p + vec3f(q * a.p.w, 0.0));
  o.q = q;
  o.ball = vec4f(p, a.p.w);
  o.parts = a.parts.xy;
  return o;
}
struct Out { @location(0) color: vec4f, @builtin(frag_depth) depth: f32 };
@fragment fn ball_color(in: Ball) -> Out {
  let r2 = dot(in.q, in.q);
  if (r2 > 1.0) { discard; }
  let n = vec3f(in.q, sqrt(1.0 - r2));
  let z = in.ball.z + in.ball.w * n.z;
  // several elements on one place share the ball by their occupancies, and what is empty stays pale
  var color = vec3f(0.86);
  let turn = fract(atan2(in.q.x, in.q.y) / 6.28318531);
  let hl = u32(u.at.z);
  var dim = hl >= 16u;
  for (var i = in.parts.x + in.parts.y; i > in.parts.x; i = i - 1u) {
    let part = parts[i - 1u];
    if (turn <= part.c.w) { color = part.c.rgb; }
    dim = dim && hl != 16u + part.site.x;
  }
  return Out(lit(color, n, z, select(0.0, 0.78, dim)), depth(z));
}

struct Rod {
  @builtin(position) at: vec4f,
  @location(0) @interpolate(linear, sample) p: vec2f,
  @location(1) @interpolate(flat) a: vec4f,
  @location(2) @interpolate(flat) b: vec3f,
  @location(3) @interpolate(flat) color: vec3f,
};
@vertex fn rod_at(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> Rod {
  // the lines along a, then b, then c
  let m = u.cells.xyz + 1u;
  var k = 0u;
  var j = i;
  for (; k < 2u; k = k + 1u) {
    let n = m[(k + 1u) % 3u] * m[(k + 2u) % 3u];
    if (j < n) { break; }
    j = j - n;
  }
  let s = (k + 1u) % 3u;
  let t = (k + 2u) % 3u;
  var f = vec3f(0.0);
  let js = j % m[s];
  let jt = j / m[s];
  f[s] = f32(js);
  f[t] = f32(jt);
  // the cell at the origin has its own three edges a, b and c, drawn last
  let own = i >= m.y * m.z + m.x * m.z + m.x * m.y;
  if (own) { k = i - (m.y * m.z + m.x * m.z + m.x * m.y); f = vec3f(0.0); }
  var g = f;
  g[k] = select(f32(u.cells[k]), 1.0, own);
  let outer = (js == 0u || js == u.cells[s]) && (jt == 0u || jt == u.cells[t]);
  let hl = u32(u.at.z);
  let picked = own && ((hl >= 1u && hl <= 3u && k == hl - 1u) || (hl >= 4u && hl <= 6u && k != hl - 4u));
  let a = seen(cart(f));
  let b = seen(cart(g));
  let r = u.view.z * select(select(0.45, 0.9, outer), select(1.25, 2.0, picked), own);
  var along = b.xy - a.xy;
  let len = length(along);
  along = select(vec2f(1.0, 0.0), along / max(len, 1e-9), len > 1e-6);
  let side = vec2f(-along.y, along.x) * r * (f32(v & 1u) * 2.0 - 1.0);
  let p = select(a.xy - along * r, b.xy + along * r, v >= 2u) + side;
  var o: Rod;
  o.at = vec4f(p * u.view.xy + u.at.xy, 0.5, 1.0);
  o.p = p;
  o.a = vec4f(a, r);
  o.b = b;
  o.color = select(u.edge.rgb, select(u.axes[k].rgb, u.pick.rgb, picked), own);
  return o;
}
fn ball_z(p: vec2f, c: vec3f, r: f32) -> f32 {
  let d = p - c.xy;
  let h = r * r - dot(d, d);
  return select(-1e30, c.z + sqrt(max(h, 0.0)), h >= 0.0);
}
@fragment fn rod_color(in: Rod) -> Out {
  // the nearest point of the rod (a cylinder with round ends) under this one of the screen
  let a = in.a.xyz;
  let r = in.a.w;
  let ba = in.b - a;
  let l2 = dot(ba, ba);
  var z = max(ball_z(in.p, a, r), ball_z(in.p, in.b, r));
  let o = vec3f(in.p, 0.0) - a;
  let qa = l2 - ba.z * ba.z;
  if (qa > 1e-7 * l2) {
    let bo = dot(ba, o);
    let qb = l2 * o.z - bo * ba.z;
    let qc = l2 * dot(o, o) - bo * bo - r * r * l2;
    let h = qb * qb - qa * qc;
    if (h >= 0.0) {
      let t = (-qb + sqrt(h)) / qa;
      let y = (bo + t * ba.z) / l2;
      if (y >= 0.0 && y <= 1.0) { z = max(z, t); }
    }
  }
  if (z < -1e29) { discard; }
  let p = vec3f(in.p, z);
  let n = normalize(p - a - clamp(dot(p - a, ba) / l2, 0.0, 1.0) * ba);
  return Out(lit(in.color, n, z, 0.0), depth(z));
}
`;

const PATTERN = /* wgsl */`
const PI: f32 = 3.14159265358979;
struct U {
  // the view's rotation, crystal ← view (rows)
  rot: array<vec4f, 3>,
  // the part of the canvas drawn to: left, top, width, height (pixels)
  box: vec4f,
  // zoom; the values of the ends of the color map: low, 1 / (high − low); pixels of a sheet's side
  k: vec4f,
  // the picture's pan across and down (shorter sides); the hemispheres: 0 both, 1 upper, 2 lower;
  // 1: the upper less the inverted lower
  place: vec4f,
  back: vec4f,
  // 0 the globe, 1 the Lambert squares, 2 the stereographic discs, 3 the whole sphere in a square;
  // how many bounding normals of the fundamental sector (0: the whole sphere is shown)
  mode: vec4u,
  // the color outside the sector, and of its edge
  rest: vec4f,
  edge: vec4f,
  sector: array<vec4f, 6>,
};
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> sheets: array<f32>;
@group(0) @binding(2) var<storage, read> map: array<vec4f>;

@vertex fn corner(@builtin(vertex_index) v: u32) -> @builtin(position) vec4f {
  return vec4f(f32(v & 1u) * 4.0 - 1.0, f32(v >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

// the equal-area map: the square [−1, 1]² to a hemisphere, and back
fn to_sphere(p: vec2f, south: bool) -> vec3f {
  let sc = 1.2533141373155003;
  let a = abs(p) * sc;
  let x = max(a.x, a.y);
  let y = min(a.x, a.y);
  var v = vec3f(0.0, 0.0, 1.0);
  if (x > 0.0) {
    let r = (2.0 * x / PI) * sqrt(max(PI - x * x, 0.0));
    let t = PI * y / (4.0 * x);
    var h = vec2f(r * cos(t), r * sin(t));
    if (a.x < a.y) { h = h.yx; }
    v = normalize(vec3f(select(h, -h, p < vec2f(0.0)), 1.0 - 2.0 * x * x / PI));
  }
  return select(v, vec3f(v.xy, -v.z), south);
}
fn to_square(d: vec3f) -> vec2f {
  let a = abs(d.xy);
  let q = sqrt(2.0 * dot(d.xy, d.xy) / (1.0 + abs(d.z)));
  let half = 0.5 * sqrt(PI);
  var s = vec2f(q * half, 2.0 * q / sqrt(PI) * atan2(a.y, max(a.x, 1e-30)));
  if (a.x < a.y) { s = vec2f(2.0 * q / sqrt(PI) * atan2(a.x, max(a.y, 1e-30)), q * half); }
  return select(s, -s, d.xy < vec2f(0.0)) / 1.2533141373155003;
}
fn value(v: vec3f) -> f32 {
  let side = u32(u.k.w);
  let last = u.k.w - 1.0;
  let f = clamp((to_square(v) + 1.0) * 0.5 * last, vec2f(0.0), vec2f(last));
  let c = min(vec2u(f), vec2u(side - 2u));
  let t = f - vec2f(c);
  let o = c.y * side + c.x + select(0u, side * side, v.z < 0.0);
  return mix(mix(sheets[o], sheets[o + 1u], t.x), mix(sheets[o + side], sheets[o + side + 1u], t.x), t.y);
}
fn inside(mode: u32, q: vec2f, step: f32) -> bool {
  return select(length(q), max(abs(q.x), abs(q.y)), mode == 1u || mode == 3u) < 1.0 + step;
}

// the color at a point of the picture (pixels from its upper left corner)
fn at(px: vec2f) -> vec3f {
  let w = u.box.z;
  let h = u.box.w;
  let mode = u.mode.x;
  let m = min(w, h);
  let both = (mode == 1u || mode == 2u) && u.place.z == 0.0;
  let middle = 0.5 * vec2f(w, h) + u.place.xy * m;
  var c0 = middle;
  var c1 = middle;
  var half = 0.5 * m * u.k.x;
  var lower = (mode == 1u || mode == 2u) && u.place.z == 2.0;
  if (both) {
    // side by side (one above the other in a narrow window)
    let wide = 1.5 * w >= h;
    half = 0.5 * select(min(w, 0.5 * h), min(0.5 * w, h), wide) * u.k.x;
    let off = select(vec2f(0.0, 1.14 * half), vec2f(1.05 * half, 0.0), wide);
    c0 = middle - off;
    c1 = middle + off;
  }
  let step = 1.0 / half;
  var q = vec2f(px.x - c0.x, c0.y - px.y) * step;
  if (both && !inside(mode, q, step)) {
    lower = true;
    q = vec2f(px.x - c1.x, c1.y - px.y) * step;
  }
  let r = select(length(q), max(abs(q.x), abs(q.y)), mode == 1u || mode == 3u);
  if (r >= 1.0 + step) { return u.back.rgb; }
  var d = vec3f(0.0, 0.0, 1.0);
  var light = 1.0;
  if (mode == 0u) {
    d = vec3f(q / max(r, 1.0), sqrt(max(1.0 - r * r, 0.0)));
    // the rim a little darker: the globe reads as round
    light = 0.72 + 0.28 * sqrt(d.z);
  } else if (mode == 1u) {
    d = to_sphere(clamp(q, vec2f(-1.0), vec2f(1.0)), lower);
  } else if (mode == 2u) {
    let c = q / max(r, 1.0);
    let r2 = dot(c, c);
    d = vec3f(2.0 * c, 1.0 - r2) / (1.0 + r2);
    if (lower) { d.z = -d.z; }
  } else {
    // the upper square turned by 45° in the middle, the lower one's triangles folded out around it
    let c = clamp(q, vec2f(-1.0), vec2f(1.0));
    let a = c.x + c.y;
    let b = c.y - c.x;
    if (abs(a) <= 1.0 && abs(b) <= 1.0) { d = to_sphere(vec2f(a, b), false); } else {
      var s = vec2f(a, -2.0 - b);
      if (a > 1.0) { s = vec2f(2.0 - a, b); }
      else if (a < -1.0) { s = vec2f(-2.0 - a, b); }
      else if (b > 1.0) { s = vec2f(a, 2.0 - b); }
      d = to_sphere(clamp(s, vec2f(-1.0), vec2f(1.0)), true);
    }
  }
  let v = normalize(vec3f(dot(u.rot[0].xyz, d), dot(u.rot[1].xyz, d), dot(u.rot[2].xyz, d)));
  var t = (value(v) - u.k.y) * u.k.z;
  if (u.place.w > 0.5) { t = 0.5 + (value(v) - value(-v)) * u.k.z; }
  var c = map[u32(255.0 * clamp(t, 0.0, 1.0) + 0.5)].rgb * light;
  if (u.mode.y > 0u) {
    var deep = 2.0;
    for (var i = 0u; i < u.mode.y; i++) { deep = min(deep, dot(u.sector[i].xyz, v)); }
    // (the edge as wide as 1.5 pixels at the middle of the picture)
    if (deep < 0.0) { c = u.rest.rgb * light; } else if (deep < 1.5 * step) { c = u.edge.rgb; }
  }
  return mix(u.back.rgb, c, clamp((1.0 - r) / step + 0.5, 0.0, 1.0));
}
@fragment fn color(@builtin(position) p: vec4f) -> @location(0) vec4f {
  let q = p.xy - u.box.xy;
  let c = at(q + vec2f(-0.25, -0.25)) + at(q + vec2f(0.25, -0.25)) + at(q + vec2f(-0.25, 0.25)) + at(q + vec2f(0.25, 0.25));
  return vec4f(0.25 * c, 1.0);
}
`;

/** "#rrggbb" or "rgb(…)" as three numbers from 0 to 1. */
export function rgb(css) {
  const h = /^#([0-9a-f]{6})$/i.exec(css.trim());
  if (h) return [0, 2, 4].map((i) => parseInt(h[1].slice(i, i + 2), 16) / 255);
  return (css.match(/[\d.]+/g) || [0, 0, 0]).slice(0, 3).map((v) => +v / 255);
}

// how long the card takes for a frame, ms (a mean of the last ones), other work before it included
let took = 0, timing = false;
export const slow = () => took > 40;
function time(device) {
  if (timing) return;
  timing = true;
  const t0 = performance.now();
  device.queue.onSubmittedWorkDone().then(() => { took = 0.7 * took + 0.3 * (performance.now() - t0); }, () => {}).finally(() => { timing = false; });
}
export const frameTime = () => took;

/** A canvas the device draws to. */
class Surface {
  constructor(canvas, device) {
    this.canvas = canvas;
    this.device = device;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.ctx = canvas.getContext("webgpu");
    this.ctx.configure({ device, format: this.format, alphaMode: "opaque" });
  }

  size(w, h) {
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
  }
}

// one set of pipelines for each device, whatever the number of views
const built = new WeakMap();
function pipelines(device, format) {
  if (built.has(device)) return built.get(device);
  const cell = device.createShaderModule({ code: CELL }), pattern = device.createShaderModule({ code: PATTERN });
  // (both kinds of instances share one layout: a pipeline of its own would leave out the atoms for the rods)
  const layout = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
    { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
    { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
  ] });
  const solid = (kind) => device.createRenderPipeline({
    label: `cell ${kind}`,
    layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
    vertex: { module: cell, entryPoint: `${kind}_at` },
    fragment: { module: cell, entryPoint: `${kind}_color`, targets: [{ format }] },
    primitive: { topology: "triangle-strip" },
    depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
    multisample: { count: SAMPLES },
  });
  const p = {
    layout, ball: solid("ball"), rod: solid("rod"),
    pattern: device.createRenderPipeline({ label: "pattern", layout: "auto", vertex: { module: pattern, entryPoint: "corner" }, fragment: { module: pattern, entryPoint: "color", targets: [{ format }] }, primitive: { topology: "triangle-list" } }),
  };
  built.set(device, p);
  return p;
}

const rows = (m) => [m[0], m[1], m[2], 0, m[3], m[4], m[5], 0, m[6], m[7], m[8], 0];

/** The crystal's cells. */
export class CellPainter extends Surface {
  constructor(canvas, device) {
    super(canvas, device);
    this.p = pipelines(device, this.format);
    this.uniform = device.createBuffer({ size: 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.atoms = null;
    this.n = 0;
  }

  /** The atoms of one cell: `info` the engine's cellInfo(). */
  load(info) {
    this.atoms?.destroy();
    this.parts?.destroy();
    // the places, and what sits on each
    const places = new Map();
    for (let i = 0; i < info.atoms.length; i += 4) {
      const key = [0, 1, 2].map((j) => Math.round(info.atoms[i + j] * 2000) % 2000).join();
      if (places.has(key)) places.get(key).sites.push(info.atoms[i + 3]);
      else places.set(key, { at: info.atoms.slice(i, i + 3), sites: [info.atoms[i + 3]] });
    }
    this.n = places.size;
    const atoms = new Float32Array(8 * Math.max(this.n, 1)), first = new Uint32Array(atoms.buffer);
    const parts = new Float32Array(Math.max(2 * info.atoms.length, 8)), site = new Uint32Array(parts.buffer);
    const colors = info.sites.map((s) => rgb(s.colour));
    let i = 0, p = 0;
    for (const { at, sites } of places.values()) {
      const all = sites.reduce((sum, k) => sum + info.sites[k].occupancy, 0);
      atoms.set([...at, Math.max(...sites.map((k) => info.sites[k].ball))], 8 * i);
      first.set([p, sites.length], 8 * i + 4);
      let share = 0;
      for (const k of sites) {
        share += info.sites[k].occupancy / Math.max(all, 1);
        parts.set([...colors[k], share > 0.995 ? 1 : share], 8 * p);
        site[8 * p + 4] = k;
        p++;
      }
      i++;
    }
    [this.atoms, this.parts] = [atoms, parts].map((data) => {
      const b = this.device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      this.device.queue.writeBuffer(b, 0, data);
      return b;
    });
    this.bind = this.device.createBindGroup({ layout: this.p.layout, entries: [this.uniform, this.atoms, this.parts].map((buffer, binding) => ({ binding, resource: { buffer } })) });
  }

  size(w, h) {
    super.size(w, h);
    if (this.color && this.color.width === w && this.color.height === h) return;
    this.color?.destroy();
    this.depth?.destroy();
    const make = (format) => this.device.createTexture({ size: [w, h], format, sampleCount: SAMPLES, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    this.color = make(this.format);
    this.depth = make("depth24plus");
  }

  /** Draw `cells` [along a, b, c]: `rot` crystal ← view, `scale` pixels per Å, `at` where the middle is
   *  (pixels from the canvas's middle, y down), `middle` and `radius` (Å) of what is drawn, `highlight` a
   *  number (above), `look` the colors { back, edge, pick, axes }. */
  draw({ rot, basis, cells, middle, radius, scale, at, highlight, look, width, height }) {
    if (!this.atoms) return;
    this.size(width, height);
    const f = new Float32Array(64), n = new Uint32Array(f.buffer);
    f.set(rows(rot), 0);
    f.set(rows(basis.flat()), 12);
    f.set([...middle, 0], 24);
    n.set([...cells, this.n], 28);
    f.set([2 * scale / width, 2 * scale / height, Math.max(Math.min(0.0075 * radius, 0.09), 0.75 / scale), 0.5 / (1.02 * radius)], 32);
    f.set([2 * at[0] / width, -2 * at[1] / height, highlight, 0], 36);
    f.set([...look.back, 0, ...look.edge, 0, ...look.pick, 0, ...look.axes.flatMap((c) => [...c, 0])], 40);
    this.device.queue.writeBuffer(this.uniform, 0, f);
    const [a, b, c] = cells.map((v) => v + 1);
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [{ view: this.color.createView(), resolveTarget: this.ctx.getCurrentTexture().createView(), clearValue: [...look.back, 1], loadOp: "clear", storeOp: "discard" }],
      depthStencilAttachment: { view: this.depth.createView(), depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "discard" },
    });
    pass.setBindGroup(0, this.bind);
    pass.setPipeline(this.p.rod);
    pass.draw(4, b * c + a * c + a * b + 3);
    pass.setPipeline(this.p.ball);
    pass.draw(4, this.n * a * b * c);
    pass.end();
    this.device.queue.submit([enc.finish()]);
    time(this.device);
  }
}

/** A master pattern. */
export class PatternPainter extends Surface {
  constructor(canvas, device) {
    super(canvas, device);
    this.p = pipelines(device, this.format).pattern;
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    // (two pictures on one canvas: one uniform for each)
    this.uniforms = [0, 1].map(() => device.createBuffer({ size: 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
    this.map = device.createBuffer({ size: 256 * 16, usage });
    this.name = "";
    this.sheets = null;
  }

  /** The two sheets of a master (side × side each, north then south). */
  load({ side, sheets }) {
    const size = sheets.byteLength;
    if (!this.sheets || this.sheets.size !== size) {
      this.sheets?.destroy();
      this.sheets = this.device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      this.binds = null;
    }
    this.device.queue.writeBuffer(this.sheets, 0, sheets);
    this.side = side;
    // the ends of the color map: the .5 % and 99.5 % quantiles of a sample
    const step = Math.max(1, Math.floor(sheets.length / 20000)), s = [];
    for (let i = 0; i < sheets.length; i += step) if (Number.isFinite(sheets[i])) s.push(sheets[i]);
    s.sort((a, b) => a - b);
    this.low = s[Math.floor(0.005 * (s.length - 1))] ?? 0;
    this.high = s[Math.floor(0.995 * (s.length - 1))] ?? 1;
  }

  /** Draw it: `parts` one or two { box: [left, top, width, height] (pixels), rot } of the canvas. */
  draw({ parts, mode, zoom, pan, shown, difference, map, back, rest, edge, sector, width, height }) {
    if (!this.sheets) return;
    this.size(width, height);
    const name = difference ? "diff" : map;
    if (name !== this.name) {
      const c = colors(name), m = new Float32Array(1024);
      for (let i = 0; i < 256; i++) m.set([c[3 * i] / 255, c[3 * i + 1] / 255, c[3 * i + 2] / 255, 1], 4 * i);
      this.device.queue.writeBuffer(this.map, 0, m);
      this.name = name;
    }
    this.binds ||= this.uniforms.map((b) => this.device.createBindGroup({ layout: this.p.getBindGroupLayout(0), entries: [b, this.sheets, this.map].map((buffer, binding) => ({ binding, resource: { buffer } })) }));
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginRenderPass({ colorAttachments: [{ view: this.ctx.getCurrentTexture().createView(), clearValue: [...back, 1], loadOp: "clear", storeOp: "store" }] });
    pass.setPipeline(this.p);
    parts.forEach(({ box, rot }, i) => {
      const f = new Float32Array(64);
      f.set(rows(rot), 0);
      f.set(box, 12);
      f.set([zoom, this.low, 1 / Math.max(this.high - this.low, 1e-20), this.side], 16);
      f.set([...pan, shown, difference ? 1 : 0], 20);
      f.set([...back, 0], 24);
      new Uint32Array(f.buffer).set([mode, sector.length], 28);
      f.set(rest, 32);
      f.set(edge, 36);
      sector.forEach((n, k) => f.set(n, 40 + 4 * k));
      this.device.queue.writeBuffer(this.uniforms[i], 0, f);
      const [x, y, w, h] = box.map(Math.round), x0 = Math.max(0, x), y0 = Math.max(0, y);
      pass.setScissorRect(x0, y0, Math.max(0, Math.min(width, x + w) - x0), Math.max(0, Math.min(height, y + h) - y0));
      pass.setBindGroup(0, this.binds[i]);
      pass.draw(3);
    });
    pass.end();
    this.device.queue.submit([enc.finish()]);
    time(this.device);
  }
}
