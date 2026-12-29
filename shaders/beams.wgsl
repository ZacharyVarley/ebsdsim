// All beams, one direction at a time (src/beams.zig): the wave in the crystal as a combination of p vectors that the
// wave equation makes from one another, each a product with the crystal's potential by Fourier transforms.
//
//   psi = sqrt(c / m) e^(-t/2) x,   x' = K x,   K = s V s + (i w + mean (1 - c)) / m,   s = sqrt(c / m),   c = k / (k + u.g)
//
// t: way in the crystal in escape lengths, w: how far a beam is from its Bragg condition. The beams far from it are made
// heavy, m = sqrt(1 + (w / W)^2), so that no frequency exceeds W and few vectors do. That is only for making the vectors:
// `small` solves the true equation (m = 1) in the space they span, with G = Q* (1/m) Q.
//
//   table, whole          the potential and the light on their grids in real space. Once for a voltage
//   start                 the first vector: the incoming beam alone
//   x_up, y_up, z_there, y_down, x_down    a product with K. The beams fill a box, two thirds of the grid along each axis
//   project, less         the new vector made nearly orthogonal to all before it
//   gram, gram_total      the products of the vectors with one another
//   system, small         the solution in that space, as `rank` waves whose light adds up
//   combine               these waves in terms of the beams
//   x_up, y_up, z_light   their light at the atoms
//   finish                a direction's sum

struct Par {
    k: f32, s: f32, mean: f32, heavy: f32,
    r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>,   // the reciprocal cell, 1/nm
    m: vec3<u32>, beams: u32,                       // the beams are in a box of -m .. m
    n: vec3<u32>, pad3: u32,                       // grid
    dirs: u32, first: u32, p: u32, j: u32,          // directions at once, the first of them; products; the vector at hand
    axis: u32, sites: u32, rank: u32, twice: u32,
    most: vec3<u32>, atoms: u32,                    // table: the largest index along each axis
    dq: f32, nq: u32, light: u32, steps: u32,       // steps: doublings; light: is it the light's table, or a pass for the light
    vec_step: u32, vec_from: u32, fields: u32, field: u32,
    h: f32, pad0: u32, pad1: u32, pad2: u32,        // small: a step
}
struct Atom { x: vec3<f32>, occ: f32, kind: u32, light: f32, site: u32, pad: u32 }
@group(0) @binding(0) var<uniform> P: Par;
const PI = 3.14159265358979;
const NT = 256u;
const CHIP = 2048u;
const CAP = 300.0;                                  // a frequency that no beam needs to exceed
const SCALE = 1024.0;                               // of the vectors in half precision
fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
fn cmulc(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return vec2<f32>(a.x * b.x + a.y * b.y, a.x * b.y - a.y * b.x); } // conj(a) b
fn cdiv(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return cmulc(b, a) / dot(b, b); }
fn root(j: u32, n: u32) -> vec2<f32> { let a = 2.0 * PI * f32(j) / f32(n); return vec2<f32>(cos(a), sin(a)); }
fn half(v: vec2<f32>) -> u32 { return pack2x16float(bitcast<vec2<f32>>((bitcast<vec2<u32>>(v) + 0x1000u) & vec2<u32>(0xffffe000u))); }
fn flat(wg: vec3<u32>) -> u32 { return wg.x + wg.y * 65535u; }

// a beam in a direction: s, and its own part of K
struct Beam { s: f32, own: vec2<f32>, true_: f32 }   // true_: its mass in the true equation over that in K
fn beam(h: vec3<f32>, u: vec3<f32>) -> Beam {
    let g = h.x * P.r0.xyz + h.y * P.r1.xyz + h.z * P.r2.xyz;
    let p = dot(g, u);
    let c = P.k / (P.k + p);
    let w = -P.s * (dot(g, g) + 2.0 * P.k * p) / (P.k + p);
    let m = sqrt(1.0 + (w / P.heavy) * (w / P.heavy));
    return Beam(sqrt(c / m), vec2<f32>(P.mean * (1.0 - c), w) / m, sqrt(1.0 + (w / CAP) * (w / CAP)) / m);
}
//#lines
// Transforms of lines of up to 256 points, many in a group: each a transform of A and one of B points.
// sim/fourier.zig writes the short transforms before this text, of the numbers p0, p1, ..
var<workgroup> xw: array<vec2<f32>, CHIP>;
fn x_get(i: u32) -> vec2<f32> { return xw[i]; }
fn put(i: u32, v: vec2<f32>, does: u32) { xw[i] = v; }
const LINES = CHIP / LEN;
fn one(t: u32, which: u32, up: bool) {
    let A = RAD;
    let B = LEN / RAD;
    let L = LINES;
    let n = LEN;
    let sign = select(-1.0, 1.0, up);
    let first = which == 0u;
    if (first) {
        for (var g = t; g < L * B; g += NT) {
            let j = g % B;
            let o = g / B * n + j;
            load(o, B, A, sign);
            if (!up) { twist(root(j, n), A); }
            short(A);
            if (up) { twist(root(j, n), A); }
            store(o, B, A, sign, 0u);
        }
    } else {
        for (var g = t; g < L * A; g += NT) {
            let o = g / A * n + g % A * B;
            load(o, 1u, B, sign);
            short(B);
            store(o, 1u, B, sign, 0u);
        }
    }
    workgroupBarrier();
}
fn transform(t: u32, up: bool) { for (var i = 0u; i < 2u; i++) { one(t, select(1u - i, i, up), up); } }
// (the waves on their way stay in single precision: at heavy atoms they are far larger than elsewhere, and the rest would drown
// in the rounding)
// where the box's index x is on a grid of n points along an axis, and back (none: 0xffff)
fn boxed(i: u32, n: u32, m: u32) -> u32 { if (i <= m) { return i + m; } if (i + m >= n) { return i + m - n; } return 0xffffu; }

@group(0) @binding(1) var<storage, read_write> grid: array<vec2<f32>>;
@compute @workgroup_size(NT)
fn whole(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let ax = P.axis;
    let n = LEN;
    let L = LINES;
    let total = P.n.x * P.n.y * P.n.z;
    let step = select(select(1u, P.n.z, ax == 1u), P.n.y * P.n.z, ax == 0u);
    let line = flat(wg) * L;
    let lines = P.fields * (total / n);
    for (var e = t; e < L * n; e += NT) {
        let l = line + e / n;
        let i = l % (total / n);
        var v = vec2<f32>(0.0);
        if (l < lines) { v = grid[l / (total / n) * total + i / step * step * n + i % step + e % n * step]; }
        xw[e] = v;
    }
    workgroupBarrier();
    transform(t, true);
    for (var e = t; e < L * n; e += NT) {
        let l = line + e / n;
        let i = l % (total / n);
        if (l < lines) { grid[l / (total / n) * total + i / step * step * n + i % step + e % n * step] = xw[e]; }
    }
}

@group(0) @binding(2) var<storage, read> place: array<u32>;           // per box position: the beam's number + 1, or 0
@group(0) @binding(3) var<storage, read_write> vecs: array<u32>;      // the vectors, beams of each in a row
@group(0) @binding(4) var<storage, read> dir: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> A_: array<vec2<f32>>;  // [field][x of the grid][y of the box][z of the box]
@group(0) @binding(6) var<storage, read_write> C_: array<vec2<f32>>;  // [field][x of the grid][y of the grid][z of the box]
@group(0) @binding(7) var<storage, read> pot: array<vec2<f32>>;
@group(0) @binding(8) var<storage, read_write> fresh: array<vec2<f32>>;  // the new vector of each direction
@group(0) @binding(9) var<storage, read> glow: array<vec2<f32>>;
@group(0) @binding(10) var<storage, read_write> part: array<f32>;

fn of_field(f: u32) -> u32 { return P.first + select(f, (P.field + f) / P.rank, P.light != 0u); }
@compute @workgroup_size(NT)
fn x_up(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let n = LEN;
    let L = LINES;
    let M = 2u * P.m + 1u;
    let line = flat(wg) * L;
    let lines = P.fields * M.y * M.z;
    for (var e = t; e < L * n; e += NT) {
        let l = line + e / n;
        let x = boxed(e % n, n, P.m.x);
        var v = vec2<f32>(0.0);
        if (l < lines && x != 0xffffu) {
            let f = l / (M.y * M.z);
            let yz = l % (M.y * M.z);
            let b = place[x * M.y * M.z + yz];
            if (b > 0u) {
                let h = vec3<f32>(vec3<i32>(i32(x), i32(yz / M.z), i32(yz % M.z)) - vec3<i32>(P.m));
                v = beam(h, dir[of_field(f)].xyz).s / SCALE * unpack2x16float(vecs[f * P.vec_step + P.vec_from + b - 1u]);
            }
        }
        xw[e] = v;
    }
    workgroupBarrier();
    transform(t, true);
    for (var e = t; e < L * n; e += NT) {
        let l = line + e / n;
        if (l < lines) { A_[(l / (M.y * M.z) * n + e % n) * M.y * M.z + l % (M.y * M.z)] = xw[e]; }
    }
}
@compute @workgroup_size(NT)
fn y_up(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let n = LEN;
    let L = LINES;
    let M = 2u * P.m + 1u;
    let line = flat(wg) * L;
    let lines = P.fields * P.n.x * M.z;
    for (var e = t; e < L * n; e += NT) {
        let l = line + e / n;
        let y = boxed(e % n, n, P.m.y);
        var v = vec2<f32>(0.0);
        if (l < lines && y != 0xffffu) { v = A_[(l / M.z * M.y + y) * M.z + l % M.z]; }
        xw[e] = v;
    }
    workgroupBarrier();
    transform(t, true);
    for (var e = t; e < L * n; e += NT) {
        let l = line + e / n;
        if (l < lines) { C_[(l / M.z * n + e % n) * M.z + l % M.z] = xw[e]; }
    }
}
fn z_in(t: u32, line: u32, lines: u32, n: u32, L: u32, Mz: u32) {
    for (var e = t; e < L * n; e += NT) {
        let l = line + e / n;
        let z = boxed(e % n, n, P.m.z);
        var v = vec2<f32>(0.0);
        if (l < lines && z != 0xffffu) { v = C_[l * Mz + z]; }
        xw[e] = v;
    }
    workgroupBarrier();
}
@compute @workgroup_size(NT)
fn z_there(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let n = LEN;
    let L = LINES;
    let Mz = 2u * P.m.z + 1u;
    let line = flat(wg) * L;
    let xy = P.n.x * P.n.y;
    z_in(t, line, P.fields * xy, n, L, Mz);
    for (var i = 0u; i < 4u; i++) {                 // there and back again
        if (i == 2u) {
            for (var e = t; e < L * n; e += NT) { xw[e] = cmul(xw[e], pot[(line + e / n) % xy * n + e % n]); }
            workgroupBarrier();
        }
        one(t, select(3u - i, i, i < 2u), i < 2u);
    }
    for (var e = t; e < L * n; e += NT) {
        let l = line + e / n;
        let z = boxed(e % n, n, P.m.z);
        if (l < P.fields * xy && z != 0xffffu) { C_[l * Mz + z] = xw[e] / f32(LEN); }
    }
}
@compute @workgroup_size(NT)
fn y_down(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let n = LEN;
    let L = LINES;
    let M = 2u * P.m + 1u;
    let line = flat(wg) * L;
    let lines = P.fields * P.n.x * M.z;
    for (var e = t; e < L * n; e += NT) {
        let l = line + e / n;
        var v = vec2<f32>(0.0);
        if (l < lines) { v = C_[(l / M.z * n + e % n) * M.z + l % M.z]; }
        xw[e] = v;
    }
    workgroupBarrier();
    transform(t, false);
    for (var e = t; e < L * n; e += NT) {
        let l = line + e / n;
        let y = boxed(e % n, n, P.m.y);
        if (l < lines && y != 0xffffu) { A_[(l / M.z * M.y + y) * M.z + l % M.z] = xw[e] / f32(LEN); }
    }
}
@compute @workgroup_size(NT)
fn x_down(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let n = LEN;
    let L = LINES;
    let M = 2u * P.m + 1u;
    let line = flat(wg) * L;
    let lines = P.fields * M.y * M.z;
    for (var e = t; e < L * n; e += NT) {
        let l = line + e / n;
        var v = vec2<f32>(0.0);
        if (l < lines) { v = A_[(l / (M.y * M.z) * n + e % n) * M.y * M.z + l % (M.y * M.z)]; }
        xw[e] = v;
    }
    workgroupBarrier();
    transform(t, false);
    let share = 1.0 / f32(LEN);
    for (var e = t; e < L * n; e += NT) {
        let l = line + e / n;
        let x = boxed(e % n, n, P.m.x);
        if (l >= lines || x == 0xffffu) { continue; }
        let f = l / (M.y * M.z);
        let yz = l % (M.y * M.z);
        let b = place[x * M.y * M.z + yz];
        if (b == 0u) { continue; }
        let h = vec3<f32>(vec3<i32>(i32(x), i32(yz / M.z), i32(yz % M.z)) - vec3<i32>(P.m));
        let B = beam(h, dir[of_field(f)].xyz);
        let q = unpack2x16float(vecs[f * P.vec_step + P.vec_from + b - 1u]) / SCALE;
        fresh[f * P.beams + b - 1u] = B.s * share * xw[e] + cmul(B.own, q);
    }
}
var<workgroup> acc: array<f32, NT>;
@compute @workgroup_size(NT)
fn z_light(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let n = LEN;
    let L = LINES;
    let xy = P.n.x * P.n.y;
    let groups = (xy + L - 1u) / L;                 // for a field
    let id = flat(wg);
    let line = id % groups * L;
    let from_ = id / groups * xy;
    // (lines past the field's last are left out)
    for (var e = t; e < L * n; e += NT) {
        let z = boxed(e % n, n, P.m.z);
        var v = vec2<f32>(0.0);
        if (line + e / n < xy && z != 0xffffu) { v = C_[(from_ + line + e / n) * (2u * P.m.z + 1u) + z]; }
        xw[e] = v;
    }
    workgroupBarrier();
    transform(t, true);
    for (var site = 0u; site < P.sites; site++) {
        var s = 0.0;
        for (var e = t; e < L * n; e += NT) {
            let l = line + e / n;
            if (l < xy) { s += glow[(site * xy + l) * n + e % n].x * dot(xw[e], xw[e]); }
        }
        acc[t] = s;
        workgroupBarrier();
        // (16 threads add 16 each, one adds theirs)
        if (t < 16u) { var a = 0.0; for (var i = t; i < NT; i += 16u) { a += acc[i]; } acc[t] = a; }
        workgroupBarrier();
        if (t == 0u) {
            var a = 0.0;
            for (var i = 0u; i < 16u; i++) { a += acc[i]; }
            part[((P.field + id / groups) * groups + id % groups) * P.sites + site] = a / f32(xy * n);
        }
        workgroupBarrier();
    }
}
//#rest
@group(0) @binding(1) var<storage, read_write> grid: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> atom: array<Atom>;
@group(0) @binding(3) var<storage, read_write> vecs: array<u32>;
@group(0) @binding(4) var<storage, read> dir: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> curve: array<vec4<f32>>;     // per kind of atom and dq: potential, light
@group(0) @binding(6) var<storage, read> hkl: array<u32>;
@group(0) @binding(7) var<storage, read_write> some: array<vec2<f32>>;   // sums of parts of the beams
@group(0) @binding(8) var<storage, read_write> fresh: array<vec2<f32>>;
@group(0) @binding(9) var<storage, read_write> H: array<vec2<f32>>;      // [direction][column j][row], p + 1 rows
@group(0) @binding(10) var<storage, read_write> now: array<vec2<f32>>;   // what to take off the new vector, then 1 / its length
@group(0) @binding(11) var<storage, read_write> work: array<vec2<f32>>;  // per direction: G or h M, E, X, two more, the waves
@group(0) @binding(13) var<storage, read> part: array<f32>;
@group(0) @binding(14) var<storage, read_write> result: array<f32>;
@group(0) @binding(12) var<storage, read> shuffle: array<u32>;         // rows of 16 beams in random order, twice
@group(0) @binding(15) var<storage, read_write> waves: array<u32>;
@group(0) @binding(16) var<storage, read_write> sketch: array<u32>;    // [direction][vector][bin]
fn index(b: u32) -> vec3<f32> { let c = hkl[b]; return vec3<f32>(f32(c & 1023u), f32((c >> 10u) & 1023u), f32(c >> 20u)) - vec3<f32>(P.m); }

@compute @workgroup_size(NT)
fn table(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let e = flat(wg) * NT + t;
    let total = P.n.x * P.n.y * P.n.z;
    if (e >= total * P.fields) { return; }
    let i = vec3<u32>(e % total / (P.n.y * P.n.z), e / P.n.z % P.n.y, e % P.n.z);
    let h = vec3<i32>(i) - select(vec3<i32>(0), vec3<i32>(P.n), 2u * i > P.n);
    var v = vec2<f32>(0.0);
    if (all(abs(h) <= vec3<i32>(P.most))) {
        let x = vec3<f32>(h);
        let q = min(length(x.x * P.r0.xyz + x.y * P.r1.xyz + x.z * P.r2.xyz) / P.dq, f32(P.nq) - 1.001);
        let c = u32(q);
        for (var j = 0u; j < P.atoms; j++) {
            let a = atom[j];
            let f = dot(x, a.x);
            let p = -2.0 * PI * (f - round(f));
            let S = vec2<f32>(cos(p), sin(p));
            let y = mix(curve[a.kind * P.nq + c], curve[a.kind * P.nq + c + 1u], q - f32(c));
            if (P.light != 0u) { if (a.site == e / total) { v += a.light * y.z * S; } } else { v += a.occ * cmul(y.xy, S); }
        }
        // (the mean potential is in the wavelength, and its absorption in `mean`)
        if (P.light == 0u && all(h == vec3<i32>(0))) { v = vec2<f32>(0.0); }
    }
    grid[e] = v;
}
@compute @workgroup_size(NT)
fn start(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let e = flat(wg) * NT + t;
    if (e >= P.dirs * P.beams) { return; }
    let h = index(e % P.beams);
    let alone = all(h == vec3<f32>(0.0));
    vecs[e / P.beams * P.vec_step + e % P.beams] = select(0u, half(vec2<f32>(SCALE, 0.0)), alone);
}

// The new vector is made independent of those before it, not by products over all beams but over a sketch of each vector: its
// numbers added up with random signs into 512 sums, twice over (randomized Gram-Schmidt, Balabanov and Grigori 2022). So the
// vectors themselves are read only once, by `less`. They come out nearly orthogonal; `gram` measures what is left exactly.
const BINS = 512u;
const ROW = 16u;                                    // beams that stay together, one in each of 16 neighboring sums
var<workgroup> parts: array<vec2<f32>, 2048>;
var<workgroup> sums: array<vec2<f32>, NT>;
var<workgroup> bins: array<vec2<f32>, BINS>;
var<workgroup> h_: array<vec2<f32>, 128>;
fn old(d: u32, k: u32, b: u32) -> vec2<f32> { return unpack2x16float(vecs[d * P.vec_step + k * P.beams + b]) / SCALE; }
fn sign_(b: u32, twice: u32) -> f32 {
    var x = (b + twice * 0x9e3779b9u) * 0x85ebca6bu;
    x = (x ^ (x >> 13u)) * 0xc2b2ae35u;
    return select(-0.70710678, 0.70710678, ((x >> 16u) & 1u) == 1u);
}
@compute @workgroup_size(NT)
fn project(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let d = flat(wg);
    let rows = (P.beams + ROW - 1u) / ROW;
    let groups = BINS / ROW;
    let own = d * (P.p + 1u) * BINS;
    let N = P.p + 1u;
    let J = P.j + 1u;
    for (var i = t; i < BINS; i += NT) {
        // of the new vector, and of the last one as it was stored (what it should be is not exact enough)
        var s = vec2<f32>(0.0);
        var l = vec2<f32>(0.0);
        for (var twice = 0u; twice < 2u; twice++) {
            for (var r = i / ROW; r < rows; r += groups) {
                let b = shuffle[twice * rows + r] * ROW + i % ROW;
                if (b < P.beams) { let w = sign_(b, twice); s += w * fresh[d * P.beams + b]; l += w * old(d, P.j, b); }
            }
        }
        bins[i] = s;
        sketch[own + P.j * BINS + i] = half(LOUD * l);
    }
    if (t < 128u) { h_[t] = vec2<f32>(0.0); }
    storageBarrier();
    workgroupBarrier();
    for (var twice = 0u; twice < 2u; twice++) {
        for (var k0 = 0u; k0 < J; k0 += 8u) {
            for (var q = 0u; q < 8u; q++) {
                var s = vec2<f32>(0.0);
                if (k0 + q < J) { for (var i = t; i < BINS; i += NT) { s += cmulc(unpack2x16float(sketch[own + (k0 + q) * BINS + i]), bins[i]); } }
                parts[t * 8u + q] = s / LOUD;
            }
            workgroupBarrier();
            // (256 numbers for each: a thread adds eight, then eight threads 32)
            var a = vec2<f32>(0.0);
            for (var i = 0u; i < 8u; i++) { a += parts[(t / 8u * 8u + i) * 8u + t % 8u]; }
            sums[t] = a;
            workgroupBarrier();
            if (t < 8u && k0 + t < J) {
                var c = vec2<f32>(0.0);
                for (var i = 0u; i < 32u; i++) { c += sums[i * 8u + t]; }
                parts[k0 + t] = c;                  // (kept until the next round overwrites it)
                col_[k0 + t] = c;
            }
            workgroupBarrier();
        }
        for (var i = t; i < BINS; i += NT) {
            var x = bins[i];
            for (var k = 0u; k < J; k++) { x -= cmul(col_[k], unpack2x16float(sketch[own + k * BINS + i]) / LOUD); }
            bins[i] = x;
        }
        if (t < J) { h_[t] += col_[t]; }
        workgroupBarrier();
    }
    var s = 0.0;
    for (var i = t; i < BINS; i += NT) { s += dot(bins[i], bins[i]); }
    sums[t] = vec2<f32>(s, 0.0);
    workgroupBarrier();
    if (t < 16u) { var a = 0.0; for (var i = t; i < NT; i += 16u) { a += sums[i].x; } parts[t] = vec2<f32>(a, 0.0); }
    workgroupBarrier();
    var l = 0.0;
    for (var i = 0u; i < 16u; i++) { l += parts[i].x; }
    l = sqrt(max(l, 1e-20));
    let col = (d * P.p + P.j) * N;
    if (t < J) { H[col + t] = h_[t]; now[d * (N + 1u) + t] = h_[t]; }
    if (t == 0u) { H[col + J] = vec2<f32>(l, 0.0); now[d * (N + 1u) + N] = vec2<f32>(1.0 / l, 0.0); }
}
const LOUD = 256.0;                                 // of the sketches in half precision
@compute @workgroup_size(NT)
fn less(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let e = flat(wg) * NT + t;
    if (e >= P.dirs * P.beams) { return; }
    let d = e / P.beams;
    let b = e % P.beams;
    let c = d * (P.p + 2u);
    var x = fresh[e];
    for (var k = 0u; k <= P.j; k++) { x -= cmul(now[c + k], old(d, k, b)); }
    vecs[d * P.vec_step + (P.j + 1u) * P.beams + b] = half(SCALE * now[c + P.p + 1u].x * x);
}

// The products of all pairs of vectors, over the beams: O = Q* Q, and G = Q* (1/m) Q. A group holds 16 beams of all vectors at a
// time, and a thread the sums of some of the pairs. (Beam by beam in the group's memory: neighboring threads then read
// neighboring numbers, and not all from the same bank)
const HELD = 16u;
const SPAN = 1024u;
var<workgroup> q_: array<vec2<f32>, 2048>;
var<workgroup> m_: array<f32, HELD>;
var<private> mine: array<vec4<f32>, 34>;
var<private> pair: array<vec2<u32>, 34>;
fn pair_of(e: u32) -> vec2<u32> {
    var a = u32((sqrt(8.0 * f32(e) + 1.0) - 1.0) / 2.0);
    if (a * (a + 1u) / 2u > e) { a--; }
    if ((a + 1u) * (a + 2u) / 2u <= e) { a++; }
    return vec2<u32>(a, e - a * (a + 1u) / 2u);
}
@compute @workgroup_size(NT)
fn gram(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let N = P.p + 1u;
    let pairs = N * (N + 1u) / 2u;
    let groups = (P.beams + SPAN - 1u) / SPAN;
    let id = flat(wg);
    let d = id / groups;
    var n = 0u;
    for (var e = t; e < pairs; e += NT) { pair[n] = pair_of(e); mine[n] = vec4<f32>(0.0); n++; }
    let u = dir[P.first + d].xyz;
    for (var b0 = id % groups * SPAN; b0 < min((id % groups + 1u) * SPAN, P.beams); b0 += HELD) {
        for (var e = t; e < N * HELD; e += NT) {
            let b = b0 + e % HELD;
            var v = vec2<f32>(0.0);
            if (b < P.beams) { v = old(d, e / HELD, b); }
            q_[e % HELD * N + e / HELD] = v;
        }
        if (t < HELD) { var w = 0.0; if (b0 + t < P.beams) { w = beam(index(b0 + t), u).true_; } m_[t] = w; }
        workgroupBarrier();
        for (var i = 0u; i < n; i++) {
            var s = vec4<f32>(0.0);
            for (var b = 0u; b < HELD; b++) { let x = cmulc(q_[b * N + pair[i].y], q_[b * N + pair[i].x]); s += vec4<f32>(x, m_[b] * x); }
            mine[i] += s;
        }
        workgroupBarrier();
    }
    for (var i = 0u; i < n; i++) { some[2u * (id * pairs + t + i * NT)] = mine[i].xy; some[2u * (id * pairs + t + i * NT) + 1u] = mine[i].zw; }
}
fn size_() -> u32 { return P.p * (5u * P.p + P.rank); }
@compute @workgroup_size(NT)
fn gram_total(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let N = P.p + 1u;
    let pairs = N * (N + 1u) / 2u;
    let groups = (P.beams + SPAN - 1u) / SPAN;
    let d = flat(wg);
    let G = d * size_();
    let O = G + P.p * P.p;                          // p rows of p + 1
    for (var e = t; e < pairs; e += NT) {
        var o = vec2<f32>(0.0);
        var g = vec2<f32>(0.0);
        for (var c = 0u; c < groups; c++) { let i = 2u * ((d * groups + c) * pairs + e); o += some[i]; g += some[i + 1u]; }
        let a = pair_of(e);                         // conj(q_y) q_x: row y, column x
        if (a.y < P.p) {
            work[O + a.y * N + a.x] = o;
            if (a.x < P.p) {
                work[O + a.x * N + a.y] = vec2<f32>(o.x, -o.y);
                work[G + a.y * P.p + a.x] = g;
                work[G + a.x * P.p + a.y] = vec2<f32>(g.x, -g.y);
            }
        }
    }
}

// The solution in the space of the vectors: K Q = Q' H with one vector more in Q', so M = G^-1 (Q* Q') H - 1/2, and
// z(0) = G^-1 Q* q0. G is positive definite: no pivots.
var<workgroup> row_: array<vec2<f32>, 256>;
var<workgroup> col_: array<vec2<f32>, 128>;
@compute @workgroup_size(NT)
fn system(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let d = flat(wg);
    let p = P.p;
    let G = d * size_();
    let W = 2u * p + 1u;
    let S = d * W * p;
    for (var e = t; e < p * p; e += NT) {
        let r = e / p;
        let c = e % p;
        some[S + r * W + c] = work[G + e];
        var x = vec2<f32>(0.0);
        for (var k = 0u; k <= c + 1u; k++) { x += cmul(work[G + p * p + r * (p + 1u) + k], H[(d * p + c) * (p + 1u) + k]); }
        some[S + r * W + p + c] = x;
    }
    if (t < p) { some[S + t * W + 2u * p] = work[G + p * p + t * (p + 1u)]; }
    storageBarrier();
    workgroupBarrier();
    for (var i = 0u; i < p; i++) {
        for (var c = t; c < W; c += NT) { row_[c] = some[S + i * W + c]; }
        if (t < p) { col_[t] = some[S + t * W + i]; }
        workgroupBarrier();
        let cols = W - i - 1u;
        let inv = cdiv(vec2<f32>(1.0, 0.0), row_[i]);
        for (var e = t; e < p * cols; e += NT) {
            let r = e / cols;
            let c = i + 1u + e % cols;
            let x = cmul(inv, row_[c]);
            if (r == i) { some[S + r * W + c] = x; } else { some[S + r * W + c] -= cmul(col_[r], x); }
        }
        storageBarrier();
        workgroupBarrier();
    }
}

// X, the integral of z z* over the depth: over a step so small that nothing is missed, then twice as far each time,
//     X <- X + E X E*,   E <- E E,   E = exp(h M)
// No mode can be too fast or too strongly absorbed for that. Then X as few waves: a Cholesky factor with pivots.
var<workgroup> left: array<f32, 128>;
@compute @workgroup_size(NT)
fn small(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let d = flat(wg);
    let p = P.p;
    let pp = p * p;
    let A = d * size_();                            // h M (G is not needed any more)
    let E = A + pp;
    let X = E + pp;
    let Y = X + pp;
    let T = Y + pp;                                 // E's columns as rows
    let F = T + pp;
    let W = 2u * p + 1u;
    let S = d * W * p;
    for (var e = t; e < pp; e += NT) {
        let one = vec2<f32>(select(0.0, 1.0, e / p == e % p), 0.0);
        let a = P.h * (some[S + e / p * W + p + e % p] - 0.5 * one);
        work[A + e] = a;
        work[E + e] = one + 0.25 * a;
    }
    storageBarrier();
    workgroupBarrier();
    // E by its series:  1 + A (1 + A / 2 (1 + A / 3 (1 + A / 4))).  Then the doublings. In a product neighboring threads read the
    // same number of the left matrix and neighboring ones of the right
    let series = 3u;
    for (var n = 0u; n < series + 3u * P.steps; n++) {
        if (n == series) {
            // (the first step: z z* at its two ends)
            if (t < p) {
                var z = vec2<f32>(0.0);
                for (var c = 0u; c < p; c++) { z += cmul(work[E + t * p + c], some[S + c * W + 2u * p]); }
                col_[t] = z;
                row_[t] = some[S + t * W + 2u * p];
            }
            workgroupBarrier();
            for (var e = t; e < pp; e += NT) { work[X + e] = 0.5 * P.h * (cmulc(row_[e % p], row_[e / p]) + cmulc(col_[e % p], col_[e / p])); }
            storageBarrier();
            workgroupBarrier();
        }
        // 0: E = 1 + A E / k,  1: Y = E X,  2: X += Y E*,  3: E = E E
        let does = select(1u + (n - series) % 3u, 0u, n < series);
        if (does == 2u) { for (var e = t; e < pp; e += NT) { let x = work[E + e % p * p + e / p]; work[T + e] = vec2<f32>(x.x, -x.y); } storageBarrier(); }
        workgroupBarrier();
        let left_ = select(select(E, Y, does == 2u), A, does == 0u);
        let right = select(select(E, X, does == 1u), T, does == 2u);
        let share = select(1.0, 1.0 / f32(3u - min(n, 2u)), does == 0u);
        for (var e = t; e < pp; e += NT) {
            let i = left_ + e / p * p;
            let j = right + e % p;
            var x = vec2<f32>(0.0);
            for (var k = 0u; k < p; k++) { x += cmul(work[i + k], work[j + k * p]); }
            x *= share;
            if (does == 2u) { x += work[X + e]; }
            if (does == 0u && e / p == e % p) { x.x += 1.0; }
            // (E is read while it is made: kept aside, in Y or T)
            if (does == 1u) { work[Y + e] = x; } else if (does == 2u) { work[X + e] = x; } else { work[T + e] = x; }
        }
        storageBarrier();
        workgroupBarrier();
        if (does == 0u || does == 3u) { for (var e = t; e < pp; e += NT) { work[E + e] = work[T + e]; } storageBarrier(); }
        workgroupBarrier();
    }
    if (t < p) { left[t] = work[X + t * p + t].x; }
    workgroupBarrier();
    for (var l = 0u; l < P.rank; l++) {
        // (the largest kept as a number: Direct3D's compiler gives up on left[i] > left[top])
        var top = 0u;
        var most = left[0];
        for (var i = 1u; i < p; i++) { let x = left[i]; if (x > most) { top = i; most = x; } }
        if (t < p) {
            var s = work[X + t * p + top];
            for (var i = 0u; i < l; i++) { s -= cmulc(work[F + i * p + top], work[F + i * p + t]); }
            col_[t] = select(vec2<f32>(0.0), s / sqrt(max(most, 1e-30)), most > 1e-12);
        }
        workgroupBarrier();
        if (t < p) { work[F + l * p + t] = col_[t]; left[t] = select(left[t] - dot(col_[t], col_[t]), 0.0, t == top); }
        storageBarrier();
        workgroupBarrier();
    }
}

var<private> v_: array<vec2<f32>, 128>;
@compute @workgroup_size(NT)
fn combine(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let e = flat(wg) * NT + t;
    if (e >= P.dirs * P.beams) { return; }
    let d = e / P.beams;
    let b = e % P.beams;
    let F = d * size_() + 5u * P.p * P.p;
    for (var k = 0u; k < P.p; k++) { v_[k] = old(d, k, b); }
    for (var l = 0u; l < P.rank; l++) {
        var x = vec2<f32>(0.0);
        for (var k = 0u; k < P.p; k++) { x += cmul(work[F + l * P.p + k], v_[k]); }
        waves[(d * P.rank + l) * P.beams + b] = half(SCALE * x);
    }
}
@compute @workgroup_size(NT)
fn finish(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let d = flat(wg);
    for (var site = t; site < P.sites; site += NT) {
        var a = 0.0;
        for (var i = 0u; i < P.rank * P.fields; i++) { a += part[(d * P.rank * P.fields + i) * P.sites + site]; }
        result[(P.first + d) * P.sites + site] = a;
    }
}
