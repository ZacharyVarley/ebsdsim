// Tiles: neighboring directions share the beams that are strong anywhere in their tile. The other
// near beams are folded into them once per tile, beams far from the sphere are already in the
// atoms (sim/optic.zig Tiled). The light of a direction then is a problem of M beams: its wave's
// decay into the crystal is followed in a space of NF functions (tiles.zig says which).
//
//   table  coupling and light between two beams, over all differences of beams
//   rank   the near beams of each tile, by strength, and the mean response of those to be folded. A large cell has
//          more of them than can be put in order: the weakest follow as they come
//   raw    the matrices of the M strongest
//   fold   beams from..to of the ranking into the O strongest
//   solve  the light of 8 directions of a tile
//
// An atom's light starts within the reach of its thermal motion. It is taken from a few spots there,
// placed and weighted so that they give the atom's light curve (tiles.zig): a direction's light is
// the sum over the spots of |wave at the spot|², for each site its own. So a tile has two matrices: the
// coupling of beam to beam, M x M, and the beams' phases at the spots, a row for each spot.
//
// With many atoms that is a lot of rows. When only the light of all atoms together is wanted, it takes one matrix
// between beams instead, M x M for any crystal: T(c, a) = the light's Fourier coefficient of a - c. The few atoms
// that give much of the light keep their spots (their rows follow the matrix, from P.lit on), but not for the beams
// that are too weak to be put in order: there the matrix stands for all atoms. The matrix kept is T + 2 Y + D, of which
// the real part of y* (..) y counts: Y = T (folded beams), and D the light of the folded beams themselves, each alone (what
// two of them have in common is left out: with many atoms it averages away).
// P.lit is 0 when all of the light comes from spots.
//
// Kernels take seconds to compile, so that these are the same for every crystal and nearly all for every level: what
// differs is in P. Only `solve` is written for its number of beams (M), and `fold` and `pair` for the number they
// fold into (O).
//
// tiles.zig writes the constants before this text: M, NF, ALL, STEPS, and for `fold` O, Q, SR, SC.
// It also writes out the lines that begin with @P (once per direction of a group, $ its number), @R and
// @C (rows and columns that a thread of `fold` holds), @H (both: $ = $i SC + $j), @E (table entries a
// thread looks up at once), @U (8 entries read together, because a thread that waits for one at a time is slow) and @V (@U for
// every @P: $u, $p). Variables, not arrays, because compilers keep indexed arrays in slow memory.

const PI = 3.14159265358979;
const NEAR = 2048u;
const TOP = 48u;
// a tile's list (P.stride long): how many, the M strongest beams (g, 1 / window), then all: mean response (3), code
const PIX = PX;
const NF2 = NF * NF;
const VECS = 2u * (ALL + NF);

struct Par {
    k: f32, s: f32, reach: f32, mean: f32,     // s: pi times the escape length; mean: absorption, 1 / escape length
    a: f32, down: f32, G: f32, dq: f32,
    v0: vec2<f32>, beams: u32, zero: u32,
    m: vec3<i32>, mid: i32,
    size: u32, atoms: u32, part_to: u32, rows: u32,     // rows: of the spots, filled up to a multiple of 64
    r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>,
    start: u32, stop: u32, first: u32, nq: u32,
    sites: u32, site_at: u32,
    pairs: u32, spare: u32,                    // see `pair`; rows of a tile's matrices kept free for it
    loss: f32,                                 // how much folding keeps of what atoms absorb between two beams (see `sound`)
    nears: u32, stride: u32, lit: u32, upto: u32, lamp_at: u32, keep: u32,          // keep: beams that are solved, M of `solve`                 // room in a tile's list
}
struct Place { x: vec3<f32>, occ: f32, kind: u32, light: f32, all: f32 }
struct Spot { x: vec3<f32>, amp: f32, off: vec2<f32>, site: u32 }     // of an atom at x (fractions of the cell), off: from there, across the tile's direction, nm

@group(0) @binding(0) var<uniform> P: Par;
@group(0) @binding(1) var<storage, read> beam: array<vec4<f32>>;       // g, 1 / window
@group(0) @binding(2) var<storage, read> code: array<i32>;
@group(0) @binding(3) var<storage, read> tab: array<vec2<u32>>;        // per difference d: A, B with K(d) = A + B, K(-d) = A - B. Half precision
@group(0) @binding(4) var<storage, read> tile: array<vec4<f32>>;       // center, radius
@group(0) @binding(5) var<storage, read_write> near_out: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> near: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> mat_out: array<u32>;
@group(0) @binding(8) var<storage, read> mat: array<u32>;
@group(0) @binding(9) var<storage, read> job: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read_write> store: array<u32>;
@group(0) @binding(11) var<storage, read_write> out: array<f32>;
@group(0) @binding(12) var<storage, read_write> tab_out: array<vec2<u32>>;
@group(0) @binding(13) var<storage, read> atom: array<Place>;
@group(0) @binding(14) var<storage, read> curve: array<vec4<f32>>;
@group(0) @binding(15) var<storage, read_write> list: array<vec2<f32>>;
@group(0) @binding(17) var<storage, read> spots: array<Spot>;
@group(0) @binding(16) var<storage, read> lamp: array<u32>;            // per difference d: T(d) of the atoms in the matrix, then of all. Half precision
@group(0) @binding(15) var<storage, read_write> lamp_out: array<u32>;

// (rounded here: pack2x16float may cut off instead)
fn half(x: vec2<f32>) -> u32 { return pack2x16float(bitcast<vec2<f32>>((bitcast<vec2<u32>>(x) + 0x1000u) & vec2<u32>(0xffffe000u))); }
fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
fn cmulc(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return vec2<f32>(a.x * b.x + a.y * b.y, a.x * b.y - a.y * b.x); }   // conj(a) b
// of a table entry: the coupling K(d), or K(-d) with sign -1
fn couple(k: vec2<u32>, sign: f32) -> vec2<f32> { return unpack2x16float(k.x) + sign * unpack2x16float(k.y); }
// the same for folding. K = i V - W, V and W (what the atoms absorb) the coefficients of real functions: with W times loss
fn passed(k: vec2<u32>, sign: f32) -> vec2<f32> {
    return unpack2x16float(k.x) * vec2<f32>(P.loss, 1.0) + sign * unpack2x16float(k.y) * vec2<f32>(1.0, P.loss);
}
// the matrices of tile b begin here, the spots' after the coupling's M x M entries
fn matrix(b: u32) -> u32 { return b * (P.keep + P.rows + P.spare) * P.keep; }
fn cinv(a: vec2<f32>) -> vec2<f32> { return vec2<f32>(a.x, -a.y) / dot(a, a); }
fn log1p(z: f32) -> f32 { return select(log(1.0 + z), z * (1.0 - z * (0.5 - z * (0.33333333 - z * (0.25 - 0.2 * z)))), abs(z) < 0.05); }
fn site_of(spot: u32) -> u32 { return mat[P.site_at + spot]; }
// where the entry of row c and column a of a matrix is
fn cell(c: u32, a: u32) -> u32 { return select(a * P.keep + c, c * P.keep + a, BY_ROWS); }
fn erf(x: f32) -> f32 {
    let z = abs(x);
    let t = 1.0 / (1.0 + 0.5 * z);
    let r = 1.0 - t * exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
    return select(-r, r, x >= 0.0);
}

// Can no wave of this direction gain electrons? With y' = S y the number of electrons |y|^2 only falls when the
// Hermitian part of S is negative: -S - S* (in `loses`, the lower half is enough) has Cholesky factors. With
// all beams that is so. An atom absorbs |m + f|^2 = |m|^2 + 2 Re m* f + |f|^2, m from the near beams and f from
// the folded ones. Folding keeps the first two, since the last costs too much, and where heavy atoms push a
// wave away, f near -m, the sum falls below zero: in up to a few directions in a hundred a wave grows without end.
// These are marked, and solved again (stubborn.zig) with loss 1/2, half of the second term. That is right for
// f = -m, and not below zero before. If a wave still grows then loss 0 is left, when nothing can.
// The other cause is rounding, once the first functions hold all there is and the next are noise. So the
// last time only the functions are used up to which there are factors.
var<private> loses: array<vec2<f32>, NF2>;
fn sound() -> u32 {
    for (var k = 0u; k < NF; k++) {
        let d = loses[k * NF + k].x;
        if (!(d > 0.0)) { return k; }
        for (var i = k + 1u; i < NF; i++) {
            for (var j = k + 1u; j <= i; j++) { loses[i * NF + j] -= cmulc(loses[j * NF + k], loses[i * NF + k]) / d; }
        }
    }
    return NF;
}
// an entry of S when only the first n functions are used
fn cut(e: u32, n: u32, x: vec2<f32>) -> vec2<f32> {
    let i = e / NF;
    let j = e % NF;
    return select(vec2<f32>(select(0.0, -1.0, i == j), 0.0), x, i < n && j < n);
}

//#kernels
// ---- the crystal

// the indices that a place in the table stands for
fn hkl(e: u32) -> vec3<f32> {
    let d1 = u32(4 * P.m.y + 1);
    let d2 = u32(4 * P.m.z + 1);
    return vec3<f32>(f32(i32(e / d2 / d1) - 2 * P.m.x), f32(i32(e / d2 % d1) - 2 * P.m.y), f32(i32(e % d2) - 2 * P.m.z));
}

@compute @workgroup_size(128)
fn table(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let e = (wg.x + wg.y * 65535u) * 128u + t;
    if (e >= P.size) { return; }
    let h = hkl(e);
    let q = length(h.x * P.r0.xyz + h.y * P.r1.xyz + h.z * P.r2.xyz);
    var A = vec2<f32>(0.0);
    var B = vec2<f32>(0.0);
    var T = vec2<f32>(0.0);
    var U = vec2<f32>(0.0);
    if (q < 2.0 * P.G) {
        let x = min(q / P.dq, f32(P.nq) - 1.001);
        let i = u32(x);
        for (var j = 0u; j < P.atoms; j++) {
            let a = atom[j];
            let f = dot(h, a.x);
            let p = -2.0 * PI * (f - round(f));
            let S = vec2<f32>(cos(p), sin(p));
            let c = mix(curve[a.kind * P.nq + i], curve[a.kind * P.nq + i + 1u], x - f32(i));
            let w = a.occ * c.xy;
            A += S.x * w;
            B += S.y * vec2<f32>(-w.y, w.x);
            if (P.lit > 0u) {
            T += a.light * c.z * vec2<f32>(S.x, -S.y);
            U += a.all * c.z * vec2<f32>(S.x, -S.y);
            }
        }
    }
    if (e == P.size / 2u) { A -= P.v0; }           // the mean coupling moves all beams together
    tab_out[e] = vec2<u32>(half(A), half(B));
    if (P.lit > 0u) {
        lamp_out[e] = half(T);
        lamp_out[P.size + e] = half(U);
    }
}

// ---- the beams of a tile. Weights carry sqrt(k / (k + u.g)) at its center, which shares the wave
// equation's divisor between row and column

// weight at the point of the tile closest to the sphere, and strength per unit feed. x < 0: never near
fn strength(g: vec4<f32>, u: vec4<f32>) -> vec2<f32> {
    let p = dot(g.xyz, u.xyz);
    let gg = dot(g.xyz, g.xyz);
    let w = abs(P.s * (gg + 2.0 * P.k * p) / (P.k + p));
    let r = 1e-3 + 2.0 * P.s * u.w * sqrt(max(0.0, gg - p * p));
    let c = max(0.0, w - r) * g.w;
    if (c >= P.reach) { return vec2<f32>(-1.0, 0.0); }
    let v = exp(-c * c / 4.0) * sqrt(P.k / (P.k + p));
    return vec2<f32>(v, v * sqrt(atan2(2.0 * r, 1.0 + w * w - r * r) / (2.0 * r)));
}

// means over the pixels of a tile, the detuning w spread evenly over w0 +- r:  G = a^2 / (1 - i w)
// and, in z, a^4 / (1 + w^2) over |G|^2. In 8 pieces, a constant on each
fn spread(g: vec4<f32>, u: vec4<f32>) -> vec3<f32> {
    let p = dot(g.xyz, u.xyz);
    let gg = dot(g.xyz, g.xyz);
    let w = -P.s * (gg + 2.0 * P.k * p) / (P.k + p);
    let r = 1e-3 + 0.9 * 2.0 * P.s * u.w * sqrt(max(0.0, gg - p * p));
    let h = r / 4.0;
    let c = g.w * g.w / 2.0;
    var re = 0.0;
    var im = 0.0;
    var e = 0.0;
    for (var i = 0; i < 8; i++) {
        let y = w - r + f32(i) * h;
        let x = y + h;
        let m = y + h / 2.0;
        let a = exp(-m * m * c);
        let f = a * atan2(h, 1.0 + x * y);
        re += f;
        e += a * f;
        im += a * log1p(h * (x + y) / (1.0 + y * y));
    }
    re /= 2.0 * r;
    im /= 4.0 * r;
    e /= 2.0 * r;
    let s = P.k / (P.k + p);
    return vec3<f32>(s * re, s * im, e / (re * re + im * im + 1e-30));
}

var<workgroup> key: array<f32, NEAR>;
var<workgroup> place: array<u32, NEAR>;
var<workgroup> top: array<i32, TOP>;
var<workgroup> feed: array<f32, TOP>;
var<workgroup> found: atomic<u32>;
var<workgroup> most: atomic<u32>;
var<workgroup> info: vec2<u32>;
var<workgroup> count_: array<atomic<u32>, 256>;
// strengths in eight steps per power of two
fn grade(x: f32) -> u32 { return u32(clamp(8.0 * log2(max(x, 1e-9)) + 216.0, 0.0, 255.0)); }

@compute @workgroup_size(256)
fn rank(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let b = wg.x + wg.y * 65535u;
    let u = tile[b];
    let at = b * 2u * NEAR;                      // list: (beam, low) and then (s, -)
    atomicStore(&count_[t], 0u);              // (shared memory does not start at zero everywhere)
    workgroupBarrier();
    // how many there are of each strength: the strongest, up to NEAR, are put in order, and all up to P.nears kept
    for (var i = t; i < P.beams; i += 256u) {
        let l = strength(beam[i], u);
        if (l.x >= 0.0) { atomicAdd(&count_[select(grade(length(couple(tab[u32(code[i] + P.mid)], 1.0)) * l.y), 255u, i == P.zero)], 1u); }
    }
    workgroupBarrier();
    if (t == 0u) {
        var n = 0u;
        var e = vec2<u32>(256u);
        for (var k = 256u; k > 0u; k--) {
            n += atomicLoad(&count_[k - 1u]);
            if (n <= NEAR) { e.x = k - 1u; atomicStore(&most, n); }
            if (n <= P.nears) { e.y = k - 1u; }
        }
        info = e;
        atomicStore(&found, 0u);
    }
    let grades = workgroupUniformLoad(&info);
    let first_ = atomicLoad(&most);
    workgroupBarrier();
    for (var i = t; i < P.beams; i += 256u) {
        let l = strength(beam[i], u);
        if (l.x < 0.0) { continue; }
        let c = code[i];
        let x = length(couple(tab[u32(c + P.mid)], 1.0)) * l.y;
        let e = select(grade(x), 255u, i == P.zero);
        if (e >= grades.x) {
            let j = atomicAdd(&found, 1u);
            if (j >= first_) { continue; }
            list[at + j] = vec2<f32>(bitcast<f32>(i), l.y);
            list[at + NEAR + j] = vec2<f32>(select(x, 1.0, i == P.zero), 0.0);
        } else if (e >= grades.y) {
            near_out[b * P.stride + 1u + P.keep + atomicAdd(&most, 1u)] = vec4<f32>(spread(beam[i], u), f32(c));
        }
    }
    workgroupBarrier();
    if (t == 0u) {
        let n = min(atomicLoad(&found), first_);
        for (var k = n; k < first_; k++) { near_out[b * P.stride + 1u + P.keep + k] = vec4<f32>(0.0); }    // (none, unless the second count differs)
        info = vec2<u32>(n, atomicLoad(&most));
    }
    let kept_ = workgroupUniformLoad(&info).y;
    let n = min(workgroupUniformLoad(&info).x, NEAR);
    storageBarrier();
    var p = 64u;
    while (p < n) { p *= 2u; }
    for (var r = 0u; r < 3u; r++) {
        for (var i = t; i < p; i += 256u) {
            var x = -1.0;
            if (i < n) { x = select(list[at + NEAR + i].x, 1e30, r == 2u && bitcast<u32>(list[at + i].x) == P.zero); }
            key[i] = x;
            place[i] = i;
        }
        workgroupBarrier();
        for (var k = 2u; k <= p; k *= 2u) {
            for (var j = k / 2u; j > 0u; j /= 2u) {
                for (var e = t; e < p / 2u; e += 256u) {
                    let a = e / j * 2u * j + e % j;
                    let c = select(a + j, (a | (k - 1u)) - (a & (j - 1u)), j == k / 2u);     // the first pass of a merge compares mirrored
                    if (key[a] < key[c]) {
                        let x = key[a]; key[a] = key[c]; key[c] = x;
                        let y = place[a]; place[a] = place[c]; place[c] = y;
                    }
                }
                workgroupBarrier();
            }
        }
        if (r == 2u) { break; }
        for (var i = t; i < TOP; i += 256u) {
            top[i] = 0;
            feed[i] = 0.0;
            if (i < n) {
                let j = bitcast<u32>(list[at + place[i]].x);
                top[i] = code[j];
                feed[i] = key[i] * strength(beam[j], u).x;
            }
        }
        workgroupBarrier();
        for (var i = t; i < n; i += 256u) {
            let l = list[at + i];
            let c = code[bitcast<u32>(l.x)] + P.mid;
            var y = 0.0;
            for (var j = 0u; j < TOP; j++) {
                let d = c - top[j];
                if (d == P.mid) { continue; }    // no beam feeds itself
                let x = length(couple(tab[d], 1.0)) * feed[j];
                y += x * x;
            }
            list[at + NEAR + i].x = max(list[at + NEAR + i].x, sqrt(y / 2.0) * l.y);
        }
        workgroupBarrier();
        storageBarrier();
    }
    for (var i = t; i < n; i += 256u) {
        let j = bitcast<u32>(list[at + place[i]].x);
        let g = beam[j];
        var m = vec3<f32>(0.0);
        if (i < P.keep) { near_out[b * P.stride + 1u + i] = g; } else { m = spread(g, u); }
        near_out[b * P.stride + 1u + P.keep + i] = vec4<f32>(m, f32(code[j]));
    }
    if (t == 0u) { near_out[b * P.stride] = vec4<f32>(f32(kept_), 0.0, 0.0, 0.0); }
}

// The coupling is kept by columns, or by rows for subgroups: the threads of a product read side by side.
//   H += sum over q of K_cq G_q K_qa
//   E += sum over q of E_rq G_q K_qa: the folded beam q lights the spot r, too
// Both are done in one: the rows of H and then those of E, RP rows at once, as many as a thread's
// registers hold (thread t has SR rows and SC columns). One table entry gives an entry of `right` and,
// for the rows of H at work, one of `left`.
const RP = 16u * SR;
var<workgroup> left: array<vec2<f32>, Q * RP>;
var<workgroup> right: array<vec2<f32>, Q * O>;
var<workgroup> core: array<i32, O>;
var<workgroup> many: u32;
var<workgroup> strong: array<i32, 256>;
var<private> kept: array<vec2<f32>, SR * SC>;
var<private> across: mat2x3<f32>;    // two directions at right angles to the tile's

fn look(b: u32) {
    let u = tile[b].xyz;
    let v = normalize(cross(u, select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(u.z) < 0.7)));
    across = mat2x3<f32>(v, cross(u, v));
}
// the phase of a beam (its code) at spot r, times the spot's weight
fn shine(r: u32, c: i32) -> vec2<f32> {
    let s = spots[r];
    let h = hkl(u32(c + P.mid));
    let f = dot(h, s.x);
    let p = 2.0 * PI * (f - round(f) + dot((h.x * P.r0.xyz + h.y * P.r1.xyz + h.z * P.r2.xyz) * across, s.off));
    return s.amp * vec2<f32>(cos(p), sin(p));
}

@compute @workgroup_size(256)
fn raw(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let b = wg.x + wg.y * 65535u;
    let id = b * P.stride + 1u + P.keep;
    if (t == 0u) { many = u32(near[b * P.stride].x); }
    for (var c = t; c < P.keep; c += 256u) { strong[c] = i32(near[id + min(c, u32(near[b * P.stride].x) - 1u)].w); }
    let n = workgroupUniformLoad(&many);
    let to = matrix(b);
    for (var at = t; at < P.keep * P.keep; at += 8u * 256u) {
@U        let e$ = at + $u * 256u;
@U        let r$ = min(e$ / P.keep, P.keep - 1u);
@U        let c$ = e$ % P.keep;
@U        let k$ = tab[u32(select(strong[c$] - strong[r$], strong[r$] - strong[c$], BY_ROWS) + P.mid)];
@U        if (e$ < P.keep * P.keep) { mat_out[to + e$] = select(0u, half(couple(k$, 1.0)), r$ < n && c$ < n); }
    }
    look(b);
    for (var e = t; e < P.lit * P.keep; e += 256u) { mat_out[to + P.keep * P.keep + e] = select(0u, lamp[u32(strong[e % P.keep] - strong[e / P.keep] + P.mid)], e / P.keep < n && e % P.keep < n); }
    for (var e = t; e < (P.rows - P.lit) * P.keep; e += 256u) { mat_out[to + (P.keep + P.lit) * P.keep + e] = select(0u, half(shine(e / P.keep, strong[e % P.keep])), e % P.keep < n); }
}

@compute @workgroup_size(256)
fn fold(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let b = wg.x + wg.y * 65535u;
    let id = b * P.stride + 1u + P.keep;
    if (t == 0u) { many = min(u32(near[b * P.stride].x), P.stop); }
    for (var c = t; c < O; c += 256u) { core[c] = i32(near[id + min(c, u32(near[b * P.stride].x) - 1u)].w) - P.mid; }
    let n = workgroupUniformLoad(&many);         // (more than P.start, or there is nothing to do)
    let mine = t / 16u * SR;
    let c0 = t % 16u * SC;
    let to = matrix(b);
    let all = O + P.upto + select(0u, max(n, P.start) - P.start, P.pairs != 0u);
    look(b);
    for (var base = 0u; base < all; base += RP) {
@H        var h$ = vec2<f32>(0.0);
        for (var at = P.start; at < n; at += Q) {
@E            let f$ = t + $u * 256u;
@E            let q$ = near[id + min(at + f$ / O, n - 1u)];     // (past the end is what another crystal left)
@E            let k$ = tab[u32(i32(q$.w) - core[f$ % O])];
@E            right[f$] = select(vec2<f32>(0.0), cmul(q$.xy, passed(k$, 1.0)), at + f$ / O < n);
@E            let i$ = f$ % O - base;
@E            if (i$ < RP) { left[f$ / O * RP + i$] = passed(k$, -1.0); }
            if (base + RP > O) {
                for (var f = t; f < Q * RP; f += 256u) {
                    let i = base + f % RP;
                    if (i >= O) {
                        var x = vec2<f32>(0.0);
                        if (i >= O + P.lit && i < O + P.upto && at + f / RP < n) { x = shine(i - O - P.lit, i32(near[id + at + f / RP].w)); }
                        if ((i < O + P.lit || (i >= O + P.rows && i < all)) && at + f / RP < n) {
                            let q = near[id + at + f / RP];
                            let d = u32(i32(q.w) - i32(near[id + select(i - O, i - O - P.rows + P.start, i >= O + P.rows)].w) + P.mid);
                            x = select(2.0, 1.0, i >= O + P.rows) * unpack2x16float(lamp[P.lamp_at + d]);
                            if (i < 2u * O && P.pairs == 0u) { x += unpack2x16float(lamp[P.lamp_at + u32(P.mid)]).x * cmul(q.xy, passed(tab[d], 1.0)) * vec2<f32>(1.0, -1.0); }
                        }
                        left[f] = x;
                    }
                }
            }
            workgroupBarrier();
            for (var q = 0u; q < Q; q++) {
@R                let l$ = left[q * RP + mine + $u];
@C                let g$ = right[q * O + c0 + $u];
@R                let m$ = vec2<f32>(-l$.y, l$.x);
@H                h$ = fma(vec2<f32>(g$j.y), m$i, fma(vec2<f32>(g$j.x), l$i, h$));
            }
            workgroupBarrier();
        }
        if (P.pairs != 0u) {
@H        kept[$] = h$;
        for (var i = 0u; i < SR * SC; i++) {
            let r = base + mine + i / SC;
            if (r >= O + P.rows && r < all) { mat_out[to + (P.keep + P.rows) * P.keep + (r - O - P.rows) * O + c0 + i % SC] = half(kept[i]); }
        }
        }
@H        { let r = base + mine + $iu; let c = c0 + $ju; if (r < min(all, O + P.rows)) { let e = to + select(P.keep * P.keep + (r - O) * P.keep + c, cell(r, c), r < O); mat_out[e] = half(unpack2x16float(mat_out[e]) + h$); } }
        storageBarrier();
    }
}

//#pair
// The light that two folded beams make together, for those of this pass: sum over q', q of conj(G K_q'c) T(q', q) G K_qa.
// The sum over q is in the spare rows already (`fold`, the rows past O + P.rows).
@compute @workgroup_size(256)
fn pair(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let b = wg.x + wg.y * 65535u;
    let id = b * P.stride + 1u + P.keep;
    if (t == 0u) { many = min(u32(near[b * P.stride].x), P.stop); }
    for (var c = t; c < O; c += 256u) { core[c] = i32(near[id + min(c, u32(near[b * P.stride].x) - 1u)].w) - P.mid; }
    let n = workgroupUniformLoad(&many);
    let mine = t / 16u * SR;
    let c0 = t % 16u * SC;
    let to = matrix(b);
    for (var base = 0u; base < O; base += RP) {
@H        var h$ = vec2<f32>(0.0);
        for (var at = P.start; at < n; at += Q) {
            for (var f = t; f < Q * O; f += 256u) {
                let q = at + f / O;
                right[f] = select(vec2<f32>(0.0), unpack2x16float(mat_out[to + (P.keep + P.rows) * P.keep + (min(q, P.stop - 1u) - P.start) * O + f % O]), q < n);
                let i = f % O - base;
                if (i < RP) {
                    let g = near[id + min(q, n - 1u)];
                    left[f / O * RP + i] = cmul(g.xy, passed(tab[u32(i32(g.w) - core[f % O])], 1.0)) * vec2<f32>(1.0, -1.0);
                }
            }
            workgroupBarrier();
            for (var q = 0u; q < Q; q++) {
@R                let l$ = left[q * RP + mine + $u];
@C                let g$ = right[q * O + c0 + $u];
@R                let m$ = vec2<f32>(-l$.y, l$.x);
@H                h$ = fma(vec2<f32>(g$j.y), m$i, fma(vec2<f32>(g$j.x), l$i, h$));
            }
            workgroupBarrier();
        }
@H        { let r = base + mine + $iu; let c = c0 + $ju; if (r < O) { let e = to + P.keep * P.keep + r * P.keep + c; mat_out[e] = half(unpack2x16float(mat_out[e]) + h$); } }
        storageBarrier();
    }
}

//#solve
// ---- directions: y' = C y, y(0) = e_0, light = integral of y* T y,  C = -1/2 + i w + a H a, w of the
// direction itself, a = root of the mean of the window weight over the tile.
// Functions x_f = A^-1 x_(f-1), A = shift - C, made orthogonal: the problem is small and exact inside
// their span. All x_f share A, so every product W = A V is kept and used again: x_f starts from the
// projection on the old W and gets STEPS[f] new products (conjugate residuals with 1 / diagonal of A).
//
// A thread holds one beam of all 8 directions. Vectors of unit length are kept in half precision.
var<workgroup> pool: array<vec2<f32>, 2u * PIX * M>;                 // z: vectors into a product. y (from Y on): out of it
var<workgroup> cs: array<vec2<f32>, PIX * max(80u, 2u * NF2)>;
var<workgroup> wt: array<vec2<f32>, M>;                              // weight a, and the absorption a beam is spared
var<workgroup> first: array<f32, PIX>;
var<workgroup> whole: array<f32, PIX>;
const Y = PIX * M;
const DT = PIX * 40u;
var<private> slot: u32;

fn row(v: u32, j: u32, p: u32) -> vec2<f32> { return unpack2x16float(store[(slot * VECS + v) * Y + j * PIX + p]); }
// (rounded here: pack2x16float may cut off instead)
fn keep(v: u32, j: u32, p: u32, x: vec2<f32>) {
    store[(slot * VECS + v) * Y + j * PIX + p] = pack2x16float(bitcast<vec2<f32>>((bitcast<vec2<u32>>(x) + 0x1000u) & vec2<u32>(0xffffe000u)));
}

// y = a (matrix) z
fn product(base: u32, t: u32) {
@P    var e$ = vec2<f32>(0.0);
    for (var j = 0u; j < M; j += 8u) {
@U        let h$ = unpack2x16float(mat[base + (j + $u) * M + t]);
@U        let i$ = vec2<f32>(-h$.y, h$.x);
@V        { let v = pool[(j + $uu) * PIX + $pu]; e$p = fma(vec2<f32>(v.y), i$u, fma(vec2<f32>(v.x), h$u, e$p)); }
    }
    let f = wt[t].x;
@P    pool[Y + t * PIX + $u] = f * e$;
}
// y = (rows of the spots from base on) z
fn seen(base: u32, on: bool, t: u32) {
@P    var e$ = vec2<f32>(0.0);
    for (var j = 0u; j < select(0u, M, on); j += 8u) {
@U        let h$ = unpack2x16float(mat[base + t * M + j + $u]);
@U        let i$ = vec2<f32>(-h$.y, h$.x);
@V        { let v = pool[(j + $uu) * PIX + $pu]; e$p = fma(vec2<f32>(v.y), i$u, fma(vec2<f32>(v.x), h$u, e$p)); }
    }
@P    pool[Y + t * PIX + $u] = e$;
}
// to + 40 p + k: products of vector v0 + 2 k with y, k < K
fn dots(v0: u32, K: u32, to: u32, t: u32) {
    for (var e = t; e < K * PIX; e += M) {
        let p = e % PIX;
        let k = e / PIX;
        var s = vec2<f32>(0.0);
        for (var j = 0u; j < M; j += 8u) {
@U            let a$ = row(v0 + 2u * k, j + $u, p);
@U            s += cmulc(a$, pool[Y + (j + $u) * PIX + p]);
        }
        cs[to + 40u * p + k] = s;
    }
}
// squared length of vector p in y
fn size(p: u32) -> f32 {
    var n = 0.0;
    for (var j = 0u; j < M; j++) { let y = pool[Y + j * PIX + p]; n += dot(y, y); }
    return n;
}
fn small(m: u32, i: u32, j: u32, p: u32) -> u32 { return (m * NF2 + i * NF + j) * PIX + p; }
fn times(a: u32, b: u32, r: u32, dagger: bool, t: u32) {
    for (var e = t; e < NF2 * PIX; e += M) {
        let p = e % PIX;
        let i = e / PIX / NF;
        let j = e / PIX % NF;
        var v = vec2<f32>(0.0);
        for (var k = 0u; k < NF; k++) {
            if (dagger) { let y = pool[small(b, j, k, p)]; v += cmul(pool[small(a, i, k, p)], vec2<f32>(y.x, -y.y)); } else { v += cmul(pool[small(a, i, k, p)], pool[small(b, k, j, p)]); }
        }
        pool[small(r, i, j, p)] = v;
    }
}
// Z = integral of y y* = 2 a sum over k of C^k b b* C^k*,  C = (a - S)^-1 (a + S), b = first e_0, by
// doubling, from S in cs to the second matrix in the pool. down > 0: with exp(-(1 + 2 down) t) in place of exp(-t)
fn gather(down: f32, t: u32) {
    for (var e = t; e < NF2 * PIX; e += M) {
        let p = e % PIX;
        let i = e / PIX / NF;
        let j = e / PIX % NF;
        let h = cs[(i * NF + j) * PIX + p];
        let on = i == j;
        pool[small(3u, i, j, p)] = vec2<f32>(select(0.0, P.a, on) - h.x, -h.y);
        pool[small(2u, i, j, p)] = vec2<f32>(select(0.0, P.a - 2.0 * down, on) + h.x, h.y);
        let f = first[p];
        pool[small(1u, i, j, p)] = vec2<f32>(select(0.0, 2.0 * (P.a - down) * f * f, i + j == 0u), 0.0);
    }
    workgroupBarrier();
    let col = 4u * NF2 * PIX;                    // no pivoting: the Hermitian part is positive
    for (var k = 0u; k < NF; k++) {
        for (var e = t; e < NF * PIX; e += M) {
            let i = e / PIX;
            let at = small(3u, i, k, e % PIX);
            pool[col + e] = pool[at];
            pool[at] = vec2<f32>(select(0.0, 1.0, i == k), 0.0);
        }
        workgroupBarrier();
        for (var e = t; e < NF * PIX; e += M) { let at = small(3u, k, e / PIX, e % PIX); pool[at] = cmul(pool[at], cinv(pool[col + k * PIX + e % PIX])); }
        workgroupBarrier();
        for (var e = t; e < NF2 * PIX; e += M) {
            let p = e % PIX;
            let i = e / PIX / NF;
            if (i != k) { pool[small(3u, 0u, 0u, 0u) + e] -= cmul(pool[col + i * PIX + p], pool[small(3u, k, e / PIX % NF, p)]); }
        }
        workgroupBarrier();
    }
    times(2u, 3u, 0u, false, t);
    workgroupBarrier();
    for (var k = 0; k < 7; k++) {
        times(0u, 1u, 2u, false, t);
        workgroupBarrier();
        times(2u, 0u, 3u, true, t);
        workgroupBarrier();
        for (var e = t; e < NF2 * PIX; e += M) { pool[small(1u, 0u, 0u, 0u) + e] += pool[small(3u, 0u, 0u, 0u) + e]; }
        times(0u, 0u, 2u, false, t);
        workgroupBarrier();
        for (var e = t; e < NF2 * PIX; e += M) { pool[e] = pool[small(2u, 0u, 0u, 0u) + e]; }
        workgroupBarrier();
    }
}

@compute @workgroup_size(M)
fn solve(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    slot = wg.x;
    let J = (P.first + wg.x) * JOB;
    let head = bitcast<vec4<u32>>(job[J]);       // pixels here, the tile
    let U = job[J + 1u];
    let list_ = head.y * P.stride;
    let on = t < u32(near[list_].x);
    let H = matrix(head.y);
    var weight = 0.0;
    var lift = 0.0;
    var g = vec4<f32>(0.0);
    if (on) {
        g = near[list_ + 1u + t];
        let p = dot(g.xyz, U.xyz);
        let gg = dot(g.xyz, g.xyz);
        let v = P.s * (gg + 2.0 * P.k * p) / (P.k + p);
        let r = 1e-3 + 0.9 * 2.0 * P.s * U.w * sqrt(max(0.0, gg - p * p));
        let c = g.w * 0.70710678;
        weight = sqrt(P.k / (P.k + p)) * sqrt(select(0.88622693 * (erf((v + r) * c) - erf((v - r) * c)) / (2.0 * r * c), exp(-v * v * c * c), r * c < 0.05));
        lift = P.mean * p / (P.k + p);
    }
    wt[t] = vec2<f32>(weight, lift);
    let diagonal = weight * weight * unpack2x16float(mat[H + t * M + t]);
    let gg_ = dot(g.xyz, g.xyz);
@P    let o$ = dot(g.xyz, job[J + 2u + $u].xyz);
@P    let w$ = -P.s * (gg_ + 2.0 * P.k * o$) / (P.k + o$);
@P    let d$ = cinv(vec2<f32>(P.a + 0.5 - diagonal.x - lift, -w$ - diagonal.y));
    let e0 = vec2<f32>(select(0.0, 1.0, t == 0u), 0.0);
    let B0 = 2u * ALL;
    var K = 0u;
    for (var f = 0u; f < NF; f++) {
        // the residual starts as the last function
@P        var r$ = e0;
        if (f > 0u) {
@P            r$ = row(B0 + 2u * (f - 1u), t, $u);
        }
@P        let b$ = r$;
@P        pool[Y + t * PIX + $u] = r$;
        workgroupBarrier();
        if (K > 0u) {
            dots(1u, K, 0u, t);
            workgroupBarrier();
            for (var k = 0u; k < K; k++) {
@P                r$ -= cmul(cs[$u * 40u + k], row(2u * k + 1u, t, $u));
            }
        }
        for (var st = 0u; st < STEPS[f]; st++) {
@P            pool[t * PIX + $u] = weight * cmul(d$, r$);
            workgroupBarrier();
            product(H, t);
            workgroupBarrier();
@P            var v$ = cmul(d$, r$);
@P            var q$ = cmul(vec2<f32>(P.a + 0.5 - lift, -w$), v$) - pool[Y + t * PIX + $u];
            for (var twice = 0u; twice < 2u; twice++) {
                if (K == 0u) { break; }
@P                pool[Y + t * PIX + $u] = q$;
                workgroupBarrier();
                if (twice == 0u && t < PIX) { whole[t] = size(t); }
                dots(1u, K, DT, t);
                workgroupBarrier();
                for (var k = 0u; k < K; k++) {
@P                    { let s = cs[DT + $u * 40u + k]; q$ -= cmul(s, row(2u * k + 1u, t, $u)); v$ -= cmul(s, row(2u * k, t, $u)); }
                }
                workgroupBarrier();
            }
@P            pool[Y + t * PIX + $u] = q$; pool[t * PIX + $u] = r$;
            workgroupBarrier();
            if (t < PIX) {
                var n = 0.0;
                var s = vec2<f32>(0.0);
                for (var j = 0u; j < M; j++) { let x = pool[Y + j * PIX + t]; n += dot(x, x); s += cmulc(x, pool[j * PIX + t]); }
                // (a product that is nearly a sum of the ones before holds only rounding errors: dropped)
                let m = select(1.0 / sqrt(n), 0.0, K > 0u && n < 1e-5 * whole[t]);
                cs[DT + 40u * t] = vec2<f32>(m, 0.0);
                cs[40u * t + K] = m * s;
            }
            workgroupBarrier();
@P            { let m = cs[DT + $u * 40u].x; q$ *= m; keep(2u * K, t, $u, m * v$); keep(2u * K + 1u, t, $u, q$); r$ -= cmul(cs[$u * 40u + K], q$); }
            storageBarrier();
            K++;
        }
@P        var x$ = vec2<f32>(0.0);
        for (var k = 0u; k < K; k++) {
@P            x$ += cmul(cs[$u * 40u + k], row(2u * k, t, $u));
        }
@P        r$ += P.a * x$ - b$;                     // C x
@P        pool[Y + t * PIX + $u] = x$;
        workgroupBarrier();
        if (f > 0u) {
            dots(B0, f, DT, t);
            workgroupBarrier();
            for (var e = 0u; e < f; e++) {
@P                { let s = cs[DT + $u * 40u + e]; x$ -= cmul(s, row(B0 + 2u * e, t, $u)); r$ -= cmul(s, row(B0 + 2u * e + 1u, t, $u)); }
            }
@P            pool[Y + t * PIX + $u] = x$;
            workgroupBarrier();
        }
        if (t < PIX) {
            var n = 0.0;
            for (var j = 0u; j < M; j++) { let y = pool[Y + j * PIX + t]; n += dot(y, y); }
            cs[DT + 40u * t] = vec2<f32>(sqrt(n), 0.0);
            if (f == 0u) { first[t] = sqrt(n); }
        }
        workgroupBarrier();
@P        { let m = 1.0 / cs[DT + $u * 40u].x; keep(B0 + 2u * f, t, $u, m * x$); keep(B0 + 2u * f + 1u, t, $u, m * r$); }
        workgroupBarrier();
        storageBarrier();
    }
    // S = x* C x, and Z from it
    for (var e = t; e < NF2 * PIX; e += M) {
        let p = e % PIX;
        let i = e / PIX / NF;
        let f = e / PIX % NF;
        var s = vec2<f32>(0.0);
        for (var j = 0u; j < M; j += 8u) {
@U            let a$ = row(B0 + 2u * i, j + $u, p);
@U            let b$ = row(B0 + 2u * f + 1u, j + $u, p);
@U            s += cmulc(a$, b$);
        }
        cs[e] = s;
    }
    workgroupBarrier();
    var marked = false;
    if (t < min(head.x, PIX)) {
        for (var e = 0u; e < NF2; e++) { let x = cs[e * PIX + t]; let y = cs[(e % NF * NF + e / NF) * PIX + t]; loses[e] = vec2<f32>(-x.x - y.x, y.y - x.y); }
        let n = sound();
        marked = n < NF && P.loss > 0.0;
        if (n < NF) { for (var e = 0u; e < NF2; e++) { cs[e * PIX + t] = cut(e, n, cs[e * PIX + t]); } }
    }
    workgroupBarrier();
    var deep = array<vec2<f32>, 3>();
    if (P.down > 0.0) {
        gather(P.down, t);
        for (var i = 0u; i < 3u; i++) { let e = t + i * M; if (e < NF2 * PIX) { deep[i] = pool[small(1u, 0u, 0u, 0u) + e]; } }
        workgroupBarrier();
    }
    gather(0.0, t);
    for (var e = t; e < NF2 * PIX; e += M) { cs[e] = pool[small(1u, 0u, 0u, 0u) + e]; }
    if (P.down > 0.0) { for (var i = 0u; i < 3u; i++) { let e = t + i * M; if (e < NF2 * PIX) { cs[NF2 * PIX + e] = deep[i]; } } }
    workgroupBarrier();
    // the functions at the spots, and their squares weighted with Z
    for (var b = 0u; b < P.rows; b += M) {
        for (var f = 0u; f < NF; f++) {
@P            pool[t * PIX + $u] = weight * row(B0 + 2u * f, t, $u);
            workgroupBarrier();
            seen(H + M * M + b * M, b + t < P.rows, t);
@P            keep(f, t, $u, pool[Y + t * PIX + $u]);
            workgroupBarrier();
        }
@P        var full$ = vec2<f32>(0.0);
        for (var f = 0u; f < NF; f++) {
            for (var e = 0u; e < NF; e++) {
                let z = (f * NF + e) * PIX;
@P                { let v = cmulc(row(e, t, $u), row(f, t, $u)); full$ += vec2<f32>(cmul(cs[z + $u], v).x, cmul(cs[NF2 * PIX + z + $u], v).x); }
            }
        }
@P        pool[t * PIX + $u] = full$;
        workgroupBarrier();
        if (t < min(head.x, PIX)) {
            let to = bitcast<u32>(job[J + 2u + t].w) * P.sites;
            for (var j = 0u; j < min(M, P.rows - b); ) {
                let site = site_of(b + j);
                // (a site's spots may go on from the rows before)
                let on_ = j == 0u && b > 0u && site_of(max(b, 1u) - 1u) == site;
                var s = vec2<f32>(0.0);
                for (; j < min(M, P.rows - b) && site_of(b + j) == site; j++) { s += pool[j * PIX + t]; }
                out[to + site] = s.x + select(0.0, out[to + site], on_);
                if (P.down > 0.0) { let i = P.part_to + to + site; out[i] = s.y + select(0.0, out[i], on_); }
            }
        }
        workgroupBarrier();
    }
    storageBarrier();
    if (marked) { for (var i = 0u; i < P.sites; i++) { out[bitcast<u32>(job[J + 2u + t].w) * P.sites + i] = -1.0; } }
}
