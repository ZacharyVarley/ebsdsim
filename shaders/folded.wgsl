// Folded waves: the wave from one emitter flies up through the lattice planes of one normal. All
// exit directions that differ by a reciprocal vector of the plane's cell fly at once, on a grid of
// n1 × n2 points, and |wave|² on the way up is the light in each of them (reciprocity). folded.zig
// picks the normals and the grids. `plane` and `flight` are the same for every grid. Almost all of the
// time goes into `wave`, which has a kernel for each: folded.zig writes the lines before its text, the constants of the
// grid, its Fourier transforms in passes (a and b along the first index, c and d along the second),
// what brings the wave from one pass to the next (ab, bc, cd, ..), and how it is kept (sim/fourier.zig
// Home). For the waves they are put together to `rows` (c, d, the plane, d, c) and `columns` (b, a, the
// way to the next plane, a, b).
//
//   plane   the factor of each lattice plane on the real grid, less 1: exp(sum over its atoms) - 1
//   flight  what the way from plane to plane does to each wave
//   wave    the flight from the first plane to the last
//   gather  the emitters of one site together
//   choose  which normal serves a direction
//   look    a direction's light, between the grids' points

const PI = 3.14159265358979;
const NS = 181u;     // length of a smearing curve, every 0.5 per nm
const NQ = 363u;     // of an atom's curves, every 0.25 per nm; the last holds the mean

struct Cone {
    planes: u32,     // per layer
    steps: u32,      // planes crossed
    t1: u32,         // twists: directions between the grid's
    t2: u32,
    tables: u32,     // emitters with planes of their own
    emitters: u32,
    smeared: u32,
    sites: u32,
    k: f32, L: f32, h: f32, q0: f32,
    q1: f32, band0: f32, band1: f32, light: f32,   // light: mean way over height, over the cell's area
    b: vec4<f32>,    // reciprocal cell of the plane
    step: vec2<f32>, // sideways from plane to plane
    start: u32,      // the first run of a dispatch
    pad: f32,
    n1: u32, n2: u32,         // the grid, for the kernels that serve any
    r1: u32, r2: u32,         // the first radix of each side
}
struct Emitter { x: f32, y: f32, blur: f32, light: f32, turn: f32, step: f32, roll: f32, points: u32 }
// one atom on one plane: place, share of its factor and of its depth spread. occ > 0: only what lies
// above the emitter counts (z: the atom's height, b: middle one of its three planes, in spacings)
struct Part { x: f32, y: f32, a: f32, b: f32, kind: u32, z: f32, occ: f32, pad: f32 }

@group(0) @binding(0) var<uniform> P: Cone;
@group(0) @binding(1) var<storage, read> part: array<Part>;
@group(0) @binding(2) var<storage, read> first: array<u32>;
@group(0) @binding(3) var<storage, read> curve: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> smear: array<f32>;
@group(0) @binding(5) var<storage, read_write> planes: array<u32>;
@group(0) @binding(6) var<storage, read_write> sums: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read> em: array<Emitter>;
@group(0) @binding(8) var<storage, read> tab: array<u32>;
@group(0) @binding(9) var<storage, read_write> way: array<vec2<u32>>;   // window times phase (16 bits each), and how much longer the way is
@group(0) @binding(10) var<storage, read> go: array<vec2<u32>>;
@group(0) @binding(11) var<storage, read_write> out: array<u32>;     // of f32

var<private> at_tab: u32;
var<private> at_go: u32;
var<private> at_x: u32;
var<private> up: f32;
var<private> u0: vec3<f32>;      // light left at this height, to second order in the way's excess
var<private> last: f32;          // 1 at the last plane
var<private> seen: vec2<f32>;

fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
fn root(j: u32, n: u32) -> vec2<f32> { let a = 2.0 * PI * f32(j) / f32(n); return vec2<f32>(cos(a), sin(a)); }
fn freq(i: u32, n: u32) -> f32 { return select(f32(i) - f32(n), f32(i), i < (n + 1u) / 2u); }
fn window(x: f32, a: f32, b: f32) -> f32 { return 0.5 + 0.5 * cos(PI * clamp((x - a) / (b - a), 0.0, 1.0)); }
fn turns(a: f32) -> vec2<f32> { let f = 2.0 * PI * (a - round(a)); return vec2<f32>(cos(f), sin(f)); }
fn grid_q(i: u32) -> vec2<f32> {
    let f1 = freq(i / N2, N1);
    let f2 = freq(i % N2, N2);
    return f1 * P.b.xy + f2 * P.b.zw;
}
// 1.2e-7 of its value
fn erfc(x: f32) -> f32 {
    let z = abs(x);
    let t = 1.0 / (1.0 + 0.5 * z);
    let r = t * exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
    return select(2.0 - r, r, x >= 0.0);
}
// A plane's factor is near 1, and a wave meets the same planes hundreds of times: rounded to half precision, its mean over the
// plane alone would be off enough to make the pattern a few percent brighter or darker. So everything but 1 is kept: exp(a) - 1
fn grating(a: vec2<f32>) -> vec2<f32> {
    let e = select(exp(a.x) - 1.0, a.x * (1.0 + a.x * (0.5 + a.x * (0.16666667 + a.x * 0.041666667))), abs(a.x) < 0.1);
    let s = sin(0.5 * a.y);
    return vec2<f32>(e - 2.0 * (e + 1.0) * s * s, (e + 1.0) * sin(a.y));
}

// what the passes do at each point of the real grid
fn pass_plane(a: vec2<f32>, i: u32) -> vec2<f32> { return a + cmul(a, unpack2x16float(tab[at_tab + i])); }
// and at each point of the reciprocal grid. What a plane has there is kept LIFT times as large as it is: the finest waves
// would be too small for half precision
const LIFT = 64.0;
fn blurred(a: vec2<f32>, i: u32) -> vec2<f32> {
    let q = min(2.0 * length(grid_q(i)), f32(NS) - 1.001);
    let j = u32(q);
    let s = smear[at_go + j];
    let c = s + (q - f32(j)) * (smear[at_go + j + 1u] - s);
    // (with the 1 that is left out)
    let all = a + vec2<f32>(select(0.0, f32(N), i == 0u), 0.0);
    let I = dot(all, all);
    seen += vec2<f32>(I, c * c * I);
    return c * LIFT / f32(N) * a;
}

// a plane's sum over its atoms at one point of the reciprocal grid
fn atoms(i: u32, p0: u32, p1: u32) -> vec2<f32> {
    let g = grid_q(i);
    let ga = length(g);
    let w = window(ga, P.band0, P.band1) * P.light;
    if (ga >= P.band1) { return vec2<f32>(0.0); }
    let j = min(u32(ga * 4.0), 360u);
    let f = min(ga * 4.0 - f32(j), 1.0);
    var s = vec2<f32>(0.0);
    for (var e = p0; e < p1; e++) {
        let a = part[e];
        let K = a.kind * NQ;
        let c4 = mix(curve[K + j], curve[K + j + 1u], f);
        let u = c4.xy;
        let r = c4.zw;
        var c: vec2<f32>;
        if (a.occ > 0.0) {
            // its depth profile as a Gaussian of the same spread: weight, centre and spread of the part above
            let d = sqrt(max(dot(u, r) / max(dot(u, u), 1e-30) / (P.h * P.h), 1e-6));
            let y = a.z / d;
            let M0 = 0.5 * erfc(-0.70710678 * y);
            let G = 0.39894228 * exp(-0.5 * y * y);
            var M1 = a.z * M0 + d * G;
            var M2 = (a.z * a.z + d * d) * M0 + a.z * d * G;
            M2 += a.b * (a.b * M0 - 2.0 * M1);
            M1 -= a.b * M0;
            c = a.occ * select(M0 - M2, 0.5 * (M2 + a.a * M1), a.a != 0.0) * u;
        } else {
            c = a.a * u + a.b * r;
        }
        if (i == 0u) { c = cmul(c, curve[K + 362u].xy); }
        s += cmul(c, turns(-(g.x * a.x + g.y * a.y)));
    }
    return w * s;
}

//#plane
// The transforms of any grid: the same four passes in the same order as those written out for `wave`, so that the
// scrambled order of the real grid is the same. Small grids are kept on the chip, large ones in half precision.
// sim/fourier.zig writes the short transforms of all lengths before this text (`any`): of the numbers p0, p1, ..
const CHIP = 1536u;
var<workgroup> xw: array<vec2<f32>, CHIP>;
fn x_get(i: u32) -> vec2<f32> { if (N <= CHIP) { return xw[i]; } return unpack2x16float(planes[at_x + i]); }
fn x_put(i: u32, a: vec2<f32>) { if (N <= CHIP) { xw[i] = a; } else { planes[at_x + i] = half(a); } }
fn settle() { workgroupBarrier(); storageBarrier(); }

const NONE = 0u;
const GRATE = 1u;           // on the real grid: the plane's factor
const GRATE_KEEP = 2u;      // which is the result
const KEEP = 3u;            // what is there is the result, but for the 1
const BLUR = 4u;            // on the reciprocal grid
// Pass 0 and 1 along the first index, 2 and 3 along the second. up: from the reciprocal to the real grid
fn pass_(t: u32, which: u32, up_: bool, does: u32) {
    let A = P.r1;
    let B = N1 / A;
    let C = P.r2;
    let D = N2 / C;
    var groups = B * N2;
    var r = A;
    var stride = B * N2;
    if (which == 1u) { groups = A * N2; r = B; stride = N2; }
    if (which == 2u) { groups = N1 * D; r = C; stride = D; }
    if (which == 3u) { groups = N1 * C; r = D; stride = 1u; }
    // (down: up, of the conjugates)
    let sign = select(-1.0, 1.0, up_);
    for (var g = t; g < groups; g += NT) {
        var o = g;
        var x = vec2<f32>(1.0, 0.0);
        if (which == 0u) { x = root(g / N2, N1); }
        if (which == 1u) { o = g / N2 * (B * N2) + g % N2; }
        if (which == 2u) { o = g / D * N2 + g % D; x = root(g % D, N2); }
        if (which == 3u) { o = g * D; }
        let turned = which % 2u == 0u;
        load(o, stride, r, sign);
        if (turned && !up_) { twist(x, r); }
        short(r);
        if (turned && up_) { twist(x, r); }
        store(o, stride, r, sign, does);
    }
}
fn put(i: u32, a: vec2<f32>, does: u32) {
    if (does == GRATE_KEEP) { planes[at_tab + i] = half(grating(a / LIFT)); return; }
    if (does == KEEP) { planes[at_tab + i] = half(up * a + vec2<f32>(up * LIFT * smear[at_go] - 1.0, 0.0)); return; }
    var s = a;
    if (does == GRATE) { s = grating(s / LIFT); }
    if (does == BLUR) { s = blurred(s, i); }
    x_put(i, s);
}

@compute @workgroup_size(NT)
fn plane(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    any_grid();
    let id = wg.x + wg.y * 65535u;
    let p0 = first[id];
    let p1 = first[id + 1u];
    at_tab = id * N;
    at_x = at_tab;
    for (var i = t; i < N; i += NT) { x_put(i, LIFT * atoms(i, p0, p1)); }
    at_go = id / (2u * P.planes) * NS;
    // up to the real grid, and for smeared planes back to the reciprocal one and up again. (One loop, one call: every call is
    // a copy for the compiler)
    for (var n = 0u; n < select(12u, 4u, P.smeared == 0u); n++) {
        settle();
        if (n == 8u) {
            sums[id * NT + t] = seen;
            settle();
            var s = vec2<f32>(0.0);
            for (var i = 0u; i < NT; i++) { s += sums[id * NT + i]; }
            up = sqrt(s.x / s.y) / LIFT;
        }
        var does = NONE;
        if (n == 3u) { does = select(GRATE, GRATE_KEEP, P.smeared == 0u); }
        if (n == 7u) { does = BLUR; }
        if (n == 11u) { does = KEEP; }
        pass_(t, select(n % 4u, 7u - n, n >= 4u && n < 8u), n < 4u || n >= 8u, does);
    }
}

//#flight
@compute @workgroup_size(256)
fn flight(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    any_grid();
    let e = (wg.x + wg.y * 65535u) * 256u + t;
    if (e >= N * P.t1 * P.t2) { return; }
    let id = e / N;
    let i = e % N;
    let q = (freq(i / N2, N1) + f32(id / P.t2) / f32(P.t1)) * P.b.xy + (freq(i % N2, N2) + f32(id % P.t2) / f32(P.t2)) * P.b.zw;
    let q2 = dot(q, q);
    let kz = sqrt(max(P.k * P.k - q2, 1.0));
    let w = window(sqrt(q2), P.q0, P.q1);
    way[e] = vec2<u32>(pack2x16snorm(w * turns(-P.h * q2 / (P.k + kz) + dot(q, P.step))), bitcast<u32>(min(q2 / (kz * (P.k + kz)), 0.2)));
}

//#wave
// the wave of an emitter below the first plane
var<private> from_: vec4<f32>;   // place, and the twist
fn begin(i: u32) -> vec2<f32> {
    let q = (freq(i / N2, N1) + from_.z) * P.b.xy + (freq(i % N2, N2) + from_.w) * P.b.zw;
    return AMP * window(length(q), P.q0, P.q1) * turns(-dot(q, from_.xy));
}
var<private> light: f32;         // of the point `on_plane` was last called for
fn whole(i: u32, dec: f32) -> f32 { return 1.0 - exp(-dec * (1.0 + bitcast<f32>(go[at_go + i].y))); }
fn on_plane(a: vec2<f32>, i: u32) -> vec2<f32> {
    let f = go[at_go + i];
    let z = cmul(a, 1.0 / f32(N) * unpack2x16snorm(f.x));
    let y = bitcast<f32>(f.y);
    var u = u0.x + y * (u0.y + y * u0.z);
    if (last > 0.0) { u /= 1.0 - exp(-last * (1.0 + y)); }
    light = u * dot(z, z);
    return z;
}

@compute @workgroup_size(NT)
fn wave(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let nt = P.t1 * P.t2;
    let run = P.start + wg.x + wg.y * 65535u;
    let id = run % nt;
    let e = run / nt;
    let E = em[e];
    let table = (e % P.tables) * 2u * P.planes * N;
    let dec = P.h / P.L;
    at_go = id * N;
    at_x = run * N;
    // neighboring twists take other points of the thermal circle, and reading averages them
    let off = 0.5 * f32(id / P.t2 % 2u) + 0.25 * f32(id % P.t2 % 4u);
    roots(t);
    let k1 = f32(id / P.t2) / f32(P.t1);
    let k2 = f32(id % P.t2) / f32(P.t2);
    for (var j = 0u; j < E.points; j++) {
        let c = turns(0.5 * (E.turn + E.step * (f32(j) + off * E.roll)));
        let at = vec2<f32>(E.x, E.y) + E.blur * c;
        from_ = vec4<f32>(at, k1, k2);
        start(t);
        for (var n = 0u; n < P.steps; n++) {
            at_tab = table + select(n % P.planes, P.planes + n, n < P.planes) * N;
            let d = f32(n) * dec;
            let a0 = exp(-d);
            u0 = vec3<f32>(a0, -a0 * d, 0.5 * a0 * d * d);
            last = select(0.0, dec, n == P.steps - 1u);
            rows(t);
            columns(t);
        }
    }
    a_out(t, run * N, dec, E.light / (AMP * AMP));
}
