// The light of up to PX directions of a tile, one subgroup of SG threads for each (follows
// tiles.wgsl, whose `solve` does the same without subgroups and says how it works). A thread holds
// J = M / SG beams of its direction in registers, sums run over the subgroup, and only the products
// with a matrix need the whole group: thread l of subgroup g holds the entries of rows g + PX i and
// columns l + SG j, and multiplies them with the vectors of all directions.
//
// tiles.zig writes `product` after this text, and out each line that begins with @J once per beam a
// thread holds ($ its number).

const W = PX * SG;
const KM = ALL + 1u;
const SMALL = 4u * NF2 + NF;
// vectors into a product (direction, beam) in half precision, and later small matrices, two numbers an entry
var<workgroup> pool: array<u32, PX * max(M, 2u * SMALL)>;
var<workgroup> ys: array<f32, 2u * PX * ROWS>;                  // and out of it, a block of rows at a time
var<workgroup> cs: array<vec2<f32>, PX * KM>;
var<workgroup> wt: array<vec2<f32>, M>;                         // weight a, and the absorption a beam is spared
var<workgroup> slot_: u32;
@group(0) @binding(5) var<storage, read_write> lock: array<atomic<u32>>;
var<private> mine: u32;                                         // where this direction's vectors begin
var<private> count: u32;
@J var<private> h$: vec2<f32>;

fn row(v: u32, j: u32) -> vec2<f32> { return unpack2x16float(store[mine + v * M + j]); }
// (rounded here: pack2x16float may cut off instead)
fn keep(v: u32, j: u32, x: vec2<f32>) {
    store[mine + v * M + j] = half(x);
}

fn at(i: u32) -> vec2<f32> { return bitcast<vec2<f32>>(vec2<u32>(pool[2u * i], pool[2u * i + 1u])); }
fn put(i: u32, x: vec2<f32>) { let y = bitcast<vec2<u32>>(x); pool[2u * i] = y.x; pool[2u * i + 1u] = y.y; }

// work space for the vectors comes from a few slots, so that it stays in the cache
fn take() -> u32 {
    for (var i = 0u; ; i = (i + 1u) % SLOTS) {
        if (atomicCompareExchangeWeak(&lock[i], 0u, 1u).exchanged) { return i; }
    }
    return 0u;
}

fn weigh(e: u32, list_: u32, U: vec4<f32>) -> vec2<f32> {
    if (e >= u32(near[list_].x)) { return vec2<f32>(0.0); }
    let g = near[list_ + 1u + e];
    let p = dot(g.xyz, U.xyz);
    let gg = dot(g.xyz, g.xyz);
    let v = P.s * (gg + 2.0 * P.k * p) / (P.k + p);
    let r = 1e-3 + 0.9 * 2.0 * P.s * U.w * sqrt(max(0.0, gg - p * p));
    let c = g.w * 0.70710678;
    let m = select(0.88622693 * (erf((v + r) * c) - erf((v - r) * c)) / (2.0 * r * c), exp(-v * v * c * c), r * c < 0.05);
    return vec2<f32>(sqrt(P.k / (P.k + p) * m), P.mean * p / (P.k + p));
}

// NF x NF matrices of one subgroup in the pool
fn times(a: u32, b: u32, r: u32, dagger: bool, l: u32) {
    for (var e = l; e < NF2; e += SG) {
        let i = e / NF;
        let j = e % NF;
        var v = vec2<f32>(0.0);
        for (var k = 0u; k < NF; k++) {
            let x = at(a + i * NF + k);
            if (dagger) { let y = at(b + j * NF + k); v += cmul(x, vec2<f32>(y.x, -y.y)); } else { v += cmul(x, at(b + k * NF + j)); }
        }
        put(r + e, v);
    }
}
// Z = integral of y y* = 2 a sum over k of C^k b b* C^k*,  C = (a - S)^-1 (a + S), b = first e_0, by
// doubling. down > 0: with exp(-(1 + 2 down) t) in place of exp(-t). S: entries l, l + SG, .. of this thread
fn gather(o: u32, first: f32, down: f32, l: u32) {
    let C = o;
    let Z = o + NF2;
    let A = o + 2u * NF2;
    let B = o + 3u * NF2;
    let y = o + 4u * NF2;
    for (var e = l; e < NF2; e += SG) {
        let on = e / NF == e % NF;
        let h = small[e / SG];
        put(B + e, vec2<f32>(select(0.0, P.a, on) - h.x, -h.y));
        put(A + e, vec2<f32>(select(0.0, P.a - 2.0 * down, on) + h.x, h.y));
        put(Z + e, vec2<f32>(select(0.0, 2.0 * (P.a - down) * first * first, e == 0u), 0.0));
    }
    workgroupBarrier();
    for (var k = 0u; k < NF; k++) {              // no pivoting: the Hermitian part is positive
        if (l < NF) { put(y + l, at(B + l * NF + k)); put(B + l * NF + k, vec2<f32>(select(0.0, 1.0, l == k), 0.0)); }
        workgroupBarrier();
        if (l < NF) { put(B + k * NF + l, cmul(at(B + k * NF + l), cinv(at(y + k)))); }
        workgroupBarrier();
        for (var e = l; e < NF2; e += SG) { if (e / NF != k) { put(B + e, at(B + e) - cmul(at(y + e / NF), at(B + k * NF + e % NF))); } }
        workgroupBarrier();
    }
    times(A, B, C, false, l);
    workgroupBarrier();
    for (var k = 0; k < 7; k++) {
        times(C, Z, A, false, l);
        workgroupBarrier();
        times(A, C, B, true, l);
        workgroupBarrier();
        for (var e = l; e < NF2; e += SG) { put(Z + e, at(Z + e) + at(B + e)); }
        times(C, C, A, false, l);
        workgroupBarrier();
        for (var e = l; e < NF2; e += SG) { put(C + e, at(A + e)); }
        workgroupBarrier();
    }
}
var<private> small: array<vec2<f32>, (NF2 + SG - 1u) / SG>;

@compute @workgroup_size(PX * SG)
fn solve(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32, @builtin(subgroup_size) size: u32) {
    let g = t / SG;
    let l = t % SG;
    let job_ = (P.first + wg.x) * JOB;
    let head = bitcast<vec4<u32>>(job[job_]);    // directions here, the tile
    let U = job[job_ + 1u];
    let u = job[job_ + 2u + g];
    let list_ = head.y * P.stride;
    let n = min(u32(near[list_].x), M);
    let H = matrix(head.y);
    count = min(head.x, PX);
    if (t == 0u) { slot_ = take(); }
    for (var e = t; e < M; e += W) { wt[e] = weigh(e, list_, U); }
    let slot = workgroupUniformLoad(&slot_);
    mine = (slot * PX + g) * VECS * M;
@J    let b$ = l + SG * $u;
@J    let g$ = near[list_ + 1u + select(0u, b$, b$ < n)].xyz;
@J    let p$ = dot(g$, u.xyz);
@J    let w$ = -P.s * (dot(g$, g$) + 2.0 * P.k * p$) / (P.k + p$);
@J    let a$ = wt[b$].x;
@J    let c$ = P.a + 0.5 - wt[b$].y;
@J    let o$ = unpack2x16float(mat[H + b$ * M + b$]);
@J    let d$ = cinv(vec2<f32>(c$ - a$ * a$ * o$.x, -w$ - a$ * a$ * o$.y));
    fill(H, g, l);
    let e0 = vec2<f32>(select(0.0, 1.0, l == 0u), 0.0);
    let B0 = 2u * ALL;
    var first = 0.0;
    var K = 0u;
    for (var f = 0u; f < NF; f++) {
        // the residual starts as the last function
@J        var r$ = vec2<f32>(0.0);
        if (f == 0u) { r0 = e0; } else {
@J            r$ = row(B0 + 2u * (f - 1u), b$);
        }
@J        let s$ = r$;
        for (var k = 0u; k < K; k++) {
            var s = vec2<f32>(0.0);
@J            let e$ = row(2u * k + 1u, b$);
@J            s += cmulc(e$, r$);
            s = subgroupAdd(s);
            if (l == 0u) { cs[g * KM + k] = s; }
@J            r$ -= cmul(s, e$);
        }
        for (var st = 0u; st < STEPS[f]; st++) {
@J            var v$ = cmul(d$, r$);
@J            pool[g * M + b$] = half(a$ * v$);
            product(H, g, l);
@J            var q$ = cmul(vec2<f32>(c$, -w$), v$) - a$ * h$;
            var s = vec2<f32>(0.0);
@J            s.x += dot(q$, q$);
            for (var k = 0u; k < K; k++) {
                var z = vec2<f32>(0.0);
@J                let e$ = row(2u * k + 1u, b$);
@J                z += cmulc(e$, q$);
                z = subgroupAdd(z);
@J                q$ -= cmul(z, e$);
@J                v$ -= cmul(z, row(2u * k, b$));
            }
@J            s.y += dot(q$, q$);
            s = subgroupAdd(s);
            // (a product that is nearly a sum of the ones before holds only rounding errors: dropped)
            let m = select(1.0 / sqrt(s.y), 0.0, K > 0u && s.y < 1e-5 * s.x);
            var z = vec2<f32>(0.0);
@J            q$ *= m;
@J            keep(2u * K, b$, m * v$);
@J            keep(2u * K + 1u, b$, q$);
@J            z += cmulc(q$, r$);
            z = subgroupAdd(z);
            if (l == 0u) { cs[g * KM + K] = z; }
@J            r$ -= cmul(z, q$);
            K++;
        }
        workgroupBarrier();
        storageBarrier();
@J        var x$ = vec2<f32>(0.0);
        for (var k = 0u; k < K; k++) {
            let s = cs[g * KM + k];
@J            x$ += cmul(s, row(2u * k, b$));
        }
@J        r$ += P.a * x$ - s$;                     // C x
        for (var e = 0u; e < f; e++) {
            var s = vec2<f32>(0.0);
@J            let e$ = row(B0 + 2u * e, b$);
@J            s += cmulc(e$, x$);
            s = subgroupAdd(s);
@J            x$ -= cmul(s, e$);
@J            r$ -= cmul(s, row(B0 + 2u * e + 1u, b$));
        }
        var m = 0.0;
@J        m += dot(x$, x$);
        m = sqrt(subgroupAdd(m));
        if (f == 0u) { first = m; }
        m = 1.0 / m;
@J        keep(B0 + 2u * f, b$, m * x$);
@J        keep(B0 + 2u * f + 1u, b$, m * r$);
    }
    storageBarrier();
    // S = x* C x, and Z from it
    for (var e = 0u; e < NF2; e++) {
        var s = vec2<f32>(0.0);
@J        s += cmulc(row(B0 + 2u * (e / NF), b$), row(B0 + 2u * (e % NF) + 1u, b$));
        s = subgroupAdd(s);
        if (e % SG == l) { small[e / SG] = s; }
    }
    workgroupBarrier();
    for (var e = l; e < NF2; e += SG) { put(g * SMALL + e, small[e / SG]); }
    workgroupBarrier();
    // (one thread does this. No sum over the subgroup afterwards: Direct3D may take it before the others are back)
    var marked = false;
    if (l == 0u) {
        for (var e = 0u; e < NF2; e++) { let x = at(g * SMALL + e); let y = at(g * SMALL + e % NF * NF + e / NF); loses[e] = vec2<f32>(-x.x - y.x, y.y - x.y); }
        let n = sound();
        marked = g < count && n < NF && P.loss > 0.0;
        if (n < NF) { for (var e = 0u; e < NF2; e++) { put(g * SMALL + e, cut(e, n, at(g * SMALL + e))); } }
    }
    workgroupBarrier();
    for (var e = l; e < NF2; e += SG) { small[e / SG] = at(g * SMALL + e); }
    workgroupBarrier();
    // Z for all depths, and for the shallow ones: kept where the products were
    let parts = select(1u, 2u, P.down > 0.0);
    for (var part = 0u; part < parts; part++) {
        gather(g * SMALL, first, select(0.0, P.down, part == 1u), l);
        for (var e = l; e < NF2; e += SG) {
            let z = bitcast<vec2<u32>>(at(g * SMALL + NF2 + e));
            store[mine + 2u * (part * NF2 + e)] = z.x;
            store[mine + 2u * (part * NF2 + e) + 1u] = z.y;
        }
        workgroupBarrier();
    }
    storageBarrier();
    // the functions at the spots, and their squares weighted with Z, ROWS spots at a time
    let to = bitcast<u32>(u.w) * P.sites;
    for (var b = 0u; b < P.rows; b += ROWS) {
//#spots
    }
    workgroupBarrier();
    storageBarrier();
    // (some graphics cards choose the subgroups' size for each kernel. With another one than this is written for there is no
    // light at all, which is noticed: gpu.zig `retreat`)
    let other = size != SG && g < count;
    if (marked || other) { for (var i = 0u; i < P.sites; i++) { out[to + i] = select(-1.0, 0.0, other); } }
    if (t == 0u) { atomicStore(&lock[slot], 0u); }
}
fn weight_of(part: u32, e: u32) -> vec2<f32> { let i = mine + 2u * (part * NF2 + e); return bitcast<vec2<f32>>(vec2<u32>(store[i], store[i + 1u])); }
