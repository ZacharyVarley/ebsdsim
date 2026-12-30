//! Which electrons come back out of a flat, tilted sample: how many, with how much energy, in
//! which direction and from which depth. The transport equation solved directly, on the GPU
//! (transport.wgsl), without random numbers. Setup here in double precision.
//!
//! An electron has more than one depth, and all of them are given:
//!   elastic   of its last elastic collision (the usual convention of EBSD simulations)
//!   thermal   of its last collision that shook the atom, where the wave lost its phase: with
//!             the probability 1 − exp(−2 B s²), B the Debye-Waller factor
//!   turning   of the deepest point it reached
//! A loss of energy after the last thermal collision blurs the pattern. So the way out is also given for
//! the electrons that had none (Monte Carlo: within 3 % in the first keV, 6 % further down).
//! The thermal one follows from electrons that set out at each depth and are followed through
//! the collisions that do not count, the turning point from films: electrons that come back
//! from a film never got deeper than its thickness.
const std = @import("std");
const gpu = @import("gpu/gpu.zig");
const solid_mod = @import("sim/solid.zig");
const shaders = @import("shaders");

const Gpu = gpu.Gpu;
const Buf = gpu.Buf;
const Solid = solid_mod.Solid;
const legendre = solid_mod.legendre;

const N = 16;
const L = 32;
const P = 5;
const D = 4;
const Z = P * D;
const PHI = 24;
/// depth steps of the last elastic collision, in mean free paths, three points in each
const STEPS = [_]f64{ 0, 0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24 };
const ZO = 3 * (STEPS.len - 1);
/// lengths of the last flight that are computed, in quarters of the mean free path
const FLIGHTS = [_]usize{ 0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96 };
const FILMS = 20;
const G_MAX = 128;
const E_MIN = 500.0;
/// workgroup memory of the largest kernel; with less it reads a table from a storage buffer instead
const NEEDS = 18 * 1024;

pub const Depths = struct {
    /// nm: the middle of each step, and its width
    z: []f64,
    dz: []f64,
    /// electrons per incoming one [energy][depth]
    n: []f64,
    /// the same times the way to the surface along the exit direction, summed over the depths
    path: []f64,
};

pub const Bin = struct {
    /// the bin's upper edge, keV, and its lower one
    kv: f64,
    kv_low: f64,
    /// electrons per incoming one
    n: f64,
    /// mean way to the surface along the exit direction, nm: from the last elastic and from the
    /// last thermal collision
    elastic: f64,
    thermal: f64,
    /// the electrons that lost no energy after their last thermal collision, and their way
    n_no_loss: f64,
    thermal_no_loss: f64,
};

pub const Electrons = struct {
    arena: std.heap.ArenaAllocator,
    beam_kv: f64,
    tilt_deg: f64,
    gap_ev: f64,
    /// per energy node: energy (eV) and the width it stands for
    e: []f64,
    h: []f64,
    mu: [N]f64,
    w: [N]f64,
    /// electrons per steradian [energy][exit angle][azimuth]
    exit: []f64,
    elastic: Depths,
    thermal: Depths,
    turning: Depths,
    /// electrons without a loss since their last thermal collision [energy], and the same times their way
    no_loss: []f64,
    no_loss_path: []f64,
    free_elastic: f64,
    free_loss: f64,

    pub fn deinit(self: *Electrons) void {
        self.arena.deinit();
    }

    /// Weights whose sum with a quantity per node is that quantity between the losses a and b
    /// (eV): straight lines between the nodes, integrated exactly.
    fn between(self: *const Electrons, a: f64, b: f64, out: []f64) void {
        @memset(out, 0);
        const e0 = self.e[0];
        for (0..self.e.len - 1) |g| {
            const x0 = e0 - self.e[g];
            const x1 = e0 - self.e[g + 1];
            const u = std.math.clamp((a - x0) / (x1 - x0), 0, 1);
            const v = std.math.clamp((b - x0) / (x1 - x0), 0, 1);
            if (v <= u) continue;
            const up = (v * v - u * u) / 2;
            out[g] += (x1 - x0) * (v - u - up) / self.h[g];
            out[g + 1] += (x1 - x0) * up / self.h[g + 1];
        }
    }

    fn total(d: *const Depths, w: []const f64) struct { n: f64, z: f64, path: f64 } {
        var n: f64 = 0;
        var z: f64 = 0;
        var path: f64 = 0;
        for (w, 0..) |x, g| {
            if (x == 0) continue;
            for (d.z, d.n[g * d.z.len ..][0..d.z.len]) |depth, v| {
                n += x * v;
                z += x * v * depth;
            }
            path += x * d.path[g];
        }
        return .{ .n = n, .z = z, .path = path };
    }

    /// The energy bins of `width` keV from the beam's energy down that hold electrons.
    pub fn bins(self: *const Electrons, gpa: std.mem.Allocator, width: f64) ![]Bin {
        if (!(width > 0)) return error.BadSetting;
        const w = try gpa.alloc(f64, self.e.len);
        defer gpa.free(w);
        var out: std.ArrayList(Bin) = .empty;
        errdefer out.deinit(gpa);
        var i: usize = 0;
        while (true) : (i += 1) {
            const lo = @as(f64, @floatFromInt(i)) * width;
            if ((self.beam_kv - lo) * 1000 <= self.e[self.e.len - 1]) break;
            self.between(lo * 1000, (lo + width) * 1000, w);
            const a = total(&self.elastic, w);
            const b = total(&self.thermal, w);
            if (!(a.n > 1e-9)) continue;
            var n: f64 = 0;
            var path: f64 = 0;
            for (w, self.no_loss, self.no_loss_path) |x, y, z| {
                n += x * y;
                path += x * z;
            }
            try out.append(gpa, .{ .kv = self.beam_kv - lo, .kv_low = @max(self.beam_kv - lo - width, 0), .n = a.n, .elastic = a.path / a.n, .thermal = if (b.n > 1e-9) b.path / b.n else 0, .n_no_loss = n, .thermal_no_loss = if (n > 1e-10) path / n else 0 });
        }
        return out.toOwnedSlice(gpa);
    }

    /// Everything as JSON, for the app and Python (web/ebsdsim.js, `electrons`, lists the keys).
    pub fn json(self: *const Electrons, gpa: std.mem.Allocator, width: f64) ![]u8 {
        const G = self.e.len;
        const w = try gpa.alloc(f64, G);
        defer gpa.free(w);
        self.between(0, 1e9, w);
        const all = total(&self.elastic, w);
        const thermal = total(&self.thermal, w);
        const turning = total(&self.turning, w);
        self.between(0, 0.02 * self.beam_kv * 1000, w);
        const near = total(&self.elastic, w);
        const list = try self.bins(gpa, width);
        defer gpa.free(list);
        var sum: f64 = 0;
        for (list) |b| sum += b.n;
        var out: std.Io.Writer.Allocating = .init(gpa);
        errdefer out.deinit();
        const o = &out.writer;
        try o.print("{{\"beam_kv\":{d},\"tilt_deg\":{d},\"gap_ev\":{d},\"electrons_back\":{e:.5},\"share_last2\":{e:.5},\"mean_free_path_nm\":{{\"elastic\":{e:.5},\"loss\":{e:.5}}}", .{ self.beam_kv, self.tilt_deg, self.gap_ev, all.n, near.n, self.free_elastic, self.free_loss });
        try o.print(",\"mean_depth_nm\":{{\"elastic\":{e:.5},\"thermal\":{e:.5},\"turning\":{e:.5}}}", .{ all.z / all.n, thermal.z / @max(thermal.n, 1e-300), turning.z / @max(turning.n, 1e-300) });
        for (w, self.e) |*x, e| x.* = self.e[0] - e;
        try list_(o, "loss_ev", w);
        try list_(o, "loss_width_ev", self.h);
        try list_(o, "cos", &self.mu);
        try list_(o, "cos_weight", &self.w);
        var az: [PHI]f64 = undefined;
        for (&az, 0..) |*x, i| x.* = (@as(f64, @floatFromInt(i)) + 0.5) * 180 / PHI;
        try list_(o, "azimuth_deg", &az);
        try table(o, "exit", self.exit, N * PHI);
        try o.writeAll(",\"depth\":{");
        inline for (.{ "elastic", "thermal", "turning" }, 0..) |name, i| {
            const d = &@field(self, name);
            try o.writeAll((if (i == 0) "" else ",") ++ "\"" ++ name ++ "\":{\"kind\":\"" ++ name ++ "\"");
            try list_(o, "z_nm", d.z);
            try list_(o, "dz_nm", d.dz);
            try table(o, "density", d.n, d.z.len);
            try o.writeByte('}');
        }
        try o.writeAll("},\"bins\":[");
        for (list, 0..) |b, i| {
            if (i > 0) try o.writeByte(',');
            try o.print("{{\"kv\":{d},\"kv_low\":{d},\"weight\":{e:.6},\"escape_nm\":{{\"elastic\":{e:.5},\"thermal_no_loss\":{e:.5},\"thermal\":{e:.5}}},\"share_no_loss\":{e:.5}}}", .{ tidy(b.kv), tidy(b.kv_low), b.n / sum, b.elastic, b.thermal_no_loss, b.thermal, b.n_no_loss / b.n });
        }
        try o.writeAll("]}");
        return out.toOwnedSlice();
    }

    fn list_(o: *std.Io.Writer, name: []const u8, v: []const f64) !void {
        try o.print(",\"{s}\":", .{name});
        try row(o, v);
    }
    fn table(o: *std.Io.Writer, name: []const u8, v: []const f64, n: usize) !void {
        try o.print(",\"{s}\":[", .{name});
        var i: usize = 0;
        while (i < v.len) : (i += n) {
            if (i > 0) try o.writeByte(',');
            try row(o, v[i..][0..n]);
        }
        try o.writeByte(']');
    }
    fn row(o: *std.Io.Writer, v: []const f64) !void {
        try o.writeByte('[');
        for (v, 0..) |x, i| {
            if (i > 0) try o.writeByte(',');
            if (x == 0) try o.writeByte('0') else try o.print("{e:.4}", .{x});
        }
        try o.writeByte(']');
    }
};

fn tidy(v: f64) f64 {
    return @round(v * 1e6) / 1e6;
}

/// Energies from the beam downwards: steps of a thousandth of its energy down to 2% below, then
/// growing by a tenth each up to 2%.
fn nodes(e0: f64, out: *[G_MAX]f64) []f64 {
    var w: f64 = 0;
    var h: f64 = 0.001;
    var n: usize = 0;
    out[0] = e0;
    n = 1;
    while (1 - w - h > E_MIN / e0 and n < G_MAX) {
        w += h;
        out[n] = e0 * (1 - w);
        n += 1;
        if (w > 0.02 - 0.0005) h = @min(h * 1.1, 0.02);
    }
    return out[0..n];
}

/// √((l − m)! / (l + m)!) P_l^m(x) for l, m < L: out[m][l].
fn assoc(x: f64, out: *[L][L]f64) void {
    const s = @sqrt(1 - x * x);
    var start: f64 = 1;
    for (0..L) |m| {
        const fm: f64 = @floatFromInt(m);
        if (m > 0) start *= -@sqrt((2 * fm - 1) / (2 * fm)) * s;
        for (0..L) |l| out[m][l] = 0;
        out[m][m] = start;
        for (m..L - 1) |l| {
            const f: f64 = @floatFromInt(l);
            const low = if (l > m) out[m][l - 1] * @sqrt(f * f - fm * fm) else 0;
            out[m][l + 1] = ((2 * f + 1) * x * out[m][l] - low) / @sqrt((f + 1) * (f + 1) - fm * fm);
        }
    }
}

/// A layer in depth: a polynomial through D Gauss points, tied to the layer before by its value
/// at the edge.
const Layer = struct {
    x: [D]f64,
    w: [D]f64,
    c: [D][D]f64,
    first: [D]f64,
    last: [D]f64,

    fn init() Layer {
        const g = solid_mod.gauss(D);
        var s: Layer = .{ .x = g[0], .w = g[1], .c = undefined, .first = undefined, .last = undefined };
        for (0..D) |k| {
            s.first[k] = s.value(k, 0);
            s.last[k] = s.value(k, 1);
        }
        for (0..D) |k| for (0..D) |i| {
            s.c[k][i] = -s.slope(k, i) * s.w[i] + s.last[k] * s.last[i];
        };
        return s;
    }
    fn value(s: *const Layer, k: usize, at: f64) f64 {
        var v: f64 = 1;
        for (0..D) |j| if (j != k) {
            v *= (at - s.x[j]) / (s.x[k] - s.x[j]);
        };
        return v;
    }
    fn slope(s: *const Layer, k: usize, i: usize) f64 {
        var sum: f64 = 0;
        for (0..D) |j| if (j != k) {
            var v = 1 / (s.x[k] - s.x[j]);
            for (0..D) |n| if (n != k and n != j) {
                v *= (s.x[i] - s.x[n]) / (s.x[k] - s.x[n]);
            };
            sum += v;
        };
        return sum;
    }
    /// The flux at the points of a layer of optical thickness t (thickness c along the way) from
    /// what enters and the source q; returns what leaves.
    fn pass(s: *const Layer, t: f64, c: f64, in: f64, q: []const f64, out: []f64) f64 {
        var A: [D][D]f64 = s.c;
        var x: [D]f64 = undefined;
        for (0..D) |i| {
            A[i][i] += t * s.w[i];
            x[i] = s.first[i] * in + s.w[i] * c * q[i];
        }
        for (0..D) |k| for (k + 1..D) |m| {
            const v = A[m][k] / A[k][k];
            for (k + 1..D) |n| A[m][n] -= v * A[k][n];
            x[m] -= v * x[k];
        };
        var k: usize = D;
        while (k > 0) {
            k -= 1;
            for (k + 1..D) |n| x[k] -= A[k][n] * x[n];
            x[k] /= A[k][k];
        }
        var o: f64 = 0;
        for (0..D) |i| {
            out[i] = x[i];
            o += s.last[i] * x[i];
        }
        return o;
    }
};

/// Thickness of the layers down to `depth`: the first one mean free path, then each thicker than
/// the one before by the same factor.
fn layersTo(depth: f64, lam: f64) [P]f64 {
    var a: f64 = 1;
    var b: f64 = 50;
    var v: [P]f64 = undefined;
    for (0..60) |_| {
        const r = (a + b) / 2;
        var s: f64 = 0;
        for (0..P) |i| s += std.math.pow(f64, r, @floatFromInt(i));
        if (lam * s < depth) a = r else b = r;
    }
    var s: f64 = 0;
    for (0..P) |i| {
        v[i] = std.math.pow(f64, (a + b) / 2, @floatFromInt(i));
        s += v[i];
    }
    for (&v) |*x| x.* *= depth / s;
    return v;
}

/// The losses of one energy go into the rates between the energy nodes: a loss that ends between
/// two nodes is shared by them and the next one, so that number, mean and spread of the losses
/// are kept.
const Sink = struct {
    e: []const f64,
    g: usize,
    /// [to][from][l]
    t: [][L + 1]f64,
    total: f64 = 0,
    stop: f64 = 0,

    pub fn add(s: *Sink, loss: f64, rate: f64, cos: f64) void {
        if (!(rate > 0)) return;
        s.total += rate;
        s.stop += rate * loss;
        const n = s.e.len;
        const end = s.e[s.g] - loss;
        if (end < s.e[n - 1]) return;
        var lo = s.g;
        var hi = n - 1;
        while (hi - lo > 1) {
            const m = (lo + hi) / 2;
            if (s.e[m] >= end) lo = m else hi = m;
        }
        lo = @min(lo, n - 3);
        const a = s.e[lo] - end;
        const b = s.e[lo + 1] - end;
        const c = s.e[lo + 2] - end;
        const share = [3]f64{ b * c / ((a - b) * (a - c)), a * c / ((b - a) * (b - c)), a * b / ((c - a) * (c - b)) };
        const V = @Vector(L + 1, f64);
        var p: [L + 1]f64 = undefined;
        if (cos == 1) p = @splat(1) else legendre(cos, &p);
        const pv: V = p;
        for (share, 0..) |x, i| {
            const r = &s.t[(lo + i) * n + s.g];
            r.* = @as(V, r.*) + pv * @as(V, @splat(rate * x));
        }
    }
};

/// C = A B for lower triangular n × n matrices.
fn times(n: usize, A: []const f64, B: []const f64, C: []f64) void {
    @memset(C, 0);
    for (0..n) |h| for (0..h + 1) |k| {
        const v = A[h * n + k];
        for (C[h * n ..][0 .. k + 1], B[k * n ..][0 .. k + 1]) |*c, b| c.* += v * b;
    };
}

const Par = extern struct {
    G: u32,
    n_phi: u32 = PHI,
    n_zo: u32 = ZO,
    n_flight: u32 = FLIGHTS.len,
    start: u32 = 0,
    first_run: u32 = 0,
    S: u32 = 0,
    F: u32 = 0,
    mu: u32 = 0,
    w: u32 = 0,
    lam: u32 = 0,
    lam0: u32 = 0,
    C: u32 = 0,
    W: u32 = 0,
    first: u32 = 0,
    last: u32 = 0,
    thick: u32 = 0,
    h: u32 = 0,
    iter: u32 = 0,
    s: u32 = 0,
    beam: u32 = 0,
    count: u32 = 0,
    el_on: u32 = 0,
    to_out: u32 = 0,
    zo: u32 = 0,
    wo: u32 = 0,
    cosm: u32 = 0,
    exact: u32 = 0,
    R: u32 = 0,
    leave: u32 = 0,
    flights: u32 = 0,
    extra: u32 = 0,
};

/// The read-only numbers of all kernels, one after the other in one buffer.
const Tab = struct {
    gpa: std.mem.Allocator,
    v: std.ArrayList(f32) = .empty,

    fn put(t: *Tab, x: []const f64) !u32 {
        const at: u32 = @intCast(t.v.items.len);
        try t.v.ensureUnusedCapacity(t.gpa, x.len);
        for (x) |y| t.v.appendAssumeCapacity(@floatCast(y));
        return at;
    }
};

/// What the iteration at each energy and mode needs: rate at which a flight ends, center and
/// foci of the ellipse that holds 1 − (share scattered back into the same energy), rounds.
fn rounds(gpa: std.mem.Allocator, tab: *Tab, p: *Par, el: []const [L + 1]f64, full: []const [L + 1]f64, rate: []const f64, T: []const [L + 1]f64) !void {
    const G = el.len;
    const s = try gpa.alloc(f64, G * L);
    defer gpa.free(s);
    const it = try gpa.alloc(f64, L * G * 4);
    defer gpa.free(it);
    for (0..G) |g| {
        const own = &T[g * G + g];
        const sig = full[g][0] - el[g][L] + rate[g] - own[L];
        for (0..L) |l| s[g * L + l] = el[g][l] - el[g][L] + own[l] - own[L];
        for (0..L) |m| {
            var top: f64 = 0;
            var low: f64 = 0;
            for (s[g * L + m ..][0 .. L - m]) |x| {
                top = @max(top, x);
                low = @max(low, -x);
            }
            const c = @max(top / sig, 0.05);
            const lo = 1 - c;
            const hi = 1 + @max(low / sig, 0.02 * c);
            const mid = (hi + lo) / 2;
            const half = (hi - lo) / 2;
            // Scattering that prefers a direction gives eigenvalues off the real axis, up to 0.3 c. An
            // iteration made for the line from lo to hi grows there, by up to 1.4 in each round. One
            // made for an ellipse through lo and hi, with its foci at 0.8 of the way, does not.
            const foci = 0.8 * half;
            const shrink = (half + @sqrt(half * half - foci * foci)) / (mid + @sqrt(mid * mid - foci * foci));
            it[(m * G + g) * 4 ..][0..4].* = .{ sig, mid, foci, @ceil(@log(1e-3) / @log(shrink)) };
        }
    }
    p.s = try tab.put(s);
    p.iter = try tab.put(it);
}

pub fn solve(gpa: std.mem.Allocator, gp: *Gpu, kernel: *const solid_mod.Kernel, atoms: []const solid_mod.Atom, kv: f64, tilt: f64, gap: f64) !Electrons {
    if (!(kv >= 1 and kv <= 32)) return error.BadVoltage;
    if (!(tilt >= 0 and tilt <= 80)) return error.BadTilt;
    var scratch = std.heap.ArenaAllocator.init(gpa);
    defer scratch.deinit();
    const tmp = scratch.allocator();
    var solid = try Solid.init(tmp, atoms, gap, kernel);
    var node: [G_MAX]f64 = undefined;
    const e = nodes(kv * 1000, &node);
    const G = e.len;
    const h = try tmp.alloc(f64, G);
    for (1..G - 1) |i| h[i] = (e[i - 1] - e[i + 1]) / 2;
    h[0] = (e[0] - e[1]) / 2;
    h[G - 1] = (e[G - 2] - e[G - 1]) / 2;

    // collisions
    const el = try tmp.alloc([L + 1]f64, G);
    try solid.moments(L + 1, e, false, el);
    const shake = try tmp.alloc([L + 1]f64, G);
    try solid.moments(L + 1, e, true, shake);
    const T = try tmp.alloc([L + 1]f64, G * G);
    @memset(T, @splat(0));
    const rate = try tmp.alloc(f64, G);
    const stop = try tmp.alloc(f64, G);
    const sums = try tmp.create(solid_mod.LossSums);
    sums.* = .init(&solid, e[0]);
    for (0..G) |g| {
        var sink: Sink = .{ .e = e, .g = g, .t = T };
        solid.losses(e[g], e[0], e[G - 1], sums, &sink);
        rate[g] = sink.total;
        stop[g] = sink.stop;
    }
    const lam = 1 / el[0][0];
    var range: f64 = 0;
    for (0..G - 1) |g| range += (e[g] - e[g + 1]) * 2 / (stop[g] + stop[g + 1]);
    const bottom = @max(0.5 * range, P * lam);

    // angles, depths
    const mu0 = @cos(tilt * std.math.pi / 180);
    const ga = solid_mod.gauss(N);
    const layer: Layer = .init();
    const thick = layersTo(bottom, lam);
    var zg: [Z]f64 = undefined;
    var dzg: [Z]f64 = undefined;
    {
        var top: f64 = 0;
        for (0..P) |p| {
            for (0..D) |i| {
                zg[p * D + i] = top + thick[p] * layer.x[i];
                dzg[p * D + i] = thick[p] * layer.w[i];
            }
            top += thick[p];
        }
    }
    const g3 = solid_mod.gauss(3);
    var zo: [ZO]f64 = undefined;
    var wo: [ZO]f64 = undefined;
    for (0..STEPS.len - 1) |i| for (0..3) |k| {
        zo[3 * i + k] = lam * (STEPS[i] + (STEPS[i + 1] - STEPS[i]) * g3[0][k]);
        wo[3 * i + k] = lam * (STEPS[i + 1] - STEPS[i]) * g3[1][k];
    };
    const to_out = try tmp.alloc(f64, ZO * Z);
    @memset(to_out, 0);
    for (zo, 0..) |z, k| {
        var p: usize = 0;
        var top: f64 = 0;
        while (p < P - 1 and z >= top + thick[p]) : (p += 1) top += thick[p];
        for (0..D) |i| to_out[k * Z + p * D + i] = layer.value(i, (z - top) / thick[p]);
    }

    var tab: Tab = .{ .gpa = tmp };
    var par: Par = .{ .G = @intCast(G) };
    {
        const S = try tmp.alloc(f64, G * G * L);
        const F = try tmp.alloc(f64, G * G);
        for (T, 0..) |*t, i| {
            for (0..L) |l| S[i * L + l] = t[l] - t[L];
            F[i] = t[L];
        }
        par.S = try tab.put(S);
        par.F = try tab.put(F);
    }
    par.mu = try tab.put(&ga[0]);
    par.w = try tab.put(&ga[1]);
    {
        const v = try tmp.alloc(f64, L * L * N);
        const t = try tmp.create([L][L]f64);
        for (0..N) |j| {
            assoc(ga[0][j], t);
            for (0..L) |m| for (0..L) |l| {
                v[(m * L + l) * N + j] = t[m][l];
            };
        }
        par.lam = try tab.put(v);
        assoc(mu0, t);
        for (0..L) |m| for (0..L) |l| {
            v[m * L + l] = t[m][l] * @as(f64, if (m == 0) 1 else 2) / (2 * std.math.pi);
        };
        par.lam0 = try tab.put(v[0 .. L * L]);
        for (0..L) |m| for (0..PHI) |i| {
            v[m * PHI + i] = @cos(@as(f64, @floatFromInt(m)) * (@as(f64, @floatFromInt(i)) + 0.5) * std.math.pi / PHI);
        };
        par.cosm = try tab.put(v[0 .. L * PHI]);
    }
    for (layer.c) |row| {
        const at = try tab.put(&row);
        if (par.C == 0) par.C = at;
    }
    par.W = try tab.put(&layer.w);
    par.first = try tab.put(&layer.first);
    par.last = try tab.put(&layer.last);
    par.h = try tab.put(h);
    par.zo = try tab.put(&zo);
    par.wo = try tab.put(&wo);
    par.to_out = try tab.put(to_out);
    {
        // the beam's own collision with its exact angle, less what the moments give for it
        var cs: [N * PHI]f64 = undefined;
        var half: [N * PHI]f64 = undefined;
        for (0..N) |j| for (0..PHI) |i| {
            const c = -mu0 * ga[0][j] + @sqrt((1 - mu0 * mu0) * (1 - ga[0][j] * ga[0][j])) * @cos((@as(f64, @floatFromInt(i)) + 0.5) * std.math.pi / PHI);
            cs[j * PHI + i] = c;
            half[j * PHI + i] = (1 - c) / 2;
        };
        const ex = try tmp.alloc(f64, G * N * PHI);
        try solid.dcs(e, &half, ex);
        for (cs, 0..) |c, i| {
            var pl: [L]f64 = undefined;
            legendre(c, &pl);
            for (0..G) |g| {
                var v: f64 = 0;
                for (0..L) |l| v += (@as(f64, @floatFromInt(l)) + 0.5) * (el[g][l] - el[g][L]) * pl[l];
                ex[g * N * PHI + i] -= v / (2 * std.math.pi);
            }
        }
        par.exact = try tab.put(ex);
        const on = try tmp.alloc(f64, G * L);
        for (0..G) |g| on[g] = el[g][L];
        par.el_on = try tab.put(on[0..G]);
        for (0..G) |g| for (0..L) |l| {
            on[g * L + l] = el[g][l] - el[g][L];
        };
        par.count = try tab.put(on);
    }
    {
        // exp(A s) for the last flights, each column divided by its diagonal element
        const unit = lam / 4;
        const A = try tmp.alloc(f64, G * G);
        for (0..G * G) |i| A[i] = T[i][0] * unit;
        const leave = try tmp.alloc(f64, G);
        for (0..G) |g| {
            leave[g] = rate[g] + el[g][0] - T[g * G + g][0];
            A[g * G + g] = -leave[g] * unit;
        }
        par.leave = try tab.put(leave);
        var fl: [FLIGHTS.len]f64 = undefined;
        for (&fl, FLIGHTS) |*x, k| x.* = @as(f64, @floatFromInt(k)) * unit;
        par.flights = try tab.put(&fl);
        const pw = try tmp.alloc(f64, G * G * (FLIGHTS.len + 2));
        const at = struct {
            fn f(m: []f64, n: usize, i: usize) []f64 {
                return m[i * n * n ..][0 .. n * n];
            }
        }.f;
        const term = at(pw, G, FLIGHTS.len);
        const next = at(pw, G, FLIGHTS.len + 1);
        const one = at(pw, G, 1);
        var most: f64 = 0;
        for (0..G) |g| most = @max(most, leave[g] * unit);
        const halvings: usize = @intFromFloat(@max(0, @ceil(@log2(most * 2))));
        const f = 1 / std.math.pow(f64, 2, @floatFromInt(halvings));
        for (A) |*x| x.* *= f;
        @memset(at(pw, G, 0), 0);
        for (0..G) |g| pw[g * G + g] = 1;
        @memcpy(term, at(pw, G, 0));
        @memcpy(one, term);
        for (1..11) |k| {
            times(G, term, A, next);
            for (term, next, one) |*t, x, *o| {
                t.* = x / @as(f64, @floatFromInt(k));
                o.* += t.*;
            }
        }
        for (0..halvings) |_| {
            times(G, one, one, next);
            @memcpy(one, next);
        }
        for (2..FLIGHTS.len) |i| {
            const k = FLIGHTS[i];
            if (k == 3) times(G, at(pw, G, 2), one, at(pw, G, 3)) else {
                const j = std.mem.indexOfScalar(usize, &FLIGHTS, k / 2).?;
                times(G, at(pw, G, j), at(pw, G, j), at(pw, G, i));
            }
        }
        for (FLIGHTS, 0..) |k, i| {
            const m = at(pw, G, i);
            for (0..G) |g| {
                const keep = @exp(-leave[g] * unit * @as(f64, @floatFromInt(k)));
                for (0..G) |to| m[to * G + g] = if (keep > 1e-30) m[to * G + g] / keep else 0;
            }
        }
        par.R = try tab.put(pw[0 .. G * G * FLIGHTS.len]);
    }

    // The beam itself: straight on, less what it loses. For the solid and for each film.
    var edges: [FILMS + 1]f64 = undefined;
    edges[0] = 0;
    for (0..FILMS) |i| edges[i + 1] = lam / 4 * std.math.pow(f64, bottom / (lam / 4), @as(f64, @floatFromInt(i)) / (FILMS - 1));
    var layers: [FILMS + 1][P]f64 = undefined;
    layers[0] = thick;
    for (0..FILMS) |i| layers[i + 1] = layersTo(edges[i + 1], lam);
    const beam = try tmp.alloc(f64, (FILMS + 1) * G * Z);
    for (layers, 0..) |t, run| {
        const b = beam[run * G * Z ..][0 .. G * Z];
        for (0..G) |g| {
            var q: [Z]f64 = @splat(0);
            for (0..g) |a| {
                const f = T[g * G + a][L];
                for (&q, b[a * Z ..][0..Z]) |*x, y| x.* += f * y;
            }
            const sig = el[g][0] - el[g][L] + rate[g] - T[g * G + g][L];
            var in: f64 = if (g == 0) 1 / mu0 else 0;
            for (0..P) |p| in = layer.pass(sig * t[p] / mu0, t[p] / mu0, in, q[p * D ..][0..D], b[g * Z + p * D ..][0..D]);
        }
    }
    par.beam = try tab.put(beam);
    for (layers, 0..) |t, i| {
        const at = try tab.put(&t);
        if (i == 0) par.thick = at;
    }
    try rounds(tmp, &tab, &par, el, el, rate, T);
    var films = par;
    films.extra = 1;
    films.beam += @intCast(G * Z);
    films.thick += P;
    var from = par;
    from.extra = 1;
    from.start = 1;
    {
        const left = try tmp.alloc([L + 1]f64, G);
        const c = try tmp.alloc(f64, G * L);
        for (0..G) |g| {
            for (0..L + 1) |l| left[g][l] = el[g][l] - shake[g][l];
            for (0..L) |l| c[g * L + l] = shake[g][l];
        }
        try rounds(tmp, &tab, &from, left, el, rate, T);
        from.count = try tab.put(c);
        for (0..Z) |i| {
            const at = try tab.put(&thick);
            if (i == 0) from.thick = at;
        }
    }

    // the kernels
    const march = try gp.pipeline("transport/march", if (gp.lim.max_workgroup_storage < NEEDS) shaders.transport_small else shaders.transport, "march");
    const source = try gp.pipeline("transport/source", shaders.transport, "source");
    const leave_ = try gp.pipeline("transport/leave", shaders.transport, "leave");
    const cells = N * ZO * PHI * G;
    var b_tab = gp.storage(tab.v.items.len * 4);
    var b_phi = gp.storage(L * G * L * Z * 4);
    var b_psi = gp.storage(L * G * 2 * N * Z * 4);
    var b_src = gp.storage(cells * 4);
    var b_out = gp.storage(cells * 4);
    var b_phi2 = gp.storage(FILMS * G * L * Z * 4);
    var b_psi2 = gp.storage(FILMS * G * 2 * N * Z * 4);
    var b_film = gp.storage(FILMS * G * N * 4);
    var b_from = gp.storage(Z * G * N * 4);
    defer inline for (.{ &b_tab, &b_phi, &b_psi, &b_src, &b_out, &b_phi2, &b_psi2, &b_film, &b_from }) |b| gp.release(b);
    gp.writeSlice(b_tab, 0, f32, tab.v.items);
    const slow = gp.piece < 50; // (each by itself then)
    gp.dispatch(march, L, 1, 1, &.{ gp.uniform(0, std.mem.asBytes(&par)), b_tab.at(1), b_phi.at(2), b_psi.at(3), b_film.at(4), b_from.at(5) });
    if (slow) gp.submit();
    gp.dispatch(source, @intCast(G), N, 1, &.{ gp.uniform(0, std.mem.asBytes(&par)), b_tab.at(1), b_phi.at(2), b_psi.at(3), b_src.at(4) });
    if (slow) gp.submit();
    gp.dispatch(leave_, N, ZO, 1, &.{ gp.uniform(0, std.mem.asBytes(&par)), b_tab.at(1), b_out.at(4), b_src.at(5) });
    if (slow) gp.submit();
    gp.dispatch(march, 1, FILMS, 1, &.{ gp.uniform(0, std.mem.asBytes(&films)), b_tab.at(1), b_phi2.at(2), b_psi2.at(3), b_film.at(4), b_phi.at(5) });
    if (slow) gp.submit();
    gp.dispatch(march, 1, Z, 1, &.{ gp.uniform(0, std.mem.asBytes(&from)), b_tab.at(1), b_phi2.at(2), b_psi2.at(3), b_from.at(4), b_phi.at(5) });
    if (slow) gp.submit();
    const out = try tmp.alloc(f32, cells);
    const film = try tmp.alloc(f32, FILMS * G * N);
    const set = try tmp.alloc(f32, Z * G * N);
    gp.read(b_out, 0, std.mem.sliceAsBytes(out));
    gp.read(b_film, 0, std.mem.sliceAsBytes(film));
    gp.read(b_from, 0, std.mem.sliceAsBytes(set));
    try gp.wait();

    // sums over directions and depths
    var res: Electrons = .{ .arena = .init(gpa), .beam_kv = kv, .tilt_deg = tilt, .gap_ev = gap, .e = undefined, .h = undefined, .mu = ga[0], .w = ga[1], .exit = undefined, .elastic = undefined, .thermal = undefined, .turning = undefined, .no_loss = undefined, .no_loss_path = undefined, .free_elastic = lam, .free_loss = 1 / rate[0] };
    errdefer res.arena.deinit();
    const keep = res.arena.allocator();
    res.e = try keep.dupe(f64, e);
    res.h = try keep.dupe(f64, h);
    res.exit = try keep.alloc(f64, G * N * PHI);
    @memset(res.exit, 0);
    inline for (.{ &res.elastic, &res.thermal, &res.turning }, .{ ZO, Z, FILMS }) |d, n| {
        d.* = .{ .z = try keep.alloc(f64, n), .dz = try keep.alloc(f64, n), .n = try keep.alloc(f64, G * n), .path = try keep.alloc(f64, G) };
        @memset(d.n, 0);
        @memset(d.path, 0);
    }
    res.no_loss = try keep.alloc(f64, G);
    res.no_loss_path = try keep.alloc(f64, G);
    @memset(res.no_loss, 0);
    @memset(res.no_loss_path, 0);
    @memcpy(res.elastic.z, &zo);
    @memcpy(res.elastic.dz, &wo);
    @memcpy(res.thermal.z, &zg);
    @memcpy(res.thermal.dz, &dzg);
    for (0..FILMS) |i| {
        res.turning.z[i] = (edges[i] + edges[i + 1]) / 2;
        res.turning.dz[i] = edges[i + 1] - edges[i];
    }
    for (0..N) |j| for (0..ZO) |k| for (0..PHI) |p| {
        const v = out[((j * ZO + k) * PHI + p) * G ..][0..G];
        const w = ga[1][j] * 2 * std.math.pi / PHI;
        for (v, 0..) |x, g| {
            res.exit[(g * N + j) * PHI + p] += x;
            res.elastic.n[g * ZO + k] += w * x;
            res.elastic.path[g] += w * x * zo[k] / ga[0][j];
        }
    };
    for (0..G) |g| for (0..N) |j| {
        const w = 2 * std.math.pi * ga[1][j];
        for (0..Z) |k| {
            const x = w * set[(k * G + g) * N + j];
            res.thermal.n[g * Z + k] += x;
            const way = zg[k] / ga[0][j];
            res.thermal.path[g] += x * way;
            // (as many as leave without a loss: they turn too little on the way to count)
            const none = x * @exp(-way * rate[g]);
            res.no_loss[g] += none;
            res.no_loss_path[g] += none * way;
        }
        for (0..FILMS) |k| {
            const before = if (k > 0) film[((k - 1) * G + g) * N + j] else 0;
            res.turning.n[g * FILMS + k] += w * (@as(f64, film[(k * G + g) * N + j]) - before);
        }
    };
    return res;
}
