//! What a solid does to a fast electron, from its atoms and their number per nm³ alone: how often
//! and how strongly they turn it (elastic collisions), and how often it loses how much energy.
//! Nothing here is fitted. Energies in eV, lengths in nm.
//!
//! atoms.bin holds, for each element, the elastic cross section of the free atom and how strongly
//! each of its shells absorbs energy (tools/ makes it). The losses of the solid follow from the
//! dielectric theory: every atom answers the field of the passing electron in proportion to what
//! it absorbs, all atoms feel the same field, and the outer s and p electrons are free. The rate
//! of losses goes with Im(−1/ε); together they count Z electrons per atom.
const std = @import("std");

const blob = @embedFile("atoms.bin");

pub const MC2 = 510998.95;
pub const RE = 2.8179403262e-6;
pub const HC = 1239.84198; // eV nm
const A0 = 0.0529177210903;
const RY = 13.60569;
/// smearing of the losses, eV
const WIDTH = 0.5;
/// energies (steps) of the solid's losses
pub const NW = 154;
/// squared plasmon energy (eV²) of one electron per nm³
const P2 = 4 * std.math.pi * A0 * A0 * A0 * (2 * RY) * (2 * RY);

/// Element, number per nm³, and Debye-Waller B in nm².
pub const Atom = struct { z: u32, n: f64, b: f64 };

fn word(off: usize) u32 {
    return std.mem.readInt(u32, blob[off..][0..4], .little);
}
fn real(off: usize) f64 {
    return @as(f32, @bitCast(word(off)));
}

/// Where things are in atoms.bin.
pub const Layout = struct {
    ne: usize,
    na: usize,
    ng: usize,
    nl: usize,
    e: usize,
    mu: usize,
    grid: usize,
    free: usize,
    el: usize,
    abs: usize,
    lines: usize,

    pub fn get() Layout {
        const nz = word(4);
        var l: Layout = undefined;
        l.ne = word(8);
        l.na = word(12);
        l.ng = word(16);
        l.nl = word(20);
        l.e = 24;
        l.mu = l.e + 4 * l.ne;
        l.grid = l.mu + 4 * l.na;
        l.free = l.grid + 4 * (l.ng + 1);
        l.el = l.free + 4 * nz;
        l.abs = l.el + nz * (8 + 2 * l.ne * l.na);
        l.lines = l.abs + nz * 8 * l.ng;
        return l;
    }
    /// ln of the elastic cross section (nm²/sr) of element z at table energy i and angle k
    fn dcs(l: Layout, z: u32, i: usize, k: usize) f64 {
        const o = l.el + (z - 1) * (8 + 2 * l.ne * l.na);
        const lo = real(o);
        const q: f64 = @floatFromInt(std.mem.readInt(u16, blob[o + 8 + 2 * (i * l.na + k) ..][0..2], .little));
        return lo + (real(o + 4) - lo) * q / 65535;
    }
};

pub const max_z: u32 = 98;

/// Gauss-Legendre points and weights on [0, 1].
pub fn gauss(comptime n: usize) [2][n]f64 {
    var out: [2][n]f64 = undefined;
    for (0..n) |i| {
        var x = @cos(std.math.pi * (@as(f64, @floatFromInt(n - 1 - i)) + 0.75) / (@as(f64, @floatFromInt(n)) + 0.5));
        var dp: f64 = 1;
        for (0..50) |_| {
            var p0: f64 = 1;
            var p1 = x;
            for (1..n) |l| {
                const f: f64 = @floatFromInt(l);
                const p2 = ((2 * f + 1) * x * p1 - f * p0) / (f + 1);
                p0 = p1;
                p1 = p2;
            }
            dp = @as(f64, @floatFromInt(n)) * (x * p1 - p0) / (x * x - 1);
            const d = p1 / dp;
            x -= d;
            if (@abs(d) < 1e-15) break;
        }
        out[0][i] = (x + 1) / 2;
        out[1][i] = 1 / ((1 - x * x) * dp * dp);
    }
    return out;
}

/// P_l(x), l = 0 … out.len − 1.
pub fn legendre(x: f64, out: []f64) void {
    out[0] = 1;
    if (out.len > 1) out[1] = x;
    for (1..out.len -| 1) |l| {
        const f: f64 = @floatFromInt(l);
        out[l + 1] = ((2 * f + 1) * x * out[l] - f * out[l - 1]) / (f + 1);
    }
}

/// Linear interpolation of y(x), x ascending, held beyond the ends.
fn interp(at: f64, x: []const f64, y: []const f64) f64 {
    if (at <= x[0]) return y[0];
    if (at >= x[x.len - 1]) return y[x.len - 1];
    var lo: usize = 0;
    var hi = x.len - 1;
    while (hi - lo > 1) {
        const m = (lo + hi) / 2;
        if (x[m] <= at) lo = m else hi = m;
    }
    return y[lo] + (y[lo + 1] - y[lo]) * (at - x[lo]) / (x[lo + 1] - x[lo]);
}

/// Six table energies around E and their weights: the polynomial through them, in ln E.
const Near = struct { k: usize, w: [6]f64 };

fn near(l: Layout, e: f64) Near {
    const x = @log(e);
    var k: usize = 0;
    while (k + 6 < l.ne and real(l.e + 4 * (k + 3)) < e) k += 1;
    var out: Near = .{ .k = k, .w = undefined };
    for (0..6) |i| {
        const xi = @log(real(l.e + 4 * (k + i)));
        var v: f64 = 1;
        for (0..6) |j| if (j != i) {
            const xj = @log(real(l.e + 4 * (k + j)));
            v *= (x - xj) / (xi - xj);
        };
        out.w[i] = v;
    }
    return out;
}

/// Four table values and their weights: ln of the cross section at sin²(θ/2) = mu, by cubic
/// pieces in ln(mu + the angle in the middle of the table), where the curves are smooth.
const Spot = struct { k: [4]u32, w: [4]f64 };

const Angles = struct {
    y: [512]f64,
    n: usize,
    shift: f64,

    fn init(l: Layout) Angles {
        var a: Angles = .{ .y = undefined, .n = l.na, .shift = real(l.mu + 4 * (l.na / 2)) };
        for (0..l.na) |i| a.y[i] = @log(real(l.mu + 4 * i) + a.shift);
        return a;
    }
    fn at(a: *const Angles, i: usize, y: f64) Spot {
        const n = a.n;
        const x0 = a.y[i];
        const h = a.y[i + 1] - x0;
        const t = (y - x0) / h;
        const m0 = (1 + 2 * t) * (1 - t) * (1 - t);
        const m1 = t * t * (3 - 2 * t);
        const s0 = t * (1 - t) * (1 - t) * h;
        const s1 = -t * t * (1 - t) * h;
        const lo = i -| 1;
        const hi = @min(i + 2, n - 1);
        const d0 = 1 / (a.y[i + 1] - a.y[lo]);
        const d1 = 1 / (a.y[hi] - x0);
        return .{ .k = .{ @intCast(lo), @intCast(i), @intCast(i + 1), @intCast(hi) }, .w = .{ -s0 * d0, m0 - s1 * d1, m1 + s0 * d0, s1 * d1 } };
    }
    pub fn spot(a: *const Angles, mu: f64) Spot {
        const y = @log(std.math.clamp(mu, 0, 1) + a.shift);
        var lo: usize = 0;
        var hi = a.n - 1;
        while (hi - lo > 1) {
            const m = (lo + hi) / 2;
            if (a.y[m] <= y) lo = m else hi = m;
        }
        return a.at(lo, y);
    }
};

/// What a step of absorption adds to an atom's answer at each energy z = E + iδ, δ half the
/// smearing: ln(E' − z) − ln(E' + z) between the step's edges. The same for every solid.
pub const Kernel = struct {
    /// real parts of z; the first of each step in `at`
    z: []f64,
    at: []usize,
    m: [][2]f64,

    fn cuts(a: f64, b: f64) usize {
        return if (b < 125) @intFromFloat(@ceil((b - a) / 0.21)) else 1;
    }

    pub fn init(gpa: std.mem.Allocator) !Kernel {
        const l = Layout.get();
        const at = try gpa.alloc(usize, l.ng);
        errdefer gpa.free(at);
        var n: usize = 0;
        for (at, 0..) |*x, i| {
            x.* = n;
            n += cuts(real(l.grid + 4 * i), real(l.grid + 4 * i + 4));
        }
        const z = try gpa.alloc(f64, n);
        errdefer gpa.free(z);
        const m = try gpa.alloc([2]f64, n * l.ng);
        const d = WIDTH / 2.0;
        for (at, 0..) |first, i| {
            const a = real(l.grid + 4 * i);
            const b = real(l.grid + 4 * i + 4);
            const c = cuts(a, b);
            for (0..c) |k| {
                const zr = a + (b - a) * (@as(f64, @floatFromInt(k)) + 0.5) / @as(f64, @floatFromInt(c));
                z[first + k] = zr;
                var last: [2]f64 = undefined;
                for (0..l.ng + 1) |j| {
                    const u = real(l.grid + 4 * j) - zr;
                    const v = real(l.grid + 4 * j) + zr;
                    const x = [2]f64{ 0.5 * @log((u * u + d * d) / (v * v + d * d)), -std.math.atan2(d, u) - std.math.atan2(d, v) };
                    if (j > 0) m[(first + k) * l.ng + j - 1] = .{ x[0] - last[0], x[1] - last[1] };
                    last = x;
                }
            }
        }
        return .{ .z = z, .at = at, .m = m };
    }
    pub fn deinit(k: *Kernel, gpa: std.mem.Allocator) void {
        gpa.free(k.z);
        gpa.free(k.at);
        gpa.free(k.m);
    }
};

pub const Solid = struct {
    gpa: std.mem.Allocator,
    atoms: []Atom,
    /// electrons per nm³
    electrons: f64,
    /// the losses: energy (eV) and strength (electrons per nm³) of each step
    w: [NW]f64,
    f: [NW]f64,

    pub fn deinit(self: *Solid) void {
        self.gpa.free(self.atoms);
    }

    /// `gap`: the band gap of an insulator (eV), 0 when there is none or it is not known.
    pub fn init(gpa: std.mem.Allocator, atoms: []const Atom, gap: f64, kernel: *const Kernel) !Solid {
        var s: Solid = .{ .gpa = gpa, .atoms = try gpa.dupe(Atom, atoms), .electrons = 0, .w = undefined, .f = undefined };
        errdefer gpa.free(s.atoms);
        for (atoms) |a| {
            if (a.z < 1 or a.z > max_z) return error.UnknownElement;
            s.electrons += @as(f64, @floatFromInt(a.z)) * a.n;
        }
        try s.spectrum(gap, kernel);
        return s;
    }

    /// Strength of the losses in every step of energy.
    fn spectrum(s: *Solid, gap: f64, kernel: *const Kernel) !void {
        const l = Layout.get();
        const ng = l.ng;
        const gpa = s.gpa;
        const mem = try gpa.alloc(f64, 4 * ng + 2);
        defer gpa.free(mem);
        const grid = mem[0 .. ng + 1];
        const absorb = mem[ng + 1 ..][0..ng];
        const tail = mem[2 * ng + 1 ..][0..ng];
        const cum = mem[3 * ng + 1 ..][0 .. ng + 1];
        for (grid, 0..) |*v, i| v.* = real(l.grid + 4 * i);
        @memset(absorb, 0);
        @memset(tail, 0);
        var free: f64 = 0;
        for (s.atoms) |a| {
            free += a.n * real(l.free + 4 * (a.z - 1));
            const o = l.abs + (a.z - 1) * 8 * ng;
            for (0..ng) |i| {
                absorb[i] += a.n * real(o + 4 * i);
                tail[i] += a.n * real(o + 4 * (ng + i));
            }
        }
        // the outer electrons absorb as in the atom only above their plasmon energy
        const edge = @sqrt(P2 * free + gap * gap);
        var bound: f64 = 0;
        for (0..ng) |i| if ((grid[i] + grid[i + 1]) / 2 > edge) {
            absorb[i] += tail[i];
            bound += tail[i];
        };
        // the losses on the kernel's energies (finer than the steps where peaks can be narrow)
        cum[0] = 0;
        const Add = struct {
            fn pole(strength: f64, w2: f64, r: f64, q: f64, x: *f64, y: *f64) void {
                const d = w2 - r;
                const k = strength / (d * d + q * q);
                x.* += k * d;
                y.* += k * q;
            }
        };
        for (absorb, 0..) |*v, i| v.* /= grid[i + 1] - grid[i];
        for (0..ng) |i| {
            var loss: f64 = 0;
            const cuts = Kernel.cuts(grid[i], grid[i + 1]);
            for (0..cuts) |c| {
                const row = kernel.at[i] + c;
                const zr = kernel.z[row];
                const zi = WIDTH / 2.0;
                var re: f64 = 0;
                var im: f64 = 0;
                for (absorb, kernel.m[row * ng ..][0..ng]) |v, k| {
                    re += v * k[0];
                    im += v * k[1];
                }
                const zz = zr * zr + zi * zi;
                var cr = (re * zr + im * zi) / (2 * zz);
                var ci = (im * zr - re * zi) / (2 * zz);
                const qr = zr * zr - zi * zi;
                const qi = 2 * zr * zi;
                Add.pole(free - bound, gap * gap, qr, qi, &cr, &ci);
                for (s.atoms) |x| for (0..l.nl) |k| {
                    const o = l.lines + (x.z - 1) * 8 * l.nl + 8 * k;
                    const st = real(o + 4);
                    if (st > 0) Add.pole(x.n * st, real(o) * real(o), qr, qi, &cr, &ci);
                };
                const er = 1 + P2 * cr;
                const ei = P2 * ci;
                loss += zr * ei / (er * er + ei * ei);
            }
            cum[i + 1] = cum[i] + 2.0 / std.math.pi / P2 * loss * (grid[i + 1] - grid[i]) / @as(f64, @floatFromInt(cuts));
        }
        var edges: [NW + 1]f64 = undefined;
        for (0..69) |i| edges[i] = std.math.pow(f64, 60, @as(f64, @floatFromInt(i)) / 68);
        for (1..87) |i| edges[68 + i] = 60 * std.math.pow(f64, 5000, @as(f64, @floatFromInt(i)) / 86);
        var sum: f64 = 0;
        for (0..NW) |i| {
            s.w[i] = @sqrt(edges[i] * edges[i + 1]);
            s.f[i] = interp(edges[i + 1], grid, cum) - interp(edges[i], grid, cum);
            sum += s.f[i];
        }
        for (&s.f) |*v| v.* *= s.electrons / sum;
    }

    /// The polarization of the solid takes this off the logarithm of the transverse losses.
    fn densityCorrection(s: *const Solid, e: f64) f64 {
        const g = (1 + e / MC2) * (1 + e / MC2);
        const pl = 4 * std.math.pi * s.electrons * A0 * A0 * A0 * (2 * RY) * (2 * RY);
        const t = s.electrons / (g * pl);
        var x: f64 = 0;
        for (0..12) |_| {
            var a: f64 = 0;
            var b: f64 = 0;
            for (s.w, s.f) |w, f| {
                const d = 1 / (w * w + x);
                a += d * f;
                b += d * d * f;
            }
            x = @max(x + (1 / t - 1 / a) * a * a / b, 0);
        }
        if (!(x > 0)) return 0;
        var v: f64 = 0;
        for (s.w, s.f) |w, f| v += f * std.math.log1p(x / (w * w));
        return v / s.electrons - x / (g * pl);
    }

    /// All losses of an electron of energy e as a list of points, each handed to
    /// `sink.add(loss, rate per nm, cosine of the deflection)`. An electron bound with energy W
    /// that takes up the recoil q costs W + q, at a rate as 1 / (q (W + q)), times Møller's
    /// factor for two equal particles.
    pub fn losses(s: *const Solid, e: f64, e_max: f64, e_min: f64, sum: *const LossSums, sink: anytype) void {
        const a = (e / (e + MC2)) * (e / (e + MC2));
        const p0 = @sqrt(e * (e + 2 * MC2));
        const b2 = e * (e + 2 * MC2) / ((e + MC2) * (e + MC2));
        const pre = 2 * std.math.pi * RE * RE * MC2 / b2;
        const K = struct {
            e: f64,
            a: f64,
            p0: f64,
            fn moller(k: @This(), v: f64, w: f64) f64 {
                const r = k.e + w - v;
                return 1 + (v / r) * (v / r) - (1 - k.a) * v / r + k.a * (v / (k.e + w)) * (v / (k.e + w));
            }
            fn cosine(k: @This(), v: f64, q: f64) f64 {
                const p1 = @sqrt((k.e - v) * (k.e - v + 2 * MC2));
                const dp = v * (2 * k.e - v + 2 * MC2) / (k.p0 + p1);
                return 1 - 2 * std.math.clamp((q * (q + 2 * MC2) - dp * dp) / (4 * k.p0 * p1), 0, 1);
            }
        };
        const k: K = .{ .e = e, .a = a, .p0 = p0 };
        const g4 = comptime blk: {
            @setEvalBranchQuota(20000);
            break :blk gauss(4);
        };
        // recoil below W, evenly in ln q; and the transverse part, which does not deflect
        const g2 = (1 + e / MC2) * (1 + e / MC2);
        const trans = @max(@log(g2) - b2 - s.densityCorrection(e), 0);
        for (s.w, s.f) |w, f| {
            if (!(w < 0.99 * e)) continue;
            const q0 = recoil(e, w);
            const ln = @log(@max(@min(w, (e - w) / 2), q0) / q0);
            for (g4[0], g4[1]) |x, wt| {
                const q = q0 * @exp(ln * x);
                const v = w + q;
                sink.add(v, pre * f * ln * wt / v * k.moller(v, w), k.cosine(v, q));
            }
            sink.add(w, pre * f * trans / w, 1);
        }
        // larger recoil: every oscillator with W < v / 2 can give the loss v
        const lo = 2 * s.w[0];
        const span = @log(e / 2 / lo);
        const panels = 35;
        for (0..panels) |p| for (g4[0], g4[1]) |x, wt| {
            const lv = span * (@as(f64, @floatFromInt(p)) + x) / panels;
            const v = lo * @exp(lv);
            const at = lv / @log(e_max / 2 / lo) * (LossSums.n - 1);
            const g = sum.at(0, at);
            const m = sum.at(1, at) / @max(g, 1e-300);
            sink.add(v, pre * span * wt / panels * g * k.moller(v, m), k.cosine(v, v - m));
        };
        for (0..3) |p| for (g4[0], g4[1]) |x, wt| {
            const u = e * (0.5 + 0.25 * (@as(f64, @floatFromInt(p)) + x) / 3);
            var g: f64 = 0;
            var m: f64 = 0;
            for (s.w, s.f) |w, f| if (w > 0.01 * e_min and w < u / 2 and w > 2 * u - e) {
                const y = f / (u - w) * k.moller(u, w);
                g += y;
                m += y * w;
            };
            if (g > 0) sink.add(u, pre * 0.25 * e * wt / 3 * g / u, k.cosine(u, u - m / g));
        };
    }

    /// Integrals of the elastic cross section times P_l (l < out[0].len), summed over the atoms
    /// (1/nm), at the energies `e`. `thermal`: only collisions that shake the atom, the share
    /// 1 − exp(−2 B s²) with s = sin(θ/2) / wavelength.
    pub fn moments(s: *const Solid, comptime L: usize, e: []const f64, thermal: bool, out: [][L]f64) !void {
        const l = Layout.get();
        const ang = Angles.init(l);
        const pts = 5;
        const g = gauss(pts);
        const n = (l.na - 1) * pts;
        const pl = try s.gpa.alloc([L]f64, n);
        defer s.gpa.free(pl);
        const sp = try s.gpa.alloc(Spot, n);
        defer s.gpa.free(sp);
        const wm = try s.gpa.alloc([2]f64, n);
        defer s.gpa.free(wm);
        for (0..l.na - 1) |i| for (0..pts) |j| {
            const h = ang.y[i + 1] - ang.y[i];
            const y = ang.y[i] + h * g[0][j];
            const m = @exp(y) - ang.shift;
            sp[i * pts + j] = ang.at(i, y);
            wm[i * pts + j] = .{ 4 * std.math.pi * h * g[1][j] * (m + ang.shift), m };
            legendre(1 - 2 * m, &pl[i * pts + j]);
        };
        const tab = try s.gpa.alloc([L]f64, l.ne);
        defer s.gpa.free(tab);
        for (tab, 0..) |*t, ie| {
            t.* = @splat(0);
            const en = real(l.e + 4 * ie);
            const s2 = 2 * en * (en + 2 * MC2) / (HC * HC);
            for (s.atoms) |a| for (0..n) |i| {
                var v: f64 = 0;
                for (sp[i].k, sp[i].w) |k, w| v += w * l.dcs(a.z, ie, k);
                var x = a.n * wm[i][0] * @exp(v);
                if (thermal) x *= -std.math.expm1(-a.b * s2 * wm[i][1]);
                const xv: @Vector(L, f64) = @splat(x);
                t.* = @as(@Vector(L, f64), t.*) + xv * @as(@Vector(L, f64), pl[i]);
            };
        }
        for (e, out) |x, *o| {
            const c = near(l, x);
            var v: @Vector(L, f64) = @splat(0);
            for (c.w, 0..) |w, i| v += @as(@Vector(L, f64), @splat(w)) * @as(@Vector(L, f64), tab[c.k + i]);
            o.* = v;
        }
    }

    /// Σ density × cross section per solid angle (1/nm/sr) at the energies `e` and the angles
    /// sin²(θ/2) = `mu`: out[energy · mu.len + angle].
    pub fn dcs(s: *const Solid, e: []const f64, mu: []const f64, out: []f64) !void {
        const l = Layout.get();
        const ang = Angles.init(l);
        const tab = try s.gpa.alloc(f64, l.ne * mu.len);
        defer s.gpa.free(tab);
        @memset(out, 0);
        for (s.atoms) |a| {
            for (mu, 0..) |m, i| {
                const sp = ang.spot(m);
                for (0..l.ne) |ie| {
                    var v: f64 = 0;
                    for (sp.k, sp.w) |k, w| v += w * l.dcs(a.z, ie, k);
                    tab[ie * mu.len + i] = v;
                }
            }
            for (e, 0..) |x, g| {
                const c = near(l, x);
                for (0..mu.len) |i| {
                    var v: f64 = 0;
                    for (c.w, 0..) |w, k| v += w * tab[(c.k + k) * mu.len + i];
                    out[g * mu.len + i] += a.n * @exp(v);
                }
            }
        }
    }
};

/// The smallest recoil (eV) of an electron at rest when the fast one loses w.
fn recoil(e: f64, w: f64) f64 {
    const dp = w * (2 * e - w + 2 * MC2) / (@sqrt(e * (e + 2 * MC2)) + @sqrt(@max(e - w, 0) * (e - w + 2 * MC2)));
    return dp * dp / (@sqrt(dp * dp + MC2 * MC2) + MC2);
}

/// For a loss v on an even grid of ln v up to half the beam's energy: Σ f / (v − W) over the
/// oscillators with W < v / 2, and the same with W.
pub const LossSums = struct {
    const n = 600;
    v: [2][n]f64,

    pub fn init(s: *const Solid, e_max: f64) LossSums {
        var out: LossSums = .{ .v = undefined };
        const lo = 2 * s.w[0];
        for (0..n) |i| {
            const v = lo * std.math.pow(f64, e_max / 2 / lo, @as(f64, @floatFromInt(i)) / (n - 1));
            out.v[0][i] = 0;
            out.v[1][i] = 0;
            for (s.w, s.f) |w, f| if (w < v / 2) {
                out.v[0][i] += f / (v - w);
                out.v[1][i] += f / (v - w) * w;
            };
        }
        return out;
    }
    fn at(self: *const LossSums, k: usize, x: f64) f64 {
        const c = std.math.clamp(x, 0, n - 1);
        const i = @min(@as(usize, @intFromFloat(c)), n - 2);
        const t = c - @as(f64, @floatFromInt(i));
        return self.v[k][i] * (1 - t) + self.v[k][i + 1] * t;
    }
};
