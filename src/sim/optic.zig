//! What one atom does to a diffracted wave, worked out in double precision for the two solvers
//! (folded.zig, tiles.zig).
//!
//! The factors f + i f' are Weickenmeier and Kohl's (four pairs a, b per element), with the
//! thermal and the core-loss absorption. Lengths in nm, wave numbers in 1/nm, B in Å².
const std = @import("std");
const tables = @import("tables.zig");
const gauss = @import("solid.zig").gauss;

const PI = std.math.pi;
const EUL = 0.57721566490153286;
/// Strength of a factor of 1 in the wave equation, per nm² (before division by the wave number).
pub const COUPLING = 0.04787801 * 0.664840340614319;
const PANELS = 100;
const NP = 8 * PANELS;
const Q_MAX = 160.0;
const V8 = @Vector(8, f64);

pub const C = struct {
    re: f64,
    im: f64,
    pub fn mul(a: C, b: C) C {
        return .{ .re = a.re * b.re - a.im * b.im, .im = a.re * b.im + a.im * b.re };
    }
    pub fn add(a: C, b: C) C {
        return .{ .re = a.re + b.re, .im = a.im + b.im };
    }
    pub fn sub(a: C, b: C) C {
        return .{ .re = a.re - b.re, .im = a.im - b.im };
    }
    pub fn scale(a: C, s: f64) C {
        return .{ .re = a.re * s, .im = a.im * s };
    }
    pub fn div(a: C, b: C) C {
        const s = 1 / (b.re * b.re + b.im * b.im);
        return .{ .re = s * (a.re * b.re + a.im * b.im), .im = s * (a.im * b.re - a.re * b.im) };
    }
    pub fn norm(a: C) f64 {
        return a.re * a.re + a.im * a.im;
    }
    pub fn exp(a: C) C {
        const r = @exp(a.re);
        return .{ .re = r * @cos(a.im), .im = r * @sin(a.im) };
    }
};
pub const zero: C = .{ .re = 0, .im = 0 };

/// One kind of atom: element and B (Å²).
pub const Kind = struct { z: u32, b: f64 };

/// The electron in the crystal: voltage (kV), wave number (1/nm), and π/k times the coupling.
pub const Medium = struct {
    kv: f64,
    k: f64,
    pre: f64,
};

/// exp(x) E1(x), x > 0
fn e1x(x: f64) f64 {
    if (x < 2) {
        var s: f64 = 0;
        var t: f64 = 1;
        for (1..24) |n| {
            const r = 1 / @as(f64, @floatFromInt(n));
            t *= -x * r;
            s -= t * r;
        }
        return @exp(x) * (s - EUL - @log(x));
    }
    var a: f64 = 1;
    var b: f64 = 0;
    var c = x;
    var d: f64 = 1;
    const m: usize = 20 + @as(usize, @intFromFloat(80 / x));
    for (1..m + 1) |i| {
        const n: f64 = @floatFromInt(i);
        var y = c + n * a;
        var z = d + n * b;
        a = c;
        b = d;
        c = y;
        d = z;
        y = x * c + n * a;
        z = x * d + n * b;
        a = c;
        b = d;
        c = y;
        d = z;
        if (@abs(c) > 1e100) {
            a *= 1e-100;
            b *= 1e-100;
            c *= 1e-100;
            d *= 1e-100;
        }
    }
    return d / c;
}

/// exp(−x) Ei(x), x > 0
fn eix(x: f64) f64 {
    if (x > 24) {
        const y = 1 / x;
        var r: f64 = 1;
        var t: f64 = 1;
        for (1..24) |n| {
            t *= @as(f64, @floatFromInt(n)) * y;
            r += t;
        }
        return r * y;
    }
    var s: f64 = 0;
    var t: f64 = 1;
    const m: usize = 20 + @as(usize, @intFromFloat(2.5 * x));
    for (1..m) |n| {
        const r = 1 / @as(f64, @floatFromInt(n));
        t *= x * r;
        s += t * r;
    }
    return @exp(-x) * (EUL + @log(x) + s);
}
fn pair(a: f64, b: f64, c: f64) f64 {
    return @exp(b - a) * eix(b) - @exp(c - a) * eix(c);
}
fn ei(x: f64) f64 {
    return -@exp(-x) * e1x(x);
}

const NT = 32;
const QT = 10.0;
const XT = 3.466711037884725; // asinh(160 / QT)

/// The thermal part of f' is a sum over pairs of the fitted terms, slow but smooth in q: worked
/// out at 32 points q = 10 sinh(x) and interpolated (Chebyshev points, off by 1e-7).
pub const Thermal = struct {
    v: [NT]f64,
    /// the parts of the core-loss absorption, and then of all absorption, that count
    /// (diffract.zig `hold`)
    core: f64 = 1,
    share: f64 = 1,

    pub fn init(kind: Kind) Thermal {
        const ka = &tables.wk_a[kind.z - 1];
        const kb = &tables.wk_b[kind.z - 1];
        const u = 16 * PI * PI;
        var out: Thermal = .{ .v = @splat(0) };
        for (&out.v, 0..) |*o, n| {
            const q = if (n == NT - 1) 0 else QT * std.math.sinh((@cos(PI * @as(f64, @floatFromInt(n)) / (NT - 1.0)) + 1) / 2 * XT);
            const m = kind.b / u;
            const g2 = (0.2 * PI * q) * (0.2 * PI * q);
            for (0..4) |i| for (i..4) |j| {
                const A = kb[i] / u;
                const D = kb[j] / u;
                const s = A + D;
                const Am = A + m;
                const Dm = D + m;
                const sm = s + 2 * m;
                const A2 = A + 2 * m;
                const D2 = D + 2 * m;
                var v: f64 = undefined;
                if (g2 < 1e-9) {
                    v = PI * (A * @log(s / A) + D * @log(s / D)) - PI * (A2 * @log(sm / A2) + D * @log(sm / D2) + 2 * m * @log(2 * m / D2));
                } else {
                    const x1 = 2 * EUL + @log(A * g2) + @log(D * g2) - 2 * ei(A * D * g2 / s) + pair(A * g2, A * A * g2 / s, A * g2) + pair(D * g2, D * D * g2 / s, D * g2);
                    const x2 = 2 * (ei(m * Am * g2 / A2) + ei(m * Dm * g2 / D2) - ei(Am * Dm * g2 / sm) - ei(m * g2 / 2)) +
                        pair(m * g2, m * g2 / 2, m * m * g2 / A2) + pair(m * g2, m * g2 / 2, m * m * g2 / D2) + pair(Am * g2, Am * Am * g2 / sm, Am * Am * g2 / A2) + pair(Dm * g2, Dm * Dm * g2 / sm, Dm * Dm * g2 / D2);
                    v = PI / g2 * (@exp(-m * g2) * x1 - x2);
                }
                o.* += @as(f64, if (i == j) 1 else 2) * ka[i] * ka[j] * v * u * u;
            };
        }
        return out;
    }

    fn at(t: *const Thermal, q: f64) f64 {
        const x = 2 * std.math.asinh(q / QT) / XT - 1;
        var sum: f64 = 0;
        var th: f64 = 0;
        for (0..NT) |n| {
            const d = x - node[n];
            if (@abs(d) < 1e-13) return t.v[n];
            const w = @as(f64, if (n % 2 == 1) -1 else 1) * @as(f64, if (n > 0 and n < NT - 1) 1 else 0.5) / d;
            th += w * t.v[n];
            sum += w;
        }
        return th / sum;
    }
    const node = blk: {
        @setEvalBranchQuota(10000);
        var v: [NT]f64 = undefined;
        for (&v, 0..) |*x, n| x.* = @cos(PI * @as(f64, @floatFromInt(n)) / (NT - 1.0));
        break :blk v;
    };
};

/// f + i f' at q (1/nm)
pub fn factor(q: f64, kind: Kind, kv: f64, th: *const Thermal) C {
    const ka = &tables.wk_a[kind.z - 1];
    const kb = &tables.wk_b[kind.z - 1];
    const Z: f64 = @floatFromInt(kind.z);
    const s2 = q * q / 400;
    const rel = (kv + 511) / 511;
    var el: f64 = 0;
    for (ka, kb) |a, b| el += a * (if (b * s2 < 1e-6) b else -std.math.expm1(-b * s2) / s2);
    const k0 = 0.5068 * @sqrt(1022 * kv + kv * kv);
    const a0: f64 = 0.5289;
    const te = 6e-3 * Z / (2 * kv) * (2 * kv + 1022) / (kv + 1022);
    const ta = 1 / (k0 * 0.885 * a0 / std.math.cbrt(Z));
    const w = 0.2 * PI * q / k0 / ta;
    const kk = te / ta;
    const o2 = w * w;
    const k2 = kk * kk;
    const so = @sqrt(o2 + 4 * k2);
    const s3 = @sqrt(o2 + 4 * (1 + k2));
    const qq = @sqrt((1 + o2) * (1 + o2) + 4 * k2 * o2);
    const x1 = w / ((1 + o2) * so) * @log((w + so) / (2 * kk));
    const x2 = @log((1 + 2 * k2 + o2 + qq) / (2 * kk * @sqrt(1 + k2))) / qq;
    const x3 = if (w > 1e-2) @log((w + s3) / (2 * @sqrt(1 + k2))) / (w * s3) else 1 / (4 * (1 + k2));
    const core = 4 / (a0 * a0) * 2 * PI / (k0 * k0) * 2 * Z / (ta * ta) * (-x1 + x2 - x3) * @exp(-kind.b * s2);
    return .{ .re = rel * @exp(-kind.b * s2) * el, .im = th.share * @max(0, th.core * core + th.at(q)) * rel * rel / (4 * PI * k0) };
}

/// The atom's potential as the phase it adds per nm, at the radii (i + 1) h.
fn potential(gpa: std.mem.Allocator, kind: Kind, m: Medium, th: *const Thermal, h: f64, out: []C) !void {
    const F = try gpa.alloc([2]V8, PANELS);
    defer gpa.free(F);
    const g = gauss(8);
    const c: f64 = Q_MAX / 2.0 / @as(f64, PANELS);
    for (F, 0..) |*f, p| inline for (0..8) |j| {
        const q = (@as(f64, @floatFromInt(p)) + g[0][j]) * 2 * c;
        const v = factor(q, kind, m.kv, th).scale(4 * PI * q * g[1][j] * 2 * c);
        f[0][j] = v.re;
        f[1][j] = v.im;
    };
    for (out, 0..) |*o, i| {
        const r = @as(f64, @floatFromInt(i + 1)) * h;
        var cs: V8 = undefined;
        var sn: V8 = undefined;
        inline for (0..8) |j| {
            const a = 2 * PI * r * (g[0][j] * 2 * c - c);
            cs[j] = @cos(a);
            sn[j] = @sin(a);
        }
        var y = @sin(2 * PI * r * c);
        var x = @cos(2 * PI * r * c);
        const dy = @sin(4 * PI * r * c);
        const dx = @cos(4 * PI * r * c);
        var re: V8 = @splat(0);
        var im: V8 = @splat(0);
        for (F) |f| {
            const s = @as(V8, @splat(y)) * cs + @as(V8, @splat(x)) * sn;
            re += s * f[0];
            im += s * f[1];
            const z = x * dx - y * dy;
            y = x * dy + y * dx;
            x = z;
        }
        const f = m.pre / (2 * PI * r);
        o.* = .{ .re = f * @reduce(.Add, re), .im = f * @reduce(.Add, im) };
    }
}

// ── folded waves ──

pub const NQ = 362;
const LM = 80;
const NR = 2000;
const NC = 800;
const DR = 0.00025;

/// An atom as the folded waves take it: its factor and its spread in depth, every 0.25 per nm,
/// and the light an emitter gets from the wave in its own atom's field.
pub const Folded = struct {
    mean: C,
    f: [NQ]C,
    m: [NQ]C,
    /// light per angular momentum
    light: [LM]f64,
    /// brightness, and the displacement (nm) of a bare emitter that looks as wide
    bright: f64,
    blur: f64,
    /// the light as one point in the middle (this share) and a circle of radius r
    mid: f64,
    r: f64,

    pub fn init(gpa: std.mem.Allocator, kind: Kind, md: Medium, th: *const Thermal) !Folded {
        var s: Folded = undefined;
        const v = try gpa.alloc(C, 2 * NR);
        defer gpa.free(v);
        try potential(gpa, kind, md, th, DR, v[0..NR]);
        // the wave equation turns v into v / (1 + v / 4πk): the second half is what that adds
        for (v[0..NR], v[NR..]) |x, *y| y.* = x.div(.{ .re = 1 + x.re / (4 * PI * md.k), .im = x.im / (4 * PI * md.k) }).sub(x);
        for (0..361) |i| {
            const q = @as(f64, @floatFromInt(i)) * 0.25;
            const qm = @max(q, 0.05);
            const D = 0.01; // half a step of the slope below
            const f = factor(q, kind, md.kv, th);
            const g = factor(qm + D, kind, md.kv, th).sub(factor(qm - D, kind, md.kv, th)).scale(50);
            var x = zero;
            var y = zero;
            const w0 = 2 * PI * q;
            const w1 = 2 * PI * qm;
            const s0 = @sin(w0 * DR);
            const c0 = @cos(w0 * DR);
            const s1 = @sin(w1 * DR);
            const c1 = @cos(w1 * DR);
            var S: f64 = 0;
            var K: f64 = 1;
            var S1: f64 = 0;
            var K1: f64 = 1;
            for (0..NC) |j| {
                const r = @as(f64, @floatFromInt(j + 1)) * DR;
                const u = v[NR + j].scale(4 * PI * DR * r);
                var t = S * c0 + K * s0;
                K = K * c0 - S * s0;
                S = t;
                t = K1 * c1 - S1 * s1;
                S1 = S1 * c1 + K1 * s1;
                K1 = t;
                x = x.add(u.scale(if (q > 0) S / w0 else r));
                y = y.add(u.scale((K1 * w1 * r - S1) / (w1 * qm)));
            }
            const F = f.scale(md.pre).add(x);
            const G = g.scale(md.pre).add(y).scale(-1 / (4 * PI * PI * qm));
            s.f[i] = .{ .re = -F.im, .im = F.re };
            s.m[i] = .{ .re = -G.im, .im = G.re };
            if (i == 0) s.mean = (C{ .re = 1, .im = 0 }).sub(f.scale(md.pre).div(F));
        }
        s.f[361] = zero;
        s.m[361] = zero;
        for (0..LM) |l| s.light[l] = shine(kind, md, v[0..NR], l);
        s.bright = s.glow(md.k, 0);
        const u = @sqrt(kind.b / (8 * PI * PI)) / 10;
        const q = @min(1 / (2 * PI * u), md.k);
        s.blur = @sqrt(-2 * @log(s.glow(md.k, q) / s.bright)) / (2 * PI * q);
        s.cloud(md.k);
        return s;
    }

    /// light of the emitter in two directions q per nm apart
    pub fn glow(s: *const Folded, k: f64, q: f64) f64 {
        const x = 1 - q * q / (2 * k * k);
        var a: f64 = 1;
        var b = x;
        var sum: f64 = 0;
        for (s.light, 0..) |v, i| {
            const l: f64 = @floatFromInt(i);
            sum += v * a;
            const c = ((2 * l + 3) * x * b - (l + 1) * a) / (l + 2);
            a = b;
            b = c;
        }
        return sum;
    }

    /// the point and the circle that come closest to the exact coherence at q = 2 + 4 i
    fn cloud(s: *Folded, k: f64) void {
        var seen: [8]f64 = undefined;
        for (&seen, 0..) |*x, i| x.* = s.glow(k, 2 + 4 * @as(f64, @floatFromInt(i))) / s.bright;
        s.mid = 0;
        s.r = 1.3258 * s.blur;
        var low: f64 = 1e9;
        for (0..61) |j| {
            const r = s.blur * (1 + 0.025 * @as(f64, @floatFromInt(j)));
            var a: f64 = 0;
            var b: f64 = 0;
            var c: f64 = 0;
            for (seen, 0..) |z, i| {
                const q = 2 + 4 * @as(f64, @floatFromInt(i));
                const w = q * @exp(-q * q / 196);
                const J = j0(2 * PI * r * q);
                a += w * (1 - J) * (1 - J);
                b += w * (1 - J) * (z - J);
                c += w * (z - J) * (z - J);
            }
            const m = std.math.clamp(b / a, 0.02, 0.7);
            const e = c - 2 * m * b + m * m * a;
            if (e < low) {
                low = e;
                s.mid = m;
                s.r = r;
            }
        }
    }
};

/// The Bessel function J0.
pub fn j0(x: f64) f64 {
    if (x < 8) {
        const y = x * x;
        const a = 57568490574.0 + y * (-13362590354.0 + y * (651619640.7 + y * (-11214424.18 + y * (77392.33017 + y * (-184.9052456)))));
        const b = 57568490411.0 + y * (1029532985.0 + y * (9494680.718 + y * (59272.64853 + y * (267.8532712 + y))));
        return a / b;
    }
    const z = 8 / x;
    const y = z * z;
    const t = x - 0.785398164;
    const a = 1 + y * (-0.1098628627e-2 + y * (0.2734510407e-4 + y * (-0.2073370639e-5 + y * 0.2093887211e-6)));
    const b = -0.1562499995e-1 + y * (0.1430488765e-3 + y * (-0.6911147651e-5 + y * (0.7621095161e-6 - y * 0.934935152e-7)));
    return @sqrt(0.636619772 / x) * (@cos(t) * a - z * @sin(t) * b);
}

/// Growth of a regular radial wave over one step from radius r, where the potential is weak.
fn growth(l: usize, K: f64, r: f64, h: f64) f64 {
    const fl: f64 = @floatFromInt(l);
    if (l < 8) {
        const s = struct {
            fn f(x: f64, n: f64) f64 {
                return std.math.pow(f64, x, n + 1) * (1 - x * x / (2 * (2 * n + 3)));
            }
        }.f;
        return s(K * (r + h), fl) / s(K * r, fl);
    }
    const m = r + h / 2;
    return @exp(@sqrt(@max(fl * (fl + 1) / (m * m) - K * K, 0)) * h);
}

/// u'' + (K² + 2 K v − l (l + 1) / r²) u = 0 by Numerov's method, at the radii (i + 1) h, v at every
/// `skip`-th of its own: u at the last radius and at radius j, and the integral of |u|² times the
/// thermal cloud (variance sg2).
fn radial(K: f64, v: ?[]const C, skip: usize, n: usize, h: f64, l: usize, j: usize, sg2: f64) struct { end: C, at: C, sum: f64 } {
    const fl: f64 = @floatFromInt(l);
    const ll = fl * (fl + 1);
    const c = h * h / 12;
    const W = struct {
        fn f(i: usize, K_: f64, v_: ?[]const C, sk: usize, h_: f64, c_: f64, l_: f64) C {
            const r = 1 / (@as(f64, @floatFromInt(i + 1)) * h_);
            const y = if (v_) |q| q[sk * (i + 1) - 1] else zero;
            return .{ .re = 1 + c_ * (K_ * K_ + 2 * K_ * y.re - l_ * r * r), .im = c_ * 2 * K_ * y.im };
        }
    }.f;
    const start: usize = @max(1, @as(usize, @intFromFloat(0.6 * fl / K / h)));
    var u: C = .{ .re = growth(l, K, @as(f64, @floatFromInt(start)) * h, h), .im = 0 };
    var x = W(start - 1, K, v, skip, h, c, ll);
    var y = u.mul(W(start, K, v, skip, h, c, ll));
    var at = zero;
    var sum: f64 = 0;
    var i = start;
    while (i < n) : (i += 1) {
        if (i > start) {
            const z = u.scale(12).sub(y.scale(10)).sub(x);
            x = y;
            y = z;
            u = z.div(W(i, K, v, skip, h, c, ll));
        }
        const r = @as(f64, @floatFromInt(i + 1)) * h;
        const s = u.norm();
        if (r * r < 72 * sg2) sum += s * @exp(-r * r / (2 * sg2));
        if (i == j) at = u;
        if (s > 1e100) {
            x = x.scale(1e-60);
            y = y.scale(1e-60);
            u = u.scale(1e-60);
            at = at.scale(1e-60);
            sum *= 1e-120;
        }
    }
    return .{ .end = u, .at = at, .sum = sum };
}

/// x j_l(x) and x y_l(x) by upward recurrence.
fn free(x: f64, l: usize) [2]f64 {
    const s = @sin(x);
    const c = @cos(x);
    var p = s;
    var q = s / x - c;
    var P = -c;
    var Q = -c / x - s;
    for (1..l + 1) |i| {
        const f = @as(f64, @floatFromInt(2 * i + 1)) / x;
        const a = f * q - p;
        p = q;
        q = a;
        const b = f * Q - P;
        P = Q;
        Q = b;
    }
    return .{ p, P };
}

/// The light an emitter at its thermal places takes from an incoming wave of angular momentum l in
/// its own atom's field, times 2 l + 1.
fn shine(kind: Kind, md: Medium, v: []const C, l: usize) f64 {
    const K = 2 * PI * md.k;
    const h = 2 * DR;
    const n = NR / 2;
    const j = n - 1 - @as(usize, @intFromFloat(0.7 / K / h));
    const w = radial(K, v, 2, n, h, l, j, kind.b / (800 * PI * PI));
    const a = free(K * @as(f64, n) * h, l);
    const b = free(K * @as(f64, @floatFromInt(j + 1)) * h, l);
    const D = 1 / (a[0] * b[1] - b[0] * a[1]);
    const A = w.end.scale(b[1]).sub(w.at.scale(a[1])).scale(D);
    const B = w.at.scale(a[0]).sub(w.end.scale(b[0])).scale(D);
    const p = A.re - B.im;
    const q = A.im + B.re;
    return @as(f64, @floatFromInt(2 * l + 1)) * 4 * PI * h / std.math.pow(f64, kind.b / (400 * PI), 1.5) * w.sum / (K * K * (p * p + q * q));
}

// ── tiles ──

pub const TQ = 551;
pub const TDQ = 0.2;
const RMAX = 0.7;

fn cexp(a: C) C {
    return a.exp();
}
fn cln(a: C) C {
    return .{ .re = 0.5 * @log(a.norm()), .im = std.math.atan2(a.im, a.re) };
}
fn catan(z: C) C {
    // ln((1 + iz) / (1 − iz)) / 2i
    const w = cln((C{ .re = 1 - z.im, .im = z.re }).div(.{ .re = 1 + z.im, .im = -z.re }));
    return .{ .re = w.im / 2, .im = -w.re / 2 };
}
fn csin(z: C) C {
    return .{ .re = @sin(z.re) * std.math.cosh(z.im), .im = @cos(z.re) * std.math.sinh(z.im) };
}
fn ccos(z: C) C {
    return .{ .re = @cos(z.re) * std.math.cosh(z.im), .im = -@sin(z.re) * std.math.sinh(z.im) };
}

/// The atoms of a crystal as the tiles take them, one curve of coupling and one of light per kind
/// every 0.2 per nm. An atom scatters the wave as often as it wants to (phase shifts), but not into
/// the beams near the sphere, which the tiles follow themselves: `window` separates the two.
pub const Tiled = struct {
    arena: std.heap.ArenaAllocator,
    /// per kind, TQ points each
    coupling: [][]C,
    light: [][]f64,
    /// the window's width in the detuning
    window: []f64,

    pub fn deinit(self: *Tiled) void {
        self.arena.deinit();
    }

    /// `v2`, `t2`: per kind the sum over the cell's atoms of the squared weights in the coupling
    /// (occupancy over the cell's volume) and in the light. `area` fixes the mean number of near
    /// beams, `d` (nm) the window's floor, `cut` (1/nm) the last beam.
    pub fn init(gpa: std.mem.Allocator, kinds: []const Kind, th: []const Thermal, v2: []const f64, t2: []const f64, md: Medium, L: f64, d: f64, area: f64, cut: f64) !Tiled {
        var self: Tiled = .{ .arena = .init(gpa), .coupling = &.{}, .light = &.{}, .window = &.{} };
        errdefer self.arena.deinit();
        const a = self.arena.allocator();
        var work = std.heap.ArenaAllocator.init(gpa);
        defer work.deinit();
        const w = work.allocator();
        const K = 2 * PI * md.k;
        const n: usize = @intFromFloat(@ceil(RMAX * K / 0.2));
        const h = RMAX / @as(f64, @floatFromInt(n));
        const nl: usize = @intFromFloat(K * RMAX * 0.8);
        const j = n - 1 - @as(usize, @intFromFloat(0.7 / K / h));
        const nk = kinds.len;
        // Legendre polynomials P_l(1 − q² / 2k²)
        const leg = try w.alloc([TQ]f64, nl);
        for (0..TQ) |i| {
            const q = @as(f64, @floatFromInt(i)) * TDQ / md.k;
            const x = 1 - q * q / 2;
            var p: f64 = 1;
            var r = x;
            for (leg, 0..) |*row, li| {
                const l: f64 = @floatFromInt(li);
                row[i] = p;
                const c = ((2 * l + 3) * x * r - (l + 1) * p) / (l + 2);
                p = r;
                r = c;
            }
        }
        // free waves at the last radius and at radius j
        const wave = try w.alloc([4]f64, nl);
        for (0..2) |m| {
            const x = K * @as(f64, @floatFromInt(if (m == 1) j + 1 else n)) * h;
            const s = @sin(x);
            const c = @cos(x);
            wave[0][2 * m] = s;
            wave[0][2 * m + 1] = -c;
            wave[1][2 * m] = s / x - c;
            wave[1][2 * m + 1] = -c / x - s;
            for (2..nl) |l| for (0..2) |y| {
                wave[l][2 * m + y] = @as(f64, @floatFromInt(2 * l - 1)) / x * wave[l - 1][2 * m + y] - wave[l - 2][2 * m + y];
            };
        }
        const c0 = PI / (K * K) * L;
        const v = try w.alloc(C, n);
        // the phase of a free wave is the error of the steps, and is taken off the others
        const off = try w.alloc(C, nl);
        const phase = try w.alloc([]C, nk);
        const glow_ = try w.alloc([]f64, nk);
        // born minus the first order in the potential, and the sums over angular momentum
        const bare = try w.alloc([TQ]C, nk);
        const sum = try w.alloc([TQ]C, nk);
        const lit = try w.alloc([TQ]f64, nk);
        for (0..nk + 1) |s0| {
            const atom = s0 > 0;
            const s = if (atom) s0 - 1 else 0;
            const kind = kinds[s];
            if (atom) try potential(gpa, kind, md, &th[s], h, v);
            const dl = if (atom) try w.alloc(C, nl) else off;
            const rr = try w.alloc(f64, nl);
            var li = nl;
            while (li > 0) {
                li -= 1;
                const u = radial(K, if (atom) v else null, 1, n, h, li, j, kind.b / (800 * PI * PI));
                const g = u.end.div(u.at);
                const f = wave[li];
                var x = catan(g.scale(f[2]).sub(.{ .re = f[0], .im = 0 }).div(g.scale(f[3]).sub(.{ .re = f[1], .im = 0 })));
                if (atom) {
                    const amp = u.end.div(ccos(x).scale(f[0]).sub(csin(x).scale(f[1])));
                    rr[li] = @as(f64, @floatFromInt(2 * li + 1)) * 4 * PI * h / std.math.pow(f64, kind.b / (400 * PI), 1.5) * u.sum / (K * K * amp.norm());
                    x = x.sub(off[li]);
                }
                if (li + 1 < nl) x.re += PI * @round((dl[li + 1].re - x.re) / PI);
                dl[li] = x;
            }
            if (!atom) continue;
            phase[s] = dl;
            glow_[s] = rr;
            for (0..TQ) |i| {
                const q = @as(f64, @floatFromInt(i)) * TDQ;
                const f = factor(q, kind, md.kv, &th[s]);
                var x = zero;
                if (i > 0) {
                    var y0: f64 = 0;
                    var y = @sin(2 * PI * q * h);
                    const c = 2 * @cos(2 * PI * q * h);
                    for (v, 1..) |p, r| {
                        const m = @as(f64, @floatFromInt(r)) * y;
                        x.re += m * p.re;
                        x.im += m * p.im;
                        const t = c * y - y0;
                        y0 = y;
                        y = t;
                    }
                    x = x.scale(1 / (2 * PI * q));
                } else {
                    for (v, 1..) |p, r| x = x.add(p.scale(@as(f64, @floatFromInt(r * r)) * h));
                }
                x = x.scale(4 * PI * h * h * L);
                const F = f.scale(L * md.pre);
                bare[s][i] = .{ .re = -F.im + x.im, .im = F.re - x.re };
                var o = zero;
                var y: f64 = 0;
                for (leg, dl, rr, 0..) |*row, p, r, l| {
                    const m = c0 * @as(f64, @floatFromInt(2 * l + 1)) * 2 * row[i];
                    o.re -= m * p.im;
                    o.im += m * p.re;
                    y += r * row[i];
                }
                sum[s][i] = o;
                lit[s][i] = y;
            }
        }
        // the window, wide where coupling and light are strong
        var vt: [TQ]f64 = undefined;
        for (&vt, 0..) |*o, i| {
            var x: f64 = 0;
            var y: f64 = 0;
            for (0..nk) |s| {
                x += v2[s] * bare[s][i].add(sum[s][i]).norm();
                y += t2[s] * lit[s][i] * lit[s][i];
            }
            o.* = @sqrt(x * y);
        }
        var lo: f64 = @log(1e-3);
        var hi: f64 = @log(1e12);
        var c1: f64 = 0;
        for (0..60) |_| {
            c1 = @exp((lo + hi) / 2);
            var x: f64 = 0;
            for (vt, 0..) |y, i| {
                const q = @as(f64, @floatFromInt(i)) * TDQ;
                if (q >= cut) break;
                x += q * TDQ / L / (d / L + 1 / (c1 * y + 1e-9));
            }
            if (x < area) lo = @log(c1) else hi = @log(c1);
        }
        self.window = try a.alloc(f64, TQ);
        var eta: [TQ]f64 = undefined;
        for (self.window, &eta, vt, 0..) |*o, *e, y, i| {
            o.* = 1 / (d / L + 1 / (c1 * y + 1e-9));
            const x = 1 / (@sqrt(2.0) * o.*);
            const q = @as(f64, @floatFromInt(i)) * TDQ;
            e.* = erfcx(x) * std.math.clamp((cut - q) / TDQ + 0.5, 0, 1);
        }
        self.coupling = try a.alloc([]C, nk);
        self.light = try a.alloc([]f64, nk);
        const part = try w.alloc(C, nl);
        const shine_ = try w.alloc(f64, nl);
        for (0..nk) |s| {
            for (part, phase[s], 0..) |*p, x, l| p.* = (C{ .re = -2 * x.im, .im = 2 * x.re }).exp().sub(.{ .re = 1, .im = 0 }).scale(c0 * @as(f64, @floatFromInt(2 * l + 1)));
            var out: [TQ]C = undefined;
            sumUp(leg, part, &out);
            for (&out, bare[s], eta, 0..) |*o, b, e, i| o.* = o.add(b).scale(e * @as(f64, @floatFromInt(i)) * TDQ);
            for (part, shine_, phase[s], glow_[s], leg) |*p, *y, x, r, *row| {
                var b = zero;
                for (out, row) |o, m| {
                    b.re += o.re * m;
                    b.im += o.im * m;
                }
                const f = TDQ / (4 * md.k * md.k * c0);
                const g: C = .{ .re = 1 + b.re * f, .im = b.im * f };
                p.* = p.div(g);
                y.* = r * @exp(-2 * x.im) / g.norm();
            }
            sumUp(leg, part, &out);
            const cp = try a.alloc(C, TQ);
            const lt = try a.alloc(f64, TQ);
            for (cp, lt, out, bare[s], 0..) |*o, *y, x, b, i| {
                o.* = x.add(b);
                y.* = 0;
                for (leg, shine_) |*row, r| y.* += r * row[i];
            }
            self.coupling[s] = cp;
            self.light[s] = lt;
        }
        return self;
    }

    fn sumUp(leg: []const [TQ]f64, c: []const C, out: *[TQ]C) void {
        @memset(out, zero);
        for (leg, c) |*row, x| for (out, row) |*o, m| {
            o.re += x.re * m;
            o.im += x.im * m;
        };
    }
};

/// exp(x²) erfc(x), x ≥ 0
fn erfcx(x: f64) f64 {
    if (x > 20) return (1 - 1 / (2 * x * x)) / (x * @sqrt(PI));
    if (x < 2) {
        // exp(x²) erf(x) by its series
        var s = x;
        var t = x;
        var n: f64 = 1;
        while (n < 80) : (n += 1) {
            t *= 2 * x * x / (2 * n + 1);
            s += t;
            if (t < 1e-17 * s) break;
        }
        return @exp(x * x) - 2.0 / @sqrt(@as(f64, PI)) * s;
    }
    // continued fraction from the far end
    var f = x;
    var n: f64 = 120;
    while (n > 0) : (n -= 1) f = x + n / 2 / f;
    return 1 / (f * @sqrt(@as(f64, PI)));
}

test "exp(x²) erfc(x)" {
    for ([_][2]f64{ .{ 0, 1 }, .{ 0.5, 0.6156903441929259 }, .{ 1.99, 0.25646783671952994 }, .{ 2.01, 0.25433187656081824 }, .{ 5, 0.11070463773306863 } }) |c| try std.testing.expectApproxEqRel(c[1], erfcx(c[0]), 1e-4);
}
