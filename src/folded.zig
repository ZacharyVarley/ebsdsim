//! Folded waves, the diffraction solver for short escape depths: the wave of one emitter flies
//! up through the lattice planes of one normal, and one flight gives all exit directions that
//! differ by a reciprocal vector of the plane's cell (folded.wgsl).
//!
//! Here: which normals serve which directions, how finely each is computed, and the atoms on
//! every plane. A plan is a set of such choices. From a list of them the finest one is taken
//! whose work, on the scale of a full master pattern, fits a time per direction.
const std = @import("std");
const gpu = @import("gpu/gpu.zig");
const lattice = @import("sim/lattice.zig");
const optic = @import("sim/optic.zig");
const fourier = @import("sim/fourier.zig");
const shaders = @import("shaders");

const Gpu = gpu.Gpu;
const Buf = gpu.Buf;
const Lattice = lattice.Lattice;
const V3 = lattice.V3;
const C = optic.C;
const add = lattice.add;
const sub = lattice.sub;
const scale = lattice.scale;
const dot = lattice.dot;
const cross = lattice.cross;
const len = lattice.len;
const PI = std.math.pi;

pub const Set = struct {
    /// half-angle of the directions a normal serves, below 8 kV and above
    cone: [2]f64,
    /// waves beyond the cone, 1/nm
    margin: f64,
    /// error allowed from putting atoms on the nearest planes
    near: f64,
    /// depth of the flight in escape lengths
    depth: f64,
    /// twists are detail / (L k) pixels of a 1001 map apart
    detail: f64,
    /// thermal points of heavy atoms on a circle, of light ones; one more in the middle
    ring: u32,
    soft: u32,
    mid: bool,
    /// share of the thermal motion that the points carry; the planes are smeared with the rest
    smear: f64 = 0,

    /// The spacing of the planes at which they are faded out: a margin takes them up to about twice as far as the waves.
    pub fn dmin(s: *const Set) f64 {
        return 2 / ((BAND[0] + BAND[1]) * s.margin);
    }
};
const GUARD = 1.2;
const BAND = [2]f64{ 2, 2.5 };
const D_MIN = 0.05;
/// elements up to here count as light
const SINGLE = 17;
const PIECES = 3000;
const CUT = 0.15;
const NS = 181;

pub const names = [_][]const u8{ "quick", "light", "half", "mid", "main", "fine", "finer", "finest", "best" };
pub const plans = [_]Set{
    .{ .cone = .{ 0.35, 0.35 }, .margin = 16, .near = 0.08, .depth = 3.5, .detail = 600, .ring = 3, .soft = 0, .mid = false, .smear = 0.65 },
    .{ .cone = .{ 0.3, 0.35 }, .margin = 18, .near = 0.065, .depth = 3.75, .detail = 500, .ring = 3, .soft = 0, .mid = false, .smear = 0.65 },
    .{ .cone = .{ 0.3, 0.35 }, .margin = 18, .near = 0.05, .depth = 3.75, .detail = 450, .ring = 3, .soft = 0, .mid = false, .smear = 0.65 },
    .{ .cone = .{ 0.3, 0.35 }, .margin = 18, .near = 0.05, .depth = 3.75, .detail = 450, .ring = 5, .soft = 3, .mid = true },
    .{ .cone = .{ 0.27, 0.35 }, .margin = 22, .near = 0.045, .depth = 4, .detail = 375, .ring = 5, .soft = 3, .mid = true },
    .{ .cone = .{ 0.25, 0.35 }, .margin = 24, .near = 0.035, .depth = 4.5, .detail = 300, .ring = 5, .soft = 3, .mid = true },
    .{ .cone = .{ 0.25, 0.35 }, .margin = 26, .near = 0.03, .depth = 5, .detail = 240, .ring = 5, .soft = 3, .mid = true },
    .{ .cone = .{ 0.25, 0.35 }, .margin = 26, .near = 0.025, .depth = 5, .detail = 200, .ring = 6, .soft = 4, .mid = true },
    .{ .cone = .{ 0.25, 0.35 }, .margin = 28, .near = 0.015, .depth = 5.5, .detail = 150, .ring = 7, .soft = 5, .mid = true },
};

/// Time model behind the choice of a plan: ms for everything but the flights, and per point and
/// plane flown (a fast graphics card). Only the ratio to the levels' limits matters: it decides
/// how fine a level is, the same on every machine.
const FIXED = 10.0;
const SPEED = 2.3e-8;

const ConeU = extern struct {
    planes: u32,
    steps: u32,
    t1: u32,
    t2: u32,
    tables: u32 = 0,
    emitters: u32 = 0,
    smeared: u32 = 0,
    sites: u32 = 0,
    k: f32,
    L: f32,
    h: f32,
    q0: f32,
    q1: f32,
    band0: f32,
    band1: f32,
    light: f32,
    b: [4]f32,
    step: [2]f32,
    /// the first run of a dispatch
    from: u32 = 0,
    pad: f32 = 0,
    n: [2]u32 = .{ 0, 0 },
    radix: [2]u32 = .{ 0, 0 },
};
const Emitter = extern struct { x: f32, y: f32, blur: f32, light: f32, turn: f32, step: f32, roll: f32, points: u32 };
const Part = extern struct { x: f32, y: f32, a: f32, b: f32, kind: u32, z: f32, occ: f32, pad: f32 = 0 };
const Face = extern struct { n: [3]f32, d: f32, lim: f32, stage: f32, pad: [2]f32 = .{ 0, 0 } };
const Frame = extern struct {
    e1: [3]f32,
    k: f32,
    e2: [3]f32,
    face: f32,
    R: [4]f32,
    n: [2]u32,
    t: [2]u32,
    own: u32,
    count: u32,
    faces: u32,
    ops: u32,
    sites: u32,
    emitters: u32,
    grid: u32,
    first: u32,
};

/// One normal with its grid.
const Plan = struct {
    n: V3,
    d: f64,
    cone: f64,
    margin: f64,
    stage: usize = 0,
    price: f64 = 1,
    e1: V3,
    e2: V3,
    R: [4]f64,
    step: [2]f64,
    /// atoms in the plane's frame, 0 ≤ z < d
    x: []V3,
    /// rotations that keep the normal
    own: []u32,
    /// one emitter per orbit under them: its atom, how many it stands for, thermal points
    lead: []u32,
    many: []u32,
    points: []u32,
    turn: []f64,
    apart: []f64,
    u: ConeU,
    a: usize,
    b: usize,
    /// points of all emitters
    total: u32,
    /// the work; until the plan is settled at least that
    cost: f64,
    settled: bool,
    see: []bool,

    fn with(p: *Plan, job: *const Job, S: *const Set, planes: u32) void {
        const f: f64 = @floatFromInt(planes);
        p.u.planes = planes;
        p.u.steps = planes * @as(u32, @intFromFloat(@ceil(S.depth * job.L / p.d)));
        p.u.h = @floatCast(p.d / f);
        p.u.step = .{ @floatCast(p.step[0] / f), @floatCast(p.step[1] / f) };
        p.cost = @as(f64, @floatFromInt(p.grid())) * @as(f64, @floatFromInt(p.u.t1)) * @as(f64, @floatFromInt(p.u.t2)) * @as(f64, @floatFromInt(p.u.steps * p.total)) * fourier.price(p.grid());
    }
    /// Find how many planes it takes (slow: every emitter against every atom), and what it costs then.
    fn settle(p: *Plan, job: *const Job, S: *const Set, O: *const Offset) void {
        if (p.settled) return;
        p.with(job, S, spacing(job.lat, S, O, p));
        p.settled = true;
    }
    fn grid(p: *const Plan) u32 {
        return fourier.sizes[p.a] * fourier.sizes[p.b];
    }
    /// work of one flight
    fn length(p: *const Plan) u64 {
        return @as(u64, p.grid()) * p.u.steps * p.points[0];
    }
};

/// Squared error of the light one atom scatters once when its centre sits d spacings from the
/// nearest plane: weights on three planes against the true atom, over directions in the cone and
/// out to the margin.
const Offset = struct {
    const NH = 24;
    const ND = 9;
    const LOW = 0.03;
    const RATIO = 1.0775;
    e: [][NH][ND]f64,
    all: []f64,

    fn init(gpa: std.mem.Allocator, atoms: []const optic.Folded, k: f64, pmax: f64, margin: f64) !Offset {
        const s: Offset = .{ .e = try gpa.alloc([NH][ND]f64, atoms.len), .all = try gpa.alloc(f64, atoms.len) };
        const read = struct {
            fn f(v: []const C, q: f64) C {
                const x = @min(q * 4, 359.0);
                const i: usize = @intFromFloat(x);
                const t = x - @as(f64, @floatFromInt(i));
                return v[i].scale(1 - t).add(v[i + 1].scale(t));
            }
        }.f;
        for (atoms, s.e, s.all) |*A, *e, *all| {
            e.* = @splat(@splat(0));
            all.* = 0;
            for (0..13 * 8) |a| {
                const q = 1.5 + 3 * @as(f64, @floatFromInt(a / 8));
                const in = @as(f64, if (a / 4 % 2 == 1) 0.8 else 0.35) * pmax;
                const out = in * in + q * q + 2 * in * q * @cos((@as(f64, @floatFromInt(a % 4)) + 0.5) * PI / 4);
                if (out > (pmax + margin) * (pmax + margin)) continue;
                const f = (in * in - out) / (2 * k);
                const V = read(&A.f, q);
                const m = read(&A.m, q);
                const T = read(&A.f, @sqrt(q * q + f * f));
                all.* += q * T.norm();
                var w: f64 = LOW;
                for (0..NH) |i| {
                    if (i > 0) w *= RATIO;
                    const t = 2 * PI * f * w;
                    const c = @cos(t) - 1;
                    const D = @sin(t);
                    const st = t / (2 * (ND - 1));
                    const cs = @cos(st);
                    const sn = @sin(st);
                    var x: f64 = 1;
                    var y: f64 = 0;
                    for (0..ND) |d| {
                        const o = @as(f64, @floatFromInt(d)) / (2 * (ND - 1));
                        const g = V.add(V.scale(o * o).add(m.scale(1 / (w * w))).scale(c)).add(.{ .re = -o * D * V.im, .im = o * D * V.re }).sub(T.mul(.{ .re = x, .im = y }));
                        e[i][d] += q * g.norm();
                        const z = x * cs - y * sn;
                        y = x * sn + y * cs;
                        x = z;
                    }
                }
            }
        }
        return s;
    }
    fn at(s: *const Offset, kind: usize, h: f64, d: f64) f64 {
        const a = @min(@max(@log(h / LOW) / @log(RATIO), 0), NH - 1.001);
        const b = @min(d * 2 * (ND - 1), ND - 1.001);
        const i: usize = @intFromFloat(a);
        const j: usize = @intFromFloat(b);
        const u = a - @as(f64, @floatFromInt(i));
        const v = b - @as(f64, @floatFromInt(j));
        const x = &s.e[kind][i];
        const y = &s.e[kind][i + 1];
        return (1 - u) * ((1 - v) * x[j] + v * x[j + 1]) + u * ((1 - v) * y[j] + v * y[j + 1]);
    }
};

/// The fewest planes a layer may have.
fn fewest(d: f64) u32 {
    return @max(1, @as(u32, @intFromFloat(@ceil(d / 0.165))));
}
/// Planes per layer: the fewest whose predicted error stays below the plan's.
fn spacing(lat: *const Lattice, S: *const Set, O: *const Offset, p: *const Plan) u32 {
    var all: f64 = 0;
    for (lat.atoms) |x| all += x.occ * x.occ * O.all[x.kind];
    var low: f64 = 1e9;
    var best: u32 = 1;
    var n: u32 = fewest(p.d);
    const end: u32 = @intFromFloat(@ceil(p.d / 0.04));
    while (n <= end) : (n += 1) {
        const h = p.d / @as(f64, @floatFromInt(n));
        var sum: f64 = 0;
        var w: f64 = 0;
        for (p.lead, p.many) |i, m| {
            const l = lat.atoms[i].light * @as(f64, @floatFromInt(m));
            w += l;
            for (lat.atoms, p.x) |x, y| {
                const z = (y[2] - p.x[i][2]) / h;
                sum += l * x.occ * x.occ * O.at(x.kind, h, @abs(z - @round(z)));
            }
        }
        const err = @sqrt(sum / (w * all));
        if (err < S.near) return n;
        if (err < low) {
            low = err;
            best = n;
        }
    }
    return best;
}

pub const Job = struct {
    lat: *const Lattice,
    /// the atoms' curves, one per kind
    atoms: []const optic.Folded,
    med: optic.Medium,
    /// escape length, nm
    L: f64,
    /// the smallest spacing of the planes that count, nm (0: as the plan has it)
    dmin: f64 = 0,
};

/// What a normal has whatever the cone: the plane's cell, the atoms in its frame, and one emitter per orbit.
const Base = struct {
    n: V3,
    d: f64,
    e1: V3,
    e2: V3,
    /// lengths of the plane's two vectors, and their rows
    long: f64,
    short: f64,
    R: [4]f64,
    step: [2]f64,
    x: []V3,
    own: []u32,
    lead: []u32,
    many: []u32,
    /// rotations about the emitter, and the direction of a mirror through it
    spin: []u32,
    mirror: []?f64,
};
const NONE = std.math.maxInt(u32);

/// Where each rotation (with its shift) takes each atom: the number of the atom there.
fn images(a: std.mem.Allocator, lat: *const Lattice) ![]u32 {
    const n = lat.atoms.len;
    const to = try a.alloc(u32, lat.rot.len * n);
    @memset(to, NONE);
    // (the atoms of a site are in a row)
    var from: usize = 0;
    while (from < n) {
        var end = from + 1;
        while (end < n and lat.atoms[end].site == lat.atoms[from].site) end += 1;
        for (lat.rot, lat.shift, 0..) |m, w, g| for (lat.atoms[from..end], from..) |s, i| {
            const x = add(lattice.turn(m, s.x), w);
            for (lat.atoms[from..end], from..) |o, j| {
                const y = sub(x, o.x);
                const same = for (lat.B) |v| {
                    const f = dot(y, v);
                    if (@abs(f - @round(f)) >= 2e-3) break false;
                } else true;
                if (same) {
                    to[g * n + i] = @intCast(j);
                    break;
                }
            }
        };
        from = end;
    }
    return to;
}

fn base(a: std.mem.Allocator, lat: *const Lattice, to: []const u32, n: V3, d: f64) !?Base {
    var flat: std.ArrayList(V3) = .empty;
    var up: ?V3 = null;
    for (0..2197) |c| {
        const i = @as(f64, @floatFromInt(c / 169)) - 6;
        const j = @as(f64, @floatFromInt(c / 13 % 13)) - 6;
        const l = @as(f64, @floatFromInt(c % 13)) - 6;
        const x = add(scale(i, lat.P[0]), add(scale(j, lat.P[1]), scale(l, lat.P[2])));
        const z = dot(x, n);
        if (@abs(z) < 1e-6 * d) {
            if (len(x) > 1e-9) try flat.append(a, x);
        } else if (@abs(z - d) < 1e-6 * d) {
            if (up == null or dot(x, x) < dot(up.?, up.?) - 1e-9) up = x;
        }
    }
    const step = up orelse return null;
    if (flat.items.len < 2) return null;
    std.mem.sort(V3, flat.items, {}, struct {
        fn lt(_: void, x: V3, y: V3) bool {
            return dot(x, x) < dot(y, y) - 1e-9;
        }
    }.lt);
    const area = lat.volume / d;
    const b = flat.items[0];
    const long = for (flat.items[1..]) |x| {
        if (@abs(@abs(dot(cross(b, x), n)) - area) < 1e-6 * area) break x;
    } else return null;
    var p: Base = undefined;
    p.n = n;
    p.d = d;
    p.e1 = scale(1 / len(b), b);
    p.e2 = cross(n, p.e1);
    p.long = len(long);
    p.short = len(b);
    p.R = .{ dot(long, p.e1), dot(long, p.e2), dot(b, p.e1), dot(b, p.e2) };
    p.step = .{ dot(step, p.e1), dot(step, p.e2) };
    p.x = try a.alloc(V3, lat.atoms.len);
    for (lat.atoms, p.x) |s, *x| {
        const y = sub(s.x, scale(@floor(dot(s.x, n) / d + 1e-6), step));
        x.* = .{ dot(y, p.e1), dot(y, p.e2), @max(0, dot(y, n)) };
    }
    var own: std.ArrayList(u32) = .empty;
    for (lat.rot, 0..) |m, g| if (len(sub(lattice.turn(m, n), n)) < 1e-6) try own.append(a, @intCast(g));
    p.own = own.items;
    const done = try a.alloc(bool, lat.atoms.len);
    @memset(done, false);
    var lead: std.ArrayList(u32) = .empty;
    var many: std.ArrayList(u32) = .empty;
    var spins: std.ArrayList(u32) = .empty;
    var mirrors: std.ArrayList(?f64) = .empty;
    for (0..lat.atoms.len) |i| {
        if (done[i]) continue;
        var m: u32 = 0;
        var spin: u32 = 0;
        var mirror: ?f64 = null;
        for (p.own) |g| {
            const j = to[g * lat.atoms.len + i];
            if (j == NONE or (done[j] and j != i)) continue;
            if (!done[j]) m += 1;
            done[j] = true;
            if (j == i) {
                const u = lattice.turn(lat.rot[g], p.e1);
                const v = lattice.turn(lat.rot[g], p.e2);
                const c = dot(u, p.e1);
                const e = dot(u, p.e2);
                if (c * dot(v, p.e2) - e * dot(v, p.e1) > 0) spin += 1 else mirror = std.math.atan2(e, c) / (2 * PI);
            }
        }
        done[i] = true;
        try lead.append(a, @intCast(i));
        try many.append(a, @max(1, m));
        try spins.append(a, spin);
        try mirrors.append(a, mirror);
    }
    p.lead = lead.items;
    p.many = many.items;
    p.spin = spins.items;
    p.mirror = mirrors.items;
    return p;
}

/// One normal's grid, twists and emitters for a cone; null when it needs more points than the largest transform
/// has. How many planes it takes is left open (`settle`): the cost is with the fewest there can be.
fn view(a: std.mem.Allocator, job: *const Job, S: *const Set, s: *const Base, cone: f64, margin: f64) !?Plan {
    const lat = job.lat;
    const k = job.med.k;
    var p: Plan = undefined;
    p.n = s.n;
    p.d = s.d;
    p.cone = cone;
    p.margin = margin;
    p.stage = 0;
    p.price = 1;
    p.e1 = s.e1;
    p.e2 = s.e2;
    p.R = s.R;
    p.step = s.step;
    p.x = s.x;
    p.own = s.own;
    p.lead = s.lead;
    p.many = s.many;
    const D = p.R[0] * p.R[3] - p.R[1] * p.R[2];
    const pmax = k * @sin(cone);
    const q0 = @min(pmax + margin, 0.97 * k);
    const q1 = @min(pmax + GUARD * margin, 0.99 * k);
    p.a = fourier.fitting(2 * q1 * s.long) orelse return null;
    p.b = fourier.fitting(2 * q1 * s.short) orelse return null;
    const rb = [4]f64{ p.R[3] / D, -p.R[2] / D, -p.R[1] / D, p.R[0] / D };
    const every = std.math.clamp(S.detail / (job.L * k), 0.7, 3);
    const px = k * @sqrt(2 * PI) / 1000 * every;
    const t1 = @max(1, @ceil(std.math.hypot(rb[0], rb[1]) / px));
    const t2 = @max(1, @ceil(std.math.hypot(rb[2], rb[3]) / px));
    p.points = try a.alloc(u32, p.lead.len);
    p.turn = try a.alloc(f64, p.lead.len);
    p.apart = try a.alloc(f64, p.lead.len);
    var total: u32 = 0;
    for (p.lead, s.spin, s.mirror, p.points, p.turn, p.apart) |i, spin, mirror, *points, *turn, *apart| {
        // rotations about the emitter and mirrors through it make several displaced emitters of one
        const heavy = lat.kinds[lat.atoms[i].kind].z > SINGLE;
        const s1 = @max(1, spin);
        const copies: u32 = s1 * @as(u32, if (mirror != null) 2 else 1);
        const few = ((if (heavy) S.ring else S.soft) + copies - 1) / copies;
        const f = @as(f64, @floatFromInt(s1 * few));
        points.* = few + @intFromBool(heavy and S.mid);
        apart.* = if (few > 0) 2 / f else 0;
        turn.* = if (mirror != null and few > 0) mirror.? + 0.5 / f else 0;
        total += @max(points.*, 1);
    }
    p.total = total;
    p.settled = false;
    p.u = .{
        .planes = undefined,
        .steps = undefined,
        .t1 = @intFromFloat(t1),
        .t2 = @intFromFloat(t2),
        .k = @floatCast(k),
        .L = @floatCast(job.L),
        .h = undefined,
        .q0 = @floatCast(q0),
        .q1 = @floatCast(q1),
        .band0 = @floatCast(BAND[0] * margin),
        .band1 = @floatCast(BAND[1] * margin),
        .light = @floatCast((1 + cone * cone / 4) / (lat.volume / s.d)),
        .b = .{ @floatCast(rb[0]), @floatCast(rb[1]), @floatCast(rb[2]), @floatCast(rb[3]) },
        .step = undefined,
    };
    p.with(job, S, fewest(p.d));
    return p;
}

const Cand = struct { n: V3, d: f64 };
pub const Chosen = struct {
    set: Set,
    index: usize,
    plans: []Plan,
    need: f64,

    /// that fly at once from a normal, on average
    pub fn waves(c: *const Chosen) u32 {
        var x: f64 = 0;
        for (c.plans) |*p| x += PI * p.u.q1 * p.u.q1 / @abs(p.u.b[0] * p.u.b[3] - p.u.b[1] * p.u.b[2]);
        return @intFromFloat(x / @as(f64, @floatFromInt(c.plans.len)));
    }
    /// of all its flights
    pub fn work(c: *const Chosen) f64 {
        var x: f64 = 0;
        for (c.plans) |*p| x += p.cost;
        return x;
    }
};

/// The finest of the plans from `least` on whose work fits `budget` (µs per direction of a full
/// 1001 × 1001 master pattern), at least that one; null when it needs more than `refuse` (0: any),
/// or when no plan's grids fit. `a` keeps the result.
pub fn choose(a: std.mem.Allocator, job: *const Job, least: usize, budget: f64, refuse: f64) !?Chosen {
    const lat = job.lat;
    // directions of one sector of the sphere, and the candidates for normals by plane spacing
    const s0: V3 = .{ 0.31, 0.52, 0.79 };
    var wall: std.ArrayList(V3) = .empty;
    for (lat.rot) |m| {
        const x = sub(s0, .{ s0[0] * m[0] + s0[1] * m[1] + s0[2] * m[2], s0[0] * m[3] + s0[1] * m[4] + s0[2] * m[5], s0[0] * m[6] + s0[1] * m[7] + s0[2] * m[8] });
        if (len(x) > 1e-6) try wall.append(a, x);
    }
    var pts: std.ArrayList(V3) = .empty;
    for (0..PIECES) |i| {
        const z = 1 - (2 * @as(f64, @floatFromInt(i)) + 1) / PIECES;
        const r = @sqrt(1 - z * z);
        const f = PI * (1 + @sqrt(5.0)) * (@as(f64, @floatFromInt(i)) + 0.5);
        const u: V3 = .{ r * @cos(f), r * @sin(f), z };
        var in = true;
        for (wall.items) |w| in = in and dot(u, w) > -0.05;
        if (in) try pts.append(a, u);
    }
    var cand: std.ArrayList(Cand) = .empty;
    for (0..2197) |c| {
        const h = [3]i32{ @as(i32, @intCast(c / 169)) - 6, @as(i32, @intCast(c / 13 % 13)) - 6, @as(i32, @intCast(c % 13)) - 6 };
        if (std.math.gcd(std.math.gcd(@abs(h[0]), @abs(h[1])), @abs(h[2])) != 1) continue;
        const g = add(scale(@floatFromInt(h[0]), lat.B[0]), add(scale(@floatFromInt(h[1]), lat.B[1]), scale(@floatFromInt(h[2]), lat.B[2])));
        const d = 1 / len(g);
        if (d > D_MIN) try cand.append(a, .{ .n = scale(d, g), .d = d });
    }
    std.mem.sort(Cand, cand.items, {}, struct {
        fn lt(_: void, x: Cand, y: Cand) bool {
            return x.d > y.d + 1e-9;
        }
    }.lt);
    const distinct = 2.0 * 1001 * 1001 / @as(f64, @floatFromInt(lat.rot.len));
    // cone, margin and price of the compromises where a grid does not fit
    const STAGE = [_][3]f64{ .{ 1, 1, 1 }, .{ 1, 0.9, 1.3 }, .{ 1.15, 1, 1.5 }, .{ 1, 0.8, 2 }, .{ 1.3, 1, 2.5 }, .{ 1, 0.7, 4 }, .{ 1.5, 1, 5 }, .{ 1, 0.6, 8 }, .{ 1.75, 0.8, 12 } };
    var best: ?Chosen = null;
    const left = try a.alloc(bool, pts.items.len);
    const to = try images(a, lat);
    const bases = try a.alloc(?Base, cand.items.len);
    const known = try a.alloc(bool, cand.items.len);
    @memset(known, false);
    const least_of = try a.alloc(f64, pts.items.len);
    for (plans[least..], least..) |as_is, index| {
        var S = as_is;
        if (job.dmin > 0) S.margin = 2 / ((BAND[0] + BAND[1]) * job.dmin);
        var cone = S.cone[if (job.med.kv > 8) 1 else 0];
        const O: Offset = try .init(a, job.atoms, job.med.k, job.med.k * @sin(cone), S.margin);
        var used: std.ArrayList(Plan) = .empty;
        const fits = search: while (true) {
            for (0..2) |more| {
                var dm: f64 = 1e9;
                for (pts.items) |u| for (cand.items) |q| if (dot(u, q.n) > @cos(cone)) {
                    dm = @min(dm, q.d);
                    break;
                };
                for ([2]f64{ 0.9, 0.6 }) |thin| {
                    if (more == 1 and thin > 0.7) continue;
                    var all: std.ArrayList(Plan) = .empty;
                    var seen: std.ArrayList(V3) = .empty;
                    for (cand.items, 0..) |q, qi| {
                        if (q.d < thin * dm) break;
                        var old = false;
                        for (seen.items) |x| old = old or len(sub(x, q.n)) < 1e-6;
                        if (old) continue;
                        const from = seen.items.len;
                        for (lat.rot) |m| {
                            const x = lattice.turn(m, q.n);
                            var have = false;
                            for (seen.items[from..]) |y| have = have or len(sub(x, y)) < 1e-6;
                            if (!have) try seen.append(a, x);
                        }
                        if (!known[qi]) bases[qi] = try base(a, lat, to, q.n, q.d);
                        known[qi] = true;
                        const here = if (bases[qi]) |*x| x else continue;
                        for (STAGE[0..if (more == 1) STAGE.len else 1], 0..) |st, stage| {
                            var p = try view(a, job, &S, here, st[0] * cone, st[1] * S.margin) orelse continue;
                            p.stage = stage;
                            p.price = st[2];
                            p.see = try a.alloc(bool, pts.items.len);
                            const lim = @cos(st[0] * cone);
                            for (pts.items, p.see) |u, *in| {
                                in.* = false;
                                for (seen.items[from..]) |x| in.* = in.* or dot(u, x) > lim;
                            }
                            try all.append(a, p);
                        }
                    }
                    // these together see every direction, or others are needed
                    @memset(least_of, std.math.inf(f64));
                    for (all.items) |*p| {
                        var n: usize = 0;
                        for (p.see) |x| n += @intFromBool(x);
                        for (p.see, least_of) |x, *w| if (x) {
                            w.* = @min(w.*, p.cost / @as(f64, @floatFromInt(n)));
                        };
                    }
                    var bound: f64 = 0;
                    for (least_of) |w| bound += w;
                    if (std.math.isInf(bound)) continue;
                    // (every choice of them costs at least that: too much, and the slow part can be left out)
                    const need = (FIXED + SPEED * bound * (1 - 1e-9)) * 1e3 / distinct;
                    if (best != null and need > budget) return best;
                    if (best == null and refuse > 0 and need > refuse) return null;
                    // greedily, by directions gained per work
                    used.clearRetainingCapacity();
                    @memset(left, true);
                    var open = pts.items.len;
                    while (open > 0) {
                        var top: f64 = 0;
                        var pick: ?usize = null;
                        for (all.items, 0..) |*p, i| {
                            var g: usize = 0;
                            for (left, p.see) |l, s| g += @intFromBool(l and s);
                            // (one that is not better at its least cost does not have to be settled)
                            if (!(@as(f64, @floatFromInt(g)) / (p.cost * p.price) > top)) continue;
                            p.settle(job, &S, &O);
                            const gain = @as(f64, @floatFromInt(g)) / (p.cost * p.price);
                            if (gain > top) {
                                top = gain;
                                pick = i;
                            }
                        }
                        const i = pick orelse break;
                        try used.append(a, all.items[i]);
                        for (left, all.items[i].see) |*l, s| if (l.* and s) {
                            l.* = false;
                            open -= 1;
                        };
                    }
                    if (open == 0) break :search true;
                }
            }
            cone *= 0.9;
            if (cone < 0.1) break :search false;
        };
        if (!fits) break;
        var work: f64 = 0;
        for (used.items) |p| work += p.cost;
        const need = (FIXED + SPEED * work) * 1e3 / distinct;
        if (best != null and need > budget) break;
        if (best == null and refuse > 0 and need > refuse) return null;
        best = .{ .set = S, .index = index, .plans = used.items, .need = need };
    }
    return best;
}

/// The grids a crystal's plans fly on, over all energy bins. Each takes a kernel, and that is seconds of a processor core to
/// compile, while the flights of all normals together often take a tenth of a second.
pub const Grids = struct {
    list: [32]Grid = undefined,
    n: usize = 0,

    const Grid = [2]u8;
    /// What a new grid must save in a bin, in work (`Plan.cost`). Compiled among others it takes half a second, and
    /// about eight bins use it, on a graphics card half as fast as an RTX 5070, and other crystals and runs after
    /// this one. (Over 68 random crystals: 14 kernels a crystal instead of 25, for 0.15 s more of flights in eleven bins.)
    const WORTH = 500.0 / (SPEED * 8 * 2 * 3);

    /// the work of a plan, on another grid; none if that is too small
    fn work(p: *const Plan, g: Grid) f64 {
        if (g[0] < p.a or g[1] < p.b) return std.math.inf(f64);
        const n = fourier.sizes[g[0]] * fourier.sizes[g[1]];
        return p.cost * @as(f64, @floatFromInt(n)) * fourier.price(n) / (@as(f64, @floatFromInt(p.grid())) * fourier.price(p.grid()));
    }
    fn best(self: *const Grids, p: *const Plan) ?Grid {
        var least = std.math.inf(f64);
        var g: ?Grid = null;
        for (self.list[0..self.n]) |x| if (work(p, x) < least) {
            least = work(p, x);
            g = x;
        };
        return g;
    }
    fn add(self: *Grids, g: Grid) bool {
        if (self.n == self.list.len) return false;
        self.list[self.n] = g;
        self.n += 1;
        return true;
    }

    /// Give the plans of a bin the grids they fly on.
    pub fn settle(self: *Grids, job: *const Job, ch: *const Chosen) void {
        // one for all that none is large enough for
        var all: Grid = .{ 0, 0 };
        var none = false;
        for (ch.plans) |*p| if (self.best(p) == null) {
            none = true;
            all = .{ @max(all[0], @as(u8, @intCast(p.a))), @max(all[1], @as(u8, @intCast(p.b))) };
        };
        // (never with a list this long: then each keeps its own)
        if (none and !self.add(all)) return;
        // and more, as long as one is worth it
        while (true) {
            var most: f64 = WORTH;
            var next: ?Grid = null;
            for (ch.plans) |*x| for (ch.plans) |*y| {
                const g: Grid = .{ @intCast(x.a), @intCast(y.b) };
                var gain: f64 = 0;
                for (ch.plans) |*p| gain += @max(0, work(p, self.best(p).?) - work(p, g));
                if (gain > most) {
                    most = gain;
                    next = g;
                }
            };
            if (!self.add(next orelse break)) break;
        }
        for (ch.plans) |*p| {
            const g = self.best(p).?;
            p.a = g[0];
            p.b = g[1];
            p.with(job, &ch.set, p.u.planes);
        }
    }
};

/// The atoms on the planes above each emitter, and the emitters themselves.
fn populate(a: std.mem.Allocator, job: *const Job, S: *const Set, p: *const Plan, em: *std.ArrayList(Emitter), site: *std.ArrayList(u32), part: *std.ArrayList(Part), first: *std.ArrayList(u32)) !void {
    const lat = job.lat;
    const n: i32 = @intCast(p.u.planes);
    const fn_: f64 = @floatFromInt(n);
    const h = p.d / fn_;
    const on = try a.alloc(std.ArrayList(Part), p.u.planes);
    @memset(on, .empty);
    var middle: std.ArrayList(Emitter) = .empty;
    try first.append(a, 0);
    for (p.lead, 0..) |i, e| {
        const s = lat.atoms[i];
        const A = &job.atoms[s.kind];
        const heavy = lat.kinds[s.kind].z > SINGLE;
        const mid = S.mid and heavy;
        const near = if (S.smear > 0) @sqrt(S.smear) else 1;
        const light = s.light * @as(f64, @floatFromInt(p.many[e])) * A.bright;
        const share = if (mid) A.mid else 0;
        const ring = @max(1, p.points[e] - @intFromBool(mid));
        const radius = if (mid) A.r else if (p.points[e] > 0) @as(f64, if (S.smear > 0) @sqrt(2.0) else 1.3258) * A.blur else 0;
        const x: f32 = @floatCast(p.x[i][0]);
        const y: f32 = @floatCast(p.x[i][1]);
        try em.append(a, .{ .x = x, .y = y, .blur = @floatCast(near * radius), .light = @floatCast(light * (1 - share) / @as(f64, @floatFromInt(ring))), .turn = @floatCast(p.turn[e]), .step = @floatCast(p.apart[e]), .roll = if (heavy) 0 else 1, .points = ring });
        if (S.mid) try middle.append(a, .{ .x = x, .y = y, .blur = 0, .light = @floatCast(light * share), .turn = 0, .step = 0, .roll = 0, .points = @intFromBool(mid) });
        try site.append(a, s.into);
        for ([2]bool{ false, true }) |low| {
            for (on) |*o| o.clearRetainingCapacity();
            for (lat.atoms, p.x, 0..) |t, v, j| for (0..7) |li| {
                const l = @as(f64, @floatFromInt(li)) - 3;
                const z = v[2] - p.x[i][2] + l * p.d;
                var m: i32 = @intFromFloat(@round(z / h));
                const d = z / h - @round(z / h);
                if (low and z < CUT and (z < -CUT or (j == i and li == 3))) continue;
                // atoms near the emitter's height count with the part above it; its own atom is in
                // its brightness
                const cut = low and z < CUT;
                if (cut) m = @max(m, 1);
                if (m <= -3 or m >= n + 3) continue;
                var q: i32 = -1;
                while (q <= 1) : (q += 1) if (m + q >= 0 and m + q < n) {
                    const fq: f64 = @floatFromInt(q);
                    const back = l - @as(f64, @floatFromInt(m + q)) / fn_;
                    try on[@intCast(m + q)].append(a, .{
                        .x = @floatCast(v[0] + back * p.step[0]),
                        .y = @floatCast(v[1] + back * p.step[1]),
                        .a = @floatCast(if (cut) fq else t.occ * (if (q != 0) (d * d + fq * d) / 2 else 1 - d * d)),
                        .b = @floatCast(if (cut) @as(f64, @floatFromInt(m)) else t.occ * @as(f64, if (q != 0) 0.5 else -1) / (h * h)),
                        .kind = t.kind,
                        .z = @floatCast(z / h),
                        .occ = @floatCast(if (cut) t.occ else 0),
                    });
                };
            };
            for (on) |o| {
                try part.appendSlice(a, o.items);
                try first.append(a, @intCast(part.items.len));
            }
        }
    }
    const lead = site.items.len;
    for (middle.items, 0..) |m, i| {
        try em.append(a, m);
        try site.append(a, site.items[i]);
    }
    std.debug.assert(site.items.len == em.items.len and lead == p.lead.len);
}

fn grid2(n: u32) [2]u32 {
    return Gpu.flat(n);
}

/// The light in each of `count` directions (`dir`: unit vectors, vec4) for every site:
/// out[direction · sites + site].
pub fn solve(gpa: std.mem.Allocator, gp: *Gpu, job: *const Job, ch: *const Chosen, dir: Buf, count: u32, out: Buf) !void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const lat = job.lat;
    const S = &ch.set;
    const f32s = struct {
        fn f(x: anytype) f32 {
            return @floatCast(x);
        }
    }.f;
    // what does not change from normal to normal
    const curves = try a.alloc([4]f32, job.atoms.len * 363);
    for (job.atoms, 0..) |*A, i| {
        for (0..optic.NQ) |j| curves[i * 363 + j] = .{ f32s(A.f[j].re), f32s(A.f[j].im), f32s(A.m[j].re), f32s(A.m[j].im) };
        curves[i * 363 + 362] = .{ f32s(A.mean.re), f32s(A.mean.im), 0, 0 };
    }
    // what the points of an emitter miss of its light, as a factor on the planes: exact coherence
    // over the mean of the points, held back where the points give little
    const rest = try a.alloc([NS]f32, job.atoms.len);
    if (S.smear > 0) for (job.atoms, lat.kinds, rest) |*A, kind, *r| {
        const heavy = kind.z > SINGLE;
        const mid = heavy and S.mid;
        const few = if (heavy) S.ring else S.soft;
        const m = if (mid) A.mid else 0;
        const w = if (few > 0) @sqrt(S.smear) * (if (mid) A.r else @sqrt(2.0) * A.blur) else 0;
        for (r, 0..) |*x, j| {
            const q = 0.5 * @as(f64, @floatFromInt(j));
            const J = m + (1 - m) * optic.j0(2 * PI * w * q);
            x.* = f32s(A.glow(job.med.k, @min(q, 2 * job.med.k)) / A.bright * J / @max(J * J, 0.05));
        }
    };
    const faces = try a.alloc(Face, ch.plans.len);
    for (ch.plans, faces) |*p, *x| x.* = .{ .n = .{ f32s(p.n[0]), f32s(p.n[1]), f32s(p.n[2]) }, .d = f32s(p.d), .lim = f32s(@cos(p.cone)), .stage = @floatFromInt(p.stage) };
    var rot: std.ArrayList([9]f32) = .empty;
    for (lat.rot) |m| {
        var r: [9]f32 = undefined;
        for (&r, m) |*x, y| x.* = f32s(y);
        try rot.append(a, r);
    }
    const firsts = try a.alloc(u32, ch.plans.len);
    for (ch.plans, firsts) |*p, *f| {
        f.* = @intCast(rot.items.len);
        for (p.own) |g| try rot.append(a, rot.items[g]);
    }
    var b_curve = gp.storage(curves.len * 16);
    var b_face = gp.storage(faces.len * @sizeOf(Face));
    var b_rot = gp.storage(rot.items.len * 36);
    var b_pick = gp.storage(@as(u64, count) * 16);
    defer inline for (.{ &b_curve, &b_face, &b_rot, &b_pick }) |b| gp.release(b);
    gp.writeSlice(b_curve, 0, [4]f32, curves);
    gp.writeSlice(b_face, 0, Face, faces);
    gp.writeSlice(b_rot, 0, [9]f32, rot.items);
    const p_choose = try gp.pipeline("folded/choose", shaders.folded_read, "choose");
    const p_gather = try gp.pipeline("folded/gather", shaders.folded_read, "gather");
    const p_read = try gp.pipeline("folded/look", shaders.folded_read, "look");
    var fr = std.mem.zeroes(Frame);
    fr.count = count;
    fr.faces = @intCast(faces.len);
    fr.ops = @intCast(lat.rot.len);
    const px = grid2((count + 127) / 128);
    gp.dispatch(p_choose, px[0], px[1], 1, &.{ gp.uniform(0, std.mem.asBytes(&fr)), dir.at(1), b_face.at(2), b_rot.at(3), b_pick.at(4) });

    // Grids fly side by side, many at once, because one alone may have too few groups to fill the
    // graphics card. Those with the longest flights go first. Between dispatches the driver waits
    // only where a buffer changes its use, so the tables of all share one buffer each.
    const order = try a.alloc(usize, ch.plans.len);
    for (order, 0..) |*x, i| x.* = i;
    std.mem.sort(usize, order, ch.plans, struct {
        fn lt(q: []Plan, x: usize, y: usize) bool {
            return q[x].length() > q[y].length();
        }
    }.lt);
    var done: usize = 0;
    const together = @min(TOGETHER, gp.lim.max_buffer / 2);
    // what is on its way through the graphics card: it holds its buffers until it is through
    var sent: std.ArrayList(struct { ticket: u64, bytes: u64 }) = .empty;
    var held: u64 = 0;
    while (done < order.len) {
        while (held > HELD) {
            const x = sent.orderedRemove(0);
            try gp.waitFor(x.ticket);
            held -= x.bytes;
        }
        var of: std.ArrayList(Flight) = .empty;
        defer for (of.items) |*x| x.release(gp);
        var tab_size: u64 = 0;
        var go_size: u64 = 0;
        var bytes: u64 = 0;
        var ms: f64 = 0;
        while (done < order.len and (of.items.len == 0 or (bytes < together and ms < gp.piece))) : (done += 1) {
            const i = order[done];
            const p = &ch.plans[i];
            const N = p.grid();
            const nt = p.u.t1 * p.u.t2;
            var x: Flight = .{ .p = p, .i = i, .u = p.u, .pipes = undefined, .tab = tab_size, .go = go_size };
            x.u.n = .{ fourier.sizes[p.a], fourier.sizes[p.b] };
            x.u.radix = .{ fourier.radix[p.a], fourier.radix[p.b] };
            for (&x.pipes, [_]fourier.Kernel{ .plane, .flight, .wave }) |*pipe, kernel| {
                var kb: [64]u8 = undefined;
                const home = homeOf(gp, p, kernel);
                const key = try nameOf(&kb, p, kernel, home);
                pipe.* = gp.pipes.get(key) orelse try gp.pipeline(key, try source(a, p.a, p.b, home, kernel, gp.lim.max_workgroup_storage), @tagName(kernel));
            }
            var em: std.ArrayList(Emitter) = .empty;
            var site: std.ArrayList(u32) = .empty;
            var part: std.ArrayList(Part) = .empty;
            var first: std.ArrayList(u32) = .empty;
            try populate(a, job, S, p, &em, &site, &part, &first);
            x.u.tables = @intCast(p.lead.len);
            x.u.emitters = @intCast(em.items.len);
            x.u.smeared = @intFromBool(S.smear > 0);
            x.u.sites = lat.sites;
            const n_planes = x.planes();
            const each = try a.alloc([NS]f32, p.lead.len);
            for (p.lead, each) |l, *y| y.* = if (S.smear > 0) rest[lat.atoms[l].kind] else @splat(1);
            x.part = gp.storage(@max(part.items.len, 1) * @sizeOf(Part));
            x.first = gp.storage(first.items.len * 4);
            x.smear = gp.storage(each.len * NS * 4);
            x.sums = gp.storage(@as(u64, n_planes) * 256 * 8);
            x.em = gp.storage(em.items.len * @sizeOf(Emitter));
            x.y = gp.storage(@as(u64, N) * nt * em.items.len * 4);
            x.site = gp.storage(site.items.len * 4);
            x.total = gp.storage(@as(u64, N) * nt * lat.sites * 4);
            gp.writeSlice(x.part, 0, Part, part.items);
            gp.writeSlice(x.first, 0, u32, first.items);
            gp.writeSlice(x.smear, 0, [NS]f32, each);
            gp.writeSlice(x.em, 0, Emitter, em.items);
            gp.writeSlice(x.site, 0, u32, site.items);
            tab_size += std.mem.alignForward(u64, @as(u64, N) * n_planes * 4, 256);
            go_size += std.mem.alignForward(u64, @as(u64, N) * nt * 8, 256);
            bytes += x.y.size + x.total.size + @as(u64, N) * n_planes * 4 + @as(u64, N) * nt * 8;
            ms += SPEED * p.cost;
            try of.append(a, x);
        }
        var b_tab = gp.storage(tab_size);
        var b_go = gp.storage(go_size);
        defer gp.release(&b_tab);
        defer gp.release(&b_go);
        for (of.items) |*x| {
            const g = grid2(x.planes());
            gp.dispatch(x.pipes[0], g[0], g[1], 1, &.{ gp.uniform(0, std.mem.asBytes(&x.u)), x.part.at(1), x.first.at(2), b_curve.at(3), x.smear.at(4), x.tabOf(b_tab, 5), x.sums.at(6) });
        }
        for (of.items) |*x| {
            const g = grid2((x.p.grid() * x.u.t1 * x.u.t2 + 255) / 256);
            gp.dispatch(x.pipes[1], g[0], g[1], 1, &.{ gp.uniform(0, std.mem.asBytes(&x.u)), x.goOf(b_go, 9) });
        }
        // (a flight that takes long is cut into pieces, so that the screen and the driver do not wait)
        for (of.items) |*x| {
            const runs = x.u.emitters * x.u.t1 * x.u.t2;
            const pieces = @max(1, @as(u32, @intFromFloat(@min(1000, SPEED * x.p.cost / gp.piece))));
            const step = @max(1, (runs + pieces - 1) / pieces);
            var at: u32 = 0;
            while (at < runs) : (at += step) {
                x.u.from = at;
                const g = grid2(@min(step, runs - at));
                gp.dispatch(x.pipes[2], g[0], g[1], 1, &.{ gp.uniform(0, std.mem.asBytes(&x.u)), x.em.at(7), x.tabOf(b_tab, 8), x.goOf(b_go, 10), x.y.at(11) });
                if (pieces > 1) gp.submit();
            }
        }
        for (of.items) |*x| {
            const p = x.p;
            const u = &x.u;
            fr.e1 = .{ f32s(p.e1[0]), f32s(p.e1[1]), f32s(p.e1[2]) };
            fr.e2 = .{ f32s(p.e2[0]), f32s(p.e2[1]), f32s(p.e2[2]) };
            fr.k = u.k;
            fr.face = @floatFromInt(x.i);
            fr.R = .{ f32s(p.R[0]), f32s(p.R[1]), f32s(p.R[2]), f32s(p.R[3]) };
            fr.n = .{ fourier.sizes[p.a], fourier.sizes[p.b] };
            fr.t = .{ u.t1, u.t2 };
            fr.own = @intCast(p.own.len);
            fr.sites = lat.sites;
            fr.emitters = u.emitters;
            fr.grid = p.grid();
            fr.first = firsts[x.i];
            const g = grid2((p.grid() * u.t1 * u.t2 * lat.sites + 127) / 128);
            gp.dispatch(p_gather, g[0], g[1], 1, &.{ gp.uniform(0, std.mem.asBytes(&fr)), x.y.at(5), x.site.at(7), x.total.at(8) });
            gp.dispatch(p_read, px[0], px[1], 1, &.{ gp.uniform(0, std.mem.asBytes(&fr)), b_rot.at(3), b_pick.at(4), x.total.at(5), out.at(6) });
        }
        gp.read(b_go, 0, &gp.sink); // (there when all of this is done)
        gp.submit();
        try sent.append(a, .{ .ticket = gp.readTicket(), .bytes = bytes });
        held += bytes;
    }
}

fn homeOf(gp: *const Gpu, p: *const Plan, kernel: fourier.Kernel) fourier.Home {
    const home: fourier.Home = .of(p.a, p.b, gp.lim.max_workgroup_storage, gp.lim.max_invocations);
    return switch (kernel) {
        .plane, .flight => .chip,
        .wave => home,
    };
}
fn nameOf(kb: []u8, p: *const Plan, kernel: fourier.Kernel, home: fourier.Home) ![]const u8 {
    if (kernel != .wave) return std.fmt.bufPrint(kb, "folded/{s}", .{@tagName(kernel)});
    return std.fmt.bufPrint(kb, "folded/{s}/{d}x{d}{s}", .{ @tagName(kernel), fourier.sizes[p.a], fourier.sizes[p.b], home.name() });
}

/// The kernels `solve` is going to ask for.
pub fn kernels(gp: *const Gpu, want: *Gpu.Wanted, ch: *const Chosen) !void {
    inline for (.{ "choose", "gather", "look" }) |entry| {
        const key = "folded/" ++ entry;
        if (want.lacks(gp, key)) try want.add(key, shaders.folded_read, entry);
    }
    for (ch.plans) |*p| for ([_]fourier.Kernel{ .wave, .plane, .flight }) |kernel| {
        var kb: [64]u8 = undefined;
        const home = homeOf(gp, p, kernel);
        const key = try nameOf(&kb, p, kernel, home);
        if (want.lacks(gp, key)) try want.add(key, try source(want.a, p.a, p.b, home, kernel, gp.lim.max_workgroup_storage), @tagName(kernel));
    };
}

/// The most the grids of one submission may take on the graphics card, bytes.
const TOGETHER = 384 << 20;
/// The most that earlier submissions may still hold when the next one is made, bytes. (With many atom sites a single normal
/// can take a gigabyte.)
const HELD = 768 << 20;

/// A normal on the graphics card.
const Flight = struct {
    p: *const Plan,
    i: usize,
    u: ConeU,
    pipes: [3]u32,
    /// where its planes and ways begin in the buffers for all
    tab: u64,
    go: u64,
    part: Buf = .{},
    first: Buf = .{},
    smear: Buf = .{},
    sums: Buf = .{},
    em: Buf = .{},
    y: Buf = .{},
    site: Buf = .{},
    total: Buf = .{},

    fn planes(x: *const Flight) u32 {
        return x.u.tables * 2 * x.u.planes;
    }
    fn tabOf(x: *const Flight, b: Buf, slot: u32) gpu.Bind {
        return .{ .slot = slot, .buf = b.id, .offset = x.tab, .size = @as(u64, x.p.grid()) * x.planes() * 4 };
    }
    fn goOf(x: *const Flight, b: Buf, slot: u32) gpu.Bind {
        return .{ .slot = slot, .buf = b.id, .offset = x.go, .size = @as(u64, x.p.grid()) * x.u.t1 * x.u.t2 * 8 };
    }
    fn release(x: *Flight, gp: *Gpu) void {
        inline for (.{ &x.part, &x.first, &x.smear, &x.sums, &x.em, &x.y, &x.site, &x.total }) |b| gp.release(b);
    }
};

/// The text of one kernel for a grid of sizes[ia] × sizes[ib] points.
pub fn source(a: std.mem.Allocator, ia: usize, ib: usize, home: fourier.Home, kernel: fourier.Kernel, bytes: u32) ![]u8 {
    var w: std.Io.Writer.Allocating = .init(a);
    try fourier.prelude(&w.writer, ia, ib, home, kernel, bytes);
    const text = shaders.folded;
    var at: [4]usize = undefined;
    for ([_][]const u8{ "//#plane", "//#flight", "//#wave" }, at[0..3]) |x, *y| y.* = std.mem.indexOf(u8, text, x).?;
    at[3] = text.len;
    const i = @intFromEnum(kernel);
    try w.writer.writeAll(text[0..at[0]]);
    try w.writer.writeAll(text[at[i]..at[i + 1]]);
    return w.toOwnedSlice();
}
