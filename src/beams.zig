//! All beams, one direction at a time: the solver for the highest level, slow and close to the exact answer.
//!
//! The wave in the crystal is a combination of a few dozen vectors, each made from the one before by a product with
//! the crystal's potential (shaders/beams.wgsl). No beam is left out inside the cutoff, none is added by
//! perturbation, and directions share nothing. More products give a smaller error, down to the exact solution's.
const std = @import("std");
const gpu = @import("gpu/gpu.zig");
const lattice = @import("sim/lattice.zig");
const optic = @import("sim/optic.zig");
const fourier = @import("sim/fourier.zig");
const shaders = @import("shaders");
const Flag = @import("cancellation.zig").Flag;
const events = @import("events.zig");

const Gpu = gpu.Gpu;
const Buf = gpu.Buf;
const PI = std.math.pi;

/// Frequency (per escape length) from which beams are made heavy.
const HEAVY = 14.0;
/// How deep the light is added up, in escape lengths, and in how many doublings of the first step.
const DEPTH = 10.0;
const DOUBLINGS = 13;
/// Waves whose light adds up to a direction's.
const RANK = 16;
/// Entries of an atom's curves, a step apart (1/nm).
const DQ = 1.0 / 16.0;
/// The most products.
pub const MOST = 126;
/// Directions at once, at most: more do not run any faster.
const TOGETHER = 96;

/// Who hears how far a long calculation is: energy bin `bin` of `bins`.
pub const Tell = struct { sink: *events.Sink, bin: usize, bins: usize };

const Par = extern struct {
    k: f32,
    s: f32,
    mean: f32,
    heavy: f32,
    r: [3][4]f32,
    m: [3]u32,
    beams: u32,
    n: [3]u32 = undefined,
    pad0: u32 = 0,
    dirs: u32 = 0,
    first: u32 = 0,
    p: u32,
    j: u32 = 0,
    axis: u32 = 0,
    sites: u32,
    rank: u32,
    twice: u32 = 0,
    most: [3]u32 = undefined,
    atoms: u32,
    dq: f32 = DQ,
    nq: u32,
    light: u32 = 0,
    steps: u32,
    vec_step: u32 = 0,
    vec_from: u32 = 0,
    fields: u32 = 1,
    field: u32 = 0,
    h: f32,
    pad: [3]u32 = @splat(0),
};
const Atom = extern struct { x: [3]f32, occ: f32, kind: u32, light: f32, site: u32, pad: u32 = 0 };

pub const Prepared = struct {
    par: Par,
    /// the grids for products with the potential, and for the light
    small: [3]u32,
    large: [3]u32,
    hkl: []u32,
    place: []u32,
    atoms: []Atom,
    curve: [][4]f32,
    /// rows of 16 beams in two random orders
    shuffle: []u32,
    dmin: f64,
    /// how far the planes left out would move the pattern, over its contrast
    missed: f64 = 0,
};

/// `a` keeps the result. `G`: the last beam, 1/nm. Null when a cell is too large for the transforms.
pub fn prepare(a: std.mem.Allocator, lat: *const lattice.Lattice, thermal: []const optic.Thermal, med: optic.Medium, L: f64, G: f64, products: u32) !?Prepared {
    const f = struct {
        fn f(x: anytype) f32 {
            return @floatCast(x);
        }
    }.f;
    var m: [3]i32 = undefined;
    var small: [3]u32 = undefined;
    var large: [3]u32 = undefined;
    for (lat.P, 0..) |p, i| {
        m[i] = @intFromFloat(@floor(lattice.len(p) * G + 1e-9));
        const x: f64 = @floatFromInt(m[i]);
        small[i] = fourier.sizes[fourier.fitting(3 * x + 1) orelse return null];
        large[i] = fourier.sizes[fourier.fitting(4 * x + 1) orelse return null];
    }
    const side = [3]usize{ @intCast(2 * m[0] + 1), @intCast(2 * m[1] + 1), @intCast(2 * m[2] + 1) };
    const place = try a.alloc(u32, side[0] * side[1] * side[2]);
    var hkl: std.ArrayList(u32) = .empty;
    for (place, 0..) |*x, n| {
        const h = [3]i32{ @as(i32, @intCast(n / side[2] / side[1])) - m[0], @as(i32, @intCast(n / side[2] % side[1])) - m[1], @as(i32, @intCast(n % side[2])) - m[2] };
        var g: lattice.V3 = .{ 0, 0, 0 };
        for (h, lat.B) |i, b| g = lattice.add(g, lattice.scale(@floatFromInt(i), b));
        x.* = 0;
        if (lattice.len(g) >= G) continue;
        try hkl.append(a, @as(u32, @intCast(h[0] + m[0])) | @as(u32, @intCast(h[1] + m[1])) << 10 | @as(u32, @intCast(h[2] + m[2])) << 20);
        x.* = @intCast(hkl.items.len);
    }
    // the atoms' curves: the potential over an escape length, and their light
    var far: f64 = 0;
    for (large, lat.B) |n, b| far += @as(f64, @floatFromInt(n)) / 2 * lattice.len(b);
    const nq: usize = @intFromFloat(@min(far, 4 * G) / DQ + 3);
    const curve = try a.alloc([4]f32, lat.kinds.len * nq);
    const unit = L * med.pre / lat.volume;
    for (lat.kinds, thermal, 0..) |kind, *th, k| for (0..nq) |i| {
        const q = @as(f64, @floatFromInt(i)) * DQ;
        const F = optic.factor(q, kind, med.kv, th).scale(unit);
        curve[k * nq + i] = .{ f(-F.im), f(F.re), f(@exp(-kind.b * q * q / 400)), 0 };
    };
    const atoms = try a.alloc(Atom, lat.atoms.len);
    var mean: f64 = 0;
    for (lat.atoms, atoms) |x, *o| {
        o.* = .{ .x = undefined, .occ = f(x.occ), .kind = x.kind, .light = f(x.light), .site = x.into };
        for (&o.x, lat.B) |*c, b| c.* = f(lattice.dot(x.x, b));
        mean += x.occ * optic.factor(0, lat.kinds[x.kind], med.kv, &thermal[x.kind]).im * unit;
    }
    var par: Par = .{
        .k = f(med.k),
        .s = f(PI * L),
        .mean = f(mean),
        .r = undefined,
        .m = .{ @intCast(m[0]), @intCast(m[1]), @intCast(m[2]) },
        .beams = @intCast(hkl.items.len),
        .p = @min(products, MOST),
        .heavy = HEAVY,
        .rank = RANK,
        .steps = DOUBLINGS,
        .h = DEPTH / @as(f32, 1 << DOUBLINGS),
        .sites = lat.sites,
        .atoms = @intCast(atoms.len),
        .nq = @intCast(nq),
    };
    for (&par.r, lat.B) |*o, b| o.* = .{ f(b[0]), f(b[1]), f(b[2]), 0 };
    const rows = (hkl.items.len + 15) / 16;
    const shuffle = try a.alloc(u32, 2 * rows);
    var random: std.Random.DefaultPrng = .init(3);
    for (0..2) |n| {
        for (shuffle[n * rows ..][0..rows], 0..) |*o, i| o.* = @intCast(i);
        random.random().shuffle(u32, shuffle[n * rows ..][0..rows]);
    }
    return .{ .par = par, .shuffle = shuffle, .small = small, .large = large, .hkl = hkl.items, .place = place, .atoms = atoms, .curve = curve, .dmin = 1 / G };
}

const Kernel = enum { table, whole, start, x_up, y_up, z_there, y_down, x_down, project, less, gram, gram_total, system, small, combine, z_light, finish };

/// The kernels' text: those with transforms of lines of `len` points, or the others (0).
pub fn source(a: std.mem.Allocator, len: u32) ![]u8 {
    var w: std.Io.Writer.Allocating = .init(a);
    const o = &w.writer;
    const text = shaders.beams;
    const l = std.mem.indexOf(u8, text, "//#lines").?;
    const r = std.mem.indexOf(u8, text, "//#rest").?;
    try o.writeAll(text[0..l]);
    if (len > 0) {
        try fourier.any(o);
        try o.print("const LEN = {d}u;\nconst RAD = {d}u;\n", .{ len, radixOf(len) });
    }
    try o.writeAll(if (len > 0) text[l..r] else text[r..]);
    return w.toOwnedSlice();
}
/// Those with transforms, by the axis and the grid (the potential's, the light's): each has a text for its length.
const passes = [_]struct { k: Kernel, axis: u8, large: bool }{
    .{ .k = .x_up, .axis = 0, .large = false },   .{ .k = .y_up, .axis = 1, .large = false },   .{ .k = .z_there, .axis = 2, .large = false },
    .{ .k = .y_down, .axis = 1, .large = false }, .{ .k = .x_down, .axis = 0, .large = false }, .{ .k = .x_up, .axis = 0, .large = true },
    .{ .k = .y_up, .axis = 1, .large = true },    .{ .k = .z_light, .axis = 2, .large = true }, .{ .k = .whole, .axis = 0, .large = false },
    .{ .k = .whole, .axis = 1, .large = false },  .{ .k = .whole, .axis = 2, .large = false },  .{ .k = .whole, .axis = 0, .large = true },
    .{ .k = .whole, .axis = 1, .large = true },   .{ .k = .whole, .axis = 2, .large = true },
};
const others = [_]Kernel{ .table, .start, .project, .less, .gram, .gram_total, .system, .small, .combine, .finish };
fn nameOf(kb: []u8, k: Kernel, len: u32) ![]const u8 {
    return if (len > 0) std.fmt.bufPrint(kb, "beams/{s}/{d}", .{ @tagName(k), len }) else std.fmt.bufPrint(kb, "beams/{s}", .{@tagName(k)});
}
pub fn kernels(g: *Gpu, want: *Gpu.Wanted, x: *const Prepared) !void {
    var kb: [48]u8 = undefined;
    for (passes) |q| {
        const len = (if (q.large) x.large else x.small)[q.axis];
        const key = try nameOf(&kb, q.k, len);
        if (want.lacks(g, key)) try want.add(key, try source(want.a, len), @tagName(q.k));
    }
    for (others) |k| {
        const key = try nameOf(&kb, k, 0);
        if (want.lacks(g, key)) try want.add(key, try source(want.a, 0), @tagName(k));
    }
}

const Run = struct {
    g: *Gpu,
    a: std.mem.Allocator,

    /// `len`: of the lines, for the kernels that transform them
    fn go(self: *const Run, k: Kernel, len: u32, groups: u64, p: *const Par, binds: []const gpu.Bind) !void {
        var kb: [48]u8 = undefined;
        const key = try nameOf(&kb, k, len);
        const pipe = self.g.pipes.get(key) orelse try self.g.pipeline(key, try source(self.a, len), @tagName(k));
        var all: [8]gpu.Bind = undefined;
        all[0] = self.g.uniform(0, std.mem.asBytes(p));
        @memcpy(all[1..][0..binds.len], binds);
        const n = Gpu.flat(@intCast(groups));
        self.g.dispatch(pipe, n[0], n[1], 1, all[0 .. binds.len + 1]);
    }
};
fn radixOf(n: u32) u32 {
    return fourier.radix[std.mem.indexOfScalar(u32, &fourier.sizes, n).?];
}
fn up(x: u64, by: u64) u64 {
    return (x + by - 1) / by;
}
/// groups that take `lines` lines of n points
fn groupsOf(lines: u64, n: u32) u64 {
    return up(lines, 2048 / n);
}

/// The light in `count` directions from every site: out[direction · sites + site].
pub fn solve(gpa: std.mem.Allocator, g: *Gpu, x: *const Prepared, dir: Buf, count: u32, out: Buf, cancel: ?*const Flag, tell: ?Tell) !void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const run: Run = .{ .g = g, .a = a };
    var p = x.par;
    const N: u64 = p.beams;
    const M = [3]u64{ 2 * p.m[0] + 1, 2 * p.m[1] + 1, 2 * p.m[2] + 1 };
    const sites: u64 = p.sites;
    const n3: u64 = @as(u64, x.small[0]) * x.small[1] * x.small[2];
    const n4: u64 = @as(u64, x.large[0]) * x.large[1] * x.large[2];
    // how many directions at once, and how many fields of their light
    const per_vec = (p.p + 1) * N * 4;
    const pairs: u64 = (p.p + 1) * (p.p + 2) / 2;
    const per_some = @max(2 * pairs * up(N, 1024), (2 * p.p + 1) * p.p) * 8;
    const per_c = @max(@as(u64, x.small[0]) * x.small[1] * M[2], @as(u64, x.small[0]) * M[1] * M[2]) * 8;
    const room = @min(384 << 20, g.lim.max_storage_binding);
    const D: u32 = @intCast(std.math.clamp(@min(room / @max(per_vec, per_some), (128 << 20) / per_c, @as(u64, @intFromFloat(@max(8, TOGETHER * @min(1, g.piece / 50))))), 1, TOGETHER));
    const per_field = @as(u64, x.large[0]) * x.large[1] * M[2] * 8;
    const F: u32 = @intCast(std.math.clamp((128 << 20) / per_field, 1, @as(u64, D) * RANK));
    const small_size: u64 = @as(u64, p.p) * (5 * p.p + RANK);
    const lg = groupsOf(@as(u64, x.large[0]) * x.large[1], x.large[2]);

    var b_atom = g.storage(x.atoms.len * @sizeOf(Atom));
    var b_curve = g.storage(x.curve.len * 16);
    var b_hkl = g.storage(N * 4);
    var b_place = g.storage(x.place.len * 4);
    var b_pot = g.storage(n3 * 8);
    var b_glow = g.storage(n4 * sites * 8);
    var b_vec = g.storage(D * per_vec);
    var b_new = g.storage(D * N * 8);
    var b_a = g.storage(@max(D * @as(u64, x.small[0]) * M[1] * M[2], F * @as(u64, x.large[0]) * M[1] * M[2]) * 8);
    var b_c = g.storage(@max(D * per_c, F * per_field));
    var b_some = g.storage(D * per_some);
    var b_h = g.storage(@as(u64, D) * p.p * (p.p + 1) * 8);
    var b_now = g.storage(@as(u64, D) * (p.p + 2) * 8);
    var b_work = g.storage(D * small_size * 8);
    var b_sketch = g.storage(@as(u64, D) * (p.p + 1) * 512 * 4);
    var b_mixed = g.storage(x.shuffle.len * 4);
    var b_wave = g.storage(D * RANK * N * 4);
    var b_part = g.storage(D * RANK * lg * sites * 4);
    defer inline for (.{ &b_atom, &b_curve, &b_hkl, &b_place, &b_pot, &b_glow, &b_vec, &b_new, &b_a, &b_c, &b_some, &b_h, &b_now, &b_work, &b_wave, &b_sketch, &b_mixed, &b_part }) |b| g.release(b);
    g.writeSlice(b_atom, 0, Atom, x.atoms);
    g.writeSlice(b_curve, 0, [4]f32, x.curve);
    g.writeSlice(b_hkl, 0, u32, x.hkl);
    g.writeSlice(b_place, 0, u32, x.place);
    g.writeSlice(b_mixed, 0, u32, x.shuffle);

    // the potential between beams up to the cutoff apart, the light between all
    for ([_][3]u32{ x.small, x.large }, [_]Buf{ b_pot, b_glow }, 0..) |n, b, i| {
        p.n = n;
        p.light = @intCast(i);
        p.fields = if (i == 0) 1 else p.sites;
        for (&p.most, n, p.m) |*o, w, m| o.* = if (i == 0) @min(w - 2 * m - 1, 2 * m) else 2 * m;
        const total = if (i == 0) n3 else n4;
        try run.go(.table, 0, up(total * p.fields, 256), &p, &.{ b.at(1), b_atom.at(2), b_curve.at(5) });
        for (0..3) |axis| {
            p.axis = @intCast(axis);
            try run.go(.whole, n[axis], groupsOf(p.fields * (total / n[axis]), n[axis]), &p, &.{b.at(1)});
        }
    }
    g.submit();

    var first: u32 = 0;
    var last: u64 = 0;
    while (first < count) : (first += D) {
        if (cancel) |c| if (c.get()) return error.Cancelled;
        const d = @min(D, count - first);
        p.dirs = d;
        p.first = first;
        p.n = x.small;
        p.light = 0;
        p.fields = d;
        p.field = 0;
        p.vec_step = @intCast((p.p + 1) * N);
        try run.go(.start, 0, up(d * N, 256), &p, &.{ b_vec.at(3), b_hkl.at(6) });
        const lines = [3]u64{ d * M[1] * M[2], d * x.small[0] * M[2], @as(u64, d) * x.small[0] * x.small[1] };
        for (0..p.p) |j| {
            p.j = @intCast(j);
            p.vec_from = @intCast(j * N);
            try run.go(.x_up, x.small[0], groupsOf(lines[0], x.small[0]), &p, &.{ b_place.at(2), b_vec.at(3), dir.at(4), b_a.at(5) });
            try run.go(.y_up, x.small[1], groupsOf(lines[1], x.small[1]), &p, &.{ b_a.at(5), b_c.at(6) });
            try run.go(.z_there, x.small[2], groupsOf(lines[2], x.small[2]), &p, &.{ b_c.at(6), b_pot.at(7) });
            try run.go(.y_down, x.small[1], groupsOf(lines[1], x.small[1]), &p, &.{ b_a.at(5), b_c.at(6) });
            try run.go(.x_down, x.small[0], groupsOf(lines[0], x.small[0]), &p, &.{ b_place.at(2), b_vec.at(3), dir.at(4), b_a.at(5), b_new.at(8) });
            try run.go(.project, 0, d, &p, &.{ b_vec.at(3), b_new.at(8), b_h.at(9), b_now.at(10), b_mixed.at(12), b_sketch.at(16) });
            try run.go(.less, 0, up(d * N, 256), &p, &.{ b_vec.at(3), b_new.at(8), b_now.at(10) });
            // (in pieces, so that the screen and the driver do not wait)
            if (j % 8 == 7) g.submit();
        }
        g.submit();
        try run.go(.gram, 0, d * up(N, 1024), &p, &.{ b_vec.at(3), dir.at(4), b_hkl.at(6), b_some.at(7) });
        try run.go(.gram_total, 0, d, &p, &.{ b_some.at(7), b_work.at(11) });
        try run.go(.system, 0, d, &p, &.{ b_some.at(7), b_h.at(9), b_work.at(11) });
        try run.go(.small, 0, d, &p, &.{ b_some.at(7), b_work.at(11) });
        try run.go(.combine, 0, up(d * N, 256), &p, &.{ b_vec.at(3), b_work.at(11), b_wave.at(15) });
        // the light of the waves
        p.n = x.large;
        p.light = 1;
        p.vec_step = p.beams;
        while (p.field < d * RANK) : (p.field += F) {
            p.fields = @min(F, d * RANK - p.field);
            p.vec_from = @intCast(p.field * N);
            try run.go(.x_up, x.large[0], groupsOf(p.fields * M[1] * M[2], x.large[0]), &p, &.{ b_place.at(2), b_wave.at(3), dir.at(4), b_a.at(5) });
            try run.go(.y_up, x.large[1], groupsOf(p.fields * x.large[0] * M[2], x.large[1]), &p, &.{ b_a.at(5), b_c.at(6) });
            try run.go(.z_light, x.large[2], p.fields * lg, &p, &.{ b_c.at(6), b_glow.at(9), b_part.at(10) });
        }
        p.fields = @intCast(lg);
        try run.go(.finish, 0, d, &p, &.{ b_part.at(13), out.at(14) });
        // (two batches on their way at most: then Stop is heard, and how far it is can be told)
        g.read(b_part, 0, &g.sink);
        const now = g.readTicket();
        g.submit();
        try g.waitFor(last);
        last = now;
        if (tell) |t| t.sink.emit(.{ .kind = "progress", .stage = "simulate", .done = t.bin * count + first, .total = t.bins * count, .bin = t.bin, .bins = t.bins });
    }
}
