//! The light that leaves the crystal in given directions, at one voltage and one escape length:
//! picks the solver and how finely it works (Level), and runs it.
//!
//! Short escape lengths go to folded waves (folded.zig), long ones to tiles of near beams
//! (tiles.zig). In between folded waves are used when their coarsest plan is cheap enough.
const std = @import("std");
const gpu = @import("gpu/gpu.zig");
const crystal = @import("sim/crystal.zig");
const lattice = @import("sim/lattice.zig");
const optic = @import("sim/optic.zig");
const settings = @import("settings.zig");
const shaders = @import("shaders");
const folded = @import("folded.zig");
const tiles = @import("tiles.zig");
const beams = @import("beams.zig");
const stubborn = @import("stubborn.zig");
const Flag = @import("cancellation.zig").Flag;
pub const Directions = tiles.Directions;

const Gpu = gpu.Gpu;
const Buf = gpu.Buf;

const Level = struct {
    /// time for a direction of a full master pattern (µs) that picks the plan of the folded waves
    budget: f64,
    /// the coarsest plan good enough, as long as it needs less than `most` (µs)
    least: usize = 0,
    most: f64 = 0,
    /// escape lengths (nm) up to which folded waves, and from which tiles are always used
    low: f64,
    high: f64,
    /// in between: tiles when that plan needs more than this (µs; 0: never)
    refuse: f64,
    tiles: tiles.Plan,
    /// Light from near the surface is sharp in direction and hard for the tiles: it is taken from
    /// folded waves instead, at an escape length shorter by one of these factors, if such a plan
    /// needs less than `deep_most`; `deep` picks the plan (µs).
    split: []const f64 = &.{},
    deep: f64 = 0,
    deep_most: f64 = 0,

    /// tiles for every escape length, and for all of the light
    fn alone(p: tiles.Plan) Level {
        return .{ .budget = 0, .low = 0, .high = 0, .refuse = 0, .tiles = p };
    }
    /// tiles for every escape length, but for the light from near the surface
    fn deeper(p: tiles.Plan) Level {
        return .{ .budget = 0, .low = 0, .high = 0, .refuse = 0, .tiles = p, .split = &.{ 3, 4 }, .deep = 0.35, .deep_most = 1 };
    }
};

/// The levels, two finer ways that the self-check may turn to (check.zig), and the two that it measures with.
pub const Rung = enum {
    fast,
    standard,
    accurate,
    finer,
    finest,
    careful,
    other,
    /// all beams, and the same with more products
    highest,
    beyond,

    pub fn of(l: settings.Level) Rung {
        return switch (l) {
            inline else => |x| @field(Rung, @tagName(x)),
        };
    }
};

/// How a pattern is computed: a level with the solver that was set, or one of the finer ways, which are tiles.
pub const Way = struct {
    rung: Rung,
    solver: settings.Solver,

    pub fn of(r: Rung, s: settings.Solver) Way {
        if (r == .highest or r == .beyond) return .{ .rung = r, .solver = .beams };
        return .{ .rung = r, .solver = if (@intFromEnum(r) > @intFromEnum(Rung.accurate)) .tiles else s };
    }
    /// For an energy bin with this escape length: where folded waves are always better, they are taken.
    pub fn at(w: Way, L: f64) Way {
        if (w.solver == .beams) return w;
        if (@intFromEnum(w.rung) > @intFromEnum(Rung.accurate) and L <= comptime level(.accurate).low) return .{ .rung = .accurate, .solver = .auto };
        return w;
    }
};

fn level(l: Rung) Level {
    return switch (l) {
        .fast => .{ .budget = 0.6, .low = 4.5, .high = 5.8, .refuse = 0.9, .tiles = tiles.plans.fast },
        .standard => .{ .budget = 2, .low = 4.5, .high = 5.8, .refuse = 1.45, .tiles = tiles.plans.standard, .split = &.{ 3, 4 }, .deep = 0.35, .deep_most = 1 },
        .accurate => .{ .budget = 10, .least = 4, .most = 16, .low = 4.5, .high = 7, .refuse = 11, .tiles = tiles.plans.accurate, .split = &.{ 2, 2.5, 3, 4 }, .deep = 3, .deep_most = 4 },
        .finer => .deeper(tiles.plans.finer),
        .finest => .deeper(tiles.plans.finest),
        // (nothing shared with the levels, or errors they have in common would not show)
        .careful => .alone(tiles.plans.careful),
        .other => .alone(tiles.plans.other),
        // (what is left to tiles when a cell is too large for all beams)
        .highest, .beyond => .deeper(tiles.plans.finest),
    };
}

pub const Report = struct {
    kind: enum { folded, tiles, split, beams } = .folded,
    buf: [160]u8 = undefined,
    len: usize = 0,
    /// directions solved again
    again: usize = 0,

    pub fn text(r: *const Report) []const u8 {
        return r.buf[0..r.len];
    }
    fn say(r: *Report, comptime fmt: []const u8, args: anytype) void {
        const s = std.fmt.bufPrint(&r.buf, fmt, args) catch r.buf[0..0];
        r.len = s.len;
    }
};

/// The most of all loss that may come from the atoms' own absorption.
const MOST = 0.98;

/// What the graphics card is about to be given for one voltage and escape length.
pub const Ready = struct {
    gpa: std.mem.Allocator,
    /// holds the rest
    arena: *std.heap.ArenaAllocator,
    L: f64,
    /// folded waves: for all of the light, or (with `near`) for an escape length shorter by `split`
    job: folded.Job = undefined,
    waves: ?folded.Chosen = null,
    split: f64 = 0,
    /// tiles
    near: ?tiles.Prepared = null,
    /// all beams, and nothing else
    all: ?beams.Prepared = null,

    pub fn deinit(self: *Ready) void {
        self.arena.deinit();
        self.gpa.destroy(self.arena);
    }
};

/// Directions without any light. There are none: some always comes out. A graphics card that drops work leaves them so,
/// and not all say that they did.
pub fn dark(own: []const f32, sites: usize) usize {
    var n: usize = 0;
    var k: usize = 0;
    while (k < own.len) : (k += sites) {
        for (own[k..][0..sites]) |v| {
            if (v != 0) break;
        } else n += 1;
    }
    return n;
}
test "directions without light" {
    try std.testing.expectEqual(1, dark(&.{ 0, 1, 0, 0, std.math.nan(f32), 0, -1, 0 }, 2));
}

/// A crystal ready for both solvers.
pub const Crystal = struct {
    gpa: std.mem.Allocator,
    lat: lattice.Lattice,
    thermal: []optic.Thermal,
    layout: ?tiles.Layout = null,
    /// the map that is computed: 2 halfw + 1 pixels a side (0: tiles as they are)
    halfw: u32 = 0,
    /// the smallest spacing of the planes that count, nm (0: chosen here)
    dmin: f64 = 0,
    /// where the way out starts
    depth: settings.Depth = .elastic,
    /// tiles: how much folding keeps of what the atoms absorb between two beams (`sound` in tiles.wgsl)
    loss: f32 = 1,
    cancel: ?*const Flag = null,
    /// all beams: whom to tell how far it is
    tell: ?beams.Tell = null,
    /// the most entries of the tiles' table: a small graphics card binds fewer
    table: u64 = tiles.TABLE,
    /// folded waves: the grids that its plans have so far
    grids: folded.Grids = .{},

    /// `apart`: the light of every site for itself (else added up).
    pub fn init(gpa: std.mem.Allocator, cell: *const crystal.Cell, apart: bool) !Crystal {
        var lat: lattice.Lattice = try .init(gpa, cell, apart);
        errdefer lat.deinit();
        const thermal = try gpa.alloc(optic.Thermal, lat.kinds.len);
        for (lat.kinds, thermal) |k, *t| t.* = .init(k);
        return .{ .gpa = gpa, .lat = lat, .thermal = thermal };
    }
    pub fn deinit(self: *Crystal) void {
        if (self.layout) |*x| x.deinit(self.gpa);
        self.gpa.free(self.thermal);
        self.lat.deinit();
    }

    /// The light in the directions `d` (unit vectors, as `dir` holds them for the graphics card)
    /// from every site (or of them all): own[direction · sites + site]. `L`: escape length, nm. `d` must stay the same between calls.
    pub fn light(self: *Crystal, g: *Gpu, kv: f64, L: f64, lev: Rung, solver: settings.Solver, d: Directions, dir: Buf, own: []f32) !Report {
        var r = try self.ready(kv, L, lev, solver);
        defer r.deinit();
        var out = g.storage(own.len * 4);
        defer g.release(&out);
        var rep = try self.insist(g, &r, &self.layout, d, dir, out, own, self.attempt(g, &r, &self.layout, d, dir, out, own));
        rep.again = try self.again(g, &r, d, own);
        return rep;
    }

    /// `run`, and its light in `own`. (`dir` is written anew: what filled it may have been lost.)
    pub fn attempt(self: *Crystal, g: *Gpu, r: *const Ready, layout: *?tiles.Layout, d: Directions, dir: Buf, out: Buf, own: []f32) anyerror!Report {
        g.writeSlice(dir, 0, [4]f32, d.v);
        const rep = try self.run(g, r, layout, d, dir, out);
        g.read(out, 0, std.mem.sliceAsBytes(own));
        try g.wait();
        return rep;
    }
    /// What the first attempt gave, or when the graphics card did not do all of its work, what further ones give: with
    /// smaller pieces of work when the system stopped some, with small kernels when directions are without light.
    pub fn insist(self: *Crystal, g: *Gpu, r: *const Ready, layout: *?tiles.Layout, d: Directions, dir: Buf, out: Buf, own: []f32, first: anyerror!Report) !Report {
        var got = first;
        for (0..gpu.TRIES) |_| {
            if (got) |rep| {
                if (dark(own, self.lat.sites) == 0) return rep;
                if (!g.retreat()) return error.NoLight;
            } else |err| if (err != error.WorkDropped) return err;
            got = self.attempt(g, r, layout, d, dir, out, own);
        }
        const rep = try got;
        return if (dark(own, self.lat.sites) > 0) error.NoLight else rep;
    }

    /// All that `light` computes itself, before the graphics card's part (`run`). One energy bin's
    /// can be made ready while the graphics card works on the one before.
    pub fn ready(self: *Crystal, kv: f64, L: f64, lev: Rung, solver: settings.Solver) !Ready {
        const arena = try self.gpa.create(std.heap.ArenaAllocator);
        errdefer self.gpa.destroy(arena);
        arena.* = .init(self.gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const lv = level(lev);
        const med = self.lat.medium(kv);
        self.hold(med, L);
        var r: Ready = .{ .gpa = self.gpa, .arena = arena, .L = L };
        // (what the levels are compared with does not depend on it)
        const dmin = if (lev == .careful or lev == .other) 0 else self.dmin;
        if (solver == .beams) {
            const products: u32 = switch (lev) {
                .fast => 48,
                .standard => 64,
                .beyond => 126,
                else => 96,
            };
            r.all = try beams.prepare(a, &self.lat, self.thermal, med, L, if (dmin > 0) 1 / dmin else tiles.lastOfAll(&self.lat, self.thermal, med, L), products);
            if (r.all) |*x| {
                x.missed = tiles.missing(&self.lat, self.thermal, med, L, 1 / x.dmin);
                return r;
            }
        }
        if (solver == .folded or (solver == .auto and L <= lv.high)) {
            r.job = try self.waves(a, med, L);
            const choice = solver == .auto and L > lv.low;
            r.waves = try folded.choose(a, &r.job, lv.least, lv.budget, if (choice) lv.refuse else lv.most);
            if (r.waves == null and !choice and lv.least > 0) r.waves = try folded.choose(a, &r.job, 0, lv.budget, 0);
            if (r.waves) |*x| {
                self.grids.settle(&r.job, x);
                return r;
            }
            if (solver == .folded) return error.CellTooLargeForFoldedWaves;
        }
        // the intensity from shallow depths, by folded waves, for the first factor with a plan that is cheap enough
        // (they are good as long as strong waves have not beaten more than about once)
        const beats = tiles.strongest(&self.lat, self.thermal, med, L);
        for (lv.split) |x| {
            if (beats / x > 1.5) continue;
            r.job = try self.waves(a, med, L / x);
            r.waves = try folded.choose(a, &r.job, 0, lv.deep, lv.deep_most) orelse continue;
            self.grids.settle(&r.job, &r.waves.?);
            r.split = x;
            break;
        }
        r.near = try tiles.prepare(self.gpa, a, &self.lat, self.thermal, med, L, if (self.halfw > 0) lv.tiles.on(self.halfw) else lv.tiles, dmin, self.table);
        return r;
    }

    /// The kernels `run` is going to ask for.
    pub fn kernels(g: *Gpu, want: *Gpu.Wanted, r: *const Ready) !void {
        if (r.all) |*x| try beams.kernels(g, want, x);
        if (r.near) |*x| {
            try tiles.kernels(g, want, x);
            if (r.waves != null and want.lacks(g, "join")) try want.add("join", shaders.join, "join");
        }
        if (r.waves) |*x| try folded.kernels(g, want, x);
    }

    /// Solve the stubborn directions of a `run` again (stubborn.zig). `own` is what `run` gave for the directions
    /// `d`. Returns how many there were.
    pub fn again(self: *Crystal, g: *Gpu, r: *const Ready, d: Directions, own: []f32) !usize {
        const near = if (r.near) |*x| x else return 0;
        const ns = self.lat.sites;
        var arena: std.heap.ArenaAllocator = .init(self.gpa);
        defer arena.deinit();
        const a = arena.allocator();
        var rounds: stubborn.Rounds = try .init(a, d, near.plan.side, near.plan.alone, own, ns);
        // (all of the light from tiles: folded waves for a few directions take as long as for all)
        var calm = r.*;
        calm.waves = null;
        // (made of the same tables. The ways that solve each direction alone keep to their own beams)
        var alone = calm;
        if (!near.plan.alone) alone.near.?.plan = tiles.plans.careful;
        defer self.loss = 1;
        while (try rounds.find()) {
            for (rounds.next, 0..) |some, i| {
                if (some.items.len == 0) continue;
                const s: stubborn.Stage = @enumFromInt(i);
                self.loss = s.loss();
                const ref = try rounds.healthy(if (s == .calm) 256 else 32, s == .calm);
                const all = try std.mem.concat(a, u32, &.{ some.items, ref });
                const n = all.len;
                const v = try a.alloc([4]f32, n);
                const kij = try a.alloc([3]i32, n);
                for (all, v, kij) |k, *x, *p| {
                    x.* = d.v[k];
                    p.* = rounds.pixel(k);
                }
                var dir = g.storage(n * 16);
                defer g.release(&dir);
                var out = g.storage(n * ns * 4);
                defer g.release(&out);
                g.writeSlice(dir, 0, [4]f32, v);
                var layout: ?tiles.Layout = null;
                defer if (layout) |*x| x.deinit(self.gpa);
                const new = try a.alloc(f32, n * ns);
                const some_: Directions = .{ .v = v, .kij = if (s == .calm) kij else null };
                for (0..gpu.TRIES + 1) |t| {
                    if (self.attempt(g, if (s == .calm) &calm else &alone, &layout, some_, dir, out, new)) |_| break else |err| if (err != error.WorkDropped or t == gpu.TRIES) return err;
                }
                const mine = new[0 .. some.items.len * ns];
                try rounds.scale(mine, ref, new[mine.len..], own, ns);
                try rounds.settle(some.items, mine, own, ns);
            }
        }
        return rounds.count;
    }

    /// `layout` keeps how the directions `d` were put into tiles, for the next run with the same ones.
    pub fn run(self: *Crystal, g: *Gpu, r: *const Ready, layout: *?tiles.Layout, d: Directions, dir: Buf, out: Buf) !Report {
        const count: u32 = @intCast(d.v.len);
        var rep: Report = .{};
        if (r.all) |*x| {
            try beams.solve(self.gpa, g, x, dir, count, out, self.cancel, self.tell);
            rep.kind = .beams;
            rep.say("all beams, {d} beams, {d} products, dmin {d:.3} nm", .{ x.par.beams, x.par.p, x.dmin });
            return rep;
        }
        const near = if (r.near) |*x| x else {
            const ch = &r.waves.?;
            try folded.solve(self.gpa, g, &r.job, ch, dir, count, out);
            rep.say("folded waves, {s}, {d} normals, {d} waves each, dmin {d:.3} nm", .{ folded.names[ch.index], ch.plans.len, ch.waves(), ch.set.dmin() });
            return rep;
        };
        const plan = near.plan;
        const px = tiles.Shape.of(g, plan).px;
        if (layout.*) |*x| if (!std.mem.eql(u32, &x.side, &plan.side) or x.px != px) {
            x.deinit(self.gpa);
            layout.* = null;
        };
        if (layout.* == null) layout.* = try .init(self.gpa, d, plan.side, px);
        const lay = &layout.*.?;
        rep.kind = .tiles;
        // (solved for each direction, folded into these, and all there are)
        const more = @min(near.nears, near.par.beams) -| plan.m;
        var some: [32]u8 = undefined;
        const parts = .{ plan.m, if (more > 0) std.fmt.bufPrint(&some, " {d} folded in,", .{more}) catch "" else "", near.par.beams, 1 / near.par.G };
        rep.say("tiles, {d} beams,{s} {d} in all, dmin {d:.3} nm", parts);
        const ch = if (r.waves) |*x| x else {
            try tiles.solve(self.gpa, g, near, 0, self.loss, lay, out, 0, self.cancel);
            return rep;
        };
        const n = @as(u64, count) * self.lat.sites;
        var two = g.storage(2 * n * 4);
        defer g.release(&two);
        var top = g.storage(n * 4);
        defer g.release(&top);
        try tiles.solve(self.gpa, g, near, r.split, self.loss, lay, two, @intCast(n), self.cancel);
        try folded.solve(self.gpa, g, &r.job, ch, dir, count, top);
        const P = extern struct { n: u32, factor: f32 };
        const groups = Gpu.flat(@intCast((n + 127) / 128));
        g.dispatch(try g.pipeline("join", shaders.join, "join"), groups[0], groups[1], 1, &.{ g.uniform(0, std.mem.asBytes(&P{ .n = @intCast(n), .factor = @floatCast(1 / r.split) })), two.at(1), top.at(2), out.at(3) });
        g.submit();
        rep.kind = .split;
        rep.say("tiles, {d} beams,{s} {d} in all, dmin {d:.3} nm, the top {d:.1} nm by folded waves, {s}", parts ++ .{ r.L / r.split, folded.names[ch.index] });
        return rep;
    }

    /// The escape length says how fast a wave is lost over all, and the atoms' own absorption is a
    /// part of that. An electron that gives energy to a core level still comes back, and does not end
    /// its way since the last thermal collision: from there only the thermal part counts. If the
    /// atoms still take more than all, waves that run between them would grow without end: they are
    /// held at MOST of the whole.
    fn hold(self: *Crystal, med: optic.Medium, L: f64) void {
        for (self.thermal) |*t| {
            t.core = if (self.depth == .thermal) 0 else 1;
            t.share = 1;
        }
        var own: f64 = 0;
        for (self.lat.atoms) |x| own += x.occ * optic.factor(0, self.lat.kinds[x.kind], med.kv, &self.thermal[x.kind]).im;
        own *= 2 * L * med.pre / self.lat.volume;
        for (self.thermal) |*t| t.share = @min(1, MOST / own);
    }

    fn waves(self: *const Crystal, a: std.mem.Allocator, med: optic.Medium, L: f64) !folded.Job {
        const atoms = try a.alloc(optic.Folded, self.lat.kinds.len);
        for (self.lat.kinds, self.thermal, atoms) |k, *t, *x| x.* = try .init(self.gpa, k, med, t);
        return .{ .lat = &self.lat, .atoms = atoms, .med = med, .L = L, .dmin = self.dmin };
    }
};
