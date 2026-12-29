//! The self-check of a simulation. Once a pattern's first energy bin is there to look at, a few of its directions are computed as the
//! level does it, in their tiles, and the most careful way, which shares nothing between directions. When the
//! two are too far apart the next finer way is tried. So a crystal that is harder than the ones the levels
//! were made for costs more time instead of giving a wrong pattern.
//!
//! The careful way can be wrong itself, for long ways out above all. So it is done twice, with 256 beams and 7
//! depth functions and with 192 and 6. How far these two are apart follows the true error of the first (rank
//! correlation 0.74 over 14 crystals integrated with all beams, most of them within a factor of 2).
//!
//! It is made of tiles, which are not good for short ways out. There the levels use folded waves, and these
//! are closer to the truth than what they are compared with: the error found is an upper bound, and only a
//! breakdown (far off, while the two careful ones agree) is taken seriously. That has not been seen yet, so
//! these patterns are checked last, and what is shown does not wait for it.
const std = @import("std");
const engine_mod = @import("engine.zig");
const diffract = @import("diffract.zig");
const tiles = @import("tiles.zig");
const kgrid = @import("sim/kgrid.zig");
const lambert = @import("lambert.zig");
const Gpu = @import("gpu/gpu.zig").Gpu;

const Rung = diffract.Rung;

/// Directions looked at. From one choice of them to another the error then moves by about 6 %, seldom by 20.
const LOOK: usize = 512;

/// The same for the highest level, which takes milliseconds for a direction.
const FEW: usize = 128;

/// The largest error (rms difference over the pattern's contrast) that a level lets pass.
pub fn allowed(l: @import("settings.zig").Level) f64 {
    return switch (l) {
        .fast => 0.3,
        .standard => 0.2,
        .accurate => 0.15,
        .highest => 0.05,
    };
}

pub const Result = struct {
    rung: Rung,
    /// the error of that way, of the level asked for, and how unsure both are
    off: f64,
    off_asked: f64,
    doubt: f64,
    /// folded waves: the error is at most that
    bound: bool = false,
};

/// Folded waves that are this far off, and more than AGREE times as far as the careful ones are from each other, are broken.
const BROKEN = 0.5;
const AGREE = 3;
/// When the careful ones are this far apart, neither is worth anything, and a finer way only costs time.
const BLIND = 0.7;
/// nm³
const LARGE = 0.7;

/// The two careful ways for an energy bin. They can be had, and their kernels compiled, while the graphics card has other work.
pub const Ways = struct {
    careful: diffract.Ready,
    other: diffract.Ready,
    own: bool,
    /// the kernels that had to be compiled for them
    arena: std.heap.ArenaAllocator,
    want: Gpu.Wanted,

    pub fn init(e: *engine_mod.Engine, x: *diffract.Crystal, kv: f64, L: f64) !Ways {
        if (e.set.level == .highest) {
            // (all beams: only more of the same is better)
            var more = try x.ready(kv, L, .beyond, .beams);
            if (more.all != null) {
                errdefer more.deinit();
                var w: Ways = .{ .careful = more, .other = more, .own = false, .arena = .init(e.gpa), .want = undefined };
                errdefer w.arena.deinit();
                w.want = .{ .a = w.arena.allocator() };
                return w;
            }
            // (a cell too large for them: tiles do it, and are compared as at the other levels)
            more.deinit();
        }
        var careful = try x.ready(kv, L, .careful, .tiles);
        errdefer careful.deinit();
        // (made of the same tables. When these have no room for all beams they should have, the other one gets fewer
        // still: then it shows in how far the two are apart)
        const own = !careful.near.?.ample;
        var w: Ways = .{ .careful = careful, .other = if (own) try x.ready(kv, L, .other, .tiles) else careful, .own = own, .arena = .init(e.gpa), .want = undefined };
        errdefer w.arena.deinit();
        if (!own) w.other.near.?.plan = tiles.plans.other;
        // (an allocator of the arena keeps its address: it is used here only)
        w.want = .{ .a = w.arena.allocator() };
        for ([_]*const diffract.Ready{ &w.careful, &w.other }) |r| try diffract.Crystal.kernels(&e.g, &w.want, r);
        try e.g.compile(&w.want);
        return w;
    }
    pub fn deinit(w: *Ways) void {
        w.arena.deinit();
        w.careful.deinit();
        if (w.own) w.other.deinit();
    }
};

/// `first`: the energy bin made ready as the level does it; its directions with these weights are the pattern.
pub fn run(e: *engine_mod.Engine, x: *diffract.Crystal, ways: *const Ways, first: *const diffract.Ready, grid: *const kgrid.Grid, scale: []const f64, weight: []const f32, kv: f64, L: f64) !Result {
    var arena: std.heap.ArenaAllocator = .init(e.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    // the same directions every time
    var random: std.Random.DefaultPrng = .init(7);
    const picks = try a.alloc(usize, @min(if (first.all != null) FEW else LOOK, grid.kij.len));
    for (picks) |*p| p.* = random.random().uintLessThan(u32, @intCast(grid.kij.len));

    const asked: Rung = .of(e.set.level);
    const most = allowed(e.set.level);
    const careful = &ways.careful;
    const s: Sample = .{ .e = e, .a = a, .x = x, .grid = grid, .scale = scale, .weight = weight, .picks = picks };
    const best = try s.light(careful);
    if (first.all) |*all| if (careful.all != null) {
        // all beams: against the same with a third more products. What planes beyond the last beam would do comes on top
        const use = try a.alloc(bool, picks.len);
        agree(best, best, use);
        const left = apart(try s.light(first), best, use);
        const missed = if (e.set.dmin > 0) all.missed else @min(all.missed, 0.1);
        const off = std.math.hypot(left, missed);
        // (with the most products, the error with fewer is a bound)
        const res: Result = .{ .rung = if (left > most) .beyond else asked, .off = off, .off_asked = off, .doubt = @max(left, 0.01), .bound = left > most };
        e.events.log("self-check: {s} is {d:.1} % off on {d} directions: {d:.1} % for more products, {d:.1} % for planes left out{s}", .{ @tagName(asked), 100 * off, picks.len, 100 * left, 100 * missed, if (left > most) ". So with more products" else "" });
        return res;
    };
    const second = try s.light(&ways.other);
    const use = try a.alloc(bool, picks.len);
    agree(best, second, use);
    var res: Result = .{ .rung = asked, .off = apart(try s.light(first), best, use), .off_asked = 0, .doubt = apart(second, best, use), .bound = first.near == null };
    res.off_asked = res.off;
    // (in a large cell the finest way takes 25 µs a direction and more, for little)
    const last: Rung = if (x.lat.volume > LARGE) .finer else .finest;
    // folded waves: broken, or not
    if (res.bound) {
        res.bound = res.off < BROKEN or res.off < AGREE * res.doubt;
    } else while (res.off > most and asked != .highest and res.rung != last and res.doubt < BLIND) {
        // finer, until it is close enough or folded waves take over
        res.rung = @enumFromInt(@intFromEnum(res.rung) + 1);
        const way: diffract.Way = .of(res.rung, e.set.solver);
        var r = try x.ready(kv, L, way.rung, way.solver);
        defer r.deinit();
        // (these are better than what they would be compared with: the error so far is a bound)
        if (r.near == null) {
            res.bound = true;
            break;
        }
        const now = apart(try s.light(&r), best, use);
        // (what planes left out by `dmin` do not give, no finer way gives either)
        if (e.set.dmin > 0 and now > 0.9 * res.off) {
            res.rung = @enumFromInt(@intFromEnum(res.rung) - 1);
            break;
        }
        res.off = now;
    }
    // what none of them can see: beams beyond the table
    const missed = careful.near.?.missed;
    if (!res.bound and missed > 0) {
        res.off = std.math.hypot(res.off, missed);
        res.off_asked = std.math.hypot(res.off_asked, missed);
        if (missed > 0.02) e.events.log("self-check: beams beyond the table would move the pattern by {d:.0} %, counted in", .{100 * missed});
    }
    if (res.rung == asked)
        e.events.log("self-check: {s} is {s}{d:.0} % off on {d} directions, give or take {d:.0} %", .{ @tagName(asked), if (res.bound) "at most " else "", 100 * res.off, picks.len, 100 * res.doubt })
    else
        e.events.log("self-check: {s} is {d:.0} % off on {d} directions, more than {d:.0} %: {s} instead, {d:.0} %, give or take {d:.0} %", .{ @tagName(asked), 100 * res.off_asked, picks.len, 100 * most, @tagName(res.rung), 100 * res.off, 100 * res.doubt });
    return res;
}

const Sample = struct {
    e: *engine_mod.Engine,
    a: std.mem.Allocator,
    x: *diffract.Crystal,
    grid: *const kgrid.Grid,
    scale: []const f64,
    weight: []const f32,
    /// the directions, as numbers of the grid
    picks: []const usize,

    /// The light of all sites together, as the pattern adds them, each direction computed in its tile.
    fn light(self: *const Sample, r: *const diffract.Ready) ![]f64 {
        const e = self.e;
        if (e.cancel.get()) return error.Cancelled;
        const grid = self.grid;
        const side: [2]u32 = if (r.near) |*n| n.plan.side else .{ 1, 1 };
        const per = side[0] * side[1];
        const n = self.picks.len * per;
        const ns = self.scale.len;
        const v = try self.a.alloc([4]f32, n);
        const mine = try self.a.alloc(usize, self.picks.len);
        const hw: i32 = @intCast(grid.halfw);
        for (self.picks, mine, 0..) |k, *m, i| {
            // the pixels of its tile, numbered as tiles.Layout does
            const p = grid.kij[k];
            const c = tiles.corner(p, side);
            m.* = i * per + @as(usize, @intCast(p[0] - c[0])) * side[1] + @as(usize, @intCast(p[1] - c[1]));
            for (0..side[0]) |j| for (0..side[1]) |l| {
                const q = [2]i32{ std.math.clamp(c[0] + @as(i32, @intCast(j)), -hw, hw), std.math.clamp(c[1] + @as(i32, @intCast(l)), -hw, hw) };
                const d = lambert.squareToSphere(@as(f64, @floatFromInt(q[0])) / @as(f64, @floatFromInt(hw)), @as(f64, @floatFromInt(q[1])) / @as(f64, @floatFromInt(hw)), p[2] < 0);
                v[i * per + j * side[1] + l] = .{ @floatCast(d[0]), @floatCast(d[1]), @floatCast(d[2]), 0 };
            };
        }
        var dir = e.g.storage(n * 16);
        defer e.g.release(&dir);
        var out = e.g.storage(n * ns * 4);
        defer e.g.release(&out);
        e.g.writeSlice(dir, 0, [4]f32, v);
        var layout: ?tiles.Layout = null;
        defer if (layout) |*l| l.deinit(e.gpa);
        const d: tiles.Directions = .{ .v = v, .kij = null, .per = per };
        _ = try self.x.run(&e.g, r, &layout, d, dir, out);
        const own = try self.a.alloc(f32, n * ns);
        e.g.read(out, 0, std.mem.sliceAsBytes(own));
        try e.g.wait();
        if (diffract.dark(own, ns) > 0 and e.g.retreat()) _ = try self.x.over(&e.g, r, &layout, d, dir, out, own);
        _ = try self.x.again(&e.g, r, d, own);
        const y = try self.a.alloc(f64, self.picks.len);
        for (y, mine) |*o, k| {
            o.* = 0;
            for (self.scale, self.weight, own[k * ns ..][0..ns]) |f, w, z| o.* += @as(f64, z) * f * w;
        }
        return y;
    }
};

/// One direction in so many is left out, those where the careful ways differ most: with heavy atoms one of them now and then
/// loses its digits in a single direction, which would drown all others.
const ODD = 50;

/// The directions to go by: where neither careful way is lost, but for the odd ones where they differ most.
fn agree(x: []const f64, y: []const f64, use: []bool) void {
    const tx = typical(x);
    const ty = typical(y);
    for (x, y, use) |a, b, *u| u.* = fair(a, tx) and fair(b, ty);
    for (0..x.len / ODD) |_| {
        var worst: ?usize = null;
        var most: f64 = 0;
        for (x, y, use, 0..) |a, b, u, i| {
            const d = @abs(a / tx - b / ty);
            if (u and d > most) {
                most = d;
                worst = i;
            }
        }
        if (worst) |i| use[i] = false;
    }
}
/// Not lost: a pattern's brightest points are 3 to 5 times its median.
fn fair(x: f64, mid: f64) bool {
    return x >= 0 and x < 12 * mid;
}

/// The rms difference of two patterns over their contrast, each about its own mean, in the directions to `use`
/// that `x` has not lost (the pattern takes a neighbor's value there).
fn apart(x: []const f64, y: []const f64, use: []const bool) f64 {
    var n: f64 = 0;
    var sx: f64 = 0;
    var sy: f64 = 0;
    var xx: f64 = 0;
    var yy: f64 = 0;
    var xy: f64 = 0;
    const tx = typical(x);
    for (x, y, use) |a, b, u| {
        if (!u or !fair(a, tx)) continue;
        n += 1;
        sx += a;
        sy += b;
        xx += a * a;
        yy += b * b;
        xy += a * b;
    }
    const vx = xx - sx * sx / n;
    const vy = yy - sy * sy / n;
    // (too few left, or no contrast at all: nothing is known)
    if (!(n >= 16 and vx > 0 and vy > 0)) return 2;
    return @sqrt(@max(0, 2 - 2 * (xy - sx * sy / n) / @sqrt(vx * vy)));
}
fn typical(x: []const f64) f64 {
    var some: [LOOK]f64 = undefined;
    var n: usize = 0;
    for (x) |v| if (v >= 0 and std.math.isFinite(v)) {
        some[n] = v;
        n += 1;
    };
    std.mem.sort(f64, some[0..n], {}, std.sort.asc(f64));
    return if (n > 0) some[n / 2] else 0;
}

test "how far two patterns are apart" {
    var x: [100]f64 = undefined;
    var y: [100]f64 = undefined;
    var use: [100]bool = undefined;
    for (&x, &y, 0..) |*a, *b, i| {
        a.* = 2 + @sin(@as(f64, @floatFromInt(i)));
        b.* = 5 * a.*;
    }
    agree(&x, &y, &use);
    try std.testing.expectApproxEqAbs(0, apart(&x, &y, &use), 1e-6);
    // lost directions do not count, nor a few that are only odd
    y[3] = std.math.nan(f64);
    x[7] = 1e9;
    y[20] *= 4;
    agree(&x, &y, &use);
    try std.testing.expect(!use[3] and !use[7] and !use[20]);
    try std.testing.expectApproxEqAbs(0, apart(&x, &y, &use), 1e-6);
    // an unrelated pattern does
    for (&y, 0..) |*b, i| b.* = 2 + @cos(@as(f64, @floatFromInt(i)));
    agree(&x, &y, &use);
    try std.testing.expectApproxEqAbs(@sqrt(2.0), apart(&x, &y, &use), 0.1);
}
