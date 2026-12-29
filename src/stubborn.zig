//! Which directions of a pattern made of tiles have to be solved again, and how (diffract.Crystal.again).
//!
//! The directions of a tile share its beams. One that meets its Bragg condition in a few pixels of it may not be
//! among them, and is folded in instead. With heavy atoms and long ways out these pixels come out far too
//! bright. Two signs give them away. A wave grows: `sound` in tiles.wgsl marks the direction, and its whole tile,
//! which is not to be trusted either, is solved again with half the `loss` (`sound`). Or a pixel sticks out of its
//! neighbors: it is solved alone, with the beams that are strongest there and more of them, and with less loss if
//! that is not enough. Of all its solutions the one stays that fits its neighbors best.
//!
//! Two ways of solving can differ by a fifth in how bright they make the whole pattern, several times its contrast.
//! So some directions that are fine are solved along, and the light is brought to the pattern's scale with them.
const std = @import("std");
const tiles = @import("tiles.zig");

/// A pixel sticks out when it is so many times the pattern's contrast away from the median of the 3 x 3 around it.
/// Where bands cross 1 pixel in 1,000 does so rightly. Below 2.5 nearly all are right, from 4 on nearly none.
const STICKS = 2.5;

const NONE = std.math.maxInt(u32);
/// no tile is larger
const EDGE = 8;

/// How a direction has been solved: in its tile, there with half the loss, alone, and alone with half the loss or none.
pub const Stage = enum(u8) {
    tile,
    calm,
    alone,
    half,
    none,

    pub const count = 5;

    pub fn loss(s: Stage) f32 {
        return switch (s) {
            .tile, .alone => 1,
            .calm, .half => 0.5,
            .none => 0,
        };
    }
};

/// The pattern as an image: each direction with its neighbors around it, and an edge without any.
const Image = struct {
    d: tiles.Directions,
    side: [2]u32,
    w: usize,
    /// of a map: rows between the hemispheres, and its first row and column
    south: usize = 0,
    lo: [2]i32 = @splat(std.math.maxInt(i32)),
    /// the light of all sites; below zero where it is marked, not a number where there is no direction
    x: []f32,
    which: []u32,

    fn init(a: std.mem.Allocator, d: tiles.Directions, side: [2]u32) !Image {
        const n = d.v.len;
        var m: Image = .{ .d = d, .side = side, .w = undefined, .x = undefined, .which = undefined };
        var h: usize = undefined;
        if (d.kij) |q| {
            var hi: [2]i32 = @splat(std.math.minInt(i32));
            var both = false;
            for (q) |p| {
                for (&m.lo, &hi, p[0..2]) |*l, *u, x| {
                    l.* = @min(l.*, x);
                    u.* = @max(u.*, x);
                }
                both = both or p[2] < 0;
            }
            m.south = @intCast(hi[0] - m.lo[0] + 1 + 2 * EDGE);
            m.w = @intCast(hi[1] - m.lo[1] + 1 + 2 * EDGE);
            h = if (both) 2 * m.south else m.south;
        } else {
            // one tile below the other
            if (d.per != side[0] * side[1]) m.side = .{ 1, 1 };
            m.w = m.side[1] + 2;
            h = (n + m.side[0] * m.side[1] - 1) / (m.side[0] * m.side[1]) * (m.side[0] + 1) + 1;
        }
        m.x = try a.alloc(f32, m.w * h);
        m.which = try a.alloc(u32, m.w * h);
        @memset(m.x, std.math.nan(f32));
        @memset(m.which, NONE);
        for (0..n) |k| m.which[m.place(k)] = @intCast(k);
        return m;
    }

    fn place(m: *const Image, k: usize) usize {
        if (m.d.kij) |q| {
            const p = q[k];
            return (@as(usize, @intFromBool(p[2] < 0)) * m.south + @as(usize, @intCast(p[0] - m.lo[0] + EDGE))) * m.w + @as(usize, @intCast(p[1] - m.lo[1] + EDGE));
        }
        const per = m.side[0] * m.side[1];
        return (k / per * (m.side[0] + 1) + 1 + k % per / m.side[1]) * m.w + 1 + k % per % m.side[1];
    }
    /// Where the tile of direction k begins.
    fn corner(m: *const Image, k: usize) usize {
        if (m.d.kij) |q| {
            const c = tiles.corner(q[k], m.side);
            return m.place(k) - @as(usize, @intCast(q[k][0] - c[0])) * m.w - @as(usize, @intCast(q[k][1] - c[1]));
        }
        return m.place(k - k % (m.side[0] * m.side[1]));
    }
    fn set(m: *Image, k: usize, own: []const f32) void {
        var s: f32 = 0;
        for (own) |y| s = if (y >= 0 and s >= 0) s + y else -1;
        m.x[m.place(k)] = if (std.math.isFinite(s)) s else -1;
    }

    /// By more than `most`?
    fn sticksOut(m: *const Image, k: usize, most: f32) bool {
        const at = m.place(k);
        const y = m.x[at];
        // (then at least four of the eight around it are that far away)
        var close: u32 = 0;
        for ([_]usize{ at - 1, at + 1, at - m.w, at + m.w, at - m.w - 1 }) |i| close += @intFromBool(@abs(m.x[i] - y) <= most);
        if (close == 5) return false;
        return @abs(y - (m.median(at, true) orelse return false)) > most;
    }
    /// The median of the 3 x 3 around a place, with it or without. Null when there are fewer than 4 with it.
    fn median(m: *const Image, at: usize, itself: bool) ?f32 {
        var near: [9]f32 = undefined;
        var n: usize = 0;
        for (0..3) |r| for (m.x[at + r * m.w - m.w - 1 ..][0..3], 0..) |z, c| {
            if (!(z >= 0) or (!itself and r == 1 and c == 1)) continue;
            var e = n;
            while (e > 0 and near[e - 1] > z) : (e -= 1) near[e] = near[e - 1];
            near[e] = z;
            n += 1;
        };
        return if (n + @intFromBool(!itself) >= 4) near[n / 2] else null;
    }
};

/// The directions to solve again, round by round, until none is left.
pub const Rounds = struct {
    a: std.mem.Allocator,
    image: Image,
    most: f32,
    stage: []Stage,
    start: Stage,
    /// to look at in this round, and whether it is done with
    todo: []u32,
    seen: []bool,
    /// to solve now, by stage; `calm` holds whole tiles
    next: [Stage.count]std.ArrayList(u32) = @splat(.empty),
    /// directions solved again so far
    count: usize = 0,

    /// `own`: the light of the directions `d` from every site, in tiles of `side`, or each solved `alone` already.
    pub fn init(a: std.mem.Allocator, d: tiles.Directions, side: [2]u32, alone: bool, own: []const f32, sites: usize) !Rounds {
        const n = d.v.len;
        var r: Rounds = .{ .a = a, .image = try .init(a, d, side), .most = 0, .stage = try a.alloc(Stage, n), .start = if (alone) .alone else .tile, .todo = try a.alloc(u32, n), .seen = try a.alloc(bool, n) };
        @memset(r.stage, r.start);
        @memset(r.seen, false);
        for (r.todo, 0..) |*o, k| {
            o.* = @intCast(k);
            r.image.set(k, own[k * sites ..][0..sites]);
        }
        // the contrast, without what is far off
        const every = @max(n / 2000, 1);
        const some = try a.alloc(f32, n / every + 1);
        var m: usize = 0;
        var i: usize = 0;
        while (i < n) : (i += every) {
            const y = r.image.x[r.image.place(i)];
            if (y < 0) continue;
            some[m] = y;
            m += 1;
        }
        std.mem.sort(f32, some[0..m], {}, std.sort.asc(f32));
        const high = if (m > 0) 6 * some[m / 2] else 0;
        var c: [3]f64 = .{ 1e-30, 0, 0 };
        for (r.image.x) |y| if (y >= 0) {
            const z: f64 = @min(y, high);
            c = .{ c[0] + 1, c[1] + z, c[2] + z * z };
        };
        const mean = c[1] / c[0];
        r.most = @floatCast(STICKS * @sqrt(@max(0, c[2] / c[0] - mean * mean)));
        return r;
    }

    /// Directions that are fine, about `want`, spread over the pattern. As whole tiles or not.
    pub fn healthy(r: *const Rounds, want: usize, whole: bool) ![]u32 {
        const m = &r.image;
        const n = r.stage.len;
        var some: std.ArrayList(u32) = .empty;
        const step = @max(n / (4 * want), 1);
        var k = step / 2;
        look: while (k < n and some.items.len < want) : (k += step) {
            // (every fourth, or the next one if that is not fine)
            if (some.items.len * 4 * step > k) continue;
            if (r.stage[k] != r.start or m.x[m.place(k)] < 0) continue;
            if (!whole) {
                try some.append(r.a, @intCast(k));
                continue;
            }
            const from = m.corner(k);
            for (0..m.side[0]) |i| for (m.which[from + i * m.w ..][0..m.side[1]], m.x[from + i * m.w ..][0..m.side[1]]) |j, x| {
                if (j == NONE) continue;
                if (r.stage[j] != r.start or x < 0 or std.mem.indexOfScalar(u32, some.items, j) != null) continue :look;
            };
            for (0..m.side[0]) |i| for (m.which[from + i * m.w ..][0..m.side[1]]) |j| if (j != NONE) try some.append(r.a, j);
        }
        return some.items;
    }

    /// The new light `new` of the directions `some`, to the scale of the pattern `own`: the directions `ref` are fine
    /// there, and `again` is their new light.
    pub fn scale(r: *Rounds, new: []f32, ref: []const u32, again: []const f32, own: []const f32, sites: usize) !void {
        const part = try r.a.alloc(f32, ref.len);
        for (0..sites) |s| {
            var n: usize = 0;
            for (ref, 0..) |k, i| {
                const x = again[i * sites + s];
                if (!(x > 0)) continue;
                part[n] = own[k * sites + s] / x;
                n += 1;
            }
            if (n < 8) continue;
            std.mem.sort(f32, part[0..n], {}, std.sort.asc(f32));
            const f = part[n / 2];
            if (!std.math.isFinite(f)) continue;
            var i = s;
            // (what is marked stays so)
            while (i < new.len) : (i += sites) new[i] *= f;
        }
    }

    /// The new light `new` of the directions `some`: into `own` where it is the better one.
    pub fn settle(r: *Rounds, some: []const u32, new: []const f32, own: []f32, sites: usize) !void {
        const m = &r.image;
        const old = try r.a.alloc(f32, some.len);
        const keep = try r.a.alloc(bool, some.len);
        for (some, old, 0..) |k, *o, i| {
            o.* = m.x[m.place(k)];
            m.set(k, new[i * sites ..][0..sites]);
        }
        for (some, old, keep) |k, o, *y| {
            const at = m.place(k);
            const x = m.x[at];
            y.* = o >= 0 and (x < 0 or if (m.median(at, false)) |z| @abs(o - z) < @abs(x - z) else false);
            // (two ways that agree: it is so bright, and that is all)
            if (r.stage[k] == .alone and o >= 0 and x >= 0 and @abs(x - o) < 0.5 * r.most) r.stage[k] = .none;
        }
        for (some, old, keep, 0..) |k, o, y, i| {
            if (y) m.x[m.place(k)] = o else @memcpy(own[k * sites ..][0..sites], new[i * sites ..][0..sites]);
        }
    }

    /// Fills `next`. False when nothing is left to do.
    pub fn find(r: *Rounds) !bool {
        const m = &r.image;
        for (&r.next) |*x| x.clearRetainingCapacity();
        for (r.todo) |k| {
            if (r.seen[k]) continue;
            const s = r.stage[k];
            if (m.x[m.place(k)] < 0) {
                if (s == .tile) {
                    const from = m.corner(k);
                    for (0..m.side[0]) |i| for (m.which[from + i * m.w ..][0..m.side[1]]) |j| {
                        if (j != NONE and !r.seen[j] and r.stage[j] == .tile) try r.put(j, .calm);
                    };
                } else if (s != .none) try r.put(k, @enumFromInt(@intFromEnum(s) + 1));
            } else if (s != .half and s != .none and m.sticksOut(k, r.most))
                try r.put(k, if (s == .alone) .half else .alone);
        }
        // the next time these and their neighbors
        var some: std.ArrayList(u32) = .empty;
        for (r.next) |x| try some.appendSlice(r.a, x.items);
        for (0..some.items.len) |e| {
            const at = m.place(some.items[e]);
            for (0..3) |i| for (m.which[at + i * m.w - m.w - 1 ..][0..3]) |j| {
                if (j == NONE or r.seen[j]) continue;
                r.seen[j] = true;
                try some.append(r.a, j);
            };
        }
        for (some.items) |k| r.seen[k] = false;
        r.todo = some.items;
        return some.items.len > 0;
    }
    fn put(r: *Rounds, k: u32, s: Stage) !void {
        if (r.stage[k] == .tile) r.count += 1;
        r.stage[k] = s;
        r.seen[k] = true;
        try r.next[@intFromEnum(s)].append(r.a, k);
    }
    /// The pixel of a direction, for tiles.Layout.
    pub fn pixel(r: *const Rounds, k: usize) [3]i32 {
        const m = &r.image;
        if (m.d.kij) |q| return q[k];
        const per = m.side[0] * m.side[1];
        // (when it is not known which are neighbors, far enough apart for tiles of their own)
        if (per == 1) return .{ @intCast(k * EDGE), 0, 1 };
        return .{ @intCast(k / per * m.side[0] + k % per / m.side[1]), @intCast(k % per % m.side[1]), 1 };
    }
};

test "stubborn directions are found" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // a map of 24 x 24 with soft bands, two sites
    var v: [576][4]f32 = undefined;
    var kij: [576][3]i32 = undefined;
    var own: [1152]f32 = undefined;
    for (0..576) |k| {
        kij[k] = .{ @as(i32, @intCast(k / 24)) - 12, @as(i32, @intCast(k % 24)) - 12, 1 };
        own[2 * k] = 1 + 0.3 * @sin(0.4 * @as(f32, @floatFromInt(k / 24)));
        own[2 * k + 1] = 1;
    }
    const good = own;
    // a hot pixel, two side by side, and one that is marked
    const at = [_]u32{ 5 * 24 + 7, 15 * 24 + 15, 15 * 24 + 16, 20 * 24 + 1 };
    for (at[0..3]) |k| own[2 * k] = 6;
    own[2 * at[3] + 1] = -1;
    var r: Rounds = try .init(a, .{ .v = &v, .kij = &kij }, .{ 4, 4 }, false, &own, 2);
    try std.testing.expect(try r.find());
    // the marked one with its tile, and three alone
    const calm = &r.next[@intFromEnum(Stage.calm)];
    const alone = &r.next[@intFromEnum(Stage.alone)];
    const half = &r.next[@intFromEnum(Stage.half)];
    try std.testing.expectEqual(16, calm.items.len);
    try std.testing.expect(std.mem.indexOfScalar(u32, calm.items, at[3]) != null);
    try std.testing.expectEqualSlices(u32, &.{ at[0], at[1], at[2] }, alone.items);
    // one of the tile comes out worse and is left as it was
    var new: [32]f32 = undefined;
    const worse = calm.items[2];
    try std.testing.expect(worse != at[3]);
    for (calm.items, 0..) |k, e| new[2 * e ..][0..2].* = if (k == worse) .{ 4, 1 } else good[2 * k ..][0..2].*;
    try r.settle(calm.items, new[0..32], &own, 2);
    try std.testing.expectEqual(good[2 * worse], own[2 * worse]);
    // one stays bright alone and gets the next step, but no more than that
    for (alone.items, 0..) |k, e| new[2 * e ..][0..2].* = if (k == at[0]) .{ 5, 1 } else good[2 * k ..][0..2].*;
    try r.settle(alone.items, new[0..6], &own, 2);
    try std.testing.expectEqual(5, own[2 * at[0]]);
    try std.testing.expect(try r.find());
    try std.testing.expectEqual(0, calm.items.len + alone.items.len);
    try std.testing.expectEqualSlices(u32, &.{at[0]}, half.items);
    try r.settle(half.items, good[2 * at[0] ..][0..2], &own, 2);
    try std.testing.expectEqualSlices(f32, &good, &own);
    try std.testing.expect(!try r.find());
    try std.testing.expectEqual(3 + 16, r.count);
    // tiles one after another; one that stays marked goes to the end
    for (&own, 0..) |*x, e| x.* = if (e / 2 == 100) -1 else 1 + 0.1 * @as(f32, @floatFromInt(e % 2));
    r = try .init(a, .{ .v = &v, .kij = null, .per = 16 }, .{ 4, 4 }, false, &own, 2);
    for ([_]usize{ 16, 1, 1, 1 }, 1..) |n, s| {
        try std.testing.expect(try r.find());
        try std.testing.expectEqual(n, r.next[s].items.len);
        for (r.next[s].items, 0..) |k, e| new[2 * e ..][0..2].* = own[2 * k ..][0..2].*;
        try r.settle(r.next[s].items, &new, &own, 2);
    }
    try std.testing.expect(!try r.find());
}
