//! Tiles of near beams, the diffraction solver for long escape depths: neighboring directions share
//! the beams that are strong anywhere in their tile, the other near beams are folded into these once
//! per tile, and every direction then is a problem of M beams (shaders/tiles.wgsl).
//!
//! Here: the beams, the crystal's table of coupling and light, the tiles, and the schedule.
const std = @import("std");
const gpu = @import("gpu/gpu.zig");
const lattice = @import("sim/lattice.zig");
const optic = @import("sim/optic.zig");
const shaders = @import("shaders");
const Flag = @import("cancellation.zig").Flag;

const Gpu = gpu.Gpu;
const Buf = gpu.Buf;
const PI = std.math.pi;
const NEAR = 2048;
/// weights beyond this many widths of the window count as none
const REACH = 3.0;
/// the window's floor, nm of path
const FLOOR = 0.1;
/// work spaces that the groups of directions share (with subgroups)
const SLOTS = 128;
/// last beam, 1/nm: at least, at most, and in between so that no more than MISSED is lost (lastBeam)
const CUT = [2]f64{ 1000.0 / 30.0, 1000.0 / 20.0 };
const MISSED = 0.04;
/// the most entries of the table of differences
pub const TABLE = 24_000_000;

pub const Plan = struct {
    /// a tile's pixels along the two axes of the map
    side: [2]u32,
    /// beams solved per direction
    m: u32,
    /// products spent on each depth function
    steps: []const u32,
    /// near beams up to a rank, and into how many of the strongest they are folded
    fold: []const [2]u32,
    /// near beams on average, over the usual number
    wide: f64 = 1,
    /// passes of folding whose beams' light in pairs counts, when the light comes from a matrix
    pairs: u32 = 1,
    /// how much of the room for them it uses when a cell is too large for that room
    room: f64 = 1,

    /// solves every direction by itself on purpose: the ways that the self-check measures with
    alone: bool = false,

    /// The same on a map of 2 halfw + 1 pixels a side, where a tile covers the angle it was made for, that of its pixels on
    /// 1001 x 1001. (On 201 x 201 a tile of 4 x 4 is five times as wide, and one set of beams does not do for it.)
    pub fn on(p: Plan, halfw: u32) Plan {
        var x = p;
        for (&x.side) |*s| {
            const most = 1.3 * @as(f64, @floatFromInt(s.* * halfw)) / 500;
            while (s.* > 1 and @as(f64, @floatFromInt(s.*)) > most) s.* /= 2;
        }
        return x;
    }

    pub fn products(p: *const Plan) u32 {
        var n: u32 = 0;
        for (p.steps) |x| n += x;
        return n;
    }
};
pub const plans = struct {
    pub const fast: Plan = .{ .side = .{ 8, 8 }, .m = 128, .steps = &.{ 5, 3, 1, 1, 1, 1 }, .fold = &.{ .{ 256, 128 }, .{ 600, 64 }, .{ 2048, 32 } }, .pairs = 2 };
    pub const standard: Plan = .{ .side = .{ 4, 4 }, .m = 192, .steps = &.{ 6, 3, 2, 2, 1, 1 }, .fold = &.{ .{ 400, 96 }, .{ 800, 32 }, .{ 2048, 16 } } };
    pub const accurate: Plan = .{ .side = .{ 2, 4 }, .m = 192, .steps = &.{ 6, 3, 2, 2, 1, 1 }, .fold = &.{ .{ 400, 128 }, .{ 800, 64 }, .{ 2048, 32 } }, .wide = 1.5 };
    /// For crystals too hard for the levels: more beams and one more depth function. About 5 and 10 µs a direction.
    pub const finer: Plan = .{ .side = .{ 2, 4 }, .m = 256, .steps = &.{ 8, 5, 3, 2, 2, 1, 1 }, .fold = accurate.fold, .wide = 1.5 };
    pub const finest = sized(finer, .{ 2, 2 });
    /// Every direction by itself, 80 µs: what the self-check (check.zig) holds the others against, and what it
    /// holds that against. (With 30 products instead of 22 it is no closer to the truth, and nickel loses its
    /// digits in one direction of a thousand.)
    pub const careful: Plan = .{ .side = .{ 1, 1 }, .m = 256, .steps = finer.steps, .fold = &.{ .{ 800, 192 }, .{ 2048, 96 } }, .wide = 1.5, .alone = true };
    pub const other = blk: {
        var x = sized(accurate, .{ 1, 1 });
        x.alone = true;
        x.room = 0.6;
        break :blk x;
    };
    fn sized(p: Plan, side: [2]u32) Plan {
        var x = p;
        x.side = side;
        return x;
    }
};

/// How many threads work on the directions of a group: `px` directions at once, each by a subgroup
/// of `sg` threads (0: no subgroups, tiles.wgsl's own way with M threads and 8 directions).
pub const Shape = struct {
    sg: u32 = 0,
    px: u32 = 8,
    /// sums a thread of `fold` keeps in registers, and the bytes a group may share
    sums: u32 = 32,
    memory: u32 = 16384,

    /// rows of the matrix per step of a product
    const ROWS = 64;

    pub fn of(g: *Gpu, plan: Plan) Shape {
        const NF: u32 = @intCast(plan.steps.len);
        const sg = g.subgroup();
        // (without subgroups a group's vectors are all in workgroup memory)
        const plain: Shape = .{ .px = if (plan.m > 192) 4 else 8 };
        if (sg < 16 or sg > 64 or g.lim.max_storage_per_stage < 6) return plain;
        for ([_]u32{ 16, 8, 4 }) |px| {
            const threads = px * sg;
            const bytes = px * @max(plan.m, 2 * (4 * NF * NF + NF)) * 4 + 2 * px * ROWS * 4 + px * (plan.products() + 1) * 8 + plan.m * 8 + 16;
            if (threads >= 128 and threads <= @min(g.lim.max_invocations, 512) and bytes <= g.lim.max_workgroup_storage) return .{ .sg = sg, .px = px, .sums = 64, .memory = g.lim.max_workgroup_storage };
        }
        return plain;
    }
};

/// How `fold` splits its work: a thread holds `rows` rows and O / 16 columns, and `q` beams come between two barriers.
const Fold = struct {
    rows: u32 = 1,
    q: u32,

    fn of(O: u32, shape: Shape) Fold {
        // rows of the light to plan for: spots of ten atoms take 64, a matrix 192. The weakest beams, that go into 16,
        // take time only in large cells, which have a matrix
        const usual: u32 = if (O == 16) 192 else 64;
        const SC = O / 16;
        const most: u32 = if (O == 192) 8 else if (O == 96 or O == 48) 16 else 1024 / O;
        var best: Fold = .{ .q = most };
        var least: u32 = 1 << 30;
        var q = most;
        while (q >= 8 and q * O % 256 == 0) : (q /= 2) {
            for (1..shape.sums / SC + 1) |i| {
                const r: u32 = @intCast(i);
                if (q * (16 * r + O) * 8 + O * 4 + 16 > shape.memory) break;
                // (passes, each with its look-ups; then rows for nothing)
                const passes = (O + usual + 16 * r - 1) / (16 * r);
                const cost = passes * 1024 + 16 * r * passes;
                if (cost < least) {
                    least = cost;
                    best = .{ .rows = r, .q = q };
                }
            }
        }
        return best;
    }
};

const Par = extern struct {
    k: f32,
    s: f32,
    reach: f32 = REACH,
    mean: f32,
    a: f32,
    down: f32 = 0,
    G: f32,
    dq: f32 = optic.TDQ,
    v0: [2]f32,
    beams: u32,
    zero: u32,
    m: [3]i32,
    mid: i32,
    size: u32,
    atoms: u32,
    part_to: u32 = 0,
    rows: u32,
    r: [3][4]f32,
    start: u32 = 0,
    stop: u32 = 0,
    first: u32 = 0,
    nq: u32 = optic.TQ,
    sites: u32,
    /// in the buffer of the matrices: the site of each spot
    site_at: u32 = 0,
    /// one matrix for the light: is what pairs of this pass's folded beams give added, and the rows it takes meanwhile
    pairs: u32 = 0,
    spare: u32 = 0,
    /// how much folding keeps of what the atoms absorb between two beams (`sound` in tiles.wgsl)
    loss: f32 = 1,
    /// room for near beams in a tile's list, and the length of the list
    nears: u32 = NEAR,
    stride: u32 = 0,
    /// rows of the light's matrix, before those of the spots
    lit: u32 = 0,
    /// rows of the light that this pass of folding is for, and where its table begins
    upto: u32 = 0,
    lamp_at: u32 = 0,
    /// beams that are solved (M of `solve`)
    keep: u32 = 0,
    pad: u32 = 0,
};
const Place = extern struct { x: [3]f32, occ: f32, kind: u32, light: f32, all: f32, pad: u32 = 0 };
const Spot = extern struct { x: [3]f32 = @splat(0), amp: f32 = 0, off: [2]f32 = @splat(0), site: u32, pad: u32 = 0 };

/// Where an atom's light starts: a spot at its center and spots on circles around it, across the
/// direction. Seen along two beams the light has the weight c(q), q the beams' distance, a curve that
/// the thermal motion makes fall off: nearly a Gaussian. The spots give
///     sum of the shares × J0(2π radius q).
/// Circles and shares are first those of the quadrature that is exact for a Gaussian times a polynomial
/// (Gauss-Radau-Laguerre, one point at the center); then the width and the shares are fitted to c.
const Halo = struct {
    circles: u32,
    middle: f64 = 1,
    radius: [3]f64 = @splat(0),
    share: [3]f64 = @splat(0),
    /// root of the mean squared distance from c, over that of c from 0: an atom that moves far has little
    /// contrast, and the same distance would spoil more of it
    miss: f64 = std.math.inf(f64),

    /// the circles' radii over the width (one axis), for 1, 2 and 3 of them, and their spots
    const radii = [3][3]f64{ .{ 2, 0, 0 }, .{ 1.5925, 3.0764, 0 }, .{ 1.3681, 2.5712, 3.9392 } };
    const spots = [3][3]u32{ .{ 6, 0, 0 }, .{ 6, 6, 0 }, .{ 6, 12, 6 } };
    /// The misfit allowed, over the root of the atomic number: heavy atoms draw the wave in and see more of the
    /// curve. It decides how far a site's pattern is off: over 545 sites of random crystals of the library the
    /// two go together (rank correlation 0.91), and at this limit it is 0.03 of the contrast.
    const allowed = 0.2;

    /// The fewest circles that are good enough for an atom of this kind, or else the closest.
    fn of(curve: []const f64, z: u32) Halo {
        var best = fit(curve, 1);
        for (2..4) |n| {
            if (best.miss * @sqrt(@as(f64, @floatFromInt(@max(z, 8)))) < allowed) break;
            const h = fit(curve, @intCast(n));
            if (h.miss < best.miss) best = h;
        }
        return best;
    }
    fn fit(curve: []const f64, circles: u32) Halo {
        var best: Halo = .{ .circles = circles };
        var width: f64 = 0.0015;
        while (width < 0.2) : (width *= 1.05) {
            // least squares for the shares, over the differences q of strong beams
            var A: [3][4]f64 = @splat(@splat(0));
            var yy: f64 = 0;
            var all: f64 = 0;
            var i: usize = 2;
            while (i < 300) : (i += 3) {
                const q = @as(f64, @floatFromInt(i)) * optic.TDQ;
                const w = q * @exp(-q * q / 625);
                const y = curve[i] / curve[0] - 1;
                var x: [4]f64 = undefined;
                for (0..circles) |j| x[j] = bessel(2 * PI * radii[circles - 1][j] * width * q) - 1;
                for (0..circles) |j| {
                    for (0..circles) |k| A[j][k] += w * x[j] * x[k];
                    A[j][3] += w * x[j] * y;
                }
                yy += w * y * y;
                all += w * (1 + y) * (1 + y);
            }
            const right = [3]f64{ A[0][3], A[1][3], A[2][3] };
            for (0..circles) |j| {
                const v = 1 / A[j][j];
                for (&A[j]) |*c| c.* *= v;
                for (0..circles) |k| if (k != j) {
                    const v2 = A[k][j];
                    for (&A[k], A[j]) |*c, d| c.* -= v2 * d;
                };
            }
            var h: Halo = .{ .circles = circles };
            var miss = yy;
            var fair = true;
            for (0..circles) |j| {
                h.share[j] = A[j][3];
                h.radius[j] = radii[circles - 1][j] * width;
                h.middle -= A[j][3];
                miss -= A[j][3] * right[j];
                fair = fair and A[j][3] >= 0;
            }
            h.miss = @sqrt(@max(miss, 0) / all);
            if (fair and h.middle >= 0 and h.miss < best.miss) best = h;
        }
        return best;
    }
    /// J0 (Abramowitz and Stegun 9.4.1 and 9.4.3, to 1e-7)
    fn bessel(x: f64) f64 {
        if (x < 3) {
            const t = x * x / 9;
            return 1 + t * (-2.2499997 + t * (1.2656208 + t * (-0.3163866 + t * (0.0444479 + t * (-0.0039444 + t * 0.0002100)))));
        }
        const t = 3 / x;
        const f = 0.79788456 + t * (-0.00000077 + t * (-0.00552740 + t * (-0.00009512 + t * (0.00137237 + t * (-0.00072805 + t * 0.00013558)))));
        const p = x - 0.78539816 + t * (-0.04166397 + t * (-0.00003954 + t * (0.00262573 + t * (-0.00054125 + t * (-0.00029333 + t * 0.00013558)))));
        return f * @cos(p) / @sqrt(x);
    }
};

/// Directions and which of them are neighbors.
pub const Directions = struct {
    v: []const [4]f32,
    /// pixels (row, column, hemisphere) of a map, or null: every `per` in a row are a tile
    kij: ?[]const [3]i32,
    per: u32 = 1,
};

/// The first pixel (row, column) of the tile that a pixel of a map is in.
pub fn corner(p: [3]i32, side: [2]u32) [2]i32 {
    var c: [2]i32 = undefined;
    for (&c, side, p[0..2]) |*o, s, x| o.* = @divFloor(x + 4000, @as(i32, @intCast(s))) * @as(i32, @intCast(s)) - 4000;
    return c;
}

/// The tiles: center and radius of each, and the directions in groups of `px` with their tile.
pub const Layout = struct {
    side: [2]u32,
    px: u32,
    tiles: [][4]f32,
    /// groups of 2 + px: (directions, tile, -, -), then the tile, then the directions with their number
    jobs: [][4]f32,
    /// per tile its first group; one more at the end
    first: []u32,

    pub fn deinit(self: *Layout, gpa: std.mem.Allocator) void {
        gpa.free(self.tiles);
        gpa.free(self.jobs);
        gpa.free(self.first);
    }

    pub fn init(gpa: std.mem.Allocator, d: Directions, side: [2]u32, px: u32) !Layout {
        const n = d.v.len;
        const Item = struct { key: u64, i: u32 };
        const items = try gpa.alloc(Item, n);
        defer gpa.free(items);
        for (items, 0..) |*x, i| {
            x.i = @intCast(i);
            x.key = if (d.kij) |p| blk: {
                const c = corner(p[i], side);
                const a: u64 = @intCast(c[0] + 4000);
                const b: u64 = @intCast(c[1] + 4000);
                break :blk (@as(u64, @intFromBool(p[i][2] < 0)) << 40) | (a << 20) | b;
            } else i / d.per;
        }
        std.mem.sort(Item, items, {}, struct {
            fn lt(_: void, a: Item, b: Item) bool {
                return if (a.key != b.key) a.key < b.key else a.i < b.i;
            }
        }.lt);
        var tiles: std.ArrayList([4]f32) = .empty;
        errdefer tiles.deinit(gpa);
        var jobs: std.ArrayList([4]f32) = .empty;
        errdefer jobs.deinit(gpa);
        var first: std.ArrayList(u32) = .empty;
        errdefer first.deinit(gpa);
        var at: usize = 0;
        while (at < n) {
            var end = at + 1;
            while (end < n and items[end].key == items[at].key) end += 1;
            var c: [3]f64 = .{ 0, 0, 0 };
            for (items[at..end]) |x| for (&c, d.v[x.i][0..3]) |*o, y| {
                o.* += y;
            };
            c = lattice.scale(1 / lattice.len(c), c);
            var far: f64 = 0;
            for (items[at..end]) |x| {
                const v = d.v[x.i];
                far = @max(far, lattice.len(lattice.sub(.{ v[0], v[1], v[2] }, c)));
            }
            const T: [4]f32 = .{ @floatCast(c[0]), @floatCast(c[1]), @floatCast(c[2]), @floatCast(far) };
            const id: u32 = @intCast(tiles.items.len);
            try tiles.append(gpa, T);
            try first.append(gpa, @intCast(jobs.items.len / (2 + px)));
            while (at < end) : (at = @min(at + px, end)) {
                const k = @min(px, end - at);
                try jobs.append(gpa, @bitCast([4]u32{ @intCast(k), id, 0, 0 }));
                try jobs.append(gpa, T);
                for (0..px) |p| {
                    const x = items[at + @min(p, k - 1)].i;
                    try jobs.append(gpa, .{ d.v[x][0], d.v[x][1], d.v[x][2], @bitCast(x) });
                }
            }
        }
        try first.append(gpa, @intCast(jobs.items.len / (2 + px)));
        return .{ .side = side, .px = px, .tiles = try tiles.toOwnedSlice(gpa), .jobs = try jobs.toOwnedSlice(gpa), .first = try first.toOwnedSlice(gpa) };
    }
};

/// What the graphics card needs of a crystal at a voltage and escape length.
pub const Prepared = struct {
    plan: Plan,
    sites: u32,
    par: Par,
    spots: []Spot,
    beam: [][4]f32,
    code: []i32,
    places: []Place,
    curve: [][4]f32,
    /// near beams of a tile, on average
    nears: u32 = 0,
    /// how far the beams that the table has no room for would move the pattern, over its contrast
    missed: f64 = 0,
    /// has every near beam that a cell of this size should have? (Else the window is narrower than it should be)
    ample: bool = true,

    /// with a matrix for the light of most atoms: the spots of the others, and each atom's light in the matrix
    bright: []Spot = &.{},
    dim: []Place = &.{},

    /// Is the light taken from one matrix for most atoms (tiles.wgsl), not all from spots? When the sites are not kept
    /// apart and there are many atoms. The ways that others are measured against keep to the spots, up to some 300 atoms.
    fn whole(x: *const Prepared, shape: Shape) bool {
        // (rows of the matrix cost about as much as those of spots, and it needs one more pass)
        const less = x.par.rows > x.bright.len + 2 * x.plan.m;
        return shape.sg > 0 and x.sites == 1 and (!x.plan.alone or x.par.rows > HUGE) and (use_matrix == .always or (use_matrix == .sensible and less));
    }
};

/// Near beams per nm³ of the cell, for large cells, and the most of them.
const far_beams = 1000.0;
const MOST_NEAR = 16384;

/// Use a matrix for the light: never, where it is less work, or wherever it can be (for tests).
pub var use_matrix: enum(u32) { never, sensible, always } = .sensible;

/// Sum of the squared shares of the light over the atoms in the matrix, times the cell's volume in nm³, at most.
const LEFT = 1.0 / 60.0;
/// The most rows of spots beside a matrix: a quarter of what all atoms would take, within these.
const BRIGHT = [2]usize{ 512, 1024 };
/// Rows of spots that are too many even for the few directions of the self-check.
const HUGE = 4096;
/// Work of one pass of folding on the graphics card (rows × beams folded into × beams folded): 50 ms on an RTX 5070.
/// A slow card must not take seconds, or the system takes it for hung.
const PASS = 3e10;

/// `a` keeps the result. `dmin`: the smallest spacing of planes, nm (0: chosen here). `table`: entries that the table of differences may have (8 bytes each, in one buffer).
pub fn prepare(gpa: std.mem.Allocator, a: std.mem.Allocator, lat: *const lattice.Lattice, thermal: []const optic.Thermal, med: optic.Medium, L: f64, plan: Plan, dmin: f64, table: u64) !Prepared {
    const nk = lat.kinds.len;
    const f = struct {
        fn f(x: anytype) f32 {
            return @floatCast(x);
        }
    }.f;

    // the beams, and the table's extent
    // (never so few beams that there are none left to fold)
    const fewest = std.math.cbrt(2.5 * @as(f64, @floatFromInt(plan.m)) * 3 / (4 * PI * lat.volume));
    const wanted = if (dmin > 0) @max(1 / dmin, fewest) else lastBeam(lat, thermal, med, L);
    var G = wanted;
    var m: [3]i32 = undefined;
    var size: u64 = 0;
    while (true) : (G *= 0.95) {
        size = 1;
        for (lat.P, &m) |p, *x| {
            x.* = @intFromFloat(@floor(lattice.len(p) * G + 1e-9));
            size *= @intCast(4 * x.* + 1);
        }
        if (size <= table) break;
    }
    // the atoms
    const v2 = try a.alloc(f64, nk);
    const t2 = try a.alloc(f64, nk);
    @memset(v2, 0);
    @memset(t2, 0);
    for (lat.atoms) |x| {
        v2[x.kind] += (x.occ / lat.volume) * (x.occ / lat.volume);
        t2[x.kind] += x.light * x.light;
    }
    // the near beams. With their number held at 1200 the window gets narrower as the cell grows; from about 1 nm³
    // on that costs more than it saves, and the number grows with the cell
    const nears = @min(plan.wide * @sqrt(med.kv / 20) * @max(@min(1200, 16000 * lat.volume), far_beams * lat.volume), plan.room * MOST_NEAR / 1.6);
    var at = try optic.Tiled.init(gpa, lat.kinds, thermal, v2, t2, med, L, FLOOR, nears / (2 * REACH * lat.volume), G);
    defer at.deinit();
    const curve = try a.alloc([4]f32, nk * optic.TQ);
    for (0..nk) |k| for (0..optic.TQ) |i| {
        curve[k * optic.TQ + i] = .{ f(at.coupling[k][i].re), f(at.coupling[k][i].im), f(at.light[k][i]), 0 };
    };
    var v0: optic.C = optic.zero;
    const places = try a.alloc(Place, lat.atoms.len);
    for (lat.atoms, places) |x, *p| {
        const w = x.occ / lat.volume;
        const F = optic.factor(0, lat.kinds[x.kind], med.kv, &thermal[x.kind]).scale(L * med.pre * w);
        v0 = v0.add(.{ .re = -F.im, .im = F.re });
        p.* = .{ .x = undefined, .occ = f(w), .kind = x.kind, .light = f(x.light), .all = f(x.light) };
        for (&p.x, lat.B) |*c, b| c.* = f(lattice.dot(x.x, b));
    }
    // the spots of the light, site by site
    const halo = try a.alloc(Halo, nk);
    for (halo, at.light, lat.kinds) |*h, c, k| h.* = .of(c, k.z);
    var spots: std.ArrayList(Spot) = .empty;
    for (0..lat.sites) |site| for (lat.atoms, places) |x, pl| if (x.into == site) {
        const h = halo[x.kind];
        const all = x.light * at.light[x.kind][0];
        try spots.append(a, .{ .x = pl.x, .amp = f(@sqrt(all * h.middle)), .site = @intCast(site) });
        for (0..h.circles) |c| {
            const n = Halo.spots[h.circles - 1][c];
            for (0..n) |i| {
                // (every other circle turned by half a step: their ripples cancel)
                const t = 2 * PI * (@as(f64, @floatFromInt(i)) + @as(f64, @floatFromInt(c % 2)) / 2) / @as(f64, @floatFromInt(n));
                try spots.append(a, .{ .x = pl.x, .amp = f(@sqrt(all * h.share[c] / @as(f64, @floatFromInt(n)))), .off = .{ f(h.radius[c] * @cos(t)), f(h.radius[c] * @sin(t)) }, .site = @intCast(site) });
            }
        }
    };
    while (spots.items.len % Shape.ROWS != 0) try spots.append(a, .{ .site = @intCast(lat.sites - 1) });
    // for a matrix of the light: it leaves out what pairs of folded beams have in common, which averages away when
    // many atoms share the light. So the brightest keep their spots, until the others are many enough, for the size of the
    // cell (over random crystals the loss follows this sum: below LEFT it is a percent or two)
    var bright: std.ArrayList(Spot) = .empty;
    const dim = try a.dupe(Place, places);
    if (lat.sites == 1) {
        const order = try a.alloc(u32, lat.atoms.len);
        var left: f64 = 0;
        for (order, lat.atoms, 0..) |*o, x, i| {
            o.* = @intCast(i);
            left += x.light * x.light;
        }
        std.mem.sort(u32, order, lat.atoms, struct {
            fn lt(atoms: []lattice.Atom, x: u32, y: u32) bool {
                return atoms[x].light > atoms[y].light;
            }
        }.lt);
        // (the spots of an atom are in a row, the atoms in their order)
        const first = try a.alloc(u32, lat.atoms.len + 1);
        first[0] = 0;
        for (lat.atoms, first[0..lat.atoms.len], first[1..]) |x, f0, *f1| {
            const h = halo[x.kind];
            var n: u32 = 1;
            for (0..h.circles) |c| n += Halo.spots[h.circles - 1][c];
            f1.* = f0 + n;
        }
        for (order) |i| {
            const mine = spots.items[first[i]..first[i + 1]];
            if (left * lat.volume < LEFT or bright.items.len + mine.len > std.math.clamp(spots.items.len / 4, BRIGHT[0], BRIGHT[1])) break;
            try bright.appendSlice(a, mine);
            dim[i].light = 0;
            left -= lat.atoms[i].light * lat.atoms[i].light;
        }
        while (bright.items.len % Shape.ROWS != 0) try bright.append(a, .{ .site = 0 });
    }
    var beam: std.ArrayList([4]f32) = .empty;
    var code: std.ArrayList(i32) = .empty;
    var zero: u32 = 0;
    {
        var i = -m[0];
        while (i <= m[0]) : (i += 1) {
            var j = -m[1];
            while (j <= m[1]) : (j += 1) {
                var l = -m[2];
                while (l <= m[2]) : (l += 1) {
                    const x = lattice.add(lattice.scale(@floatFromInt(i), lat.B[0]), lattice.add(lattice.scale(@floatFromInt(j), lat.B[1]), lattice.scale(@floatFromInt(l), lat.B[2])));
                    const q = lattice.len(x);
                    if (q >= G) continue;
                    if (i == 0 and j == 0 and l == 0) zero = @intCast(beam.items.len);
                    const y = @min(q / optic.TDQ, optic.TQ - 1.001);
                    const n: usize = @intFromFloat(y);
                    const w = at.window[n] + (y - @as(f64, @floatFromInt(n))) * (at.window[n + 1] - at.window[n]);
                    try beam.append(a, .{ f(x[0]), f(x[1]), f(x[2]), f(1 / w) });
                    try code.append(a, (i * (4 * m[1] + 1) + j) * (4 * m[2] + 1) + l);
                }
            }
        }
    }
    var p: Par = .{
        .k = f(med.k),
        .s = f(PI * L),
        .mean = f(-v0.re),
        .a = f(scale(strongest(lat, thermal, med, L), med.kv)),
        .G = f(G),
        .v0 = .{ f(v0.re), f(v0.im) },
        .beams = @intCast(beam.items.len),
        .zero = zero,
        .m = m,
        .mid = @intCast(size / 2),
        .size = @intCast(size),
        .atoms = @intCast(places.len),
        .rows = @intCast(spots.items.len),
        .sites = @intCast(lat.sites),
        .nears = if (far_beams * lat.volume > 1200) std.mem.alignForward(u32, @max(NEAR + 1, @as(u32, @intFromFloat(1.6 * nears))), 64) else NEAR,
        .r = undefined,
    };
    for (&p.r, lat.B) |*o, b| o.* = .{ f(b[0]), f(b[1]), f(b[2]), 0 };
    return .{ .plan = plan, .sites = @intCast(lat.sites), .par = p, .spots = spots.items, .beam = beam.items, .code = code.items, .places = places, .curve = curve, .nears = @intFromFloat(nears), .bright = bright.items, .dim = dim, .missed = if (dmin > 0 or G < wanted) beyond(lat, thermal, med, L, G, 10)[1] else 0, .ample = 1.6 * plan.wide * far_beams * lat.volume <= MOST_NEAR };
}

/// The light in the directions of `lay` from every site: out[direction · sites + site]. With
/// `split` > 1 also what comes from an escape length shorter by that factor (over the same total),
/// from out[part_to] on.
pub fn solve(gpa: std.mem.Allocator, g: *Gpu, x: *const Prepared, split: f64, loss: f32, lay: *const Layout, out: Buf, part_to: u32, cancel: ?*const Flag) !void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const plan = x.plan;
    const size = x.par.size;
    var p = x.par;
    p.down = if (split > 1) @floatCast((split - 1) / 2) else 0;
    p.part_to = part_to;
    p.loss = loss;

    // how much at once: the matrices of the tiles, the vectors of the directions
    const M = plan.m;
    const NF: u32 = @intCast(plan.steps.len);
    const all = plan.products();
    const shape: Shape = .of(g, plan);
    const whole = x.whole(shape);
    const spots = if (whole) x.bright else x.spots;
    if (whole) {
        p.lit = M;
        p.rows = M + @as(u32, @intCast(spots.len));
        var from = M;
        for (plan.fold, 0..) |to, i| if (to[0] > from) {
            if (i < plan.pairs) p.spare = @max(p.spare, ((to[0] - from) * to[1] + M - 1) / M);
            from = to[0];
        };
    }
    const PIX = lay.px;
    std.debug.assert(PIX == shape.px);
    const matrix = @as(u64, M + p.rows + p.spare) * M * 4;
    p.stride = 1 + M + p.nears;
    p.keep = M;
    var batch: u32 = @intCast(std.math.clamp(@min(((128 << 20) - @as(u64, p.rows) * 4) / matrix, (128 << 20) / (@as(u64, p.stride) * 16)), 1, 512));
    var most: f64 = 1;
    {
        var from = M;
        for (0..plan.fold.len + 1) |i| {
            const to: [2]u32 = if (i < plan.fold.len) plan.fold[i] else .{ p.nears, 16 };
            if (to[0] <= from) continue;
            const rows = to[1] + (if (whole and i == plan.fold.len) M else p.rows);
            most = @max(most, @as(f64, @floatFromInt(rows)) * @as(f64, @floatFromInt(to[1])) * @as(f64, @floatFromInt(to[0] - from)));
            from = to[0];
        }
    }
    batch = @max(1, @min(batch, @as(u32, @intFromFloat(@min(1e6, PASS * @min(1, g.piece / 50) / most)))));
    p.site_at = @intCast(batch * matrix / 4);
    const vectors = @as(u64, 2 * (all + NF)) * PIX * M * 4;
    const span = plan.side[0] * plan.side[1] / PIX;
    // (with subgroups the groups share a few slots)
    const slots: u32 = @intCast(@min((120 << 20) / vectors, @as(u64, batch) * @max(span, 1), @as(u64, if (shape.sg > 0) SLOTS else 1 << 20)));
    const groups = if (shape.sg > 0) batch * @max(span, 1) else slots;

    var b_beam = g.storage(x.beam.len * 16);
    var b_code = g.storage(x.code.len * 4);
    var b_atom = g.storage(x.places.len * @sizeOf(Place));
    var b_curve = g.storage(x.curve.len * 16);
    var b_tab = g.storage(@as(u64, size) * 8);
    var b_tile = g.storage(@as(u64, batch) * 16);
    var b_near = g.storage(@as(u64, batch) * p.stride * 16);
    var b_list = g.storage(@as(u64, batch) * 2 * NEAR * 8);
    var b_mat = g.storage(batch * matrix + @as(u64, p.rows) * 4);
    var b_spots = g.storage(@max(spots.len, 1) * @sizeOf(Spot));
    var b_job = g.storage(@as(u64, batch) * @max(span, 1) * (2 + PIX) * 16);
    var b_store = g.storage(vectors * slots);
    var b_lock = g.storage(SLOTS * 4);
    defer inline for (.{ &b_beam, &b_code, &b_atom, &b_curve, &b_tab, &b_tile, &b_near, &b_list, &b_mat, &b_spots, &b_job, &b_store, &b_lock }) |b| g.release(b);
    g.writeSlice(b_beam, 0, [4]f32, x.beam);
    g.writeSlice(b_code, 0, i32, x.code);
    g.writeSlice(b_atom, 0, Place, if (whole) x.dim else x.places);
    g.writeSlice(b_curve, 0, [4]f32, x.curve);
    if (spots.len > 0) g.writeSlice(b_spots, 0, Spot, spots);
    var b_lamp: Buf = g.storage(if (whole) @as(u64, size) * 8 else 16);
    defer g.release(&b_lamp);
    if (spots.len > 0) {
        const site = try a.alloc(u32, spots.len);
        for (site, spots) |*o, q| o.* = q.site;
        g.writeSlice(b_mat, p.site_at * 4, u32, site);
    }
    const uni = struct {
        fn of(gg: *Gpu, q: *const Par) gpu.Bind {
            return gg.uniform(0, std.mem.asBytes(q));
        }
    }.of;
    const d = Gpu.flat(@intCast((size + 127) / 128));
    const crystal = [_]gpu.Bind{ uni(g, &p), b_tab.at(12), b_atom.at(13), b_curve.at(14), b_lamp.at(15) };
    g.dispatch(try pipe(g, a, "table", plan, 16), d[0], d[1], 1, &crystal);

    const jobs_max = b_job.size / ((2 + PIX) * 16);
    var b0: u32 = 0;
    const n_tiles: u32 = @intCast(lay.tiles.len);
    while (b0 < n_tiles) {
        if (cancel) |c| if (c.get()) return error.Cancelled;
        var nb = @min(batch, n_tiles - b0);
        while (nb > 1 and lay.first[b0 + nb] - lay.first[b0] > jobs_max) nb -= 1;
        const j0 = lay.first[b0];
        const jn = lay.first[b0 + nb] - j0;
        if (jn > jobs_max) return error.TileTooLarge;
        g.writeSlice(b_tile, 0, [4]f32, lay.tiles[b0..][0..nb]);
        // (the groups with their tiles numbered from the batch's first)
        const js = try gpa.dupe([4]f32, lay.jobs[@as(usize, j0) * (2 + PIX) ..][0 .. @as(usize, jn) * (2 + PIX)]);
        defer gpa.free(js);
        for (0..jn) |i| {
            var h: [4]u32 = @bitCast(js[i * (2 + PIX)]);
            h[1] -= b0;
            js[i * (2 + PIX)] = @bitCast(h);
        }
        g.writeSlice(b_job, 0, [4]f32, js);
        g.dispatch(try pipe(g, a, "rank", plan, 16), nb, 1, 1, &.{ uni(g, &p), b_beam.at(1), b_code.at(2), b_tab.at(3), b_tile.at(4), b_near.at(5), b_list.at(15) });
        g.dispatch(try pipe(g, a, "raw", plan, 16), nb, 1, 1, &.{ uni(g, &p), b_tab.at(3), b_tile.at(4), b_near.at(6), b_mat.at(7), b_lamp.at(16), b_spots.at(17) });
        var from = M;
        for (0..plan.fold.len + 1) |i| {
            // (last those that were not put in order)
            const to: [2]u32 = if (i < plan.fold.len) plan.fold[i] else .{ p.nears, 16 };
            if (to[0] <= from) continue;
            p.start = from;
            p.stop = to[0];
            p.pairs = @intFromBool(whole and i < plan.pairs);
            // (of these the exact rows get nothing, and the matrix all of the light)
            const weak = whole and i == plan.fold.len;
            p.upto = if (weak) p.lit else p.rows;
            p.lamp_at = if (weak) size else 0;
            g.dispatch(try pipe(g, a, "fold", plan, to[1]), nb, 1, 1, &.{ uni(g, &p), b_tab.at(3), b_tile.at(4), b_near.at(6), b_mat.at(7), b_lamp.at(16), b_spots.at(17) });
            if (p.pairs > 0) g.dispatch(try pipe(g, a, "pair", plan, to[1]), nb, 1, 1, &.{ uni(g, &p), b_tab.at(3), b_near.at(6), b_mat.at(7) });
            from = to[0];
        }
        p.first = 0;
        while (p.first < jn) : (p.first += groups) {
            const binds = [_]gpu.Bind{ uni(g, &p), b_near.at(6), b_mat.at(8), b_job.at(9), b_store.at(10), out.at(11), b_lock.at(5) };
            g.dispatch(try pipe(g, a, "solve", plan, 16), @min(groups, jn - p.first), 1, 1, binds[0..if (shape.sg > 0) 7 else 6]);
        }
        g.submit();
        b0 += nb;
    }
}

/// Where the depth functions sit (`a` in tiles.wgsl): at the beat of the strongest waves. For very
/// long ways out a little more, or the solution loses its digits (silicon and diamond, 100 to 300 nm).
fn scale(beat: f64, kv: f64) f64 {
    return @max(1.2 * beat + 0.02 * beat * beat, @as(f64, if (kv > 7) 2 else 1.7));
}

/// How far out beams are needed, 1/nm. Beams past G count one by one, each near its own Bragg angle, where
/// it takes |V|² / (1 + w²) of the light (V its coupling and w its detuning, over the escape length).
/// Together they move the pattern by 1.23 √q of its contrast,
///     q = π volume / L ∫ from G of g Σ over atoms |V(g)|² / (1 − g² / 2k²) dg.
/// (The factor 1.23 is from patterns integrated with all beams; ten crystals, 5 to 20 kV, within 1.6
/// times.) Atoms that hardly move scatter far out: vanadium in VB needs 20 pm, most crystals 30 to 40.
pub fn lastBeam(lat: *const lattice.Lattice, thermal: []const optic.Thermal, med: optic.Medium, L: f64) f64 {
    return beyond(lat, thermal, med, L, CUT[0], MISSED)[0];
}
/// The same for all beams, one direction at a time: small cells go further out, where it costs little.
pub fn lastOfAll(lat: *const lattice.Lattice, thermal: []const optic.Thermal, med: optic.Medium, L: f64) f64 {
    const cheap = std.math.cbrt(CHEAP * 3 / (4 * PI * lat.volume));
    return @max(lastBeam(lat, thermal, med, L), @min(cheap, beyond(lat, thermal, med, L, CUT[0], 0.015)[0]));
}
/// beams
const CHEAP = 5000.0;

/// By how much the beams past G would move the pattern, over its contrast.
pub fn missing(lat: *const lattice.Lattice, thermal: []const optic.Thermal, med: optic.Medium, L: f64, G: f64) f64 {
    return beyond(lat, thermal, med, L, G, 10)[1];
}
/// Coming from far out: where the beams passed would move the pattern by `most` of its contrast, but no nearer than
/// `least` (1/nm), and by how much they would.
fn beyond(lat: *const lattice.Lattice, thermal: []const optic.Thermal, med: optic.Medium, L: f64, least: f64, most: f64) [2]f64 {
    const step = 0.25;
    var q: f64 = 0;
    var G: f64 = @min(120, med.k);
    // (atoms of a kind add up)
    var weight: [512]f64 = @splat(0);
    const few = lat.kinds.len <= weight.len;
    if (few) for (lat.atoms) |x| {
        weight[x.kind] += x.occ * x.occ;
    };
    while (G > least) : (G -= step) {
        var v2: f64 = 0;
        if (few) {
            for (lat.kinds, thermal, weight[0..lat.kinds.len]) |k, *t, w| v2 += w * optic.factor(G, k, med.kv, t).norm();
        } else for (lat.atoms) |x| v2 += x.occ * x.occ * optic.factor(G, lat.kinds[x.kind], med.kv, &thermal[x.kind]).norm();
        const u = L * med.pre / lat.volume;
        q += PI * lat.volume / L * G * v2 * u * u / (1 - G * G / (2 * med.k * med.k)) * step;
        if (1.23 * @sqrt(q) > most) break;
    }
    return .{ if (most < 1) std.math.clamp(G, CUT[0], CUT[1]) else G, 1.23 * @sqrt(q) };
}

/// The strongest coupling between two beams over the escape length. The depth functions change about
/// as fast as strong waves beat (`a` in tiles.wgsl).
pub fn strongest(lat: *const lattice.Lattice, thermal: []const optic.Thermal, med: optic.Medium, L: f64) f64 {
    // the first few hundred beams hold it
    const far = std.math.cbrt(400 * 3 / (4 * PI * lat.volume));
    var m: [3]i32 = undefined;
    for (lat.P, &m) |p, *x| x.* = @intFromFloat(@floor(lattice.len(p) * far));
    var top: f64 = 0;
    var i = -m[0];
    while (i <= m[0]) : (i += 1) {
        var j = -m[1];
        while (j <= m[1]) : (j += 1) {
            var l: i32 = 0;
            while (l <= m[2]) : (l += 1) {
                if (i == 0 and j == 0 and l == 0) continue;
                const g = lattice.add(lattice.scale(@floatFromInt(i), lat.B[0]), lattice.add(lattice.scale(@floatFromInt(j), lat.B[1]), lattice.scale(@floatFromInt(l), lat.B[2])));
                const q = lattice.len(g);
                if (q > far) continue;
                var v: optic.C = optic.zero;
                for (lat.atoms) |x| {
                    const phase = -2 * PI * lattice.dot(g, x.x);
                    v = v.add(optic.factor(q, lat.kinds[x.kind], med.kv, &thermal[x.kind]).mul(.{ .re = x.occ * @cos(phase), .im = x.occ * @sin(phase) }));
                }
                top = @max(top, v.norm());
            }
        }
    }
    return @sqrt(top) * L * med.pre / lat.volume;
}

/// Only `solve` depends on the plan, and the two that fold on O. (And all on whether there are subgroups.)
fn name(kb: []u8, entry: []const u8, plan: Plan, O: u32, shape: Shape) ![]const u8 {
    const plain = if (shape.sg > 0) "" else "/plain";
    if (std.mem.eql(u8, entry, "solve")) return std.fmt.bufPrint(kb, "tiles/solve@{d}/{d}/{d}{s}", .{ plan.m, plan.steps.len, plan.products(), plain });
    if (std.mem.eql(u8, entry, "fold") or std.mem.eql(u8, entry, "pair")) return std.fmt.bufPrint(kb, "tiles/{s}@{d}{s}", .{ entry, O, plain });
    return std.fmt.bufPrint(kb, "tiles/{s}{s}", .{ entry, plain });
}

/// The kernels `solve` is going to ask for.
pub fn kernels(g: *Gpu, want: *Gpu.Wanted, x: *const Prepared) !void {
    const shape: Shape = .of(g, x.plan);
    var from = x.plan.m;
    for ([_][]const u8{ "solve", "table", "rank", "raw" }) |entry| try ask(g, want, entry, x, 16, shape);
    for (x.plan.fold, 0..) |to, i| if (to[0] > from) {
        try ask(g, want, "fold", x, to[1], shape);
        if (x.whole(shape) and i < x.plan.pairs) try ask(g, want, "pair", x, to[1], shape);
        from = to[0];
    };
    if (x.par.nears > NEAR) try ask(g, want, "fold", x, 16, shape);
}
fn ask(g: *Gpu, want: *Gpu.Wanted, entry: []const u8, x: *const Prepared, O: u32, shape: Shape) !void {
    var kb: [96]u8 = undefined;
    const key = try name(&kb, entry, x.plan, O, shape);
    if (want.lacks(g, key)) try want.add(key, try source(want.a, x.plan, O, shape, std.mem.eql(u8, entry, "solve"), g.enableSubgroups()), entry);
}

fn pipe(g: *Gpu, a: std.mem.Allocator, comptime entry: []const u8, plan: Plan, O: u32) !u32 {
    var kb: [96]u8 = undefined;
    const shape: Shape = .of(g, plan);
    const key = try name(&kb, entry, plan, O, shape);
    if (g.pipes.get(key)) |p| return p;
    return g.pipeline(key, try source(a, plan, O, shape, comptime std.mem.eql(u8, entry, "solve"), g.enableSubgroups()), entry);
}

/// The kernels' text: `solve` for a plan, or all the others, folding into O beams.
pub fn source(a: std.mem.Allocator, plan: Plan, O: u32, shape: Shape, solves: bool, head: []const u8) ![]u8 {
    var w: std.Io.Writer.Allocating = .init(a);
    const o = &w.writer;
    const all = plan.products();
    const NF = plan.steps.len;
    const sub = solves and shape.sg > 0;
    if (sub) try o.writeAll(head);
    // (nothing of the plan in the text of the others)
    const PIX = if (solves) shape.px else 8;
    try o.print("const PX = {d}u;\nconst JOB = {d}u;\nconst BY_ROWS = {};\n", .{ PIX, PIX + 2, shape.sg > 0 });
    if (!solves) try o.writeAll("const NF = 1u;\nconst ALL = 1u;\n");
    if (solves) try o.print("const M = {d}u;\nconst NF = {d}u;\nconst ALL = {d}u;\nconst STEPS = array<u32, {d}>(", .{ plan.m, NF, all, NF });
    if (solves) for (plan.steps) |x| try o.print("{d}u, ", .{x});
    if (solves) try o.writeAll(");\n");
    const fold: Fold = .of(O, shape);
    const SR = fold.rows;
    const SC = O / 16;
    const Q = fold.q;
    try o.print("const O = {d}u;\nconst Q = {d}u;\n", .{ O, Q });
    try o.print("const SR = {d}u;\nconst SC = {d}u;\n", .{ SR, SC });
    const J = if (sub) plan.m / shape.sg else 0;
    if (sub) try o.print("const SG = {d}u;\nconst ROWS = {d}u;\nconst SLOTS = {d}u;\n", .{ shape.sg, Shape.ROWS, SLOTS });
    // the head of the text, and then the directions or everything before them
    const k = std.mem.indexOf(u8, shaders.tiles, "//#kernels").?;
    const d = std.mem.indexOf(u8, shaders.tiles, "//#solve").?;
    const text = try std.mem.concat(a, u8, &.{ shaders.tiles[0..k], if (sub) shaders.tiles_sub else if (solves) shaders.tiles[d..] else shaders.tiles[k..d] });
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        if (sub and std.mem.eql(u8, line, "//#spots")) {
            try glow(o, NF, J, shape);
            continue;
        }
        if (line.len < 2 or line[0] != '@' or std.mem.indexOfScalar(u8, "PRCHUVJE", line[1]) == null) {
            try o.print("{s}\n", .{line});
            continue;
        }
        const n: u32 = switch (line[1]) {
            'P' => PIX,
            'R' => SR,
            'E' => Q * O / 256,
            'C' => SC,
            'U' => 8,
            'V' => 8 * PIX,
            'J' => J,
            else => SR * SC,
        };
        for (0..n) |i| {
            var at: usize = 2;
            while (at < line.len) : (at += 1) {
                if (line[at] != '$') {
                    try o.writeByte(line[at]);
                } else if (at + 1 < line.len and line[1] == 'H' and (line[at + 1] == 'i' or line[at + 1] == 'j')) {
                    at += 1;
                    try o.print("{d}", .{if (line[at] == 'i') i / SC else i % SC});
                } else if (at + 1 < line.len and line[1] == 'V' and (line[at + 1] == 'u' or line[at + 1] == 'p')) {
                    at += 1;
                    try o.print("{d}", .{if (line[at] == 'u') i / PIX else i % PIX});
                } else try o.print("{d}", .{i});
            }
            try o.writeByte('\n');
        }
    }
    if (sub) {
        try product(o, .{ .m = plan.m, .blocks = plan.m / Shape.ROWS, .fill = "fill", .name = "product", .in = "m", .out = "h" }, shape);
        try product(o, .{ .m = plan.m, .blocks = 1, .fill = "fill_spots", .name = "seen", .in = "n", .out = "k" }, shape);
    }
    return w.toOwnedSlice();
}

/// For tiles_sub.wgsl: the functions of this direction at ROWS spots (or times ROWS rows of the light's matrix), and the light from there. A thread
/// has the spots l, l + SG, ..
fn glow(o: *std.Io.Writer, NF: usize, J: u32, s_: Shape) !void {
    const back = Shape.ROWS / s_.sg;
    // (one product in a loop, not one for each function: each is a copy for the compiler, and takes it a quarter of a second)
    try o.print("        fill_spots(H + M * M + b * M, g, l);\n        var v: array<vec2<f32>, {d}>;\n        for (var i = 0u; i < NF; i++) {{\n", .{NF * back});
    for (0..J) |j| try o.print("            pool[g * M + b{d}] = half(a{d} * row(B0 + 2u * i, b{d}));\n", .{ j, j, j });
    try o.writeAll("            seen(H + M * M + b * M, g, l);\n");
    for (0..back) |r| try o.print("            v[{d}u * i + {d}u] = k{d};\n", .{ back, r, r });
    try o.writeAll("        }\n");
    for (0..back) |r| try o.print("        var y{d} = vec2<f32>(0.0);\n", .{r});
    // rows of the matrix: times the functions themselves. (Both parts of the light at once, in x and y)
    try o.print("        if (b < P.lit) {{\n        var x: array<vec2<f32>, {d}>;\n        for (var i = 0u; i < NF; i++) {{\n", .{NF * back});
    for (0..back) |r| try o.print("            x[{d}u * i + {d}u] = wt[b + {d}u + l].x * row(B0 + 2u * i, b + {d}u + l);\n", .{ back, r, r * s_.sg, r * s_.sg });
    try o.writeAll("        }\n        for (var e = 0u; e < NF2; e++) {\n            let z = weight_of(0u, e);\n            let q = select(vec2<f32>(0.0), weight_of(1u, e), parts > 1u);\n            let i = e / NF;\n            let j = e % NF;\n");
    for (0..back) |r| try o.print("            {{ let w = cmulc(x[{d}u * j + {d}u], v[{d}u * i + {d}u]); y{d} += vec2<f32>(z.x * w.x - z.y * w.y, q.x * w.x - q.y * w.y); }}\n", .{ back, r, back, r, r });
    try o.writeAll("        }\n");
    for (1..back) |r| try o.print("        y0 += y{d};\n", .{r});
    try o.writeAll(
        \\        y0 = subgroupAdd(y0);
        \\        if (l == 0u && g < count) {
        \\            out[to] = y0.x + select(0.0, out[to], b > 0u);
        \\            if (parts > 1u) { let i = P.part_to + to; out[i] = y0.y + select(0.0, out[i], b > 0u); }
        \\        }
        \\        } else {
        \\
    );
    try o.writeAll("        for (var e = 0u; e < NF2; e++) {\n            let i = e / NF;\n            let j = e % NF;\n            if (j > i) { continue; }\n            let m = select(2.0, 1.0, i == j);\n            let z = m * weight_of(0u, e);\n            let q = select(vec2<f32>(0.0), m * weight_of(1u, e), parts > 1u);\n");
    for (0..back) |r| try o.print("            {{ let w = cmulc(v[{d}u * j + {d}u], v[{d}u * i + {d}u]); y{d} += vec2<f32>(z.x * w.x - z.y * w.y, q.x * w.x - q.y * w.y); }}\n", .{ back, r, back, r, r });
    try o.writeAll("        }\n");
    for (0..back) |r| try o.print("        let s{d} = site_of(b - P.lit + {d}u + l);\n", .{ r, r * s_.sg });
    try o.writeAll("        for (var site = site_of(b - P.lit); site <= site_of(b - P.lit + ROWS - 1u); site++) {\n            var y = vec2<f32>(0.0);\n");
    for (0..back) |r| try o.print("            y += select(vec2<f32>(0.0), y{d}, s{d} == site);\n", .{ r, r });
    try o.writeAll(
        \\            y = subgroupAdd(y);
        \\            if (l == 0u && g < count) {
        \\                // (a site's spots may go on from the rows before, and they add to what the matrix gave)
        \\                let on = select(P.lit > 0u, site_of(max(b - P.lit, 1u) - 1u) == site, b > P.lit);
        \\                out[to + site] = y.x + select(0.0, out[to + site], on);
        \\                if (parts > 1u) { let i = P.part_to + to + site; out[i] = y.y + select(0.0, out[i], on); }
        \\            }
        \\        }
        \\        }
        \\
    );
}

/// The product of a matrix with the vectors of all directions of a group, for tiles_sub.wgsl. The
/// matrix is taken in blocks of ROWS rows. Of each block a thread multiplies I x J entries, and the
/// sums over a subgroup are made by halving: after each step a thread keeps half of its numbers.
const Matrix = struct { m: u32, blocks: u32, fill: []const u8, name: []const u8, in: []const u8, out: []const u8 };
fn product(o: *std.Io.Writer, x: Matrix, s: Shape) !void {
    const M = x.m;
    const m = x.in;
    const I = Shape.ROWS / s.px;
    const J = M / s.sg;
    const B = x.blocks;
    const at_once = s.sg / (2 * I); // directions
    const back = Shape.ROWS / s.sg; // rows of the result a thread takes at once
    // small matrices stay in registers from one product to the next
    const hold = B * I * J <= 32;
    if (hold) for (0..B * I * J) |i| try o.print("var<private> {s}{d}: vec2<f32>;\n", .{ m, i });
    if (!std.mem.eql(u8, x.out, "h")) for (0..B * back) |i| try o.print("var<private> {s}{d}: vec2<f32>;\n", .{ x.out, i });
    try o.print("fn {s}(base: u32, g: u32, l: u32) {{\n", .{x.fill});
    if (hold) for (0..B) |b| for (0..I) |i| for (0..J) |j| {
        try o.print("    {s}{d} = unpack2x16float(mat[base + ({d}u + g) * M + {d}u + l]);\n", .{ m, (b * I + i) * J + j, b * Shape.ROWS + i * s.px, j * s.sg });
    };
    try o.print("}}\nfn {s}(base: u32, g: u32, l: u32) {{\n    workgroupBarrier();\n", .{x.name});
    for (0..B) |b| {
        try o.writeAll("    {\n");
        if (!hold) for (0..I) |i| for (0..J) |j| {
            try o.print("        let {s}{d} = unpack2x16float(mat[base + ({d}u + g) * M + {d}u + l]);\n", .{ m, (b * I + i) * J + j, b * Shape.ROWS + i * s.px, j * s.sg });
        };
        try o.print("        for (var p = 0u; p < count; p += {d}u) {{\n", .{at_once});
        for (0..at_once) |q| {
            for (0..J) |j| try o.print("            let v{d}_{d} = unpack2x16float(pool[(p + {d}u) * M + {d}u + l]);\n", .{ q, j, q, j * s.sg });
            for (0..I) |i| {
                const e = q * I + i;
                const m0 = (b * I + i) * J;
                try o.print("            var e{d} = v{d}_0.x * {s}{d};\n            e{d} = fma(vec2<f32>(v{d}_0.y), vec2<f32>(-{s}{d}.y, {s}{d}.x), e{d});\n", .{ e, q, m, m0, e, q, m, m0, m, m0, e });
                for (1..J) |j| try o.print("            e{d} = fma(vec2<f32>(v{d}_{d}.y), vec2<f32>(-{s}{d}.y, {s}{d}.x), fma(vec2<f32>(v{d}_{d}.x), {s}{d}, e{d}));\n", .{ e, q, j, m, m0 + j, m, m0 + j, q, j, m, m0 + j, e });
            }
        }
        var n = at_once * I; // pairs of numbers a thread has
        var h = s.sg / 2;
        while (n > 1) : (h /= 2) {
            n /= 2;
            try o.print("            {{ let up = (l & {d}u) != 0u;\n", .{h});
            var i: u32 = 0;
            while (i < n) : (i += 2) {
                if (n > 1) {
                    try o.print("              let a{d} = vec4<f32>(e{d}, e{d}); let b{d} = vec4<f32>(e{d}, e{d}); let c{d} = select(a{d}, b{d}, up) + subgroupShuffleXor(select(b{d}, a{d}, up), {d}u); e{d} = c{d}.xy; e{d} = c{d}.zw;\n", .{ i, i, i + 1, i, n + i, n + i + 1, i, i, i, i, i, h, i, i, i + 1, i });
                } else try o.print("              e0 = select(e0, e1, up) + subgroupShuffleXor(select(e1, e0, up), {d}u);\n", .{h});
            }
            try o.writeAll("            }\n");
        }
        // the last step parts the real from the imaginary
        try o.print("            let last = select(e0.x, e0.y, (l & 1u) != 0u) + subgroupShuffleXor(select(e0.y, e0.x, (l & 1u) != 0u), 1u);\n", .{});
        try o.print("            ys[2u * ((p + l / {d}u) * ROWS + g + PX * (l % {d}u / 2u)) + (l & 1u)] = last;\n", .{ 2 * I, 2 * I });
        try o.writeAll("        }\n        workgroupBarrier();\n");
        for (0..back) |i| try o.print("        {s}{d} = vec2<f32>(ys[2u * (g * ROWS + {d}u + l)], ys[2u * (g * ROWS + {d}u + l) + 1u]);\n", .{ x.out, b * back + i, i * s.sg, i * s.sg });
        if (b + 1 < B) try o.writeAll("        workgroupBarrier();\n");
        try o.writeAll("    }\n");
    }
    try o.writeAll("}\n");
}

test "tiles cover the same angle at every size" {
    try std.testing.expectEqual([2]u32{ 4, 4 }, plans.standard.on(500).side);
    try std.testing.expectEqual([2]u32{ 4, 4 }, plans.standard.on(1000).side);
    try std.testing.expectEqual([2]u32{ 2, 2 }, plans.standard.on(250).side);
    try std.testing.expectEqual([2]u32{ 1, 1 }, plans.standard.on(100).side);
    try std.testing.expectEqual([2]u32{ 1, 2 }, plans.accurate.on(250).side);
    try std.testing.expectEqual([2]u32{ 2, 2 }, plans.fast.on(100).side);
}

test "tightly bound atoms need beams farther out" {
    const crystal = @import("sim/crystal.zig");
    const gpa = std.testing.allocator;
    // VB (Cmcm, B = 0.11 and 0.30 Å²), and nickel with B = 0.35 Å²: 19.9 and 26.9 pm by the rule this comes from
    var vb = try crystal.Cell.init(gpa, 63, .{ 3.0616, 8.0495, 2.9733, 90, 90, 90 }, &.{ .{ .z = 23, .xyz = .{ 0, 0.1475, 0.25 }, .b_iso = 0.113 }, .{ .z = 5, .xyz = .{ 0, 0.43757, 0.25 }, .b_iso = 0.297 } });
    defer vb.deinit();
    var ni = try crystal.Cell.init(gpa, 225, .{ 3.524, 3.524, 3.524, 90, 90, 90 }, &.{.{ .z = 28, .xyz = .{ 0, 0, 0 }, .b_iso = 0.35 }});
    defer ni.deinit();
    for ([_]*const crystal.Cell{ &vb, &ni }, [_][2]f64{ .{ 20, 20.1 }, .{ 26.7, 27.1 } }) |cell, pm| {
        var lat: lattice.Lattice = try .init(gpa, cell, true);
        defer lat.deinit();
        const thermal = try gpa.alloc(optic.Thermal, lat.kinds.len);
        defer gpa.free(thermal);
        for (lat.kinds, thermal) |k, *t| t.* = .init(k);
        const last = 1000 / lastBeam(&lat, thermal, lat.medium(20), 9.3);
        try std.testing.expect(last > pm[0] - 1e-6 and last < pm[1] + 1e-6);
    }
}

test "spots give the light curve of any thermal motion" {
    // Gaussians for B from 0.02 to 60 Å²: never one spot alone, and always close
    var curve: [optic.TQ]f64 = undefined;
    for ([_]f64{ 0.02, 0.1, 0.3, 0.6, 1, 2, 4, 8, 20, 60 }) |b| for ([_]u32{ 1, 14, 92 }) |z| {
        for (&curve, 0..) |*c, i| c.* = 0.3 * @exp(-b * std.math.pow(f64, @as(f64, @floatFromInt(i)) * optic.TDQ / 20, 2));
        const h = Halo.of(&curve, z);
        var sum = h.middle;
        for (0..h.circles) |j| {
            try std.testing.expect(h.share[j] >= 0);
            sum += h.share[j];
        }
        try std.testing.expectApproxEqAbs(1, sum, 1e-9);
        try std.testing.expect(h.middle >= 0 and h.middle < 0.9);
        if (b <= 4) try std.testing.expect(h.miss < 0.07);
        if (b >= 4) try std.testing.expect(h.circles == 3);
    };
}
