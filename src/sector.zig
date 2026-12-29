//! A master pattern's two Lambert sheets from its fundamental sector: intensities on the
//! directions of a point group's fundamental sector (ebsdsim's layout: each direction's
//! Lambert pixel and hemisphere), expanded to both hemispheres with the point group's
//! operators, each pixel taking the value of an equivalent direction that was computed, or else of
//! the one deepest inside the sector. On the graphics card (sheets.wgsl): the app wants a picture after every energy bin. The Python package
//! does the same in NumPy for files opened without the engine (ebsdsim.lambert.projection.unfolding).
const std = @import("std");
const rot = @import("rot.zig");
const shaders = @import("shaders");
const gpu = @import("gpu/gpu.zig");

const Allocator = std.mem.Allocator;
const Gpu = gpu.Gpu;
const Buf = gpu.Buf;

const Par = extern struct { side: u32, count: u32, ops: u32, walls: u32, south: u32, eps: f32, pad: [2]u32 = @splat(0) };

/// What the sheets of one pattern share, whatever its values: of which bin, or which site.
pub const Unfold = struct {
    par: Par,
    place: Buf,
    turn: Buf,

    /// `kij`: per direction its column and row from −hw, and the hemisphere's sign.
    pub fn init(gpa: Allocator, g: *Gpu, kij: []const [3]i32, hw: usize, ops: []const rot.Mat3, normals: []const rot.Vec3) !Unfold {
        var self: Unfold = .{ .par = .{
            .side = @intCast(2 * hw + 1),
            .count = @intCast(kij.len),
            .ops = @intCast(ops.len),
            .walls = @intCast(normals.len),
            .south = for (kij) |k| {
                if (k[2] <= 0) break 1;
            } else 0,
            .eps = 1 / @as(f32, @floatFromInt(@max(hw, 1))),
        }, .place = undefined, .turn = undefined };
        const rows = try gpa.alloc([4]f32, 3 * ops.len + normals.len);
        defer gpa.free(rows);
        for (ops, 0..) |m, i| for (0..3) |r| {
            rows[3 * i + r] = .{ @floatCast(m[3 * r]), @floatCast(m[3 * r + 1]), @floatCast(m[3 * r + 2]), 0 };
        };
        for (normals, rows[3 * ops.len ..]) |n, *o| o.* = .{ @floatCast(n[0]), @floatCast(n[1]), @floatCast(n[2]), 0 };
        const pixels = 2 * @as(u64, self.par.side) * self.par.side;
        const put = try g.pipeline("sheets/put", shaders.sheets, "put");
        self.place = g.storage(pixels * 4);
        errdefer g.release(&self.place);
        self.turn = g.storage(@max(rows.len, 1) * 16);
        errdefer g.release(&self.turn);
        g.clear(self.place);
        if (rows.len > 0) g.writeSlice(self.turn, 0, [4]f32, rows);
        var b_kij = g.storage(kij.len * 12);
        defer g.release(&b_kij);
        g.writeSlice(b_kij, 0, [3]i32, kij);
        const n = Gpu.flat(@intCast((kij.len + 127) / 128));
        g.dispatch(put, n[0], n[1], 1, &.{ g.uniform(0, std.mem.asBytes(&self.par)), b_kij.at(1), self.place.at(2) });
        return self;
    }

    pub fn deinit(self: *Unfold, g: *Gpu) void {
        g.release(&self.place);
        g.release(&self.turn);
    }

    /// Two side × side sheets, [north | south], from a value per direction. Caller frees.
    pub fn sheets(self: *const Unfold, gpa: Allocator, g: *Gpu, vals: []const f32) ![]f32 {
        const pixels = 2 * @as(usize, self.par.side) * self.par.side;
        const unfold = try g.pipeline("sheets/unfold", shaders.sheets, "unfold");
        const out = try gpa.alloc(f32, pixels);
        errdefer gpa.free(out);
        var b_val = g.storage(vals.len * 4);
        defer g.release(&b_val);
        var b_out = g.storage(pixels * 4);
        defer g.release(&b_out);
        g.writeSlice(b_val, 0, f32, vals);
        const n = Gpu.flat(@intCast((pixels + 127) / 128));
        g.dispatch(unfold, n[0], n[1], 1, &.{ g.uniform(0, std.mem.asBytes(&self.par)), self.place.at(2), b_val.at(3), self.turn.at(4), b_out.at(5) });
        g.read(b_out, 0, std.mem.sliceAsBytes(out));
        try g.wait();
        return out;
    }
};

/// Zero mean and unit variance over the sphere (the map is equal-area).
pub fn normalize(v: []f32) void {
    var s: f64 = 0;
    for (v) |x| s += x;
    const mean = s / @as(f64, @floatFromInt(v.len));
    var ss: f64 = 0;
    for (v) |x| ss += (x - mean) * (x - mean);
    const sd = @sqrt(ss / @as(f64, @floatFromInt(v.len)));
    const k: f64 = if (sd > 0) 1 / sd else 1;
    for (v) |*x| x.* = @floatCast((x.* - mean) * k);
}

test "a pattern's sheets have zero mean and unit variance" {
    var v = [_]f32{ 1, 2, 3, 6 };
    normalize(&v);
    var s: f64 = 0;
    var ss: f64 = 0;
    for (v) |x| {
        s += x;
        ss += x * x;
    }
    try std.testing.expectApproxEqAbs(0, s, 1e-6);
    try std.testing.expectApproxEqAbs(4, ss, 1e-5);
}
