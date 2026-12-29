//! WGSL text of the two-dimensional Fourier transforms that folded.wgsl
//! calls: n1 × n2 = (A B) × (C D) points in four passes, each a short transform written out in
//! full. Transforms work in place and leave the real grid in scrambled order; the planes'
//! factors are made by the same passes, so their order fits.
const std = @import("std");

pub const sizes = [_]u32{ 16, 20, 24, 30, 36, 40, 48, 60, 72, 80, 96, 120, 128, 144, 160, 192, 256 };
/// the first of the two short transforms that a size is made of
pub const radix = [_]u32{ 4, 5, 6, 6, 6, 10, 8, 10, 12, 10, 12, 12, 16, 12, 10, 12, 16 };
/// larger grids keep the wave in half precision
const HALF = 1500;

/// The smallest size of at least n, as an index into `sizes`.
pub fn fitting(n: f64) ?usize {
    for (sizes, 0..) |s, i| if (@as(f64, @floatFromInt(s)) >= n) return i;
    return null;
}

/// Where a kernel keeps the wave between its passes.
pub const Home = enum {
    /// workgroup memory
    chip,
    /// the threads' registers, exchanged in two halves through workgroup memory: for grids of up to
    /// twice the points, with 512 threads, whose short transforms all have an even length
    registers,
    /// a storage buffer. Of a wave a strip at a time is on the chip: some rows, then some columns
    storage,

    /// For a grid of sizes[ia] × sizes[ib] points, with `bytes` of workgroup memory.
    pub fn of(ia: usize, ib: usize, bytes: u32, invocations: u32) Home {
        const points = sizes[ia] * sizes[ib];
        if (points <= bytes / 4) return .chip;
        // (the halves are pairs of points: an odd one would be left behind)
        const odd = radix[ia] % 2 + sizes[ia] / radix[ia] % 2 + radix[ib] % 2 + sizes[ib] / radix[ib] % 2 > 0;
        return if (points <= bytes / 2 and invocations >= 512 and !odd) .registers else .storage;
    }
    pub fn name(self: Home) []const u8 {
        return switch (self) {
            .chip => "",
            .registers => "/registers",
            .storage => "/storage",
        };
    }
};
/// Time per point against a small grid. The same for every graphics card, so that all solve alike.
pub fn price(points: u32) f64 {
    return if (points <= 8192) 1 else if (points <= 16384) 1.5 else 1.8;
}
/// Threads of a group for a grid of `points`.
pub fn threads(points: u32, home: Home) u32 {
    return if (home == .registers) 512 else if (points <= 1100) 128 else 256;
}

const Writer = std.Io.Writer;

/// The numbers of a pass's groups on their way to the next pass, which has other groups. With the
/// wave in registers it goes in two halves, by whether the numbers' places in the old and in the new
/// group (`par` for this side's group g) add up to an even number. Place 2k or 2k + 1 of the group is
/// at base + k step in workgroup memory, and `odd` further for places 2k + 1.
const Side = struct { par: []const u8, base: []const u8, step: u32, odd: u32 };

/// One of the four short transforms: how many groups, their length, where group g begins and the
/// distance of its points on the grid, and its roots.
const Pass = struct { groups: u32, radix: u32, at: []const u8, stride: u32, side: [2]Side, root: []const u8 = "" };

const Gen = struct {
    w: *Writer,
    n: u32 = 0,
    stride: usize = 1,
    /// how a pass reads and writes a point
    get: []const u8 = "x_get(o + ",
    put: []const u8 = "x_put(o + ",
    home: Home,
    nt: u32,

    fn new(g: *Gen, comptime fmt: []const u8, args: anytype) !u32 {
        g.n += 1;
        try g.w.print("        let v{d} = ", .{g.n});
        try g.w.print(fmt, args);
        try g.w.writeAll(";\n");
        return g.n;
    }
    /// times ± i
    fn turn(g: *Gen, a: u32, up: bool) !u32 {
        return if (up) g.new("vec2<f32>(-v{d}.y, v{d}.x)", .{ a, a }) else g.new("vec2<f32>(v{d}.y, -v{d}.x)", .{ a, a });
    }
    /// x[k] = Σ x[j] exp(± 2πi jk / x.len)
    fn dft(g: *Gen, x: []u32, up: bool) !void {
        switch (x.len) {
            2 => {
                const a = try g.new("v{d} + v{d}", .{ x[0], x[1] });
                const b = try g.new("v{d} - v{d}", .{ x[0], x[1] });
                x[0..2].* = .{ a, b };
            },
            3 => {
                const s = try g.new("v{d} + v{d}", .{ x[1], x[2] });
                const d = try g.new("0.8660254 * (v{d} - v{d})", .{ x[1], x[2] });
                const m = try g.new("v{d} - 0.5 * v{d}", .{ x[0], s });
                const t = try g.turn(d, up);
                x[0..3].* = .{ try g.new("v{d} + v{d}", .{ x[0], s }), try g.new("v{d} + v{d}", .{ m, t }), try g.new("v{d} - v{d}", .{ m, t }) };
            },
            4 => {
                const a = try g.new("v{d} + v{d}", .{ x[0], x[2] });
                const b = try g.new("v{d} - v{d}", .{ x[0], x[2] });
                const c = try g.new("v{d} + v{d}", .{ x[1], x[3] });
                const d = try g.turn(try g.new("v{d} - v{d}", .{ x[1], x[3] }), up);
                x[0..4].* = .{ try g.new("v{d} + v{d}", .{ a, c }), try g.new("v{d} + v{d}", .{ b, d }), try g.new("v{d} - v{d}", .{ a, c }), try g.new("v{d} - v{d}", .{ b, d }) };
            },
            5 => {
                const a = try g.new("v{d} + v{d}", .{ x[1], x[4] });
                const b = try g.new("v{d} + v{d}", .{ x[2], x[3] });
                const c = try g.new("v{d} - v{d}", .{ x[1], x[4] });
                const d = try g.new("v{d} - v{d}", .{ x[2], x[3] });
                const p = try g.new("v{d} + 0.30901699 * v{d} - 0.80901699 * v{d}", .{ x[0], a, b });
                const q = try g.new("v{d} - 0.80901699 * v{d} + 0.30901699 * v{d}", .{ x[0], a, b });
                const u = try g.turn(try g.new("0.95105652 * v{d} + 0.58778525 * v{d}", .{ c, d }), up);
                const v = try g.turn(try g.new("0.58778525 * v{d} - 0.95105652 * v{d}", .{ c, d }), up);
                x[0..5].* = .{ try g.new("v{d} + v{d} + v{d}", .{ x[0], a, b }), try g.new("v{d} + v{d}", .{ p, u }), try g.new("v{d} + v{d}", .{ q, v }), try g.new("v{d} - v{d}", .{ q, v }), try g.new("v{d} - v{d}", .{ p, u }) };
            },
            else => {
                const n = x.len;
                const P: usize = switch (n) {
                    6, 8, 10 => 2,
                    12 => 3,
                    16 => 4,
                    else => unreachable,
                };
                const Q = n / P;
                var z: [16]u32 = undefined;
                for (0..Q) |j| {
                    var y: [4]u32 = undefined;
                    for (0..P) |i| y[i] = x[i * Q + j];
                    try g.dft(y[0..P], up);
                    for (0..P) |i| z[i * Q + j] = y[i];
                }
                for (1..P) |k| for (1..Q) |j| {
                    const a = 2 * std.math.pi * @as(f64, @floatFromInt(j * k)) / @as(f64, @floatFromInt(n));
                    z[k * Q + j] = try g.new("cmul(v{d}, vec2<f32>({d:.9}, {d:.9}))", .{ z[k * Q + j], @cos(a), if (up) @sin(a) else -@sin(a) });
                };
                for (0..P) |i| {
                    try g.dft(z[i * Q ..][0..Q], up);
                    for (0..Q) |j| x[i + P * j] = z[i * Q + j];
                }
            },
        }
    }
    /// x[k] *= w^(± k)
    fn powers(g: *Gen, x: []u32, root: []const u8, up: bool) !void {
        const w = if (up) try g.new("{s}", .{root}) else try g.new("vec2<f32>(1.0, -1.0) * {s}", .{root});
        var p = w;
        for (1..x.len) |i| {
            if (i > 1) p = try g.new("cmul(v{d}, v{d})", .{ p, w });
            x[i] = try g.new("cmul(v{d}, v{d})", .{ x[i], p });
        }
    }
    /// `x` of group m, in registers or from memory
    fn load(g: *Gen, x: []u32, m: usize, side: ?*const Side) !void {
        if (g.home != .registers) {
            for (x, 0..) |*v, i| v.* = try g.new("{s}{d}u)", .{ g.get, i * g.stride });
            return;
        }
        const h = x.len / 2;
        try g.w.print("        let odd = (({s}) & 1u) == 1u;\n", .{side.?.par});
        for (0..h) |k| {
            x[2 * k] = try g.new("unpack2x16float(select(e0_{d}, e1_{d}, odd))", .{ m * h + k, m * h + k });
            x[2 * k + 1] = try g.new("unpack2x16float(select(e1_{d}, e0_{d}, odd))", .{ m * h + k, m * h + k });
        }
    }
    fn store(g: *Gen, x: []const u32, m: usize, side: ?*const Side) !void {
        if (g.home != .registers) {
            for (x, 0..) |v, i| try g.w.print("        {s}{d}u, v{d});\n", .{ g.put, i * g.stride, v });
            return;
        }
        const h = x.len / 2;
        try g.w.print("        let even = (({s}) & 1u) == 0u;\n", .{side.?.par});
        for (0..h) |k| {
            const a = try g.new("half(v{d})", .{x[2 * k]});
            const b = try g.new("half(v{d})", .{x[2 * k + 1]});
            try g.w.print("        e0_{d} = select(v{d}, v{d}, even);\n        e1_{d} = select(v{d}, v{d}, even);\n", .{ m * h + k, b, a, m * h + k, a, b });
        }
    }
    /// From the groups of one pass to those of the next.
    fn exchange(g: *Gen, name: []const u8, from: *const Pass, a: *const Side, to: *const Pass, b: *const Side) !void {
        try g.w.print("fn {s}(t: u32) {{\n", .{name});
        for (0..2) |half| {
            for ([_]*const Pass{ from, to }, [_]*const Side{ a, b }, 0..) |p, side, k| {
                const h = p.radix / 2;
                for (0..g.count(p.groups)) |m| {
                    try g.group(m, p.groups, side.base);
                    if (side.odd > 0) try g.w.print("        let c = o + (({s} + {d}u) & 1u) * {d}u;\n", .{ side.par, half, side.odd }) else try g.w.writeAll("        let c = o;\n");
                    for (0..h) |j| if (k == 0) {
                        try g.w.print("        xw[c + {d}u] = e{d}_{d};\n", .{ j * side.step, half, m * h + j });
                    } else {
                        try g.w.print("        e{d}_{d} = xw[c + {d}u];\n", .{ half, m * h + j, j * side.step });
                    };
                    try g.close();
                }
                try g.w.writeAll("    workgroupBarrier();\n");
            }
        }
        try g.end();
    }

    /// groups a thread has at most
    fn count(g: *const Gen, groups: u32) usize {
        return (groups + g.nt - 1) / g.nt;
    }
    fn open(g: *Gen, name: []const u8) !void {
        g.n = 0;
        try g.w.print("fn {s}(t: u32) {{\n", .{name});
    }
    /// The m-th group of a thread, written out (faster than a loop): its number g, and its first point at o.
    fn group(g: *Gen, m: usize, groups: u32, offset: []const u8) !void {
        const first = @as(u32, @intCast(m)) * g.nt;
        if (first + g.nt <= groups) try g.w.writeAll("    {\n") else try g.w.print("    if (t < {d}u) {{\n", .{groups - first});
        try g.w.print("        let g = t + {d}u;\n", .{first});
        try g.w.print("        let o = {s};\n", .{offset});
    }
    fn close(g: *Gen) !void {
        try g.w.writeAll("    }\n");
    }
    fn end(g: *Gen) !void {
        try g.w.writeAll("}\n");
    }
};

pub const Kernel = enum { plane, flight, wave };

/// For the kernel that serves every grid: short transforms of all lengths, of the numbers p0, p1, .. (in registers), and what
/// brings them there, turns them and takes them away.
pub fn any(w: *Writer) !void {
    const most = 16;
    var if_buf: [32]u8 = undefined;
    const when = struct {
        fn f(buf: []u8, i: usize) []const u8 {
            return if (i < 4) "" else std.fmt.bufPrint(buf, "if (r > {d}u) ", .{i}) catch unreachable;
        }
    }.f;
    for (0..most) |i| try w.print("var<private> p{d}: vec2<f32>;\n", .{i});
    try w.writeAll("fn load(o: u32, stride: u32, r: u32, sign: f32) {\n    let s = vec2<f32>(1.0, sign);\n");
    for (0..most) |i| try w.print("    {s}{{ p{d} = s * x_get(o + {d}u * stride); }}\n", .{ when(&if_buf, i), i, i });
    try w.writeAll("}\nfn store(o: u32, stride: u32, r: u32, sign: f32, does: u32) {\n    let s = vec2<f32>(1.0, sign);\n");
    for (0..most) |i| try w.print("    {s}{{ put(o + {d}u * stride, s * p{d}, does); }}\n", .{ when(&if_buf, i), i, i });
    try w.writeAll("}\nfn twist(x: vec2<f32>, r: u32) {\n    var y = x;\n");
    for (1..most) |i| try w.print("    {s}{{ p{d} = cmul(p{d}, y); y = cmul(y, x); }}\n", .{ when(&if_buf, i), i, i });
    try w.writeAll("}\nfn short(r: u32) {\n    switch (r) {\n");
    var g: Gen = .{ .w = w, .home = .chip, .nt = 256 };
    for ([_]usize{ 4, 5, 6, 8, 10, 12, 16 }) |r| {
        if (r == 16) try w.writeAll("    default: {\n") else try w.print("    case {d}u: {{\n", .{r});
        var x: [most]u32 = undefined;
        g.n = 0;
        for (x[0..r], 0..) |*v, i| v.* = try g.new("p{d}", .{i});
        try g.dft(x[0..r], true);
        for (x[0..r], 0..) |v, i| try w.print("        p{d} = v{d};\n", .{ i, v });
        try w.writeAll("    }\n");
    }
    try w.writeAll("    }\n}\n");
}

/// The lines before one of folded.wgsl's kernels, for a grid of sizes[ia] × sizes[ib] points.
/// `bytes`: workgroup memory there is.
pub fn prelude(w: *Writer, ia: usize, ib: usize, home: Home, kernel: Kernel, bytes: u32) !void {
    // pack2x16float may round or cut off: Direct3D cuts off, and over hundreds of planes that adds
    // up. So the numbers are rounded to half precision before.
    try w.writeAll("fn half(v: vec2<f32>) -> u32 { return pack2x16float(bitcast<vec2<f32>>((bitcast<vec2<u32>>(v) + 0x1000u) & vec2<u32>(0xffffe000u))); }\n");
    // (the others take the grid from their uniforms)
    if (kernel != .wave) try w.writeAll("const NT = 256u;\nvar<private> N1: u32;\nvar<private> N2: u32;\nvar<private> N: u32;\nfn any_grid() { N1 = P.n1; N2 = P.n2; N = N1 * N2; }\n");
    if (kernel == .plane) return any(w);
    if (kernel == .flight) return;
    const n1 = sizes[ia];
    const n2 = sizes[ib];
    const n = n1 * n2;
    const A = radix[ia];
    const B = n1 / A;
    const C = radix[ib];
    const D = n2 / C;
    const nt = threads(n, home);
    const half = n > HALF;
    try w.print("const N1 = {d}u;\nconst N2 = {d}u;\nconst N = {d}u;\nconst NT = {d}u;\nconst AMP = {s};\n", .{ n1, n2, n, nt, if (half) "0.0625" else "1.0" });
    if (home == .storage) return strips(w, ia, ib, bytes);
    if (home == .registers) {
        try w.writeAll("var<workgroup> xw: array<u32, N / 2u>;\n");
    } else if (half) {
        try w.writeAll("var<workgroup> xw: array<u32, N>;\nfn x_get(i: u32) -> vec2<f32> { return unpack2x16float(xw[i]); }\nfn x_put(i: u32, v: vec2<f32>) { xw[i] = half(v); }\n");
    } else {
        try w.writeAll("var<workgroup> xw: array<vec2<f32>, N>;\nfn x_get(i: u32) -> vec2<f32> { return xw[i]; }\nfn x_put(i: u32, v: vec2<f32>) { xw[i] = v; }\n");
    }
    var g: Gen = .{ .w = w, .home = home, .nt = nt };
    var x: [16]u32 = undefined;
    var arena_buf: [4096]u8 = undefined;
    var fixed: std.heap.FixedBufferAllocator = .init(&arena_buf);
    const f = fixed.allocator();
    const P = std.fmt.allocPrint;
    // the passes: first index (A, then B), second index (C, then D). A side for the pass before and one for the pass after
    const pa: Pass = .{ .groups = B * n2, .radix = A, .at = "g", .stride = B * n2, .side = undefined };
    const b_base = try P(f, "g / {d}u * {d}u + g % {d}u", .{ n2, B / 2 * n2, n2 });
    const a_side: Side = .{ .par = try P(f, "g / {d}u", .{n2}), .base = try P(f, "g / {d}u * {d}u + g % {d}u", .{ 2 * n2, n2, n2 }), .step = B * n2, .odd = B / 2 * n2 };
    const pb: Pass = .{ .groups = A * n2, .radix = B, .at = try P(f, "g / {d}u * {d}u + g % {d}u", .{ n2, B * n2, n2 }), .stride = n2, .side = .{
        .{ .par = a_side.par, .base = b_base, .step = n2, .odd = 0 },
        .{ .par = try P(f, "g % {d}u / {d}u", .{ n2, D }), .base = b_base, .step = n2, .odd = 0 },
    } };
    const pc: Pass = .{ .groups = n1 * D, .radix = C, .at = try P(f, "g / {d}u * {d}u + g % {d}u", .{ D, n2, D }), .stride = D, .side = .{
        .{ .par = try P(f, "g / {d}u", .{D}), .base = try P(f, "g / {d}u * {d}u + g % {d}u", .{ 2 * D, n2, D }), .step = 2 * D, .odd = D },
        .{ .par = try P(f, "g % {d}u", .{D}), .base = try P(f, "g / {d}u * {d}u + g % {d}u", .{ D, n2 / 2, D }), .step = D, .odd = 0 },
    } };
    const pd: Pass = .{ .groups = n1 * C, .radix = D, .at = try P(f, "g * {d}u", .{D}), .stride = 1, .side = undefined };
    const d_side: Side = .{ .par = try P(f, "g % {d}u", .{C}), .base = try P(f, "g / {d}u * {d}u + g % {d}u / 2u * {d}u", .{ C, n2 / 2, C, D }), .step = 2, .odd = 1 };
    // Every thread has the same groups at every plane. Where they are written out, their roots and
    // sums stay in registers: compilers keep indexed arrays in slow memory.
    const ma = g.count(pa.groups);
    const mc = g.count(pc.groups);
    const root_a = try P(f, "root(g / {d}u, {d}u)", .{ n2, n1 });
    const root_c = try P(f, "root(g % {d}u, {d}u)", .{ D, n2 });
    for (0..ma) |m| try w.print("var<private> wa{d}: vec2<f32>;\n", .{m});
    for (0..mc) |m| try w.print("var<private> wc{d}: vec2<f32>;\n", .{m});
    for (0..ma * A) |m| try w.print("var<private> acc{d}: f32;\n", .{m});
    try w.writeAll("fn roots(t: u32) {\n");
    for (0..ma) |m| try w.print("    {{ let g = t + {d}u; wa{d} = {s}; }}\n", .{ m * nt, m, root_a });
    for (0..mc) |m| try w.print("    {{ let g = t + {d}u; wc{d} = {s}; }}\n", .{ m * nt, m, root_c });
    try w.writeAll("}\n");
    if (home == .registers) {
        var most: usize = 0;
        for ([_]*const Pass{ &pa, &pb, &pc, &pd }) |p| most = @max(most, g.count(p.groups) * p.radix / 2);
        for (0..2) |h| for (0..most) |k| try w.print("var<private> e{d}_{d}: u32;\n", .{ h, k });
        for ([_][]const u8{ "ab", "ba" }, 0..) |name, k| try if (k == 0) g.exchange(name, &pa, &a_side, &pb, &pb.side[0]) else g.exchange(name, &pb, &pb.side[0], &pa, &a_side);
        for ([_][]const u8{ "bc", "cb" }, 0..) |name, k| try if (k == 0) g.exchange(name, &pb, &pb.side[1], &pc, &pc.side[0]) else g.exchange(name, &pc, &pc.side[0], &pb, &pb.side[1]);
        for ([_][]const u8{ "cd", "dc" }, 0..) |name, k| try if (k == 0) g.exchange(name, &pc, &pc.side[1], &pd, &d_side) else g.exchange(name, &pd, &d_side, &pc, &pc.side[1]);
    } else for ([_][]const u8{ "ab", "ba", "bc", "cb", "cd", "dc" }) |name| try w.print("fn {s}(t: u32) {{ workgroupBarrier(); }}\n", .{name});
    var r1: [48]u8 = undefined;
    // first index, first radix: from the wave given by `begin` or in memory, and what happens on the way from plane to plane
    g.stride = pa.stride;
    for ([2][]const u8{ "a_begin", "a_turn" }, 0..) |name, k| {
        try g.open(name);
        for (0..ma) |m| {
            const root = try std.fmt.bufPrint(&r1, "wa{d}", .{m});
            try g.group(m, pa.groups, pa.at);
            if (k == 0) {
                for (x[0..A], 0..) |*v, i| v.* = try g.new("begin(o + {d}u)", .{i * pa.stride});
            } else {
                try g.load(x[0..A], m, &a_side);
                try g.powers(x[0..A], root, false);
                try g.dft(x[0..A], false);
                for (0..A) |i| {
                    x[i] = try g.new("on_plane(v{d}, o + {d}u)", .{ x[i], i * pa.stride });
                    try w.print("        acc{d} += light;\n", .{m * A + i});
                }
            }
            try g.dft(x[0..A], true);
            try g.powers(x[0..A], root, true);
            try g.store(x[0..A], m, &a_side);
            try g.close();
        }
        try g.end();
    }
    try w.writeAll("fn a_out(t: u32, to: u32, dec: f32, light: f32) {\n");
    for (0..ma) |m| {
        try g.group(m, pa.groups, pa.at);
        for (0..A) |i| {
            try w.print("        let y{d} = acc{d};\n", .{ i, m * A + i });
            try w.print("        out[to + o + {d}u] = bitcast<u32>(y{d} * whole(o + {d}u, dec) * light);\n", .{ i * pa.stride, i, i * pa.stride });
        }
        try g.close();
    }
    try g.end();
    // first index, second radix
    g.stride = pb.stride;
    for ([2]bool{ true, false }, 0..) |up, k| {
        try g.open(if (up) "b_fwd" else "b_inv");
        for (0..g.count(pb.groups)) |m| {
            try g.group(m, pb.groups, pb.at);
            try g.load(x[0..B], m, &pb.side[k]);
            try g.dft(x[0..B], up);
            try g.store(x[0..B], m, &pb.side[1 - k]);
            try g.close();
        }
        try g.end();
    }
    // second index, first radix
    g.stride = pc.stride;
    for ([2]bool{ true, false }, 0..) |up, k| {
        try g.open(if (up) "c_fwd" else "c_inv");
        for (0..mc) |m| {
            const root = try std.fmt.bufPrint(&r1, "wc{d}", .{m});
            try g.group(m, pc.groups, pc.at);
            try g.load(x[0..C], m, &pc.side[k]);
            if (up) {
                try g.dft(x[0..C], true);
                try g.powers(x[0..C], root, true);
            } else {
                try g.powers(x[0..C], root, false);
                try g.dft(x[0..C], false);
            }
            try g.store(x[0..C], m, &pc.side[1 - k]);
            try g.close();
        }
        try g.end();
    }
    // second index, second radix: the real grid, and back
    g.stride = pd.stride;
    try g.open("d_pass");
    for (0..g.count(pd.groups)) |m| {
        try g.group(m, pd.groups, pd.at);
        try g.load(x[0..D], m, &d_side);
        try g.dft(x[0..D], true);
        for (0..D) |i| x[i] = try g.new("pass_plane(v{d}, o + {d}u)", .{ x[i], i });
        try g.dft(x[0..D], false);
        try g.store(x[0..D], m, &d_side);
        try g.close();
    }
    try g.end();
    try w.writeAll(
        \\fn start(t: u32) { a_begin(t); }
        \\fn rows(t: u32) { ab(t); b_fwd(t); bc(t); c_fwd(t); cd(t); d_pass(t); dc(t); c_inv(t); cb(t); }
        \\fn columns(t: u32) { b_inv(t); ba(t); a_turn(t); }
        \\
    );
}

/// How many rows (or columns) of `len` points, of `all`, are best on the chip at once: a divisor of
/// `all` that keeps the threads busy. The transform of a row has short ones of p and q points.
fn strip(all: u32, len: u32, p: u32, q: u32, points: u32) u32 {
    var best: u32 = 1;
    var least: u32 = std.math.maxInt(u32);
    for (1..all + 1) |x| {
        const n: u32 = @intCast(x);
        if (all % n != 0 or n * len > points) continue;
        const cost = all / n * (2 * ((n * q + 255) / 256 * p + (n * p + 255) / 256 * q) + 12);
        if (cost < least) {
            least = cost;
            best = n;
        }
    }
    return best;
}

/// The same for a wave in a storage buffer, which it reads and writes only twice per plane.
fn strips(w: *Writer, ia: usize, ib: usize, bytes: u32) !void {
    const n1 = sizes[ia];
    const n2 = sizes[ib];
    const A = radix[ia];
    const B = n1 / A;
    const C = radix[ib];
    const D = n2 / C;
    const R = strip(n1, n2, C, D, bytes / 4);
    const W = strip(n2, n1, A, B, bytes / 4);
    try w.print("var<workgroup> xw: array<u32, {d}>;\n", .{@max(R * n2, W * n1)});
    try w.writeAll(
        \\fn x_get(i: u32) -> vec2<f32> { return unpack2x16float(xw[i]); }
        \\fn x_put(i: u32, v: vec2<f32>) { xw[i] = half(v); }
        \\fn far_get(i: u32) -> vec2<f32> { return unpack2x16float(out[at_x + i]); }
        \\fn far_put(i: u32, v: vec2<f32>) { out[at_x + i] = half(v); }
        \\
    );
    var g: Gen = .{ .w = w, .home = .chip, .nt = 256 };
    var x: [16]u32 = undefined;
    var buf: [2][96]u8 = undefined;
    var r1: [8]u8 = undefined;
    const ma = g.count(B * W);
    const mc = g.count(R * D);
    const sums = n2 / W * ma * A;
    for (0..ma) |m| try w.print("var<private> wa{d}: vec2<f32>;\n", .{m});
    for (0..mc) |m| try w.print("var<private> wc{d}: vec2<f32>;\n", .{m});
    try w.print("var<private> acc: array<f32, {d}>;\nfn roots(t: u32) {{\n    for (var i = 0u; i < {d}u; i++) {{ acc[i] = 0.0; }}\n", .{ sums, sums });
    for (0..ma) |m| try w.print("    wa{d} = root((t + {d}u) / {d}u, {d}u);\n", .{ m, m * 256, W, n1 });
    for (0..mc) |m| try w.print("    wc{d} = root((t + {d}u) % {d}u, {d}u);\n", .{ m, m * 256, D, n2 });
    try w.writeAll("}\n");
    // columns: a group of the first radix on the chip (o) and on the grid (far); of the second also
    const near_b = try std.fmt.bufPrint(&buf[0], "g / {d}u * {d}u + g % {d}u", .{ W, B * W, W });
    const far_b = try std.fmt.bufPrint(&buf[1], "g / {d}u * {d}u + g % {d}u + s", .{ W, B * n2, W });
    try w.print("fn start(t: u32) {{ columns_(t, true); }}\nfn columns(t: u32) {{ columns_(t, false); }}\nfn columns_(t: u32, begins: bool) {{\n    for (var s = 0u; s < {d}u; s += {d}u) {{\n", .{ n2, W });
    {
        {
            try w.writeAll("    if (!begins) {\n");
            g.n = 0;
            for (0..g.count(A * W)) |m| {
                try g.group(m, A * W, near_b);
                try w.print("        let far = {s};\n", .{far_b});
                g.get = "far_get(far + ";
                g.stride = n2;
                try g.load(x[0..B], m, null);
                try g.dft(x[0..B], false);
                g.stride = W;
                try g.store(x[0..B], m, null);
                try g.close();
            }
            g.get = "x_get(o + ";
            try w.writeAll("    workgroupBarrier();\n    }\n");
        }
        g.n = 0;
        g.stride = B * W;
        for (0..ma) |m| {
            const root = try std.fmt.bufPrint(&r1, "wa{d}", .{m});
            try g.group(m, B * W, "g");
            try w.print("        let far = g / {d}u * {d}u + g % {d}u + s;\n", .{ W, n2, W });
            for (0..A) |i| try w.print("        var z{d}: vec2<f32>;\n", .{i});
            try w.writeAll("        if (begins) {\n");
            for (0..A) |i| try w.print("        z{d} = begin(far + {d}u);\n", .{ i, i * B * n2 });
            try w.writeAll("        } else {\n");
            try g.load(x[0..A], m, null);
            try g.powers(x[0..A], root, false);
            try g.dft(x[0..A], false);
            for (0..A) |i| try w.print("        z{d} = on_plane(v{d}, far + {d}u);\n        acc[s / {d}u * {d}u + {d}u] += light;\n", .{ i, x[i], i * B * n2, W, ma * A, m * A + i });
            try w.writeAll("        }\n");
            for (x[0..A], 0..) |*v, i| v.* = try g.new("z{d}", .{i});
            try g.dft(x[0..A], true);
            try g.powers(x[0..A], root, true);
            try g.store(x[0..A], m, null);
            try g.close();
        }
        try w.writeAll("    workgroupBarrier();\n");
        g.n = 0;
        for (0..g.count(A * W)) |m| {
            try g.group(m, A * W, near_b);
            try w.print("        let far = {s};\n", .{far_b});
            g.stride = W;
            try g.load(x[0..B], m, null);
            try g.dft(x[0..B], true);
            g.stride = n2;
            g.put = "far_put(far + ";
            try g.store(x[0..B], m, null);
            g.put = "x_put(o + ";
            try g.close();
        }
        try w.writeAll("    workgroupBarrier();\n    }\n    storageBarrier();\n}\n");
    }
    // rows
    try w.print("fn rows(t: u32) {{\n    for (var s = 0u; s < N; s += {d}u) {{\n", .{R * n2});
    const near_c = try std.fmt.bufPrint(&buf[0], "g / {d}u * {d}u + g % {d}u", .{ D, n2, D });
    for (0..3) |k| {
        g.n = 0;
        g.stride = if (k == 1) 1 else D;
        const groups = R * (if (k == 1) C else D);
        for (0..g.count(groups)) |m| {
            try g.group(m, groups, if (k == 1) try std.fmt.bufPrint(&buf[1], "g * {d}u", .{D}) else near_c);
            try w.writeAll("        let far = s + o;\n");
            if (k == 0) g.get = "far_get(far + ";
            if (k == 2) g.put = "far_put(far + ";
            if (k == 1) {
                try g.load(x[0..D], m, null);
                try g.dft(x[0..D], true);
                for (0..D) |i| x[i] = try g.new("pass_plane(v{d}, far + {d}u)", .{ x[i], i });
                try g.dft(x[0..D], false);
                try g.store(x[0..D], m, null);
            } else {
                const root = try std.fmt.bufPrint(&r1, "wc{d}", .{m});
                try g.load(x[0..C], m, null);
                if (k == 0) {
                    try g.dft(x[0..C], true);
                    try g.powers(x[0..C], root, true);
                } else {
                    try g.powers(x[0..C], root, false);
                    try g.dft(x[0..C], false);
                }
                try g.store(x[0..C], m, null);
            }
            g.get = "x_get(o + ";
            g.put = "x_put(o + ";
            try g.close();
        }
        try w.writeAll("    workgroupBarrier();\n");
    }
    try w.writeAll("    }\n    storageBarrier();\n}\n");
    try w.print("fn a_out(t: u32, to: u32, dec: f32, light: f32) {{\n    for (var s = 0u; s < {d}u; s += {d}u) {{\n", .{ n2, W });
    for (0..ma) |m| {
        try g.group(m, B * W, "g");
        try w.print("        let far = g / {d}u * {d}u + g % {d}u + s;\n", .{ W, n2, W });
        for (0..A) |i| try w.print("        out[to + far + {d}u] = bitcast<u32>(acc[s / {d}u * {d}u + {d}u] * whole(far + {d}u, dec) * light);\n", .{ i * B * n2, W, ma * A, m * A + i, i * B * n2 });
        try g.close();
    }
    try w.writeAll("    }\n}\n");
}

/// The first value `text` uses in a block without having set it there or in one around it.
fn unset(text: []const u8) ?[]const u8 {
    var set: [64][512]u32 = undefined;
    var len: [64]usize = @splat(0);
    var depth: usize = 0;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        var name: ?u32 = null;
        var i: usize = 0;
        while (i < line.len) {
            switch (line[i]) {
                '{' => {
                    depth += 1;
                    len[depth] = 0;
                },
                '}' => depth -= 1,
                else => {},
            }
            const from = i;
            while (i < line.len and (std.ascii.isAlphanumeric(line[i]) or line[i] == '_')) i += 1;
            const word = line[from..i];
            if (word.len == 0) {
                i += 1;
                continue;
            }
            if (word[0] != 'v') continue;
            const n = std.fmt.parseInt(u32, word[1..], 10) catch continue;
            if (std.mem.endsWith(u8, line[0..from], "let ")) {
                name = n;
                continue;
            }
            for (0..depth + 1) |d| {
                if (std.mem.indexOfScalar(u32, set[d][0..len[d]], n) != null) break;
            } else return word;
        }
        if (name) |n| {
            set[depth][len[depth]] = n;
            len[depth] += 1;
        }
    }
    return null;
}

test "the kernels of every grid use only what they have set" {
    var w: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer w.deinit();
    var bad: usize = 0;
    for (0..sizes.len) |ia| for (0..sizes.len) |ib| for ([_]u32{ 16384, 32768, 65536 }) |bytes| for ([_]u32{ 256, 1024 }) |invocations| {
        const home: Home = .of(ia, ib, bytes, invocations);
        w.clearRetainingCapacity();
        try prelude(&w.writer, ia, ib, home, .wave, bytes);
        if (unset(w.written())) |v| {
            bad += 1;
            std.debug.print("{d} x {d}, {s}, {d} KB: {s}\n", .{ sizes[ia], sizes[ib], @tagName(home), bytes >> 10, v });
        }
    };
    w.clearRetainingCapacity();
    try prelude(&w.writer, 0, 0, .chip, .plane, 32768); // (the same for every grid)
    if (unset(w.written()) != null) bad += 1;
    try std.testing.expectEqual(0, bad);
}
