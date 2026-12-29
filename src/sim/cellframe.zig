//! The crystal's unit cell for a picture: its lattice vectors, and every atom of the cell with its
//! element's color and size. The app draws it (web/app/js/gpuview.js).
const std = @import("std");
const crystal = @import("crystal.zig");
const tables = @import("tables.zig");

/// The balls' radii (Å): a share of Slater's (1964) atomic radii, small enough that the
/// atoms of a dense cell stand apart.
const BALL = 0.42;
const slater = [_]f32{
    0.25, 0.31, 1.45, 1.05, 0.85, 0.70, 0.65, 0.60, 0.50, 0.38, // H … Ne
    1.80, 1.50, 1.25, 1.10, 1.00, 1.00, 1.00, 0.71, // Na … Ar
    2.20, 1.80, 1.60, 1.40, 1.35, 1.40, 1.40, 1.40, 1.35, 1.35, 1.35, 1.35, 1.30, 1.25, 1.15, 1.15, 1.15, 0.88, // K … Kr
    2.35, 2.00, 1.80, 1.55, 1.45, 1.45, 1.35, 1.30, 1.35, 1.40, 1.60, 1.55, 1.55, 1.45, 1.45, 1.40, 1.40, 1.08, // Rb … Xe
    2.60, 2.15, 1.95, 1.85, 1.85, 1.85, 1.85, 1.85, 1.85, 1.80, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, // Cs … Lu
    1.55, 1.45, 1.35, 1.35, 1.30, 1.35, 1.35, 1.35, 1.50, 1.90, 1.80, 1.60, 1.90, 1.27, 1.20, // Hf … Rn
    2.00, 2.15, 1.95, 1.80, 1.80, 1.75, 1.75, 1.75, 1.75, 1.76, 1.70, 1.70, // Fr … Cf
};

/// The elements' colours (Jmol's), 0xRRGGBB.
const colours = [_]u24{
    0xFFFFFF, 0xD9FFFF, 0xCC80FF, 0xC2FF00, 0xFFB5B5, 0x909090, 0x3050F8, 0xFF0D0D, 0x90E050, 0xB3E3F5,
    0xAB5CF2, 0x8AFF00, 0xBFA6A6, 0xF0C8A0, 0xFF8000, 0xFFFF30, 0x1FF01F, 0x80D1E3, 0x8F40D4, 0x3DFF00,
    0xE6E6E6, 0xBFC2C7, 0xA6A6AB, 0x8A99C7, 0x9C7AC7, 0xE06633, 0xF090A0, 0x50D050, 0xC88033, 0x7D80B0,
    0xC28F8F, 0x668F8F, 0xBD80E3, 0xFFA100, 0xA62929, 0x5CB8D1, 0x702EB0, 0x00FF00, 0x94FFFF, 0x94E0E0,
    0x73C2C9, 0x54B5B5, 0x3B9E9E, 0x248F8F, 0x0A7D8C, 0x006985, 0xC0C0C0, 0xFFD98F, 0xA67573, 0x668080,
    0x9E63B5, 0xD47A00, 0x940094, 0x429EB0, 0x57178F, 0x00C900, 0x70D4FF, 0xFFFFC7, 0xD9FFC7, 0xC7FFC7,
    0xA3FFC7, 0x8FFFC7, 0x61FFC7, 0x45FFC7, 0x30FFC7, 0x1FFFC7, 0x00FF9C, 0x00E675, 0x00D452, 0x00BF38,
    0x00AB24, 0x4DC2FF, 0x4DA6FF, 0x2194D6, 0x267DAB, 0x266696, 0x175487, 0xD0D0E0, 0xFFD123, 0xB8B8D0,
    0xA6544D, 0x575961, 0x9E4FB5, 0xAB5C00, 0x754F45, 0x428296, 0x420066, 0x007D00, 0x70ABFA, 0x00BAFF,
    0x00A1FF, 0x008FFF, 0x0080FF, 0x006BFF, 0x545CF2, 0x785CE3, 0x8A4FE3, 0xA136D4,
};

comptime {
    std.debug.assert(slater.len >= tables.n_elements and colours.len >= tables.n_elements);
}

pub fn ballRadius(z: u32) f32 {
    return BALL * slater[@min(z, slater.len) - 1];
}

pub fn colour(z: u32) u24 {
    return colours[@min(z, colours.len) - 1];
}

fn cartesian(cell: *const crystal.Cell, f: [3]f64) [3]f64 {
    var out: [3]f64 = undefined;
    for (0..3) |i| out[i] = 10 * (cell.dsm[i * 3] * f[0] + cell.dsm[i * 3 + 1] * f[1] + cell.dsm[i * 3 + 2] * f[2]);
    return out;
}

/// The cell for a picture, as JSON: `basis`, the lattice vectors a, b and c (rows, Å, Cartesian, a
/// along x); `sites`, each one's element, color, ball (radius, Å) and occupancy; `atoms`, every atom of the cell
/// once, one after the other: its three coordinates in the cell, from 0 to below 1, and its site.
pub fn info(gpa: std.mem.Allocator, cell: *const crystal.Cell) ![]u8 {
    const S = struct { symbol: []const u8, z: u32, colour: [7]u8, ball: f32, occupancy: f64 };
    const sites = try gpa.alloc(S, cell.sites.len);
    defer gpa.free(sites);
    var atoms: std.ArrayList(f32) = .empty;
    defer atoms.deinit(gpa);
    for (cell.sites, sites, 0..) |s, *o, k| {
        o.* = .{ .symbol = tables.symbols[s.z - 1], .z = s.z, .colour = undefined, .ball = ballRadius(s.z), .occupancy = s.occupancy };
        _ = std.fmt.bufPrint(&o.colour, "#{x:0>6}", .{colour(s.z)}) catch unreachable;
        for (s.positions) |p| {
            for (p) |v| {
                const f = v - @floor(v);
                try atoms.append(gpa, if (f < 1e-4 or f > 1 - 1e-4) 0 else @floatCast(f));
            }
            try atoms.append(gpa, @floatFromInt(k));
        }
    }
    var basis: [3][3]f64 = undefined;
    for (&basis, 0..) |*b, j| b.* = cartesian(cell, .{ @floatFromInt(@intFromBool(j == 0)), @floatFromInt(@intFromBool(j == 1)), @floatFromInt(@intFromBool(j == 2)) });
    var out: std.Io.Writer.Allocating = .init(gpa);
    errdefer out.deinit();
    try std.json.Stringify.value(.{ .basis = basis, .sites = sites, .atoms = atoms.items }, .{}, &out.writer);
    return out.toOwnedSlice();
}

test "nickel's cell for a picture" {
    const gpa = std.testing.allocator;
    var cell = try crystal.Cell.init(gpa, 225, .{ 3.524, 3.524, 3.524, 90, 90, 90 }, &.{.{ .z = 28, .xyz = .{ 0, 0, 0 } }});
    defer cell.deinit();
    const text = try info(gpa, &cell);
    defer gpa.free(text);
    const j = try std.json.parseFromSlice(struct { basis: [3][3]f64, sites: []struct { symbol: []const u8, z: u32, colour: []const u8, ball: f32, occupancy: f64 }, atoms: []f32 }, gpa, text, .{});
    defer j.deinit();
    try std.testing.expectApproxEqAbs(@as(f64, 3.524), j.value.basis[0][0], 1e-9);
    try std.testing.expectEqual(@as(usize, 4 * 4), j.value.atoms.len);
    try std.testing.expectEqualStrings("#50d050", j.value.sites[0].colour);
}
