//! NumPy .npz archives (a ZIP of .npy arrays, stored or deflated), read from memory.
const std = @import("std");
const codec = @import("codec.zig");

const Allocator = std.mem.Allocator;

pub const Array = struct {
    /// 'f' float, 'i' signed, 'u' unsigned, 'b' bool, 'S' bytes
    kind: u8 = 0,
    /// bytes per element
    size: u8 = 0,
    /// bytes per element of 'S' (its size is 1: the bytes are read one by one)
    width: usize = 0,
    rank: u8 = 0,
    shape: [8]usize = @splat(1),
    fortran: bool = false,
    big_endian: bool = false,
    data: []u8 = &.{},
    /// the allocation `data` is a tail of
    raw: []u8 = &.{},

    pub fn deinit(self: *Array, gpa: Allocator) void {
        gpa.free(self.raw);
        self.* = .{};
    }

    pub fn count(self: *const Array) usize {
        var n: usize = 1;
        for (self.shape[0..self.rank]) |d| n *= d;
        return n;
    }

    pub fn at(self: *const Array, i: usize) f64 {
        const b = self.data[i * self.size ..][0..self.size];
        const e: std.builtin.Endian = if (self.big_endian) .big else .little;
        return switch (self.kind) {
            'f' => if (self.size == 4) @as(f32, @bitCast(std.mem.readInt(u32, b[0..4], e))) else @bitCast(std.mem.readInt(u64, b[0..8], e)),
            'i' => switch (self.size) {
                1 => @floatFromInt(@as(i8, @bitCast(b[0]))),
                2 => @floatFromInt(std.mem.readInt(i16, b[0..2], e)),
                4 => @floatFromInt(std.mem.readInt(i32, b[0..4], e)),
                else => @floatFromInt(std.mem.readInt(i64, b[0..8], e)),
            },
            else => switch (self.size) {
                1 => @floatFromInt(b[0]),
                2 => @floatFromInt(std.mem.readInt(u16, b[0..2], e)),
                4 => @floatFromInt(std.mem.readInt(u32, b[0..4], e)),
                else => @floatFromInt(std.mem.readInt(u64, b[0..8], e)),
            },
        };
    }
};

const Entry = struct { name: []u8, method: u16, comp: u64, size: u64, local: u64 };

pub const Npz = struct {
    gpa: Allocator,
    bytes: []const u8,
    entries: []Entry,

    /// The archive `bytes` (kept, not copied: they must outlive it).
    pub fn open(gpa: Allocator, bytes: []const u8) !Npz {
        // the end-of-central-directory record is in the last 64 KiB
        const tail_len: usize = @min(bytes.len, 65536 + 22);
        const tail = bytes[bytes.len - tail_len ..];
        var at: ?usize = null;
        var i = tail_len;
        while (i >= 22) {
            i -= 1;
            if (i + 22 <= tail_len and std.mem.readInt(u32, tail[i..][0..4], .little) == 0x06054b50) {
                at = i;
                break;
            }
        }
        const eocd = at orelse return error.NotAZip;
        var n: u64 = std.mem.readInt(u16, tail[eocd + 10 ..][0..2], .little);
        var cd_size: u64 = std.mem.readInt(u32, tail[eocd + 12 ..][0..4], .little);
        var cd_off: u64 = std.mem.readInt(u32, tail[eocd + 16 ..][0..4], .little);
        if (n == 0xffff or cd_off == 0xffffffff) {
            // ZIP64: the locator sits just before the record
            if (eocd < 20 or std.mem.readInt(u32, tail[eocd - 20 ..][0..4], .little) != 0x07064b50) return error.BadZip;
            const z64 = std.mem.readInt(u64, tail[eocd - 12 ..][0..8], .little);
            n = try int(bytes, u64, z64 + 32);
            cd_size = try int(bytes, u64, z64 + 40);
            cd_off = try int(bytes, u64, z64 + 48);
        }
        const cd = try span(bytes, cd_off, cd_size);
        var list: std.ArrayList(Entry) = .empty;
        errdefer {
            for (list.items) |e| gpa.free(e.name);
            list.deinit(gpa);
        }
        var p: usize = 0;
        var k: u64 = 0;
        while (k < n and p + 46 <= cd.len) : (k += 1) {
            if (std.mem.readInt(u32, cd[p..][0..4], .little) != 0x02014b50) return error.BadZip;
            var e: Entry = .{
                .name = undefined,
                .method = std.mem.readInt(u16, cd[p + 10 ..][0..2], .little),
                .comp = std.mem.readInt(u32, cd[p + 20 ..][0..4], .little),
                .size = std.mem.readInt(u32, cd[p + 24 ..][0..4], .little),
                .local = std.mem.readInt(u32, cd[p + 42 ..][0..4], .little),
            };
            const name_len: usize = std.mem.readInt(u16, cd[p + 28 ..][0..2], .little);
            const extra_len: usize = std.mem.readInt(u16, cd[p + 30 ..][0..2], .little);
            const comment_len: usize = std.mem.readInt(u16, cd[p + 32 ..][0..2], .little);
            if (p + 46 + name_len + extra_len + comment_len > cd.len) return error.BadZip;
            // ZIP64 extra field: the 64-bit values of whichever fields are saturated, in order
            var x = p + 46 + name_len;
            const x_end = x + extra_len;
            while (x + 4 <= x_end) {
                const id = std.mem.readInt(u16, cd[x..][0..2], .little);
                const len: usize = std.mem.readInt(u16, cd[x + 2 ..][0..2], .little);
                if (x + 4 + len > x_end) return error.BadZip;
                if (id == 1) {
                    var q = x + 4;
                    for ([_]*u64{ &e.size, &e.comp, &e.local }) |v| {
                        if (v.* != 0xffffffff) continue;
                        if (q + 8 > x + 4 + len) return error.BadZip;
                        v.* = std.mem.readInt(u64, cd[q..][0..8], .little);
                        q += 8;
                    }
                }
                x += 4 + len;
            }
            e.name = try gpa.dupe(u8, cd[p + 46 ..][0..name_len]);
            list.append(gpa, e) catch |err| {
                gpa.free(e.name);
                return err;
            };
            p += 46 + name_len + extra_len + comment_len;
        }
        return .{ .gpa = gpa, .bytes = bytes, .entries = try list.toOwnedSlice(gpa) };
    }

    pub fn deinit(self: *Npz) void {
        for (self.entries) |e| self.gpa.free(e.name);
        self.gpa.free(self.entries);
    }

    pub fn has(self: *const Npz, name: []const u8) bool {
        return self.find(name) != null;
    }

    fn find(self: *const Npz, name: []const u8) ?Entry {
        for (self.entries) |e| {
            if (e.name.len == name.len + 4 and std.mem.startsWith(u8, e.name, name) and std.mem.endsWith(u8, e.name, ".npy")) return e;
        }
        return null;
    }

    /// The array stored as `name`.npy (caller deinits), or null.
    pub fn array(self: *Npz, name: []const u8) !?Array {
        const e = self.find(name) orelse return null;
        const name_len = try int(self.bytes, u16, e.local + 26);
        const extra_len = try int(self.bytes, u16, e.local + 28);
        const start = e.local + 30 + name_len + extra_len;
        const raw = try self.gpa.alloc(u8, std.math.cast(usize, e.size) orelse return error.BadZip);
        errdefer self.gpa.free(raw);
        switch (e.method) {
            0 => @memcpy(raw, try span(self.bytes, start, e.size)),
            8 => try codec.inflate(try span(self.bytes, start, e.comp), raw, true),
            else => return error.UnsupportedZipMethod,
        }
        var a = try parseNpy(raw);
        a.raw = raw;
        return a;
    }
};

/// `len` bytes of `bytes` at `offset`, or BadZip when they run past its end.
fn span(bytes: []const u8, offset: u64, len: u64) ![]const u8 {
    if (offset > bytes.len or len > bytes.len - offset) return error.BadZip;
    return bytes[@intCast(offset)..][0..@intCast(len)];
}

fn int(bytes: []const u8, comptime T: type, offset: u64) !T {
    return std.mem.readInt(T, (try span(bytes, offset, @sizeOf(T)))[0..@sizeOf(T)], .little);
}

fn parseNpy(raw: []u8) !Array {
    if (raw.len < 12 or !std.mem.eql(u8, raw[0..6], "\x93NUMPY")) return error.NotNpy;
    const hl: usize, const hs: usize = if (raw[6] == 1) .{ std.mem.readInt(u16, raw[8..10], .little), 10 } else .{ std.mem.readInt(u32, raw[8..12], .little), 12 };
    if (hl > raw.len - hs) return error.NotNpy;
    const head = raw[hs .. hs + hl];
    var a: Array = .{};
    // 'descr': '<f4'
    const d = std.mem.indexOf(u8, head, "'descr'") orelse return error.NotNpy;
    const q0 = (std.mem.indexOfScalarPos(u8, head, d + 7, '\'') orelse return error.NotNpy) + 1;
    const q1 = std.mem.indexOfScalarPos(u8, head, q0, '\'') orelse return error.NotNpy;
    var descr = head[q0..q1];
    if (descr.len >= 1 and (descr[0] == '<' or descr[0] == '>' or descr[0] == '|' or descr[0] == '=')) {
        a.big_endian = descr[0] == '>';
        descr = descr[1..];
    }
    if (descr.len < 2) return error.UnsupportedNpy;
    a.kind = descr[0];
    a.width = std.fmt.parseInt(usize, descr[1..], 10) catch return error.UnsupportedNpy;
    a.size = if (a.kind == 'S') 1 else std.math.cast(u8, a.width) orelse return error.UnsupportedNpy;
    // (the element sizes `at` reads)
    const known = switch (a.kind) {
        'f' => a.size == 4 or a.size == 8,
        'i', 'u' => a.size == 1 or a.size == 2 or a.size == 4 or a.size == 8,
        'b' => a.size == 1,
        'S' => true,
        else => false,
    };
    if (!known) return error.UnsupportedNpy;
    a.fortran = std.mem.indexOf(u8, head, "'fortran_order': True") != null;
    const s = std.mem.indexOf(u8, head, "'shape'") orelse return error.NotNpy;
    const p0 = (std.mem.indexOfScalarPos(u8, head, s, '(') orelse return error.NotNpy) + 1;
    const p1 = std.mem.indexOfScalarPos(u8, head, p0, ')') orelse return error.NotNpy;
    var it = std.mem.tokenizeAny(u8, head[p0..p1], ", ");
    while (it.next()) |tok| {
        if (a.rank == a.shape.len) return error.UnsupportedNpy;
        a.shape[a.rank] = std.fmt.parseInt(usize, tok, 10) catch return error.NotNpy;
        a.rank += 1;
    }
    a.data = raw[hs + hl ..];
    var bytes: usize = a.width;
    for (a.shape[0..a.rank]) |n| bytes = std.math.mul(usize, bytes, n) catch return error.NotNpy;
    if (a.data.len < bytes) return error.NotNpy;
    return a;
}

test "arrays written are read back as numpy would" {
    const gpa = std.testing.allocator;
    var w = @import("npz_write.zig").Writer.init(gpa);
    defer w.deinit();
    try w.addSlice("fundamental_sector", f32, &.{ 1, 1, 3 }, &.{ 1.5, -2, 3 });
    try w.addSlice("fundamental_kij", i32, &.{ 1, 3 }, &.{ -2, 0, 1 });
    const bytes = try w.finish();
    defer gpa.free(bytes);
    var z = try Npz.open(gpa, bytes);
    defer z.deinit();
    try std.testing.expect(z.has("fundamental_sector") and !z.has("nope"));
    var fs = (try z.array("fundamental_sector")).?;
    defer fs.deinit(gpa);
    try std.testing.expectEqual(@as(u8, 3), fs.rank);
    try std.testing.expectEqual(@as(usize, 3), fs.shape[2]);
    try std.testing.expect(fs.kind == 'f' and fs.size == 4);
    try std.testing.expectEqual(@as(f64, -2), fs.at(1));
    var kij = (try z.array("fundamental_kij")).?;
    defer kij.deinit(gpa);
    try std.testing.expectEqual(@as(f64, -2), kij.at(0));
    try std.testing.expectEqual(@as(f64, 1), kij.at(2));
}

test "malformed archives and arrays are refused, not read past their ends" {
    const testing = std.testing;
    const gpa = testing.allocator;
    // .npy: a version 2 header cut short, element sizes `at` does not read, a shape whose
    // size overflows
    var short = "\x93NUMPY\x02\x00\x10\x00".*;
    try testing.expectError(error.NotNpy, parseNpy(&short));
    for ([_][]const u8{ "<f2", "<i3", "|b4" }) |descr| {
        var buf: [128]u8 = undefined;
        const head = try std.fmt.bufPrint(buf[10..], "{{'descr': '{s}', 'fortran_order': False, 'shape': (1,), }}", .{descr});
        buf[0..10].* = "\x93NUMPY\x01\x00\x00\x00".*;
        std.mem.writeInt(u16, buf[8..10], @intCast(head.len), .little);
        try testing.expectError(error.UnsupportedNpy, parseNpy(buf[0 .. 10 + head.len + 8]));
    }
    var huge = "\x93NUMPY\x01\x00\x3a\x00{'descr': '<f8', 'fortran_order': False, 'shape': (4294967296, 4294967296), }".*;
    std.mem.writeInt(u16, huge[8..10], huge.len - 10, .little);
    try testing.expectError(error.NotNpy, parseNpy(&huge));
    // the ZIP: a name, and a ZIP64 field, longer than the central directory holds
    var w = @import("npz_write.zig").Writer.init(gpa);
    defer w.deinit();
    try w.addSlice("a", f32, &.{2}, &.{ 1, 2 });
    const good = try w.finish();
    defer gpa.free(good);
    const cd = std.mem.indexOf(u8, good, "PK\x01\x02").?;
    for ([_]struct { at: usize, v: u16 }{ .{ .at = 28, .v = 0xffff }, .{ .at = 30, .v = 5 } }) |bad| {
        const b = try gpa.dupe(u8, good);
        defer gpa.free(b);
        std.mem.writeInt(u16, b[cd + bad.at ..][0..2], bad.v, .little);
        if (bad.at == 30) {
            // (a ZIP64 field in the name's place, one byte long where the saturated sizes ask
            // for sixteen)
            std.mem.writeInt(u16, b[cd + 28 ..][0..2], 0, .little);
            @memcpy(b[cd + 46 ..][0..4], "\x01\x00\x01\x00");
            std.mem.writeInt(u32, b[cd + 20 ..][0..4], 0xffffffff, .little);
            std.mem.writeInt(u32, b[cd + 24 ..][0..4], 0xffffffff, .little);
        }
        try testing.expectError(error.BadZip, Npz.open(gpa, b));
    }
}
