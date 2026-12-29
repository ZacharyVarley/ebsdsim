//! Deflate, as NPZ members store it.
const std = @import("std");

/// Inflate `src` (zlib-wrapped, or raw deflate) into `dst`, which must be exactly the output size.
pub fn inflate(src: []const u8, dst: []u8, raw: bool) !void {
    var in: std.Io.Reader = .fixed(src);
    var dec: std.compress.flate.Decompress = .init(&in, if (raw) .raw else .zlib, &.{});
    var out: std.Io.Writer = .fixed(dst);
    const n = dec.reader.streamRemaining(&out) catch return error.BadDeflateStream;
    if (n != dst.len) return error.BadDeflateStream;
}

test "inflate a stored zlib stream" {
    // zlib header, one stored block "hello", adler32
    const src = [_]u8{ 0x78, 0x01, 0x01, 0x05, 0x00, 0xfa, 0xff, 'h', 'e', 'l', 'l', 'o', 0x06, 0x2c, 0x02, 0x15 };
    var out: [5]u8 = undefined;
    try inflate(&src, &out, false);
    try std.testing.expectEqualStrings("hello", &out);
}
