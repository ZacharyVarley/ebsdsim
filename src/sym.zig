//! Point groups: the 32 by number (International Tables order) and a space group's.
const std = @import("std");

/// The point group (1–32) of space group `sg`, or null outside 1–230.
pub fn pointGroupOfSpaceGroup(sg: u32) ?u32 {
    const first = [_]u32{ 1, 2, 3, 6, 10, 16, 25, 47, 75, 81, 83, 89, 99, 111, 123, 143, 147, 149, 156, 162, 168, 174, 175, 177, 183, 187, 191, 195, 200, 207, 215, 221 };
    if (sg < 1 or sg > 230) return null;
    var pg: u32 = 0;
    for (first, 1..) |f, i| {
        if (sg >= f) pg = @intCast(i);
    }
    return pg;
}

pub const point_group_names = [_][]const u8{
    "1",   "-1",  "2",    "m",     "2/m",   "222", "mm2", "mmm", "4",    "-4",   "4/m",
    "422", "4mm", "-42m", "4/mmm", "3",     "-3",  "32",  "3m",  "-3m",  "6",    "-6",
    "6/m", "622", "6mm",  "-6m2",  "6/mmm", "23",  "m-3", "432", "-43m", "m-3m",
};

test "space groups to point groups" {
    try std.testing.expectEqual(@as(?u32, 32), pointGroupOfSpaceGroup(225));
    try std.testing.expectEqual(@as(?u32, 25), pointGroupOfSpaceGroup(186));
    try std.testing.expectEqual(@as(?u32, 1), pointGroupOfSpaceGroup(1));
    try std.testing.expectEqual(@as(?u32, null), pointGroupOfSpaceGroup(231));
    try std.testing.expectEqualStrings("6mm", point_group_names[25 - 1]);
}
