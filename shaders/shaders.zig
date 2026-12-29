//! WGSL sources, embedded at compile time. Each module is one text (one shader module on the
//! device); the kernels of a module are its entry points.
/// The backscattered electrons (transport.zig).
pub const transport = "const LAM = 512u;\n" ++ @embedFile("transport.wgsl");
/// The same with less workgroup memory (16 KB; the tiles need up to 32).
pub const transport_small = "const LAM = 1u;\n" ++ @embedFile("transport.wgsl");

/// The start-up test of subgroups (gpu/gpu.zig).
pub const probe = @embedFile("probe.wgsl");

/// Folded waves: the flights (after the text that sim/fourier.zig writes for a grid), and what turns
/// them into directions (folded.zig).
pub const folded = @embedFile("folded.wgsl");
pub const folded_read = @embedFile("folded_read.wgsl");

/// Tiles of near beams, after the constants that tiles.zig writes.
pub const tiles = @embedFile("tiles.wgsl");
/// What it does per direction, with subgroups.
pub const tiles_sub = @embedFile("tiles_sub.wgsl");

/// All beams, one direction at a time (beams.zig), with the short transforms before its second part.
pub const beams = @embedFile("beams.wgsl");

/// Light of one escape length from two solvers (diffract.zig).
pub const join = @embedFile("join.wgsl");

/// A pattern's two sheets from its fundamental sector (sector.zig).
pub const sheets = @embedFile("sheets.wgsl");

/// Every module by name (tests/check_shaders.py builds each entry point of each).
pub const modules = .{
    .{ "transport", transport },
    .{ "transport_small", transport_small },
    .{ "folded_read", folded_read },
    .{ "join", join },
    .{ "sheets", sheets },
};
