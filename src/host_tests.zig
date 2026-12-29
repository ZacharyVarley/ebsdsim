//! Everything that needs no GPU, for the unit tests (`zig build test`).
test {
    _ = @import("sim/group.zig");
    _ = @import("sim/cif.zig");
    _ = @import("sim/crystal.zig");
    _ = @import("sim/kgrid.zig");
    _ = @import("sim/lattice.zig");
    _ = @import("sim/optic.zig");
    _ = @import("sim/fourier.zig");
    _ = @import("sim/cellframe.zig");
    _ = @import("sym.zig");
    _ = @import("rot.zig");
    _ = @import("lambert.zig");
    _ = @import("sector.zig");
    _ = @import("settings.zig");
    _ = @import("library.zig");
    _ = @import("tiles.zig");
    _ = @import("stubborn.zig");
    _ = @import("check.zig");
    _ = @import("simulate.zig");
    _ = @import("folded.zig");
    _ = @import("io/codec.zig");
    _ = @import("io/npz.zig");
    _ = @import("io/npz_write.zig");
}
