//! Every option of a simulation, with its default. Front ends set them with a JSON object
//! (es_configure): keys are these field names (ebsdsim's keyword arguments, and the keys the
//! .npz file's metadata records them under); absent keys keep their current value. A new option
//! goes here first; both front ends pick it up by name.
const std = @import("std");

/// Where the way out starts that the diffraction sees (transport.zig): at the electron's last elastic
/// collision, at the last one that shook the atom, for the electrons that lost no energy after it, or
/// there for all electrons.
pub const Depth = enum { elastic, thermal_no_loss, thermal };

/// How much work goes into a direction (simulate.zig): more is slower and closer to the full answer.
pub const Level = enum { fast, standard, accurate, highest };

/// The diffraction solver: folded waves for short escape depths and tiles of near beams for long
/// ones (auto), or one of them throughout. All beams, one direction at a time, for the highest level.
pub const Solver = enum { auto, folded, tiles, beams };

pub const Settings = struct {
    /// The beam's energy (kV) and the sample's tilt (degrees): what the energy model takes,
    /// with the crystal's density and composition, to spread the backscattered electrons over
    /// energy loss and depth.
    voltage_kv: f64 = 20,
    sigma_deg: f64 = 70,
    /// The energy-loss bins' width, keV: each bin is solved at its own voltage and weighted by
    /// the share of electrons the energy model puts in it.
    energy_binwidth_keV: f64 = 1,
    /// The share of the backscattered electrons whose bins are simulated, from the least loss
    /// down (1: every bin); the bins kept are reweighted to add up to 1.
    marginal_coverage: f64 = 1,
    /// The band gap of an insulator, eV (0: none, or not known). It holds back the small losses.
    band_gap_ev: f64 = 0,
    depth: Depth = .elastic,
    /// The mean way (nm) the electrons travel out of the crystal after that collision: 0, as the
    /// electrons' transport gives it for each energy bin.
    escape_nm: f64 = 0,
    level: Level = .standard,
    solver: Solver = .auto,
    /// The smallest spacing (nm) of the lattice planes that count; 0: chosen for each crystal and
    /// energy bin, typically 0.02 to 0.03. The ways that the self-check compares with keep to that.
    dmin: f64 = 0,
    /// Measure the error of the level on a few directions before the pattern is computed, and take a
    /// finer one when it is too large (check.zig).
    self_check: bool = true,
    /// The master's Lambert sheets are 2 · halfw + 1 pixels a side; the directions solved are
    /// those of the point group's fundamental sector.
    halfw: u32 = 500,
    /// The pattern of every atom site by itself too, not only of all together.
    per_site: bool = false,
    /// Energy bins are taken from the least loss up, until one changes the pattern (each
    /// normalized to its range) by less than this, relatively; 0: every bin.
    relative_image_stop: f64 = 0.01,

    pub fn apply(self: *Settings, gpa: std.mem.Allocator, json: []const u8) !void {
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, json, .{});
        defer parsed.deinit();
        const obj = switch (parsed.value) {
            .object => |o| o,
            else => return error.ExpectedObject,
        };
        var next = self.*;
        var it = obj.iterator();
        outer: while (it.next()) |kv| {
            inline for (@typeInfo(Settings).@"struct".fields) |f| {
                if (std.mem.eql(u8, kv.key_ptr.*, f.name)) {
                    @field(next, f.name) = try std.json.parseFromValueLeaky(f.type, gpa, kv.value_ptr.*, .{});
                    continue :outer;
                }
            }
            return error.UnknownSetting;
        }
        try next.check();
        self.* = next;
    }

    /// Reject values the simulation cannot run with (rather than clamping them silently).
    pub fn check(self: *const Settings) !void {
        if (!(self.voltage_kv >= 2 and self.voltage_kv <= 32) or !(self.energy_binwidth_keV >= 0.05)) return error.BadSetting;
        if (!(self.sigma_deg >= 0 and self.sigma_deg <= 80)) return error.BadSetting;
        if (!(self.marginal_coverage > 0 and self.marginal_coverage <= 1)) return error.BadSetting;
        if (!(self.band_gap_ev >= 0 and self.band_gap_ev < 20) or !(self.escape_nm >= 0 and self.escape_nm <= 1000)) return error.BadSetting;
        if (self.dmin != 0 and !(self.dmin >= 0.01 and self.dmin <= 0.5)) return error.BadSetting;
        if (self.halfw < 8 or self.halfw > 2000 or !(self.relative_image_stop >= 0)) return error.BadSetting;
    }

    /// The settings as JSON (caller frees).
    pub fn toJson(self: *const Settings, gpa: std.mem.Allocator) ![]u8 {
        var out: std.Io.Writer.Allocating = .init(gpa);
        errdefer out.deinit();
        try std.json.Stringify.value(self.*, .{}, &out.writer);
        return out.toOwnedSlice();
    }
};

test "apply" {
    var s: Settings = .{};
    try s.apply(std.testing.allocator, "{\"halfw\":88,\"level\":\"fast\",\"energy_binwidth_keV\":2.5}");
    try std.testing.expectEqual(@as(u32, 88), s.halfw);
    try std.testing.expectEqual(Level.fast, s.level);
    try std.testing.expectEqual(@as(f64, 2.5), s.energy_binwidth_keV);
    try std.testing.expectError(error.UnknownSetting, s.apply(std.testing.allocator, "{\"nope\":1}"));
    // a rejected value leaves the settings as they were
    try std.testing.expectError(error.BadSetting, s.apply(std.testing.allocator, "{\"halfw\":4,\"voltage_kv\":15}"));
    try std.testing.expectEqual(@as(f64, 20), s.voltage_kv);
    const j = try s.toJson(std.testing.allocator);
    defer std.testing.allocator.free(j);
    try std.testing.expect(std.mem.indexOf(u8, j, "\"halfw\":88") != null);
    try std.testing.expect(std.mem.indexOf(u8, j, "\"level\":\"fast\"") != null);
}
