//! The engine both front ends drive. Operations are written as ordinary blocking code: record
//! the GPU schedule, queue the reads of its results, `wait`, compute the result. Natively `wait`
//! polls the device; in the browser the module suspends (JS Promise Integration) while the
//! adapter awaits the GPU. Same code, same schedule.
//!
//! State: the settings, the crystal a master pattern is simulated for, the last simulation (or a
//! master pattern read from an .npz), and what the app's pictures keep on the device.
const std = @import("std");
const gpu_mod = @import("gpu/gpu.zig");
const settings_mod = @import("settings.zig");
const events_mod = @import("events.zig");
const crystal_mod = @import("sim/crystal.zig");
const simulate_mod = @import("simulate.zig");
const transport = @import("transport.zig");
const solid = @import("sim/solid.zig");
const sector = @import("sector.zig");

const Gpu = gpu_mod.Gpu;
const Allocator = std.mem.Allocator;
pub const Settings = settings_mod.Settings;

/// The package's version; python/ebsdsim/_version.py must say the same (the wheel build checks).
pub const version = "0.3.0";

pub const Engine = struct {
    gpa: Allocator,
    dev: *gpu_mod.Backend.Device,
    g: Gpu,
    set: Settings = .{},
    /// the crystal a master pattern is simulated for, and the last simulation (simulate.zig),
    /// or the master pattern last read from a file in its place
    crystal: ?crystal_mod.Cell = null,
    /// what the crystal was read from (a path or a name), for the file's metadata
    source: []u8 = &.{},
    sim: ?simulate_mod.Simulation = null,
    /// the simulation under way, one energy bin at a time
    run: ?simulate_mod.Run = null,
    /// what its pictures share (sector.zig), once one was asked for
    unfold: ?sector.Unfold = null,
    /// the last simulation's .npz file, while the front end copies it
    file: []u8 = &.{},
    /// the last answer about the backscattered electrons, and what it was for
    electrons: ?transport.Electrons = null,
    electrons_key: u64 = 0,
    /// what the losses of every solid share (sim/solid.zig)
    kernel: ?solid.Kernel = null,
    events: events_mod.Sink,
    cancel: @import("cancellation.zig").Flag = .{},
    err_buf: [1024]u8 = undefined,
    err_len: usize = 0,

    pub fn create(gpa: Allocator, dev: *gpu_mod.Backend.Device) !*Engine {
        const self = try gpa.create(Engine);
        errdefer gpa.destroy(self);
        self.* = .{ .gpa = gpa, .dev = dev, .g = undefined, .events = .{ .gpa = gpa } };
        self.g = try Gpu.init(gpa, dev);
        return self;
    }

    pub fn destroy(self: *Engine) void {
        const gpa = self.gpa;
        self.endRun();
        if (self.crystal) |*c| c.deinit();
        gpa.free(self.source);
        gpa.free(self.file);
        if (self.sim) |*x| x.deinit();
        if (self.unfold) |*x| x.deinit(&self.g);
        if (self.electrons) |*x| x.deinit();
        if (self.kernel) |*x| x.deinit(gpa);
        self.events.deinit();
        self.g.deinit();
        gpa.destroy(self);
    }

    // ── errors ──

    pub fn fail(self: *Engine, comptime fmt: []const u8, args: anytype) void {
        const m = std.fmt.bufPrint(&self.err_buf, fmt, args) catch self.err_buf[0..0];
        self.err_len = m.len;
    }

    /// The first engine or GPU error since the last call (copied into `buf`), or 0.
    pub fn takeError(self: *Engine, buf: []u8) usize {
        if (self.g.oversize) |o| {
            const tail = std.fmt.bufPrint(self.err_buf[self.err_len..], " ({s}: {d}×{d}×{d} workgroups, limit {d} per dimension)", .{
                self.g.pipeName(o.pipe), o.n[0], o.n[1], o.n[2], gpu_mod.MAX_GROUPS,
            }) catch "";
            self.err_len += tail.len;
            self.g.oversize = null;
        }
        var m: []const u8 = self.err_buf[0..self.err_len];
        if (m.len == 0) m = self.dev.takeError() orelse "";
        const n = @min(m.len, buf.len);
        @memcpy(buf[0..n], m[0..n]);
        self.err_len = 0;
        return n;
    }

    // ── settings ──

    pub fn configure(self: *Engine, json: []const u8) !void {
        try self.set.apply(self.gpa, json);
    }

    /// Put `cell` in place of the crystal set (the last simulation stays until the next).
    pub fn setCrystal(self: *Engine, cell: crystal_mod.Cell) void {
        self.endRun();
        if (self.crystal) |*c| c.deinit();
        self.crystal = cell;
    }

    /// The backscattered electrons for the crystal and the beam set: computed when either changed.
    pub fn backscattered(self: *Engine) !*const transport.Electrons {
        const c = if (self.crystal) |*x| x else return error.NoCrystal;
        const s = &self.set;
        const atoms = try self.gpa.alloc(solid.Atom, c.sites.len);
        defer self.gpa.free(atoms);
        for (c.sites, atoms) |x, *a| a.* = .{ .z = x.z, .n = x.occupancy * @as(f64, @floatFromInt(x.positions.len)) / c.volume, .b = x.b_nm2 };
        var hash = std.hash.Wyhash.init(0);
        for (atoms) |a| {
            hash.update(std.mem.asBytes(&a.z));
            hash.update(std.mem.asBytes(&[2]f64{ a.n, a.b }));
        }
        hash.update(std.mem.asBytes(&[3]f64{ s.voltage_kv, s.sigma_deg, s.band_gap_ev }));
        const key = hash.final();
        if (self.electrons) |*x| {
            if (self.electrons_key == key) return x;
            x.deinit();
            self.electrons = null;
        }
        if (self.kernel == null) self.kernel = try .init(self.gpa);
        var tries: u32 = 0;
        self.electrons = while (true) : (tries += 1) {
            break transport.solve(self.gpa, &self.g, &self.kernel.?, atoms, s.voltage_kv, s.sigma_deg, s.band_gap_ev) catch |err| {
                if (@as(anyerror, err) == error.WorkDropped and tries < gpu_mod.TRIES) continue;
                return err;
            };
        };
        self.electrons_key = key;
        return &self.electrons.?;
    }

    /// Name what the next crystal is read from.
    pub fn setSource(self: *Engine, source: []const u8) !void {
        const own = try self.gpa.dupe(u8, source);
        self.gpa.free(self.source);
        self.source = own;
    }

    /// Drop what a simulation under way keeps; the bins it has done stay.
    pub fn endRun(self: *Engine) void {
        if (self.run) |*x| x.deinit(self);
        self.run = null;
    }

    /// Put `s` in place of the last simulation.
    pub fn setSimulation(self: *Engine, s: simulate_mod.Simulation) void {
        self.endRun();
        if (self.sim) |*x| x.deinit();
        if (self.unfold) |*x| x.deinit(&self.g);
        self.unfold = null;
        self.sim = s;
    }

    /// The two Lambert sheets (north, then south; normalized to zero mean and unit variance unless `raw`) of one energy bin of the last
    /// simulation (or of them all, `bin` null) and of one site (or of all, `site` null). Caller frees.
    pub fn sheets(self: *Engine, bin: ?usize, site: ?usize, raw: bool) ![]f32 {
        const s = if (self.sim) |*x| x else return error.NoSimulation;
        const vals = try s.values(self.gpa, bin, site);
        defer self.gpa.free(vals);
        var tries: u32 = 0;
        const out = while (true) : (tries += 1) {
            if (self.unfold == null) self.unfold = try .init(self.gpa, &self.g, s.grid.kij, s.grid.halfw, s.pg_ops, s.normals);
            break self.unfold.?.sheets(self.gpa, &self.g, vals) catch |err| {
                if (@as(anyerror, err) != error.WorkDropped or tries == gpu_mod.TRIES) return err;
                self.unfold.?.deinit(&self.g);
                self.unfold = null;
                continue;
            };
        };
        if (!raw) sector.normalize(out);
        return out;
    }
};
