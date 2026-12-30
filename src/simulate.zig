//! Master patterns simulated from a crystal: how much light of the backscattered electrons leaves
//! in every direction.
//!
//! The transport theory (transport.zig) gives the electrons per energy bin and how far they still
//! travel through the crystal. For every bin, from the least loss up, the diffraction on that way
//! out is solved for the directions of the point group's fundamental sector on the Lambert square
//! (sim/kgrid.zig, diffract.zig), weighted by the bin's share, and added up. The bins stop once one
//! changes the pattern by less than settings.relative_image_stop. The result is the fundamental
//! sector, per site and per bin, and its .npz file (`npz`, ebsdsim's format 3), which `fromNpz`
//! reads back.
const std = @import("std");
const engine_mod = @import("engine.zig");
const crystal = @import("sim/crystal.zig");
const kgrid = @import("sim/kgrid.zig");
const tables = @import("sim/tables.zig");
const rot = @import("rot.zig");
const NpzWriter = @import("io/npz_write.zig").Writer;
const Npz = @import("io/npz.zig").Npz;
const gpu_mod = @import("gpu/gpu.zig");
const diffract = @import("diffract.zig");
const check_mod = @import("check.zig");
const transport = @import("transport.zig");

const Engine = engine_mod.Engine;
const Buf = gpu_mod.Buf;
const Gpu = gpu_mod.Gpu;

/// What a simulation did, for the front ends.
pub const Summary = extern struct {
    /// directions of the fundamental sector, and the sites kept apart (1: all together)
    n_k: u32 = 0,
    n_sites: u32 = 0,
    /// energy bins the electrons give and those solved
    n_bins: u32 = 0,
    n_bins_run: u32 = 0,
    /// directions without a finite answer (their intensity left at zero), over every bin
    failed: u32 = 0,
    /// 1: the bins stopped on settings.relative_image_stop
    stopped: u32 = 0,
    halfw: u32 = 0,
    /// 1: more bins to come
    more: u32 = 0,
    /// the last bin's relative change of the pattern
    last_change: f64 = 0,
    /// the self-check (check.zig): the error, over the pattern's contrast, of the way the pattern is computed
    /// (negative: not measured), of the level that was asked for, and how unsure both are
    off: f64 = -1,
    off_asked: f64 = -1,
    doubt: f64 = -1,
    /// how it is computed: diffract.Rung (0 to 2 the levels, then the finer ones)
    rung: u32 = 0,
    /// 1: the errors are upper bounds
    bound: u32 = 0,
};

pub const Simulation = struct {
    gpa: std.mem.Allocator,
    summary: Summary,
    grid: kgrid.Grid,
    /// the fundamental sector's intensities, direction-major (n_k × n_sites): summed over the
    /// bins, and each bin's own (divided by its weight, as ebsdsim keeps them)
    integrated: []f32,
    per_bin: [][]f32,
    bin_kv: []f32,
    bin_weight: []f32,
    /// the sites' shares (occupancy × multiplicity, normalized)
    site_weight: []f32,
    pg_ops: []rot.Mat3,
    normals: [][3]f64,
    /// the file's metadata (JSON): the crystal, the settings and what the run did
    meta: []u8,

    pub fn deinit(self: *Simulation) void {
        const g = self.gpa;
        self.grid.deinit();
        g.free(self.integrated);
        for (self.per_bin) |b| g.free(b);
        g.free(self.per_bin);
        g.free(self.bin_kv);
        g.free(self.bin_weight);
        g.free(self.site_weight);
        g.free(self.pg_ops);
        g.free(self.normals);
        g.free(self.meta);
    }

    pub fn nBins(self: *const Simulation) usize {
        return self.per_bin.len;
    }

    /// Per direction, the sites combined by their shares.
    fn combined(self: *const Simulation, src: []const f32, out: []f64) void {
        const ns = self.summary.n_sites;
        for (out, 0..) |*v, k| {
            var acc: f64 = 0;
            for (0..ns) |s| acc += @as(f64, self.site_weight[s]) * src[k * ns + s];
            v.* = acc;
        }
    }

    /// Is there such an energy bin, and such a site?
    pub fn has(self: *const Simulation, bin: ?usize, site: ?usize) !void {
        if (bin) |b| if (b >= self.per_bin.len) return error.NoSuchBin;
        if (site) |st| if (st >= self.summary.n_sites) return error.NoSuchSite;
    }

    /// A value per direction, of one energy bin (or of them all, `bin` null) and of one site (or of the sites combined by
    /// their shares, `site` null). Caller frees.
    pub fn values(self: *const Simulation, gpa: std.mem.Allocator, bin: ?usize, site: ?usize) ![]f32 {
        const n = self.grid.khat.len;
        const ns = self.summary.n_sites;
        try self.has(bin, site);
        const src = if (bin) |b| self.per_bin[b] else self.integrated;
        const vals = try gpa.alloc(f32, n);
        errdefer gpa.free(vals);
        if (site) |st| {
            for (vals, 0..) |*v, k| v.* = src[k * ns + st];
        } else {
            const all = try gpa.alloc(f64, n);
            defer gpa.free(all);
            self.combined(src, all);
            for (vals, all) |*v, x| v.* = @floatCast(x);
        }
        return vals;
    }

    /// The .npz file, in ebsdsim's layout (format 3): the fundamental sector as (energy, site,
    /// direction), energy 0 summed over the bins and 1 + b bin b (when there are several), site 0
    /// the sites combined and 1 + s site s (when there are several).
    pub fn npz(self: *const Simulation, gpa: std.mem.Allocator) ![]u8 {
        const n_k = self.grid.khat.len;
        const ns = self.summary.n_sites;
        const nb = self.per_bin.len;
        const e_dim: usize = if (nb > 1) 1 + nb else 1;
        const s_dim: usize = if (ns > 1) 1 + ns else 1;
        const tmp = try gpa.alloc(f64, n_k);
        defer gpa.free(tmp);
        var w = NpzWriter.init(gpa);
        defer w.deinit();
        // (written in place: with every site and bin it is most of the memory)
        const fs = try w.room("fundamental_sector", f32, &.{ e_dim, s_dim, n_k }, n_k * 64 + self.meta.len);
        for (0..e_dim) |e| {
            const src = if (e == 0) self.integrated else self.per_bin[e - 1];
            const slab = fs[e * s_dim * n_k ..][0 .. s_dim * n_k];
            if (ns > 1) {
                self.combined(src, tmp);
                for (0..n_k) |k| slab[k] = @floatCast(tmp[k]);
                for (0..ns) |s| for (0..n_k) |k| {
                    slab[(1 + s) * n_k + k] = src[k * ns + s];
                };
            } else @memcpy(slab, src);
        }
        try w.seal();
        try w.addSlice("fundamental_kij", i32, &.{ n_k, 3 }, std.mem.bytesAsSlice(i32, std.mem.sliceAsBytes(self.grid.kij)));
        try w.addSlice("fundamental_khat", f32, &.{ n_k, 3 }, std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(self.grid.khat)));
        try w.addSlice("pg_operators", f64, &.{ self.pg_ops.len, 3, 3 }, std.mem.bytesAsSlice(f64, std.mem.sliceAsBytes(self.pg_ops)));
        try w.addSlice("fs_normals", f64, &.{ self.normals.len, 3 }, std.mem.bytesAsSlice(f64, std.mem.sliceAsBytes(self.normals)));
        try w.addSlice("bin_voltages_kv", f32, &.{self.bin_kv.len}, self.bin_kv);
        try w.addSlice("bin_weights", f32, &.{self.bin_weight.len}, self.bin_weight);
        try w.addSlice("site_weights", f32, &.{self.site_weight.len}, self.site_weight);
        try w.addSlice("meta_json", u8, &.{self.meta.len}, self.meta);
        return w.finish();
    }
};

/// A master pattern from its .npz file (ebsdsim's layout, formats 1 to 3), as a simulation:
/// what the app shows and saves. The file's metadata is kept as it is.
pub fn fromNpz(gpa: std.mem.Allocator, bytes: []const u8) !Simulation {
    var z = Npz.open(gpa, bytes) catch return error.NotAMasterPattern;
    defer z.deinit();
    var kij_a = (try z.array("fundamental_kij")) orelse return error.NotAMasterPattern;
    defer kij_a.deinit(gpa);
    var ops_a = (try z.array("pg_operators")) orelse return error.NotAMasterPattern;
    defer ops_a.deinit(gpa);
    var nrm_a = (try z.array("fs_normals")) orelse return error.NotAMasterPattern;
    defer nrm_a.deinit(gpa);
    var meta_a = try z.array("meta_json");
    defer if (meta_a) |*x| x.deinit(gpa);
    const n_k = kij_a.shape[0];
    const n_ops = ops_a.shape[0];
    const n_nrm = if (nrm_a.rank == 2) nrm_a.shape[0] else 0;
    if (kij_a.rank != 2 or kij_a.count() != 3 * n_k or ops_a.count() != 9 * n_ops or (nrm_a.rank == 2 and nrm_a.count() != 3 * n_nrm)) return error.NotAMasterPattern;

    // (energy, site, direction): energy 0 summed over the bins, 1 + b bin b when there are
    // several; site 0 the sites combined, 1 + s site s when there are several. Format 1 had the
    // integrated (direction, site) and per-bin (bin, direction, site) arrays apart.
    var ns: usize = 1;
    var nb: usize = 0;
    var integrated: []f32 = &.{};
    var per_bin: std.ArrayList([]f32) = .empty;
    errdefer {
        gpa.free(integrated);
        for (per_bin.items) |p| gpa.free(p);
        per_bin.deinit(gpa);
    }
    if (try z.array("fundamental_sector")) |fs_| {
        var fs = fs_;
        defer fs.deinit(gpa);
        if (fs.rank != 3 or fs.shape[2] != n_k) return error.NotAMasterPattern;
        const e_dim = fs.shape[0];
        const s_dim = fs.shape[1];
        ns = if (s_dim > 1) s_dim - 1 else 1;
        nb = if (e_dim > 1) e_dim - 1 else 0;
        if (metaNumber(if (meta_a) |m| m.data else "", "n_bin_patterns")) |v| nb = @min(@as(usize, @intFromFloat(v)), if (e_dim > 1) e_dim - 1 else 1);
        integrated = try gpa.alloc(f32, n_k * ns);
        const sliceOf = struct {
            fn of(a: *const @import("io/npz.zig").Array, e: usize, s_dim_: usize, ns_: usize, n_k_: usize, out: []f32) void {
                for (0..ns_) |si| {
                    const sidx = if (s_dim_ > 1) 1 + si else 0;
                    for (0..n_k_) |k| out[k * ns_ + si] = @floatCast(a.at((e * s_dim_ + sidx) * n_k_ + k));
                }
            }
        }.of;
        sliceOf(&fs, 0, s_dim, ns, n_k, integrated);
        for (0..nb) |b| {
            const own = try gpa.alloc(f32, n_k * ns);
            errdefer gpa.free(own);
            sliceOf(&fs, if (e_dim > 1) 1 + b else 0, s_dim, ns, n_k, own);
            try per_bin.append(gpa, own);
        }
    } else {
        var fs = (try z.array("integrated_fundamental_sector")) orelse return error.NotAMasterPattern;
        defer fs.deinit(gpa);
        ns = if (fs.rank == 2) fs.shape[1] else 1;
        if (fs.count() != n_k * ns) return error.NotAMasterPattern;
        integrated = try gpa.alloc(f32, n_k * ns);
        for (integrated, 0..) |*v, i| v.* = @floatCast(fs.at(i));
        if (try z.array("bin_fundamental_sector")) |bf_| {
            var bf = bf_;
            defer bf.deinit(gpa);
            nb = if (bf.rank == 3) bf.shape[0] else 0;
            if (bf.count() != nb * n_k * ns) return error.NotAMasterPattern;
            for (0..nb) |b| {
                const own = try gpa.alloc(f32, n_k * ns);
                errdefer gpa.free(own);
                for (own, 0..) |*v, i| v.* = @floatCast(bf.at(b * n_k * ns + i));
                try per_bin.append(gpa, own);
            }
        }
    }

    const kij = try gpa.alloc([3]i32, n_k);
    errdefer gpa.free(kij);
    const khat = try gpa.alloc([3]f32, n_k);
    errdefer gpa.free(khat);
    var hw: u32 = 0;
    for (0..n_k) |i| {
        for (0..3) |c| kij[i][c] = @intFromFloat(kij_a.at(i * 3 + c));
        hw = @max(hw, @as(u32, @intCast(@max(@abs(kij[i][0]), @abs(kij[i][1])))));
    }
    const meta_text: []const u8 = if (meta_a) |m| m.data else "";
    if (metaNumber(meta_text, "halfw")) |h| hw = @intFromFloat(h);
    if (hw < 1 or hw > 4000) return error.NotAMasterPattern;
    var khat_a = try z.array("fundamental_khat");
    defer if (khat_a) |*x| x.deinit(gpa);
    for (0..n_k) |i| {
        if (khat_a) |*x| {
            for (0..3) |c| khat[i][c] = @floatCast(x.at(i * 3 + c));
        } else {
            const d = @import("lambert.zig").squareToSphere(@as(f64, @floatFromInt(kij[i][0])) / @as(f64, @floatFromInt(hw)), @as(f64, @floatFromInt(kij[i][1])) / @as(f64, @floatFromInt(hw)), kij[i][2] < 0);
            khat[i] = .{ @floatCast(d[0]), @floatCast(d[1]), @floatCast(d[2]) };
        }
    }
    const pg_ops = try gpa.alloc(rot.Mat3, n_ops);
    errdefer gpa.free(pg_ops);
    for (0..n_ops) |g| for (0..9) |e| {
        pg_ops[g][e] = ops_a.at(g * 9 + e);
    };
    const normals = try gpa.alloc([3]f64, n_nrm);
    errdefer gpa.free(normals);
    for (0..n_nrm) |i| normals[i] = .{ nrm_a.at(i * 3), nrm_a.at(i * 3 + 1), nrm_a.at(i * 3 + 2) };

    const vectorOf = struct {
        fn of(gpa_: std.mem.Allocator, zz: *Npz, name: []const u8) ![]f32 {
            var a = (try zz.array(name)) orelse return gpa_.alloc(f32, 0);
            defer a.deinit(gpa_);
            const out = try gpa_.alloc(f32, a.count());
            for (out, 0..) |*v, i| v.* = @floatCast(a.at(i));
            return out;
        }
    }.of;
    const bin_kv = try vectorOf(gpa, &z, "bin_voltages_kv");
    errdefer gpa.free(bin_kv);
    const bin_w = try vectorOf(gpa, &z, "bin_weights");
    errdefer gpa.free(bin_w);
    var site_w = try vectorOf(gpa, &z, "site_weights");
    errdefer gpa.free(site_w);
    if (site_w.len != ns) {
        gpa.free(site_w);
        site_w = try gpa.alloc(f32, ns);
        @memset(site_w, 1.0 / @as(f32, @floatFromInt(ns)));
    }
    const meta = try gpa.dupe(u8, meta_text);
    errdefer gpa.free(meta);
    return .{
        .gpa = gpa,
        .summary = .{
            .n_k = @intCast(n_k),
            .n_sites = @intCast(ns),
            .n_bins = @intCast(@max(nb, metaCount(meta_text, "n_mc_bins"))),
            .n_bins_run = @intCast(nb),
            .halfw = hw,
            // (what the run that made it said of itself, when its metadata keeps it)
            .failed = metaCount(meta_text, "fail_k"),
            .stopped = @intFromBool(std.mem.indexOf(u8, meta_text, "\"stopped_by_relative_change\": true") != null or std.mem.indexOf(u8, meta_text, "\"stopped_by_relative_change\":true") != null),
            .last_change = metaNumber(meta_text, "last_relative_change") orelse 0,
        },
        .grid = .{ .gpa = gpa, .halfw = hw, .khat = khat, .kij = kij },
        .integrated = integrated,
        .per_bin = try per_bin.toOwnedSlice(gpa),
        .bin_kv = bin_kv,
        .bin_weight = bin_w,
        .site_weight = site_w,
        .pg_ops = pg_ops,
        .normals = normals,
        .meta = meta,
    };
}

/// A number in a JSON text by its key (the first "key": value), or null.
/// A count in the metadata (0 when it is missing or not a count).
fn metaCount(json: []const u8, key: []const u8) u32 {
    const v = metaNumber(json, key) orelse return 0;
    return if (v >= 0 and v < 4e9) @intFromFloat(v) else 0;
}

fn metaNumber(json: []const u8, key: []const u8) ?f64 {
    var pat_buf: [64]u8 = undefined;
    const pat = std.fmt.bufPrint(&pat_buf, "\"{s}\":", .{key}) catch return null;
    const at = std.mem.indexOf(u8, json, pat) orelse return null;
    var p = at + pat.len;
    while (p < json.len and (json[p] == ' ' or json[p] == '\n')) p += 1;
    var e = p;
    while (e < json.len and (std.ascii.isDigit(json[e]) or json[e] == '.' or json[e] == '-' or json[e] == 'e' or json[e] == 'E' or json[e] == '+')) e += 1;
    return std.fmt.parseFloat(f64, json[p..e]) catch null;
}

/// How many of the bins, from the least loss down, hold `coverage` of the electrons.
fn covered(bins: []const transport.Bin, coverage: f64) usize {
    var total: f64 = 0;
    for (bins) |b| total += b.n;
    var acc: f64 = 0;
    for (bins, 0..) |b, i| {
        acc += b.n;
        if (acc >= coverage * total) return i + 1;
    }
    return bins.len;
}

/// The change the latest bin made to the pattern: before and after (both normalized to their
/// own range), the norm of the difference over the norm of the after (ebsdsim's
/// relative_normalized_view_change).
fn relativeChange(sum: []const f64, delta: []const f64) f64 {
    var lo0: f64 = std.math.inf(f64);
    var hi0: f64 = -std.math.inf(f64);
    var lo1: f64 = std.math.inf(f64);
    var hi1: f64 = -std.math.inf(f64);
    for (sum, delta) |s, d| {
        lo0 = @min(lo0, s);
        hi0 = @max(hi0, s);
        lo1 = @min(lo1, s + d);
        hi1 = @max(hi1, s + d);
    }
    const sp0 = hi0 - lo0;
    const sp1 = hi1 - lo1;
    var dd: f64 = 0;
    var tt: f64 = 0;
    for (sum, delta) |s, d| {
        const a = if (sp0 > 1e-30) (s - lo0) / sp0 else 0;
        const b = if (sp1 > 1e-30) (s + d - lo1) / sp1 else 0;
        dd += (b - a) * (b - a);
        tt += b * b;
    }
    if (!(tt > 1e-60)) return std.math.inf(f64);
    return @sqrt(dd) / @sqrt(tt);
}

/// A simulation under way: `step` solves the next energy bin into the engine's simulation, which
/// can be shown and saved after each.
pub const Run = struct {
    gpa: std.mem.Allocator,
    crystal: diffract.Crystal,
    bins: []transport.Bin,
    /// bins the electrons give in all, and the electrons in the ones simulated
    all: usize,
    electrons: f64,
    source: []u8,
    /// how the bins done were solved
    how: std.ArrayList(diffract.Report) = .empty,
    escape: std.ArrayList(f64) = .empty,
    /// per site: from its share of the crystal's light to the mean light of one emitter × Z²
    scale: []f64,
    dir: Buf = .{},
    out: Buf = .{},
    /// the directions, as the graphics card has them
    v: [][4]f32,
    sum: []f64,
    delta: []f64,
    next: usize = 0,
    way: diffract.Way,
    /// the next bins, as far as they can be done without the graphics card
    ready: std.ArrayList(diffract.Ready) = .empty,
    /// the first bin, for a check at the end
    late: ?diffract.Ready = null,
    /// what it is checked with, and whether that is done
    ways: ?check_mod.Ways = null,
    checked: bool = false,

    /// The self-check of a bin, into the summary.
    /// True when the level is not good enough: then everything begins again, a finer way.
    fn check(self: *Run, e: *Engine, sim: *Simulation) !bool {
        const first = &self.late.?;
        if (self.ways == null) self.ways = try .init(e, &self.crystal, self.bins[0].kv, first.L);
        const c = try check_mod.run(e, &self.crystal, &self.ways.?, first, &sim.grid, self.scale, sim.site_weight, self.bins[0].kv, first.L);
        const m = &sim.summary;
        m.rung = @intFromEnum(c.rung);
        m.off = c.off;
        m.off_asked = c.off_asked;
        m.doubt = c.doubt;
        m.bound = @intFromBool(c.bound);
        self.checked = true;
        self.ways.?.deinit();
        self.ways = null;
        first.deinit();
        self.late = null;
        const way: diffract.Way = .of(c.rung, e.set.solver);
        if (way.rung == self.way.rung) return false;
        self.way = way;
        while (self.ready.items.len > 0) self.drop();
        self.next = 0;
        self.how.clearRetainingCapacity();
        self.escape.clearRetainingCapacity();
        @memset(self.sum, 0);
        @memset(sim.integrated, 0);
        for (sim.per_bin) |b| self.gpa.free(b);
        sim.per_bin = try self.gpa.realloc(sim.per_bin, 0);
        m.n_bins_run = 0;
        m.failed = 0;
        return true;
    }

    fn drop(self: *Run) void {
        var x = self.ready.orderedRemove(0);
        x.deinit();
    }

    /// Have the next `n` bins ready, and their kernels compiled, all at once.
    fn look(self: *Run, e: *Engine, n: usize) !void {
        const s = &e.set;
        var arena: std.heap.ArenaAllocator = .init(self.gpa);
        defer arena.deinit();
        var want: Gpu.Wanted = .{ .a = arena.allocator() };
        while (self.ready.items.len < n and self.next + self.ready.items.len < self.bins.len) {
            const bin = self.bins[self.next + self.ready.items.len];
            const L = escapeOf(s, bin);
            const way = self.way.at(L);
            var x = try self.crystal.ready(bin.kv, L, way.rung, way.solver);
            errdefer x.deinit();
            try self.ready.append(self.gpa, x);
        }
        for (self.ready.items) |*x| try diffract.Crystal.kernels(&e.g, &want, x);
        try e.g.compile(&want);
    }

    pub fn deinit(self: *Run, e: *Engine) void {
        const gpa = self.gpa;
        while (self.ready.items.len > 0) self.drop();
        if (self.late) |*x| x.deinit();
        if (self.ways) |*x| x.deinit();
        self.ready.deinit(gpa);
        self.crystal.deinit();
        gpa.free(self.bins);
        gpa.free(self.source);
        self.how.deinit(gpa);
        self.escape.deinit(gpa);
        gpa.free(self.scale);
        e.g.release(&self.dir);
        e.g.release(&self.out);
        gpa.free(self.v);
        gpa.free(self.sum);
        gpa.free(self.delta);
    }
};

/// Can the crystal's sites be kept apart? The result then has a number for every direction, energy bin and site (and
/// the sums). That must fit the file (without ZIP64 below 4 GB), what a graphics card binds at once (twice a
/// bin's), and memory: in a browser's 4 GB twice, and in Python with every direction of the map in place of
/// the symmetry-independent ones.
fn keeps(sites: usize, bins: usize, n_k: usize, halfw: u32, centro: bool, binding: u64) bool {
    const all = 4 * @as(f64, @floatFromInt((sites + 1) * (bins + 1)));
    const file = all * @as(f64, @floatFromInt(n_k));
    if (@as(u64, 8) * n_k * sites > binding) return false;
    if (@import("builtin").target.cpu.arch.isWasm()) return file < 1.5e9;
    const side = 2 * @as(f64, @floatFromInt(halfw)) + 1;
    return file < 3.5e9 and all * side * side * @as(f64, if (centro) 1 else 2) < 3e9;
}

test "sites are kept apart while they fit" {
    const card = 2 << 30;
    // 16 sites without any symmetry at full size and 20 kV
    try std.testing.expect(keeps(16, 20, 2_000_000, 500, false, card));
    try std.testing.expect(!keeps(16, 20, 2_000_000, 500, false, 128 << 20));
    try std.testing.expect(!keeps(100, 20, 1_000_000, 500, true, card));
    try std.testing.expect(keeps(100, 20, 40_000, 100, true, card));
}

/// Prepare the master pattern of the engine's crystal under its settings.
pub fn begin(e: *Engine) !void {
    const gpa = e.gpa;
    const s = &e.set;
    const cell = if (e.crystal) |*x| x else return error.NoCrystal;
    e.cancel.set(false);
    e.endRun();
    const electrons = try e.backscattered();

    var r: Run = .{ .gpa = gpa, .way = .of(.of(s.level), s.solver), .crystal = undefined, .bins = &.{}, .all = 0, .electrons = 0, .source = &.{}, .scale = &.{}, .v = &.{}, .sum = &.{}, .delta = &.{} };
    var sim: Simulation = .{ .gpa = gpa, .summary = .{}, .grid = try .init(gpa, s.halfw, cell.normals, cell.centro), .integrated = &.{}, .per_bin = &.{}, .bin_kv = &.{}, .bin_weight = &.{}, .site_weight = &.{}, .pg_ops = &.{}, .normals = &.{}, .meta = &.{} };
    errdefer sim.deinit();
    const n_k = sim.grid.khat.len;
    const apart = s.per_site and cell.sites.len > 1;
    if (apart and !keeps(cell.sites.len, @intFromFloat(@ceil(s.voltage_kv / s.energy_binwidth_keV)), n_k, s.halfw, cell.centro, @min(e.g.lim.max_storage_binding, e.g.lim.max_buffer))) return error.TooLargePerSite;
    const ns = if (apart) cell.sites.len else 1;
    r.crystal = try .init(gpa, cell, apart);
    errdefer r.deinit(e);
    r.bins = try electrons.bins(gpa, s.energy_binwidth_keV);
    if (r.bins.len == 0) return error.NoEnergyBins;
    // (these electrons make the pattern, and there are more of them at small losses)
    if (s.depth == .thermal_no_loss) for (r.bins) |*b| {
        b.n = b.n_no_loss;
    };
    r.all = r.bins.len;
    const keep = covered(r.bins, s.marginal_coverage);
    if (keep < r.bins.len) r.bins = try gpa.realloc(r.bins, keep);
    for (r.bins) |b| r.electrons += b.n;
    r.source = try gpa.dupe(u8, e.source);
    r.scale = try gpa.alloc(f64, ns);
    {
        const lat = &r.crystal.lat;
        var total: f64 = 0;
        @memset(r.scale, 0);
        for (lat.atoms) |x| {
            const z: f64 = @floatFromInt(lat.kinds[x.kind].z);
            total += x.occ * z * z;
            r.scale[x.into] += x.occ;
        }
        for (r.scale) |*x| x.* = total / x.*;
    }

    sim.summary = .{ .n_k = @intCast(n_k), .n_sites = @intCast(ns), .n_bins = @intCast(r.bins.len), .halfw = s.halfw, .more = 1 };
    sim.integrated = try gpa.alloc(f32, n_k * ns);
    @memset(sim.integrated, 0);
    sim.site_weight = try gpa.alloc(f32, ns);
    sim.site_weight[0] = 1;
    var tot: f64 = 0;
    for (cell.sites) |si| tot += si.occupancy * @as(f64, @floatFromInt(si.positions.len));
    if (apart) for (cell.sites, sim.site_weight) |si, *w| {
        w.* = @floatCast(si.occupancy * @as(f64, @floatFromInt(si.positions.len)) / tot);
    };
    sim.pg_ops = try gpa.dupe(rot.Mat3, cell.pg_ops);
    sim.normals = try gpa.dupe([3]f64, cell.normals);
    r.sum = try gpa.alloc(f64, n_k);
    @memset(r.sum, 0);
    r.delta = try gpa.alloc(f64, n_k);
    r.dir = e.g.storage(n_k * 16);
    r.out = e.g.storage(n_k * ns * 4);
    r.v = try gpa.alloc([4]f32, n_k);
    for (sim.grid.khat, r.v) |d, *x| x.* = .{ d[0], d[1], d[2], 0 };
    e.g.writeSlice(r.dir, 0, [4]f32, r.v);
    r.crystal.cancel = &e.cancel;
    r.crystal.depth = e.set.depth;
    r.crystal.halfw = s.halfw;
    r.crystal.dmin = s.dmin;
    r.crystal.table = @min(r.crystal.table, e.g.lim.max_storage_binding / 8);
    e.events.log("simulation: space group {d} (point group {s}), {d} directions on a {d} × {d} Lambert square, {d} energy bins from {d} kV", .{ cell.space_group, cell.symbol, n_k, 2 * s.halfw + 1, 2 * s.halfw + 1, r.bins.len, s.voltage_kv });
    const sg = e.g.subgroup();
    var with: [32]u8 = undefined;
    e.events.log("kernels: {s}, up to {d} threads and {d} KB a group", .{ if (sg > 0) std.fmt.bufPrint(&with, "subgroups of {d}", .{sg}) catch "" else "no subgroups", e.g.lim.max_invocations, e.g.lim.max_workgroup_storage / 1024 });
    e.setSimulation(sim);
    e.run = r;
}

/// The kernels that the crystal's pattern takes under the settings, energy bin by energy bin, each where it is needed
/// first: names, one a line, and an empty line after a bin. (Without the self-check's.) Caller frees.
pub fn needs(e: *Engine) ![]u8 {
    try begin(e);
    defer e.endRun();
    const r = &e.run.?;
    var arena: std.heap.ArenaAllocator = .init(e.gpa);
    defer arena.deinit();
    var want: Gpu.Wanted = .{ .a = arena.allocator(), .all = true };
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(e.gpa);
    for (r.bins) |bin| {
        const L = escapeOf(&e.set, bin);
        const way = r.way.at(L);
        var x = try r.crystal.ready(bin.kv, L, way.rung, way.solver);
        defer x.deinit();
        const from = want.keys.items.len;
        try diffract.Crystal.kernels(&e.g, &want, &x);
        for (want.keys.items[from..]) |k| {
            try out.appendSlice(e.gpa, k);
            try out.append(e.gpa, '\n');
        }
        if (x.waves) |*c| try out.print(e.gpa, "work {d}\n", .{c.work()});
        try out.append(e.gpa, '\n');
    }
    return out.toOwnedSlice(e.gpa);
}

/// Directions the solver lost: not a number, or far above all others (a pattern's brightest points
/// are a few times its mean). They get the values of a neighbor. Returns how many there were.
fn mend(gpa: std.mem.Allocator, x: []f32, sites: usize) !u32 {
    const n = x.len / sites;
    const every = @max(n / 2000, 1);
    const some = try gpa.alloc(f32, n / every + 1);
    defer gpa.free(some);
    const most = try gpa.alloc(f32, sites);
    defer gpa.free(most);
    for (most, 0..) |*m, si| {
        var count: usize = 0;
        var k: usize = 0;
        while (k < n) : (k += every) {
            const v = x[k * sites + si];
            if (std.math.isFinite(v)) {
                some[count] = v;
                count += 1;
            }
        }
        std.mem.sort(f32, some[0..count], {}, std.sort.asc(f32));
        m.* = if (count > 0) 30 * some[count / 2] else 0;
    }
    var lost: u32 = 0;
    var good: ?usize = null;
    for (0..n) |k| {
        const here = x[k * sites ..][0..sites];
        const ok = for (here, most) |v, m| {
            if (!(v >= 0 and v <= m)) break false;
        } else true;
        if (ok) {
            // (those lost before the first good one)
            if (good == null) for (0..k) |j| @memcpy(x[j * sites ..][0..sites], here);
            good = k;
        } else {
            lost += 1;
            if (good) |j| @memcpy(here, x[j * sites ..][0..sites]);
        }
    }
    if (good == null) @memset(x, 0);
    return lost;
}

test "lost directions take a neighbor's value" {
    var x = [_]f32{ std.math.nan(f32), 1, 1, 2, 1.2, 2.1, 1e9, 2, 1.1, -std.math.inf(f32), 0.9, 1.9, 1, 2 };
    try std.testing.expectEqual(3, try mend(std.testing.allocator, &x, 2));
    try std.testing.expectEqualSlices(f32, &.{ 1, 2, 1, 2, 1.2, 2.1, 1.2, 2.1, 1.2, 2.1, 0.9, 1.9, 1, 2 }, &x);
}

/// Bins a first run gets ready at once: about as many as a pattern needs before it stops changing.
const AHEAD = 10;

/// The mean way out of a bin's electrons (nm) under the settings.
fn escapeOf(s: *const engine_mod.Settings, b: transport.Bin) f64 {
    if (s.escape_nm > 0) return s.escape_nm;
    const L = switch (s.depth) {
        .elastic => b.elastic,
        .thermal_no_loss => b.thermal_no_loss,
        .thermal => b.thermal,
    };
    return if (L > 0) L else b.elastic;
}

/// Solve the next energy bin; the engine's simulation then holds it. False when it was the last.
pub fn step(e: *Engine) !bool {
    const gpa = e.gpa;
    const s = &e.set;
    const r = if (e.run) |*x| x else return error.NoSimulation;
    const sim = if (e.sim) |*x| x else return error.NoSimulation;
    if (e.cancel.get()) return error.Cancelled;
    // (the first bin is there to look at while this goes on. The first time ever the check's kernels take seconds to compile:
    // the next bins do not wait for them. Folded waves are checked last: nothing hangs on it)
    if (r.next > 0) if (r.late) |*x| if (x.near != null and (r.ways == null or e.g.compiled(&r.ways.?.want))) {
        _ = try r.check(e, sim);
    };
    const bi = r.next;
    const bin = r.bins[bi];
    const n_k = sim.grid.khat.len;
    const ns = sim.summary.n_sites;
    const L = escapeOf(s, bin);
    const known = e.g.pipes.count();
    if (r.ready.items.len == 0) try r.look(e, 1);
    if (bi == 0) sim.summary.rung = @intFromEnum(r.way.rung);
    const looks = bi == 0 and s.self_check and !r.checked;
    const all: diffract.Directions = .{ .v = r.v, .kij = sim.grid.kij };
    var now = r.ready.orderedRemove(0);
    var kept = false;
    defer if (!kept) now.deinit();
    r.crystal.tell = .{ .sink = &e.events, .bin = bi, .bins = r.bins.len };
    defer r.crystal.tell = null;
    var how = try r.crystal.run(&e.g, &now, &r.crystal.layout, all, r.dir, r.out);
    const own = try gpa.alloc(f32, n_k * ns);
    errdefer gpa.free(own);
    e.g.read(r.out, 0, std.mem.sliceAsBytes(own));
    // while the graphics card works, the next bin is made ready (what goes wrong then does so again in its turn)
    e.g.submit();
    r.next = bi + 1;
    if (looks) r.ways = check_mod.Ways.init(e, &r.crystal, bin.kv, L) catch null;
    // (a first run looks further ahead, so that the kernels compile in the background)
    r.look(e, if (bi == 0 and e.g.pipes.count() > known) AHEAD else 1) catch {};
    const first: anyerror!diffract.Report = if (e.g.wait()) how else |err| err;
    if (e.cancel.get()) return error.Cancelled;
    const none = if (first) |_| diffract.dark(own, ns) else |_| 0;
    if (none > 0 or (if (first) |_| false else |err| err == error.WorkDropped)) {
        if (none > 0) e.events.log("simulation: the graphics card left {d} of {d} directions without light and did not say so. Computed again, with small kernels", .{ none, n_k });
        if (none == 0) e.events.log("simulation: the system stopped work of the graphics card. Computed again, in smaller pieces", .{});
        if (r.ways) |*x| x.deinit();
        r.ways = null;
    }
    how = try r.crystal.insist(&e.g, &now, &r.crystal.layout, all, r.dir, r.out, own, first);

    const twice = try r.crystal.again(&e.g, &now, all, own);
    if (e.cancel.get()) return error.Cancelled;
    if (twice > 0) e.events.log("simulation: {d} of {d} directions solved again", .{ twice, n_k });
    sim.summary.failed += try mend(gpa, own, ns);

    if (looks) {
        r.late = now;
        kept = true;
    }
    // the bin's share into the sum; the bin itself kept without its weight
    const w = bin.n / r.electrons;
    for (r.delta, 0..) |*d, k| {
        d.* = 0;
        for (0..ns) |si| {
            const x = &own[k * ns + si];
            x.* = @floatCast(@as(f64, x.*) * r.scale[si]);
            const share = w * @as(f64, x.*);
            sim.integrated[k * ns + si] += @floatCast(share);
            d.* += share * sim.site_weight[si];
        }
    }
    const change = relativeChange(r.sum, r.delta);
    for (r.sum, r.delta) |*a, d| a.* += d;
    try r.how.append(gpa, how);
    try r.escape.append(gpa, L);
    sim.bin_kv = try gpa.realloc(sim.bin_kv, bi + 1);
    sim.bin_kv[bi] = @floatCast(bin.kv);
    sim.bin_weight = try gpa.realloc(sim.bin_weight, bi + 1);
    sim.bin_weight[bi] = @floatCast(w);
    sim.per_bin = try gpa.realloc(sim.per_bin, bi + 1);
    sim.per_bin[bi] = own;
    const sm = &sim.summary;
    sm.last_change = change;
    sm.n_bins_run = @intCast(bi + 1);
    sm.stopped = @intFromBool(s.relative_image_stop > 0 and bi > 0 and change <= s.relative_image_stop);
    sm.more = @intFromBool(sm.stopped == 0 and r.next < r.bins.len);
    e.events.emit(.{ .kind = "progress", .stage = "simulate", .done = r.next * n_k, .total = r.bins.len * n_k, .bin = bi, .bins = r.bins.len, .voltage_kv = bin.kv });
    e.events.log("simulation: bin {d} of {d}, {d} kV ({d:.3} of the electrons), {d:.2} nm to the surface, {s}: the pattern changed by {d:.4}", .{ bi + 1, r.bins.len, bin.kv, w, L, how.text(), change });
    if (bi == 0 and s.dmin > 0) if (now.near) |*x| if (x.missed > 0.01) e.events.log("simulation: the planes closer than {d} nm would move the pattern by about {d:.0} %", .{ s.dmin, 100 * x.missed });
    if (sm.more == 0 and r.late != null) if (try r.check(e, sim)) return step(e);
    const meta = try metaJson(gpa, e, r, sm);
    gpa.free(sim.meta);
    sim.meta = meta;
    if (sm.more == 0) e.endRun();
    return sim.summary.more != 0;
}

/// The file's meta_json: ebsdsim's keys (the run's settings under their own names, the crystal
/// as `cell`, the fundamental sector's axes) and how the crystal was read (`crystal_reading`).
fn metaJson(gpa: std.mem.Allocator, e: *Engine, r: *const Run, sm: *const Summary) ![]u8 {
    const s = &e.set;
    const cell = &e.crystal.?;
    const none: ?u32 = null;
    const Site = struct { index: usize, atomic_number: u32, symbol: []const u8, fract: [3]f64, occupancy: f64, b_iso_angstrom_sq: f64, b_iso_nm_sq: f64, multiplicity: usize };
    const sites = try gpa.alloc(Site, cell.sites.len);
    defer gpa.free(sites);
    for (cell.sites, 0..) |si, i| sites[i] = .{ .index = i, .atomic_number = si.z, .symbol = tables.symbols[si.z - 1], .fract = si.xyz, .occupancy = si.occupancy, .b_iso_angstrom_sq = si.b_nm2 * 100, .b_iso_nm_sq = si.b_nm2, .multiplicity = si.positions.len };
    const deg = 180.0 / std.math.pi;
    const n_bins: usize = sm.n_bins_run;
    const multi_bin = n_bins > 1;
    const multi_site = sm.n_sites > 1;
    const bin_index = try gpa.alloc(usize, n_bins);
    defer gpa.free(bin_index);
    for (bin_index, 0..) |*v, i| v.* = if (multi_bin) 1 + i else 0;
    const site_index = try gpa.alloc(usize, if (multi_site) sm.n_sites else 1);
    defer gpa.free(site_index);
    for (site_index, 0..) |*v, i| v.* = if (multi_site) 1 + i else 0;
    var out: std.Io.Writer.Allocating = .init(gpa);
    errdefer out.deinit();
    const how = try gpa.alloc([]const u8, r.how.items.len);
    defer gpa.free(how);
    for (r.how.items, how) |*x, *t| t.* = x.text();
    try std.json.Stringify.value(.{
        .format = "ebsdsim-master-pattern",
        .format_version = 3,
        .source = r.source,
        .engine = "ebsdsim " ++ engine_mod.version,
        .voltage_kv = s.voltage_kv,
        .grid_size = 2 * s.halfw + 1,
        .halfw = s.halfw,
        .dmin = if (s.dmin > 0) @as(?f64, s.dmin) else null,
        .energy_binwidth_keV = s.energy_binwidth_keV,
        .mode = "bloch",
        .marginal_coverage = s.marginal_coverage,
        .solver = @tagName(s.solver),
        .level = @tagName(s.level),
        .energy_model = "transport equation",
        .depth = @tagName(s.depth),
        .escape_nm = if (s.escape_nm > 0) @as(?f64, s.escape_nm) else null,
        .band_gap_ev = s.band_gap_ev,
        .bin_escape_nm = r.escape.items,
        .bin_solvers = how,
        // settings of the solvers of ebsdsim 0.2, kept for its readers
        .exact_slow_cpu = none,
        .cpu_threads = none,
        .rank = none,
        .correct = none,
        .correction = none,
        .bethe_c_strong = none,
        .bethe_c_weak = none,
        .bethe_c_cutoff = none,
        .dbdiff_sg_cutoff = none,
        .relative_image_stop = s.relative_image_stop,
        .mc_backend = none,
        .sigma_deg = s.sigma_deg,
        .omega_deg = none,
        .mc_n_trajectories = none,
        .mc_converged = none,
        .mc_relative_tol = none,
        .mc_last_relative_change = none,
        .n_mc_bins = r.all,
        .n_bins_run = sm.n_bins_run,
        .n_bin_patterns = sm.n_bins_run,
        .stopped_by_relative_change = sm.stopped != 0,
        // (null when no change could be measured: JSON has no infinity)
        .last_relative_change = if (std.math.isFinite(sm.last_change)) @as(?f64, sm.last_change) else null,
        .pg_num = cell.point_group,
        .pg_symbol = cell.symbol,
        .space_group = cell.space_group,
        .is_centrosymmetric = cell.centro,
        .needs_southern_hemisphere = !cell.centro,
        .n_k = sm.n_k,
        .n_sites = sm.n_sites,
        .n_reflections = none,
        .max_beams = none,
        .max_weak_beams = none,
        .fail_k = sm.failed,
        .cell = .{
            .a_angstrom = cell.a * 10,
            .b_angstrom = cell.b * 10,
            .c_angstrom = cell.c * 10,
            .alpha_deg = cell.alpha * deg,
            .beta_deg = cell.beta * deg,
            .gamma_deg = cell.gamma * deg,
            .volume_angstrom3 = cell.volume * 1000,
            .density_g_cm3 = cell.density,
            .lattice_centering = &[1]u8{cell.centring},
            .space_group = cell.space_group,
            .pg_num = cell.point_group,
            .pg_symbol = cell.symbol,
            .average_atomic_number = cell.average_z,
            .average_atomic_weight = cell.average_a,
            .n_sites = cell.sites.len,
            .sites = sites,
        },
        .array_layout = .{
            .fundamental_sector = [_][]const u8{ "energy", "site", "direction" },
            .fundamental_kij = [_][]const u8{ "direction", "ij_sign" },
            .fundamental_khat = [_][]const u8{ "direction", "xyz" },
            .pg_operators = [_][]const u8{ "op", "row", "col" },
            .fs_normals = [_][]const u8{ "normal", "xyz" },
        },
        .fundamental_sector_axes = .{
            .dims = [_][]const u8{ "energy", "site", "direction" },
            .energy_integrated_index = 0,
            .bin_to_energy_index = bin_index,
            .site_integrated_index = 0,
            .site_to_index = site_index,
        },
    }, .{}, &out.writer);
    // how the crystal was read (the CIF reader's account; JSON already), or null
    out.writer.undo(1);
    try out.writer.writeAll(",\"crystal_reading\":");
    try out.writer.writeAll(if (cell.reading.len > 0) cell.reading else "null");
    try out.writer.writeByte('}');
    return out.toOwnedSlice();
}
