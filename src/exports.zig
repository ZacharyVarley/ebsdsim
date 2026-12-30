//! The engine's C ABI, shared by the native library (Python, ctypes) and the browser module
//! (web/ebsdsim.js). Root-specific functions (creation, allocation) live in native_api.zig and
//! web_api.zig. Every call returns 0 (or a count or size) on success and a negative value on
//! failure; es_error says why. Calls that wait for the GPU block natively and suspend in the
//! browser.
//!
//! Result structs are mirrored in web/ebsdsim.js (byte offsets) and python/ebsdsim/_native.py
//! (ctypes.Structure): append fields at the end and update all three together.
const std = @import("std");
const engine = @import("engine.zig");
const gpu_mod = @import("gpu/gpu.zig");
const crystal_mod = @import("sim/crystal.zig");
const cif_mod = @import("sim/cif.zig");
const simulate_mod = @import("simulate.zig");
const sim_tables = @import("sim/tables.zig");
const folded = @import("folded.zig");
const beams = @import("beams.zig");
const tiles = @import("tiles.zig");

const Engine = engine.Engine;

fn failed(e: *Engine, what: []const u8, err: anyerror) i32 {
    e.fail("{s}: {s}", .{ what, @errorName(err) });
    return -1;
}

/// Copy `bytes` into `out` when `cap` holds them; their length either way.
fn give(bytes: []const u8, out: ?[*]u8, cap: usize) i64 {
    if (out) |o| if (cap >= bytes.len) @memcpy(o[0..bytes.len], bytes);
    return @intCast(bytes.len);
}

export fn es_adapter(e: *Engine, buf: [*]u8, cap: usize) usize {
    const s = e.dev.info();
    const n = @min(s.len, cap);
    @memcpy(buf[0..n], s[0..n]);
    return n;
}

/// The last error of this engine (or the GPU) into buf; returns its length.
export fn es_error(e: *Engine, buf: [*]u8, cap: usize) usize {
    return e.takeError(buf[0..cap]);
}

/// Apply settings (a JSON object; see settings.zig).
export fn es_configure(e: *Engine, json: [*]const u8, len: usize) i32 {
    e.configure(json[0..len]) catch |err| return failed(e, "configure", err);
    return 0;
}

/// The current settings as JSON into buf; returns the full length (retry with a larger buf if
/// it exceeds cap).
export fn es_settings(e: *Engine, buf: [*]u8, cap: usize) usize {
    const j = e.set.toJson(e.gpa) catch return 0;
    defer e.gpa.free(j);
    @memcpy(buf[0..@min(cap, j.len)], j[0..@min(cap, j.len)]);
    return j.len;
}

/// Queued progress events (native), newline-separated JSON; returns the bytes copied.
export fn es_events(e: *Engine, buf: [*]u8, cap: usize) usize {
    return e.events.take(buf[0..cap]);
}

/// Ask the running simulation to stop at its next tile (it is then dropped). Every call that
/// starts work clears the request first.
export fn es_cancel(e: *Engine) void {
    e.cancel.set(true);
}

// ── the crystal ──

/// Set the crystal from a CIF's text (sim/cif.zig: taken into the standard setting; a file that
/// disagrees with itself is refused, the last error saying why). `source` names it in the
/// file's metadata (its path, or its name).
export fn es_read_cif(e: *Engine, text: [*]const u8, len: usize, source: [*]const u8, source_len: usize) i32 {
    var arena: std.heap.ArenaAllocator = .init(e.gpa);
    defer arena.deinit();
    var r: cif_mod.Reader = .{ .arena = arena.allocator() };
    const s = r.read(text[0..len]) catch |err| {
        if (err != error.Symmetry) return failed(e, "read_cif", err);
        e.fail("read_cif: {s}", .{r.why()});
        return -1;
    };
    const sites = arena.allocator().alloc(crystal_mod.Site, s.sites.len) catch |err| return failed(e, "read_cif", err);
    for (s.sites, sites) |a, *b| {
        if (a.z == 0 or a.z > sim_tables.n_elements) {
            e.fail("read_cif: {s} (site {s}) has no tabulated scattering factors (elements 1 to {d} have)", .{ a.symbol, a.label, sim_tables.n_elements });
            return -1;
        }
        b.* = .{ .z = a.z, .xyz = a.xyz, .occupancy = a.occupancy, .b_iso = a.u_iso * 8 * std.math.pi * std.math.pi };
    }
    var cell = crystal_mod.Cell.init(e.gpa, s.number, s.cell, sites) catch |err| return failed(e, "read_cif", err);
    cell.reading = cif_mod.account(&s, e.gpa) catch |err| {
        cell.deinit();
        return failed(e, "read_cif", err);
    };
    e.setSource(source[0..source_len]) catch |err| {
        cell.deinit();
        return failed(e, "read_cif", err);
    };
    e.setCrystal(cell);
    return 0;
}

/// Set the crystal from JSON, already in its standard setting: {"space_group": n, "cell": [a,
/// b, c, α, β, γ] (Å, degrees), "sites": [{"z": Z or "symbol": "Ni", "xyz": [x, y, z],
/// "occupancy": 1, "b_iso": Å² (0: the default)}, …], "source": a name for the file's
/// metadata}.
export fn es_set_crystal(e: *Engine, json: [*]const u8, len: usize) i32 {
    const Site = struct { z: u32 = 0, symbol: []const u8 = "", xyz: [3]f64, occupancy: f64 = 1, b_iso: f64 = 0 };
    const In = struct { space_group: u32, cell: [6]f64, sites: []const Site, source: []const u8 = "" };
    const parsed = std.json.parseFromSlice(In, e.gpa, json[0..len], .{ .ignore_unknown_fields = true }) catch |err| return failed(e, "set_crystal", err);
    defer parsed.deinit();
    const sites = e.gpa.alloc(crystal_mod.Site, parsed.value.sites.len) catch |err| return failed(e, "set_crystal", err);
    defer e.gpa.free(sites);
    for (parsed.value.sites, 0..) |s, i| {
        var z = s.z;
        if (z == 0) {
            // (an ion's charge or a label's number after the symbol: "Ga3+", "O1")
            var end: usize = 0;
            while (end < s.symbol.len and std.ascii.isAlphabetic(s.symbol[end])) end += 1;
            for (sim_tables.symbols, 1..) |sy, zi| if (std.ascii.eqlIgnoreCase(sy, s.symbol[0..end])) {
                z = @intCast(zi);
            };
        }
        if (z == 0 or z > sim_tables.n_elements) {
            e.fail("set_crystal: site {d}: {s} has no tabulated scattering factors (elements 1 to {d} have)", .{ i, if (s.symbol.len > 0) s.symbol else "?", sim_tables.n_elements });
            return -1;
        }
        if (!(s.occupancy > 0 and s.occupancy <= 1)) {
            e.fail("set_crystal: site {d}: an occupancy is a share, above 0 and at most 1", .{i});
            return -1;
        }
        sites[i] = .{ .z = z, .xyz = s.xyz, .occupancy = s.occupancy, .b_iso = s.b_iso };
    }
    const cell = crystal_mod.Cell.init(e.gpa, parsed.value.space_group, parsed.value.cell, sites) catch |err| return failed(e, "set_crystal", err);
    e.setSource(parsed.value.source) catch |err| return failed(e, "set_crystal", err);
    e.setCrystal(cell);
    return 0;
}

/// Change the crystal set: {"cell": [a, b, c, α, β, γ] (Å, degrees; what its family ties
/// follows the free parameters), "sites": [{"occupancy": …, "b_iso": Å²}, …] (one a site, in
/// order; either may be left out)}; how it was read is kept.
export fn es_edit_crystal(e: *Engine, json: [*]const u8, len: usize) i32 {
    const c = if (e.crystal) |*x| x else return failed(e, "edit_crystal", error.NoCrystal);
    const SiteEdit = struct { occupancy: ?f64 = null, b_iso: ?f64 = null };
    const In = struct { cell: ?[6]f64 = null, sites: ?[]const SiteEdit = null };
    const parsed = std.json.parseFromSlice(In, e.gpa, json[0..len], .{ .ignore_unknown_fields = true }) catch |err| return failed(e, "edit_crystal", err);
    defer parsed.deinit();
    const deg = 180.0 / std.math.pi;
    var cell: [6]f64 = .{ c.a * 10, c.b * 10, c.c * 10, c.alpha * deg, c.beta * deg, c.gamma * deg };
    if (parsed.value.cell) |given| cell = crystal_mod.constrained(c.space_group, given);
    for (cell[0..3]) |v| if (!(v > 0 and v < 1000)) {
        e.fail("edit_crystal: a, b and c must be positive (Å)", .{});
        return -1;
    };
    for (cell[3..6]) |v| if (!(v > 0 and v < 180)) {
        e.fail("edit_crystal: the angles must be between 0 and 180°", .{});
        return -1;
    };
    const sites = e.gpa.alloc(crystal_mod.Site, c.sites.len) catch |err| return failed(e, "edit_crystal", err);
    defer e.gpa.free(sites);
    for (c.sites, sites) |s, *o| o.* = .{ .z = s.z, .xyz = s.xyz, .occupancy = s.occupancy, .b_iso = s.b_nm2 * 100 };
    if (parsed.value.sites) |edits| {
        if (edits.len != sites.len) {
            e.fail("edit_crystal: {d} sites given, the crystal has {d}", .{ edits.len, sites.len });
            return -1;
        }
        for (edits, sites) |x, *o| {
            if (x.occupancy) |v| {
                if (!(v > 0 and v <= 1)) {
                    e.fail("edit_crystal: an occupancy is a share, above 0 and at most 1", .{});
                    return -1;
                }
                o.occupancy = v;
            }
            if (x.b_iso) |v| {
                if (!(v > 0 and v < 100)) {
                    e.fail("edit_crystal: a B factor is positive (Å²)", .{});
                    return -1;
                }
                o.b_iso = v;
            }
        }
    }
    var next = crystal_mod.Cell.init(e.gpa, c.space_group, cell, sites) catch |err| return failed(e, "edit_crystal", err);
    next.reading = e.gpa.dupe(u8, c.reading) catch |err| {
        next.deinit();
        return failed(e, "edit_crystal", err);
    };
    e.setCrystal(next);
    return 0;
}

/// The crystal set, as JSON (crystal.zig's Cell.json): its length in bytes (copied when `cap`
/// suffices), or −1 when there is none.
export fn es_crystal(e: *Engine, out: ?[*]u8, cap: usize) i64 {
    const c = if (e.crystal) |*x| x else return failed(e, "crystal", error.NoCrystal);
    const bytes = c.json(e.gpa) catch |err| return failed(e, "crystal", err);
    defer e.gpa.free(bytes);
    return give(bytes, out, cap);
}

/// The crystal's cell (`cells` of them along each lattice vector) as the app draws it
/// (sim/cellframe.zig info), as JSON: its length in bytes (copied when `cap` suffices), or −1.
export fn es_cell_info(e: *Engine, out: ?[*]u8, cap: usize) i64 {
    const c = if (e.crystal) |*x| x else return failed(e, "cell_info", error.NoCrystal);
    const bytes = @import("sim/cellframe.zig").info(e.gpa, c) catch |err| return failed(e, "cell_info", err);
    defer e.gpa.free(bytes);
    return give(bytes, out, cap);
}

/// The backscattered electrons of the crystal under the settings voltage_kv, sigma_deg,
/// band_gap_ev and energy_binwidth_keV (transport.zig), as JSON: its length in bytes (copied when
/// `cap` suffices), or −1. Computed once for the same input.
export fn es_electrons(e: *Engine, out: ?[*]u8, cap: usize) i64 {
    const r = e.backscattered() catch |err| return failed(e, "electrons", err);
    const bytes = r.json(e.gpa, e.set.energy_binwidth_keV) catch |err| return failed(e, "electrons", err);
    defer e.gpa.free(bytes);
    return give(bytes, out, cap);
}

/// The light in `n` directions (unit vectors out of the crystal, 3 f32 each, in the crystal's
/// Cartesian frame) at `kv` and the escape length `nm`, under the settings level and solver:
/// `out` gets n × sites f32. Every `per` directions in a row are neighbors. For tests. Returns 0; how it was computed is an event.
export fn es_light(e: *Engine, kv: f64, nm: f64, dirs: [*]const f32, n: u32, per: u32, out: [*]f32) i32 {
    const c = if (e.crystal) |*x| x else return failed(e, "light", error.NoCrystal);
    lightOf(e, c, kv, nm, dirs, n, per, out) catch |err| return failed(e, "light", err);
    return 0;
}

fn lightOf(e: *Engine, c: *const crystal_mod.Cell, kv: f64, nm: f64, dirs: [*]const f32, n: u32, per: u32, out: [*]f32) !void {
    var x: @import("diffract.zig").Crystal = try .init(e.gpa, c, true);
    x.depth = e.set.depth;
    x.dmin = e.set.dmin;
    x.table = @min(x.table, e.g.lim.max_storage_binding / 8);
    defer x.deinit();
    const v = try e.gpa.alloc([4]f32, n);
    defer e.gpa.free(v);
    for (v, 0..) |*d, i| d.* = .{ dirs[3 * i], dirs[3 * i + 1], dirs[3 * i + 2], 0 };
    var dir = e.g.storage(@as(u64, n) * 16);
    defer e.g.release(&dir);
    e.g.writeSlice(dir, 0, [4]f32, v);
    const way: @import("diffract.zig").Way = .of(.of(e.set.level), e.set.solver);
    const rep = try x.light(&e.g, kv, nm, way.rung, way.solver, .{ .v = v, .kij = null, .per = @max(per, 1) }, dir, out[0 .. n * c.sites.len]);
    e.events.log("light at {d} kV, {d:.2} nm: {s}, {d} directions solved again", .{ kv, nm, rep.text(), rep.again });
}

// ── the master pattern ──

/// Simulate the crystal's master pattern under the settings; the engine keeps it.
export fn es_simulate(e: *Engine, out: *simulate_mod.Summary) i32 {
    const r = es_simulate_begin(e, out);
    if (r != 0) return r;
    while (true) {
        const n = es_simulate_step(e, out);
        if (n <= 0) return n;
    }
}

/// Prepare that simulation, to be run one energy bin at a time (es_simulate_step). It takes the
/// place of the last one.
export fn es_simulate_begin(e: *Engine, out: *simulate_mod.Summary) i32 {
    simulate_mod.begin(e) catch |err| return failed(e, "simulate", err);
    out.* = e.sim.?.summary;
    return 0;
}

/// Solve the next energy bin: 1 when more follow, 0 after the last. In between the bins done so
/// far can be shown and saved like a finished simulation. A failure drops the run, not the bins.
export fn es_simulate_step(e: *Engine, out: *simulate_mod.Summary) i32 {
    const more = simulate_mod.step(e) catch |err| {
        e.endRun();
        return failed(e, "simulate", err);
    };
    out.* = e.sim.?.summary;
    return @intFromBool(more);
}

/// Read a master pattern from an .npz file's bytes in place of the last simulation (the app
/// shows and saves it as one).
export fn es_load_npz(e: *Engine, bytes: [*]const u8, len: usize, out: *simulate_mod.Summary) i32 {
    const s = simulate_mod.fromNpz(e.gpa, bytes[0..len]) catch |err| return failed(e, "load_npz", err);
    e.setSimulation(s);
    out.* = s.summary;
    return 0;
}

/// The last simulation's metadata (the .npz file's meta_json): its length in bytes (copied when
/// `cap` suffices), or −1.
export fn es_meta(e: *Engine, out: ?[*]u8, cap: usize) i64 {
    const s = if (e.sim) |*x| x else return failed(e, "meta", error.NoSimulation);
    return give(s.meta, out, cap);
}

/// The last simulation as an .npz file (ebsdsim's format 3): its length in bytes, or −1. `at` gets its place in
/// the engine's memory, where it stays until the next call. Without `at` only the one kept is dropped.
export fn es_npz(e: *Engine, at: ?*[*]const u8) i64 {
    e.gpa.free(e.file);
    e.file = &.{};
    const p = at orelse return 0;
    const s = if (e.sim) |*x| x else return failed(e, "npz", error.NoSimulation);
    e.file = s.npz(e.gpa) catch |err| return failed(e, "npz", err);
    p.* = e.file.ptr;
    return @intCast(e.file.len);
}

/// The last simulation's master as two Lambert sheets (north, then south), side × side each,
/// normalized to zero mean and unit variance unless `raw`: of energy bin `bin` (−1: all) and site
/// `site` (−1: the sites combined). Returns the side (the sheets copied when `cap` floats suffice),
/// or −1.
export fn es_sheets(e: *Engine, bin: i32, site: i32, raw: u32, out: ?[*]f32, cap: usize) i32 {
    const s = if (e.sim) |*x| x else return failed(e, "sheets", error.NoSimulation);
    const b: ?usize = if (bin >= 0) @intCast(bin) else null;
    const k: ?usize = if (site >= 0) @intCast(site) else null;
    if (out) |o| {
        const sh = e.sheets(b, k, raw != 0) catch |err| return failed(e, "sheets", err);
        defer e.gpa.free(sh);
        if (cap >= sh.len) @memcpy(o[0..sh.len], sh);
    } else s.has(b, k) catch |err| return failed(e, "sheets", err);
    return @intCast(2 * s.grid.halfw + 1);
}

/// The bounding normals of the last simulation's fundamental sector, x, y, z of each: a direction is
/// inside when it is on the positive side of all. Returns how many (copied when `cap` numbers
/// suffice; 0: the whole sphere), or −1.
export fn es_sector(e: *Engine, out: ?[*]f64, cap: usize) i32 {
    const s = if (e.sim) |*x| x else return failed(e, "sector", error.NoSimulation);
    if (out) |o| if (cap >= 3 * s.normals.len) for (s.normals, 0..) |n, i| {
        o[3 * i ..][0..3].* = n;
    };
    return @intCast(s.normals.len);
}

// ── the crystal library (library.zig), apart from the engine ──

const Library = @import("library.zig").Library;
const library_memory = if (gpu_mod.is_web) std.heap.wasm_allocator else std.heap.smp_allocator;

/// Read the library from its file's bytes; null when they are none. For the browser and Python,
/// which find the file.
export fn es_library_open(bytes: [*]const u8, len: usize) ?*Library {
    return Library.open(library_memory, bytes[0..len]) catch null;
}

export fn es_library_close(l: *Library) void {
    l.deinit();
}

/// Search it (`json`: library.zig Query): how many entries were found, or −1 when the query is not
/// understood.
export fn es_library_search(l: *Library, json: [*]const u8, len: usize) i64 {
    const q = std.json.parseFromSlice(@import("library.zig").Query, l.gpa, json[0..len], .{}) catch return -1;
    defer q.deinit();
    return @intCast(l.search(q.value) catch return -1);
}

/// `count` of the entries found, from the `from`th on, as a JSON list: its length in bytes (copied
/// when `cap` suffices), or −1.
export fn es_library_rows(l: *Library, from: usize, count: usize, out: ?[*]u8, cap: usize) i64 {
    const bytes = l.rows(l.gpa, from, count) catch return -1;
    defer l.gpa.free(bytes);
    return give(bytes, out, cap);
}

/// The entry with this COD number as a CIF file: its length in bytes (copied when `cap` suffices), or
/// −1 when there is none.
export fn es_library_cif(l: *Library, cod_id: u32, out: ?[*]u8, cap: usize) i64 {
    const bytes = l.cif(l.gpa, cod_id) catch return -1;
    defer l.gpa.free(bytes);
    return give(bytes, out, cap);
}

// ── the GPU ──

/// Compile `code` and build `entry` (natively): 0, or the length of the compiler's message.
export fn es_compile_wgsl(e: *Engine, code: [*]const u8, code_len: usize, entry: [*]const u8, entry_len: usize, msg: [*]u8, cap: usize) i32 {
    if (comptime gpu_mod.is_web) {
        return -1;
    } else {
        _ = e.g.dev.createPipeline(code[0..code_len], entry[0..entry_len]) catch {
            const m = e.g.dev.failMessage();
            const src = if (m.len > 0) m else "failed";
            const n = @min(src.len, cap);
            @memcpy(msg[0..n], src[0..n]);
            _ = e.g.dev.takeError();
            return @intCast(@max(n, 1));
        };
        return 0;
    }
}

/// The WGSL of a shader module by index (the same text the engine compiles); returns its
/// length, 0 past the last module. `name` receives the module's name.
export fn es_shader(index: u32, name: [*]u8, name_cap: usize, buf: ?[*]u8, cap: usize) usize {
    const shaders = @import("shaders");
    inline for (shaders.modules, 0..) |m, i| {
        if (i == index) {
            const nm: []const u8 = m[0];
            const code: []const u8 = m[1];
            const k = @min(nm.len, name_cap - 1);
            @memcpy(name[0..k], nm[0..k]);
            name[k] = 0;
            if (buf) |b| if (cap >= code.len) @memcpy(b[0..code.len], code);
            return code.len;
        }
    }
    // the modules written for a plan or a grid, one example of each kind ("module/entry": only
    // that entry is ever built from this text)
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const code = (switch (index - shaders.modules.len) {
        0 => example(name, name_cap, "tiles_128_into_128", tiles.source(a, tiles.plans.fast, 128, .{}, true, "")),
        1 => example(name, name_cap, "tiles_192_into_96", tiles.source(a, tiles.plans.standard, 96, .{}, false, "")),
        2 => example(name, name_cap, "tiles_192_into_16", tiles.source(a, tiles.plans.accurate, 16, .{}, false, "")),
        3 => example(name, name_cap, "tiles_192_into_16_wide", tiles.source(a, tiles.plans.standard, 16, .{ .sg = 32, .px = 16, .sums = 64, .memory = 32768 }, false, "")),
        4 => example(name, name_cap, "tiles_256_into_192", tiles.source(a, tiles.plans.careful, 192, .{ .px = 4 }, true, "")),
        5 => example(name, name_cap, "tiles_256_into_192_fold", tiles.source(a, tiles.plans.careful, 192, .{}, false, "")),
        6 => example(name, name_cap, "tiles_128_subgroups/solve", tiles.source(a, tiles.plans.fast, 16, .{ .sg = 32, .px = 16 }, true, "")),
        7 => example(name, name_cap, "tiles_192_subgroups/solve", tiles.source(a, tiles.plans.standard, 16, .{ .sg = 32, .px = 16 }, true, "")),
        8 => example(name, name_cap, "tiles_256_subgroups/solve", tiles.source(a, tiles.plans.careful, 16, .{ .sg = 32, .px = 8 }, true, "")),
        // (these two serve every grid)
        9 => example(name, name_cap, "folded/plane", folded.source(a, 4, 3, .chip, .plane, 32768)),
        10 => example(name, name_cap, "folded/flight", folded.source(a, 4, 3, .chip, .flight, 32768)),
        11 => example(name, name_cap, "folded_36x30/wave", folded.source(a, 4, 3, .chip, .wave, 32768)),
        12 => example(name, name_cap, "folded_120x60/wave", folded.source(a, 11, 7, .chip, .wave, 32768)),
        13 => example(name, name_cap, "folded_128x120_registers/wave", folded.source(a, 12, 11, .registers, .wave, 32768)),
        15 => example(name, name_cap, "beams_lines_of_48", beams.source(a, 48)),
        16 => example(name, name_cap, "beams", beams.source(a, 0)),
        14 => example(name, name_cap, "folded_160x120_storage/wave", folded.source(a, 14, 11, .storage, .wave, 32768)),
        else => return 0,
    }) catch return 0;
    if (buf) |b| if (cap >= code.len) @memcpy(b[0..code.len], code);
    return code.len;
}

fn example(name: [*]u8, cap: usize, is: []const u8, text: anyerror![]u8) ![]u8 {
    const k = @min(is.len, cap - 1);
    @memcpy(name[0..k], is[0..k]);
    name[k] = 0;
    return text;
}

/// Hold the engine to a smaller graphics card, for tests: threads and bytes of a workgroup, and
/// whether to use subgroups (2: yes, and the large kernels of tiles do no work). Before anything is computed.
export fn es_limit(e: *Engine, threads: u32, bytes: u32, subgroups: u32) void {
    e.g.lim.max_invocations = @min(e.g.lim.max_invocations, threads);
    e.g.lim.max_workgroup_storage = @min(e.g.lim.max_workgroup_storage, bytes);
    if (subgroups == 0) e.g.sg = 0;
    e.g.faulty = subgroups == 2;
}

/// Have the `n`th submission from now get lost without a word, as when the system stops it, for tests (native only).
export fn es_lose(e: *Engine, n: u32) void {
    if (comptime @import("builtin").cpu.arch == .wasm32) return;
    e.g.dev.watch = true;
    e.g.dev.lose = e.g.dev.sent + n;
}

/// Whether the light of all atoms together comes from a matrix (src/tiles.zig), for tests: 0 never, 1 where it is less
/// work, 2 wherever it can.
export fn es_matrix(when: u32) void {
    @import("tiles.zig").use_matrix = @enumFromInt(@min(when, 2));
}

/// The kernels that a simulation of the crystal set would take (simulate.zig `needs`): the length of the text, copied when
/// `cap` suffices, or −1. For tests.
export fn es_needs(e: *Engine, out: ?[*]u8, cap: usize) i64 {
    const text = simulate_mod.needs(e) catch |err| return failed(e, "needs", err);
    defer e.gpa.free(text);
    return give(text, out, cap);
}

/// GPU traffic since the last call: dispatches, submits, reads, waits (round trips).
export fn es_gpu_counts(e: *Engine, out: *[4]u32) void {
    const c = e.g.countsTake();
    out.* = .{ c.dispatches, c.submits, c.reads, c.waits };
}

/// Time every dispatch on the GPU from now on (native; 0 when unavailable).
export fn es_profile(e: *Engine, on: u32) i32 {
    return @intFromBool(e.g.setProfile(on != 0));
}

/// GPU time per pipeline since the last call, slowest first, as text; returns its length.
export fn es_profile_report(e: *Engine, buf: [*]u8, cap: usize) usize {
    return e.g.profileReport(buf[0..cap]);
}
