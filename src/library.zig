//! The crystal library (data/crystals.npz, made by scripts/make_library.py): searched by text,
//! elements and properties, its entries given as CIF files. It is apart from the engine and
//! needs no graphics card.
const std = @import("std");
const npz = @import("io/npz.zig");
const tables = @import("sim/tables.zig");

const Allocator = std.mem.Allocator;

/// Room temperature, K: thermal factors measured in this range need no remark.
pub const room = [2]f32{ 285, 305 };

/// What the B factors of an entry are worth, the best first.
pub const Thermal = enum(u8) {
    /// measured at room temperature
    room,
    /// measured, at a temperature the source does not give
    unknown,
    /// measured at another temperature
    other,
    /// not measured
    none,
};

const System = enum { triclinic, monoclinic, orthorhombic, tetragonal, trigonal, hexagonal, cubic };

fn systemOf(n: u8) System {
    return if (n <= 2) .triclinic else if (n <= 15) .monoclinic else if (n <= 74) .orthorhombic else if (n <= 142) .tetragonal else if (n <= 167) .trigonal else if (n <= 194) .hexagonal else .cubic;
}

pub const Query = struct {
    /// words found in the formula, name, mineral name or COD number, or a formula
    text: []const u8 = "",
    /// atomic numbers: all of these, with `only` no others, and none of `without`
    elements: []const u32 = &.{},
    only: bool = false,
    without: []const u32 = &.{},
    /// from, to
    density: ?[2]f64 = null,
    atoms: ?[2]f64 = null,
    temperature: ?[2]f64 = null,
    space_groups: []const u32 = &.{},
    system: ?System = null,
    b: enum { any, measured, room } = .any,
    /// every entry. Else of each crystal one: the one that stands for it, or the best of those that fit
    every: bool = false,
    /// every entry of the crystal that the entry with this COD number is of
    same_as: ?u32 = null,
    sort: enum { relevance, formula, name, space_group, density, atoms, entries, temperature, cod_id } = .relevance,
    descending: bool = false,
};

/// Texts of a column, one after the other.
const Texts = struct {
    bytes: []u8,
    at: []u32,

    fn get(t: *const Texts, i: usize) []const u8 {
        return t.bytes[t.at[i]..t.at[i + 1]];
    }
};

pub const Library = struct {
    gpa: Allocator,
    arena: std.heap.ArenaAllocator,
    n: usize,
    cod: []u32,
    /// the entry that stands for its crystal, and how many entries that has
    same: []u32,
    entries: []u32,
    formula: Texts,
    name: Texts,
    mineral: Texts,
    /// formula, formula without spaces, name, mineral and number of each, in lower case
    words: Texts,
    /// the elements, bit Z
    has: []u128,
    /// its composition as one number, the same for FeS2, S2Fe and Fe4S8
    mix: []u64,
    /// the elements that are more than traces in its formula, bit Z
    main: []u128,
    group: []u8,
    setting: []u16,
    cell: []f32,
    density: []f32,
    /// from the cell and its atoms
    own_density: []f32,
    temperature: []f32,
    pressure: []f32,
    measured: []u8,
    in_cell: []u32,
    start: []u32,
    z: []u8,
    xyz: []f32,
    occupancy: []f32,
    b_iso: []f32,
    symbol: Texts,
    operations: Texts,
    /// what the last search found, in order
    found: std.ArrayList(u32) = .empty,

    /// Read the library from the file's bytes (not kept).
    pub fn open(gpa: Allocator, bytes: []const u8) !*Library {
        var file = try npz.Npz.open(gpa, bytes);
        defer file.deinit();
        const self = try gpa.create(Library);
        errdefer gpa.destroy(self);
        var arena: std.heap.ArenaAllocator = .init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const cod = try numbers(u32, a, &file, "cod_id");
        const n = cod.len;
        self.* = .{
            .gpa = gpa,
            .arena = undefined,
            .n = n,
            .cod = cod,
            .same = try numbers(u32, a, &file, "same_as"),
            .entries = try a.alloc(u32, n),
            .formula = try texts(a, &file, "formula"),
            .name = try texts(a, &file, "name"),
            .mineral = try texts(a, &file, "mineral"),
            .words = undefined,
            .has = try a.alloc(u128, n),
            .mix = try a.alloc(u64, n),
            .main = try a.alloc(u128, n),
            .group = try numbers(u8, a, &file, "space_group"),
            .setting = try numbers(u16, a, &file, "setting"),
            .cell = try numbers(f32, a, &file, "cell"),
            .density = try numbers(f32, a, &file, "density"),
            .own_density = try numbers(f32, a, &file, "density_from_atoms"),
            .temperature = try numbers(f32, a, &file, "temperature_K"),
            .pressure = try numbers(f32, a, &file, "pressure_kPa"),
            .measured = try numbers(u8, a, &file, "b_measured"),
            .in_cell = try numbers(u32, a, &file, "atoms_in_cell"),
            .start = try numbers(u32, a, &file, "atom_start"),
            .z = try numbers(u8, a, &file, "z"),
            .xyz = try numbers(f32, a, &file, "xyz"),
            .occupancy = try numbers(f32, a, &file, "occupancy"),
            .b_iso = try numbers(f32, a, &file, "b_iso"),
            .symbol = try texts(a, &file, "setting_symbol"),
            .operations = try texts(a, &file, "setting_operations"),
        };
        try self.check();
        try self.gather();
        for (self.has, self.mix, self.main, 0..) |*h, *m, *main, i| {
            h.* = 0;
            for (self.z[self.start[i]..self.start[i + 1]]) |z| h.* |= @as(u128, 1) << @intCast(z);
            const c: Mix = composition(self.formula.get(i)) orelse .{ .sum = 0, .main = 0 };
            m.* = c.sum;
            main.* = c.main;
        }
        const size = 2 * self.formula.bytes.len + self.name.bytes.len + self.mineral.bytes.len + 16 * n;
        var words: std.ArrayList(u8) = try .initCapacity(a, size);
        const at = try a.alloc(u32, n + 1);
        for (0..n) |i| {
            at[i] = @intCast(words.items.len);
            const f = self.formula.get(i);
            for (f) |c| words.appendAssumeCapacity(std.ascii.toLower(c));
            words.appendAssumeCapacity('\n');
            for (f) |c| if (c != ' ') words.appendAssumeCapacity(std.ascii.toLower(c));
            words.appendAssumeCapacity('\n');
            for (self.name.get(i)) |c| words.appendAssumeCapacity(std.ascii.toLower(c));
            words.appendAssumeCapacity('\n');
            for (self.mineral.get(i)) |c| words.appendAssumeCapacity(std.ascii.toLower(c));
            words.appendAssumeCapacity('\n');
            var b: [10]u8 = undefined;
            words.appendSliceAssumeCapacity(std.fmt.bufPrint(&b, "{d}", .{self.cod[i]}) catch unreachable);
        }
        at[n] = @intCast(words.items.len);
        self.words = .{ .bytes = words.items, .at = at };
        self.arena = arena;
        return self;
    }

    pub fn deinit(self: *Library) void {
        self.found.deinit(self.gpa);
        self.arena.deinit();
        self.gpa.destroy(self);
    }

    /// `same` from COD numbers to places in the list, and the entries of each crystal counted.
    fn gather(l: *Library) !void {
        var places: std.AutoHashMapUnmanaged(u32, u32) = .empty;
        defer places.deinit(l.gpa);
        try places.ensureTotalCapacity(l.gpa, @intCast(l.n));
        for (l.cod, 0..) |c, i| places.putAssumeCapacity(c, @intCast(i));
        for (l.same) |*s| s.* = places.get(s.*) orelse return error.NotALibrary;
        @memset(l.entries, 0);
        for (l.same) |s| l.entries[s] += 1;
        for (l.same) |s| if (l.same[s] != s) return error.NotALibrary;
        for (l.same, l.entries) |s, *e| e.* = l.entries[s];
    }

    /// The columns fit together (a damaged or foreign file is refused, not read past its ends).
    fn check(l: *const Library) !void {
        const n = l.n;
        for ([_]usize{ l.same.len, l.formula.at.len - 1, l.name.at.len - 1, l.mineral.at.len - 1, l.group.len, l.setting.len, l.density.len, l.own_density.len, l.temperature.len, l.pressure.len, l.measured.len, l.in_cell.len, l.start.len -| 1, l.cell.len / 6 }) |m| if (m != n) return error.NotALibrary;
        const atoms = l.z.len;
        if (l.start.len == 0 or l.start[0] != 0 or l.start[n] != atoms or l.xyz.len != 3 * atoms or l.occupancy.len != atoms or l.b_iso.len != atoms or l.operations.at.len != l.symbol.at.len) return error.NotALibrary;
        for (0..n) |i| if (l.start[i] >= l.start[i + 1] or l.setting[i] >= l.symbol.at.len - 1) return error.NotALibrary;
        for (l.z) |z| if (z == 0 or z > tables.symbols.len) return error.NotALibrary;
    }

    pub fn thermal(l: *const Library, i: usize) Thermal {
        if (l.measured[i] == 0) return .none;
        const t = l.temperature[i];
        return if (std.math.isNan(t)) .unknown else if (t >= room[0] and t <= room[1]) .room else .other;
    }

    /// The atoms do not add up to the crystal's density: some are missing, or their list is wrong.
    pub fn doubtful(l: *const Library, i: usize) bool {
        return !(@abs(l.own_density[i] / l.density[i] - 1) < 0.05);
    }

    /// Which entry to show for a crystal, the least first, of those that fit the words equally well: the one
    /// that stands for it, or the one most like it.
    fn rank(l: *const Library, i: usize, fits: u64) u64 {
        const s = l.same[i];
        const off: u64 = @intFromFloat(@min(1e5 * @abs(l.density[i] / l.density[s] - 1), 1e6));
        return fits << 32 | @as(u64, @intFromBool(s != i)) << 31 | l.faults(i) << 24 | off;
    }
    /// 0 to 15: atoms missing, then under pressure, then by what its B factors are worth.
    fn faults(l: *const Library, i: usize) u64 {
        // (not a number: no pressure given)
        return @as(u64, @intFromBool(l.doubtful(i))) << 3 | @as(u64, @intFromBool(l.pressure[i] > 1000)) << 2 | @intFromEnum(l.thermal(i));
    }

    /// Find the entries the query describes; their number. rows() gives them.
    pub fn search(l: *Library, q: Query) !usize {
        const Hit = struct { key: u64, i: u32 };
        var hits: std.ArrayList(Hit) = .empty;
        defer hits.deinit(l.gpa);
        var with: u128 = 0;
        var without: u128 = 0;
        for (q.elements) |z| with |= bit(z);
        for (q.without) |z| without |= bit(z);
        var buf: [256]u8 = undefined;
        const text = std.ascii.lowerString(&buf, std.mem.trim(u8, q.text[0..@min(q.text.len, buf.len)], " \t"));
        const mix = composition(std.mem.trim(u8, q.text, " \t"));
        const one: ?u32 = if (q.same_as) |c| l.same[std.mem.indexOfScalar(u32, l.cod, c) orelse {
            l.found.clearRetainingCapacity();
            return 0;
        }] else null;
        for (0..l.n) |i| {
            if (one) |s| if (l.same[i] != s) continue;
            if (l.has[i] & with != with or l.has[i] & without != 0 or (q.only and l.has[i] & ~with != 0)) continue;
            if (!in(q.density, l.density[i]) or !in(q.temperature, l.temperature[i]) or !in(q.atoms, @floatFromInt(l.in_cell[i]))) continue;
            if (q.system) |s| if (systemOf(l.group[i]) != s) continue;
            if (q.space_groups.len > 0 and std.mem.indexOfScalar(u32, q.space_groups, l.group[i]) == null) continue;
            const b = l.thermal(i);
            if (q.b == .measured and b == .none or q.b == .room and b != .room) continue;
            const fits: u64 = l.match(i, text, mix) orelse continue;
            try hits.append(l.gpa, .{ .key = l.rank(i, fits), .i = @intCast(i) });
        }
        // how many entries of each crystal fit
        const fit = try l.gpa.alloc(u32, l.n);
        defer l.gpa.free(fit);
        @memset(fit, 0);
        if (!q.every and q.same_as == null) {
            // the best of each crystal
            const best = try l.gpa.alloc(u64, l.n);
            defer l.gpa.free(best);
            @memset(best, std.math.maxInt(u64));
            for (hits.items) |h| {
                best[l.same[h.i]] = @min(best[l.same[h.i]], h.key);
                fit[l.same[h.i]] += 1;
            }
            var n: usize = 0;
            for (hits.items) |h| if (best[l.same[h.i]] == h.key) {
                best[l.same[h.i]] = 0; // (of equals the first)
                hits.items[n] = h;
                n += 1;
            };
            hits.shrinkRetainingCapacity(n);
        }
        for (hits.items) |*h| {
            const i = h.i;
            h.key = switch (q.sort) {
                // the closest to the words, then complete ones at ambient pressure, then those with many entries that fit
                .relevance => if (q.same_as != null) h.key else blk: {
                    const often: u64 = 0xffff - @min(fit[l.same[i]], 0xffff);
                    break :blk h.key >> 32 << 60 | l.faults(i) >> 2 << 56 | often << 40 | (l.faults(i) & 3) << 32 | l.in_cell[i];
                },
                .density => order(l.density[i]),
                .temperature => order(l.temperature[i]),
                .atoms => l.in_cell[i],
                .entries => l.entries[i],
                .space_group => l.group[i],
                .cod_id => l.cod[i],
                .formula, .name => 0,
            };
        }
        const by: ?*const Texts = switch (q.sort) {
            .formula => &l.formula,
            .name => &l.name,
            else => null,
        };
        std.sort.pdq(Hit, hits.items, by, struct {
            fn less(t: ?*const Texts, x: Hit, y: Hit) bool {
                if (t) |c| {
                    const u = c.get(x.i);
                    const v = c.get(y.i);
                    // (without a name: last)
                    if ((u.len == 0) != (v.len == 0)) return v.len == 0;
                    const o = std.ascii.orderIgnoreCase(u, v);
                    if (o != .eq) return o == .lt;
                }
                return if (x.key != y.key) x.key < y.key else x.i < y.i;
            }
        }.less);
        l.found.clearRetainingCapacity();
        try l.found.ensureTotalCapacity(l.gpa, hits.items.len);
        for (hits.items) |h| l.found.appendAssumeCapacity(h.i);
        if (q.descending) std.mem.reverse(u32, l.found.items);
        return hits.items.len;
    }

    /// How well an entry fits the words: 0 it is what they say, to 3 they are somewhere in it.
    fn match(l: *const Library, i: usize, text: []const u8, mix: ?Mix) ?u64 {
        if (text.len == 0) return 3;
        if (mix) |m| if (m.sum == l.mix[i]) return 0;
        const all = l.words.get(i);
        var words = std.mem.tokenizeAny(u8, text, " \t");
        while (words.next()) |w| if (std.mem.indexOf(u8, all, w) == null) return null;
        // of a formula: "Ni" finds what has nickel before what is called nitrate
        if (mix) |m| return if (l.main[i] & m.main == m.main) 1 else 2;
        var best: u64 = 3;
        var parts = std.mem.splitScalar(u8, all, '\n');
        while (parts.next()) |p| {
            if (std.mem.eql(u8, p, text)) return 0;
            const at = std.mem.indexOf(u8, p, text) orelse continue;
            best = @min(best, if (at == 0) @as(u64, 1) else if (p[at - 1] == ' ') @as(u64, 2) else 3);
        }
        return best;
    }

    /// `count` of the entries found, from the `from`th on, as a JSON list.
    pub fn rows(l: *const Library, gpa: Allocator, from: usize, count: usize) ![]u8 {
        var out: std.Io.Writer.Allocating = .init(gpa);
        errdefer out.deinit();
        const w = &out.writer;
        const a = @min(from, l.found.items.len);
        try w.writeByte('[');
        for (l.found.items[a..@min(a +| count, l.found.items.len)], 0..) |i, k| {
            if (k > 0) try w.writeByte(',');
            const t = l.temperature[i];
            const p = l.pressure[i];
            var cell: [6]f64 = undefined;
            for (&cell, l.cell[6 * i ..][0..6]) |*x, v| x.* = short(v);
            try std.json.Stringify.value(.{
                .cod_id = l.cod[i],
                .same_as = l.cod[l.same[i]],
                .entries = l.entries[i],
                .formula = l.formula.get(i),
                .name = l.name.get(i),
                .mineral = l.mineral.get(i),
                .space_group = l.group[i],
                .symbol = l.symbol.get(l.setting[i]),
                .system = @tagName(systemOf(l.group[i])),
                .cell = cell,
                .density = short(l.density[i]),
                .atoms = l.in_cell[i],
                .sites = l.start[i + 1] - l.start[i],
                .temperature_K = if (std.math.isNan(t)) null else short(t),
                .pressure_kPa = if (std.math.isNan(p)) null else short(p),
                .b = @tagName(l.thermal(i)),
                .doubtful = l.doubtful(i),
            }, .{}, w);
        }
        try w.writeByte(']');
        return out.toOwnedSlice();
    }

    /// The entry with this COD number as a CIF file.
    pub fn cif(l: *const Library, gpa: Allocator, cod: u32) ![]u8 {
        const i = std.mem.indexOfScalar(u32, l.cod, cod) orelse return error.NoSuchEntry;
        var out: std.Io.Writer.Allocating = .init(gpa);
        errdefer out.deinit();
        const w = &out.writer;
        try w.print("data_{d}\n_cod_database_code {d}\n", .{ cod, cod });
        try quoted(w, "_chemical_formula_sum", l.formula.get(i));
        try quoted(w, "_chemical_name_common", l.name.get(i));
        try quoted(w, "_chemical_name_mineral", l.mineral.get(i));
        const c = l.cell[6 * i ..][0..6];
        for ([_][]const u8{ "length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma" }, c) |k, v| try w.print("_cell_{s} {d}\n", .{ k, v });
        const t = l.temperature[i];
        const p = l.pressure[i];
        if (!std.math.isNan(t)) try w.print("_diffrn_ambient_temperature {d}\n", .{t});
        if (!std.math.isNan(p)) try w.print("_diffrn_ambient_pressure {d}\n", .{p});
        try w.print("_exptl_crystal_density_diffrn {d:.3}\n", .{l.density[i]});
        try w.print("_space_group_IT_number {d}\n", .{l.group[i]});
        try quoted(w, "_space_group_name_H-M_alt", l.symbol.get(l.setting[i]));
        try w.writeAll("loop_\n_space_group_symop_operation_xyz\n");
        var ops = std.mem.splitScalar(u8, l.operations.get(l.setting[i]), ';');
        while (ops.next()) |o| try w.print("{s}\n", .{o});
        try w.writeAll("loop_\n_atom_site_label\n_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n_atom_site_occupancy\n_atom_site_B_iso_or_equiv\n");
        for (l.start[i]..l.start[i + 1], 1..) |k, m| {
            const s = tables.symbols[l.z[k] - 1];
            try w.print("{s}{d} {s} {d} {d} {d} {d} ", .{ s, m, s, l.xyz[3 * k], l.xyz[3 * k + 1], l.xyz[3 * k + 2], l.occupancy[k] });
            if (l.measured[i] != 0) try w.print("{d}\n", .{l.b_iso[k]}) else try w.writeAll("?\n");
        }
        return out.toOwnedSlice();
    }
};

fn quoted(w: *std.Io.Writer, tag: []const u8, s: []const u8) !void {
    if (s.len == 0) return;
    const q: u8 = if (std.mem.indexOfScalar(u8, s, '\'') == null) '\'' else '"';
    try w.print("{s} {c}", .{ tag, q });
    for (s) |c| try w.writeByte(if (c == q or c == '\n') ' ' else c);
    try w.print("{c}\n", .{q});
}

/// The number with the fewest digits that is this one in single precision (298.1, not 298.1000061).
fn short(v: f32) f64 {
    var buf: [64]u8 = undefined;
    return std.fmt.parseFloat(f64, std.fmt.bufPrint(&buf, "{d}", .{v}) catch return v) catch v;
}

fn bit(z: u32) u128 {
    return if (z < 128) @as(u128, 1) << @intCast(z) else 0;
}

fn in(range: ?[2]f64, v: f32) bool {
    const r = range orelse return true;
    return v >= r[0] and v <= r[1];
}

/// A number whose order is that of positive values, not-a-number last.
fn order(v: f32) u64 {
    return if (std.math.isNan(v)) std.math.maxInt(u32) else @as(u32, @bitCast(@max(v, 0)));
}

/// A formula's composition as one number, whatever the order of its elements and its multiple, and its
/// elements, bit Z, without those below 2% of the atoms.
const Mix = struct { sum: u64, main: u128 };

/// null when the text is no formula.
fn composition(text: []const u8) ?Mix {
    var z: [32]u32 = undefined;
    var count: [32]f64 = undefined;
    var n: usize = 0;
    var i: usize = 0;
    while (i < text.len) {
        if (text[i] == ' ') {
            i += 1;
            continue;
        }
        if (n == z.len or !std.ascii.isUpper(text[i])) return null;
        var len: usize = 1;
        if (i + 1 < text.len and std.ascii.isLower(text[i + 1])) len = 2;
        z[n] = for (tables.symbols, 1..) |s, k| {
            if (std.mem.eql(u8, s, text[i .. i + len])) break @intCast(k);
        } else return null;
        i += len;
        const from = i;
        while (i < text.len and (std.ascii.isDigit(text[i]) or text[i] == '.')) i += 1;
        count[n] = if (i == from) 1 else std.fmt.parseFloat(f64, text[from..i]) catch return null;
        n += 1;
    }
    if (n == 0) return null;
    var div: u64 = 0;
    for (count[0..n]) |c| {
        if (c != @round(c) or c < 1 or c > 1e6) {
            div = 1;
            break;
        }
        div = std.math.gcd(div, @as(u64, @intFromFloat(c)));
    }
    var sum: u64 = 0;
    var main: u128 = 0;
    var all: f64 = 0;
    for (count[0..n]) |c| all += c;
    for (z[0..n], count[0..n]) |e, c| {
        if (c >= 0.02 * all) main |= bit(e);
        const parts = [2]u64{ e, @intFromFloat(@round(@min(@max(c, 0), 1e9) * 1000 / @as(f64, @floatFromInt(@max(div, 1))))) };
        sum +%= std.hash.Wyhash.hash(0, std.mem.asBytes(&parts));
    }
    return .{ .sum = sum, .main = main };
}

/// A column of numbers.
fn numbers(comptime T: type, a: Allocator, file: *npz.Npz, name: []const u8) ![]T {
    var c = (try file.array(name)) orelse return error.NotALibrary;
    defer c.deinit(file.gpa);
    const kind: u8 = switch (T) {
        f32 => 'f',
        else => 'u',
    };
    if ((c.kind != kind and !(T == u8 and c.kind == 'b')) or c.size != @sizeOf(T) or c.big_endian or c.fortran) return error.NotALibrary;
    const out = try a.alloc(T, c.count());
    @memcpy(std.mem.sliceAsBytes(out), c.data[0 .. out.len * @sizeOf(T)]);
    return out;
}

/// A column of texts, each of the same width in the file, filled up with zeros.
fn texts(a: Allocator, file: *npz.Npz, name: []const u8) !Texts {
    var c = (try file.array(name)) orelse return error.NotALibrary;
    defer c.deinit(file.gpa);
    if (c.kind != 'S') return error.NotALibrary;
    const n = c.count();
    const at = try a.alloc(u32, n + 1);
    var size: usize = 0;
    for (0..n) |i| {
        at[i] = @intCast(size);
        size += std.mem.trimEnd(u8, c.data[i * c.width ..][0..c.width], "\x00").len;
    }
    at[n] = @intCast(size);
    const bytes = try a.alloc(u8, size);
    for (0..n) |i| @memcpy(bytes[at[i]..at[i + 1]], c.data[i * c.width ..][0 .. at[i + 1] - at[i]]);
    return .{ .bytes = bytes, .at = at };
}

test "compositions" {
    const x = composition("Fe S2").?;
    try std.testing.expectEqual(x, composition("S2Fe").?);
    try std.testing.expectEqual(x, composition("Fe4 S8").?);
    try std.testing.expect(x.sum != composition("FeS").?.sum);
    try std.testing.expectEqual(bit(26) | bit(16), x.main);
    try std.testing.expectEqual(bit(28), composition("Ni0.99 Zr0.01").?.main);
    try std.testing.expectEqual(@as(?Mix, null), composition("pyrite"));
    try std.testing.expectEqual(@as(?Mix, null), composition("Quartz"));
}

test "a small library: searched, and an entry read back by the CIF reader" {
    const gpa = std.testing.allocator;
    var w = @import("io/npz_write.zig").Writer.init(gpa);
    defer w.deinit();
    const nan = std.math.nan(f32);
    try w.addSlice("cod_id", u32, &.{3}, &.{ 7, 8, 9 });
    try w.addSlice("same_as", u32, &.{3}, &.{ 7, 8, 7 });
    try w.add("formula", "|S5", &.{3}, "Ni\x00\x00\x00S2 FeNi\x00\x00\x00");
    try w.add("name", "|S6", &.{3}, "Nickel\x00\x00\x00\x00\x00\x00Nickel");
    try w.add("mineral", "|S6", &.{3}, "\x00\x00\x00\x00\x00\x00Pyrite\x00\x00\x00\x00\x00\x00");
    try w.addSlice("space_group", u8, &.{3}, &.{ 225, 205, 225 });
    try w.add("setting", "<u2", &.{3}, "\x00\x00\x01\x00\x00\x00");
    try w.addSlice("cell", f32, &.{ 3, 6 }, &.{ 3.52, 3.52, 3.52, 90, 90, 90, 5.42, 5.42, 5.42, 90, 90, 90, 3.54, 3.54, 3.54, 90, 90, 90 });
    try w.addSlice("density", f32, &.{3}, &.{ 8.9, 5, 8.8 });
    try w.addSlice("density_from_atoms", f32, &.{3}, &.{ 8.9, 4, 8.8 });
    try w.addSlice("temperature_K", f32, &.{3}, &.{ 100, nan, 700 });
    try w.addSlice("pressure_kPa", f32, &.{3}, &.{ nan, 100, nan });
    try w.add("b_measured", "|b1", &.{3}, "\x01\x00\x00");
    try w.addSlice("atoms_in_cell", u32, &.{3}, &.{ 4, 12, 4 });
    try w.addSlice("atom_start", u32, &.{4}, &.{ 0, 1, 3, 4 });
    try w.addSlice("z", u8, &.{4}, &.{ 28, 26, 16, 28 });
    try w.addSlice("xyz", f32, &.{ 4, 3 }, &.{ 0, 0, 0, 0, 0, 0, 0.385, 0.385, 0.385, 0, 0, 0 });
    try w.addSlice("occupancy", f32, &.{4}, &.{ 1, 1, 1, 1 });
    try w.addSlice("b_iso", f32, &.{4}, &.{ 0.35, 0, 0, 0 });
    try w.add("setting_symbol", "|S8", &.{2}, "F m -3 mP a -3\x00\x00");
    const identity = "x,y,z";
    try w.add("setting_operations", "|S5", &.{2}, identity ++ identity);
    const bytes = try w.finish();
    defer gpa.free(bytes);
    const l = try Library.open(gpa, bytes);
    defer l.deinit();
    try std.testing.expectEqual(@as(usize, 2), try l.search(.{}));
    // nickel twice: one row, unless every entry is asked for, or only the other one fits
    try std.testing.expectEqual(@as(u32, 0), l.found.items[0]);
    try std.testing.expectEqual(@as(usize, 3), try l.search(.{ .every = true }));
    try std.testing.expectEqual(@as(usize, 2), try l.search(.{ .same_as = 7 }));
    try std.testing.expectEqual(@as(usize, 2), try l.search(.{ .same_as = 9 }));
    try std.testing.expectEqual(@as(usize, 0), try l.search(.{ .same_as = 10 }));
    try std.testing.expectEqual(@as(usize, 1), try l.search(.{ .temperature = .{ 600, 800 } }));
    try std.testing.expectEqual(@as(u32, 2), l.found.items[0]);
    try std.testing.expectEqual(@as(usize, 1), try l.search(.{ .text = "9" }));
    try std.testing.expectEqual(@as(u32, 2), l.entries[2]);
    try std.testing.expectEqual(@as(usize, 1), try l.search(.{ .text = "FeS2" }));
    try std.testing.expectEqual(@as(u32, 1), l.found.items[0]);
    try std.testing.expectEqual(@as(usize, 1), try l.search(.{ .text = "nick" }));
    try std.testing.expectEqual(@as(usize, 1), try l.search(.{ .elements = &.{28}, .only = true }));
    try std.testing.expectEqual(@as(usize, 0), try l.search(.{ .elements = &.{16}, .only = true }));
    try std.testing.expectEqual(@as(usize, 1), try l.search(.{ .without = &.{16}, .density = .{ 8, 9 }, .system = .cubic }));
    try std.testing.expectEqual(@as(usize, 0), try l.search(.{ .b = .room }));
    try std.testing.expectEqual(Thermal.other, l.thermal(0));
    try std.testing.expectEqual(Thermal.none, l.thermal(1));
    try std.testing.expect(l.doubtful(1) and !l.doubtful(0));
    _ = try l.search(.{ .sort = .density });
    try std.testing.expectEqual(@as(u32, 1), l.found.items[0]);
    const text = try l.cif(gpa, 7);
    defer gpa.free(text);
    try std.testing.expect(std.mem.indexOf(u8, text, "_diffrn_ambient_temperature 100\n") != null);
    try std.testing.expectError(error.NoSuchEntry, l.cif(gpa, 10));
}
