//! The crystal as the two diffraction solvers take it: the primitive cell, its atoms, and the
//! symmetry, all in the Cartesian frame of crystal.zig (nm).
const std = @import("std");
const crystal = @import("crystal.zig");
const group = @import("group.zig");
const tables = @import("tables.zig");
const optic = @import("optic.zig");

pub const V3 = [3]f64;

pub fn add(a: V3, b: V3) V3 {
    return .{ a[0] + b[0], a[1] + b[1], a[2] + b[2] };
}
pub fn sub(a: V3, b: V3) V3 {
    return .{ a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}
pub fn scale(s: f64, a: V3) V3 {
    return .{ s * a[0], s * a[1], s * a[2] };
}
pub fn dot(a: V3, b: V3) f64 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
pub fn cross(a: V3, b: V3) V3 {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}
pub fn len(a: V3) f64 {
    return @sqrt(dot(a, a));
}
/// a row vector times a rotation
pub fn turn(m: [9]f64, v: V3) V3 {
    return .{ v[0] * m[0] + v[1] * m[3] + v[2] * m[6], v[0] * m[1] + v[1] * m[4] + v[2] * m[7], v[0] * m[2] + v[1] * m[5] + v[2] * m[8] };
}

pub const Atom = struct {
    x: V3,
    /// index into `kinds`, and the site of the asymmetric unit it belongs to
    kind: u32,
    site: u32,
    /// where its light goes: its site, or 0 when the sites are not kept apart
    into: u32,
    occ: f64,
    /// its share of the light: occupancy × Z² over the cell's sum
    light: f64,
};

pub const Lattice = struct {
    arena: std.heap.ArenaAllocator,
    /// rows: the primitive cell, and its reciprocal cell (P Bᵀ = 1), 1/nm
    P: [3]V3,
    B: [3]V3,
    /// volume of the primitive cell, nm³
    volume: f64,
    atoms: []Atom,
    kinds: []optic.Kind,
    /// the space group's distinct rotations on row vectors, and the shift that goes with each
    rot: [][9]f64,
    shift: []V3,
    /// how many sums of the light there are: one a site, or one of them all
    sites: u32,

    pub fn deinit(self: *Lattice) void {
        self.arena.deinit();
    }

    /// `apart`: the light of every site for itself (else added up).
    pub fn init(gpa: std.mem.Allocator, cell: *const crystal.Cell, apart: bool) !Lattice {
        var self: Lattice = undefined;
        self.arena = .init(gpa);
        errdefer self.arena.deinit();
        const a = self.arena.allocator();
        var A: [3]V3 = undefined;
        for (0..3) |i| for (0..3) |c| {
            A[i][c] = cell.dsm[c * 3 + i];
        };
        const Ai = reciprocal(A);
        const cart = struct {
            fn f(M: [3]V3, x: V3) V3 {
                return add(scale(x[0], M[0]), add(scale(x[1], M[1]), scale(x[2], M[2])));
            }
        }.f;
        const list = try group.hallOps(tables.std_hall[cell.space_group - 1]);
        const ops = list.slice();
        // the rotations: x' = W x + w on columns of fractions, so A⁻¹ Wᵀ A on Cartesian rows
        var rot: std.ArrayList([9]f64) = .empty;
        var shift: std.ArrayList(V3) = .empty;
        var centre: std.ArrayList(V3) = .empty;
        for (ops, 0..) |o, n| {
            const w: V3 = .{ @as(f64, @floatFromInt(o.w[0])) / group.DEN, @as(f64, @floatFromInt(o.w[1])) / group.DEN, @as(f64, @floatFromInt(o.w[2])) / group.DEN };
            if (std.mem.eql(i32, &o.W, &group.I3)) try centre.append(a, w);
            var old = false;
            for (ops[0..n]) |q| old = old or std.mem.eql(i32, &o.W, &q.W);
            if (old) continue;
            var m: [9]f64 = undefined;
            for (0..3) |r| for (0..3) |c| {
                var v: f64 = 0;
                // Ai's rows are the reciprocal vectors: (A⁻¹)[r][i] = Ai[i][r]
                for (0..3) |i| for (0..3) |j| {
                    v += Ai[i][r] * @as(f64, @floatFromInt(o.W[j * 3 + i])) * A[j][c];
                };
                m[r * 3 + c] = v;
            };
            try rot.append(a, m);
            try shift.append(a, cart(A, w));
        }
        self.rot = rot.items;
        self.shift = shift.items;
        // a compact primitive cell: the shortest independent lattice vectors
        self.P = A;
        if (centre.items.len > 1) {
            var v: std.ArrayList(V3) = .empty;
            for (0..27) |n| for (centre.items) |c| {
                const x = cart(A, .{ @as(f64, @floatFromInt(n / 9)) - 1 + c[0], @as(f64, @floatFromInt(n / 3 % 3)) - 1 + c[1], @as(f64, @floatFromInt(n % 3)) - 1 + c[2] });
                if (len(x) > 1e-6) try v.append(a, x);
            };
            std.mem.sort(V3, v.items, {}, struct {
                fn lt(_: void, x: V3, y: V3) bool {
                    return len(x) < len(y) - 1e-7;
                }
            }.lt);
            var have: usize = 0;
            const want = cell.volume / @as(f64, @floatFromInt(centre.items.len));
            for (v.items) |x| {
                if (have == 1 and len(cross(self.P[0], x)) < 1e-4 * len(x) * len(self.P[0])) continue;
                if (have == 2 and @abs(@abs(dot(x, cross(self.P[0], self.P[1]))) - want) > 1e-4 * want) continue;
                self.P[have] = x;
                have += 1;
                if (have == 3) break;
            }
            if (have < 3) return error.BadCell;
        }
        self.volume = @abs(dot(self.P[0], cross(self.P[1], self.P[2])));
        self.B = reciprocal(self.P);
        // atoms of the primitive cell
        var atoms: std.ArrayList(Atom) = .empty;
        var kinds: std.ArrayList(optic.Kind) = .empty;
        var sum: f64 = 0;
        for (cell.sites, 0..) |s, si| {
            const kind: optic.Kind = .{ .z = s.z, .b = s.b_nm2 * 100 };
            var k: usize = 0;
            while (k < kinds.items.len and (kinds.items[k].z != kind.z or @abs(kinds.items[k].b - kind.b) > 1e-9)) k += 1;
            if (k == kinds.items.len) try kinds.append(a, kind);
            const first = atoms.items.len;
            const z: f64 = @floatFromInt(s.z);
            next: for (s.positions) |p| {
                const x = cart(A, p);
                for (atoms.items[first..]) |o| {
                    var same = true;
                    for (self.B) |b| {
                        const f = dot(sub(x, o.x), b);
                        same = same and @abs(f - @round(f)) < 1e-3;
                    }
                    if (same) continue :next;
                }
                var home: V3 = .{ 0, 0, 0 };
                for (self.B, self.P) |b, q| {
                    var f = dot(x, b);
                    f -= @floor(f + 1e-7);
                    home = add(home, scale(f, q));
                }
                try atoms.append(a, .{ .x = home, .kind = @intCast(k), .site = @intCast(si), .into = if (apart) @intCast(si) else 0, .occ = s.occupancy, .light = s.occupancy * z * z });
                sum += s.occupancy * z * z;
            }
        }
        for (atoms.items) |*x| x.light /= sum;
        self.atoms = atoms.items;
        self.kinds = kinds.items;
        self.sites = if (apart) @intCast(cell.sites.len) else 1;
        return self;
    }

    /// The electron at `kv`: its wave number holds the mean inner potential.
    pub fn medium(self: *const Lattice, kv: f64) optic.Medium {
        var f0: f64 = 0;
        for (self.atoms) |x| {
            const k = self.kinds[x.kind];
            var f: f64 = 0;
            for (tables.wk_a[k.z - 1], tables.wk_b[k.z - 1]) |p, q| f += p * q;
            f0 += x.occ * f * (kv + 511) / 511;
        }
        const k = @sqrt(0.04787801 / self.volume * @abs(f0) + kv * (1 + 0.00097847561649 * kv) * 1000) / 1.22642584554;
        return .{ .kv = kv, .k = k, .pre = std.math.pi / k * optic.COUPLING };
    }
};

pub fn reciprocal(P: [3]V3) [3]V3 {
    const v = dot(P[0], cross(P[1], P[2]));
    return .{ scale(1 / v, cross(P[1], P[2])), scale(1 / v, cross(P[2], P[0])), scale(1 / v, cross(P[0], P[1])) };
}
