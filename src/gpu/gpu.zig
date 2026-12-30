//! The GPU layer the simulation schedules through. One implementation above two
//! backends: native (webgpu.h via wgpu-native) and web (imports forwarded to browser WebGPU).
//!
//! Policies that live here, once, for both targets:
//!  * Buffers are handles; algorithm code allocates them once and reuses them (`Scratch`).
//!  * Every dispatch gets its own uniform slot from an arena that is uploaded with a single
//!    write just before the submit, so a whole schedule is one command buffer.
//!  * Pipelines compile once per (source, entry point) and are looked up by name.
//!  * Nothing reads back implicitly. `read` queues a copy to host memory; `wait` submits and
//!    blocks until it has landed (in the browser: suspends through JS Promise Integration).
//!    A readback costs a round trip (~3 ms in a browser), so schedules read rarely and batch.
//!  * `write` is ordered with recorded work: during an open batch it goes through the storage
//!    arena as a recorded copy (a plain queue write would land before the batch runs).
//!  * A dispatch over more than 65535 workgroups in a dimension is refused with an error that
//!    names the kernel (wgpu-native would abort the process); 1-D kernels over pixels fold
//!    into (x, y) (`flat`).
const std = @import("std");
const builtin = @import("builtin");
pub const api = @import("api.zig");

pub const is_web = builtin.cpu.arch == .wasm32;
pub const Backend = if (is_web) @import("web.zig") else @import("native.zig");
pub const Bind = api.Bind;
pub const Limits = api.Limits;

const Allocator = std.mem.Allocator;

/// A storage buffer handle with its size.
pub const Buf = struct {
    id: u32 = 0,
    size: u64 = 0,

    pub fn at(self: Buf, slot: u32) Bind {
        return .{ .slot = slot, .buf = self.id };
    }
    pub fn range(self: Buf, slot: u32, offset: u64, size: u64) Bind {
        return .{ .slot = slot, .buf = self.id, .offset = offset, .size = size };
    }
};

const UNIFORM_ARENA = 256 * 1024;
/// maxComputeWorkgroupsPerDimension (the WebGPU default every adapter meets)
pub const MAX_GROUPS = 65535;
const STORAGE_ARENA = 1024 * 1024;

/// The pipeline index callers use for a pipeline that failed to build: its dispatches are
/// skipped and the next wait fails (error.PipelineFailed) instead of running another pipeline.
pub const NO_PIPE: u32 = 0xffffffff;

/// GPU traffic counters: dispatches recorded, submits, reads queued and waits (round trips).
pub const Counts = extern struct { dispatches: u32 = 0, submits: u32 = 0, reads: u32 = 0, waits: u32 = 0 };

/// Work handed over at once to a slow graphics card, in ms of an RTX 5070: a tenth of a second or two on it.
pub const SMALL_PIECE = 5;
/// How often work that the system stopped is handed over again, each time in pieces a quarter as large.
pub const TRIES = 5;

pub const Gpu = struct {
    gpa: Allocator,
    dev: *Backend.Device,
    lim: Limits,
    /// uniform arena: host staging, one GPU buffer, 256-byte slots
    ustage: []align(16) u8,
    ubuf: u32,
    uoff: usize = 0,
    ualign: usize,
    /// storage arena: small per-dispatch read-only data (pose matrices, lists)
    sstage: []align(16) u8,
    sbuf: u32,
    soff: usize = 0,
    salign: usize,
    /// buffers released since the last submit (destroyed after it)
    retired: std.ArrayList(u32) = .empty,
    pipes: std.StringHashMapUnmanaged(u32) = .empty,
    /// keys of `pipes` (owned)
    names: std.ArrayList([]u8) = .empty,
    /// the first dispatch skipped since the last wait because a dimension exceeded MAX_GROUPS
    /// (natively an invalid dispatch aborts the process, so it never reaches the device)
    oversize: ?struct { pipe: u32, n: [3]u32 } = null,
    /// a dispatch named a pipeline that failed to build (NO_PIPE) since the last wait
    bad_pipe: bool = false,
    /// work recorded since the last submit (writes then go through the arena, in order)
    open: bool = false,
    /// threads of a subgroup when the kernels that need them can run, else 0 (`subgroup` finds out)
    sg: ?u32 = null,
    /// only the smallest kernels from here on (`retreat`)
    small: bool = false,
    /// for tests: a graphics card on which the large kernels of tiles do no work and report no error
    faulty: bool = false,
    /// about how much work to hand over at once, in ms of an RTX 5070
    piece: f64 = 50,
    /// for reads that only tell when work is done
    sink: [16]u8 = undefined,
    /// GPU traffic since the last countsTake (the browser adapter's ze.stats, natively)
    counts: Counts = .{},
    /// reads queued so far (numbered from 1), and the last of them known to have landed
    read_seq: u64 = 0,
    read_landed: u64 = 0,

    pub fn init(gpa: Allocator, dev: *Backend.Device) !Gpu {
        const lim = dev.limits();
        const ustage = try gpa.alignedAlloc(u8, .@"16", UNIFORM_ARENA);
        const sstage = try gpa.alignedAlloc(u8, .@"16", STORAGE_ARENA);
        return .{
            .gpa = gpa,
            .dev = dev,
            .lim = lim,
            .piece = if (lim.slow != 0) SMALL_PIECE else 50,
            .ustage = ustage,
            .ubuf = dev.createBuffer(UNIFORM_ARENA, .uniform),
            .ualign = @max(@as(usize, lim.uniform_align), 16),
            .sstage = sstage,
            .sbuf = dev.createBuffer(STORAGE_ARENA, .storage),
            .salign = @max(@as(usize, lim.storage_align), 16),
        };
    }

    pub fn deinit(self: *Gpu) void {
        for (self.retired.items) |id| self.dev.destroyBuffer(id);
        self.retired.deinit(self.gpa);
        self.dev.destroyBuffer(self.ubuf);
        self.gpa.free(self.ustage);
        self.dev.destroyBuffer(self.sbuf);
        self.gpa.free(self.sstage);
        for (self.names.items) |n| self.gpa.free(n);
        self.names.deinit(self.gpa);
        self.pipes.deinit(self.gpa);
    }

    /// Threads of a subgroup (32 where there is a choice), or 0 when kernels do without. The first
    /// call runs a small test kernel.
    pub fn subgroup(self: *Gpu) u32 {
        if (self.sg) |n| return n;
        self.sg = 0;
        const lim = &self.lim;
        if (lim.subgroups == 0) return 0;
        const fixed = lim.subgroup_min == lim.subgroup_max and lim.subgroup_min > 0;
        const n: u32 = @min(lim.max_invocations, 512);
        const code = std.fmt.allocPrint(self.gpa, "{s}{s}\n@compute @workgroup_size({d}) {s}\nfn probe(@builtin(local_invocation_index) t: u32, @builtin(subgroup_size) n: u32, @builtin(subgroup_invocation_id) s: u32) {{ check(t, n, s); }}\n", .{ self.enableSubgroups(), @import("shaders").probe, n, self.subgroupAttribute(if (fixed) lim.subgroup_min else 32) }) catch return 0;
        defer self.gpa.free(code);
        const pipe = self.pipeline("probe", code, "probe") catch {
            _ = self.dev.takeError();
            return 0;
        };
        var b = self.storage(n * 4);
        defer self.release(&b);
        self.dispatch(pipe, 1, 1, 1, &.{b.at(0)});
        var got: [512]u32 = undefined;
        self.read(b, 0, std.mem.sliceAsBytes(got[0..n]));
        self.wait() catch return 0;
        for (got[0..n]) |x| if (x != got[0]) return 0;
        self.sg = got[0];
        return got[0];
    }

    /// Go on with kernels for WebGPU's guaranteed minimum: 256 threads, 16 KB, no subgroups. For a graphics card that
    /// did not do its work with larger ones. False when they are in use already.
    pub fn retreat(self: *Gpu) bool {
        if (self.small) return false;
        self.small = true;
        self.lim.max_invocations = @min(self.lim.max_invocations, 256);
        self.lim.max_workgroup_storage = @min(self.lim.max_workgroup_storage, 16384);
        self.sg = 0;
        // (some names stand for a kernel of another size now)
        self.pipes.clearRetainingCapacity();
        return true;
    }

    /// What a kernel with subgroups begins with, and the attribute of one that needs `n` threads in each.
    pub fn enableSubgroups(self: *const Gpu) []const u8 {
        if (!is_web) return ""; // (wgpu-native knows no such line)
        // (the browser cannot see that the loops around subgroup operations take the same turns in every thread)
        return if (self.lim.subgroup_control != 0) "enable subgroups;\nenable subgroup_size_control;\ndiagnostic(off, subgroup_uniformity);\n" else "enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n";
    }
    pub fn subgroupAttribute(self: *const Gpu, n: u32) []const u8 {
        if (self.lim.subgroup_control == 0) return "";
        return switch (n) {
            8 => "@subgroup_size(8)",
            16 => "@subgroup_size(16)",
            64 => "@subgroup_size(64)",
            else => "@subgroup_size(32)",
        };
    }

    // ── buffers ──
    pub fn storage(self: *Gpu, bytes: u64) Buf {
        const size = std.mem.alignForward(u64, @max(bytes, 16), 16);
        return .{ .id = self.dev.createBuffer(size, .storage), .size = size };
    }

    /// Release a buffer. It is destroyed after the next submit, so work already recorded in the
    /// open batch may still use it.
    pub fn release(self: *Gpu, b: *Buf) void {
        if (b.id != 0) self.retired.append(self.gpa, b.id) catch self.dev.destroyBuffer(b.id);
        b.* = .{};
    }

    /// `b` with at least `bytes`; reallocated only when it must grow (contents not kept).
    pub fn ensure(self: *Gpu, b: *Buf, bytes: u64) void {
        if (b.id != 0 and b.size >= bytes) return;
        self.release(b);
        b.* = self.storage(bytes);
    }

    /// Write bytes into `b`, in order with the recorded work: queue writes take effect before
    /// the open batch runs, so while one is open the bytes go through the storage arena and a
    /// recorded copy (or, when they do not fit, the batch is submitted first).
    pub fn write(self: *Gpu, b: Buf, offset: u64, data: []const u8) void {
        if (!self.open or data.len == 0) return self.dev.writeBuffer(b.id, offset, data);
        const need = std.mem.alignForward(usize, data.len, 16);
        if (data.len % 4 != 0 or offset % 4 != 0 or need > self.sstage.len / 4) {
            self.submit();
            return self.dev.writeBuffer(b.id, offset, data);
        }
        if (self.soff + need > self.sstage.len) self.submit();
        const off = self.soff;
        @memcpy(self.sstage[off..][0..data.len], data);
        self.soff = std.mem.alignForward(usize, off + need, self.salign);
        self.dev.copyBuffer(self.sbuf, off, b.id, offset, data.len);
        self.open = true;
    }

    /// Write a large `data` (a batch of patterns) into `b` at `offset`, in order with the commands
    /// recorded around it. Natively through staging buffers the device keeps (queue writes made
    /// while it works on earlier batches would each take an allocation of their own); in the
    /// browser through `write`, whose queue keeps its own.
    pub fn upload(self: *Gpu, b: Buf, offset: u64, data: []const u8) void {
        if (comptime is_web) return self.write(b, offset, data);
        if (data.len % 4 != 0 or offset % 4 != 0) return self.write(b, offset, data);
        var at: usize = 0;
        while (at < data.len) {
            const n = @min(Backend.Device.upload_piece, data.len - at);
            if (!self.dev.uploadReady()) self.submit();
            self.dev.upload(b.id, offset + at, data[at..][0..n]);
            self.open = true;
            at += n;
        }
    }

    pub fn writeSlice(self: *Gpu, b: Buf, offset: u64, comptime T: type, data: []const T) void {
        self.write(b, offset, std.mem.sliceAsBytes(data));
    }

    pub fn clear(self: *Gpu, b: Buf) void {
        self.dev.clearBuffer(b.id, 0, b.size);
        self.open = true;
    }

    /// Copy bytes; the size rounds up to 4 (WebGPU copies whole words; half-precision images
    /// of odd size end in a padding pair), within both buffers.
    pub fn copy(self: *Gpu, src: Buf, soff: u64, dst: Buf, doff: u64, size: u64) void {
        var n = std.mem.alignForward(u64, size, 4);
        if (src.size > 0 and dst.size > 0) n = @min(n, src.size - soff, dst.size - doff);
        self.dev.copyBuffer(src.id, soff, dst.id, doff, n);
        self.open = true;
    }

    /// Queue a read of `src[offset..]` into `dst`: landed after the next `wait`, or `waitFor`
    /// a ticket taken after it.
    pub fn read(self: *Gpu, src: Buf, offset: u64, dst: []u8) void {
        self.counts.reads += 1;
        self.read_seq += 1;
        self.dev.readBuffer(src.id, offset, dst.len, dst.ptr, self.read_seq);
        self.open = true;
    }

    /// A ticket for the reads queued so far (`waitFor`).
    pub fn readTicket(self: *const Gpu) u64 {
        return self.read_seq;
    }

    // ── pipelines ──
    /// Pipeline for `entry` of `code`, compiled on first use and cached under `key`
    /// (e.g. "so3/spectrum", "fft/line").
    pub fn pipeline(self: *Gpu, key: []const u8, code: []const u8, entry: []const u8) !u32 {
        if (self.pipes.get(key)) |p| return p;
        const p = try self.dev.createPipeline(code, entry);
        const owned = try self.gpa.dupe(u8, key);
        errdefer self.gpa.free(owned);
        try self.names.append(self.gpa, owned);
        try self.pipes.put(self.gpa, owned, p);
        return p;
    }

    /// Kernels that will be needed soon, to compile them at the same time (`compile`).
    pub const Wanted = struct {
        /// keeps the keys and texts
        a: Allocator,
        keys: std.ArrayList([]const u8) = .empty,
        list: std.ArrayList(api.Kernel) = .empty,
        /// list also what is compiled already (to look at what a simulation needs)
        all: bool = false,

        /// neither compiled nor in the list yet
        pub fn lacks(self: *const Wanted, g: *const Gpu, key: []const u8) bool {
            if (!self.all and g.pipes.contains(key)) return false;
            for (self.keys.items) |k| if (std.mem.eql(u8, k, key)) return false;
            return true;
        }
        pub fn add(self: *Wanted, key: []const u8, code: []const u8, entry: []const u8) !void {
            try self.keys.append(self.a, try self.a.dupe(u8, key));
            try self.list.append(self.a, .{ .code = code, .entry = entry });
        }
    };

    /// Are all of these compiled? (In the browser that goes on in the background.)
    pub fn compiled(self: *Gpu, want: *const Wanted) bool {
        for (want.list.items) |k| if (k.id != api.Kernel.NONE and !self.dev.pipelineReady(k.id)) return false;
        return true;
    }

    /// (one that fails is left out, and says why when `pipeline` asks for it)
    pub fn compile(self: *Gpu, want: *Wanted) !void {
        if (want.list.items.len == 0) return;
        self.dev.createPipelines(want.list.items);
        for (want.keys.items, want.list.items) |key, k| if (k.id != api.Kernel.NONE) {
            const owned = try self.gpa.dupe(u8, key);
            errdefer self.gpa.free(owned);
            try self.names.append(self.gpa, owned);
            try self.pipes.put(self.gpa, owned, k.id);
        };
    }

    /// Pipeline for `entry` of `body` with the line `const <constant>: u32 = <value>u;` before
    /// it: a kernel whose workgroup size is chosen at run time. Cached under key@value.
    pub fn pipelineWith(self: *Gpu, comptime key: []const u8, comptime constant: []const u8, value: u32, body: []const u8, entry: []const u8) !u32 {
        var kb: [96]u8 = undefined;
        const k = try std.fmt.bufPrint(&kb, key ++ "@{d}", .{value});
        if (self.pipes.get(k)) |p| return p;
        const code = try std.fmt.allocPrint(self.gpa, "const " ++ constant ++ ": u32 = {d}u;\n{s}", .{ value, body });
        defer self.gpa.free(code);
        return self.pipeline(k, code, entry);
    }

    // ── dispatch ──
    /// A uniform slot holding `bytes`, bound at `slot`. Flushes the batch if the arena is full.
    pub fn uniform(self: *Gpu, slot: u32, bytes: []const u8) Bind {
        const need = std.mem.alignForward(usize, bytes.len, 16);
        if (self.uoff + need > self.ustage.len) self.submit();
        const off = self.uoff;
        @memcpy(self.ustage[off..][0..bytes.len], bytes);
        @memset(self.ustage[off + bytes.len ..][0 .. need - bytes.len], 0);
        self.uoff = std.mem.alignForward(usize, off + need, self.ualign);
        return .{ .slot = slot, .buf = self.ubuf, .offset = off, .size = need };
    }

    /// Allocate both uniforms without submitting between their bindings.
    pub fn uniformPair(self: *Gpu, slot0: u32, bytes0: []const u8, slot1: u32, bytes1: []const u8) [2]Bind {
        const next = std.mem.alignForward(usize, self.uoff + std.mem.alignForward(usize, bytes0.len, 16), self.ualign);
        if (next + std.mem.alignForward(usize, bytes1.len, 16) > self.ustage.len) self.submit();
        return .{ self.uniform(slot0, bytes0), self.uniform(slot1, bytes1) };
    }

    /// Room for one uniform of `uniform_bytes` and one staged block of `stage_bytes`, submitting
    /// now if either arena lacks it: a dispatch that takes one of each then cannot have the
    /// second's flush reset the arena under the first (as `uniformPair` for two uniforms).
    pub fn reserve(self: *Gpu, uniform_bytes: usize, stage_bytes: usize) void {
        const u_need = std.mem.alignForward(usize, uniform_bytes, 16);
        const s_need = std.mem.alignForward(usize, @max(stage_bytes, 16), 16);
        if (self.uoff + u_need > self.ustage.len or self.soff + s_need > self.sstage.len) self.submit();
    }

    /// Read-only data for one dispatch (e.g. a pose matrix), bound at `slot` from the storage
    /// arena: each call gets its own slot, so no buffer is needed per dispatch.
    pub fn stage(self: *Gpu, slot: u32, bytes: []const u8) Bind {
        const need = std.mem.alignForward(usize, @max(bytes.len, 16), 16);
        if (self.soff + need > self.sstage.len) self.submit();
        const off = self.soff;
        @memcpy(self.sstage[off..][0..bytes.len], bytes);
        @memset(self.sstage[off + bytes.len ..][0 .. need - bytes.len], 0);
        self.soff = std.mem.alignForward(usize, off + need, self.salign);
        return .{ .slot = slot, .buf = self.sbuf, .offset = off, .size = need };
    }

    /// A 1-D grid of `groups` workgroups as (x, y) within the per-dimension limit, for kernels
    /// that index gid.x + gid.y · num_workgroups.x · 256 (flat_index in the WGSL).
    pub fn flat(groups: u32) [2]u32 {
        if (groups <= MAX_GROUPS) return .{ @max(groups, 1), 1 };
        return .{ MAX_GROUPS, (groups + MAX_GROUPS - 1) / MAX_GROUPS };
    }

    pub fn dispatch(self: *Gpu, pipe: u32, x: u32, y: u32, z: u32, binds: []const Bind) void {
        self.counts.dispatches += 1;
        if (pipe == NO_PIPE) {
            self.bad_pipe = true;
            return;
        }
        if (x > MAX_GROUPS or y > MAX_GROUPS or z > MAX_GROUPS) {
            if (self.oversize == null) self.oversize = .{ .pipe = pipe, .n = .{ x, y, z } };
            return;
        }
        if (self.faulty and !self.small) {
            var all = self.pipes.iterator();
            while (all.next()) |k| if (k.value_ptr.* == pipe and std.mem.startsWith(u8, k.key_ptr.*, "tiles/solve")) return;
        }
        self.dev.dispatch(pipe, x, y, z, binds);
        self.open = true;
    }

    /// Time every dispatch on the GPU (native only; false when unavailable).
    pub fn setProfile(self: *Gpu, on: bool) bool {
        return self.dev.setProfile(on);
    }

    /// GPU time per pipeline since the last call, slowest first, as text lines
    /// "ms  count  pipeline" into `out`; returns the length.
    pub fn profileReport(self: *Gpu, out: []u8) usize {
        var buf: [512]api.ProfEntry = undefined;
        const n = self.dev.takeProfile(&buf);
        const es = buf[0..n];
        std.sort.block(api.ProfEntry, es, {}, struct {
            fn gt(_: void, a: api.ProfEntry, b: api.ProfEntry) bool {
                return a.ns > b.ns;
            }
        }.gt);
        var total: f64 = 0;
        var calls: u64 = 0;
        for (es) |e| {
            total += e.ns;
            calls += e.count;
        }
        var w: std.Io.Writer = .fixed(out);
        w.print("{d:9.3} ms {d:6} dispatches  total\n", .{ total * 1e-6, calls }) catch return w.end;
        for (es) |e| w.print("{d:9.3} ms {d:6}  {s}\n", .{ e.ns * 1e-6, e.count, self.pipeName(e.pipe) }) catch break;
        return w.end;
    }

    /// Name of pipeline `pipe` (its cache key), for error messages.
    pub fn pipeName(self: *Gpu, pipe: u32) []const u8 {
        var it = self.pipes.iterator();
        while (it.next()) |kv| if (kv.value_ptr.* == pipe) return kv.key_ptr.*;
        return "?";
    }

    /// Upload the uniform arena, then submit everything recorded since the last submit.
    pub fn submit(self: *Gpu) void {
        self.counts.submits += 1;
        if (self.uoff > 0) {
            self.dev.writeBuffer(self.ubuf, 0, self.ustage[0..self.uoff]);
            self.uoff = 0;
        }
        if (self.soff > 0) {
            self.dev.writeBuffer(self.sbuf, 0, self.sstage[0..self.soff]);
            self.soff = 0;
        }
        self.dev.submit();
        self.open = false;
        for (self.retired.items) |id| self.dev.destroyBuffer(id);
        self.retired.clearRetainingCapacity();
    }

    /// Submit, then block until the reads up to `ticket` have landed; reads queued after it may
    /// still be in flight (two batches at once: the next is submitted before the one before is
    /// waited on). Returns at once when they have landed already.
    pub fn waitFor(self: *Gpu, ticket: u64) !void {
        if (ticket <= self.read_landed) return;
        self.counts.waits += 1;
        self.submit();
        try self.dev.waitUpTo(ticket);
        self.read_landed = ticket;
        if (self.oversize != null) return error.DispatchTooLarge;
        if (self.bad_pipe) {
            self.bad_pipe = false;
            return error.PipelineFailed;
        }
    }

    /// The counters since the last call, then zeroed.
    pub fn countsTake(self: *Gpu) Counts {
        const c = self.counts;
        self.counts = .{};
        return c;
    }

    /// Submit, then block until every queued `read` has landed (natively by polling the device;
    /// in the browser the module suspends while the adapter awaits the reads).
    pub fn wait(self: *Gpu) !void {
        self.counts.waits += 1;
        self.submit();
        self.dev.wait() catch |err| {
            // (the system stopped some of it: in smaller pieces next time)
            if (@as(anyerror, err) == error.WorkDropped) self.piece = @max(self.piece / 4, 0.2);
            self.read_landed = self.read_seq;
            return err;
        };
        self.read_landed = self.read_seq;
        if (self.oversize != null) return error.DispatchTooLarge;
        if (self.bad_pipe) {
            self.bad_pipe = false;
            return error.PipelineFailed;
        }
    }
};
