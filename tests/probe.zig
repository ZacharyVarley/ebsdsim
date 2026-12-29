//! Native GPU probe: open wgpu-native, report the adapter and limits, simulate a small master.
//!   zig build probe            (the path to wgpu-native's lib/ is passed by build.zig)
const std = @import("std");
const es = @import("ebsdsim");
const gpu = es.gpu;

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    var args = try init.minimal.args.iterateAllocator(gpa);
    defer args.deinit();
    _ = args.next();
    const lib_path = args.next() orelse ".deps/wgpu-native/win_amd64/lib";

    const dev = try gpu.Backend.Device.init(gpa, lib_path);
    const e = try es.engine.Engine.create(gpa, dev);
    defer {
        e.destroy();
        dev.deinit();
    }
    const lim = e.g.lim;
    std.debug.print("adapter: {s}\nlimits: storage binding {d} MiB, buffer {d} MiB, workgroup storage {d} B, storage/stage {d}, uniform align {d}\n", .{
        dev.info(), lim.max_storage_binding >> 20, lim.max_buffer >> 20, lim.max_workgroup_storage, lim.max_storage_per_stage, lim.uniform_align,
    });

    // nickel, 20 kV, a 61 × 61 master
    const crystal = es.crystal;
    const sites = [_]crystal.Site{.{ .z = 28, .xyz = .{ 0, 0, 0 }, .occupancy = 1, .b_iso = 0.35 }};
    e.setCrystal(try crystal.Cell.init(gpa, 225, .{ 3.524, 3.524, 3.524, 90, 90, 90 }, &sites));
    try e.configure("{\"halfw\":30,\"energy_binwidth_keV\":4}");
    const t0 = std.Io.Timestamp.now(init.io, .awake);
    whole(e) catch |err| {
        var buf: [1024]u8 = undefined;
        std.debug.print("simulation failed: {s}: {s}\n", .{ @errorName(err), buf[0..e.takeError(&buf)] });
        return err;
    };
    const sm = e.sim.?.summary;
    std.debug.print("nickel: {d} directions, {d} of {d} bins, {d} failed, in {d:.2} s\n", .{
        sm.n_k, sm.n_bins_run, sm.n_bins, sm.failed, @as(f64, @floatFromInt(std.Io.Timestamp.now(init.io, .awake).nanoseconds - t0.nanoseconds)) / 1e9,
    });
    if (dev.takeError()) |m| std.debug.print("error: {s}\n", .{m});
}

fn whole(e: *es.engine.Engine) !void {
    try es.simulate.begin(e);
    while (try es.simulate.step(e)) {}
}
