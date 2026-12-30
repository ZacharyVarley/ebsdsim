const std = @import("std");

// ebsdsim build.
//   zig build -Doptimize=ReleaseFast   native shared library (zig-out/bin or lib) + probe
//   zig build wasm                     zig-out/web/ebsdsim.wasm (browser; adapter: web/ebsdsim.js)
//   zig build probe                    run the native GPU probe
//   zig build test                     host-side unit tests (crystallography, files; no GPU)
// The native library loads wgpu-native at run time (no link-time dependency), so only the
// WebGPU header is needed to build. -Dwgpu=<dir> points at an unpacked wgpu-native release
// (by default the one scripts/fetch_deps.py fetches for this machine).
pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const wasm_optimize = b.option(std.builtin.OptimizeMode, "wasm-optimize", "optimization of ebsdsim.wasm (default ReleaseFast)") orelse .ReleaseFast;
    const wgpu_dir = b.option([]const u8, "wgpu", "unpacked wgpu-native release (include/webgpu)") orelse
        b.pathJoin(&.{ ".deps/wgpu-native", hostWgpu(b.graph.host.result) });

    // the atoms' cross sections (tools/ makes the file); -Datoms= takes another file of the format
    const atoms: std.Build.Module.CreateOptions = .{ .root_source_file = if (b.option([]const u8, "atoms", "tables of the atoms (default src/sim/atoms.bin)")) |f| .{ .cwd_relative = f } else b.path("src/sim/atoms.bin") };

    const shaders = b.createModule(.{ .root_source_file = b.path("shaders/shaders.zig") });

    // webgpu.h → Zig declarations (types and proc typedefs; functions are resolved at run time).
    const tc = b.addTranslateC(.{
        .root_source_file = b.path("src/gpu/webgpu_c.h"),
        .target = target,
        .optimize = optimize,
        .link_libc = false,
    });
    tc.addIncludePath(b.path("src/gpu/cshim"));
    tc.addIncludePath(.{ .cwd_relative = b.pathJoin(&.{ wgpu_dir, "include" }) });
    const webgpu_c = tc.createModule();

    // Native shared library (Python loads it with ctypes).
    // (stripped outside Debug: debug information names the directories of the machine that built it)
    const lib_mod = b.createModule(.{
        .root_source_file = b.path("src/native_api.zig"),
        .target = target,
        .optimize = optimize,
        .strip = optimize != .Debug,
    });
    lib_mod.addImport("webgpu_c", webgpu_c);
    // dlopen on Linux / macOS needs libc; Windows loads through kernel32 and links none.
    if (target.result.os.tag != .windows) lib_mod.link_libc = true;
    lib_mod.addImport("shaders", shaders);
    lib_mod.addAnonymousImport("atoms.bin", atoms);
    const lib = b.addLibrary(.{ .name = "ebsdsim", .root_module = lib_mod, .linkage = .dynamic });
    // room in the header for the paths that packagers write into it (macOS)
    lib.headerpad_max_install_names = true;
    b.installArtifact(lib);

    // Native probe: open the GPU, print the adapter, run a tiny kernel.
    const probe_mod = b.createModule(.{
        .root_source_file = b.path("tests/probe.zig"),
        .strip = optimize != .Debug,
        .target = target,
        .optimize = optimize,
    });
    probe_mod.addImport("webgpu_c", webgpu_c);
    probe_mod.addImport("shaders", shaders);
    probe_mod.addImport("ebsdsim", lib_mod);
    const probe = b.addExecutable(.{ .name = "probe", .root_module = probe_mod });
    b.installArtifact(probe);
    const run_probe = b.addRunArtifact(probe);
    run_probe.addArg(b.pathJoin(&.{ wgpu_dir, "lib" }));
    b.step("probe", "run the native GPU probe").dependOn(&run_probe.step);

    // Host-side unit tests: everything that needs no GPU.
    const test_step = b.step("test", "run the host-side unit tests");
    const t_mod = b.createModule(.{ .root_source_file = b.path("src/host_tests.zig"), .target = target, .optimize = optimize });
    t_mod.addAnonymousImport("atoms.bin", atoms);
    const t = b.addTest(.{ .root_module = t_mod });
    test_step.dependOn(&b.addRunArtifact(t).step);

    // Browser module: wasm32-freestanding, GPU calls imported from web/ebsdsim.js.
    const wasm_target = b.resolveTargetQuery(.{ .cpu_arch = .wasm32, .os_tag = .freestanding });
    const wasm_mod = b.createModule(.{
        .root_source_file = b.path("src/web_api.zig"),
        .target = wasm_target,
        .optimize = wasm_optimize,
    });
    wasm_mod.addImport("shaders", shaders);
    wasm_mod.addAnonymousImport("atoms.bin", atoms);
    const wasm = b.addExecutable(.{ .name = "ebsdsim", .root_module = wasm_mod });
    wasm.entry = .disabled;
    wasm.rdynamic = true;
    const install_wasm = b.addInstallArtifact(wasm, .{ .dest_dir = .{ .override = .{ .custom = "web" } } });
    b.step("wasm", "build zig-out/web/ebsdsim.wasm").dependOn(&install_wasm.step);
}

/// The wheel platform tag of this machine, under which scripts/fetch_deps.py unpacks its
/// wgpu-native release (host_wheel_tag there).
fn hostWgpu(t: std.Target) []const u8 {
    const arm = t.cpu.arch == .aarch64;
    return switch (t.os.tag) {
        .windows => if (arm) "win_arm64" else "win_amd64",
        .macos => if (arm) "macosx_11_0_arm64" else "macosx_11_0_x86_64",
        else => if (arm) "manylinux_2_28_aarch64" else "manylinux_2_28_x86_64",
    };
}
