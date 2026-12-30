//! Types shared by the backends (native webgpu.h, browser imports) and the layer above them.

pub const Usage = enum(u32) {
    /// read-write storage, copy source and destination
    storage = 0,
    /// uniform, copy destination
    uniform = 1,
};

/// A kernel to compile: the entry point `entry` of `code`. `id` is its pipeline then, or NONE if it failed.
pub const Kernel = struct {
    code: []const u8,
    entry: []const u8,
    id: u32 = NONE,
    pub const NONE = 0xffffffff;
};

/// One bind group entry (group 0): `buf` (a buffer handle) at `slot`, bytes [offset, offset+size);
/// size 0 = to the end of the buffer.
pub const Bind = extern struct {
    slot: u32,
    buf: u32,
    offset: u64 = 0,
    size: u64 = 0,
};

pub const Limits = extern struct {
    max_storage_binding: u64,
    max_buffer: u64,
    max_workgroup_storage: u32,
    max_storage_per_stage: u32,
    uniform_align: u32,
    storage_align: u32,
    /// shader-f16 enabled on the device (half-precision texels)
    has_f16: u32 = 0,
    /// WGSL packed_4x8_integer_dot_product (dot4U8Packed)
    packed_dot: u32 = 0,
    /// threads a workgroup may have
    max_invocations: u32 = 256,
    /// subgroup operations are enabled, and the smallest and largest subgroup (0: not said)
    subgroups: u32 = 0,
    subgroup_min: u32 = 0,
    subgroup_max: u32 = 0,
    /// a kernel may ask for a subgroup size (@subgroup_size)
    subgroup_control: u32 = 0,
    /// not a separate graphics card, or an Apple one: work goes over in small pieces, before a watchdog stops it
    slow: u32 = 0,
};

/// The most threads of a group under Metal. An Apple GPU divides its registers among a group's threads: a kernel that
/// needs many can run with fewer than the 1024 its limits name (384 at least). wgpu does not check that, and a
/// group that is too large does no work, without an error. (web/ebsdsim.js has the same number.)
pub const METAL_THREADS = 256;

/// GPU time of one pipeline, summed over its dispatches (profiling).
pub const ProfEntry = struct { pipe: u32, count: u32, ns: f64 };
