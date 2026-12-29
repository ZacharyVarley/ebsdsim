// Do subgroups work here as the engine's kernels need them (gpu/gpu.zig): `threads` in a row form
// one, and sums and exchanges give the right numbers? out: the subgroup's size, 0 where they do not.
// (gpu.zig writes the `enable` lines, the workgroup's size N and an attribute before this text)
@group(0) @binding(0) var<storage, read_write> out: array<u32>;

fn check(t: u32, n: u32, s: u32) {
    let first = t / n * n;
    let sum = subgroupAdd(vec2<f32>(f32(t % 7u), 1.0));
    var want = 0.0;
    for (var i = first; i < first + n; i++) { want += f32(i % 7u); }
    var ok = s == t - first && sum.x == want && sum.y == f32(n);
    for (var b = 1u; b < n; b *= 2u) { ok = ok && subgroupShuffleXor(t, b) == (t ^ b); }
    out[t] = select(0u, n, ok);
}
