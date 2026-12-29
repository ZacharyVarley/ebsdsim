// The light of a long escape length without its shallow part, and that part from another solver. (Below
// zero: the direction is marked, see tiles.wgsl.)
struct Par { n: u32, factor: f32 }
@group(0) @binding(0) var<uniform> P: Par;
@group(0) @binding(1) var<storage, read> two: array<f32>;      // all, then the shallow part
@group(0) @binding(2) var<storage, read> top: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(128)
fn join(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let e = (wg.x + wg.y * 65535u) * 128u + t;
    if (e >= P.n) { return; }
    // (a part without any light was not computed: then there is none at all, which is noticed)
    out[e] = select(select(two[e] - two[P.n + e] + P.factor * top[e], 0.0, two[e] == 0.0 || top[e] == 0.0), -1.0, two[e] < 0.0);
}
