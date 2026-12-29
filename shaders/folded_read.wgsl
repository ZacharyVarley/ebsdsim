// Folded waves, from the grids to the directions asked for (folded.wgsl has the rest).
struct Face { n: vec3<f32>, d: f32, lim: f32, stage: f32, pad: vec2<f32> }   // a normal, its plane spacing, cosine of its cone, stage of the choice
struct Frame {
    e1: vec3<f32>, k: f32,
    e2: vec3<f32>, face: f32,
    R: vec4<f32>,             // the cell of the plane
    n: vec2<u32>, t: vec2<u32>,
    own: u32,                 // rotations that keep the normal
    count: u32,               // directions
    faces: u32, ops: u32,
    sites: u32, emitters: u32, grid: u32, first: u32,
}
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var<storage, read> dir: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> face: array<Face>;
@group(0) @binding(3) var<storage, read> rot: array<f32>;
@group(0) @binding(4) var<storage, read_write> pick: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> y: array<f32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;
@group(0) @binding(7) var<storage, read> site: array<u32>;
@group(0) @binding(8) var<storage, read_write> total: array<f32>;

fn turned(m: u32, v: vec3<f32>) -> vec3<f32> {
    let i = 9u * m;
    return v.x * vec3<f32>(rot[i], rot[i + 1u], rot[i + 2u]) + v.y * vec3<f32>(rot[i + 3u], rot[i + 4u], rot[i + 5u]) + v.z * vec3<f32>(rot[i + 6u], rot[i + 7u], rot[i + 8u]);
}

// of the normals whose cone holds the direction the lowest stage wins, then the widest planes
@compute @workgroup_size(128)
fn choose(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let e = (wg.x + wg.y * 65535u) * 128u + t;
    if (e >= F.count) { return; }
    let v = -dir[e].xyz;
    var best = -9.0;
    for (var i = 0u; i < F.ops; i++) {
        let w = turned(i, v);
        for (var j = 0u; j < F.faces; j++) {
            let f = face[j];
            let c = dot(w, f.n);
            let s = select(c - 1.0, 100.0 - 10.0 * f.stage + f.d + 1e-3 * c, c > f.lim);
            if (s > best) { best = s; pick[e] = vec4<f32>(w, f32(j)); }
        }
    }
}

@compute @workgroup_size(128)
fn gather(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let e = (wg.x + wg.y * 65535u) * 128u + t;
    let n = F.grid * F.t.x * F.t.y;
    if (e >= n * F.sites) { return; }
    let s = e / n;
    var v = 0.0;
    for (var i = 0u; i < F.emitters; i++) { if (site[i] == s) { v += y[i * n + e % n]; } }
    total[e] = v;
}

fn lag(f: f32) -> vec4<f32> {
    return vec4<f32>(-f * (f - 1.0) * (f - 2.0) / 6.0, (f + 1.0) * (f - 1.0) * (f - 2.0) / 2.0, -(f + 1.0) * f * (f - 2.0) / 2.0, (f + 1.0) * f * (f - 1.0) / 6.0);
}

@compute @workgroup_size(128)
fn look(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let e = (wg.x + wg.y * 65535u) * 128u + t;
    if (e >= F.count || pick[e].w != F.face) { return; }
    let n = F.grid * F.t.x * F.t.y;
    for (var s = 0u; s < F.sites; s++) { out[e * F.sites + s] = 0.0; }
    for (var o = 0u; o < F.own; o++) {
        let u = turned(F.first + o, pick[e].xyz);
        let q = F.k * vec2<f32>(dot(u, F.e1), dot(u, F.e2));
        let x = vec2<f32>(dot(q, F.R.xy), dot(q, F.R.zw)) * vec2<f32>(F.t);
        let f = x - floor(x);
        let w0 = lag(f.x);
        let w1 = lag(f.y);
        let c = vec2<i32>(floor(x)) - 1;
        let T = vec2<i32>(F.t);
        for (var i = 0; i < 4; i++) {
            let a = c.x + i;
            let ba = (a + 1024 * T.x) / T.x - 1024;
            let ia = u32(select(ba, ba + i32(F.n.x), ba < 0));
            for (var j = 0; j < 4; j++) {
                let b = c.y + j;
                let bb = (b + 1024 * T.y) / T.y - 1024;
                let ib = u32(select(bb, bb + i32(F.n.y), bb < 0));
                let at = (u32(a - ba * T.x) * F.t.y + u32(b - bb * T.y)) * F.grid + ia * F.n.y + ib;
                for (var s = 0u; s < F.sites; s++) { out[e * F.sites + s] += w0[i] * w1[j] * y[s * n + at]; }
            }
        }
    }
    for (var s = 0u; s < F.sites; s++) { out[e * F.sites + s] /= f32(F.own); }
}
