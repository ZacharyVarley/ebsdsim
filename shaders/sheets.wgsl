// A master pattern's two Lambert sheets (north, then south) from its fundamental sector: each pixel takes the value of an
// equivalent direction that was computed, or else of the one deepest inside the sector (src/sector.zig).
//
//   put      where in the sheets each direction of the sector is. Once for a pattern
//   unfold   a value for every pixel

const PI = 3.14159265358979;
const TIE = 1e-5;                    // differences that are rounding
struct Par { side: u32, count: u32, ops: u32, walls: u32, south: u32, eps: f32 }    // south: are there directions of the south; eps: a pixel
@group(0) @binding(0) var<uniform> P: Par;
@group(0) @binding(1) var<storage, read> kij: array<i32>;                 // per direction: column and row from the middle, sign of z
@group(0) @binding(2) var<storage, read_write> place: array<u32>;         // per pixel of both sheets: its direction's number + 1, or 0
@group(0) @binding(3) var<storage, read> value: array<f32>;
@group(0) @binding(4) var<storage, read> turn: array<vec4<f32>>;          // the operators' rows, three each, then the sector's walls
@group(0) @binding(5) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(128)
fn put(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let k = (wg.x + wg.y * 65535u) * 128u + t;
    if (k >= P.count) { return; }
    let half_ = i32(P.side / 2u);
    let at = vec2<i32>(kij[3u * k], kij[3u * k + 1u]) + half_;
    if (any(at < vec2<i32>(0)) || any(at >= vec2<i32>(i32(P.side)))) { return; }
    place[select(0u, P.side * P.side, kij[3u * k + 2u] <= 0) + u32(at.y) * P.side + u32(at.x)] = k + 1u;
}

// the equal-area map (src/lambert.zig), in 32 bits: no small difference of large numbers
fn to_sphere(x: f32, y: f32, south: bool) -> vec3<f32> {
    let a = abs(vec2<f32>(x, y)) * sqrt(PI / 2.0);
    let u = max(a.x, a.y);
    let v = min(a.x, a.y);
    if (u == 0.0) { return vec3<f32>(0.0, 0.0, select(1.0, -1.0, south)); }
    let r = 2.0 * u / PI * sqrt(max(PI - u * u, 0.0));
    let f = PI * v / (4.0 * u);
    let p = r * vec2<f32>(cos(f), sin(f));
    let h = select(p.yx, p, a.x >= a.y) * select(vec2<f32>(1.0), vec2<f32>(-1.0), vec2<f32>(x, y) < vec2<f32>(0.0));
    let z = 1.0 - 2.0 * u * u / PI;
    return normalize(vec3<f32>(h, select(z, -z, south)));
}
fn to_square(d: vec3<f32>) -> vec2<f32> {
    let u = sqrt(PI * dot(d.xy, d.xy) / (1.0 + abs(d.z)) / 2.0);        // 1 - |z| = (x² + y²) / (1 + |z|)
    let a = abs(d.xy);
    if (max(a.x, a.y) == 0.0) { return vec2<f32>(0.0); }
    let v = 4.0 * u / PI * atan2(min(a.x, a.y), max(a.x, a.y));
    return select(vec2<f32>(v, u), vec2<f32>(u, v), a.x >= a.y) / sqrt(PI / 2.0) * select(vec2<f32>(1.0), vec2<f32>(-1.0), d.xy < vec2<f32>(0.0));
}

// (the equator, on both sheets, is read from the northern one: rounding must not decide)
fn on_sheet(d: vec3<f32>) -> u32 { return select(0u, P.side * P.side, d.z < -TIE && P.south != 0u); }
fn pixel(d: vec3<f32>) -> vec2<f32> { let last = f32(P.side - 1u); return clamp((to_square(d) + 1.0) * 0.5 * last, vec2<f32>(0.0), vec2<f32>(last)); }
// is a direction (all but) on a pixel of the sector
fn computed(d: vec3<f32>) -> bool {
    let f = pixel(d);
    let m = round(f);
    return distance(f, m) < 0.01 && place[on_sheet(d) + u32(m.y) * P.side + u32(m.x)] > 0u;
}

// A pixel's equivalent directions differ in how deep inside the sector they are. Those on its walls are equally deep, but for
// rounding: then always the same one is taken, whatever the order they come in, so that symmetric pixels are equal.

@compute @workgroup_size(128)
fn unfold(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let e = (wg.x + wg.y * 65535u) * 128u + t;
    let plane = P.side * P.side;
    if (e >= 2u * plane) { return; }
    let last = f32(P.side - 1u);
    let at = vec2<f32>(f32(e % P.side), f32(e % plane / P.side));
    let d = to_sphere(2.0 * at.x / last - 1.0, 2.0 * at.y / last - 1.0, e >= plane);
    var rep = d;
    var best = -1e30;
    for (var g = 0u; g < select(P.ops, min(P.ops, 1u), P.walls == 0u); g++) {
        let q = vec3<f32>(dot(turn[3u * g].xyz, d), dot(turn[3u * g + 1u].xyz, d), dot(turn[3u * g + 2u].xyz, d));
        var deep = 1e30;
        for (var n = 0u; n < P.walls; n++) { deep = min(deep, dot(turn[3u * P.ops + n].xyz, q)); }
        // what was computed itself comes first (that goes a little beyond the walls), then the inside
        if (deep > -4.0 * P.eps && computed(q)) { deep += 8.0; } else if (deep >= -P.eps - TIE) { deep += 4.0; }
        if (deep > best + TIE || (deep >= best - TIE && dot(q - rep, vec3<f32>(0.31, 0.52, 0.79)) > TIE)) {
            best = deep;
            rep = q;
        }
    }
    let sheet = on_sheet(rep);
    // between the stored pixels only (their weights made to add up to 1), so that the sector's edge does not blend with
    // pixels outside it
    let f = pixel(rep);
    let c = vec2<u32>(floor(f));
    let c1 = min(c + 1u, vec2<u32>(P.side - 1u));
    let w = f - floor(f);
    var sum = vec2<f32>(0.0);
    for (var i = 0u; i < 4u; i++) {
        let right = (i & 1u) != 0u;
        let down = i > 1u;
        let p = place[sheet + select(c.y, c1.y, down) * P.side + select(c.x, c1.x, right)];
        let v = select(1.0 - w.x, w.x, right) * select(1.0 - w.y, w.y, down);
        if (p > 0u) { sum += v * vec2<f32>(value[p - 1u], 1.0); }
    }
    if (sum.y > 1e-3) { out[e] = sum.x / sum.y; return; }
    // or the nearest one that is stored
    let m = vec2<i32>(round(f));
    for (var r = 0; r < 8; r++) {
        for (var i = -r; i <= r; i++) {
            for (var j = -r; j <= r; j++) {
                let q = m + vec2<i32>(j, i);
                if (any(q < vec2<i32>(0)) || any(q >= vec2<i32>(i32(P.side)))) { continue; }
                let p = place[sheet + u32(q.y) * P.side + u32(q.x)];
                if (p > 0u) { out[e] = value[p - 1u]; return; }
            }
        }
    }
    out[e] = 0.0;
}
