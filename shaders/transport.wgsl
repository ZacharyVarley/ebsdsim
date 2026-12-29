// Electrons in a flat solid without random numbers: the transport equation, whose answer is what
// a Monte Carlo program gives with infinitely many electrons (transport.zig sets it up).
//
// Electrons only lose energy, so the energies are solved one after the other from the beam's
// down. At each energy the unknown is the number of electrons per depth and direction: 32 modes
// in azimuth, 2 × 16 angles to the surface normal, 5 layers with 4 depths each. A workgroup
// takes one mode through all energies by itself. Several runs with different layers, or with
// electrons that set out at different depths, go side by side.

const N = 16u;        // angles down, and as many up
const L = 32u;        // Legendre polynomials
const P = 5u;         // layers
const D = 4u;         // depths in a layer
const Z = 20u;        // P · D
const PAIR = 2u;      // depths a thread takes
const THREADS = 160u; // N · Z / PAIR

struct Par {
    G: u32,           // energies
    n_phi: u32,       // azimuths of the output
    n_zo: u32,        // depths of the output
    n_flight: u32,    // stored lengths of the last flight
    start: u32,       // 1: electrons set out at the depth numbered as the run, not the beam
    first_run: u32,
    // where things are in `tab`
    S: u32, F: u32, mu: u32, w: u32, lam: u32, lam0: u32, C: u32, W: u32, first: u32, last: u32,
    thick: u32, h: u32, iter: u32, s: u32, beam: u32, count: u32, el_on: u32, to_out: u32,
    zo: u32, wo: u32, cosm: u32, exact: u32, R: u32, leave: u32, flights: u32,
    extra: u32,       // 1: runs side by side, mode 0 alone (which is the mean over the azimuth)
}
@group(0) @binding(0) var<uniform> U: Par;
@group(0) @binding(1) var<storage, read> tab: array<f32>;
@group(0) @binding(2) var<storage, read_write> phi: array<f32>;   // moments [run][mode][G][L][Z]
@group(0) @binding(3) var<storage, read_write> psi: array<f32>;   // flux [run][mode][G][down, up][N][Z]
@group(0) @binding(4) var<storage, read_write> res: array<f32>;   // what a kernel gives
@group(0) @binding(5) var<storage, read> base: array<f32>;        // an earlier kernel's result

// a layer's answer at its points: to a source at its points (own), to what enters (enter);
// and what goes on to the next layer: of its source (go), of what enters (through)
var<workgroup> own: array<f32, 1280>;    // [N][P][D][D]
var<workgroup> enter: array<f32, 320>;   // [N][P][D]
var<workgroup> go: array<f32, 320>;
var<workgroup> through: array<f32, 80>;  // [N][P]
var<workgroup> lam: array<f32, LAM>;     // [L][N] Legendre functions of this mode, where there is room (LAM = L N)
var<workgroup> q: array<f32, 640>;       // source [down, up][N][Z]
var<workgroup> ps: array<f32, 640>;      // flux
var<workgroup> a: array<f32, 640>;       // moments in and out [L][Z]
// what a thread keeps for itself: at its depths (2) for both sides or its (at most 2) moments
var<private> qa: array<f32, 4>;          // source from higher energies
var<private> f: array<f32, 4>;
var<private> r: array<f32, 4>;
var<private> d: array<f32, 4>;
var<private> at_lam: u32;
fn legendre(l: u32, i: u32) -> f32 {
    if (LAM < L * N) { return tab[at_lam + l * N + i]; }
    return lam[(l * N + i) % LAM];
}

// x solves (C + t W)ᵀ x = unit vector i, y = the values at the layer's far edge
fn layer(j: u32, p: u32, i: u32, sig: f32, run: u32) {
    let c = tab[U.thick + run * P + p] / tab[U.mu + j];
    var A: array<array<f32, 4>, 4>;
    var x: array<f32, 4>;
    var y: array<f32, 4>;
    for (var m = 0u; m < D; m++) {
        for (var n = 0u; n < D; n++) { A[m][n] = tab[U.C + n * D + m]; }
        A[m][m] += sig * c * tab[U.W + m];
        x[m] = select(0.0, 1.0, m == i);
        y[m] = tab[U.last + m];
    }
    for (var k = 0u; k < D; k++) {
        let v = 1.0 / A[k][k];
        for (var m = k + 1u; m < D; m++) {
            let e = A[m][k] * v;
            for (var n = k + 1u; n < D; n++) { A[m][n] -= e * A[k][n]; }
            x[m] -= e * x[k];
            y[m] -= e * y[k];
        }
    }
    for (var kk = D; kk > 0u; kk--) {
        let k = kk - 1u;
        for (var n = k + 1u; n < D; n++) { x[k] -= A[k][n] * x[n]; y[k] -= A[k][n] * y[n]; }
        x[k] /= A[k][k];
        y[k] /= A[k][k];
    }
    let at = (j * P + p) * D + i;
    var e = 0.0;
    var t = 0.0;
    for (var k = 0u; k < D; k++) {
        own[at * D + k] = x[k] * tab[U.W + k] * c;
        e += x[k] * tab[U.first + k];
        t += y[k] * tab[U.first + k];
    }
    enter[at] = e;
    go[at] = y[i] * tab[U.W + i] * c;
    if (i == 0u) { through[j * P + p] = t; }
}

fn down(j: u32, z: u32) -> f32 {
    let p = z / D;
    var v = 0.0;
    for (var b = 0u; b < p; b++) {
        let y = j * P + b;
        v *= through[y];
        for (var k = 0u; k < D; k++) { v += go[y * D + k] * q[j * Z + b * D + k]; }
    }
    let y = (j * P + p) * D + z % D;
    v *= enter[y];
    for (var k = 0u; k < D; k++) { v += own[y * D + k] * q[j * Z + p * D + k]; }
    return v;
}

// what arrives going up at the bottom edge of the layers above `p`
fn rising(j: u32, p: u32) -> f32 {
    var v = 0.0;
    for (var b = P; b > p; b--) {
        let y = j * P + b - 1u;
        v *= through[y];
        for (var k = 0u; k < D; k++) { v += go[y * D + 3u - k] * q[(N + j) * Z + (b - 1u) * D + k]; }
    }
    return v;
}
fn up(j: u32, z: u32) -> f32 {
    let p = z / D;
    let y = (j * P + p) * D + 3u - z % D;
    var v = rising(j, p + 1u) * enter[y];
    for (var k = 0u; k < D; k++) { v += own[y * D + 3u - k] * q[(N + j) * Z + p * D + k]; }
    return v;
}

// moments a → source per angle q. Even and odd l + m tell up from down.
fn angles(m: u32, j: u32, z0: u32, add: bool) {
    for (var z = z0; z < z0 + PAIR; z++) {
        var even = 0.0;
        var odd = 0.0;
        for (var l = m; l < L; l += 2u) { even += (f32(l) + 0.5) * legendre(l, j) * a[l * Z + z]; }
        for (var l = m + 1u; l < L; l += 2u) { odd += (f32(l) + 0.5) * legendre(l, j) * a[l * Z + z]; }
        var u = even + odd;
        var v = even - odd;
        if (add) { u += qa[z - z0]; v += qa[PAIR + z - z0]; }
        q[j * Z + z] = u;
        q[(N + j) * Z + z] = v;
    }
}
fn fly(j: u32, z0: u32) {
    for (var z = z0; z < z0 + PAIR; z++) {
        ps[j * Z + z] = down(j, z);
        ps[(N + j) * Z + z] = up(j, z);
    }
}
fn moments(m: u32, j: u32, z0: u32) {
    for (var l = m + j; l < L; l += N) {
        let sign = select(1.0, -1.0, ((l + m) & 1u) == 1u);
        for (var z = z0; z < z0 + PAIR; z++) {
            var v = 0.0;
            for (var i = 0u; i < N; i++) { v += tab[U.w + i] * legendre(l, i) * (ps[i * Z + z] + sign * ps[(N + i) * Z + z]); }
            a[l * Z + z] = v;
        }
    }
}

fn own_moment(first: u32, l: u32, z: u32) -> u32 { return select(0u, PAIR, l > first) + z; }

@compute @workgroup_size(THREADS)
fn march(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let m = wg.x;
    let run = wg.y + U.first_run;
    let j = t / (Z / PAIR);
    let z0 = (t % (Z / PAIR)) * PAIR;
    let G = U.G;
    at_lam = U.lam + m * L * N;
    if (LAM == L * N) { for (var i = t; i < L * N; i += THREADS) { lam[i % LAM] = tab[at_lam + i]; } }
    let at_phi = (wg.y * select(L, 1u, U.extra == 1u) + m) * G * L * Z;
    let at_psi = (wg.y * select(L, 1u, U.extra == 1u) + m) * G * 2u * N * Z;
    let at_beam = U.beam + run * G * Z;
    for (var g = 0u; g < G; g++) {
        let it = U.iter + (m * G + g) * 4u;
        let sig = tab[it];
        let mid = tab[it + 1u];
        let half = tab[it + 2u];
        let rounds = u32(tab[it + 3u]);
        for (var z = z0; z < z0 + PAIR; z++) { layer(j, z / D, z % D, sig, run); }
        // what arrives from higher energies: straight on in angles, scattered in moments
        for (var side = 0u; side < 2u; side++) {
            for (var z = z0; z < z0 + PAIR; z++) {
                var v = 0.0;
                for (var b = 0u; b < g; b++) { v += tab[U.F + g * G + b] * psi[at_psi + ((b * 2u + side) * N + j) * Z + z]; }
                qa[side * PAIR + z - z0] = v;
            }
        }
        for (var l = m + j; l < L; l += N) {
            let row = U.S + (g * G) * L + l;
            let s = tab[U.s + g * L + l];
            let l0 = tab[U.lam0 + m * L + l];
            for (var z = z0; z < z0 + PAIR; z++) {
                var v = 0.0;
                for (var b = 0u; b < g; b++) { v += tab[row + b * L] * phi[at_phi + (b * L + l) * Z + z]; }
                if (U.start == 0u) {
                    var x = s * tab[at_beam + g * Z + z];
                    for (var b = 0u; b < g; b++) { x += tab[row + b * L] * tab[at_beam + b * Z + z]; }
                    v += l0 * x;
                } else if (z == run) {
                    // (the flux of the whole problem, mode 0)
                    v += tab[U.count + g * L + l] * (base[(g * L + l) * Z + z] + l0 * tab[U.beam + g * Z + z]);
                }
                a[l * Z + z] = v;
            }
        }
        workgroupBarrier();
        angles(m, j, z0, true);
        workgroupBarrier();
        for (var z = z0; z < z0 + PAIR; z++) {
            qa[z - z0] = q[j * Z + z];
            qa[PAIR + z - z0] = q[(N + j) * Z + z];
        }
        fly(j, z0);
        workgroupBarrier();
        moments(m, j, z0);
        // f = base + scatter(f) by Chebyshev's iteration, from a straight line through the last two energies
        for (var l = m + j; l < L; l += N) {
            let s = tab[U.s + g * L + l];
            for (var z = z0; z < z0 + PAIR; z++) {
                let i = l * Z + z;
                let o = own_moment(m + j, l, z - z0);
                r[o] = a[i];
                f[o] = a[i];
                if (g > 2u) {
                    f[o] = (2.0 * phi[at_phi + (g - 1u) * L * Z + i] / tab[U.h + g - 1u] - phi[at_phi + (g - 2u) * L * Z + i] / tab[U.h + g - 2u]) * tab[U.h + g];
                }
                a[i] = s * f[o];
            }
        }
        workgroupBarrier();
        angles(m, j, z0, false);
        workgroupBarrier();
        fly(j, z0);
        workgroupBarrier();
        moments(m, j, z0);
        for (var l = m + j; l < L; l += N) {
            let s = tab[U.s + g * L + l];
            for (var i = l * Z + z0; i < l * Z + z0 + PAIR; i++) {
                let o = own_moment(m + j, l, i - l * Z - z0);
                r[o] += a[i] - f[o];
                d[o] = r[o] / mid;
                a[i] = s * d[o];
            }
        }
        var rho = half / mid;
        for (var k = 0u; k < rounds; k++) {
            workgroupBarrier();
            angles(m, j, z0, false);
            workgroupBarrier();
            fly(j, z0);
            workgroupBarrier();
            moments(m, j, z0);
            let old = rho;
            rho = 1.0 / (2.0 * mid / half - rho);
            for (var l = m + j; l < L; l += N) {
                let s = tab[U.s + g * L + l];
                for (var i = l * Z + z0; i < l * Z + z0 + PAIR; i++) {
                    let o = own_moment(m + j, l, i - l * Z - z0);
                    f[o] += d[o];
                    r[o] += a[i] - d[o];
                    d[o] = rho * old * d[o] + 2.0 * rho / half * r[o];
                    a[i] = s * d[o];
                }
            }
        }
        for (var l = m + j; l < L; l += N) {
            let s = tab[U.s + g * L + l];
            for (var i = l * Z + z0; i < l * Z + z0 + PAIR; i++) {
                let o = own_moment(m + j, l, i - l * Z - z0);
                f[o] += d[o];
                phi[at_phi + g * L * Z + i] = f[o];
                a[i] = s * f[o];
            }
        }
        workgroupBarrier();
        angles(m, j, z0, true);
        workgroupBarrier();
        fly(j, z0);
        for (var z = z0; z < z0 + PAIR; z++) {
            psi[at_psi + ((g * 2u) * N + j) * Z + z] = ps[j * Z + z];
            psi[at_psi + ((g * 2u + 1u) * N + j) * Z + z] = ps[(N + j) * Z + z];
        }
        // what leaves through the surface, per steradian
        if (z0 == 0u && U.extra == 1u) { res[(wg.y * G + g) * N + j] = tab[U.mu + j] * rising(j, 0u); }
        workgroupBarrier();
    }
}

// Source of the last elastic collision [exit angle][depth][azimuth][energy]
var<workgroup> am: array<f32, 640>;  // [mode][Z]
var<workgroup> ap: array<f32, 480>;  // [azimuth][Z]

@compute @workgroup_size(160)
fn source(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let g = wg.x;
    let j = wg.y;
    let G = U.G;
    let b0 = U.beam + g * Z;
    for (var i = t; i < L * Z; i += 160u) {
        let m = i / Z;
        let z = i % Z;
        var v = tab[U.el_on + g] * psi[((m * G + g) * 2u * N + N + j) * Z + z];
        for (var l = m; l < L; l++) {
            let x = (f32(l) + 0.5) * tab[U.lam + (m * L + l) * N + j] * tab[U.count + g * L + l] *
                (phi[((m * G + g) * L + l) * Z + z] + tab[U.lam0 + m * L + l] * tab[b0 + z]);
            v += select(x, -x, ((l + m) & 1u) == 1u);
        }
        am[i] = v;
    }
    workgroupBarrier();
    for (var i = t; i < U.n_phi * Z; i += 160u) {
        let p = i / Z;
        let z = i % Z;
        var v = tab[U.exact + (g * N + j) * U.n_phi + p] * tab[b0 + z];
        for (var m = 0u; m < L; m++) { v += am[m * Z + z] * tab[U.cosm + m * U.n_phi + p]; }
        ap[i] = v;
    }
    workgroupBarrier();
    for (var i = t; i < U.n_phi * U.n_zo; i += 160u) {
        let p = i / U.n_zo;
        let k = i % U.n_zo;
        var v = 0.0;
        for (var z = 0u; z < Z; z++) { v += ap[p * Z + z] * tab[U.to_out + k * Z + z]; }
        res[((j * U.n_zo + k) * U.n_phi + p) * G + g] = v * tab[U.wo + k];
    }
}

// The last flight: losses, and no further elastic collision
var<workgroup> tb: array<f32, 3072>;  // [azimuth][energy]

@compute @workgroup_size(128)
fn leave(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let j = wg.x;
    let k = wg.y;
    let G = U.G;
    let path = tab[U.zo + k] / tab[U.mu + j];
    var c = 0u;
    while (c < U.n_flight - 1u && tab[U.flights + c + 1u] <= path) { c++; }
    let gone = c >= U.n_flight - 1u;
    var u = 0.0;
    if (!gone) { u = (path - tab[U.flights + c]) / (tab[U.flights + c + 1u] - tab[U.flights + c]); }
    let R0 = U.R + c * G * G;
    let R1 = select(R0 + G * G, R0, gone);
    let at = (j * U.n_zo + k) * U.n_phi * G;
    for (var i = t; i < U.n_phi * G; i += 128u) {
        tb[i] = select(base[at + i] * exp(-tab[U.leave + i % G] * path), 0.0, gone);
    }
    workgroupBarrier();
    for (var i = t; i < U.n_phi * G; i += 128u) {
        let p = i / G;
        let h = i % G;
        var v = 0.0;
        for (var g = 0u; g <= h; g++) { v += ((1.0 - u) * tab[R0 + h * G + g] + u * tab[R1 + h * G + g]) * tb[p * G + g]; }
        res[at + i] = v;
    }
}
