//! Vectors, 3 × 3 matrices and quaternions in f64 (host side).
//!
//! A quaternion is (w, x, y, z), unit, and acts on a vector as q v q*.
const std = @import("std");

pub const Quat = [4]f64;
pub const Vec3 = [3]f64;
/// row-major 3×3
pub const Mat3 = [9]f64;

pub const quat_identity: Quat = .{ 1, 0, 0, 0 };

pub fn dot(a: Vec3, b: Vec3) f64 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

pub fn cross(a: Vec3, b: Vec3) Vec3 {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}

pub fn add(a: Vec3, b: Vec3) Vec3 {
    return .{ a[0] + b[0], a[1] + b[1], a[2] + b[2] };
}

pub fn sub(a: Vec3, b: Vec3) Vec3 {
    return .{ a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}

pub fn scale(a: Vec3, s: f64) Vec3 {
    return .{ a[0] * s, a[1] * s, a[2] * s };
}

pub fn norm(a: Vec3) f64 {
    return @sqrt(dot(a, a));
}

pub fn normalize(a: Vec3) Vec3 {
    const n = norm(a);
    return if (n > 0) scale(a, 1.0 / n) else a;
}

pub fn qmul(a: Quat, b: Quat) Quat {
    return .{
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    };
}

pub fn qconj(q: Quat) Quat {
    return .{ q[0], -q[1], -q[2], -q[3] };
}

/// Unit norm with a non-negative real part.
pub fn qstd(q: Quat) Quat {
    const n = @sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    const s: f64 = if (n == 0) 1 else (if (q[0] < 0) -1.0 / n else 1.0 / n);
    return .{ q[0] * s, q[1] * s, q[2] * s, q[3] * s };
}

/// q v q*
pub fn qapply(q: Quat, v: Vec3) Vec3 {
    const u: Vec3 = .{ q[1], q[2], q[3] };
    const t = scale(cross(u, v), 2);
    return add(add(v, scale(t, q[0])), cross(u, t));
}

/// The matrix of v ↦ q v q*.
pub fn toMat(q: Quat) Mat3 {
    const w = q[0];
    const x = q[1];
    const y = q[2];
    const z = q[3];
    return .{
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y),
        2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y),
    };
}

/// The quaternion of a rotation matrix (Shepperd's method).
pub fn fromMat(m: Mat3) Quat {
    const tr = m[0] + m[4] + m[8];
    var q: Quat = undefined;
    if (tr > 0) {
        const s = @sqrt(tr + 1.0) * 2;
        q = .{ 0.25 * s, (m[7] - m[5]) / s, (m[2] - m[6]) / s, (m[3] - m[1]) / s };
    } else if (m[0] > m[4] and m[0] > m[8]) {
        const s = @sqrt(1.0 + m[0] - m[4] - m[8]) * 2;
        q = .{ (m[7] - m[5]) / s, 0.25 * s, (m[1] + m[3]) / s, (m[2] + m[6]) / s };
    } else if (m[4] > m[8]) {
        const s = @sqrt(1.0 + m[4] - m[0] - m[8]) * 2;
        q = .{ (m[2] - m[6]) / s, (m[1] + m[3]) / s, 0.25 * s, (m[5] + m[7]) / s };
    } else {
        const s = @sqrt(1.0 + m[8] - m[0] - m[4]) * 2;
        q = .{ (m[3] - m[1]) / s, (m[2] + m[6]) / s, (m[5] + m[7]) / s, 0.25 * s };
    }
    return qstd(q);
}

pub fn matMul(a: Mat3, b: Mat3) Mat3 {
    var o: Mat3 = undefined;
    for (0..3) |i| for (0..3) |j| {
        o[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
    };
    return o;
}

pub fn matVec(m: Mat3, v: Vec3) Vec3 {
    return .{
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    };
}

pub fn transpose(m: Mat3) Mat3 {
    return .{ m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8] };
}

pub fn det(m: Mat3) f64 {
    return m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
}

/// The inverse of a 3 × 3 matrix (row-major), by its adjugate; NaN where it is singular.
pub fn inverse(m: Mat3) Mat3 {
    const d = det(m);
    const k = if (d != 0) 1 / d else std.math.nan(f64);
    return .{
        (m[4] * m[8] - m[5] * m[7]) * k, (m[2] * m[7] - m[1] * m[8]) * k, (m[1] * m[5] - m[2] * m[4]) * k,
        (m[5] * m[6] - m[3] * m[8]) * k, (m[0] * m[8] - m[2] * m[6]) * k, (m[2] * m[3] - m[0] * m[5]) * k,
        (m[3] * m[7] - m[4] * m[6]) * k, (m[1] * m[6] - m[0] * m[7]) * k, (m[0] * m[4] - m[1] * m[3]) * k,
    };
}

// ── tests ──

const tol = 1e-12;

fn expectVec(a: Vec3, b: Vec3, eps: f64) !void {
    for (0..3) |i| try std.testing.expectApproxEqAbs(a[i], b[i], eps);
}

test "quaternion acts as its matrix" {
    const q = qstd(.{ 0.3, -0.5, 0.7, 0.2 });
    const v: Vec3 = .{ 0.2, -1.3, 0.8 };
    try expectVec(qapply(q, v), matVec(toMat(q), v), tol);
    const q2 = fromMat(toMat(q));
    for (0..4) |i| try std.testing.expectApproxEqAbs(q[i], q2[i], tol);
    try std.testing.expectApproxEqAbs(@as(f64, 1), det(toMat(q)), tol);
}
