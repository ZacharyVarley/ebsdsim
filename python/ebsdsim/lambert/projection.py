"""Lambert layer: square ↔ hemisphere projection (unit sphere).

Used by k-grid construction, CPU rasterize, and master-pattern load/expand."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray


def square_to_hemisphere(x: float, y: float, southern: bool = False) -> tuple[float, float, float]:
    scale = np.sqrt(np.pi / 2)
    x_abs = abs(x) * scale
    y_abs = abs(y) * scale
    swap = x_abs >= y_abs
    x_new = x_abs if swap else y_abs
    y_new = y_abs if swap else x_abs
    if x_new == 0:
        return 0.0, 0.0, -1.0 if southern else 1.0
    r = (2 * x_new / np.pi) * np.sqrt(max(np.pi - x_new * x_new, 0.0))
    x_hs = r * np.cos(np.pi * y_new / (4 * x_new))
    y_hs = r * np.sin(np.pi * y_new / (4 * x_new))
    z = -(1 - (2 * x_new * x_new / np.pi)) if southern else (1 - (2 * x_new * x_new / np.pi))
    hx = (x_hs if swap else y_hs) * np.sign(x or 1)
    hy = (y_hs if swap else x_hs) * np.sign(y or 1)
    norm = float(np.sqrt(hx * hx + hy * hy + z * z)) or 1.0
    return hx / norm, hy / norm, z / norm


def square_to_hemisphere_array(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    southern: bool = False,
) -> NDArray[np.float64]:
    """Map equal-area square coords in ``[-1, 1]`` to unit hemisphere vectors."""
    scale = np.sqrt(np.pi / 2)
    x_abs = np.abs(x) * scale
    y_abs = np.abs(y) * scale
    swap = x_abs >= y_abs
    x_new = np.where(swap, x_abs, y_abs)
    y_new = np.where(swap, y_abs, x_abs)

    r = np.zeros_like(x_new)
    nonzero = x_new != 0
    r[nonzero] = (
        (2 * x_new[nonzero] / np.pi)
        * np.sqrt(np.maximum(np.pi - x_new[nonzero] * x_new[nonzero], 0.0))
    )
    angle = np.zeros_like(x_new)
    angle[nonzero] = np.pi * y_new[nonzero] / (4 * x_new[nonzero])
    x_hs = r * np.cos(angle)
    y_hs = r * np.sin(angle)
    z = 1 - (2 * x_new * x_new / np.pi)
    if southern:
        z = -z
    hx = np.where(swap, x_hs, y_hs) * np.where(x == 0, 1.0, np.sign(x))
    hy = np.where(swap, y_hs, x_hs) * np.where(y == 0, 1.0, np.sign(y))
    norm = np.sqrt(hx * hx + hy * hy + z * z)
    norm = np.where(norm == 0, 1.0, norm)
    return np.stack((hx / norm, hy / norm, z / norm), axis=1)


def hemisphere_to_square(kx: float, ky: float, kz: float) -> tuple[float, float]:
    xn = np.sqrt(max(np.pi * (1 - kz) / 2, 0.0))
    ax = abs(kx)
    ay = abs(ky)
    swap = ax >= ay
    safe_ax = max(ax, 1e-15)
    safe_ay = max(ay, 1e-15)
    b_swap = (4 * xn / np.pi) * np.arctan2(ay, safe_ax)
    a_nswap = (4 * xn / np.pi) * np.arctan2(ax, safe_ay)
    u_abs = xn if swap else a_nswap
    v_abs = b_swap if swap else xn
    scale = np.sqrt(np.pi / 2)
    u = (u_abs / scale) * np.sign(kx or 1)
    v = (v_abs / scale) * np.sign(ky or 1)
    if kz >= 1 - 1e-12:
        u = 0.0
        v = 0.0
    return u, v


def hemisphere_to_square_array(k: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Inverse of :func:`square_to_hemisphere_array` (uses ``|kz|``)."""
    kx = k[:, 0]
    ky = k[:, 1]
    kz = np.abs(k[:, 2])
    xn = np.sqrt(np.maximum(np.pi * (1 - kz) / 2, 0.0))
    ax = np.abs(kx)
    ay = np.abs(ky)
    swap = ax >= ay
    safe_ax = np.maximum(ax, 1e-15)
    safe_ay = np.maximum(ay, 1e-15)
    b_swap = (4 * xn / np.pi) * np.arctan2(ay, safe_ax)
    a_nswap = (4 * xn / np.pi) * np.arctan2(ax, safe_ay)
    u_abs = np.where(swap, xn, a_nswap)
    v_abs = np.where(swap, b_swap, xn)
    scale = np.sqrt(np.pi / 2)
    u = (u_abs / scale) * np.where(kx == 0, 1.0, np.sign(kx))
    v = (v_abs / scale) * np.where(ky == 0, 1.0, np.sign(ky))
    at_pole = kz >= 1 - 1e-12
    u = np.where(at_pole, 0.0, u)
    v = np.where(at_pole, 0.0, v)
    return u, v


def sample_sheet(
    sheet: NDArray[np.float32],
    side: int,
    sx: NDArray[np.float32],
    sy: NDArray[np.float32],
    mode: Literal["nearest", "bilinear"],
) -> NDArray[np.float32]:
    fj = ((sx.astype(np.float32) + 1.0) * 0.5) * (side - 1)
    fi = ((sy.astype(np.float32) + 1.0) * 0.5) * (side - 1)
    fj = np.clip(fj, 0.0, side - 1)
    fi = np.clip(fi, 0.0, side - 1)
    if mode == "nearest":
        ii = np.rint(fi).astype(np.intp)
        jj = np.rint(fj).astype(np.intp)
        return sheet[ii * side + jj]
    i0 = np.floor(fi).astype(np.intp)
    j0 = np.floor(fj).astype(np.intp)
    i1 = np.minimum(side - 1, i0 + 1)
    j1 = np.minimum(side - 1, j0 + 1)
    ti = fi - i0.astype(np.float32)
    tj = fj - j0.astype(np.float32)
    v00 = sheet[i0 * side + j0]
    v01 = sheet[i0 * side + j1]
    v10 = sheet[i1 * side + j0]
    v11 = sheet[i1 * side + j1]
    out = (v00 * (1 - ti) + v10 * ti) * (1 - tj) + (v01 * (1 - ti) + v11 * ti) * tj
    return out.astype(np.float32)


def unfolding(
    kij: NDArray[np.integer],
    hw: int,
    ops: NDArray[np.float64],
    normals: NDArray[np.float64],
    both: bool,
) -> tuple[NDArray[np.int32], NDArray[np.float32], NDArray[np.int32]]:
    """How a fundamental sector covers the sheets: up to four of its directions and their weights,
    both ``(n, 4)``, for each distinct value there is, and which of these a pixel has (north, then
    south when ``both``).

    A pixel takes the value of an equivalent direction that was computed, or else of the one
    deepest inside the sector, between the directions around it. The engine does the same on the
    GPU (``shaders/sheets.wgsl``); this is for files opened without one.
    """
    side = 2 * hw + 1
    plane = side * side
    # which direction is at a pixel (of both sheets), or -1
    kij = np.asarray(kij)
    place = np.full(2 * plane, -1, np.int32)
    south = kij[:, 2] <= 0
    place[south * plane + (kij[:, 1].astype(np.intp) + hw) * side + kij[:, 0] + hw] = np.arange(len(kij), dtype=np.int32)
    any_south = bool(south.any())
    ops = np.asarray(ops, np.float64).reshape(-1, 3, 3)
    normals = np.asarray(normals, np.float64).reshape(-1, 3)
    tie = 1e-5  # differences that are rounding

    # operators that take the grid onto itself: pixels they connect are equal, and only the first is worked out
    n = 2 * plane if both else plane
    all_of = np.arange(n)
    low = all_of >= plane
    row, col = np.divmod(all_of - low * plane, side)
    first = all_of
    for m in ops:
        g = np.rint(m).astype(int)
        if np.abs(m - g).max() > 1e-6 or abs(g[2, 2]) != 1:
            continue
        x, y = g[:2, :2] @ np.stack((col - hw, row - hw))
        to = (low != (g[2, 2] < 0)) * plane + (y + hw) * side + x + hw
        first = np.where(to < n, np.minimum(first, to), first)
    todo = np.flatnonzero(first == all_of)

    def at(d):  # where on the sheets, in pixels
        u, v = hemisphere_to_square_array(d)
        f = np.clip((np.stack((u, v), 1) + 1) * 0.5 * (side - 1), 0, side - 1)
        # (the equator, on both sheets, is read from the northern one: rounding must not decide)
        return f, ((d[:, 2] < -tie) & any_south) * plane

    def computed(d):  # (all but) on a pixel of the sector
        f, sheet = at(d)
        m = np.rint(f).astype(np.intp)
        return (np.hypot(*(f - m).T) < 0.01) & (place[sheet + m[:, 1] * side + m[:, 0]] >= 0)

    x, y = (2 * v[todo] / (side - 1) - 1 for v in (col, row))
    dirs = np.where(low[todo, None], square_to_hemisphere_array(x, y, True), square_to_hemisphere_array(x, y))
    rep = dirs @ ops[0].T
    if len(normals):
        # directions on the sector's walls are equally deep, but for rounding: then always the same one
        best = np.full(len(todo), -np.inf)
        for m in ops:
            q = dirs @ m.T
            deep = (q @ normals.T).min(1)
            # what was computed itself comes first (that goes a little beyond the walls), then the inside
            near = np.flatnonzero(deep > -4 / hw)
            deep[near] += np.where(computed(q[near]), 8, np.where(deep[near] >= -1 / hw - tie, 4, 0))
            better = (deep > best + tie) | ((deep >= best - tie) & ((q - rep) @ (0.31, 0.52, 0.79) > tie))
            rep[better] = q[better]
            best[better] = deep[better]

    f, sheet = at(rep)
    c = np.floor(f).astype(np.intp)
    c1 = np.minimum(c + 1, side - 1)
    w = f - c
    idx = np.stack([place[sheet + r[:, 1] * side + k[:, 0]] for r in (c, c1) for k in (c, c1)], 1)
    wt = np.stack([r * k for r in (1 - w[:, 1], w[:, 1]) for k in (1 - w[:, 0], w[:, 0])], 1)
    # only the sector's own pixels count, so that its edge does not blend with empty ones
    wt[idx < 0] = 0
    total = wt.sum(1)
    lost = np.flatnonzero(total <= 1e-3)
    total[lost] = 1
    wt /= total[:, None]
    for t in lost:  # (the nearest one there is)
        mc, mr = np.rint(f[t]).astype(int)
        for r in range(8):
            rows = np.arange(max(mr - r, 0), min(mr + r, side - 1) + 1)
            cols = np.arange(max(mc - r, 0), min(mc + r, side - 1) + 1)
            near = place[sheet[t] + rows[:, None] * side + cols].ravel()
            if (near >= 0).any():
                idx[t, 0], wt[t, 0] = near[near >= 0][0], 1
                break
    idx[wt == 0] = 0
    which = np.empty(n, np.int32)
    which[todo] = np.arange(len(todo))
    return idx, wt.astype(np.float32), which[first]
