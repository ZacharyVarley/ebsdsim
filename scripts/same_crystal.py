"""Which entries of the crystal library are the same crystal, measured again (make_library.py).

Two entries are the same crystal when they have
  the same space group and elements, no element's share of the atoms 2% of all atoms apart,
  the same reduced primitive cell, each edge within 4%, and
  the same neighbors: their pair distances up to 5.2 Å, brought to the same volume and weighted with the
  atomic numbers, agree to 0.9 or better (1: identical).
4% covers thermal expansion up to the melting point, and pressures of tens of GPa. The entries are taken the
most useful first, and each joins the first crystal it agrees with, so that there are no chains.

One entry stands for the crystal: the most useful of those with a typical cell.
"""
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

EDGE, SHARE, ALIKE = 0.04, 0.02, 0.9
REACH = 5.2  # Å
#: a primitive cell of each lattice, in rows
PRIMITIVE = dict(
    I=[[1, 0, 0], [0, 1, 0], [.5, .5, .5]], F=[[0, .5, .5], [.5, 0, .5], [.5, .5, 0]], A=[[1, 0, 0], [0, .5, .5], [0, 0, 1]],
    B=[[1, 0, 0], [0, 1, 0], [.5, 0, .5]], C=[[.5, .5, 0], [0, 1, 0], [0, 0, 1]], R=[[2 / 3, 1 / 3, 1 / 3], [-1 / 3, 1 / 3, 1 / 3], [0, 0, 1]],
)


def axes(cells):
    """The cells' edges as the rows of 3 x 3 matrices, Å."""
    (a, b, c), (ca, cb, cg) = cells[:, :3].T, np.cos(np.deg2rad(cells[:, 3:])).T
    sg = np.sqrt(1 - cg**2)
    y = (ca - cb * cg) / sg
    m = np.zeros((len(cells), 3, 3))
    m[:, 0, 0], m[:, 1, 0], m[:, 1, 1] = a, b * cg, b * sg
    m[:, 2] = np.stack([c * cb, c * y, c * np.sqrt(np.maximum(1 - cb**2 - y**2, 1e-9))], 1)
    return m


def reduced(cells, letters):
    """The edges of the reduced primitive cells, the shortest first, and their volumes."""
    v = axes(cells)
    for k, p in PRIMITIVE.items():
        w = (letters == k) & ((k != "R") | (np.abs(cells[:, 5] - 120) < 0.5))
        v[w] = np.array(p) @ v[w]

    def by_length(v):
        return np.take_along_axis(v, np.argsort((v**2).sum(2), 1)[:, :, None], 1)

    for _ in range(12):
        v = by_length(v)
        v[:, 1] -= np.round((v[:, 1] * v[:, 0]).sum(1) / (v[:, 0] ** 2).sum(1))[:, None] * v[:, 0]
        ways = np.stack([v[:, 2] + i * v[:, 0] + j * v[:, 1] for i in (0, -1, 1, -2, 2) for j in (0, -1, 1, -2, 2)])
        v[:, 2] = np.take_along_axis(ways, np.round((ways**2).sum(2), 6).argmin(0)[None, :, None], 0)[0]
    v = by_length(v)
    return np.sqrt((v**2).sum(2)), np.abs(np.linalg.det(v))


def shares(formula):
    """{element: its share of the atoms}, without those below 2%. (Deuterium is hydrogen.)"""
    n = defaultdict(float)
    for e, k in re.findall(r"([A-Z][a-z]?)([\d.]*)", formula):
        n["H" if e == "D" else e] += float(k) if k.strip(".") else 1
    total = sum(n.values()) or 1
    return {e: k / total for e, k in n.items() if k / total > SHARE}


def neighbors(ops, cell, xyz, weight, scale):
    """The pair distances times `scale` as a curve of length 1, or None where there are too many atoms."""
    m = axes(cell[None])[0]
    reach = REACH / scale
    n = np.ceil(reach * np.linalg.norm(np.linalg.inv(m), axis=0)).astype(int)
    if len(xyz) ** 2 * len(ops) * np.prod(2 * n + 1) > 1.2e7:
        return None
    d = (np.einsum("oij,nj->oni", ops[:, :, :3], xyz) + ops[:, None, :, 3])[:, :, None] - xyz
    d -= np.round(d)
    # a site on a symmetry element is hit more than once: each hit counts for less
    hits = ((np.einsum("okki->oki", d) @ m) ** 2).sum(2) < 0.09
    w = weight / hits.sum(0)
    shifts = np.stack(np.meshgrid(*[np.arange(-q, q + 1) for q in n], indexing="ij"), -1).reshape(-1, 3)
    r = np.sqrt((((d[None] + shifts[:, None, None, None]) @ m) ** 2).sum(-1)) * scale
    near = (r > 0.7) & (r < REACH)
    at = np.broadcast_to(w[:, None] * w, r.shape)[near] / r[near] ** 2
    h = np.bincount(((r[near] - 0.7) / 0.05).astype(int), at, minlength=90)[:90]
    h = np.convolve(h, np.exp(-0.5 * (np.arange(-9, 10) / 3) ** 2), "same")
    return h / max(np.linalg.norm(h), 1e-30)


def _same(job):
    """The entries of one space group and set of elements: for each the one it is the same as."""
    entries, edges, volume, share, atoms = job
    first, curve, out = [], {}, []
    for i, e in enumerate(entries):
        for j in first:
            if np.abs(edges[i] / edges[j] - 1).max() > EDGE or np.abs(share[i] - share[j]).max() > SHARE:
                continue
            if j not in curve:
                curve[j] = neighbors(*atoms[j], 1.0)
            mine = neighbors(*atoms[i], (volume[j] / volume[i]) ** (1 / 3))
            if curve[j] is None or mine is None or curve[j] @ mine >= ALIKE:
                out.append((e, entries[j]))
                break
        else:
            first.append(i)
            out.append((e, e))
    return out


def same_crystal(order, edges, volume, group, formula, cells, operations, setting, start, xyz, weight):
    """For each entry the index of the first one of its crystal. `order`: all entries, the most useful first.
    `edges`, `volume`: of the reduced cells."""
    together = defaultdict(list)
    share = [shares(f) for f in formula]
    for i in order:
        together[int(group[i]), tuple(sorted(share[i]))].append(int(i))
    out = np.arange(len(order))
    jobs = []
    for (_, elements), e in together.items():
        if len(e) > 1:
            atoms = [(operations[setting[i]], cells[i], xyz[start[i]:start[i + 1]], weight[start[i]:start[i + 1]]) for i in e]
            jobs.append((e, edges[e], volume[e], np.array([[share[i][x] for x in elements] for i in e]), atoms))
    # (the longest first, one at a time)
    jobs.sort(key=lambda j: -len(j[0]))
    with ProcessPoolExecutor() as pool:
        for pairs in pool.map(_same, jobs, chunksize=4):
            for i, j in pairs:
                out[i] = j
    return out


def sources(cod):
    """A number for each entry's source, roughly: those of one paper follow each other closely in the COD."""
    order = np.argsort(cod)
    out = np.empty(len(cod), int)
    out[order] = np.cumsum(np.concatenate([[0], np.diff(np.asarray(cod, int)[order]) > 20]))
    return out


def typical(first, faulty, thermal, volume, formula, source, chosen):
    """For each entry the one that stands for its crystal, given `first` from same_crystal: one of `chosen` if there
    is any. Else, in this order: not `faulty`, a volume within 1.5% of the usual one, measured B, the usual formula,
    the least of `thermal`, the closest to the usual volume. What is usual is the median over the sources, or what
    most of them say, so that a long series in temperature or pressure counts once."""
    out = first.copy()
    for members in crystals(first):
        by = defaultdict(list)
        for i in members:
            by[source[i]].append(volume[i])
        usual = np.median([np.median(v) for v in by.values()])
        off = np.abs(volume[members] / usual - 1)
        votes = Counter(f for f, _ in {(formula[i], source[i]) for i in members})
        rare = [-votes[formula[i]] for i in members]
        t = thermal[members]
        out[members] = members[np.lexsort((members, off, t, rare, t == 3, off > 0.015, faulty[members], ~chosen[members]))[0]]
    return out


def named(names, first, source):
    """The names, those missing taken from the crystal's other entries: the one most sources give."""
    out = list(names)
    for members in crystals(first):
        votes = Counter({names[i].casefold(): 0 for i in members if names[i]})
        votes.update(n for n, _ in {(names[i].casefold(), source[i]) for i in members if names[i]})
        if votes:
            best = max(votes.values())
            name = next(names[i] for i in members if names[i] and votes[names[i].casefold()] == best)
            for i in members:
                out[i] = out[i] or name
    return out


def crystals(first):
    """The entries of each crystal that has more than one."""
    order = np.argsort(first, kind="stable")
    return [m for m in np.split(order, np.flatnonzero(np.diff(first[order])) + 1) if len(m) > 1]
