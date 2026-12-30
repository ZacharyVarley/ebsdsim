"""Make data/crystals.npz, the crystal library, from a Match! reference database of the
Crystallography Open Database's inorganics (a zip archive of its files).

    python scripts/make_library.py COD-Inorganics_20261102.zip

The result holds plain numpy arrays and nothing else: numpy.load(..., allow_pickle=False) reads
it. docs/library.rst lists the columns. Diffraction lines and literature references are left out;
https://www.crystallography.net/cod/<cod_id>.html has them.
"""
import argparse
import ast
import hashlib
import re
import struct
import sys
import time
import zipfile
from fractions import Fraction
from pathlib import Path

import numpy as np

from same_crystal import named, reduced, same_crystal, sources, typical

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "crystals.npz"
#: an atom of an entry: B in 1/1000 Å², positions in 1/1000 of the cell, occupancy in 1e-4
ATOM = np.dtype([("z", "u1"), ("charge", "<i2"), ("xyz", "<f4", 3), ("b", "<u2"), ("u", "<i2", 6), ("occ", "<u2")])
#: the masses of the elements 1 to 98, u
MASS = [1.008, 4.0026, 6.94, 9.0122, 10.81, 12.011, 14.007, 15.999, 18.998, 20.180, 22.990, 24.305, 26.982, 28.085, 30.974, 32.06, 35.45, 39.95, 39.098, 40.078, 44.956, 47.867, 50.942, 51.996, 54.938, 55.845, 58.933, 58.693, 63.546, 65.38, 69.723, 72.630, 74.922, 78.971, 79.904, 83.798, 85.468, 87.62, 88.906, 91.224, 92.906, 95.95, 97, 101.07, 102.91, 106.42, 107.87, 112.41, 114.82, 118.71, 121.76, 127.60, 126.90, 131.29, 132.91, 137.33, 138.91, 140.12, 140.91, 144.24, 145, 150.36, 151.96, 157.25, 158.93, 162.50, 164.93, 167.26, 168.93, 173.05, 174.97, 178.49, 180.95, 183.84, 186.21, 190.23, 192.22, 195.08, 196.97, 200.59, 204.38, 207.2, 208.98, 209, 210, 222, 223, 226, 227, 232.04, 231.04, 238.03, 237, 244, 243, 247, 247, 251]

#: entries whose operations are not those of their space group in a cell of its lattice: ebsdsim refuses them
CONTRADICTORY = {
    1001841, 1006047, 1006048, 1006177, 1006187, 1010025, 1010312, 1010449, 1011012, 1011025, 2003832,
    2108841, 2310803, 3000225, 9000018, 9000043, 9000279, 9005117, 9005268, 9011409, 9012328, 9013459,
}


class Entry:
    """Reads one entry of user_database.mtu from its first byte."""

    def __init__(self, data, at):
        self.data, self.at = data, at

    def num(self, fmt):
        v = struct.unpack_from("<" + fmt, self.data, self.at)
        self.at += struct.calcsize("<" + fmt)
        return v if len(v) > 1 else v[0]

    def text(self):
        n = self.num("H")
        s = self.data[self.at:self.at + n]
        self.at += n
        return s.decode("cp1252", "replace").strip()

    def array(self, dtype, n):
        a = np.frombuffer(self.data, dtype, n, self.at)
        self.at += a.nbytes
        return a


def values(data):
    """A property's file: {entry number: value}. A count, then each value with the entries that have it."""
    n, = struct.unpack_from("<I", data)
    at, out = 4, {}
    for _ in range(n):
        v, k = struct.unpack_from("<dI", data, at)
        for i in np.frombuffer(data, "<u4", k, at + 12):
            out[int(i)] = v
        at += 12 + 4 * k
    return out


def matrices_of(ops):
    """The operations as 3 x 4 matrices. Stored are, in 1/1000, the rotation's columns, then the shift."""
    m = np.empty((len(ops), 3, 4))
    m[:, :, :3] = np.rint(ops[:, :9].reshape(-1, 3, 3).transpose(0, 2, 1) / 1000)
    m[:, :, 3] = np.rint(ops[:, 9:] * 24 / 1000) / 24
    return m


def operation(m):
    """A symmetry operation as text, x,-y,z+1/2, from its 3 x 4 matrix."""
    rows = []
    for r in m:
        s = "".join(("+" if c > 0 else "-") + x for c, x in zip(r[:3].astype(int), "xyz") if c)
        shift = Fraction(float(r[3])).limit_denominator(24) % 1
        rows.append(s.lstrip("+") + (f"+{shift}" if shift else ""))
    return ",".join(rows)


def settled(ops, xyz):
    """The sites, those within 0.002 of a symmetry element put exactly there (the source rounds 1/3 to 0.333),
    and how many positions each has in the cell: the operations over those that leave it in place."""
    for _ in range(2):
        d = np.einsum("oij,aj->aoi", ops[:, :, :3], xyz) + ops[None, :, :, 3] - xyz[:, None]
        d -= np.rint(d)
        stay = (np.abs(d) < 2e-3).all(2)
        n = np.maximum(stay.sum(1), 1)
        xyz = xyz + (d * stay[:, :, None]).sum(1) / n[:, None]
    return xyz, np.rint(len(ops) / n).astype(int)


GREEK = dict(a="alpha", b="beta", c="chi", d="delta", e="epsilon", f="phi", g="gamma", h="eta", k="kappa", l="lambda", m="mu", n="nu", p="pi", q="theta", r="rho", s="sigma", t="tau", w="omega", x="xi", z="zeta")


def plain(name):
    """A name without the markup of a CIF: <i>, ~2~ and ^2^, \\a for alpha, \\'e for an accent."""
    name = re.sub(r"</?[a-zA-Z]+/?>|[~^]", "", name)
    name = re.sub(r"\\(['`^\"~,;.=<>/])(?=[A-Za-z])", "", name)
    name = re.sub(r"\\([a-zA-Z])", lambda m: GREEK.get(m[1].lower(), m[1]), name)
    return re.sub(r"\s+", " ", name.replace("\\", "")).strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("zip", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=OUT)
    args = ap.parse_args()
    t0 = time.perf_counter()
    z = zipfile.ZipFile(args.zip)
    names = {Path(n).name: n for n in z.namelist()}
    index, data = z.read(names["seq_fpoint.mti"]), z.read(names["user_database.mtu"])
    temperature, pressure, density = (values(z.read(names[f + ".mti"])) for f in ("temperature", "pressure", "dcalc"))
    count, = struct.unpack_from("<I", index)
    offset = np.frombuffer(index, "<u4", 2 * count, 4)[::2]

    settings, matrices, rows, atoms, skipped = {}, [], [], [], []
    for i in range(count):
        e = Entry(data, int(offset[i]))
        e.num("I")
        cod = int(e.text())
        e.text()
        formula, name, mineral = e.text(), plain(e.text()), plain(e.text())
        e.num("B"), e.num("f")
        e.text(), e.num("I")
        symbol = e.text().removesuffix(" S")  # (S: the standard setting)
        group = e.num("8B")[0]
        ops = e.array("<f4", 12 * e.num("H")).reshape(-1, 12)
        cell = e.num("6f")
        e.num("B")
        a = e.array(ATOM, e.num("H"))
        if cod in CONTRADICTORY or not len(a) or not a["z"].all() or not (a["occ"] > 0).all():
            skipped.append(cod)
            continue
        key = (symbol, ops.tobytes())
        if key not in settings:
            settings[key] = len(settings)
            m = matrices_of(ops.astype(float))
            matrices.append((m, ";".join(operation(o) for o in m)))
        rows.append((cod, formula, name, mineral, group, settings[key], cell, temperature.get(i, np.nan), pressure.get(i, np.nan), density.get(i, np.nan), len(a)))
        atoms.append(a)

    cod, formula, name, mineral, group, setting, cell, temp, press, dens, n_atoms = zip(*rows)
    start = np.concatenate([[0], np.cumsum(n_atoms)]).astype("u4")
    a = np.concatenate(atoms)
    b = (a["b"] / 1000).astype("f4")
    # One round value on every atom, of B or of U = B / 8 pi^2, was assumed and not measured. (The database
    # itself writes B = 1 for "not given"; U = 0.025 is what some refinement programs start from.)
    first = b[start[:-1]]
    u = first / (8 * np.pi**2)
    assumed = (np.abs(first - np.rint(first * 10) / 10) < 0.0045) | (np.abs(u - np.rint(u / 0.0025) * 0.0025) < 1e-5)
    # (U = 0.025 and 0.05 also with B given to two decimals)
    assumed |= np.minimum(np.abs(first - 1.974), np.abs(first - 3.948)) < 0.0055
    measured = ~assumed | (np.maximum.reduceat(b, start[:-1]) - np.minimum.reduceat(b, start[:-1]) > 1e-4)
    b[np.repeat(~measured, n_atoms)] = 0
    # thirds and sixths to more digits than the database keeps
    xyz = a["xyz"].astype(float) / 1000
    for k in (1 / 3, 2 / 3, 1 / 6, 5 / 6):
        xyz[np.abs(xyz - k) < 6e-5] = k
    occupancy = np.minimum(a["occ"] / 1e4, 1)
    many = np.empty(len(a), int)
    for s, i, j in zip(setting, start[:-1], start[1:]):
        xyz[i:j], many[i:j] = settled(matrices[s][0], xyz[i:j])

    # the density from the cell and its atoms: where it is far from the database's, which comes from the
    # formula, the list of atoms is incomplete or contradicts itself
    c = np.array(cell, float)
    ca, cb, cg = np.cos(np.deg2rad(c[:, 3:])).T
    volume = c[:, :3].prod(1) * np.sqrt(np.maximum(1 - ca**2 - cb**2 - cg**2 + 2 * ca * cb * cg, 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        own = np.add.reduceat(np.array(MASS)[a["z"] - 1] * occupancy * many, start[:-1]) / volume * 1.66053907
    dens = np.array(dens, float)
    known = np.isfinite(dens) & (dens > 0)
    off = np.abs(own[known] / dens[known] - 1)
    print(f"density against the database's own: {known.sum()} entries, median difference {np.median(off):.4f}, more than 2% off: {(off > .02).sum()}")
    dens = np.where(known, dens, own)

    def text(x):
        return np.array([s.encode("utf-8") for s in x])

    temp, press = np.array(temp, "f4"), np.array(press, "f4")
    # The entries of one crystal. The most useful ones are complete, at ambient pressure, with measured B (at
    # room temperature, at one not given, at another one).
    room = (temp >= 285) & (temp <= 305)
    thermal = np.select([~measured, room, np.isnan(temp)], [3, 0, 1], 2)
    faulty = 2 * ~(np.abs(own / dens - 1) < 0.05) + (np.nan_to_num(press) > 1000)
    edges, small = reduced(c, np.array([k[0][0] for k in settings])[np.array(setting)])
    order = np.lexsort((cod, np.add.reduceat(many, start[:-1]), thermal, faulty))
    first = same_crystal(order, edges, small, group, formula, c, [m[0] for m in matrices], setting, start, xyz, a["z"] * occupancy)
    source = sources(cod)
    names = (ROOT / "python" / "ebsdsim" / "library.py").read_text("utf-8")
    presets = ast.literal_eval(re.search(r"_PRESETS = (\{.*?\})", names, re.S)[1])
    same = typical(first, faulty, thermal, small, formula, source, np.isin(cod, list(presets.values())))
    name, mineral = named(name, first, source), named(mineral, first, source)

    columns = dict(
        cod_id=np.array(cod, "u4"), same_as=np.array(cod, "u4")[same], formula=text(formula), name=text(name), mineral=text(mineral),
        space_group=np.array(group, "u1"), setting=np.array(setting, "u2"), cell=c.astype("f4"),
        density=dens.astype("f4"), density_from_atoms=own.astype("f4"), temperature_K=temp, pressure_kPa=press,
        b_measured=measured, atoms_in_cell=np.add.reduceat(many, start[:-1]).astype("u4"), atom_start=start,
        z=a["z"], xyz=xyz.astype("f4"), occupancy=occupancy.astype("f4"), b_iso=b,
        setting_symbol=text([k[0] for k in settings]), setting_operations=text([m[1] for m in matrices]),
        about=text([
            f"{len(cod)} entries of the Crystallography Open Database (inorganics), made by ebsdsim's scripts/make_library.py",
            f"from {args.zip.name}, sha256 {hashlib.sha256(args.zip.read_bytes()).hexdigest()}",
            "the data of the COD are in the public domain, CC0 1.0 (COD-NOTICE.txt): https://www.crystallography.net/cod/<cod_id>.html names an entry's authors",
            "cell: a, b, c in angstrom, alpha, beta, gamma in degrees. xyz: fractions of the cell. b_iso: square angstrom, 0 where not given. density: g/cm3",
            "same_as: the entries of one crystal, measured again or by others, share the COD number of the one that stands for it",
            "atoms of crystal i: atom_start[i] to atom_start[i + 1]. Its symmetry: setting_operations[setting[i]]",
        ]),
    )
    args.out.parent.mkdir(exist_ok=True)
    np.savez_compressed(args.out, **columns)
    print(f"{len(cod)} crystals, {len(a)} atoms, {len(settings)} settings, skipped {len(skipped)}: {skipped[:10]}")
    print(f"different crystals: {len(np.unique(same))}, the most entries of one {np.bincount(same).max()}")
    print(f"measured B: {measured.sum()}, of these at 285 to 305 K {(measured & room).sum()}, no temperature given {(measured & np.isnan(temp)).sum()}")
    print(f"{args.out}: {args.out.stat().st_size / 1e6:.2f} MB, {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    sys.exit(main())
