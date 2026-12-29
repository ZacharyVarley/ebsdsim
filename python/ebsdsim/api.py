"""Public API for EBSD master-pattern simulation.

A crystal goes in (a CIF, an entry of the crystal library, or a :class:`Material` in Å); the GPU engine
(:mod:`ebsdsim.engine`) simulates its master pattern; a :class:`MasterPattern` comes out, with
the fundamental sector's raw intensities (per energy bin and per site) and their Lambert
expansion, and saves to the ``.npz`` format :func:`ebsdsim.load_master_pattern` reads.
"""

from __future__ import annotations

import math
import sys
import threading
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
from numpy.typing import NDArray

from ebsdsim.lambert.display import NormalizeMode

__all__ = [
    "Atom",
    "Cell",
    "Material",
    "MasterPattern",
    "master_pattern",
    "master_pattern_from_cif",
]

_HERE = Path(__file__).resolve().parent
_run_lock = threading.Lock()


# ── crystals ──


@dataclass(frozen=True)
class Atom:
    """Crystallographic site in fractional coordinates (direct lattice).

    Parameters
    ----------
    element : str
        Chemical symbol (e.g. ``"Ni"``, ``"Ga"``; an ion's charge, ``"Ga3+"``, is ignored).
    x, y, z : float
        Fractional coordinates in the direct unit cell.
    occupancy : float, optional
        Site occupancy in ``(0, 1]``. Default ``1.0``.
    b_iso : float or None, optional
        Isotropic Debye–Waller factor in Å². When ``None``, the default ``0.5`` Å² is used.
    """

    element: str
    x: float
    y: float
    z: float
    occupancy: float = 1.0
    b_iso: float | None = None


@dataclass(frozen=True)
class Cell:
    """Unit-cell lattice parameters (Å and degrees).

    Parameters
    ----------
    a, b, c : float
        Lattice lengths in ångströms.
    alpha, beta, gamma : float, optional
        Interaxial angles in degrees. Default ``90.0`` each.
    space_group : int or str, optional
        International Tables space-group number or Hermann–Mauguin symbol (``"Fm-3m"``,
        ``"P 63/m m c"``). Default ``1`` (``P1``).
    """

    a: float
    b: float
    c: float
    alpha: float = 90.0
    beta: float = 90.0
    gamma: float = 90.0
    space_group: int | str = 1


@dataclass
class Material:
    """Crystal specification for master-pattern simulation, in the space group's standard
    setting (for the groups with two origins, origin choice 2).

    Parameters
    ----------
    cell : Cell
        Unit-cell geometry and space group.
    atoms : list of Atom
        The asymmetric unit's sites in fractional coordinates (the space group generates the
        rest).
    name : str, optional
        Label stored in the output metadata as its ``source``. Default ``""`` (``"material"``).
    """

    cell: Cell
    atoms: list[Atom]
    name: str = ""

    def to_cif(self) -> str:
        """The material as a CIF, as the engine reads it."""
        c = self.cell
        lines = [f"data_{_cif_token(self.name or 'material')}"]
        sg = c.space_group
        if isinstance(sg, str) and sg.strip().isdigit():
            sg = int(sg.strip())
        if isinstance(sg, int):
            lines.append(f"_space_group_IT_number {sg}")
        else:
            lines.append(f"_symmetry_space_group_name_H-M '{sg.strip()}'")
        for k, v in (("length_a", c.a), ("length_b", c.b), ("length_c", c.c)):
            lines.append(f"_cell_{k} {float(v):.10g}")
        for k, v in (("angle_alpha", c.alpha), ("angle_beta", c.beta), ("angle_gamma", c.gamma)):
            lines.append(f"_cell_{k} {float(v):.10g}")
        lines += [
            "loop_",
            "_atom_site_label",
            "_atom_site_type_symbol",
            "_atom_site_fract_x",
            "_atom_site_fract_y",
            "_atom_site_fract_z",
            "_atom_site_occupancy",
            "_atom_site_B_iso_or_equiv",
        ]
        for i, a in enumerate(self.atoms):
            b = "?" if a.b_iso is None else f"{float(a.b_iso):.10g}"
            el = _cif_token(a.element)
            lines.append(
                f"{el}{i + 1} {el} {float(a.x):.10g} {float(a.y):.10g} {float(a.z):.10g} "
                f"{float(a.occupancy):.10g} {b}"
            )
        return "\n".join(lines) + "\n"


def _cif_token(s: str) -> str:
    t = "".join(ch for ch in str(s) if not ch.isspace())
    return t or "x"


def _resolve(crystal: str | Path | int) -> tuple[Path | int, str | None]:
    """A file, or an entry of the crystal library by its COD number or its name in
    :func:`ebsdsim.presets` (``"Ni"``, ``"GaN.cif"``, ``"Fe_gamma"``), and what to call it
    (None: the engine names an entry)."""
    from ebsdsim.library import presets

    if not isinstance(crystal, int):
        p = Path(crystal)
        if p.is_file():
            return p, str(p)
        name = (p.stem if p.suffix.lower() == ".cif" else str(crystal)).replace("_", "-")
        crystal = int(name) if name.isdecimal() else presets().get(name, -1)
        if crystal < 0:
            raise FileNotFoundError(
                f"CIF not found: {p} (names in the crystal library: {', '.join(presets())}; "
                "ebsdsim.search finds the others)"
            )
    return crystal, None


# ── results ──


@dataclass
class MasterPattern:
    """A simulated master pattern: the fundamental sector's raw intensities and their Lambert
    expansion.

    :attr:`pattern` is the north-hemisphere Lambert raster ``(side, side)`` with
    ``side = 1 + 2 * halfw``, equal to ``data[energy_int, site_int, 0]``. It holds raw
    dynamical intensities; use :meth:`lambert_data` for display scaling.

    :attr:`data` is the dense Lambert tensor ``(E, S, H, side, side)`` of raw intensities (see
    :attr:`axes` for the index maps: ``E`` is ``1 + n_bins`` long when more than one energy
    bin was solved, index 0 the energy-integrated pattern; ``S`` is ``1 + n_sites`` long when
    the sites were kept apart (``per_site=True``), index 0 the sites combined by their shares, else 1; ``H`` is 2
    when the point group lacks inversion, else 1). :attr:`integrated` and :attr:`bin_patterns`
    hold fundamental-sector values (flattened ``(n_k * n_sites,)``); :attr:`kij` and
    :attr:`khat` give the fundamental sector's Lambert pixel indices and unit directions.
    """

    pattern: NDArray[np.float32]
    integrated: NDArray[np.float32]
    n_k: int
    n_sites: int
    metadata: dict[str, Any] = field(default_factory=dict)
    bin_patterns: list[NDArray[np.float32]] = field(default_factory=list)
    bin_voltages_kv: list[float] = field(default_factory=list)
    bin_weights: list[float] = field(default_factory=list)
    kij: NDArray[np.int32] | None = None
    khat: NDArray[np.float32] | None = None
    pg_num: int | None = None
    pg_symbol: str | None = None
    data: NDArray[np.float32] = field(default_factory=lambda: np.zeros((0,), np.float32))
    axes: dict[str, Any] = field(default_factory=dict)
    pg_operators: NDArray[np.float64] | None = None
    fs_normals: NDArray[np.float64] | None = None
    site_weights: NDArray[np.float32] | None = None

    def __post_init__(self) -> None:
        n_pat, n_v, n_w = len(self.bin_patterns), len(self.bin_voltages_kv), len(self.bin_weights)
        if n_v != n_w:
            raise ValueError(
                f"bin_voltages_kv length ({n_v}) must match bin_weights length ({n_w})"
            )
        if n_pat and n_pat != n_v:
            raise ValueError(
                f"bin_patterns length ({n_pat}) must be 0 (integrated-only) or "
                f"match bin_voltages_kv / bin_weights ({n_v})"
            )

    @property
    def halfw(self) -> int:
        return int(self.metadata["halfw"])

    @property
    def side(self) -> int:
        return 2 * self.halfw + 1

    @property
    def n_bins(self) -> int:
        """Number of stored per-bin intensity slices."""
        return len(self.bin_patterns)

    @classmethod
    def from_npz(cls, npz: str | Path | bytes, unfold: Callable[..., Any] | None = None) -> MasterPattern:
        """A master pattern from its ``.npz`` file (or the file's bytes). ``unfold``: see
        :func:`ebsdsim.io.load.load_master_pattern`."""
        from ebsdsim.io.load import load_master_pattern

        lm = load_master_pattern(npz, unfold)
        meta = lm.meta
        n_bins = lm.n_bins
        return cls(
            pattern=lm.data[0, 0, 0],
            integrated=lm.integrated_fs.reshape(-1),
            n_k=lm.n_k,
            n_sites=lm.n_sites,
            metadata=meta,
            bin_patterns=[lm.bin_fs[b].reshape(-1) for b in range(n_bins)],
            bin_voltages_kv=[float(v) for v in lm.bin_voltages_kv],
            bin_weights=[float(w) for w in lm.bin_weights],
            kij=lm.kij,
            khat=lm.khat,
            pg_num=meta.get("pg_num"),
            pg_symbol=meta.get("pg_symbol"),
            data=lm.data,
            axes=lm.axes,
            pg_operators=lm.pg_operators,
            fs_normals=lm.fs_normals,
            site_weights=lm.site_weights,
        )

    def save(self, path: str | Path) -> Path:
        """Write this master pattern to a compressed ``.npz`` (see
        :func:`ebsdsim.save_master_pattern`)."""
        from ebsdsim.io.save import save_master_pattern

        return save_master_pattern(self, path)

    def lambert_data(
        self,
        *,
        normalize: NormalizeMode | None = None,
        robust_p_low: float = 0.01,
        robust_p_high: float = 0.99,
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        """Expand raw fundamental-sector intensities to Lambert ``(E, S, H, side, side)``.

        Parameters
        ----------
        normalize : {"minmax", "robust"} or None, optional
            Display scaling mode. ``None`` returns raw intensities unchanged.
        robust_p_low, robust_p_high : float, optional
            Percentile window used when ``normalize="robust"``.
        """
        if normalize is None:
            return self.data, self.axes
        if self.kij is None or self.pg_operators is None or self.fs_normals is None:
            raise ValueError("MasterPattern is missing its fundamental-sector grid data.")
        from ebsdsim.io.load import build_master_pattern_data

        if self.bin_patterns:
            bins = np.stack(
                [np.asarray(b, np.float32).reshape(self.n_k, self.n_sites) for b in self.bin_patterns]
            )
        else:
            bins = np.zeros((0, self.n_k, self.n_sites), np.float32)
        return build_master_pattern_data(
            integrated_fs=np.asarray(self.integrated, np.float32).reshape(self.n_k, self.n_sites),
            bin_fs=bins,
            kij=self.kij,
            pg_operators=self.pg_operators,
            fs_normals=self.fs_normals,
            hw=self.halfw,
            side=self.side,
            needs_southern_hemisphere=bool(self.metadata.get("needs_southern_hemisphere", False)),
            site_weights=self.site_weights,
            normalize=normalize,
            robust_p_low=robust_p_low,
            robust_p_high=robust_p_high,
        )


# ── simulation ──

_DEFAULTS: dict[str, Any] = {
    "voltage_kv": 20.0,
    "halfw": 500,
    "level": "standard",
    "solver": "auto",
    "dmin": 0.0,
    "depth": "elastic",
    "energy_binwidth_keV": 1.0,
    "sigma_deg": 70.0,
    "band_gap_ev": 0.0,
    "escape_nm": 0.0,
    "marginal_coverage": 1.0,
    "relative_image_stop": 0.01,
    "self_check": True,
    "per_site": False,
}
_CHOICES = {
    "level": ("fast", "standard", "accurate", "highest"),
    "solver": ("auto", "folded", "tiles"),
    "depth": ("elastic", "thermal_no_loss", "thermal"),
}
# what a depth other than the default means
_DEEPER = {
    "thermal_no_loss": "the way out is typically 1.5 times longer. The pattern differs from the usual one "
    "and takes about 1.5 times as long",
    "thermal": "the way out is typically 3.5 times longer, more than published work supports, because energy "
    "losses on it are ignored. The pattern takes much longer, and about one in ten is wrong",
}
# what ebsdsim 0.2 took and this engine has no use for: accepted and ignored, with one warning
_LEGACY_SOLVERS = ("galerkin", "smith", "lu_smith", "smith_iterative")
_LEGACY = frozenset(
    "omega_deg rank correct exact_slow_cpu cpu_threads chunk_size mc_backend n_trajectories "
    "mc_auto_stop mc_relative_tol mc_min_trajectories mc_max_trajectories bethe_c_strong "
    "bethe_c_weak bethe_c_cutoff dbdiff_sg_cutoff".split()
)
_PKG = str(Path(__file__).resolve().parent)


class LegacyOptionWarning(UserWarning):
    """A call gave options of ebsdsim 0.2 that no longer have an effect (the message names them)."""


def _warn(message: str, category: type[Warning] = LegacyOptionWarning) -> None:
    """Warn at the caller's line: the first frame outside the package."""
    f, level = sys._getframe(0), 1
    while f is not None and f.f_code.co_filename.startswith(_PKG):
        f, level = f.f_back, level + 1
    warnings.warn(message, category, stacklevel=level)


def _settings(given: dict[str, Any], what: str) -> dict[str, Any]:
    """The engine's settings for a call's keyword arguments, 0.2's options left out."""
    unknown = sorted(set(given) - set(_DEFAULTS) - _LEGACY)
    if unknown:
        raise TypeError(f"{what}() got unexpected keyword arguments: {', '.join(unknown)}")
    ignored = sorted(k for k in _LEGACY & set(given) if given[k] is not None)
    out = {**_DEFAULTS, **{k: v for k, v in given.items() if k in _DEFAULTS}}
    out["dmin"] = out["dmin"] or 0.0  # (None: the engine's choice)
    if out["dmin"] > 0.035:
        _warn(
            f"dmin={out['dmin']:g} nm leaves out lattice planes that matter: at 0.05 nm the error is 20 to 30 % of the "
            "contrast in nickel or GaN. Without dmin the engine chooses, typically 0.02 to 0.03",
            UserWarning,
        )
    if out["solver"] in _LEGACY_SOLVERS:
        ignored.append(f"solver={out['solver']!r}")
        out["solver"] = _DEFAULTS["solver"]
    for k, choices in _CHOICES.items():
        if out[k] not in choices:
            raise ValueError(f"unknown {k} {out[k]!r} (one of {', '.join(map(repr, choices))})")
    if ignored:
        _warn(
            f"ignored: {', '.join(ignored)}. These options of ebsdsim 0.2 have no effect on the new "
            "engine; `level` sets the accuracy ('fast', 'standard', 'accurate')"
        )
    if out["depth"] in _DEEPER and not out["escape_nm"]:
        _warn(f"depth={out['depth']!r} is not the usual choice ('elastic'): {_DEEPER[out['depth']]}", UserWarning)
    return {k: v if k in _CHOICES else type(_DEFAULTS[k])(v) for k, v in out.items()}


class _Progress:
    """Prints the engine's events on stderr (verbosity 1: progress; 2: and its log)."""

    def __init__(self, verbosity: int) -> None:
        self.verbosity = verbosity
        self.last = -1

    def __call__(self, ev: dict[str, Any]) -> None:
        if ev.get("kind") == "log" and self.verbosity >= 2:
            if self.last >= 0:
                print(file=sys.stderr)
                self.last = -1
            print(f"ebsdsim: {ev.get('text', '')}", file=sys.stderr)
        elif ev.get("kind") == "progress" and ev.get("total"):
            pct = int(100 * ev["done"] / ev["total"])
            if pct != self.last:
                self.last = pct
                print(f"\rebsdsim: {pct:3d}%", end="", file=sys.stderr, flush=True)

    def done(self, summary: dict[str, Any], seconds: float) -> None:
        if self.last >= 0:
            print(file=sys.stderr)
        print(
            f"ebsdsim: {summary['n_k']} directions, {summary['n_bins_run']} of "
            f"{summary['n_bins']} energy bins, {seconds:.1f} s" + _error(summary),
            file=sys.stderr,
        )


def _error(s: dict[str, Any]) -> str:
    if s["error"] is None:
        return ""
    at_most = "at most " if s["error_is_upper_bound"] else ""
    finer = "" if s["error"] == s["level_error"] else f" (computed {s['computed_as']}: the level is {100 * s['level_error']:.0f} % off)"
    return f", error {at_most}{100 * s['error']:.0f} %{finer}"


def _run(set_crystal: Callable[[Any], Any], settings: dict[str, Any], verbosity: int) -> MasterPattern:
    from ebsdsim.engine import shared_engine

    with _run_lock:
        eng = shared_engine()
        eng.configure(**settings)
        set_crystal(eng)
        show = _Progress(verbosity) if verbosity > 0 else None
        t0 = time.perf_counter()
        summary = eng.simulate(progress=show)
        if show is not None:
            show.done(summary, time.perf_counter() - t0)
        if summary["failed"]:
            warnings.warn(
                f"{summary['failed']} of {summary['n_k'] * summary['n_bins_run']} directions (all "
                "energy bins) could not be solved and hold the values of a neighbor",
                RuntimeWarning,
                stacklevel=3,
            )
        e, u = summary["error"], summary["error_uncertainty"]
        if e is not None and not summary["error_is_upper_bound"] and math.hypot(e, u) > 0.4:
            warnings.warn(
                f"this crystal is too hard for the solver: the pattern may be wrong (error {100 * e:.0f} %, "
                f"give or take {100 * u:.0f} %)",
                RuntimeWarning,
                stacklevel=3,
            )
        return MasterPattern.from_npz(eng.npz(), lambda bin, site: eng.sheets(bin, site, raw=True))


def master_pattern(
    material: Material,
    *,
    voltage_kv: float = 20.0,
    halfw: int = 500,
    level: Literal["fast", "standard", "accurate", "highest"] = "standard",
    solver: Literal["auto", "folded", "tiles"] = "auto",
    dmin: float = 0.0,
    depth: Literal["elastic", "thermal_no_loss", "thermal"] = "elastic",
    energy_binwidth_keV: float = 1.0,
    sigma_deg: float = 70.0,
    band_gap_ev: float = 0.0,
    escape_nm: float = 0.0,
    marginal_coverage: float = 1.0,
    relative_image_stop: float = 0.01,
    self_check: bool = True,
    per_site: bool = False,
    verbosity: int = 0,
    **legacy: Any,
) -> MasterPattern:
    """Simulate an EBSD master pattern for a material given by hand.

    Needs a GPU the system can reach through Vulkan, Metal or Direct3D 12. Returns raw
    dynamical intensities; call :meth:`MasterPattern.lambert_data` for display scaling.

    Parameters
    ----------
    material : Material
        Crystal structure and composition.
    voltage_kv : float
        Beam energy in kV, 2 to 32 (default ``20``).
    halfw : int
        Lambert half-width, 8 to 2000; the side is ``1 + 2 * halfw`` (default ``500``).
    level : {"fast", "standard", "accurate", "highest"}
        How much work goes into a direction (default ``"standard"``): more is slower and closer
        to the full answer. ``"highest"`` takes milliseconds for a direction instead of microseconds: minutes for a
        small cell, hours for a large one without symmetry.
    solver : {"auto", "folded", "tiles"}
        The diffraction solver: folded waves for short escape lengths and tiles of near beams
        for long ones (``"auto"``, default), or one of them throughout.
    dmin : float
        The smallest spacing of the lattice planes that count, nm, 0.01 to 0.5 (default ``0``: chosen for
        each crystal, typically 0.02 to 0.03). The metadata's ``bin_solvers`` say what it was, and
        how many beams that made.
    depth : {"elastic", "thermal_no_loss", "thermal"}
        Where the electrons' way out of the crystal starts: at their last elastic collision
        (default, the usual choice), or at the last one that shook the atom. ``"thermal_no_loss"``
        counts only the electrons that lost no energy after that, ``"thermal"`` all. Both
        give a longer way out, and a ``UserWarning``.
    energy_binwidth_keV : float
        Width of the energy bins, keV (default ``1``, at least ``0.05``).
    sigma_deg : float
        Sample tilt, degrees, 0 to 80 (default ``70``).
    band_gap_ev : float
        The band gap of an insulator, eV (default ``0``: none, or not known). It holds back the
        small energy losses.
    escape_nm : float
        The mean way the electrons travel out of the crystal, nm, for every energy bin (default
        ``0``: from the transport equation, for each bin).
    marginal_coverage : float
        Share of the backscattered electrons whose energy bins are simulated, from the least
        loss down (default ``1``: every bin); the bins kept are reweighted.
    relative_image_stop : float
        Stop adding energy bins once one changes the pattern by less than this, relatively
        (default ``0.01``; ``0`` solves every bin).
    self_check : bool
        Measure the pattern's error on 512 directions after its first energy bin, and compute it finer than
        ``level`` when it is too large (more than 30, 20 or 15 % at the three levels), at up to about 10 µs
        a direction (default ``True``). A pattern that may still be wrong gives a ``RuntimeWarning``.
    per_site : bool
        Keep the pattern of every atom site too, not only of all of them together (default ``False``).
        Slower for large cells, and the result has as many times the size. An
        :class:`~ebsdsim.engine.EngineError` says when that is too much.
    verbosity : {0, 1, 2}
        0 silent; 1 progress; 2 progress and the engine's log (on stderr).
    **legacy
        Options of ebsdsim 0.2 that no longer have an effect (``rank``, ``mc_backend``,
        ``bethe_c_strong``, ...). They are ignored, with one :class:`LegacyOptionWarning` that
        names them; so are 0.2's values of ``solver``.

    Returns
    -------
    MasterPattern
        Lambert-expanded result with per-bin (and, if asked for, per-site) intensities and metadata.

    Raises
    ------
    TypeError
        If a keyword argument is unknown.
    ValueError
        If ``level``, ``solver`` or ``depth`` is none of the values above.
    ebsdsim.engine.EngineError
        If the engine cannot run with the settings or the crystal given.
    """
    given = {**{k: v for k, v in locals().items() if k in _DEFAULTS}, **legacy}
    settings = _settings(given, "master_pattern")
    cif = material.to_cif().encode()
    source = material.name or "material"
    return _run(lambda eng: eng.read_cif(cif, source=source), settings, int(verbosity))


def master_pattern_from_cif(path: str | Path | int, **kwargs: Any) -> MasterPattern:
    """Simulate an EBSD master pattern from a CIF file or an entry of the crystal library.

    ``path`` is a file, an entry's COD number (:func:`ebsdsim.search` finds it), or one of the names
    ``"Ni"``, ``"GaN"``, ... that :func:`ebsdsim.presets` lists. The CIF is read into the International Tables
    standard setting (for the groups with two origins, origin choice 2); a file whose
    symmetry disagrees with itself is refused, with the reason.

    Accepts the same keyword arguments as :func:`master_pattern`, and raises what it raises.

    Raises
    ------
    FileNotFoundError
        If ``path`` is neither a file nor one of the names.
    KeyError
        If the library has no entry with this COD number.
    """
    verbosity = int(kwargs.pop("verbosity", 0))
    settings = _settings(kwargs, "master_pattern_from_cif")
    crystal, source = _resolve(path)
    return _run(lambda eng: eng.read_cif(crystal, source=source), settings, verbosity)
