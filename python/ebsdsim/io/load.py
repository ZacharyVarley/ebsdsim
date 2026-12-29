"""I/O layer: load master-pattern .npz (raw FS + Lambert expand).

Lambert geometry and display scaling live in :mod:`ebsdsim.lambert`; this module
owns NPZ I/O and the expand-to-Lambert orchestration.

Quick start
-----------
>>> from ebsdsim.io.load import load_master_pattern, to_uint8, save_png_gray
>>> mp = load_master_pattern("GaN-master-pattern.npz")  # raw Lambert data in mp.data
>>> disp, _ = mp.lambert_data(normalize="robust")  # display scaling on demand
>>> nh = disp[0, 0, 0]  # energy-integrated, site-integrated, north hemisphere
>>> save_png_gray(to_uint8(nh), "GaN_integrated_nh.png")"""

from __future__ import annotations

import io
import json
import struct
import zlib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, BinaryIO, Callable, Literal

import numpy as np
from numpy.typing import NDArray

from ebsdsim.lambert.display import NormalizeMode, scale_fs_channel
from ebsdsim.lambert.projection import unfolding

__all__ = [
    "LoadedMasterPattern",
    "NormalizeMode",
    "load_master_pattern",
    "build_master_pattern_data",
    "to_uint8",
    "save_png_gray",
]


def _reduce_over_sites(
    values_fs: NDArray[np.floating],
    site_weights: NDArray[np.floating] | None,
) -> NDArray[np.float32]:
    arr = np.asarray(values_fs, dtype=np.float32)
    if arr.ndim == 1:
        return arr.astype(np.float32, copy=False)
    if arr.shape[1] == 1:
        return arr[:, 0].astype(np.float32, copy=False)
    if site_weights is None:
        return arr.mean(axis=1, dtype=np.float32)
    w = np.asarray(site_weights, dtype=np.float64).reshape(-1)
    if w.size != arr.shape[1]:
        return arr.mean(axis=1, dtype=np.float32)
    w = w / w.sum()
    return (arr.astype(np.float64) * w).sum(axis=1).astype(np.float32)


def _site_weights_from_meta_cell(meta_cell: dict) -> NDArray[np.float32] | None:
    sites = meta_cell.get("sites")
    if not sites:
        return None
    w = np.array(
        [
            float(s.get("occupancy", 1.0)) * float(s.get("multiplicity") or 1)
            for s in sites
        ],
        dtype=np.float64,
    )
    total = float(w.sum())
    if total <= 0:
        return None
    return (w / total).astype(np.float32)


@lru_cache(maxsize=1)  # (the last pattern's, for its other energies, sites and scalings)
def _unfolding(kij: bytes, hw: int, ops: bytes, normals: bytes, both: bool):
    return unfolding(
        np.frombuffer(kij, np.int32).reshape(-1, 3), hw, np.frombuffer(ops), np.frombuffer(normals), both
    )


def _unfold(
    values: NDArray[np.float32],
    kij: NDArray[np.integer],
    hw: int,
    ops: NDArray[np.floating],
    normals: NDArray[np.floating],
    both: bool,
    interp: str,
) -> NDArray[np.float32]:
    """A value per direction, on the sheets (north, then south when ``both``)."""
    idx, w, which = _unfolding(
        np.asarray(kij, np.int32).tobytes(), hw, np.asarray(ops, np.float64).tobytes(),
        np.asarray(normals, np.float64).tobytes(), both,
    )
    side = 2 * hw + 1
    if interp == "nearest":
        out = values[np.take_along_axis(idx, w.argmax(1)[:, None], 1)[:, 0]]
    else:
        out = np.einsum("ij,ij->i", values[idx], w)
    return out[which].reshape(-1, side, side)


def build_master_pattern_data(
    *,
    integrated_fs: NDArray[np.floating],
    bin_fs: NDArray[np.floating],
    kij: NDArray[np.integer],
    pg_operators: NDArray[np.floating],
    fs_normals: NDArray[np.floating],
    hw: int,
    side: int,
    needs_southern_hemisphere: bool,
    site_weights: NDArray[np.floating] | None = None,
    normalize: NormalizeMode | None = None,
    robust_p_low: float = 0.01,
    robust_p_high: float = 0.99,
    interp: Literal["nearest", "bilinear"] = "bilinear",
    unfold: Callable[[int | None, int | None], NDArray[np.float32]] | None = None,
) -> tuple[NDArray[np.float32], dict[str, Any]]:
    """Expand the fundamental sector into a dense ``(E, S, H, side, side)`` tensor.

    Axes
    ----
    ``E`` (energy): ``1 + n_bins`` when ``n_bins > 1`` (index 0 is the
        energy-integrated pattern, index ``1 + b`` is bin ``b``); otherwise
        ``1`` (integrated-only when ``n_bins == 0``, or a single stored bin
        that shares index 0 when ``n_bins == 1``).
    ``S`` (site): ``1 + n_sites`` when ``n_sites > 1`` (index 0 is the
        site-integrated pattern, index ``1 + s`` is site ``s``); otherwise
        ``1`` (the single site).
    ``H`` (hemisphere): ``2`` when ``needs_southern_hemisphere`` else ``1``
        (index 0 north, index 1 south).

    Which directions make up which pixel is found once and shared by every energy and site.
    ``unfold`` gives the sheets (raw, north then south) of an energy bin and a site (``None``: all
    of them) from elsewhere, as :meth:`ebsdsim.Engine.sheets` does.

    Returns ``(data, axes)`` where ``axes`` documents the index layout.
    """
    integrated_fs = np.asarray(integrated_fs, dtype=np.float32)
    bin_fs = np.asarray(bin_fs, dtype=np.float32)
    kij = np.asarray(kij)
    n_sites = int(integrated_fs.shape[1])
    n_bins = int(bin_fs.shape[0])

    # Energy axis: integrated first (only as a distinct slice when >1 bin).
    # n_bins == 0 (integrated-only): single energy channel, empty map.
    if n_bins > 1:
        energy_sources = [integrated_fs] + [bin_fs[b] for b in range(n_bins)]
        energy_integrated_index = 0
        bin_to_energy_index = [1 + b for b in range(n_bins)]
    else:
        energy_sources = [integrated_fs]
        energy_integrated_index = 0
        bin_to_energy_index = [0] * n_bins  # [] when n_bins==0; [0] when n_bins==1
    e_dim = len(energy_sources)

    # Site axis: site-integrated (mean) first (only distinct when >1 site).
    multi_site = n_sites > 1
    s_dim = 1 + n_sites if multi_site else 1
    site_integrated_index = 0
    site_to_index = [1 + s for s in range(n_sites)] if multi_site else [0]

    h_dim = 2 if needs_southern_hemisphere else 1
    data = np.empty((e_dim, s_dim, h_dim, side, side), dtype=np.float32)
    for ei, esrc in enumerate(energy_sources):
        for si in range(s_dim):
            if unfold is not None and normalize is None:
                data[ei, si] = unfold(ei - 1 if ei else None, si - 1 if si else None)[:h_dim]
                continue
            values = esrc[:, si - 1] if si else _reduce_over_sites(esrc, site_weights) if multi_site else esrc[:, 0]
            if normalize is not None:
                values = scale_fs_channel(values, normalize, robust_p_low=robust_p_low, robust_p_high=robust_p_high)
            sheets = _unfold(values, kij, hw, pg_operators, fs_normals, h_dim == 2, interp)
            data[ei, si] = sheets if normalize is None else np.clip(sheets, 0.0, 1.0)

    axes = {
        "dims": ["energy", "site", "hemisphere", "height", "width"],
        "energy_dim": e_dim,
        "site_dim": s_dim,
        "hemisphere_dim": h_dim,
        "energy_integrated_index": energy_integrated_index,
        "bin_to_energy_index": bin_to_energy_index,
        "site_integrated_index": site_integrated_index,
        "site_to_index": site_to_index,
        "hemispheres": ["north"] if h_dim == 1 else ["north", "south"],
    }
    return data, axes


# --------------------------------------------------------------------------- #
# Loaded master pattern container.
# --------------------------------------------------------------------------- #
@dataclass
class LoadedMasterPattern:
    """Master pattern loaded from a ``.npz`` file.

    :attr:`meta` holds simulation metadata. :attr:`integrated_fs` and
    :attr:`bin_fs` are fundamental-sector intensities; :attr:`data` is the
    expanded Lambert tensor of raw values. See :attr:`axes` for index maps.

    ``n_bins == 0`` (empty ``bin_fs``) means energy-integrated only: voltages
    and weights describe the energy model but no per-bin intensity slices were
    stored. Current solvers (``lu_smith`` and Smith) store one pattern
    per voltage bin; ``bin_voltages_kv.size`` must not be treated as ``n_bins``
    for older integrated-only files.
    """

    meta: dict[str, Any]
    integrated_fs: NDArray[np.float32]  # (n_k, n_sites)
    bin_fs: NDArray[np.float32]  # (n_bins, n_k, n_sites); n_bins==0 if integrated-only
    kij: NDArray[np.int32]  # (n_k, 3)
    khat: NDArray[np.float32]  # (n_k, 3)
    pg_operators: NDArray[np.float64]  # (n_ops, 3, 3)
    fs_normals: NDArray[np.float64]  # (n_normals, 3)
    bin_voltages_kv: NDArray[np.float32]
    bin_weights: NDArray[np.float32]
    site_weights: NDArray[np.float32] | None = None
    data: NDArray[np.float32] = field(default_factory=lambda: np.zeros((0,), np.float32))
    axes: dict[str, Any] = field(default_factory=dict)

    # -- convenience accessors -------------------------------------------- #
    @property
    def halfw(self) -> int:
        return int(self.meta.get("halfw", (self.side - 1) // 2))

    @property
    def side(self) -> int:
        return int(self.meta.get("grid_size", int(np.max(np.abs(self.kij[:, :2])) * 2 + 1)))

    @property
    def n_k(self) -> int:
        return int(self.integrated_fs.shape[0])

    @property
    def n_sites(self) -> int:
        return int(self.integrated_fs.shape[1])

    @property
    def n_bins(self) -> int:
        """Number of stored per-bin intensity slices (0 = integrated-only)."""
        return int(self.bin_fs.shape[0])

    @property
    def is_centrosymmetric(self) -> bool:
        return bool(self.meta.get("is_centrosymmetric", not self.needs_southern_hemisphere))

    @property
    def needs_southern_hemisphere(self) -> bool:
        if "needs_southern_hemisphere" in self.meta:
            return bool(self.meta["needs_southern_hemisphere"])
        return bool(np.any(self.khat[:, 2] < -1e-9))

    # -- expansion -------------------------------------------------------- #
    def reduce_over_sites(self, values_fs: NDArray[np.floating]) -> NDArray[np.float32]:
        """Collapse a ``(n_k, n_sites)`` array to one value per direction."""
        return _reduce_over_sites(values_fs, self.site_weights)

    def lambert_data(
        self,
        *,
        normalize: NormalizeMode | None = None,
        robust_p_low: float = 0.01,
        robust_p_high: float = 0.99,
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        """Expand raw FS intensities to Lambert ``(E, S, H, side, side)``.

        ``normalize`` is ``None`` (raw), ``"minmax"``, or ``"robust"``. Display
        scaling is applied on demand only; :attr:`data` always stays raw.
        """
        if normalize is None:
            return self.data, self.axes
        return build_master_pattern_data(
            integrated_fs=self.integrated_fs,
            bin_fs=self.bin_fs,
            kij=self.kij,
            pg_operators=self.pg_operators,
            fs_normals=self.fs_normals,
            hw=self.halfw,
            side=self.side,
            needs_southern_hemisphere=self.needs_southern_hemisphere,
            site_weights=self.site_weights,
            normalize=normalize,
            robust_p_low=robust_p_low,
            robust_p_high=robust_p_high,
        )

    def reconstruct(
        self,
        values_fs: NDArray[np.floating] | None = None,
        *,
        normalize: NormalizeMode | None = None,
        robust_p_low: float = 0.01,
        robust_p_high: float = 0.99,
        interp: Literal["nearest", "bilinear"] = "bilinear",
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Expand fundamental-sector values into full ``(side, side)`` hemispheres.

        Returns ``(nh, sh)``. For centrosymmetric groups ``sh`` is a copy of
        ``nh``. If ``values_fs`` is ``None`` the integrated pattern is used.
        """
        if values_fs is None:
            values_fs = self.integrated_fs
        per_dir = self.reduce_over_sites(values_fs)
        vals = scale_fs_channel(
            per_dir,
            normalize,
            robust_p_low=robust_p_low,
            robust_p_high=robust_p_high,
        )

        both = not self.is_centrosymmetric
        out = _unfold(vals, self.kij, self.halfw, self.pg_operators, self.fs_normals, both, interp)
        if normalize is not None:
            out = np.clip(out, 0.0, 1.0)
        return out[0], out[1] if both else out[0].copy()

    def reconstruct_integrated(
        self, **kwargs: Any
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Expand the energy-integrated master pattern."""
        return self.reconstruct(self.integrated_fs, **kwargs)

    def reconstruct_bin(
        self, bin_index: int, **kwargs: Any
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Expand a single per-energy-bin intermediate.

        Raises ``IndexError`` when no per-bin slices were stored
        (``n_bins == 0``, integrated-only).
        """
        if self.n_bins == 0:
            raise IndexError(
                "no per-bin intensity slices stored (integrated-only master pattern); "
                "use reconstruct_integrated() instead"
            )
        if bin_index < 0 or bin_index >= self.n_bins:
            raise IndexError(f"bin_index {bin_index} out of range [0, {self.n_bins})")
        return self.reconstruct(self.bin_fs[bin_index], **kwargs)


def _n_stored_bin_patterns(
    fs: NDArray[np.float32],
    meta: dict[str, Any],
    n_voltages: int,
) -> int:
    """Count stored per-bin intensity slices (not energy-model voltage count).

    Prefer explicit ``meta['n_bin_patterns']`` (format_version ≥ 3), then
    ``fundamental_sector_axes['bin_to_energy_index']`` (format_version ≥ 2).
    Fallback for older files: distinct energy axis when ``E > 1``; when
    ``E == 1`` and more than one voltage was recorded, treat as integrated-only
    (legacy files that stored voltages without per-bin intensity slices).
    """
    if "n_bin_patterns" in meta:
        return int(meta["n_bin_patterns"])
    axes = meta.get("fundamental_sector_axes") or {}
    if "bin_to_energy_index" in axes:
        return len(axes["bin_to_energy_index"])
    e_dim = int(np.asarray(fs).shape[0])
    if e_dim > 1:
        return e_dim - 1
    # E == 1: either one real bin (lu_smith) or integrated-only with N voltages.
    if n_voltages > 1:
        return 0
    return 1 if n_voltages == 1 else 0


def _deconsolidate_fundamental_sector(
    fs: NDArray[np.float32], n_bins: int
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Unpack a ``(E, S, n_k)`` array into ``integrated_fs`` and ``bin_fs``.

    Inverse of the consolidation done by :func:`ebsdsim.save.save_master_pattern`:
    energy index 0 is the energy-integrated slice and ``1 + b`` is bin ``b``
    (when ``E > 1``); site index 0 is the site mean and ``1 + s`` is site ``s``
    (when ``S > 1``). ``n_bins == 0`` yields an empty ``bin_fs``.
    """
    fs = np.asarray(fs, dtype=np.float32)
    e_dim, s_dim, n_k = int(fs.shape[0]), int(fs.shape[1]), int(fs.shape[2])
    multi_bin = e_dim > 1
    multi_site = s_dim > 1
    n_sites = (s_dim - 1) if multi_site else 1
    site_idx = np.arange(1, 1 + n_sites, dtype=np.intp) if multi_site else np.zeros(1, dtype=np.intp)

    # fs[0, site_idx, :] -> (n_sites, n_k) then transpose to (n_k, n_sites)
    integrated_fs = np.ascontiguousarray(fs[0, site_idx, :].T)

    if n_bins == 0:
        bin_fs = np.zeros((0, n_k, n_sites), dtype=np.float32)
    elif multi_bin:
        e_idx = np.arange(1, 1 + n_bins, dtype=np.intp)
        # fs[e_idx][:, site_idx, :] -> (n_bins, n_sites, n_k) -> (n_bins, n_k, n_sites)
        bin_fs = np.ascontiguousarray(fs[np.ix_(e_idx, site_idx, np.arange(n_k))].transpose(0, 2, 1))
    else:
        # Single energy slice shared by each stored bin (n_bins == 1 typically).
        shared = fs[0, site_idx, :].T  # (n_k, n_sites)
        bin_fs = np.broadcast_to(shared[None, ...], (n_bins, n_k, n_sites)).copy()
    return integrated_fs, bin_fs


def _normalize_solver_metadata(meta: dict[str, Any]) -> None:
    """Rewrite legacy solver keys from older on-disk metadata in place.

    Pre-rename files store ``solver="smith_iterative"`` and
    ``smith_iterative_mode``; new files use ``"smith"`` / ``smith_mode``.
    """
    if meta.get("solver") == "smith_iterative":
        meta["solver"] = "smith"
    if "smith_iterative_mode" in meta:
        if "smith_mode" not in meta:
            meta["smith_mode"] = meta["smith_iterative_mode"]
        del meta["smith_iterative_mode"]


def load_master_pattern(
    path: str | Path | bytes | BinaryIO,
    unfold: Callable[[int | None, int | None], NDArray[np.float32]] | None = None,
) -> LoadedMasterPattern:
    """Load an ebsdsim master-pattern ``.npz``.

    Needs NumPy only (not the GPU engine).

    Parameters
    ----------
    path : str, Path, bytes or binary file
        File written by :func:`ebsdsim.save_master_pattern` (or its bytes, or an open binary
        file).
    unfold : callable, optional
        Where the Lambert data come from when an engine has them (:func:`build_master_pattern_data`).

    Returns
    -------
    LoadedMasterPattern
        Raw Lambert data in :attr:`LoadedMasterPattern.data`; call
        :meth:`LoadedMasterPattern.lambert_data` for display scaling.
        ``n_bins`` is the number of stored intensity slices (0 when the file
        is integrated-only); do not equate it with ``bin_voltages_kv.size``.

    Notes
    -----
    Folding geometry is taken from the stored ``pg_operators`` / ``fs_normals``
    arrays (and the oriented ``meta['pg_symbol']`` when present). The loader
    never recomputes operators from a bare ``pg_num``, which would be
    orientation-ambiguous for some crystal families.
    """
    if isinstance(path, (bytes, bytearray)):
        source: Any = io.BytesIO(bytes(path))
    elif isinstance(path, (str, Path)):
        source = Path(path)
    else:
        source = path
    with np.load(source, allow_pickle=False) as data:
        meta_bytes = bytes(np.asarray(data["meta_json"], dtype=np.uint8).tobytes())
        meta = json.loads(meta_bytes.decode("utf-8")) if meta_bytes else {}
        _normalize_solver_metadata(meta)
        bin_voltages_kv = np.asarray(data["bin_voltages_kv"], dtype=np.float32)
        bin_weights = np.asarray(data["bin_weights"], dtype=np.float32)
        if "site_weights" in data:
            site_weights = np.asarray(data["site_weights"], dtype=np.float32).reshape(-1)
        else:
            site_weights = _site_weights_from_meta_cell(meta.get("cell", {}))
        if "fundamental_sector" in data:
            fs = np.asarray(data["fundamental_sector"], dtype=np.float32)
            n_bin_patterns = _n_stored_bin_patterns(fs, meta, int(bin_voltages_kv.size))
            integrated_fs, bin_fs = _deconsolidate_fundamental_sector(fs, n_bin_patterns)
        else:  # legacy format (format_version 1): two separate arrays
            integrated_fs = np.asarray(data["integrated_fundamental_sector"], dtype=np.float32)
            bin_fs = np.asarray(data["bin_fundamental_sector"], dtype=np.float32)
        # Prefer on-disk oriented operators; never rebuild from bare pg_num.
        loaded = LoadedMasterPattern(
            meta=meta,
            integrated_fs=integrated_fs,
            bin_fs=bin_fs,
            kij=np.asarray(data["fundamental_kij"], dtype=np.int32),
            khat=np.asarray(data["fundamental_khat"], dtype=np.float32),
            pg_operators=np.asarray(data["pg_operators"], dtype=np.float64),
            fs_normals=np.asarray(data["fs_normals"], dtype=np.float64),
            bin_voltages_kv=bin_voltages_kv,
            bin_weights=bin_weights,
            site_weights=site_weights,
        )
    loaded.data, loaded.axes = build_master_pattern_data(
        integrated_fs=loaded.integrated_fs,
        bin_fs=loaded.bin_fs,
        kij=loaded.kij,
        pg_operators=loaded.pg_operators,
        fs_normals=loaded.fs_normals,
        hw=loaded.halfw,
        side=loaded.side,
        needs_southern_hemisphere=loaded.needs_southern_hemisphere,
        site_weights=loaded.site_weights,
        unfold=unfold,
    )
    return loaded


# --------------------------------------------------------------------------- #
# Tiny dependency-free image helpers.
# --------------------------------------------------------------------------- #
def to_uint8(img01: NDArray[np.floating]) -> NDArray[np.uint8]:
    """Convert a float image in [0, 1] to ``uint8`` [0, 255]."""
    return np.clip(np.round(np.asarray(img01, dtype=np.float64) * 255.0), 0, 255).astype(np.uint8)


def save_png_gray(img_uint8: NDArray[np.uint8], path: str | Path) -> Path:
    """Write a 2-D ``uint8`` array as an 8-bit grayscale PNG (stdlib only)."""
    arr = np.ascontiguousarray(np.asarray(img_uint8, dtype=np.uint8))
    if arr.ndim != 2:
        raise ValueError("save_png_gray expects a 2-D grayscale array")
    height, width = arr.shape

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + tag
            + payload
            + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
        )

    # Each scanline is prefixed with a filter-type byte (0 = none).
    raw = bytearray()
    for row in arr:
        raw.append(0)
        raw.extend(row.tobytes())
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + _chunk(b"IEND", b"")
    )
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(png)
    return out_path
