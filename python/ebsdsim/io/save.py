"""I/O layer: compressed .npz export of master patterns.

The on-disk format (version 3) stores the **fundamental-sector** intensities only (the
minimal, symmetry-reduced representation), per energy bin and per site. The embedded
point-group operators and fundamental-sector normals make the file self-describing: it can be
expanded back into full Lambert hemispheres with NumPy alone (see :mod:`ebsdsim.io.load`).
The engine writes the same layout (:meth:`ebsdsim.engine.Engine.npz`, uncompressed).

Arrays written
--------------
``fundamental_sector`` : float32 ``(n_energy, n_site, n_k)``
    The symmetry-reduced intensities for every direction, packed along an
    energy axis and a site axis (raw, un-normalized). The energy axis is
    ``1 + n_bins`` long when ``n_bins > 1`` (index 0 is the energy-integrated
    weighted sum, index ``1 + b`` is bin ``b``) and length 1 otherwise
    (integrated-only when ``bin_patterns`` is empty, or a single stored bin).
    The site axis is ``1 + n_sites`` long when ``n_sites > 1`` (index 0 is the
    site mean, index ``1 + s`` is site ``s``) and length 1 otherwise. The
    north/south hemisphere of each of the ``n_k`` directions is carried by the
    sign column of ``fundamental_kij`` (the per-group N/S split is irregular,
    so hemisphere is not a separate array axis).

``fundamental_kij`` : int32 ``(n_k, 3)``
    Lambert pixel indices ``(i, j, sign)`` for each fundamental-sector
    direction (``sign > 0`` north, ``sign < 0`` south).

``fundamental_khat`` : float32 ``(n_k, 3)``
    Unit propagation directions for each fundamental-sector pixel.

``pg_operators`` : float64 ``(n_ops, 3, 3)``
    Proper/improper point-group rotation matrices.

``fs_normals`` : float64 ``(n_normals, 3)``
    Inward normals bounding the fundamental sector.

``bin_voltages_kv`` / ``bin_weights`` : float32 ``(n_energy_bins,)``
    Dynamical voltage (kV) and energy weight of each *energy-model* bin.
    When per-bin patterns are stored their count matches this length; an empty
    ``bin_patterns`` list is the integrated-only edge case (no intensity slices).

``site_weights`` : float32 ``(n_sites,)``
    Normalized occupancy × multiplicity weights used for the site-integrated
    marginal (index 0 on the site axis). Per-site slices are raw intensities.

``meta_json`` : uint8 ``(n_bytes,)``
    UTF-8 JSON metadata blob (decode with ``bytes(arr).decode("utf-8")``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["save_master_pattern"]

_FORMAT_VERSION = 3


def _reduce_over_sites(src: np.ndarray, site_weights: np.ndarray | None) -> np.ndarray:
    n_sites = src.shape[1]
    if site_weights is None or np.asarray(site_weights).size != n_sites:
        return src.mean(axis=1, dtype=np.float32)
    w = np.asarray(site_weights, dtype=np.float64).reshape(-1)
    w = w / w.sum()
    return (src.astype(np.float64) * w).sum(axis=1).astype(np.float32)


def _consolidate_fundamental_sector(
    integrated_fs: np.ndarray,
    bin_fs: np.ndarray,
    site_weights: np.ndarray | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Pack integrated + per-bin and combined + per-site into one ``(E, S, n_k)`` array:
    energy index 0 is the energy-integrated sum, ``1 + b`` is bin ``b`` (a slice of its own
    only when ``n_bins > 1``); site index 0 is the sites combined by their shares, ``1 + s``
    is site ``s`` (only when ``n_sites > 1``)."""
    integrated_fs = np.asarray(integrated_fs, dtype=np.float32)
    bin_fs = np.asarray(bin_fs, dtype=np.float32)
    n_k, n_sites = int(integrated_fs.shape[0]), int(integrated_fs.shape[1])
    n_bins = int(bin_fs.shape[0])
    multi_bin = n_bins > 1
    multi_site = n_sites > 1
    e_dim = 1 + n_bins if multi_bin else 1
    s_dim = 1 + n_sites if multi_site else 1
    out = np.empty((e_dim, s_dim, n_k), dtype=np.float32)

    def fill(e: int, src: np.ndarray) -> None:
        if multi_site:
            out[e, 0] = _reduce_over_sites(src, site_weights)
            out[e, 1 : 1 + n_sites] = src.T
        else:
            out[e, 0] = src[:, 0]

    fill(0, integrated_fs)
    if multi_bin:
        for b in range(n_bins):
            fill(1 + b, bin_fs[b])
    axes = {
        "dims": ["energy", "site", "direction"],
        "energy_integrated_index": 0,
        "bin_to_energy_index": [1 + b for b in range(n_bins)] if multi_bin else [0] * n_bins,
        "site_integrated_index": 0,
        "site_to_index": [1 + s for s in range(n_sites)] if multi_site else [0],
    }
    return out, axes


def save_master_pattern(mp: Any, path: str | Path) -> Path:
    """Write a master pattern to a compressed ``.npz``.

    Parameters
    ----------
    mp : MasterPattern or LoadedMasterPattern
        Result from :func:`~ebsdsim.master_pattern` / :func:`~ebsdsim.master_pattern_from_cif`,
        or a pattern loaded with :func:`~ebsdsim.load_master_pattern`.
    path : str or Path
        Output path; ``.npz`` is appended if missing.

    Returns
    -------
    Path
        The path written.
    """
    out_path = Path(path)
    if out_path.suffix.lower() != ".npz":
        out_path = out_path.with_suffix(".npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if hasattr(mp, "integrated_fs"):  # LoadedMasterPattern
        integrated_fs = np.asarray(mp.integrated_fs, dtype=np.float32)
        bin_fs = np.asarray(mp.bin_fs, dtype=np.float32)
        meta = dict(mp.meta)
    else:
        if mp.kij is None or mp.khat is None:
            raise ValueError(
                "MasterPattern is missing fundamental-sector grid data; it must be produced "
                "by ebsdsim.master_pattern[_from_cif]() to be saved."
            )
        n_k, n_sites = int(mp.n_k), int(mp.n_sites)
        integrated_fs = np.asarray(mp.integrated, dtype=np.float32).reshape(n_k, n_sites)
        if mp.bin_patterns:
            bin_fs = np.stack(
                [np.asarray(b, np.float32).reshape(n_k, n_sites) for b in mp.bin_patterns]
            )
        else:
            bin_fs = np.zeros((0, n_k, n_sites), np.float32)
        meta = dict(mp.metadata)
    if mp.pg_operators is None or mp.fs_normals is None:
        raise ValueError("the master pattern has no point-group operators or sector normals")
    n_k, n_sites = integrated_fs.shape
    site_weights = mp.site_weights
    if site_weights is None:
        site_weights = np.full(n_sites, 1.0 / max(n_sites, 1), dtype=np.float32)
    fundamental_sector, fs_axes = _consolidate_fundamental_sector(
        integrated_fs, bin_fs, site_weights
    )

    meta.setdefault("format", "ebsdsim-master-pattern")
    meta["format_version"] = _FORMAT_VERSION
    meta["n_bin_patterns"] = int(bin_fs.shape[0])
    meta["array_layout"] = {
        "fundamental_sector": ["energy", "site", "direction"],
        "fundamental_kij": ["direction", "ij_sign"],
        "fundamental_khat": ["direction", "xyz"],
        "pg_operators": ["op", "row", "col"],
        "fs_normals": ["normal", "xyz"],
    }
    meta["fundamental_sector_axes"] = fs_axes
    meta_bytes = np.frombuffer(json.dumps(meta, indent=1).encode("utf-8"), dtype=np.uint8)

    np.savez_compressed(
        out_path,
        fundamental_sector=fundamental_sector,
        fundamental_kij=np.asarray(mp.kij, dtype=np.int32).reshape(n_k, 3),
        fundamental_khat=np.asarray(mp.khat, dtype=np.float32).reshape(n_k, 3),
        pg_operators=np.asarray(mp.pg_operators, dtype=np.float64).reshape(-1, 3, 3),
        fs_normals=np.asarray(mp.fs_normals, dtype=np.float64).reshape(-1, 3),
        bin_voltages_kv=np.asarray(mp.bin_voltages_kv, dtype=np.float32).reshape(-1),
        bin_weights=np.asarray(mp.bin_weights, dtype=np.float32).reshape(-1),
        site_weights=np.asarray(site_weights, dtype=np.float32).reshape(-1),
        meta_json=meta_bytes,
    )
    return out_path
