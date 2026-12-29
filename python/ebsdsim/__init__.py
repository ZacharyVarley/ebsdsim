"""GPU-accelerated dynamical EBSD master-pattern simulation.

The simulation runs in a Zig + WGSL engine on wgpu-native (the same engine the web app runs
in the browser); NumPy is the one Python dependency. Public entry points:

* :func:`~ebsdsim.master_pattern` / :func:`~ebsdsim.master_pattern_from_cif`:
  run a full GPU simulation
* :class:`~ebsdsim.MasterPattern`: in-memory result with Lambert raster
* :func:`~ebsdsim.save_master_pattern` / :func:`~ebsdsim.load_master_pattern`:
  compressed ``.npz`` I/O (loading needs NumPy only)
* :func:`~ebsdsim.search`: find a crystal among 54,462 of the Crystallography Open Database
* :class:`~ebsdsim.Engine`: the engine itself, driven one step at a time

See the `documentation <https://ebsdsim.readthedocs.io/>`_ for a quick start
and full API reference.
"""

from __future__ import annotations

from typing import Any

from ebsdsim._version import __version__

__all__ = [
    "Atom",
    "Cell",
    "Engine",
    "EngineError",
    "LegacyOptionWarning",
    "LoadedMasterPattern",
    "Material",
    "MasterPattern",
    "NormalizeMode",
    "__version__",
    "library_cif",
    "library_path",
    "load_master_pattern",
    "master_pattern",
    "master_pattern_from_cif",
    "presets",
    "save_master_pattern",
    "save_png_gray",
    "search",
    "to_uint8",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "Atom": ("ebsdsim.api", "Atom"),
    "Cell": ("ebsdsim.api", "Cell"),
    "Material": ("ebsdsim.api", "Material"),
    "MasterPattern": ("ebsdsim.api", "MasterPattern"),
    "master_pattern": ("ebsdsim.api", "master_pattern"),
    "master_pattern_from_cif": ("ebsdsim.api", "master_pattern_from_cif"),
    "library_cif": ("ebsdsim.library", "library_cif"),
    "library_path": ("ebsdsim.library", "library_path"),
    "presets": ("ebsdsim.library", "presets"),
    "search": ("ebsdsim.library", "search"),
    "LegacyOptionWarning": ("ebsdsim.api", "LegacyOptionWarning"),
    "Engine": ("ebsdsim.engine", "Engine"),
    "EngineError": ("ebsdsim.engine", "EngineError"),
    "NormalizeMode": ("ebsdsim.lambert.display", "NormalizeMode"),
    "LoadedMasterPattern": ("ebsdsim.io.load", "LoadedMasterPattern"),
    "load_master_pattern": ("ebsdsim.io.load", "load_master_pattern"),
    "save_png_gray": ("ebsdsim.io.load", "save_png_gray"),
    "to_uint8": ("ebsdsim.io.load", "to_uint8"),
    "save_master_pattern": ("ebsdsim.io.save", "save_master_pattern"),
}


def __getattr__(name: str) -> Any:
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module_name, attr = _LAZY_EXPORTS[name]
    value = getattr(importlib.import_module(module_name), attr)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
