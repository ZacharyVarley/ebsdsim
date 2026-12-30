"""ctypes bindings to the ebsdsim engine (built from Zig; see src/exports.zig, src/native_api.zig).

The structures mirror the engine's ``extern struct``\\ s field for field (and web/ebsdsim.js mirrors
their byte offsets): append fields at the end and update all three together.
"""

from __future__ import annotations

import ctypes
import os
import platform
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

U32, I32, I64, F32, SZ, P = (
    ctypes.c_uint32,
    ctypes.c_int32,
    ctypes.c_int64,
    ctypes.c_float,
    ctypes.c_size_t,
    ctypes.c_void_p,
)
f32p = ctypes.POINTER(ctypes.c_float)
u32p = ctypes.POINTER(ctypes.c_uint32)
STR = ctypes.c_char_p


class SimSummary(ctypes.Structure):
    _fields_ = [
        ("n_k", U32),
        ("n_sites", U32),
        ("n_bins", U32),
        ("n_bins_run", U32),
        ("failed", U32),
        ("stopped", U32),
        ("halfw", U32),
        ("more", U32),
        ("last_change", ctypes.c_double),
        ("off", ctypes.c_double),
        ("off_asked", ctypes.c_double),
        ("doubt", ctypes.c_double),
        ("rung", U32),
        ("bound", U32),
    ]


_SIGS = {
    # name: (argtypes, restype)
    "es_version": ([], STR),
    "es_create": ([STR], P),
    "es_create_error": ([STR, SZ], SZ),
    "es_destroy": ([P], None),
    "es_adapter": ([P, STR, SZ], SZ),
    "es_error": ([P, STR, SZ], SZ),
    "es_configure": ([P, STR, SZ], I32),
    "es_settings": ([P, STR, SZ], SZ),
    "es_events": ([P, STR, SZ], SZ),
    "es_cancel": ([P], None),
    "es_read_cif": ([P, STR, SZ, STR, SZ], I32),
    "es_set_crystal": ([P, STR, SZ], I32),
    "es_edit_crystal": ([P, STR, SZ], I32),
    "es_crystal": ([P, P, SZ], I64),
    "es_library_open": ([STR, SZ], P),
    "es_library_close": ([P], None),
    "es_library_search": ([P, STR, SZ], I64),
    "es_library_rows": ([P, SZ, SZ, P, SZ], I64),
    "es_library_cif": ([P, U32, P, SZ], I64),
    "es_limit": ([P, U32, U32, U32], None),
    "es_lose": ([P, U32], None),
    "es_cell_info": ([P, P, SZ], I64),
    "es_electrons": ([P, P, SZ], I64),
    "es_light": ([P, ctypes.c_double, ctypes.c_double, f32p, U32, U32, f32p], I32),
    "es_simulate": ([P, ctypes.POINTER(SimSummary)], I32),
    "es_simulate_begin": ([P, ctypes.POINTER(SimSummary)], I32),
    "es_simulate_step": ([P, ctypes.POINTER(SimSummary)], I32),
    "es_load_npz": ([P, P, SZ, ctypes.POINTER(SimSummary)], I32),
    "es_meta": ([P, P, SZ], I64),
    "es_npz": ([P, P], I64),
    "es_sheets": ([P, I32, I32, U32, f32p, SZ], I32),
    "es_sector": ([P, P, SZ], I32),
    "es_compile_wgsl": ([P, STR, SZ, STR, SZ, STR, SZ], I32),
    "es_shader": ([U32, STR, SZ, P, SZ], SZ),
    "es_gpu_counts": ([P, u32p], None),
    "es_profile": ([P, U32], I32),
    "es_profile_report": ([P, STR, SZ], SZ),
}


def _names() -> tuple[str, str]:
    if sys.platform == "win32":
        return "ebsdsim.dll", "wgpu_native.dll"
    if sys.platform == "darwin":
        return "libebsdsim.dylib", "libwgpu_native.dylib"
    return "libebsdsim.so", "libwgpu_native.so"


def _find(env: str, name: str, dev_dirs: list[Path]) -> Path:
    """EBSDSIM_LIB / EBSDSIM_WGPU, then the package's _lib/ (wheels), then a source checkout or the environment (conda)."""
    if os.environ.get(env):
        return Path(os.environ[env])
    for d in [HERE / "_lib", *dev_dirs]:
        if (d / name).exists():
            return d / name
    raise FileNotFoundError(
        f"{name} not found: install a wheel of ebsdsim for this platform, set {env}, "
        "or build the engine from a source checkout (python scripts/fetch_deps.py; zig build)"
    )


def load() -> tuple[ctypes.CDLL, str]:
    """The engine library with its signatures set, and the path of wgpu-native."""
    lib_name, wgpu_name = _names()
    repo = HERE.parent.parent  # source checkout: <repo>/python/ebsdsim
    lib_path = _find("EBSDSIM_LIB", lib_name, [repo / "zig-out" / "bin", repo / "zig-out" / "lib"])
    deps = repo / ".deps" / "wgpu-native"
    wgpu_dirs = sorted(deps.glob("*/lib")) if deps.exists() else []
    host = "win" if sys.platform == "win32" else "macos" if sys.platform == "darwin" else "linux"
    wgpu_dirs = [d for d in wgpu_dirs if host in d.parent.name]
    arm = platform.machine().lower() in ("arm64", "aarch64")
    wgpu_dirs = [
        d for d in wgpu_dirs if ("arm64" in d.parent.name or "aarch64" in d.parent.name) == arm
    ] or wgpu_dirs
    # (a conda package has wgpu-native as a package of its own)
    env = Path(sys.prefix)
    wgpu_dirs += [env / "Library" / "bin"] if sys.platform == "win32" else [env / "lib"]
    wgpu_path = _find("EBSDSIM_WGPU", wgpu_name, wgpu_dirs)
    lib = ctypes.CDLL(str(lib_path))
    for name, (args, res) in _SIGS.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, res
    return lib, str(wgpu_path)
