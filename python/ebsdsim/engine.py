"""The simulation engine (Zig + WGSL on wgpu-native), through its C ABI.

:func:`ebsdsim.master_pattern` and :func:`ebsdsim.master_pattern_from_cif` drive one shared
engine; :class:`Engine` is that engine itself, for driving the steps one at a time (as the web
app does): set a crystal, look at it or edit it, compute its backscattered electrons, simulate,
save.

Settings are named as :func:`ebsdsim.master_pattern`'s keyword arguments (src/settings.zig lists
them all, with what they mean).
"""

from __future__ import annotations

import ctypes
import json
import re
import threading
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ebsdsim import _native as _n
from ebsdsim._version import __version__

__all__ = ["Engine", "EngineError", "shared_engine"]

_lib: ctypes.CDLL | None = None
_wgpu: str | None = None
_shared: Engine | None = None
_shared_lock = threading.Lock()


class EngineError(RuntimeError):
    """An engine call failed; the message says which and why."""


def _load() -> ctypes.CDLL:
    global _lib, _wgpu
    if _lib is None:
        lib, wgpu = _n.load()
        v = lib.es_version().decode()
        if v != __version__:
            raise EngineError(f"engine library version {v} does not match the package's {__version__}")
        _lib, _wgpu = lib, wgpu
    return _lib


def _bytes_of(get: Callable[[Any, int], int], what: str, check: Callable[[int, str], int]) -> bytes:
    """Call a (buffer, capacity) → length export twice: for the length, then for the bytes."""
    n = get(None, 0)
    check(-1 if n < 0 else 0, what)
    buf = (ctypes.c_ubyte * max(n, 1))()
    get(ctypes.cast(buf, ctypes.c_void_p), n)
    return bytes(buf)[:n]


class Engine:
    """One engine on one GPU device. Close it (or use it as a context manager) to free the device."""

    def __init__(self) -> None:
        lib = _load()
        self._lib = lib
        self._e = lib.es_create(_wgpu.encode())
        if not self._e:
            buf = ctypes.create_string_buffer(512)
            n = lib.es_create_error(buf, 512)
            raise EngineError(buf.raw[:n].decode() or "engine creation failed")
        self._busy = threading.Lock()

    def close(self) -> None:
        if getattr(self, "_e", None):
            self._lib.es_destroy(self._e)
            self._e = None

    def __enter__(self) -> Engine:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    # ── plumbing ──

    def _error(self) -> str:
        buf = ctypes.create_string_buffer(1024)
        n = self._lib.es_error(self._e, buf, 1024)
        return buf.raw[:n].decode(errors="replace")

    def _check(self, rc: int, what: str) -> int:
        err = self._error()
        if rc < 0 or err:
            raise EngineError(f"{what}: {err or rc}")
        return rc

    def _json(self, fn: Callable[..., int], what: str, *args: Any) -> Any:
        data = _bytes_of(lambda b, c: fn(self._e, *args, b, c), what, self._check)
        return json.loads(data)

    @property
    def adapter(self) -> str:
        """The GPU adapter's description."""
        buf = ctypes.create_string_buffer(256)
        n = self._lib.es_adapter(self._e, buf, 256)
        return buf.raw[:n].decode(errors="replace")

    def events(self) -> list[dict[str, Any]]:
        """Progress events queued since the last call, as a list of dicts."""
        out = []
        buf = ctypes.create_string_buffer(1 << 16)
        while True:
            n = self._lib.es_events(self._e, buf, len(buf))
            if n == 0:
                break
            text = buf.raw[:n].decode(errors="replace")
            out += [json.loads(line) for line in text.splitlines() if line]
        return out

    def cancel(self) -> None:
        """Ask a running simulation to stop: it does once the energy bin under way is solved."""
        self._lib.es_cancel(self._e)

    # ── settings ──

    def configure(self, **settings: Any) -> Engine:
        """Set options by name (see :attr:`settings`); a value the engine cannot run with is
        refused and leaves every option as it was."""
        if settings:
            j = json.dumps(settings).encode()
            self._check(self._lib.es_configure(self._e, j, len(j)), "configure")
        return self

    @property
    def settings(self) -> dict[str, Any]:
        """Every option's current value."""
        buf = ctypes.create_string_buffer(4096)
        n = self._lib.es_settings(self._e, buf, len(buf))
        return json.loads(buf.raw[:n])

    # ── the crystal ──

    def read_cif(self, cif: str | Path | bytes | int, source: str | None = None) -> dict[str, Any]:
        """Set the crystal from a CIF (its path, its text as bytes, or the COD number of an entry of the
        crystal library, see :func:`ebsdsim.search`), read into its
        International Tables standard setting (a file that disagrees with itself is refused,
        with the reason). ``source`` names it in the file's metadata (by default its path, or
        ``"GaN (COD 7234259)"``).
        Returns the crystal as the engine has it (:meth:`crystal`)."""
        if isinstance(cif, (bytes, bytearray)):
            text = bytes(cif)
            src = source or "cif"
        elif isinstance(cif, int):
            from ebsdsim.library import library_cif

            entry = library_cif(cif)
            text = entry.encode()
            formula = re.search(r"^_chemical_formula_sum '(.*)'$", entry, re.M)
            src = source or f"{formula[1].replace(' ', '') if formula else 'crystal'} (COD {cif})"
        else:
            text = Path(cif).read_bytes()
            src = source or str(cif)
        s = src.encode()
        self._check(self._lib.es_read_cif(self._e, text, len(text), s, len(s)), "read_cif")
        return self.crystal()

    def set_crystal(self, crystal: dict[str, Any]) -> dict[str, Any]:
        """Set the crystal from a dict already in its standard setting: ``{"space_group": n,
        "cell": (a, b, c, α, β, γ) in Å and degrees, "sites": [{"symbol": "Ni" or "z": 28,
        "xyz": (x, y, z), "occupancy": 1, "b_iso": Å² (0: the default, 0.5)}, …], "source":
        a name}``. Returns the crystal as the engine has it (:meth:`crystal`)."""
        text = json.dumps(crystal).encode()
        self._check(self._lib.es_set_crystal(self._e, text, len(text)), "set_crystal")
        return self.crystal()

    def edit_crystal(
        self, cell: tuple[float, ...] | None = None, sites: list[dict[str, float]] | None = None
    ) -> dict[str, Any]:
        """Change the crystal set: ``cell``, (a, b, c, α, β, γ) in Å and degrees (what the
        crystal family ties follows the free parameters: b = a for a hexagonal crystal, and so
        on); ``sites``, one dict a site in order, each with its "occupancy" and "b_iso" (Å²),
        either left out to keep it. Returns the crystal as the engine has it."""
        edit: dict[str, Any] = {}
        if cell is not None:
            edit["cell"] = [float(v) for v in cell]
        if sites is not None:
            edit["sites"] = [
                {k: float(v) for k, v in s.items() if k in ("occupancy", "b_iso")} for s in sites
            ]
        text = json.dumps(edit).encode()
        self._check(self._lib.es_edit_crystal(self._e, text, len(text)), "edit_crystal")
        return self.crystal()

    def crystal(self) -> dict[str, Any]:
        """The crystal set: space_group, name (its short H-M symbol), point_group, centring,
        centrosymmetric, cell (Å, degrees) and which of its parameters are free, volume,
        density (g/cm³), average_z and average_a (means over the atoms), sites (symbol,
        z, xyz in the asymmetric unit, occupancy, b_iso in Å², multiplicity), and reading
        (from a CIF: where the symmetry came from, the setting applied, what the file
        declared; else None)."""
        return self._json(self._lib.es_crystal, "crystal")

    def electrons(self) -> dict[str, Any]:
        """The backscattered electrons of the crystal under the settings ``voltage_kv``,
        ``sigma_deg``, ``band_gap_ev`` and ``energy_binwidth_keV``: how many leave the sample,
        with how much energy, in which direction and from which depth. From the transport
        equation, without random numbers; :meth:`simulate` uses the same answer.

        All counts are per electron of the beam. Lists of numbers are float64 arrays.

        beam_kv, tilt_deg, gap_ev
            What it was computed for (kV, degrees, eV).
        electrons_back
            Backscattered electrons (the yield, without secondary electrons).
        share_last2
            Those of them that lost less than 2% of the beam's energy.
        mean_free_path_nm
            ``{"elastic", "loss"}``: the mean way between two elastic collisions and between two
            energy losses, at the beam's energy (nm).
        mean_depth_nm
            ``{"elastic", "thermal", "turning"}``: mean depth below the surface (nm) of an
            electron's last elastic collision, of its last collision that shook the atom, and of
            the deepest point it reached.
        loss_ev, loss_width_ev
            ``(G,)``: the energy lost at each of the G energy steps and the width of the step (eV).
        cos, cos_weight
            ``(16,)``: cosine of the exit direction's angle to the surface normal, and its
            integration weight (they sum to 1).
        azimuth_deg
            ``(24,)``: the exit direction's azimuth, 0 to 180 degrees, from the direction the beam
            travels along the surface (0: forward). The other half is its mirror image.
        exit
            ``(G, 16, 24)``: electrons per steradian in every energy step, exit angle and azimuth.
            ``(exit * cos_weight[:, None]).sum() * 2 * pi / 24`` is ``electrons_back``.
            Where hardly any electron leaves, a value can be slightly below zero (by up to 2% of the
            largest, in light crystals and near the beam's energy).
        depth
            ``{"elastic", "thermal", "turning"}``, each with ``kind`` (its name), ``z_nm`` and
            ``dz_nm`` ``(Z,)`` (the middle and the width of the depth steps, nm) and ``density``
            ``(G, Z)``: electrons in every energy step and depth step.
        bins
            The energy bins of ``energy_binwidth_keV`` from the beam's energy down, a list of
            ``{"kv", "kv_low", "weight", "escape_nm": {"elastic", "thermal_no_loss", "thermal"},
            "share_no_loss"}``: the bin's upper and lower energy (keV), its share of the
            backscattered electrons (they sum to 1), and the mean way to the surface ALONG the exit
            direction (nm): from the last elastic collision, and from the last one that shook the
            atom, for the electrons that lost no energy after it (``share_no_loss`` of the bin's) and
            for all. The setting ``depth`` picks which way the diffraction of the bin takes; it is
            longer than the depth."""
        r = self._json(self._lib.es_electrons, "electrons")
        for k in ("loss_ev", "loss_width_ev", "cos", "cos_weight", "azimuth_deg"):
            r[k] = np.array(r[k], np.float64)
        r["exit"] = np.array(r["exit"], np.float64).reshape(len(r["loss_ev"]), len(r["cos"]), -1)
        for d in r["depth"].values():
            for k in ("z_nm", "dz_nm", "density"):
                d[k] = np.array(d[k], np.float64)
        return r

    def light(
        self, voltage_kv: float, escape_nm: float, directions: Any, per: int = 1
    ) -> np.ndarray:
        """The intensity from every site in given directions: ``directions`` is ``(n, 3)``, vectors out
        of the crystal in its Cartesian frame (that of ``MasterPattern.khat``); the result is
        ``(n, n_sites)`` float32. One voltage (kV) and one mean way out of the crystal (nm), under
        the settings ``level`` and ``solver``. ``per``: that many directions in a row are neighbors
        on the sphere and share one tile (1: unrelated directions). Mainly for tests:
        :meth:`simulate` does this for every direction of the fundamental sector and every energy
        bin."""
        d = np.array(directions, np.float64).reshape(-1, 3)
        d = np.ascontiguousarray(d / np.linalg.norm(d, axis=1, keepdims=True), np.float32)
        out = np.zeros((len(d), len(self.crystal()["sites"])), np.float32)
        rc = self._lib.es_light(
            self._e,
            voltage_kv,
            escape_nm,
            d.ctypes.data_as(_n.f32p),
            len(d),
            per,
            out.ctypes.data_as(_n.f32p),
        )
        self._check(rc, "light")
        return out

    # ── the master pattern ──

    def simulate(self, progress: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
        """Simulate the crystal's master pattern under the settings; the engine keeps it
        (:meth:`npz`, :meth:`sheets`, :meth:`meta`). ``progress`` is called with each event
        the engine reports while it runs ({"kind": "log", "text": …} or {"kind":
        "progress", "done": …, "total": …}). Ctrl+C cancels the run.

        Returns a summary: n_k (directions solved), n_sites, n_bins and n_bins_run (energy bins
        given and solved), failed (directions without a finite answer, set to zero, summed over
        the bins), stopped (True when the bins stopped on relative_image_stop), halfw, and
        last_change (how much the last bin changed the pattern, relatively).

        With the setting ``self_check`` also: error (of the pattern's diffraction, over its contrast,
        measured on 512 directions of the first bin), error_uncertainty, error_is_upper_bound,
        level_error (of the level that was asked for) and computed_as (that level, or the finer way
        that was taken because it was too far off: "standard", "accurate", "finer", "finest").
        None without a check."""
        r = _n.SimSummary()
        rc: list[int] = []
        with self._busy:
            worker = threading.Thread(
                target=lambda: rc.append(self._lib.es_simulate(self._e, ctypes.byref(r))),
                daemon=True,
            )
            worker.start()
            try:
                while worker.is_alive():
                    worker.join(0.1)
                    if progress is not None:
                        for ev in self.events():
                            progress(ev)
            except KeyboardInterrupt:
                self.cancel()
                worker.join()
                self.events()
                self._error()
                raise
            if progress is not None:
                for ev in self.events():
                    progress(ev)
            else:
                self.events()
        self._check(rc[0], "simulate")
        return _summary(r)

    def load_npz(self, npz: str | Path | bytes) -> dict[str, Any]:
        """Read a master pattern's .npz (its path or its bytes) in place of the last
        simulation. Returns its summary (as :meth:`simulate`'s, with what the file holds)."""
        data = bytes(npz) if isinstance(npz, (bytes, bytearray)) else Path(npz).read_bytes()
        r = _n.SimSummary()
        buf = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
        self._check(
            self._lib.es_load_npz(self._e, ctypes.cast(buf, ctypes.c_void_p), len(data), ctypes.byref(r)),
            "load_npz",
        )
        return _summary(r)

    def compile_wgsl(self, code: str, entry: str) -> str | None:
        """Build one compute pipeline from WGSL on this engine's device: None, or the
        compiler's message."""
        c, en = code.encode(), entry.encode()
        msg = ctypes.create_string_buffer(8192)
        n = self._lib.es_compile_wgsl(self._e, c, len(c), en, len(en), msg, 8192)
        return None if n == 0 else msg.raw[: max(n, 0)].decode(errors="replace") or "failed"

    def meta(self) -> dict[str, Any]:
        """The last simulation's metadata (the .npz file's meta_json)."""
        return self._json(self._lib.es_meta, "meta")

    def npz(self) -> bytes:
        """The last simulation as an .npz file's bytes (ebsdsim's format 3, uncompressed)."""
        at = ctypes.c_void_p()
        n = self._lib.es_npz(self._e, ctypes.byref(at))
        self._check(-1 if n < 0 else 0, "npz")
        try:
            return ctypes.string_at(at, n)
        finally:
            self._lib.es_npz(self._e, None)

    def sheets(self, bin: int | None = None, site: int | None = None, raw: bool = False) -> np.ndarray:
        """The last simulation's master as (2, side, side) Lambert sheets, north then south,
        normalized to zero mean and unit variance unless ``raw``: of energy bin ``bin`` alone and
        of site ``site`` alone when given (else of every bin, and of the sites combined by their
        shares)."""
        b = -1 if bin is None else int(bin)
        s = -1 if site is None else int(site)
        side = self._lib.es_sheets(self._e, b, s, int(raw), None, 0)
        self._check(side if side < 0 else 0, "sheets")
        out = np.empty(2 * side * side, np.float32)
        side = self._lib.es_sheets(self._e, b, s, int(raw), out.ctypes.data_as(_n.f32p), out.size)
        self._check(side if side < 0 else 0, "sheets")
        return out.reshape(2, side, side)


def _summary(r: _n.SimSummary) -> dict[str, Any]:
    keys = "n_k n_sites n_bins n_bins_run failed stopped halfw last_change".split()
    out = {k: getattr(r, k) for k in keys}
    out["stopped"] = bool(out["stopped"])
    checked = r.off >= 0
    out["error"] = r.off if checked else None
    out["error_uncertainty"] = r.doubt if checked else None
    out["error_is_upper_bound"] = bool(r.bound)
    out["level_error"] = r.off_asked if checked else None
    out["computed_as"] = _WAYS[r.rung] if checked else None
    return out


#: how a pattern is computed: a level, or one of the two finer ways the self-check may take
_WAYS = ("fast", "standard", "accurate", "finer", "finest", "careful", "other", "highest", "beyond")


def shader_modules() -> dict[str, str]:
    """The engine's WGSL shader modules, by name, as compiled into it (for tests/check_shaders.py)."""
    lib = _load()
    out: dict[str, str] = {}
    name = ctypes.create_string_buffer(64)
    i = 0
    while True:
        n = lib.es_shader(i, name, 64, None, 0)
        if n == 0:
            return out
        buf = (ctypes.c_ubyte * n)()
        lib.es_shader(i, name, 64, ctypes.cast(buf, ctypes.c_void_p), n)
        out[name.value.decode()] = bytes(buf).decode()
        i += 1


def shared_engine() -> Engine:
    """The engine :func:`ebsdsim.master_pattern` uses (created on first use; one GPU device
    for the whole process)."""
    global _shared
    with _shared_lock:
        if _shared is None or not getattr(_shared, "_e", None):
            _shared = Engine()
        return _shared
