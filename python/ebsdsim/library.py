"""The crystal library: 54,462 inorganic crystals of the Crystallography Open Database, in one
``.npz`` file of plain arrays (docs/library.rst lists its columns).

:func:`search` finds entries, :func:`library_cif` gives one as a CIF file, and
:func:`ebsdsim.master_pattern_from_cif` takes an entry's COD number in place of a file.
"""

from __future__ import annotations

import ctypes
import json
import threading
from pathlib import Path
from typing import Any, Iterable, Literal

__all__ = ["library_cif", "library_path", "presets", "search"]

_HERE = Path(__file__).resolve().parent
_lock = threading.Lock()
_open: tuple[ctypes.CDLL, int] | None = None

#: names for some common crystals, with the entry each stands for
_PRESETS = {
    "Ni": 4320486,
    "Al": 4004108,
    "Cu": 4105681,
    "Fe-alpha": 4113931,
    "Fe-gamma": 7204807,
    "Ti-alpha": 9008517,
    "Si": 2104737,
    "GaN": 7234259,
    "Pyrope": 9001427,
}


def presets() -> dict[str, int]:
    """Names for some common crystals, with the COD number each stands for."""
    return dict(_PRESETS)


def library_path() -> Path:
    """The library's file: in the installed package, or in the source checkout."""
    for p in (_HERE / "web" / "crystals.npz", _HERE.parent.parent / "data" / "crystals.npz"):
        if p.is_file():
            return p
    raise FileNotFoundError("crystals.npz is not in this installation")


def _library() -> tuple[ctypes.CDLL, int]:
    """The engine's shared library and the crystal library opened in it (once a process)."""
    global _open
    if _open is None:
        from ebsdsim.engine import _load

        lib = _load()
        data = library_path().read_bytes()
        p = lib.es_library_open(data, len(data))
        if not p:
            raise ValueError(f"{library_path()} is not a crystal library")
        _open = lib, p
    return _open


def _numbers(elements: Iterable[str | int]) -> list[int]:
    from ebsdsim.elements import SYMBOLS

    out = []
    for e in [elements] if isinstance(elements, (str, int)) else elements:
        if isinstance(e, str):
            if e not in SYMBOLS:
                raise ValueError(f"unknown element {e!r}")
            e = SYMBOLS.index(e) + 1
        out.append(int(e))
    return out


def search(
    text: str = "",
    *,
    elements: Iterable[str | int] = (),
    only: bool = False,
    without: Iterable[str | int] = (),
    density: tuple[float, float] | None = None,
    atoms: tuple[int, int] | None = None,
    temperature: tuple[float, float] | None = None,
    space_group: int | Iterable[int] = (),
    system: Literal[
        "triclinic", "monoclinic", "orthorhombic", "tetragonal", "trigonal", "hexagonal", "cubic"
    ]
    | None = None,
    b: Literal["any", "measured", "room"] = "any",
    every: bool = False,
    same_as: int | None = None,
    sort: Literal[
        "relevance", "formula", "name", "space_group", "density", "atoms", "entries", "temperature", "cod_id"
    ] = "relevance",
    descending: bool = False,
    limit: int | None = 50,
) -> list[dict[str, Any]]:
    """Search the crystal library. Most crystals were measured more than once: each is listed once,
    with the entry that stands for it (or the best of its entries that fit the search).

    >>> ebsdsim.search("pyrite")
    >>> ebsdsim.search("Ni")[0]["entries"]                  # so many of nickel
    >>> ebsdsim.search(same_as=ebsdsim.presets()["Ni"])     # all of them
    >>> ebsdsim.search(elements=["Fe", "S"], only=True, density=(4.5, 5.5), b="room")

    Parameters
    ----------
    text : str
        Words found in the formula, name, mineral name or COD number, or a formula (``"FeS2"``).
    elements, without : symbols or atomic numbers
        Elements the crystal has (with ``only=True`` no others), and elements it must not have.
    density : (from, to)
        g/cm³.
    atoms : (from, to)
        Atoms in the cell.
    temperature : (from, to)
        Of the measurement, K. Entries that do not give it are left out.
    space_group : int or several
        International Tables number.
    system : str
        Crystal system.
    b : {"any", "measured", "room"}
        Any entry (default), those with measured B factors, or those with B factors measured at
        285 to 305 K.
    every : bool
        Every entry, instead of one for each crystal.
    same_as : int
        Every entry of the same crystal as the one with this COD number.
    sort, descending
        The order. ``"relevance"``: the closest match first; then complete entries at ambient pressure
        before others, and crystals with many entries before those with few.
    limit : int or None
        The most entries to return.

    Returns
    -------
    list of dict
        ``cod_id``, ``same_as`` (the entry that stands for the crystal), ``entries`` (how many the
        crystal has), ``formula``, ``name``, ``mineral``, ``space_group``, ``symbol``, ``system``,
        ``cell`` (Å, degrees), ``density``, ``atoms``, ``temperature_K``, ``pressure_kPa`` (None: not
        given), ``b`` (``"room"``, ``"other"`` or ``"unknown"``: measured at room temperature, at
        another one, or at one not given; ``"none"``: not measured) and ``doubtful`` (True: the atoms
        listed do not add up to the density).
    """
    query = dict(
        text=str(text),
        elements=_numbers(elements),
        only=bool(only),
        without=_numbers(without),
        density=None if density is None else [float(v) for v in density],
        atoms=None if atoms is None else [float(v) for v in atoms],
        temperature=None if temperature is None else [float(v) for v in temperature],
        space_groups=[int(space_group)] if isinstance(space_group, int) else [int(v) for v in space_group],
        system=system,
        b=b,
        every=bool(every),
        same_as=None if same_as is None else int(same_as),
        sort=sort,
        descending=bool(descending),
    )
    j = json.dumps(query).encode()
    with _lock:
        lib, p = _library()
        n = lib.es_library_search(p, j, len(j))
        if n < 0:
            raise ValueError(f"search: not understood: {query}")
        return json.loads(_text(lib.es_library_rows, p, 0, n if limit is None else min(int(limit), n)))


def library_cif(cod_id: int) -> str:
    """An entry as a CIF file, with its thermal factors and the temperature where the source has them."""
    with _lock:
        lib, p = _library()
        text = _text(lib.es_library_cif, p, int(cod_id))
    if not text:
        raise KeyError(f"COD {cod_id} is not in the crystal library")
    return text


def _text(fn: Any, *args: Any) -> str:
    n = fn(*args, None, 0)
    if n <= 0:
        return ""
    buf = ctypes.create_string_buffer(n)
    fn(*args, buf, n)
    return buf.raw[:n].decode()
