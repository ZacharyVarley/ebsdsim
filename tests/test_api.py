"""The public API without a GPU: exports, presets, crystals given by hand, and the keyword
arguments, those of ebsdsim 0.2 among them (accepted and ignored, with one warning)."""

from __future__ import annotations

import inspect
import re
import warnings
from pathlib import Path

import pytest

import ebsdsim as es
from ebsdsim import api

# every keyword of 0.2.4's master_pattern, with a value a script may give
OLD_CALL = dict(
    voltage_kv=20.0, halfw=16, dmin=0.05, energy_binwidth_keV=4.0, n_trajectories=2000,
    sigma_deg=70.0, omega_deg=0.0, solver="smith", rank=8, exact_slow_cpu=False, verbosity=0,
    chunk_size=256, marginal_coverage=1.0, relative_image_stop=0.01, mc_backend="surrogate",
    bethe_c_strong=20.0, bethe_c_weak=40.0, bethe_c_cutoff=200.0, dbdiff_sg_cutoff=1.0,
    mc_auto_stop=True, mc_relative_tol=0.01, mc_min_trajectories=1000, mc_max_trajectories=2000,
)
STILL_USED = {"dmin", "voltage_kv", "halfw", "energy_binwidth_keV", "sigma_deg", "marginal_coverage", "relative_image_stop"}


def settings(**given):
    """The engine's settings for a call, and the warnings it gave."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        return api._settings(given, "master_pattern"), caught


def test_version_and_exports():
    from ebsdsim._version import __version__

    assert es.__version__ == __version__
    for name in es.__all__:
        assert getattr(es, name) is not None, name
    assert callable(es.master_pattern) and callable(es.master_pattern_from_cif)


def test_names_stand_for_library_entries(tmp_path):
    names = es.presets()
    # the three that ebsdsim 0.2 shipped, by the names they had there
    for name in ("Ni.cif", "GaN", "Fe_gamma.cif"):
        cod, source = api._resolve(name)
        assert cod == names[name.removesuffix(".cif").replace("_", "-")] and source is None
    assert api._resolve("2104737") == api._resolve(2104737) == (2104737, None)
    own = tmp_path / "Ni.cif"
    own.write_text("data_x")
    assert api._resolve(own) == (own, str(own))
    with pytest.raises(FileNotFoundError):
        api._resolve("no-such-crystal.cif")


def test_signature_states_the_defaults():
    sig = inspect.signature(es.master_pattern).parameters
    for k, v in api._DEFAULTS.items():
        assert sig[k].default == v, k
    assert sig["verbosity"].default == 0


def test_settings_for_the_engine():
    s, caught = settings()
    assert s == api._DEFAULTS and not caught
    s, caught = settings(halfw=100.0, voltage_kv=15, level="fast", solver="tiles", depth="thermal", escape_nm=5, band_gap_ev=3)
    assert not caught  # (the length is given, so the depth does not set it)
    assert isinstance(s["halfw"], int) and isinstance(s["voltage_kv"], float) and isinstance(s["band_gap_ev"], float)
    assert (s["level"], s["solver"], s["depth"]) == ("fast", "tiles", "thermal")


@pytest.mark.parametrize("depth", ["thermal_no_loss", "thermal"])
def test_unusual_depth_warns(depth):
    s, caught = settings(depth=depth)
    assert s["depth"] == depth and len(caught) == 1 and caught[0].category is UserWarning
    assert repr(depth) in str(caught[0].message) and "not the usual choice" in str(caught[0].message)
    assert caught[0].filename == __file__


@pytest.mark.parametrize("name", ["level", "solver", "depth"])
def test_unknown_choice_refused(name):
    with pytest.raises(ValueError, match=f"unknown {name} 'bogus'"):
        es.master_pattern_from_cif("Ni.cif", **{name: "bogus"})


def test_unknown_keyword_refused():
    ni = es.Material(cell=es.Cell(3.524, 3.524, 3.524, space_group=225), atoms=[es.Atom("Ni", 0, 0, 0)])
    with pytest.raises(TypeError, match=r"master_pattern_from_cif\(\).*no_such_setting"):
        es.master_pattern_from_cif("Ni.cif", no_such_setting=1)
    with pytest.raises(TypeError, match=r"master_pattern\(\).*no_such_setting"):
        es.master_pattern(ni, no_such_setting=1)


def test_old_call_gives_one_warning_that_names_what_is_ignored():
    given = {k: v for k, v in OLD_CALL.items() if k != "verbosity"}
    s, caught = settings(**given)
    # (0.2's default dmin of 0.05 nm is honored, and is too coarse: that is said too)
    assert [w.category for w in caught] == [UserWarning, es.LegacyOptionWarning]
    assert str(caught[0].message).startswith("dmin=0.05 nm")
    text = str(caught[1].message)
    for k in given:
        assert (k in text) == (k not in STILL_USED), k
    assert s["solver"] == "auto" and s["halfw"] == 16 and s["energy_binwidth_keV"] == 4.0
    assert not set(s) & api._LEGACY


@pytest.mark.parametrize("solver", ["galerkin", "smith", "lu_smith", "smith_iterative"])
def test_old_solvers_accepted(solver):
    s, caught = settings(solver=solver)
    assert s["solver"] == "auto" and len(caught) == 1 and solver in str(caught[0].message)


def test_old_option_without_a_value_does_not_warn():
    s, caught = settings(chunk_size=None)
    assert s == api._DEFAULTS and not caught


def test_warning_points_at_the_caller():
    s, caught = settings(rank=8)
    assert caught[0].filename == __file__


def test_material_to_cif():
    m = es.Material(
        cell=es.Cell(a=3.189, b=3.189, c=5.185, gamma=120.0, space_group=186),
        atoms=[es.Atom("Ga", 1 / 3, 2 / 3, 0.0), es.Atom("N", 1 / 3, 2 / 3, 0.377, occupancy=0.9, b_iso=0.4)],
        name="GaN by hand",
    )
    cif = m.to_cif()
    assert "_space_group_IT_number 186" in cif
    assert "_cell_angle_gamma 120" in cif
    assert "\nGa1 Ga 0.3333333333 0.6666666667 0 1 ?\n" in cif
    assert "\nN2 N 0.3333333333 0.6666666667 0.377 0.9 0.4\n" in cif
    hm = es.Material(cell=es.Cell(3.524, 3.524, 3.524, space_group="Fm-3m"), atoms=[es.Atom("Ni", 0, 0, 0)])
    assert "_symmetry_space_group_name_H-M 'Fm-3m'" in hm.to_cif()


def test_one_version_of_wgpu_native():
    """The version that is fetched for the wheels is the one the engine accepts."""
    root = Path(__file__).resolve().parent.parent
    if not (root / "scripts").exists():
        pytest.skip("needs the source checkout")
    fetched = re.search(r'^WGPU_VERSION = "v([\d.]+)"', (root / "scripts" / "fetch_deps.py").read_text(encoding="utf-8"), re.M)[1]
    accepted = re.search(r'^pub const WGPU_NATIVE = "([\d.]+)"', (root / "src" / "gpu" / "native.zig").read_text(encoding="utf-8"), re.M)[1]
    assert fetched == accepted
