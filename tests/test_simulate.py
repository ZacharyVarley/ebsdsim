"""Simulations on the GPU (marked ``gpu``; skipped when the engine cannot start): the results, what
their files hold and who can read them, old calls, and the engine one step at a time."""

from __future__ import annotations

import io
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

import ebsdsim as es
from ebsdsim import api
from ebsdsim.engine import Engine, EngineError

pytestmark = pytest.mark.gpu

# small and quick: a coarse grid, few energy bins, one solver
SMALL = dict(halfw=16, energy_binwidth_keV=4.0, level="fast", solver="folded")


@pytest.fixture(scope="module")
def ni():
    return es.master_pattern_from_cif("Ni.cif", **SMALL)


@pytest.fixture(scope="module")
def gan():
    return es.master_pattern_from_cif("GaN.cif", per_site=True, **SMALL)


@pytest.fixture(scope="module")
def eng():
    with Engine() as e:
        yield e


# ── results ──


def test_ni_result(ni):
    side = 2 * 16 + 1
    assert ni.side == side and ni.halfw == 16
    assert ni.pattern.shape == (side, side)
    assert np.all(np.isfinite(ni.data)) and ni.data.min() > 0 and ni.pattern.std() > 0
    # m-3m: one site, inversion (one hemisphere), a bin axis when more than one bin was solved
    assert ni.n_sites == 1
    assert ni.metadata["is_centrosymmetric"] is True
    assert ni.data.shape[1:] == (1, 1, side, side)
    assert ni.data.shape[0] == (1 + ni.n_bins if ni.n_bins > 1 else 1)
    assert len(ni.bin_voltages_kv) == ni.n_bins > 1
    assert ni.bin_voltages_kv[0] == pytest.approx(20.0)
    assert ni.kij.shape == (ni.n_k, 3) and ni.khat.shape == (ni.n_k, 3)
    np.testing.assert_allclose(np.linalg.norm(ni.khat, axis=1), 1.0, atol=1e-5)


def test_gan_result(gan):
    # 6mm: no inversion (two hemispheres that differ), two sites (the combined one first)
    assert gan.metadata["is_centrosymmetric"] is False
    assert gan.metadata["needs_southern_hemisphere"] is True
    assert gan.n_sites == 2
    assert gan.data.shape[1:3] == (3, 2)
    north, south = gan.data[0, 0]
    assert np.abs(north - south).max() > 0.05 * north.mean()


def test_bins_and_sites_add_up(ni, gan):
    """The integrated pattern is the bins weighted by their shares of the electrons, and the
    combined one the sites weighted by theirs, on the fundamental sector and on the sheets."""
    for mp in (ni, gan):
        w = np.array(mp.bin_weights, float)
        assert w.sum() == pytest.approx(1, abs=1e-6)
        total = sum(a * b.astype(float) for a, b in zip(w, mp.bin_patterns, strict=True))
        np.testing.assert_allclose(total, mp.integrated, rtol=1e-5)
        np.testing.assert_allclose(np.einsum("e,eshij->shij", w, mp.data[1:].astype(float)), mp.data[0], rtol=1e-5)
    np.testing.assert_allclose(np.einsum("s,eshij->ehij", gan.site_weights, gan.data[:, 1:]), gan.data[:, 0], rtol=1e-5)


def test_sites_together(gan):
    """Without per_site the sites are added up: the same pattern, laid out like a crystal of one site."""
    mp = es.master_pattern_from_cif("GaN.cif", **SMALL)
    assert mp.n_sites == 1 and mp.data.shape[1] == 1 and mp.site_weights.tolist() == [1]
    assert mp.metadata["n_sites"] == 1 and mp.metadata["cell"]["n_sites"] == 2 and len(mp.metadata["cell"]["sites"]) == 2
    np.testing.assert_allclose(mp.data[:, 0], gan.data[:, 0], rtol=2e-3)


def test_too_much_per_site():
    """Every site by itself is refused at once when the result could not be held or saved."""
    with pytest.raises(EngineError, match="TooLargePerSite"):
        es.master_pattern_from_cif(1000005, per_site=True, halfw=1000, level="fast")


def test_lambert_data(ni):
    raw, axes = ni.lambert_data()
    assert raw is ni.data
    scaled, _ = ni.lambert_data(normalize="minmax")
    assert scaled.shape == ni.data.shape
    assert scaled.min() >= 0 and scaled.max() <= 1


def test_material_by_hand():
    """A space group by its number and by its symbol give the same crystal and pattern."""
    a, b = (
        es.master_pattern(
            es.Material(
                cell=es.Cell(3.524, 3.524, 3.524, space_group=sg),
                atoms=[es.Atom("Ni", 0.0, 0.0, 0.0, b_iso=0.5)],
                name="Ni",
            ),
            **SMALL,
        )
        for sg in ("Fm-3m", 225)
    )
    assert a.metadata["pg_symbol"] == b.metadata["pg_symbol"] == "m-3m"
    assert a.metadata["source"] == "Ni"
    np.testing.assert_allclose(a.data, b.data, rtol=1e-5)


def test_progress_and_verbosity(capsys):
    es.master_pattern_from_cif("Ni.cif", verbosity=1, **SMALL)
    err = capsys.readouterr().err
    assert "100%" in err and "directions" in err and "energy bins" in err
    es.master_pattern_from_cif("Ni.cif", **SMALL)
    assert capsys.readouterr().err == ""


# ── files ──


def test_save_and_load(ni, gan, tmp_path):
    for mp in (ni, gan):
        path = mp.save(tmp_path / "m.npz")
        lm = es.load_master_pattern(path)
        # (the sheets are unfolded on the GPU after a simulation, and by NumPy from a file)
        assert np.abs(lm.data - mp.data).max() < 2e-3 * mp.data.std()
        np.testing.assert_array_equal(lm.kij, mp.kij)
        assert lm.side == mp.side and lm.n_bins == mp.n_bins
        np.testing.assert_allclose(lm.bin_voltages_kv, mp.bin_voltages_kv)
        assert lm.axes == mp.axes
        # from bytes and from a file object too
        raw = path.read_bytes()
        np.testing.assert_array_equal(es.load_master_pattern(raw).data, lm.data)
        np.testing.assert_array_equal(es.load_master_pattern(io.BytesIO(raw)).data, lm.data)
        again = es.MasterPattern.from_npz(raw)
        np.testing.assert_array_equal(again.data, lm.data)
        assert again.metadata == mp.metadata


@pytest.mark.parametrize("group", (1, 2, 8, 62, 82, 107, 155, 174, 180, 205, 216, 225))
def test_unfolding(eng, group):
    """A pattern's sheets from its fundamental sector, on the GPU and by NumPy: the same, symmetric, and with their own
    values where these were computed."""
    eng.read_cif(es.library_cif(es.search(space_group=group, atoms=(0, 40), limit=1)[0]["cod_id"]).encode())
    eng.configure(halfw=30, level="fast", self_check=False, marginal_coverage=0.01)
    eng.simulate()
    lm = es.load_master_pattern(eng.npz())
    side, hw, sheets = lm.side, lm.halfw, lm.data[0, 0]
    sd = sheets.std()
    assert np.abs(eng.sheets(raw=True)[: len(sheets)] - sheets).max() < 2e-3 * sd
    # (two equivalent directions may both have been computed: then the pixels show one of them)
    own = lm.reduce_over_sites(lm.integrated_fs)
    shown = sheets[np.where(lm.kij[:, 2] > 0, 0, len(sheets) - 1), lm.kij[:, 1] + hw, lm.kij[:, 0] + hw]
    here = (lm.kij[:, 2] > 0) | (len(sheets) == 2)
    assert np.mean(np.abs(shown - own)[here] > 0.02 * sd) < 0.02
    j, i = np.meshgrid(np.arange(side) - hw, np.arange(side) - hw)
    for m in np.rint(lm.pg_operators).astype(int)[[np.abs(o - np.rint(o)).max() < 1e-6 for o in lm.pg_operators]]:
        if abs(m[2, 2]) != 1 or (m[2, 2] < 0 and len(sheets) == 1):
            continue
        x, y = m[0, 0] * j + m[0, 1] * i, m[1, 0] * j + m[1, 1] * i
        there = sheets[:: m[2, 2]][:, y + hw, x + hw]
        assert np.abs(there - sheets).max() < 1e-4 * sd


def test_file_layout_is_format_3():
    """The engine's file: format 3's arrays by name, order, type and rank."""
    with Engine() as eng:
        eng.read_cif(es.presets()["GaN"])
        eng.configure(**SMALL)
        eng.simulate()
        with np.load(io.BytesIO(eng.npz())) as z:
            found = [(k, z[k].dtype.str, z[k].ndim) for k in z.files]
            meta = json.loads(z["meta_json"].tobytes())
    assert found == [
        ("fundamental_sector", "<f4", 3),
        ("fundamental_kij", "<i4", 2),
        ("fundamental_khat", "<f4", 2),
        ("pg_operators", "<f8", 3),
        ("fs_normals", "<f8", 2),
        ("bin_voltages_kv", "<f4", 1),
        ("bin_weights", "<f4", 1),
        ("site_weights", "<f4", 1),
        ("meta_json", "|u1", 1),
    ]
    assert meta["format"] == "ebsdsim-master-pattern" and meta["format_version"] == 3


def test_metadata(gan):
    meta = gan.metadata
    for k, v in {**api._DEFAULTS, **SMALL}.items():
        if k in ("self_check", "per_site"):  # (not in the file, whose keys stay as they are; bin_solvers says what was done)
            continue
        assert meta[k] == (None if k in ("escape_nm", "dmin") else v), k
    assert meta["energy_model"] == "transport equation"
    assert len(meta["bin_solvers"]) == len(meta["bin_escape_nm"]) == meta["n_bins_run"] == gan.n_bins
    assert meta["fail_k"] == 0
    # keys of 0.2's solvers stay in the file, without a value
    for k in ("dmin", "rank", "bethe_c_strong", "bethe_c_weak", "bethe_c_cutoff", "dbdiff_sg_cutoff",
              "mc_backend", "n_reflections"):
        assert k in meta and meta[k] is None, k


def test_what_kikuchipy_reads(gan, tmp_path):
    """Its reader takes these from a loaded file, without defaults."""
    lm = es.load_master_pattern(gan.save(tmp_path / "gan.npz"))
    assert float(lm.meta["voltage_kv"]) == 20 and float(lm.meta["energy_binwidth_keV"]) == 4
    assert Path(lm.meta["source"]).stem == "GaN (COD 7234259)"
    assert lm.axes["hemisphere_dim"] == 2 and lm.axes["energy_dim"] == 1 + lm.n_bins
    assert lm.data[lm.axes["bin_to_energy_index"], 0].shape == (lm.n_bins, 2, lm.side, lm.side)
    cell = lm.meta["cell"]
    assert cell["a_angstrom"] == pytest.approx(3.189, abs=0.01)
    assert cell["b_angstrom"] == cell["a_angstrom"] and cell["c_angstrom"] == pytest.approx(5.19, abs=0.02)
    assert [cell[k] for k in ("alpha_deg", "beta_deg", "gamma_deg")] == pytest.approx([90, 90, 120])
    assert cell["space_group"] == 186
    assert sorted(s["symbol"] for s in cell["sites"]) == ["Ga", "N"]
    # the cell's means over its atoms (half Ga, half N)
    assert cell["average_atomic_number"] == pytest.approx(19.0)
    assert cell["average_atomic_weight"] == pytest.approx(41.865, abs=1e-3)
    for site in cell["sites"]:
        assert len(site["fract"]) == 3 and 0 < site["occupancy"] <= 1
        assert site["b_iso_angstrom_sq"] == pytest.approx(100 * site["b_iso_nm_sq"])




# ── calls written for 0.2 ──


def test_old_call_still_runs():
    """The full argument list of 0.2.4 runs with two warnings (what is ignored, and that dmin is too coarse), at the caller's line, and gives the
    pattern of the same call without the options that no longer exist."""
    from test_api import OLD_CALL, STILL_USED

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        old = es.master_pattern_from_cif("Ni.cif", **OLD_CALL)
    assert [w.category for w in caught] == [UserWarning, es.LegacyOptionWarning]
    assert {w.filename for w in caught} == {__file__}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", "dmin=0.05")
        new = es.master_pattern_from_cif("Ni.cif", **{k: OLD_CALL[k] for k in STILL_USED})
    np.testing.assert_array_equal(old.data, new.data)


# ── the engine itself ──


def test_engine_defaults_are_the_packages():
    with Engine() as eng:
        assert eng.settings == api._DEFAULTS


def test_engine_step_by_step():
    with Engine() as eng:
        assert eng.adapter
        eng.configure(**{**SMALL, "halfw": 12, "per_site": True})
        s = eng.settings
        assert s["halfw"] == 12 and s["level"] == "fast"
        # a bad value is refused, and the settings stay as they were
        for bad in ({"halfw": 4}, {"voltage_kv": 60}, {"sigma_deg": 85}, {"level": "best"}, {"no_such_setting": 1}):
            with pytest.raises(EngineError):
                eng.configure(**bad)
        assert eng.settings == s

        c = eng.read_cif(es.library_cif(es.presets()["GaN"]).encode(), source="GaN")
        assert c["space_group"] == 186 and len(c["sites"]) == 2
        c2 = eng.edit_crystal(cell=[3.2, 3.2, 5.2, 90, 90, 120])
        assert c2["cell"][0] == pytest.approx(3.2)

        events = []
        summary = eng.simulate(progress=events.append)
        assert summary["n_k"] > 0 and summary["failed"] == 0 and summary["halfw"] == 12
        assert 1 <= summary["n_bins_run"] <= summary["n_bins"]
        assert any(e.get("kind") == "progress" for e in events)
        sheets = eng.sheets()
        assert sheets.shape == (2, 25, 25)
        assert abs(float(sheets.mean())) < 1e-3
        assert eng.sheets(bin=0, site=1).shape == (2, 25, 25)
        with pytest.raises(EngineError):
            eng.sheets(bin=99)

        # an engine reads its own files back
        assert eng.meta()["source"] == "GaN"
        again = eng.load_npz(eng.npz())
        for k in ("n_k", "n_sites", "n_bins_run", "failed", "stopped", "halfw"):
            assert again[k] == summary[k], k
        np.testing.assert_array_equal(eng.sheets(), sheets)


def test_bad_input_is_refused():
    with Engine() as eng:
        with pytest.raises(EngineError):
            eng.simulate()  # no crystal
        with pytest.raises(EngineError):
            eng.read_cif(b"data_x\n_cell_length_a 3\n", source="broken")
        with pytest.raises(EngineError):
            eng.load_npz(b"not a file")


def test_dmin(eng):
    """The smallest spacing of the planes that count: the engine's choice, or given."""
    got = {}
    for solver in ("folded", "tiles"):
        for dmin in (0.0, 0.03, 0.05, 0.4):
            eng.read_cif(es.presets()["Ni"])
            eng.configure(halfw=30, solver=solver, dmin=dmin, marginal_coverage=0.01, self_check=True)
            r = eng.simulate()
            m = eng.meta()
            assert m["dmin"] == (dmin or None)
            used = float(m["bin_solvers"][0].split("dmin ")[1].split(" nm")[0])
            # (tiles keep enough beams to solve something, however large dmin is)
            assert used == pytest.approx(dmin) if dmin and (solver == "folded" or dmin < 0.04) else 0.01 < used < 0.06
            v = eng.sheets(raw=True)
            assert np.isfinite(v).all() and v.min() >= 0
            got[solver, dmin] = r["error"]
        # the self-check sees what is missing: its own patterns do not depend on dmin
        assert got[solver, 0.0] < 0.15 and got[solver, 0.05] > 1.5 * got[solver, 0.0] and got[solver, 0.4] > 0.9 * got[solver, 0.05]
    with pytest.raises(EngineError):
        eng.configure(dmin=0.001)
    eng.configure(dmin=0.0, solver="auto")
    with pytest.warns(UserWarning, match="leaves out lattice planes"):
        api._settings({"dmin": 0.05}, "x")
    assert api._settings({"dmin": None}, "x")["dmin"] == 0
