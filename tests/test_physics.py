"""The physics of the engine (marked ``gpu``): the backscattered electrons, the intensity in single
directions, and how the options change a master pattern."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import ebsdsim as es
from ebsdsim.engine import Engine, EngineError

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def eng():
    with Engine() as e:
        yield e


def fresh(eng, name, **settings):
    """The engine with a preset crystal and every setting at its default but these."""
    from ebsdsim import api

    eng.read_cif(es.presets()[name])
    return eng.configure(**{**api._DEFAULTS, **settings})


# ── electrons ──


@pytest.mark.parametrize(("name", "back"), [("Ni", 0.59), ("Si", 0.50)])
def test_backscatter_yield(eng, name, back):
    e = fresh(eng, name).electrons()
    assert e["electrons_back"] == pytest.approx(back, rel=0.03)
    assert 0 < e["share_last2"] < e["electrons_back"]


def test_electrons_add_up(eng):
    """The direction map, the depth profiles and the energy bins all hold the same electrons."""
    e = fresh(eng, "GaN").electrons()
    n, G = e["electrons_back"], len(e["loss_ev"])
    assert e["exit"].shape == (G, 16, 24)
    assert e["cos_weight"].sum() == pytest.approx(1, abs=1e-4)
    assert (e["exit"] * e["cos_weight"][:, None]).sum() * 2 * np.pi / 24 == pytest.approx(n, rel=1e-3)
    for name, d in e["depth"].items():
        assert d["kind"] == name and d["density"].shape == (G, len(d["z_nm"]))
        # (about 1 % leave without a thermal collision)
        assert (0.98 if name == "thermal" else 0.997) * n < d["density"].sum() < 1.003 * n, name
        mean = (d["density"].sum(0) * d["z_nm"]).sum() / d["density"].sum()
        assert mean == pytest.approx(e["mean_depth_nm"][name], rel=1e-2), name
    assert sum(b["weight"] for b in e["bins"]) == pytest.approx(1, abs=1e-5)
    fine = e["bins"]
    wide = eng.configure(energy_binwidth_keV=2.0).electrons()["bins"]
    assert wide[0]["kv"] == 20 and wide[0]["kv_low"] == 18
    assert wide[0]["weight"] == pytest.approx(fine[0]["weight"] + fine[1]["weight"], rel=1e-4)


def test_depths_are_in_order(eng):
    e = fresh(eng, "Ni").electrons()
    m = e["mean_depth_nm"]
    assert 0 < m["elastic"] < m["thermal"] < m["turning"]
    for b in e["bins"][:5]:
        assert 0 < b["escape_nm"]["elastic"] < b["escape_nm"]["thermal_no_loss"] < b["escape_nm"]["thermal"]
        assert 0 < b["share_no_loss"] < 1


def test_way_out_without_a_loss(eng):
    """The mean way since the last thermal collision of the electrons that lost nothing after it, and their
    share: against a Monte Carlo calculation that follows each electron (48 million, bins of 1 keV)."""
    for name, kv, way, share in (
        ("Ni", 20, (9.10, 9.36, 9.05), (0.498, 0.399, 0.393)),
        ("GaN", 20, (13.95, 14.36, 13.79), (0.337, 0.232, 0.225)),
    ):
        bins = fresh(eng, name, voltage_kv=kv).electrons()["bins"][:3]
        assert [b["escape_nm"]["thermal_no_loss"] for b in bins] == pytest.approx(way, rel=0.07), name
        assert [b["share_no_loss"] for b in bins] == pytest.approx(share, rel=0.10), name


def test_tilt_and_band_gap(eng):
    """Head on, all azimuths are alike; tilted, more electrons come back, most of them forward.
    A band gap holds back small losses."""
    flat = fresh(eng, "Ni", sigma_deg=0.0).electrons()
    a = flat["exit"].sum(0)
    np.testing.assert_allclose(a, np.broadcast_to(a.mean(1, keepdims=True), a.shape), rtol=1e-4)
    tilted = fresh(eng, "Ni").electrons()
    assert tilted["electrons_back"] > 1.5 * flat["electrons_back"]
    b = tilted["exit"].sum((0, 1))
    assert b[0] > 2 * b[-1]
    path = [fresh(eng, "GaN", band_gap_ev=g).electrons()["mean_free_path_nm"]["loss"] for g in (0.0, 3.4)]
    assert path[0] < path[1] < 1.1 * path[0]


# (elements and voltages where the iteration at each energy once grew without end, in films)
@pytest.mark.parametrize(("z", "a", "kv", "tilt"), [(92, 4.95, 30.0, 0.0), (51, 4.0, 31.0, 0.0), (14, 3.42, 30.0, 60.0)])
def test_electrons_of_films_stay_finite(eng, z, a, kv, tilt):
    fresh(eng, "Ni", voltage_kv=kv, sigma_deg=tilt)
    eng.set_crystal({"space_group": 225, "cell": (a, a, a, 90, 90, 90), "sites": [{"z": z, "xyz": (0, 0, 0)}]})
    e = eng.electrons()
    for name, d in e["depth"].items():
        assert np.isfinite(d["density"]).all() and d["density"].min() > -2e-4, name
    assert e["depth"]["turning"]["density"].sum() == pytest.approx(e["electrons_back"], rel=3e-3)


# ── intensity in single directions ──


def _directions(n):
    d = np.random.default_rng(1).normal(size=(n, 3))
    return d / np.linalg.norm(d, axis=1, keepdims=True)


@pytest.mark.parametrize("solver", ["folded", "tiles"])
@pytest.mark.parametrize("name", ["Ni", "GaN"])
def test_light_has_the_crystals_symmetry(eng, name, solver):
    fresh(eng, name, solver=solver, halfw=8, energy_binwidth_keV=20.0, escape_nm=3.0).simulate()
    ops = es.MasterPattern.from_npz(eng.npz()).pg_operators
    assert len(ops) == {"Ni": 48, "GaN": 12}[name]
    d = _directions(12)
    x = eng.light(20.0, 6.0, np.concatenate([d @ o.T for o in ops])).reshape(len(ops), len(d), -1)
    assert x.min() > 0
    # (folded waves turn every direction into one sector first; tiles are placed as they come)
    close = {"folded": 1e-4, "tiles": 0.02}[solver]
    np.testing.assert_allclose(x, np.broadcast_to(x.mean(0), x.shape), rtol=close)
    # inversion is one of Ni's, not of GaN's
    back = np.abs(eng.light(20.0, 6.0, -d) / eng.light(20.0, 6.0, d) - 1).max()
    assert back < close if name == "Ni" else back > 0.1


def test_solvers_agree(eng):
    """Two solvers that share nothing but the crystal's potential."""
    d = _directions(200)
    a, b = (
        fresh(eng, "GaN", solver=s, level="accurate").light(20.0, 6.0, d).sum(1).astype(float)
        for s in ("folded", "tiles")
    )
    a, b = a / a.mean(), b / b.mean()
    assert np.sqrt(((a - b) ** 2).mean()) < 0.15 * a.std()


# threads and bytes of a workgroup, and subgroups: the RTX 5070 in a browser (half of what it has natively),
# many laptops, and the least that WebGPU guarantees
@pytest.mark.parametrize("card", [(1024, 32768, 1), (256, 32768, 1), (1024, 16384, 1), (256, 16384, 0)], ids=str)
def test_smaller_graphics_cards(eng, card):
    """The same light when the engine is held to less memory. (CoGd3Ni: its waves need a grid of 256 x 40.)"""
    from ebsdsim import api

    d = _directions(300)
    with Engine() as small:
        small._lib.es_limit(small._e, *card)
        for cod, nm in ((7234875, 4.5), (7234875, 2.5), (4320486, 4.6), (7234259, 1.6)):
            for solver in ("folded", "auto"):
                x = []
                for e in (eng, small):
                    e.read_cif(cod)
                    e.configure(**{**api._DEFAULTS, "solver": solver})
                    x.append(e.light(18.0, nm, d).sum(1).astype(float))
                a, b = x
                assert a.min() > 0 and b.min() > 0
                assert np.sqrt(((a - b) ** 2).mean()) < 0.03 * a.std(), (cod, nm, solver)


@pytest.mark.parametrize("name", ["Ni", "Si"])
def test_long_ways_out_stay_bounded(eng, name):
    """The atoms must not absorb more than the electron loses over all: waves between them would grow."""
    fresh(eng, name, solver="tiles", depth="thermal")
    for nm in (15.0, 80.0, 150.0):
        x = eng.light(20.0, nm, _directions(100)).sum(1)
        assert np.isfinite(x).all() and x.min() > 0 and x.max() < 5 * x.mean(), nm


def _square(q):
    """Directions of points of the equal-area square [-1, 1]²."""
    a = np.abs(q) * np.sqrt(np.pi / 2)
    x, y = a.max(-1), a.min(-1)
    r = 2 * x / np.pi * np.sqrt(np.pi - x * x)
    t = np.pi * y / (4 * np.maximum(x, 1e-9))
    h = np.stack([r * np.cos(t), r * np.sin(t)], -1)
    h = np.where((a[..., 0] < a[..., 1])[..., None], h[..., ::-1], h) * np.sign(q)
    return np.concatenate([h, 1 - 2 * x[..., None] ** 2 / np.pi], -1)


# heavy atoms, and atoms that hardly move, are the hard ones: BaTiO3 and CeB6 in the cold, YbCoGa5,
# InTbO3, a cage of indium around barium, Te12U7, As2Pt, YbB12
@pytest.mark.parametrize("cod, nm", [
    (9014645, 6.0), (2103133, 7.7), (4509345, 5.6), (7719436, 5.7), (4302555, 6.5), (1528375, 4.4), (5910039, 4.5), (2108722, 10.3),
])  # fmt: skip
def test_tiles_hold_for_hard_crystals(eng, cod, nm):
    """The fast level against the accurate one with a tile for every direction. (The folded beams' light
    was once counted twice, and these patterns were 0.3 to 3 times their contrast off.)"""
    from ebsdsim import api

    rng = np.random.default_rng(1)
    corner = rng.integers(-60, 60, (150, 1, 2)) * 8
    pixel = np.stack(np.meshgrid(range(8), range(8), indexing="ij"), -1).reshape(-1, 2)
    one = rng.integers(0, 64, 150)
    eng.read_cif(cod)
    eng.configure(**{**api._DEFAULTS, "solver": "tiles", "level": "accurate"})
    ref = eng.light(20.0, nm, _square((corner[:, 0] + pixel[one]) / 500)).sum(1).astype(float)
    eng.configure(level="fast")
    x = eng.light(20.0, nm, _square((corner + pixel) / 500), 64).sum(1).astype(float)
    x = x.reshape(150, 64)[np.arange(150), one]
    ref, x = ref / ref.mean(), x / x.mean()
    assert np.sqrt(((x - ref) ** 2).mean()) < 0.65 * ref.std()


def _around(u, side, rng):
    """The pixels of a tile (side x side, as fine as a pattern of 1001 x 1001) around each direction, which is
    one of them; and which."""
    a = np.cross(u, np.where(np.abs(u[:, :1]) < 0.7, [[1.0, 0, 0]], [[0, 1.0, 0]]))
    a /= np.linalg.norm(a, axis=1)[:, None]
    b = np.cross(u, a)
    at = rng.integers(0, side, (len(u), 2))
    i, j = np.meshgrid(range(side), range(side), indexing="ij")
    h = np.sqrt(np.pi / 2) / 500
    v = u[:, None] + h * ((i.ravel() - at[:, :1])[..., None] * a[:, None] + (j.ravel() - at[:, 1:])[..., None] * b[:, None])
    return v.reshape(-1, 3), at[:, 0] * side + at[:, 1]


EXACT = json.loads((Path(__file__).parent / "exact.json").read_text())

# how far off, over the pattern's contrast: in random directions, and in those that are hard (a zone axis is 3 to
# 9 times the contrast above the mean). About 1.4 times what was found.
LIMITS = {
    (4320486, "zone axes"): {"fast": (0.12, 0.35), "standard": (0.06, 0.14), "accurate": (0.06, 0.14)},  # Ni
    (4113931, "zone axes"): {"fast": (0.12, 0.75), "standard": (0.07, 0.20), "accurate": (0.07, 0.20)},  # Fe
    (7234259, "zone axes"): {"fast": (0.24, 0.62), "standard": (0.27, 0.44), "accurate": (0.24, 0.37)},  # GaN
    (2103133, "zone axes"): {"fast": (0.40, 1.30), "standard": (0.30, 0.78), "accurate": (0.24, 0.48)},  # CeB6, cold
    # Ir3Pa, thermal: too hard for these levels (a pattern would be computed finer)
    (1523575, "zone axes"): {"fast": (1.35, 2.50), "standard": (1.10, 1.80), "accurate": (0.97, 1.25)},
    (1523575, "waves that grew"): {"fast": (0.72, 1.30), "standard": (0.40, 0.87), "accurate": (0.35, 0.63)},
}


@pytest.mark.parametrize("level", ["fast", "standard", "accurate"])
@pytest.mark.parametrize("case", EXACT, ids=lambda c: f"{c['cod']}-{c['what'].replace(' ', '-')}")
def test_against_all_beams(eng, case, level):
    """Single directions integrated with all beams: on low-order zone axes and 0.1 to 2 degrees from them, in
    random directions, and in a heavy crystal where waves of the tiles once grew without end."""
    from ebsdsim import api

    u, y, hard = (np.array(case[k], float) for k in ("direction", "light", "hard"))
    rng = np.random.default_rng(2)
    eng.read_cif(case["cod"])
    eng.configure(**{**api._DEFAULTS, "level": level, "depth": case["depth"]})
    side = {"fast": 8, "standard": 4, "accurate": 2}[level]
    v, at = _around(u, side, rng)
    x = eng.light(case["kv"], case["escape_nm"], v, side**2).sum(1).astype(float).reshape(len(u), side**2)
    x = x[np.arange(len(u)), at]
    easy = hard == 0
    x, y = x / x[easy].mean(), y / y[easy].mean()
    off = np.abs(x - y) / y[easy].std()
    found = [np.sqrt((off[w] ** 2).mean()) for w in (easy, hard > 0)]
    assert found[0] < LIMITS[case["cod"], case["what"]][level][0]
    assert found[1] < LIMITS[case["cod"], case["what"]][level][1]


def test_no_wave_grows(eng):
    """Heavy atoms and a long way out: some directions are solved again, and none is lost or far too bright."""
    from ebsdsim import api

    for cod in (1523575, 1510461):  # Ir3Pa, Au2S
        eng.read_cif(cod)
        for level in ("fast", "standard"):
            eng.configure(**{**api._DEFAULTS, "level": level, "depth": "thermal", "self_check": False, "halfw": 250, "marginal_coverage": 0.01})
            assert eng.simulate()["failed"] == 0
            assert np.nanmax(eng.sheets()) < 10  # (over the contrast, from the mean)


def test_self_check(eng):
    """An easy crystal passes; a hard one is computed finer; both say how far off they are."""
    from ebsdsim import api

    run = {"halfw": 150, "marginal_coverage": 0.01}
    eng.read_cif(es.presets()["Si"])
    easy = eng.configure(**{**api._DEFAULTS, **run}).simulate()
    assert easy["computed_as"] == "standard" and easy["error"] == easy["level_error"] < 0.2
    assert 0 < easy["error_uncertainty"] < 0.15 and not easy["error_is_upper_bound"]
    eng.read_cif(9014645)  # BaTiO3 in the cold
    hard = eng.configure(**{**api._DEFAULTS, **run, "depth": "thermal"}).simulate()
    assert hard["computed_as"] in ("finer", "finest") and hard["error"] < 0.75 * hard["level_error"]
    assert "256 beams" in eng.meta()["bin_solvers"][0] and eng.meta()["level"] == "standard"
    # a coarse map is no harder than a fine one (its tiles once covered five times the angle)
    eng.read_cif(es.presets()["GaN"])
    small = eng.configure(**{**api._DEFAULTS, **run, "halfw": 100}).simulate()
    assert small["computed_as"] == "standard" and small["error"] < 0.15
    # folded waves are closer to the truth than what they are compared with
    eng.read_cif(es.presets()["Ni"])
    short = eng.configure(**{**api._DEFAULTS, **run}).simulate()
    assert short["error_is_upper_bound"] and short["computed_as"] == "standard" and short["error"] < 0.3
    off = eng.configure(self_check=False).simulate()
    assert off["error"] is None and off["computed_as"] is None


def test_sites_together_or_apart(eng):
    """The light of many atoms comes from one matrix when the sites are added up, and from each atom when they are
    kept apart: two ways to nearly the same pattern."""
    from ebsdsim import api

    eng.read_cif(9012767)  # a silicate with 24 sites, 142 atoms in the primitive cell
    v = {}
    for per_site in (False, True):
        eng.configure(**{**api._DEFAULTS, "halfw": 60, "level": "fast", "marginal_coverage": 0.01, "self_check": False, "per_site": per_site})
        s = eng.simulate()
        assert s["failed"] == 0 and s["n_sites"] == (24 if per_site else 1)
        v[per_site] = eng.sheets().astype(float)
    assert 0 < _apart(v[False], v[True]) < 0.12
    assert eng.sheets(site=3).shape == v[True].shape


# ── options ──


def _pattern(eng, **settings):
    base = dict(halfw=16, energy_binwidth_keV=4.0)
    summary = fresh(eng, "Ni", **{**base, **settings}).simulate()
    assert summary["failed"] == 0
    mp = es.MasterPattern.from_npz(eng.npz())
    v = mp.integrated.astype(float)
    return v / v.mean(), summary, mp.metadata


def _apart(a, b):
    """The rms difference of two patterns over the second one's contrast."""
    return np.sqrt(((a - b) ** 2).mean()) / b.std()


def test_level_and_voltage_change_the_pattern(eng):
    ref, _, _ = _pattern(eng, level="accurate")
    assert 0 < _apart(_pattern(eng, level="fast")[0], ref) < 0.15
    assert _apart(_pattern(eng, level="accurate", voltage_kv=10.0)[0], ref) > 0.1


def test_depth_changes_the_pattern(eng):
    """From the last collision that shook the atom the way out is longer, and the pattern another."""
    ref, _, meta = _pattern(eng)
    deep, _, meta_deep = _pattern(eng, depth="thermal")
    assert all(a > b for a, b in zip(meta_deep["bin_escape_nm"], meta["bin_escape_nm"], strict=False))
    assert _apart(deep, ref) > 0.1
    # without a loss after it, in between
    mid, _, meta_mid = _pattern(eng, depth="thermal_no_loss")
    assert meta_mid["depth"] == "thermal_no_loss"
    assert meta["bin_escape_nm"][0] < meta_mid["bin_escape_nm"][0] < meta_deep["bin_escape_nm"][0]
    assert 0.02 < _apart(mid, ref) < _apart(deep, ref)


def test_escape_length_by_hand(eng):
    _, _, meta = _pattern(eng, escape_nm=3.0)
    assert meta["escape_nm"] == 3.0 and set(meta["bin_escape_nm"]) == {3.0}


def test_which_bins_are_solved(eng):
    _, every, _ = _pattern(eng, relative_image_stop=0.0)
    assert every["n_bins_run"] == every["n_bins"] == 5 and not every["stopped"]
    _, stopped, _ = _pattern(eng, relative_image_stop=0.5)
    assert stopped["stopped"] and stopped["n_bins_run"] < 5 and stopped["last_change"] < 0.5
    _, half, meta = _pattern(eng, marginal_coverage=0.5)
    assert half["n_bins"] < 5 and meta["n_mc_bins"] == 5


def e_n(a, b):
    """The rms difference of two patterns over their contrast."""
    return np.sqrt(max(0.0, 2 - 2 * np.corrcoef(a, b)[0, 1]))


def test_work_that_the_system_stops():
    """A submission that macOS stops, because it took too long, counts as done and leaves nothing. The engine notices, whichever
    it is, and computes it again: the electrons, the self-check, the pattern, the sheets."""
    def run(lost):
        with Engine() as e:
            if lost:
                e._lib.es_lose(e._e, lost)
            s = fresh(e, "GaN", halfw=30, marginal_coverage=0.4).simulate()
            assert s["failed"] == 0
            return e.sheets(raw=True).astype(float).ravel()

    want = run(0)
    for lost in (1, 2, 4, 7, 11, 16, 22, 29):
        assert e_n(run(lost), want) < 0.02, lost


def test_a_card_that_drops_work(eng):
    """Apple GPUs do not run a kernel with more threads than its registers allow, and say nothing: the light is zero.
    The engine notices, also where another solver gives a part of the light, and goes on with small kernels."""
    d = _directions(200)
    for name, nm in (("Ni", 10.0), ("GaN", 6.0)):  # tiles alone, and with folded waves near the surface
        want = fresh(eng, name, solver="tiles").light(20.0, nm, d).sum(1)
        with Engine() as faulty:
            faulty._lib.es_limit(faulty._e, 1024, 32768, 2)
            got = fresh(faulty, name, solver="tiles").light(20.0, nm, d).sum(1)
        assert got.min() > 0 and np.sqrt(((got - want) ** 2).mean()) < 0.03 * want.std()
    pattern, seen = {}, []
    for bad in (1, 2):
        with Engine() as e:
            e._lib.es_limit(e._e, 1024, 32768, bad)
            s = fresh(e, "GaN", halfw=40, marginal_coverage=0.5).simulate(progress=seen.append if bad == 2 else None)
            assert s["failed"] == 0 and s["error"] < 0.2
            pattern[bad] = e.sheets(raw=True).astype(float).ravel()
    assert e_n(pattern[1], pattern[2]) < 0.03
    assert sum("without light" in x.get("text", "") for x in seen) == 1


def test_highest_level(eng):
    """All beams, one direction at a time: near the other solvers where these are good, nearer the more products it gets
    (which is what the self-check measures), the same with sites apart, and it can be stopped within an energy bin."""
    v, seen = {}, []
    for level in ("accurate", "highest"):
        fresh(eng, "GaN", level=level, halfw=24, marginal_coverage=0.01, per_site=True)
        s = eng.simulate(progress=seen.append)
        v[level] = eng.sheets(raw=True).astype(float).ravel()
        assert s["failed"] == 0 and np.isfinite(v[level]).all() and v[level].min() > 0
    assert 0 < e_n(v["accurate"], v["highest"]) < 0.15
    assert s["error"] < 0.1 and s["computed_as"] in ("highest", "beyond")
    how = eng.meta()["bin_solvers"][0]
    assert how.startswith("all beams, ") and " products, dmin 0.0" in how
    assert sum(x.get("kind") == "progress" for x in seen) > 5
    sites = [eng.sheets(site=i, raw=True).astype(float).ravel() for i in (0, 1)]
    whole = np.linalg.lstsq(np.stack(sites, 1), v["highest"], rcond=None)
    assert np.abs(np.stack(sites, 1) @ whole[0] - v["highest"]).max() < 1e-3 * v["highest"].mean()
    # a cell too long for all beams: tiles, and an error that is not taken from a comparison with themselves
    eng.read_cif(es.library_cif(1000343).encode(), source="1000343")
    eng.configure(level="highest", halfw=8, marginal_coverage=0.01)
    s = eng.simulate()
    assert eng.meta()["bin_solvers"][0].startswith("tiles, 256 beams") and s["error"] > 0.01 and s["error_uncertainty"] > 0.01
    fresh(eng, "GaN", level="highest", halfw=60, marginal_coverage=0.01)
    calls = []
    def stop(ev):
        calls.append(ev)
        if ev.get("kind") == "progress":
            eng.cancel()
    with pytest.raises(EngineError):
        eng.simulate(progress=stop)
    assert sum(x.get("kind") == "progress" for x in calls) < 60
