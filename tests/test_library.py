"""The crystal library: its file, the search, and its entries as CIF files. No GPU."""

from __future__ import annotations

import numpy as np
import pytest

import ebsdsim as es


@pytest.fixture(scope="module")
def table():
    with np.load(es.library_path(), allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def test_file_is_plain_arrays(table):
    n, atoms = len(table["cod_id"]), len(table["z"])
    assert n > 70_000 and len(np.unique(table["cod_id"])) == n
    for k in ("formula", "space_group", "setting", "density", "temperature_K", "b_measured"):
        assert table[k].shape == (n,), k
    assert table["cell"].shape == (n, 6) and table["xyz"].shape == (atoms, 3)
    assert table["atom_start"][0] == 0 and table["atom_start"][-1] == atoms
    # where B was not measured it is left out
    first = table["b_iso"][table["atom_start"][:-1]]
    assert (first[~table["b_measured"]] == 0).all()


def test_text_and_formula():
    assert es.search("2104737")[0]["formula"] == "Si"
    assert es.search("pyrite")[0]["mineral"] == "Pyrite"
    first = [es.search(t)[0]["cod_id"] for t in ("FeS2", "S2 Fe", "Fe2S4")]
    assert first[0] == first[1] == first[2]
    # an entry that is the thing itself comes before one that has it in its name
    assert es.search("Ni")[0]["formula"] == "Ni"


def test_one_row_for_a_crystal(table):
    # the entries of a crystal share its space group, and nearly its cell and density
    place = {c: i for i, c in enumerate(table["cod_id"])}
    first = np.array([place[c] for c in table["same_as"]])
    assert (first[first] == first).all()
    assert (table["space_group"][first] == table["space_group"]).all()
    assert 50_000 < len(np.unique(first)) < 60_000
    ni = [x for x in es.search("Ni", limit=20) if x["formula"] == "Ni"]
    assert [x["space_group"] for x in ni] == [225, 194]
    assert ni[0]["cod_id"] == es.presets()["Ni"] and ni[0]["entries"] > 90
    every = es.search(same_as=ni[0]["cod_id"], limit=None)
    assert len(every) == ni[0]["entries"] and every[0]["cod_id"] == ni[0]["cod_id"]
    assert all(abs(x["cell"][0] / 3.524 - 1) < 0.04 for x in every)
    assert len([x for x in es.search("Ni", every=True, limit=200) if x["formula"] == "Ni"]) == 101
    # what has nickel comes before what is called nitrate
    assert all("Ni" in x["formula"].replace("0", " ") for x in es.search("Ni", limit=300))
    # different structures of one composition stay apart
    assert {"Rutile", "Anatase", "Brookite"} <= {x["mineral"] for x in es.search("TiO2", limit=6)}
    # any entry is found by its number, and one that fits the filters stands for its crystal
    assert es.search("9012977")[0]["cod_id"] == 9012977
    hot = es.search("Ni", temperature=(600, 700), limit=1)[0]
    assert hot["same_as"] == ni[0]["cod_id"] and 600 <= hot["temperature_K"] <= 700


def test_presets_stand_for_their_crystals():
    for name, cod in es.presets().items():
        assert es.search(str(cod))[0]["same_as"] == cod, name


def test_filters():
    r = es.search(elements=["Fe", 16], only=True, density=(4.5, 5.5), limit=None)
    assert r and all(4.5 <= x["density"] <= 5.5 for x in r)
    assert all(set("".join(ch for ch in x["formula"] if ch.isalpha() or ch == " ").split()) == {"Fe", "S"} for x in r)
    r = es.search(elements=["O"], without=["H", "Si"], system="cubic", atoms=(1, 10), b="room", limit=None)
    assert r and all(x["system"] == "cubic" and x["atoms"] <= 10 and x["b"] == "room" for x in r)
    assert all(285 <= x["temperature_K"] <= 305 for x in r)
    r = es.search(space_group=186, sort="density", descending=True, limit=20)
    assert [x["density"] for x in r] == sorted((x["density"] for x in r), reverse=True)
    assert all(x["space_group"] == 186 for x in r)


def test_refusals():
    with pytest.raises(ValueError):
        es.search(elements=["Xx"])
    with pytest.raises(ValueError):
        es.search(system="round")
    with pytest.raises(KeyError):
        es.library_cif(5)


def test_entry_as_cif(table):
    text = es.library_cif(es.presets()["GaN"])
    assert "_space_group_IT_number 186" in text and "x-y,x,z+1/2" in text
    cold = es.search(temperature=(90, 110), b="measured", limit=1)[0]
    assert cold["b"] == "other"
    assert f"_diffrn_ambient_temperature {cold['temperature_K']:g}" in es.library_cif(cold["cod_id"])
    # no measured B: a question mark, which the reader takes as "not given"
    none = int(table["cod_id"][~table["b_measured"]][0])
    assert es.library_cif(none).rstrip().endswith("?")
