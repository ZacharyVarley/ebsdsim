Crystal library
===============

ebsdsim comes with 54,462 inorganic crystals of the
`Crystallography Open Database <https://www.crystallography.net/cod/>`_ (COD), in 77,940 entries. Every
one is a preset: the web app searches them, and in Python a COD number stands in for a CIF file.

.. code-block:: python

   import ebsdsim as es

   for c in es.search(elements=["Fe", "S"], only=True, density=(4.8, 5.2), b="room"):
       print(c["cod_id"], c["formula"], c["mineral"], c["symbol"], c["density"])

   mp = es.master_pattern_from_cif(9000594, voltage_kv=20.0)
   text = es.library_cif(9000594)          # the same entry as a CIF file

:func:`ebsdsim.search` takes words, elements, density, atoms per cell, temperature, space group and
crystal system.

One row for a crystal
---------------------

Many crystals are in the COD more than once: nickel 102 times, at different temperatures and by different
authors. A search lists each crystal once, with the entry that stands for it. The others are a click on
their number away, or:

.. code-block:: python

   ni = es.search("Ni")[0]                        # ni["entries"] is 102
   es.search(same_as=ni["cod_id"], limit=None)    # all of them
   es.search("Ni", every=True)                    # a search among all entries

Two entries are the same crystal when all of this holds:

- the same space group and elements, and no element's share of the atoms differs by more than 2 % of all atoms
- the edges of the reduced cells agree within 4 % (heating up to the melting point stays within that)
- the distances between neighboring atoms agree, so that different structures stay apart

The entry that stands for a crystal has a typical cell, and measured B factors if there are any. When a
search leaves it out, for example by temperature, the best of those that fit takes its place.

Debye-Waller factors
--------------------

A pattern depends on the atoms' Debye-Waller factors (B), and B depends on the temperature. The
app marks every crystal whose B factors are not from room temperature (285 to 305 K).

.. list-table::
   :header-rows: 1

   * - B factors
     - Entries
     - Mark in the app
     - ``b`` in :func:`ebsdsim.search`
   * - measured at 285 to 305 K
     - 14,083
     - ``B at 298 K``, gray
     - ``"room"``
   * - measured at another temperature
     - 9,796
     - ``B at 100 K``, orange
     - ``"other"``
   * - measured, temperature not given
     - 12,738
     - ``T not given``, gray
     - ``"unknown"``
   * - not measured
     - 41,323
     - ``B assumed``, orange
     - ``"none"``

Where B was not measured, ebsdsim takes 0.5 Å².

902 entries are marked ``Atoms missing`` (``doubtful`` in Python): their atoms do not add up to the
density, most often because hydrogen was left out. A measurement under pressure is marked as well.

The file
--------

``crystals.npz`` (13 MB) is a plain NumPy archive. It holds arrays only and no code, and opens with
``allow_pickle=False``:

.. code-block:: python

   import numpy as np

   lib = np.load(es.library_path(), allow_pickle=False)
   i = np.flatnonzero(lib["cod_id"] == 9000594)[0]
   atoms = slice(lib["atom_start"][i], lib["atom_start"][i + 1])
   print(lib["formula"][i], lib["cell"][i], lib["z"][atoms], lib["xyz"][atoms], lib["b_iso"][atoms])

.. list-table::
   :header-rows: 1

   * - Array
     - Per
     - Meaning
   * - ``cod_id``
     - entry
     - COD number; the entry is at ``https://www.crystallography.net/cod/<number>.html``
   * - ``same_as``
     - entry
     - COD number of the entry that stands for the same crystal
   * - ``formula``, ``name``, ``mineral``
     - entry
     - text (UTF-8). A name that the source does not give is that of the crystal's other entries
   * - ``space_group``, ``setting``
     - entry
     - International Tables number, and the row of the setting's symmetry
   * - ``cell``
     - entry
     - a, b, c in Å and α, β, γ in degrees
   * - ``density``, ``density_from_atoms``
     - entry
     - g/cm³: the source's, and computed from the cell and the atoms listed
   * - ``temperature_K``, ``pressure_kPa``
     - entry
     - of the measurement, NaN where not given
   * - ``b_measured``
     - entry
     - whether the B factors were measured
   * - ``atoms_in_cell``, ``atom_start``
     - entry
     - atoms in the cell; the entry's first row in the arrays per atom
   * - ``z``, ``xyz``, ``occupancy``, ``b_iso``
     - atom
     - atomic number, fractions of the cell, share of the site, B in Å² (0: not given)
   * - ``setting_symbol``, ``setting_operations``
     - setting
     - Hermann-Mauguin symbol, and the operations as text (``x,y,z;-x,y+1/2,-z``)
   * - ``about``
     -
     - the source, its checksum and the units

``scripts/make_library.py`` makes the file from ``COD-Inorganics_20261102.zip``, the COD's inorganic
entries as a reference database of the program Match!. The checksum of the source (SHA-256) is
``cb8ef133c8d37364d60515143a1911fb5ee7b33b4804cf56666114efd097ab5a``. The script changes two things:

- An atom within 0.002 of a symmetry element is put exactly on it, because the source rounds 1/3 to 0.333.
- 24 entries are left out: two without usable atoms, and 22 whose symmetry operations are not those of
  their space group in a cell that ebsdsim reads.
