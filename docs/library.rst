Crystal library
===============

The library contains 54,462 inorganic crystals from the
`Crystallography Open Database <https://www.crystallography.net/cod/>`_ (COD), in 77,940 entries. In Python,
a COD number can be used in place of a CIF file.

.. code-block:: python

   import ebsdsim as es

   for c in es.search(elements=["Fe", "S"], only=True, density=(4.8, 5.2), b="room"):
       print(c["cod_id"], c["formula"], c["mineral"], c["symbol"], c["density"])

   mp = es.master_pattern_from_cif(9000594, voltage_kv=20.0)
   text = es.library_cif(9000594)          # the same entry as a CIF file

:func:`ebsdsim.search` filters by text, elements, density, atoms per cell, temperature, space group, and
crystal system.

Duplicate entries
-----------------

Many crystals have several COD entries from different authors and temperatures. Nickel has 102. A search
lists each crystal once, with a representative entry. The app shows the other entries when their number is
clicked, and Python returns them with ``same_as`` or ``every``:

.. code-block:: python

   ni = es.search("Ni")[0]                        # ni["entries"] is 102
   es.search(same_as=ni["cod_id"], limit=None)    # all of them
   es.search("Ni", every=True)                    # a search among all entries

Two entries are grouped as one crystal when they meet all of these conditions:

- same space group and elements, with atomic fractions that differ by at most 2%
- reduced cell edges within 4%, which allows for thermal expansion up to the melting point
- matching distances between neighboring atoms, which separates different structures

The representative entry has a typical cell, and measured B factors when available. When a filter excludes
it, for example by temperature, the best remaining entry is listed instead.

Debye-Waller factors
--------------------

Patterns depend on the Debye-Waller factors (B) of the atoms, which depend on temperature. The app marks
crystals whose B factors were not measured at room temperature (285 to 305 K).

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

ebsdsim uses 0.5 Å² where B was not measured.

902 entries are marked ``Atoms missing`` (``doubtful`` in Python) because their atoms do not account for the
reported density. Missing hydrogen is the most common cause. Measurements under pressure are also marked.

File format
-----------

``crystals.npz`` (13 MB) is a NumPy archive that loads with ``allow_pickle=False``:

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
     - COD number of the representative entry
   * - ``formula``, ``name``, ``mineral``
     - entry
     - text (UTF-8). Missing names are taken from other entries of the same crystal
   * - ``space_group``, ``setting``
     - entry
     - International Tables number, and row of the symmetry setting
   * - ``cell``
     - entry
     - a, b, c in Å and α, β, γ in degrees
   * - ``density``, ``density_from_atoms``
     - entry
     - g/cm³, as reported and as computed from the cell and its atoms
   * - ``temperature_K``, ``pressure_kPa``
     - entry
     - measurement conditions, NaN when not given
   * - ``b_measured``
     - entry
     - whether the B factors were measured
   * - ``atoms_in_cell``, ``atom_start``
     - entry
     - number of atoms in the cell, and first row of the entry in the per-atom arrays
   * - ``z``, ``xyz``, ``occupancy``, ``b_iso``
     - atom
     - atomic number, fractional coordinates, site occupancy, B in Å² (0: not given)
   * - ``setting_symbol``, ``setting_operations``
     - setting
     - Hermann-Mauguin symbol, and the operations as text (``x,y,z;-x,y+1/2,-z``)
   * - ``about``
     -
     - source, checksum, and units

``scripts/make_library.py`` builds the file from ``COD-Inorganics_20261102.zip``, a Match! reference database
of the inorganic COD entries. The SHA-256 checksum of the source is
``cb8ef133c8d37364d60515143a1911fb5ee7b33b4804cf56666114efd097ab5a``. The script changes two things:

- Atoms within 0.002 of a symmetry element are moved onto it, because the source rounds 1/3 to 0.333.
- 24 entries are removed: two without usable atoms, and 22 whose symmetry operations do not match their
  space group.

License and citation
--------------------

The COD dedicates its data to the public domain under
`CC0 1.0 <https://creativecommons.org/publicdomain/zero/1.0/>`_ and asks users to acknowledge the original authors
of the structures. The COD page of an entry names its authors and publication. References for the COD:

- S. Gražulis et al., J. Appl. Cryst. 42, 2009, 726, https://doi.org/10.1107/S0021889809016690
- S. Gražulis et al., Nucleic Acids Res. 40, 2012, D420, https://doi.org/10.1093/nar/gkr900
