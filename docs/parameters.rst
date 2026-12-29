Simulation parameters
=====================

All parameters below are keyword arguments of :func:`~ebsdsim.master_pattern` and
:func:`~ebsdsim.master_pattern_from_cif`, and settings of :meth:`ebsdsim.Engine.configure`
and of the web app, under the same names.

Accuracy and size
-----------------

+---------------+----------------+--------------------------------------------------------+
| Parameter     | Default        | Role                                                   |
+===============+================+========================================================+
| ``level``     | ``"standard"`` | How much work goes into a direction: ``"fast"``,       |
|               |                | ``"standard"``, ``"accurate"`` or ``"highest"``:       |
|               |                | closer to the full answer                              |
+---------------+----------------+--------------------------------------------------------+
| ``halfw``     | ``500``        | Lambert half-width, 8 to 2000. The side is             |
|               |                | ``1 + 2 * halfw``: 1001 at the default                 |
+---------------+----------------+--------------------------------------------------------+
| ``solver``    | ``"auto"``     | ``"folded"``, ``"tiles"``, or ``"auto"``: the one that |
|               |                | suits each energy bin (see below)                      |
+---------------+----------------+--------------------------------------------------------+
| ``dmin``      | ``0``          | Smallest spacing of the lattice planes, nm. 0:         |
|               |                | chosen for each crystal                                |
+---------------+----------------+--------------------------------------------------------+
| ``self_check``| ``True``       | Measure the error first, and compute finer when it is  |
|               |                | too large (see below)                                  |
+---------------+----------------+--------------------------------------------------------+
| ``per_site``  | ``False``      | Keep the pattern of every atom site too, not only of   |
|               |                | all of them together (see below)                       |
+---------------+----------------+--------------------------------------------------------+
| ``verbosity`` | ``0``          | 0 silent, 1 progress, 2 progress and the engine's log  |
+---------------+----------------+--------------------------------------------------------+

Measured at 20 kV on an RTX 5070:

.. list-table::
   :header-rows: 1

   * - ``level``
     - Error, median (worst) of ten crystals
     - Time per direction and energy bin
     - 1001 x 1001 master of Ni
     - of GaN
   * - ``"fast"``
     - 13% (33%)
     - 1.0 µs
     - 0.2 s
     - 1.3 s
   * - ``"standard"``
     - 9% (23%)
     - 1.8 µs
     - 0.5 s
     - 3.1 s
   * - ``"accurate"``
     - 7% (17%)
     - 6.3 µs
     - 0.7 s
     - 14 s
   * - ``"highest"``
     - 4% (9%)
     - 0.8 to 3 ms
     - 6 minutes
     - 1.7 hours

The error is the rms difference from the full solution, divided by the pattern's contrast. It is the
error of the diffraction alone. The full solution is the wave equation, integrated with all beams that
still change the answer, for the same way out of the crystal. The worst case is a garnet. At 10 kV its
error is 67%, 41% and 24% at the three levels (3, 6 and 14 µs).

The highest level
-----------------

``level="highest"`` solves every direction by itself, with all beams, and adds none by perturbation. The wave in the
crystal is a combination of 96 vectors, each made from the one before by a product with the crystal's potential, so
that more of them always bring it closer to the full solution. It is for references: to see how good a faster pattern
is, or where the last few percent matter. Against patterns integrated with all beams its error is 4.5, 3.6 and 4.1 % at
20, 10 and 5 kV (medians of eight crystals; 9 % at worst), where the best of the other levels has 6.6, 7.9 and 10.6 %.

It takes 0.8 ms a direction for nickel, 2 to 3 ms for cells of 10 to 20 thousand beams, and 11 to 32 ms for 50 to 120
thousand, on an RTX 5070 (times for nickel and gallium nitride in the table are for 1001 x 1001, reckoned from smaller
ones). A typical crystal of the library has 50 thousand. So start with a small ``halfw``.

Its self-check compares with 126 vectors and adds what the planes beyond the last beam would do. For most crystals those
planes are most of the error, and a smaller ``dmin`` brings it down, for more time. When the 126 vectors differ by more
than 5 %, they are used, and the error is given as a bound. That was so for 7 of 30 random crystals, at worst 23 % for a
compound of gold. Cells with an axis longer than about 2 nm are too large for this way: tiles with 256 beams take over,
and the self-check compares them as at the other levels.

The self-check
--------------

The levels were made with some ten crystals. Others are harder: those with heavy atoms that hardly move (B
below about 0.2 Å², as in the cold), and all with a long way out. So after a pattern's first energy bin, 512 of its
directions are computed as the level does it, and again without any sharing between directions, with more beams.
When the two are more than 30, 20 or 15 % apart (``"fast"``, ``"standard"``, ``"accurate"``), the next finer way
is tried: the next level, and after ``"accurate"`` two with 256 beams, at about 5 and 10 µs a direction (in cells
of more than 0.7 nm³ only the first of them). The check takes 0.05 to 0.15 s, and some seconds in cells of
hundreds of atoms.

The way it is compared with is not the full solution. It is done twice, differently, and how far the two are
apart says how sure the error is. A pattern that may still be wrong gives a ``RuntimeWarning``, and an orange mark
in the app. Random crystals of the library at 20 kV that are computed with tiles:

.. list-table::
   :header-rows: 1

   * - ``depth``, ``level``
     - Crystals
     - Computed finer
     - Median error, before and after
     - 9 of 10 below
     - Over 50 %, before and after
     - Of these without a warning
   * - ``"elastic"``, ``"fast"``
     - 122
     - 19
     - 18 %, 18 %
     - 32 %, 26 %
     - 1, 1
     - none
   * - ``"elastic"``, ``"standard"``
     - 78
     - 9
     - 10 %, 10 %
     - 20 %, 17 %
     - none
     -
   * - ``"thermal"``, ``"fast"``
     - 31
     - 25
     - 54 %, 26 %
     - 87 %, 44 %
     - 16, 2
     - none
   * - ``"thermal"``, ``"standard"``
     - 46
     - 38
     - 34 %, 18 %
     - 76 %, 53 %
     - 9, 5
     - none

- **Time.** With ``depth="elastic"`` one crystal in seven takes longer, 2 to 10 times. With ``depth="thermal"``
  most do, about 5 times.
- **How true the number is.** Against the full solution: for ordinary crystals right, or up to twice too large.
  For hard ones it can be too small: 27 % for a true 40 % (BaTiO\ :sub:`3` in the cold), 21 % for a true 41 % (a
  garnet at 10 kV).
- **Folded waves** are closer to the full solution than what they are compared with. Their error is an upper
  bound ("at most"), and they are not computed finer.

:meth:`ebsdsim.Engine.simulate` returns the numbers (``error``, ``error_uncertainty``, ``level_error``,
``computed_as``). The file does not have them; its ``bin_solvers`` say how each bin was computed.
``self_check=False`` switches it off.

Large cells
-----------

There is no limit to the number of atoms or sites. A pattern of a cell with 13,188 atoms was computed. The work for a direction grows with the
cell: at ``level="standard"``, on an RTX 5070, about 4 µs at 72 atoms in the primitive cell, 5 µs at 114, 12 µs at 312 and 30 µs at 1636.
Large cells are also harder. Against the full solution, six of 54 to 344 atoms at 20 kV were 14 to 33 % off (part of
that is the reference's own cutoff). Beams that do not fit the engine's tables are counted into the error that the self-check gives.

``per_site=True`` keeps the pattern of every atom site too, as the axis ``S`` of ``data`` and of the file. It takes as
many times the space, and in large cells several times the time. What would not fit the file or memory is refused at once.

Pixels
------

Only the crystal's own sector of directions is computed. For cubic crystals, the parts of the
square away from its middle are filled by interpolation when a file is read. Lines narrower than a pixel
are lost there. The error this adds at ``halfw=500`` is 7% for nickel and 25% for silicon; at
``halfw=1000`` it is 3% and 13%, for four times the time.

Beam and sample
---------------

+-------------------------+---------------+-------------------------------------------------------+
| Parameter               | Default       | Role                                                  |
+=========================+===============+=======================================================+
| ``voltage_kv``          | ``20.0``      | Beam energy, 2 to 32 kV                               |
+-------------------------+---------------+-------------------------------------------------------+
| ``sigma_deg``           | ``70.0``      | Sample tilt, 0 to 80 degrees                          |
+-------------------------+---------------+-------------------------------------------------------+
| ``band_gap_ev``         | ``0.0``       | Band gap of an insulator, eV (0: none, or not known). |
|                         |               | It holds back the small energy losses                 |
+-------------------------+---------------+-------------------------------------------------------+
| ``energy_binwidth_keV`` | ``1.0``       | Width of the energy bins, keV. Each bin is solved at  |
|                         |               | its own voltage and weighted by its share of the      |
|                         |               | electrons                                             |
+-------------------------+---------------+-------------------------------------------------------+
| ``relative_image_stop`` | ``0.01``      | Bins are solved from the least loss up, until one     |
|                         |               | changes the pattern by less than this, relatively     |
|                         |               | (0: every bin)                                        |
+-------------------------+---------------+-------------------------------------------------------+
| ``marginal_coverage``   | ``1.0``       | Share of the electrons whose bins are simulated at    |
|                         |               | all, from the least loss down. The bins kept are      |
|                         |               | reweighted                                            |
+-------------------------+---------------+-------------------------------------------------------+
| ``depth``               | ``"elastic"`` | Where the electrons' way out of the crystal starts:   |
|                         |               | at their last elastic collision, or at the last one   |
|                         |               | that shook the atom, for those without an energy loss |
|                         |               | after it (``"thermal_no_loss"``) or for all           |
|                         |               | (``"thermal"``). See `Where the way out starts`_      |
+-------------------------+---------------+-------------------------------------------------------+
| ``escape_nm``           | ``0.0``       | The mean way out, nm, for every bin (0: from the      |
|                         |               | transport equation, for each bin)                     |
+-------------------------+---------------+-------------------------------------------------------+

The electrons
-------------

The transport equation gives the electrons that leave the sample: how many, with how much energy, in
which direction and from which depth. It is solved directly on the GPU, without random numbers.
Everything in it is computed from the atoms, and nothing is fitted to measurements. One constant, the
strength of exchange in the atoms' potential, is set to give the sizes of argon, krypton and xenon
from Hartree-Fock theory.

- Elastic collisions: scattering of a relativistic electron by the potential of each atom.
- Energy losses: what each atom absorbs, with all atoms and the free electrons in one common field.
  The mean free path between losses is a result.

The share of electrons that comes back agrees with published measurements to 0.009 (median of 695 values,
39 materials, beam straight down) and to 0.028 on tilted samples (115 values, 11 materials). The electrons
take about 0.1 s.

The mean way out is measured along the exit direction, not straight up, so it is longer than the
mean depth.

Where the way out starts
------------------------

All that the diffraction takes from the electrons is how many there are in each energy bin and one length: their
mean way out. ``depth`` chooses where that way starts.

.. list-table::
   :header-rows: 1

   * - ``depth``
     - The way out starts at
     - Ni, 20 kV
     - GaN, 20 kV
     - Si, 15 kV
     - Against ``"elastic"``
   * - ``"elastic"`` (default)
     - the last elastic collision of any kind
     - 4.6 nm
     - 7.6 nm
     - 12 nm
     -
   * - ``"thermal_no_loss"``
     - the last collision that shook the atom, for electrons that lost no energy after it
     - 8.8 nm
     - 14 nm
     - 16 nm
     - 1.5 times (0.9 to 2.1)
   * - ``"thermal"``
     - the same collision, for all electrons
     - 17 nm
     - 34 nm
     - 51 nm
     - 3.5 times (2 to 4)

The last column is the median of 620 random crystals of the library at 10 to 30 kV, and the range of nine in ten.

- **Elastic** is the usual choice. EMsoft and the work around it take the last scattering event (Callahan and
  De Graef, Microsc. Microanal. 19, 2013, 1255). It is a convention. Most elastic collisions turn an
  electron by a degree or two and keep the wave's phase. They belong to the diffraction, which is computed on top.
- **Thermal, no loss** follows the argument of Vos and Winkelmann (New J. Phys. 21, 2019, 123018): a source of
  the pattern is a collision with recoil, which fixes the electron at an atom and ends the phase, and energy losses after it
  wash the pattern out. Simulations by Winkelmann, Britton and Nolze (Phys. Rev. B 99, 2019, 064115) take source
  depths of about the mean free path between losses.
  Nothing is fitted here: the collision counts with the probability 1 − exp(−2 B s²), and the losses with their mean free path.
  It is a strict limit, since measurements show that some contrast survives the first few losses.
- **Thermal** alone leaves the losses out. That is longer than published work supports.

We know of no comparison with measured patterns that decides between them. So the default stays with the usual choice,
and the other two give a ``UserWarning``. The choice matters more than the
solver's error: against ``"elastic"`` a pattern changes by 14 to 35 % of its contrast with ``"thermal_no_loss"``, and by 67 to 84 % with
``"thermal"`` (Ni, GaN and CeB\ :sub:`6` at 20 kV, Si at 15 kV). After the self-check ``"thermal_no_loss"`` is about as exact as
``"elastic"`` (16 % against 15 %, median of 23 random crystals at 20 kV) and takes 1.5 times as long. With ``"thermal"`` about one pattern
in ten stays wrong.

The diffraction
---------------

For each energy bin the intensity from all atoms is solved in all directions of the point group's
fundamental sector. The crystal's potential comes from the electron scattering factors of
Weickenmeier and Kohl (Acta Cryst. A47, 1991, 590) and the Debye-Waller factor of every site.

The atoms absorb the wave in two ways: by thermal scattering, and by losses to their core levels.
With ``depth="thermal"`` only the first counts, because an electron that has lost energy still comes
back. In all cases the atoms' absorption is limited to 98% of the whole, which the mean way out sets.

**Folded waves**, for short ways out. The wave of one emitter flies up through the lattice planes. All
exit directions that differ by a reciprocal lattice vector of the plane are solved at once, by
fast Fourier transforms.

**Tiles**, for long ways out. Neighboring directions share one set of about 100 to 200 strong beams.
The other beams are added by perturbation. The light starts at 7 to 25 points in the space that each atom
covers by its thermal motion; their number is chosen for every element and B factor. In a cell of many atoms the
light of most of them comes from one matrix instead, whose size does not depend on their number; the few that give much of
the light keep their points. (Not with ``per_site``, which needs every site by itself.) A cell of more than 1.2 nm³ gets more near beams,
1000 for each nm³, up to about 10,000.

Single directions can fail in a tile. A beam that meets its Bragg condition in a few pixels only may not be among
the tile's beams. With heavy atoms and a long way out such a pixel comes out far too bright, or its wave grows
without end. Both are noticed: no wave may gain electrons, and no pixel may differ from the median of its
neighbors by more than 2.5 times the pattern's contrast. These directions are solved again: the tile of a growing
wave with less of the absorption that makes it grow, a pixel that sticks out alone with 256 beams. Of all solutions
the one that fits the neighbors best stays, so a real peak is kept. With the default depth that is about 1 direction
in 5,000. With ``depth="thermal"`` and heavy atoms it is 2 to 28 %, and the pattern takes 15 to 50 % longer, at
``level="fast"`` up to 80 %.

The error is largest on low-order zone axes, where the pattern is 4 to 9 times its contrast above the mean. At
``level="standard"`` and 20 kV it is 0.15 to 0.4 times the contrast there for nickel, iron and gallium nitride, and
1.3 times for CeB\ :sub:`6` at 100 K (0.4 half a degree away from the axis).

``solver="auto"`` picks by the way out: folded waves when it is short, tiles when it is long. Force one
of them only to compare the two; folded waves are not made for long ways out. The metadata says which
solver each bin used (``bin_solvers``) and the way out it was given (``bin_escape_nm``).

``dmin`` is the smallest spacing of the lattice planes that count, in nm. By default (``0``) it is chosen for each
crystal and energy bin, so that the planes left out move the pattern by a few percent of its contrast at most: typically
0.02 to 0.03 nm, less for atoms that hardly move. ``bin_solvers`` says what it was, and how many beams that made. A
larger one saves little time, because the beams far out are only added up, and costs much: at 0.05 nm, the default of
ebsdsim 0.2, nickel, gallium nitride and chromium oxide are 20 to 30 % of the contrast off, and there is a warning. The
self-check does not use the ``dmin`` given, so its error counts the planes that are missing.

What is left out
----------------

- Bremsstrahlung. It changes the number of electrons that come back by less than 0.2%.
- The sample is flat and uniform: no surface roughness, no coating, no texture.

Options from 0.2
----------------

Scripts written for ebsdsim 0.2 still run. Options without a counterpart are ignored, with one
:class:`~ebsdsim.LegacyOptionWarning` at the line of the call that names them: ``rank``,
``omega_deg``, ``chunk_size``, ``exact_slow_cpu``, ``mc_backend``, ``n_trajectories``,
``mc_auto_stop``, ``mc_relative_tol``, ``mc_min_trajectories``, ``mc_max_trajectories``,
``bethe_c_strong``, ``bethe_c_weak``, ``bethe_c_cutoff``, ``dbdiff_sg_cutoff``, and the ``solver`` names
``"galerkin"``, ``"smith"``, ``"lu_smith"`` and ``"smith_iterative"``. To silence the warning::

   import warnings, ebsdsim
   warnings.simplefilter("ignore", ebsdsim.LegacyOptionWarning)

Display scaling
---------------

Patterns are raw intensities. :meth:`~ebsdsim.MasterPattern.lambert_data` scales them, with
``normalize="minmax"`` or ``normalize="robust"``.

Crystals
--------

A crystal is a CIF file, an entry of the :doc:`library <library>`, or a cell and its atoms.

A CIF is read into the International Tables' standard setting (the groups with two origins in
origin choice 2); a file whose symmetry disagrees with itself is refused, with the reason. An atom within 0.002 of a symmetry element is put exactly on it, because files
round 1/3 to 0.333.

When ``b_iso`` is omitted on an :class:`~ebsdsim.Atom`, or a CIF gives no (or a zero)
``_atom_site_B_iso_or_equiv`` / ``_atom_site_U_iso_or_equiv``, ebsdsim takes **0.5 Å²**
(stored as 0.005 nm²). Give it per site when better values are known:

.. code-block:: python

   es.Atom("Ga", x=1/3, y=2/3, z=0.0, b_iso=0.45)

Saved ``.npz`` layout
---------------------

+------------------------+------------------------------------------------------+
| Array                  | Meaning                                              |
+========================+======================================================+
| ``fundamental_sector`` | Raw intensities of the fundamental sector            |
|                        | ``(E, S, n_k)``                                      |
+------------------------+------------------------------------------------------+
| ``fundamental_kij``    | Lambert indices per direction                        |
+------------------------+------------------------------------------------------+
| ``fundamental_khat``   | Unit vector per direction                            |
+------------------------+------------------------------------------------------+
| ``pg_operators``       | The point group's rotation matrices                  |
+------------------------+------------------------------------------------------+
| ``fs_normals``         | The fundamental sector's bounding normals            |
+------------------------+------------------------------------------------------+
| ``bin_voltages_kv``    | Each energy bin's voltage                            |
+------------------------+------------------------------------------------------+
| ``bin_weights``        | Each energy bin's share of the electrons             |
+------------------------+------------------------------------------------------+
| ``site_weights``       | Each site's share (1 when they are together)         |
+------------------------+------------------------------------------------------+
| ``meta_json``          | The simulation's metadata (UTF-8 JSON): the settings,|
|                        | the crystal (``cell``), the run's summary            |
+------------------------+------------------------------------------------------+

Files from ebsdsim 0.2 and 0.3 have the same layout (format 3). Metadata keys of 0.2's solvers
(``rank`` and so on, and ``dmin`` unless it was given) are ``null`` in files from 0.3. Loading uses :mod:`ebsdsim.io.load`
(NumPy only). See :doc:`quickstart` and ``examples/02_save_and_load.ipynb``.
