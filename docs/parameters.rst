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
| ``level``     | ``"standard"`` | Accuracy level: ``"fast"``, ``"standard"``,            |
|               |                | ``"accurate"``, or ``"highest"``                       |
+---------------+----------------+--------------------------------------------------------+
| ``halfw``     | ``500``        | Lambert half-width, 8 to 2000. The map has             |
|               |                | ``1 + 2 * halfw`` pixels per side                      |
+---------------+----------------+--------------------------------------------------------+
| ``solver``    | ``"auto"``     | ``"folded"`` (multislice), ``"tiles"`` (many-beam), or |
|               |                | ``"auto"``, which selects one for each energy bin      |
+---------------+----------------+--------------------------------------------------------+
| ``dmin``      | ``0``          | Smallest lattice plane spacing, nm. 0 selects it for   |
|               |                | each crystal                                           |
+---------------+----------------+--------------------------------------------------------+
| ``self_check``| ``True``       | Estimate the error, and recompute at a finer setting   |
|               |                | when it is too large                                   |
+---------------+----------------+--------------------------------------------------------+
| ``per_site``  | ``False``      | Store the pattern of every atom site in addition to    |
|               |                | their sum                                              |
+---------------+----------------+--------------------------------------------------------+
| ``verbosity`` | ``0``          | 0 silent, 1 progress, 2 progress and the engine log    |
+---------------+----------------+--------------------------------------------------------+

Accuracy levels
---------------

.. list-table::
   :header-rows: 1

   * - ``level``
     - Median error
     - Largest error
     - Time per exit direction
     - 1001 x 1001, Ni
     - 1001 x 1001, GaN
   * - ``"fast"``
     - 13%
     - 33%
     - 1.0 µs
     - 0.2 s
     - 1.3 s
   * - ``"standard"``
     - 9%
     - 23%
     - 1.8 µs
     - 0.5 s
     - 3.1 s
   * - ``"accurate"``
     - 7%
     - 17%
     - 6.3 µs
     - 0.7 s
     - 14 s
   * - ``"highest"``
     - 5%
     - 14%
     - 0.8 to 3 ms
     - 6 min
     - 1.7 h

Errors are rms differences from a converged many-beam solution at the same escape length, relative to
the standard deviation of the pattern, for ten test crystals at 20 kV. Times are per energy bin for one
exit direction and in total for a full pattern, on an NVIDIA RTX 5070. Pattern times for ``"highest"``
are extrapolated from smaller patterns.

A garnet has the largest error at every level. At 10 kV its error grows to 67%, 41%, and 24% for the
first three levels.

Highest level
-------------

``level="highest"`` solves every exit direction separately with all beams and is intended for reference
patterns. The wave is expanded in a Krylov basis of 96 vectors, built from repeated products with the
crystal potential, and the error decreases as the basis grows. For eight crystals, the median error is
4.5% at 20 kV, 3.6% at 10 kV, and 4.1% at 5 kV. The finest setting of the other solvers reaches 6.6%,
7.9%, and 10.6%.

Computing time grows with the number of beams. An exit direction takes 0.8 ms for nickel, 2 to 3 ms for
cells with 10,000 to 20,000 beams, and 11 to 32 ms for cells with 50,000 to 120,000 beams. The median
library crystal has about 50,000 beams, so a small ``halfw`` is a good first choice.

The self-check compares the pattern with a basis of 126 vectors and adds the estimated effect of lattice
planes below ``dmin``. For most crystals those planes cause most of the remaining error, and a smaller
``dmin`` reduces it. When the two bases differ by more than 5%, the pattern is computed with the larger
one, and the reported error is an upper bound. Seven of 30 random crystals needed the larger basis, and
the largest bound was 23%, for a gold compound.

Unit cells with an axis longer than about 2 nm exceed the available transform sizes. They are computed
with the many-beam solver and 256 beams per tile.

Self-check
----------

Errors are larger than in the table for heavy atoms with small Debye-Waller factors (B below about
0.2 Å², as at low temperature) and for long escape lengths. ebsdsim therefore estimates the error of
every pattern after its first energy bin. A sample of 512 exit directions is computed at the chosen
level, and again with more beams and without sharing beams between directions.

A finer setting is used when the two differ by more than 30% (``"fast"``), 20% (``"standard"``), or 15%
(``"accurate"``). The finer settings are the next level and, after ``"accurate"``, two settings with 256
beams at about 5 and 10 µs per exit direction. Unit cells above 0.7 nm³ use only the first of these two.
The self-check takes 0.05 to 0.15 s, and several seconds for cells with hundreds of atoms.

The comparison is not a converged solution. ebsdsim computes it with two different settings and reports
their difference as the uncertainty of the estimate. A pattern whose error may still be large raises a
``RuntimeWarning`` and has an orange mark in the app.

The table shows the effect on random library crystals at 20 kV that use the many-beam solver.

.. list-table::
   :header-rows: 1

   * - ``depth``, ``level``
     - Crystals
     - Recomputed
     - Median error, before and after
     - 90th percentile, before and after
     - Above 50%, before and after
     - Above 50% without a warning
   * - ``"elastic"``, ``"fast"``
     - 122
     - 19
     - 18%, 18%
     - 32%, 26%
     - 1, 1
     - 0
   * - ``"elastic"``, ``"standard"``
     - 78
     - 9
     - 10%, 10%
     - 20%, 17%
     - 0, 0
     - 0
   * - ``"thermal"``, ``"fast"``
     - 31
     - 25
     - 54%, 26%
     - 87%, 44%
     - 16, 2
     - 0
   * - ``"thermal"``, ``"standard"``
     - 46
     - 38
     - 34%, 18%
     - 76%, 53%
     - 9, 5
     - 0

With ``depth="elastic"``, one crystal in seven is recomputed and takes 2 to 10 times as long. With
``depth="thermal"``, most crystals are recomputed and take about 5 times as long.

For ordinary crystals the estimate is accurate or up to twice too large. For difficult crystals it can be
too small: 27% for a true error of 40% (BaTiO\ :sub:`3` at low temperature), and 21% for a true error of
41% (a garnet at 10 kV). The multislice solver is closer to the converged solution than the comparison is.
Its reported error is an upper bound, and its patterns are not recomputed.

:meth:`ebsdsim.Engine.simulate` returns the estimate as ``error``, ``error_uncertainty``,
``level_error``, and ``computed_as``. The ``.npz`` file does not store these values, but its
``bin_solvers`` entry records how each bin was computed. ``self_check=False`` disables the self-check.

Large unit cells
----------------

The number of atoms and sites is not limited, and the largest cell tested has 13,188 atoms. Computing time
grows with the cell. At ``level="standard"`` on an RTX 5070, an exit direction takes about 4 µs with 72
atoms in the primitive cell, 12 µs with 312, and 30 µs with 1636. Errors grow as well: six crystals with
54 to 344 atoms had errors of 14% to 33% at 20 kV, partly because of the cutoff of the reference. Beams
beyond the capacity of the solver tables are included in the error estimate.

``per_site=True`` stores the pattern of every atom site along the ``S`` axis of ``data`` and of the file.
Storage grows with the number of sites, and large cells take several times longer. An error is raised
before the simulation starts when the result would not fit in memory or in the file.

Map size
--------

Exit directions are computed only in the fundamental sector of the point group. For cubic crystals, the
outer part of the Lambert square is interpolated when a file is loaded, and features narrower than a pixel
are lost there. At ``halfw=500`` the interpolation error is 7% for nickel and 25% for silicon. At
``halfw=1000`` it falls to 3% and 13%, at four times the computing time.

Beam and sample
---------------

+-------------------------+---------------+-------------------------------------------------------+
| Parameter               | Default       | Role                                                  |
+=========================+===============+=======================================================+
| ``voltage_kv``          | ``20.0``      | Beam energy, 2 to 32 kV                               |
+-------------------------+---------------+-------------------------------------------------------+
| ``sigma_deg``           | ``70.0``      | Sample tilt, 0 to 80 degrees                          |
+-------------------------+---------------+-------------------------------------------------------+
| ``band_gap_ev``         | ``0.0``       | Band gap of an insulator, eV, which suppresses small  |
|                         |               | energy losses (0: none or unknown)                    |
+-------------------------+---------------+-------------------------------------------------------+
| ``energy_binwidth_keV`` | ``1.0``       | Energy bin width, keV. Each bin is simulated at its   |
|                         |               | own voltage and weighted by its backscatter yield     |
+-------------------------+---------------+-------------------------------------------------------+
| ``relative_image_stop`` | ``0.01``      | Bins are added in order of increasing energy loss     |
|                         |               | until one changes the pattern by less than this       |
|                         |               | fraction (0: all bins)                                |
+-------------------------+---------------+-------------------------------------------------------+
| ``marginal_coverage``   | ``1.0``       | Fraction of the backscatter yield to simulate, in     |
|                         |               | order of increasing energy loss. The weights of the   |
|                         |               | selected bins are renormalized                        |
+-------------------------+---------------+-------------------------------------------------------+
| ``depth``               | ``"elastic"`` | Source depth: ``"elastic"``, ``"thermal_no_loss"``,   |
|                         |               | or ``"thermal"``. See `Source depth`_                 |
+-------------------------+---------------+-------------------------------------------------------+
| ``escape_nm``           | ``0.0``       | Escape length for every bin, nm (0: from the          |
|                         |               | transport solution)                                   |
+-------------------------+---------------+-------------------------------------------------------+

Backscatter yield
-----------------

ebsdsim solves the electron transport equation for a flat, homogeneous, tilted sample. The solution is the
backscatter yield per unit energy, depth, and exit direction. The solver is deterministic and takes about
0.1 s.

Elastic scattering uses relativistic partial-wave cross sections of each element. Energy losses follow from
the absorption spectra of the elements and from their free electrons through dielectric theory, so the
inelastic mean free path is a result of the calculation. No parameter is fitted to measured yields. One
constant, the strength of the exchange potential, is chosen to reproduce the Hartree-Fock radii of argon,
krypton, and xenon.

Calculated yields agree with published measurements to 0.009 at normal incidence (median of 695 values for
39 materials) and to 0.028 for tilted samples (115 values for 11 materials).

Escape length is the mean path from the source to the surface along the exit direction, so it is longer than
the mean depth.

Source depth
------------

The diffraction calculation takes two quantities from the transport solution: the yield of each energy bin
and its escape length. ``depth`` selects the scattering event that defines the source.

.. list-table::
   :header-rows: 1

   * - ``depth``
     - Source
     - Ni, 20 kV
     - GaN, 20 kV
     - Si, 15 kV
     - Relative to ``"elastic"``
   * - ``"elastic"`` (default)
     - last elastic collision
     - 4.6 nm
     - 7.6 nm
     - 12 nm
     - 1
   * - ``"thermal_no_loss"``
     - last thermal diffuse scattering event, for electrons without a later energy loss
     - 8.8 nm
     - 14 nm
     - 16 nm
     - 1.5 (0.9 to 2.1)
   * - ``"thermal"``
     - last thermal diffuse scattering event, for all electrons
     - 17 nm
     - 34 nm
     - 51 nm
     - 3.5 (2 to 4)

The last column gives the median for 620 random library crystals at 10 to 30 kV and the range that contains
90% of them.

``"elastic"`` is the common convention. EMsoft places the source at the last scattering event (Callahan and
De Graef, Microsc. Microanal. 19, 2013, 1255). Most elastic collisions deflect an electron by one or two
degrees and preserve its phase, so they are also part of the diffraction calculation.

``"thermal_no_loss"`` follows Vos and Winkelmann (New J. Phys. 21, 2019, 123018). Recoil localizes the
electron at an atom and ends phase coherence, and later energy losses reduce the contrast. Winkelmann,
Britton, and Nolze (Phys. Rev. B 99, 2019, 064115) use source depths close to the inelastic mean free path.
ebsdsim counts an elastic collision as thermal diffuse with probability 1 − exp(−2 B s²). Measurements show
that some contrast survives the first energy losses, so this option is a strict limit.

``"thermal"`` ignores energy losses after the thermal diffuse event. The resulting escape length is longer
than published work supports.

We are not aware of a comparison with measured patterns that distinguishes the three options. The default
follows the common convention, and the other two raise a ``UserWarning``. The choice changes the pattern by
more than the solver error. Relative to ``"elastic"``, patterns change by 14% to 35% of their contrast with
``"thermal_no_loss"`` and by 67% to 84% with ``"thermal"`` (Ni, GaN, and CeB\ :sub:`6` at 20 kV, Si at
15 kV).

After the self-check, ``"thermal_no_loss"`` has about the same error as ``"elastic"`` (16% and 15%, medians
for 23 random crystals at 20 kV) and takes 1.5 times as long. With ``"thermal"``, about one pattern in ten
keeps a large error.

Dynamical diffraction
---------------------

Each energy bin is solved for all exit directions in the fundamental sector. The crystal potential uses the
electron scattering factors of Weickenmeier and Kohl (Acta Cryst. A47, 1991, 590) and the Debye-Waller factor
of every site.

Absorption by the atoms has two parts, thermal diffuse scattering and core-level losses. ``depth="thermal"``
includes only the first part, because that option keeps electrons after an energy loss. Atomic absorption is
limited to 98% of the total attenuation, which is set by the escape length.

``solver="auto"`` selects the solver from the escape length of each energy bin. The metadata records the
solver (``bin_solvers``) and the escape length (``bin_escape_nm``) of every bin. Selecting a solver by hand is
useful for comparisons only, because the multislice solver is not designed for long escape lengths.

Multislice solver
~~~~~~~~~~~~~~~~~

``solver="folded"`` is used for short escape lengths. By reciprocity, the wave starts at an emitting atom and
propagates through the lattice planes to the surface. One Fourier grid covers all exit directions that differ
by a reciprocal lattice vector of the plane.

Many-beam solver
~~~~~~~~~~~~~~~~

``solver="tiles"`` is used for long escape lengths. Neighboring exit directions form a tile and share 100 to
200 strong beams. Weak beams enter through perturbation theory.

Emission is sampled at 7 to 25 points within the thermal motion of each atom, depending on the element and its
B factor. In large unit cells, the emission of most atoms is combined in one matrix whose size does not depend
on their number, and only the strongest emitters are sampled individually. ``per_site`` disables the combined
matrix. Unit cells above 1.2 nm³ use more beams around each tile, 1000 per nm³ up to about 10,000.

The solver can fail in single directions. A beam that satisfies its Bragg condition in only a few pixels may be
missing from its tile. For heavy atoms and long escape lengths, such a pixel becomes far too bright or its wave
grows without bound. ebsdsim detects waves that gain electrons, and pixels that differ from the median of their
neighbors by more than 2.5 standard deviations of the pattern. Tiles with a growing wave are solved again with
reduced absorption, and isolated pixels with 256 beams. The solution closest to the neighboring pixels is kept,
which preserves real peaks. About 1 direction in 5,000 is affected at the default source depth. For
``depth="thermal"`` and heavy atoms, 2% to 28% are affected and computing time increases by 15% to 50%, or by up
to 80% at ``level="fast"``.

Errors are largest on low-index zone axes, where the intensity is 4 to 9 standard deviations above the mean. At
``level="standard"`` and 20 kV, the error there is 0.15 to 0.4 standard deviations for nickel, iron, and gallium
nitride. For CeB\ :sub:`6` at 100 K it is 1.3 on the axis and 0.4 half a degree away.

Lattice plane cutoff
~~~~~~~~~~~~~~~~~~~~

``dmin`` is the smallest lattice plane spacing in the calculation, in nm. By default it is chosen for each
crystal and energy bin so that the omitted planes change the pattern by a few percent of its contrast at most.
Typical values are 0.02 to 0.03 nm. ``bin_solvers`` records the value and the number of beams.

A larger ``dmin`` saves little time, because distant beams enter only through perturbation theory. At 0.05 nm,
the default of ebsdsim 0.2, the error for nickel, gallium nitride, and chromium oxide is 20% to 30%, and a
warning is raised. The self-check uses its own cutoff, so its estimate includes the omitted planes.

Assumptions
-----------

The sample is flat and homogeneous, without surface roughness, coatings, or texture. Bremsstrahlung is
neglected, which changes the backscatter yield by less than 0.2%.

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

A crystal is a CIF file, an entry of the :doc:`library <library>`, or a unit cell with its atoms.

CIF files are converted to the standard setting of the International Tables, with origin choice 2 for groups
that have two origins. A file with contradictory symmetry raises an error that states the reason. Atoms within
0.002 of a symmetry element are moved onto it, because many files round 1/3 to 0.333.

When ``b_iso`` is omitted on an :class:`~ebsdsim.Atom`, or a CIF gives no (or a zero)
``_atom_site_B_iso_or_equiv`` / ``_atom_site_U_iso_or_equiv``, ebsdsim uses **0.5 Å²**
(stored as 0.005 nm²). Override it per site when better values are known:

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
| ``pg_operators``       | Point group rotation matrices                        |
+------------------------+------------------------------------------------------+
| ``fs_normals``         | Bounding normals of the fundamental sector           |
+------------------------+------------------------------------------------------+
| ``bin_voltages_kv``    | Voltage of each energy bin                           |
+------------------------+------------------------------------------------------+
| ``bin_weights``        | Share of the backscatter yield in each energy bin    |
+------------------------+------------------------------------------------------+
| ``site_weights``       | Weight of each site (1 when sites are summed)        |
+------------------------+------------------------------------------------------+
| ``meta_json``          | Metadata (UTF-8 JSON): settings, crystal (``cell``), |
|                        | and run summary                                      |
+------------------------+------------------------------------------------------+

Files from ebsdsim 0.2 and 0.3 have the same layout (format 3). Metadata keys of 0.2's solvers
(``rank`` and so on, and ``dmin`` unless it was given) are ``null`` in files from 0.3. Loading uses :mod:`ebsdsim.io.load`
(NumPy only). See :doc:`quickstart` and ``examples/02_save_and_load.ipynb``.
