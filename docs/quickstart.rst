Quick start
===========

Install
-------

.. code-block:: bash

   pip install ebsdsim

A GPU (Vulkan, Metal or Direct3D 12) is required to run simulations; loading saved
files needs NumPy alone.

From a CIF file
---------------

Pass a CIF file, or a crystal of the :doc:`library <library>` by its COD number. Some common crystals
also have names (``"Ni"``, ``"GaN"``, ``"Si"`` and others; :func:`ebsdsim.presets` lists them):

.. code-block:: python

   import ebsdsim as es

   mp = es.master_pattern_from_cif(
       "GaN",                  # or 7234259, or "my_crystal.cif"
       voltage_kv=20.0,
       sigma_deg=70.0,         # the sample's tilt
       halfw=250,              # 501 x 501 pixels; the default 500 gives 1001 x 1001
       level="standard",       # or "fast", "accurate", "highest"
   )
   print(mp.pattern.shape)     # (501, 501) north hemisphere, raw intensities
   mp.save("GaN-master-pattern.npz")

Find a crystal
--------------

54,462 crystals of the Crystallography Open Database ship with the package:

.. code-block:: python

   for c in es.search("garnet", b="room"):     # Debye-Waller factors measured at room temperature
       print(c["cod_id"], c["formula"], c["density"])

From a manual material
----------------------

.. code-block:: python

   import ebsdsim as es

   ni = es.Material(
       cell=es.Cell(a=3.52, b=3.52, c=3.52, space_group="Fm-3m"),
       atoms=[es.Atom("Ni", x=0.0, y=0.0, z=0.0)],
       name="Ni",
   )
   mp = es.master_pattern(ni, voltage_kv=20.0, halfw=250)

The backscattered electrons
---------------------------

An :class:`~ebsdsim.Engine` keeps its crystal and settings between calls.
:meth:`~ebsdsim.Engine.electrons` returns what the simulation starts from: how many electrons
come back, with how much energy, in which direction and from which depth.

.. code-block:: python

   import ebsdsim as es

   with es.Engine() as eng:
       eng.read_cif(es.presets()["Ni"])
       eng.configure(voltage_kv=20.0, sigma_deg=70.0)
       e = eng.electrons()

   print(e["electrons_back"])              # per electron of the beam
   print(e["mean_depth_nm"]["elastic"])    # of the last elastic collision
   spectrum = e["depth"]["elastic"]["density"].sum(1) / e["loss_width_ev"]   # per eV lost
   profile = e["depth"]["elastic"]["density"].sum(0) / e["depth"]["elastic"]["dz_nm"]   # per nm

One step at a time
------------------

The same engine simulates, reports its progress, and shows one energy bin or one site alone.

.. code-block:: python

   with es.Engine() as eng:
       eng.read_cif(es.presets()["GaN"])
       eng.configure(halfw=200, level="fast", per_site=True)
       summary = eng.simulate(progress=print)
       north, south = eng.sheets(bin=0, site=0)       # Ga alone (per_site), in the first bin
       open("GaN.npz", "wb").write(eng.npz())

The web app
-----------

``ebsdsim`` (or ``python -m ebsdsim``) serves the web app on ``http://127.0.0.1:4190/``:
the same engine in the browser, with the electrons, the crystal's cell, and the master on a globe
and in the Lambert and stereographic projections.

Display scaling
---------------

Simulation results are never min–max normalized. For display:

.. code-block:: python

   disp, axes = mp.lambert_data(normalize="robust")
   nh = disp[0, 0, 0]  # all energy bins and all sites, north hemisphere

Offline loading (NumPy only)
----------------------------

The :mod:`ebsdsim.io.load` module reads ``.npz`` files and expands the
fundamental sector via :mod:`ebsdsim.lambert`:

.. code-block:: python

   from ebsdsim.io.load import load_master_pattern, to_uint8, save_png_gray

   mp = load_master_pattern("GaN-master-pattern.npz")
   disp, _ = mp.lambert_data(normalize="minmax")
   save_png_gray(to_uint8(disp[0, 0, 0]), "preview.png")

Further reading
---------------

* `Installation <installation.html>`_
* `Simulation parameters <parameters.html>`_
* `GitHub repository <https://github.com/ZacharyVarley/ebsdsim>`_
* `Contributing <https://github.com/ZacharyVarley/ebsdsim/blob/main/CONTRIBUTING.md>`_
* `Changelog <https://github.com/ZacharyVarley/ebsdsim/blob/main/CHANGELOG.md>`_
* :doc:`api`: the full API reference
