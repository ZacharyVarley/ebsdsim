API reference
=============

The symbols below are re-exported from the top-level :mod:`ebsdsim` package.

Simulation
----------

.. automodule:: ebsdsim.api
   :members: master_pattern, master_pattern_from_cif, Material, Cell, Atom, LegacyOptionWarning
   :show-inheritance:

Crystal library
---------------

.. automodule:: ebsdsim.library
   :members: search, library_cif, library_path, presets

Result container
----------------

.. autoclass:: ebsdsim.MasterPattern
   :members: halfw, side, n_bins, from_npz, save, lambert_data

The engine
----------

:func:`~ebsdsim.master_pattern` drives one engine, shared by the process. To keep a crystal
and change it between runs, get the backscattered electrons, read a run's progress, or look at a
master's energy bins and sites one at a time, drive an :class:`~ebsdsim.Engine` yourself.

.. automodule:: ebsdsim.engine
   :members: Engine, EngineError, shared_engine

On-disk format
--------------

.. automodule:: ebsdsim.io.save
   :members: save_master_pattern

Loader
------

.. automodule:: ebsdsim.io.load
   :members: load_master_pattern, LoadedMasterPattern, to_uint8, save_png_gray
   :show-inheritance:

Display scaling
---------------

.. automodule:: ebsdsim.lambert.display
   :members:
   :undoc-members:
