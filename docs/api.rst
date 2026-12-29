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

Engine
------

:func:`~ebsdsim.master_pattern` uses one engine that is shared by the process. Create an
:class:`~ebsdsim.Engine` to keep a crystal between runs, compute the backscatter yield, follow the progress of a
simulation, or read single energy bins and sites.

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
