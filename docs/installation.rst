Installation
============

Requirements
------------

- Python 3.10 to 3.13
- NumPy ≥ 1.21 (the one dependency)
- A GPU the system reaches through Vulkan (Linux, Windows), Metal (macOS) or Direct3D 12
  (Windows), to run simulations; loading saved ``.npz`` files needs NumPy alone

The wheels carry the engine (a Zig and WGSL library, the same one the web app runs as
WebAssembly) and `wgpu-native <https://github.com/gfx-rs/wgpu-native>`_, for Linux (x86-64,
ARM64), macOS (ARM64, x86-64) and Windows (x86-64, ARM64).

PyPI
----

.. code-block:: bash

   pip install ebsdsim

If ``import ebsdsim`` works but a simulation fails to find a GPU, check the GPU's driver
(on Linux, a Vulkan driver such as Mesa's; ``vulkaninfo`` lists what Vulkan sees).

The web app
-----------

.. code-block:: bash

   ebsdsim            # or: python -m ebsdsim

serves the web app on ``http://127.0.0.1:4190/`` and opens it: search the :doc:`crystal library <library>`
or open a CIF, see the depth and energy of the backscattered electrons, simulate, look at the master on a
globe or in the Lambert and stereographic projections, one energy bin (or atom site) at a time, and save the
``.npz``. It runs in the browser (Chrome or Edge 137 or later, for WebGPU and WebAssembly JavaScript Promise
Integration); nothing leaves the machine.

The same app is at https://zacharyvarley.github.io/ebsdsim/, with nothing to install.

From source
-----------

.. code-block:: bash

   git clone https://github.com/ZacharyVarley/ebsdsim.git
   cd ebsdsim
   pip install -e ".[dev]"

builds the engine for this machine: ``scripts/fetch_deps.py`` fetches Zig 0.16 (or set
``$ZIG``) and wgpu-native, checksummed, into ``.deps/``. By hand:

.. code-block:: bash

   python scripts/fetch_deps.py
   .deps/zig-0.16.0/zig build -Doptimize=ReleaseFast -Dwgpu=.deps/wgpu-native/<platform>
   .deps/zig-0.16.0/zig build wasm              # the web app's engine
   PYTHONPATH=python python -c "import ebsdsim; print(ebsdsim.Engine().adapter)"

``EBSDSIM_LIB`` and ``EBSDSIM_WGPU`` name the engine library and wgpu-native explicitly.
See `CONTRIBUTING.md <https://github.com/ZacharyVarley/ebsdsim/blob/main/CONTRIBUTING.md>`_
on GitHub for development and releases.
