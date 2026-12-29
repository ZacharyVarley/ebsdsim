Installation
============

Requirements
------------

- Python 3.10 to 3.13
- NumPy ≥ 1.21
- For simulations, a GPU with a Vulkan (Linux, Windows), Metal (macOS), or Direct3D 12 (Windows) driver.
  Loading saved ``.npz`` files requires only NumPy

Wheels contain the engine and `wgpu-native <https://github.com/gfx-rs/wgpu-native>`_. They are built for Linux,
macOS, and Windows on x86-64 and ARM64.

PyPI
----

.. code-block:: bash

   pip install ebsdsim

If ``import ebsdsim`` works but a simulation does not find a GPU, check the GPU driver. On Linux, ``vulkaninfo``
lists the GPUs that Vulkan can use.

Web app
-------

.. code-block:: bash

   ebsdsim            # or: python -m ebsdsim

starts the web app at ``http://127.0.0.1:4190/`` and opens it in the browser. The app searches the
:doc:`crystal library <library>`, opens CIF and ``.npz`` files, and shows the backscatter yield and the dynamical
pattern. Chrome or Edge 137 or later is required, for WebGPU and WebAssembly JavaScript Promise Integration. All
computation runs on your own GPU, and no data is uploaded.

The same app is available without installation at https://zacharyvarley.github.io/ebsdsim/.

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
   .deps/zig-0.16.0/zig build wasm              # engine of the web app
   PYTHONPATH=python python -c "import ebsdsim; print(ebsdsim.Engine().adapter)"

``EBSDSIM_LIB`` and ``EBSDSIM_WGPU`` name the engine library and wgpu-native explicitly.
See `CONTRIBUTING.md <https://github.com/ZacharyVarley/ebsdsim/blob/main/CONTRIBUTING.md>`_
on GitHub for development and releases.
