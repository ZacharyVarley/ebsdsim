# Contributing

Development is managed on the `main` branch of
[github.com/ZacharyVarley/ebsdsim](https://github.com/ZacharyVarley/ebsdsim).

- [GitHub Issues](https://github.com/ZacharyVarley/ebsdsim/issues) for bugs and
  feature requests.
- Pull requests against `main` for code changes.

## Layout

| Path | What it is |
| --- | --- |
| `src/` | The engine (Zig): the crystal and its CIF reader, the atoms and their tables (`src/sim/`), the electrons (`transport.zig`), the three diffraction solvers (`folded.zig`, `tiles.zig`, `beams.zig`) and the choice between them (`diffract.zig`), the simulation's schedule (`simulate.zig`), the crystal library (`library.zig`), the `.npz` format (`src/io/`), the GPU layer (`src/gpu/`: wgpu-native, or the browser's WebGPU), and the C ABI (`exports.zig`, `es_` prefix) |
| `shaders/` | The WGSL kernels, compiled into the engine (`shaders.zig`) |
| `python/ebsdsim/` | The Python package: the API (`api.py`), the engine through ctypes (`engine.py`, `_native.py`), the NumPy-only `.npz` reader and writer (`io/`), and the app launcher (`app.py`) |
| `web/` | The web app (`web/app/`; `js/gpuview.js` draws the cell and the pattern) and the engine's browser adapter (`web/ebsdsim.js`) |
| `data/` | The crystal library (`crystals.npz`, made by `scripts/make_library.py` and `same_crystal.py`, described in `docs/library.rst`) |
| `tools/` | `make_tables.c` computes the atoms' tables (`src/sim/atoms.bin`) from scratch, in about 10 s |
| `scripts/` | Fetching the toolchain, building wheels and the site, the dev server |
| `tests/` | The Python tests, the shader check, the engine probe |

WGSL does the math, Zig owns the schedule; the Python package and the web app only pass
settings and crystals in and read results out. A struct passed across the C ABI is mirrored in
Zig (`extern struct`), in `python/ebsdsim/_native.py` (ctypes) and in `web/ebsdsim.js` (byte
offsets): append fields at the end.

## Setup

```bash
git clone https://github.com/ZacharyVarley/ebsdsim.git
cd ebsdsim
python scripts/fetch_deps.py                 # Zig 0.16 and wgpu-native, checksummed, into .deps/
pip install -e ".[dev]"                      # python/ on the path; the engine built into zig-out/
```

After changing the engine (`src/`, `shaders/`), build it again:

```bash
.deps/zig-0.16.0/zig build -Doptimize=ReleaseFast -Dwgpu=.deps/wgpu-native/<platform>
.deps/zig-0.16.0/zig build wasm              # the web app's engine
```

The engine's version (`src/engine.zig`) must equal the package's
(`python/ebsdsim/_version.py`); the package refuses a library of another version.

## Tests

```bash
zig build test -Dwgpu=...                    # the engine's host-side unit tests (no GPU)
pytest                                       # the Python tests; those marked gpu skip without one
python tests/check_shaders.py                # every kernel builds on this GPU
zig build probe -Dwgpu=...                   # the engine alone on this GPU (a small simulation)
python tests/test_app.py                     # the app launcher serves every file
node tests/test_web.mjs                      # the web app in headless Chrome
```

Kernels come in sets: with subgroups or without, for workgroups of 48 or 32 KB and 256 threads or
more. The engine picks one at the start and names it in its log. `es_limit` holds it to a smaller one,
to test what another device would run.

A kernel takes seconds to compile in a browser, so there are few of them. Nearly all are the same for every
crystal. Only the flight of the folded waves has one for each size of its grid, and a crystal takes a new size only
where it saves more time than it costs (`Grids` in `src/folded.zig`). `es_needs` lists what a crystal takes.

The web app: `node scripts/serve.mjs` and open `http://localhost:4190/` in Chrome or Edge 137+.

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) builds the engine, the wasm, the
site and a Linux wheel on Ubuntu and runs the host tests and the Python tests without a GPU;
on macOS (Apple M1, Metal) it runs every shader, the Python tests and the app launcher from the
wheel.

## Documentation

```bash
pip install -r docs/requirements.txt
cd docs && make html
```

The docs import the package from `python/` (NumPy only; the engine is not needed). They are
hosted on [Read the Docs](https://ebsdsim.readthedocs.io/) from
[`.readthedocs.yaml`](.readthedocs.yaml).

## Pull requests

Keep changes focused. Note user-visible changes in [`CHANGELOG.md`](CHANGELOG.md).

If a change touches the engine, the shaders or the file format, run the Python tests and
`tests/check_shaders.py` on a machine with a GPU before opening the PR.

## Releasing

Releases are published by pushing a version tag. The
[release workflow](.github/workflows/release.yml) builds the wheels for every platform on Linux
(Zig cross-compiles them), installs and tests them on Linux, Windows and macOS (on the M1's GPU:
every shader and the Python tests), and publishes them to PyPI by trusted publishing; it
attaches them and the site to a GitHub Release.

**One-time setup**

1. [PyPI publishing](https://pypi.org/manage/account/publishing/): trusted publisher for
   `ebsdsim`, owner `ZacharyVarley`, repository `ebsdsim`, workflow `release.yml`,
   environment `pypi`.
2. GitHub **Settings → Environments**: create environment `pypi`.
3. GitHub **Settings → Pages**: source GitHub Actions. From then on every push to `main` that changes the
   web app deploys it ([pages workflow](.github/workflows/pages.yml)).

**Each release**

1. Bump the version in `python/ebsdsim/_version.py` and `src/engine.zig`, and give
   `CHANGELOG.md`'s section for it its date.
2. Commit and push to `main`.
3. Tag and push (the tag is the version with a `v` prefix):

   ```bash
   git tag v0.3.0
   git push origin v0.3.0
   ```

**Packagers.** wgpu-native is pinned to one version (`WGPU_VERSION` in `scripts/fetch_deps.py`), and the engine refuses
any other. Wheels contain it. To build against an installed wgpu-native and Zig instead, as conda-forge does:

```bash
EBSDSIM_SYSTEM_WGPU=1 python -m pip install . --no-deps --no-build-isolation   # 1: this environment, or a directory
```

By hand: `python scripts/fetch_deps.py --all`, then `python scripts/build_wheels.py` builds
every platform's wheel into `dist/`.
