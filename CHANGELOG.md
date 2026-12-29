# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - unreleased

A new engine, written in Zig and WGSL, with new physics. One engine serves the Python package and
the web app. Scripts written for 0.2 still run, and the `.npz` format is unchanged.

### Added

- The backscattered electrons from the transport equation: how many, with how much energy, in which
  direction and from which depth. It is solved directly on the GPU, from each atom's own potential,
  with nothing fitted to measurements and without random numbers. `Engine.electrons()` returns all of it.
- Two diffraction solvers. Folded waves, for short ways out of the crystal: the wave of one emitter
  flies up through the lattice planes, for many exit directions at once. Tiles, for long ways out:
  neighboring directions share one set of strong beams. `solver="auto"` picks one for every
  energy bin. Directions that fail in a tile, which happens with heavy atoms, are noticed and solved again.
- `level`: `"fast"`, `"standard"` (default), `"accurate"` or `"highest"`. The last solves every direction by itself with
  all beams, in milliseconds instead of microseconds: for references.
- `self_check`: the error of a pattern is measured on 512 directions after its first energy bin. When it is too large
  the pattern is computed again, finer, and one that may still be wrong gives a warning.
- `depth`: the electrons' way out starts at their last elastic collision (`"elastic"`, default) or at
  the last one that shook the atom, counting the electrons that lost no energy after it (`"thermal_no_loss"`) or
  all (`"thermal"`). The last two give a warning: they are not the usual choice.
- `dmin`: chosen for each crystal and energy bin, or given by hand. 0.2's default of 0.05 nm is too coarse for most
  crystals, and gives a warning. `bin_solvers` says what was used, and how many beams that made.
- `escape_nm`: a mean way out given by hand. `band_gap_ev`: the band gap of an insulator.
- A crystal library: 54,462 inorganic crystals of the Crystallography Open Database (77,940 entries) in
  one plain `.npz` file. A crystal that was measured many times is one row, with its entries on demand. In the app the
  columns of the list can be made wider or narrower. `ebsdsim.search()` finds them by words, elements, density, temperature, space group and more;
  `master_pattern_from_cif` takes a COD number; `ebsdsim.library_cif()` gives an entry as a CIF.
- The temperature of the Debye-Waller factors is read from a CIF. The app marks crystals whose factors
  are not from room temperature, or were not measured.
- `ebsdsim.search()` also gives the number of atom `sites`. Any number of them can be simulated.
- `per_site`: the pattern of every atom site too.
- The web app, at <https://zacharyvarley.github.io/ebsdsim/> and served by the `ebsdsim` command (or `python -m ebsdsim`): search the library or open a
  CIF, edit the cell and the sites, see the electrons, simulate, look at the master on a globe or in the
  Lambert and stereographic projections (both hemispheres side by side, the whole sphere or the
  fundamental sector alone; the globe with the crystal beside it in the same orientation), zoom, move and turn every
  view with the mouse or two fingers, save the `.npz`, and open files from Python. It replaces
  ebsdsim-web.
- `ebsdsim.Engine`: the engine one step at a time.
- `pip install -e .` builds the engine into `zig-out/`.

### Changed

- Master patterns differ from 0.2's, because both the electrons and the diffraction are computed in
  another way.
- The result holds the pattern of all sites together. Those of single sites are there only with
  `per_site=True`: without it `MasterPattern.data` has one entry along its site axis. Large cells are computed
  several times faster that way, and files and arrays are smaller.
- The names `"Ni"`, `"GaN"` and `"Fe_gamma"` now stand for entries of the crystal library
  (`ebsdsim.presets()`), so their cells and Debye-Waller factors differ slightly from 0.2's files.
- NumPy is the only Python dependency. The package moved to `python/ebsdsim`; the engine's sources
  are `src/` and `shaders/`.
- Files stay in format 3, with the same arrays. Metadata keys of 0.2's solvers are kept and are
  `null`. New keys: `engine`, `level`, `energy_model`, `depth`, `escape_nm`, `band_gap_ev`,
  `bin_escape_nm`, `bin_solvers`, `crystal_reading`. An unknown `last_relative_change` is `null`, not
  `Infinity`.

### Fixed

- An atom that a CIF puts at 0.333, 0.667 is on the threefold axis. It was counted three times.
- `average_atomic_number` and `average_atomic_weight` in the metadata were divided by the number of
  sites in the CIF as well as by the atoms in the cell. GaN's mean Z was 9.5 and is now 19.
- The pattern of all sites together counted how many atoms a site has twice: in the site's own pattern
  and in its weight. A site's own pattern is now that of one of its atoms (Z² included), and the
  weights carry the number of atoms. Crystals with several sites change; those with one site do not.

- Pixels at the edge of the fundamental sector were mixed with empty ones when a pattern was unfolded, and came out too
  dark in crystals whose sector does not end on the pixel grid (trigonal, hexagonal and some others). Every direction
  that was computed is now shown with its own value, and symmetric pixels are equal. Old files gain from it too.

### Deprecated

- Options of 0.2 without a counterpart are accepted and ignored, with one
  `ebsdsim.LegacyOptionWarning` that names them: `rank`, `omega_deg`, `chunk_size`,
  `exact_slow_cpu`, `mc_backend`, `n_trajectories`, `mc_auto_stop`, `mc_relative_tol`,
  `mc_min_trajectories`, `mc_max_trajectories`, `bethe_c_strong`, `bethe_c_weak`, `bethe_c_cutoff`,
  `dbdiff_sg_cutoff`, and the `solver` names `"galerkin"`, `"smith"`, `"lu_smith"` and
  `"smith_iterative"`.

### Removed

- The Galerkin and Smith solvers, the exact CPU solver, the Monte Carlo simulation of the electrons
  and the neural network fitted to it.
- The dependency on wgpu-py, and the Python simulation modules (`ebsdsim.crystal`, `ebsdsim.energy`,
  `ebsdsim.engine` as a package, `ebsdsim.gpu`).

## [0.2.4] - 2026-08-12

### Added

- Galerkin dynamical solver (``solver="galerkin"``): rational Krylov subspace
  method (RKSM, Druskin–Simoncini). The Cayley transform
  ``T = (qI + A)(qI − A)^-1`` turns the Lyapunov equation into a Stein equation,
  and BiCGSTAB column applications of ``T`` generate a rational Krylov subspace
  with a single repeated pole at ``q`` — the same subspace the Smith path uses.
  Where Smith combines those columns with truncated geometric-series
  coefficients, Galerkin orthonormalizes them, forms the projected pencil
  ``H = Qᴴ A Q`` and ``b = Qᴴ e₀``, solves the small ``m × m`` Lyapunov equation
  on-device, and expands ``W = Q F``. Being optimal over the subspace, it
  reaches better accuracy at rank 8 than Smith reaches at rank 16.
  Shared Gauss–Jordan Lyapunov kernel for ranks ≤ 6, implicit CGNE for 7..16;
  the selected kernel is reported as ``lyapunov_strategy`` in metadata.
- Sparse storage bind-group support in ``PersistentSubmitter`` /
  ``PipelineCache.dispatch_with_params`` via optional
  ``ResourceBinding(resource, binding=…)``, so Galerkin can use bindings 14/15
  while leaving 12/13 reserved. Contiguous positional assignment is unchanged
  for existing callers.
- ``infer_storage_read_only`` accepts optional ``binding_indices`` for sparse
  layouts (contiguous ``1..n`` remains the default).
- ``GALERKIN_OVERHEAD_BYTES`` / ``galerkin_bucket_params_for_n`` in the
  shared-memory ladder, so the Galerkin epilogue's extra workgroup storage is
  accounted for without shrinking the Smith path's buckets.
- CI can be started manually (``workflow_dispatch``) with a ``jobs`` choice of
  ``all`` / ``gpu-only`` / ``cpu-only``, so the macOS Metal GPU job can be run
  against a branch without cutting a release.

### Changed

- Default dynamical solver is now Galerkin with ``rank=8``. Rank is fixed for
  every k-vector; there is no adaptive or per-k rank selection. Rank 8 selects
  the implicit CGNE Lyapunov kernel (the shared Gauss–Jordan kernel's Kronecker
  workspace does not fit past rank 6). Measured against the exact CPU Lyapunov
  reference, Galerkin at rank 8 improves on Smith at rank 16 on both median and
  p95 relative error — on GaN, 0.99% / 2.76% versus 2.07% / 4.11% — while
  running faster. Smith and LU–Smith remain available; the ``shader-f16``
  fallback advice still points at ``lu_smith``.
- Default ``halfw`` is now 500 (a 1001 × 1001 Lambert raster), up from 250.
- Renamed the dynamical solver ``smith_iterative`` to ``smith`` (Smith iteration
  is iterative by definition; the Galerkin solver shares the same Krylov
  subspace). ``solver="smith_iterative"`` remains accepted as a deprecated
  alias and emits ``DeprecationWarning``. Saved ``.npz`` metadata now writes
  ``"solver": "smith"`` and ``smith_mode``; loaders normalize the legacy
  ``smith_iterative`` / ``smith_iterative_mode`` keys so older files keep
  working.
- Projected Lyapunov kernels run at workgroup size 256 (was 64), matching the
  solve kernel.
- ``docs/parameters.rst`` now documents ``solver`` and lists the current
  ``rank`` and ``halfw`` defaults (it previously claimed ``rank=20``).

### Fixed

- Non-LLL geometry fallback in the Smith and Galerkin solve kernels: when the
  LLL-reduced Toeplitz pack is invalid, the geometry is rebuilt with ``U = I``
  and ``mi = Blᵀ`` instead of rejecting the k-vector outright. Previously such
  k-vectors were zeroed, leaving holes in the pattern — one k-vector in a
  BCC iron pattern at ``halfw=50`` hits this path.
- Projected Lyapunov Gauss–Jordan elimination no longer places a
  ``workgroupBarrier()`` inside the victim-row loop, which cost on the order of
  ``N²`` barriers (about 1300 at rank 6) while a single lane did the
  right-hand-side updates. Elimination now strides all lanes over the
  ``N × (N+1)`` augmented matrix for ``O(N)`` barriers, and the pivot search is
  a parallel tree reduce. Pivoting, tolerances, and Cholesky floors are
  unchanged.
- Added ``workgroupUniformLoad`` fences on the geometry reject flag and on the
  pack-mode and unique-Δ counters that gate barrier-containing control flow, so
  strict WGSL implementations do not reject the barriers as non-uniform.

### Removed

- Optional third-party Hermite-normal-form fallback in the Smith Toeplitz packer
  (env-gated; never a declared package dependency). The numpy column-HNF
  implementation is the only path.

## [0.2.3] - 2026-08-05

### Changed

- smith_iterative host dispatch: `SUBMIT_WORK_BUDGET` is now a single
  platform-independent value (4e9). Previously it was split between macOS
  (4e9) and Windows/Linux (1e11) to let Windows use larger tiles. With
  `auto_queue_depth` pipelining multiple command buffers, the smaller tile
  costs only ~3% on Windows and eliminates all platform-specific timeout
  tuning.
- CI: GPU test output is no longer piped through `tee` and surfaced as
  GitHub annotations. pytest runs directly with `-v` so individual test
  results appear in the Actions log as normal.

## [0.2.2] - 2026-08-05

### Changed

- smith_iterative WGSL kernel (`smith_iterative_build_uniq_shared_bicgstab_f16`):
  the per-k preamble (centroid, covariance, AABB geometry build; odd-even sort;
  bitset prefix scan) now runs across all 256 workgroup lanes instead of
  serially on lane 0. The O(n) odd-even sort is replaced by an O(log²n) bitonic
  network (with a fallback for n > MAX_N/2). The bitset word load is parallelised,
  removing O(nwords) global atomic reads from the serial prefix-scan path. The
  3×3 LLL lattice reduction stays serial on lane 0 (O(1) work).
- smith_iterative WGSL kernel: `reduce_sum_f` / `reduce_sum_c` now return via
  `workgroupUniformLoad` instead of a raw shared-memory read, satisfying the
  WGSL uniformity analysis and avoiding potential data races on the reduction
  result.
- smith_iterative WGSL kernel: the BiCGSTAB matvec inner loop no longer branches
  on `if (j == i) continue`; the self-interaction term is subtracted once after
  the loop, removing a divergent branch from the hot path.
- smith_iterative WGSL kernel: the `my_i` private array is now populated with
  static loop indices and a compile-time bound (`BPT`) instead of a dynamically
  indexed compact list, preventing the WGSL compiler from spilling the array to
  scratch (private) memory.
- smith_iterative host dispatch: the k-tile size (`auto_tile_k`) and the command
  buffer pipelining depth (`auto_queue_depth`, new) are now decoupled. The tile
  is work-budget bound so a single command buffer stays under the platform's
  timeout; `auto_queue_depth` pipelines enough tiles to fill VRAM, so throughput
  approximates a single large VRAM-bound tile. This replaces the previous
  approach of shrinking the tile to satisfy both VRAM and timeout with one
  parameter, which on Metal produced tiles too small to keep the GPU occupied.

### Fixed

- Windows/D3D12 and Linux/Vulkan: `SUBMIT_WORK_BUDGET` is now a nonzero safety
  bound on these platforms (previously macOS-only). A single GPU command buffer
  for the smith_iterative pipeline can run tens of thousands of workgroups;
  without an execution-time bound, large-n buckets could produce submits that
  exceed the Windows TDR timeout (default 2 s), triggering a device reset and
  silent loss of all writes in that submit. The budget (1e11 work-units on
  D3D12/Vulkan) caps each submit at ~200–400 ms on a discrete GPU — well inside
  the TDR window while keeping tiles large enough that VRAM, not the work
  budget, is the binding constraint in the common case. Metal retains its
  tighter 4e9 budget (proven safe on Apple Silicon in 0.2.1) because its
  command-buffer timeout is on the order of hundreds of milliseconds, far
  shorter than the Windows TDR window.

- macOS/Metal: work around the wgpu-hal blocking-poll deadlock
  ([gfx-rs/wgpu#9531](https://github.com/gfx-rs/wgpu/issues/9531)) that made
  GPU synchronisation hang forever after command buffers longer than
  ~hundreds of ms — long dynamical-solve dispatches could wedge any wait on
  Apple Silicon. The upstream fix has not shipped in any wgpu-py release
  (0.31.1 bundles wgpu-native v27, 0.32.0 bundles v29.0.0.0; both predate
  it), so on macOS the device poll thread now polls non-blocking.
- macOS/Metal: smith_iterative shader buckets are sized to the device's
  reported `max-compute-workgroup-storage-size` instead of a hardcoded
  ~48 KiB budget, so devices with smaller workgroup storage slide down the
  pack ladder instead of failing pipeline creation. Buckets on 48 KiB
  devices (D3D12-class) are unchanged.
- macOS/Metal: smith_iterative now bounds per-submit work when sizing the
  k-tile, and raises if a bin would otherwise read back as all zeros.
  Each k-tile is one command buffer for the whole pipeline (excitation
  score → topk → gather/slim → BiCGSTAB → intensity). `auto_tile_k`
  previously sized that tile by VRAM alone with no execution-time bound, so
  a submit could run tens of thousands of workgroups for hundreds of
  BiCGSTAB iterations. Metal aborts overlong command buffers and silently
  discards every write in that submit; outputs then read back at their
  zero-initialised values, producing an all-zero master pattern with no
  error. Shrinking the k-chunk from 2048 to 128 made the two previously
  failing CIFs (`sg_004_1004038`, `sg_168_2232341`) match Windows to five
  significant figures; the darwin-only e2e xfails for those fixtures are
  removed. Earlier attributions to f16 storage miscompilation or upstream
  wgpu-native cumulative device-state corruption were incorrect — the
  per-test fresh-device fixture appeared to help only because a killed
  submit leaves the device unusable and forcing a new one let the next
  test proceed.
- `wgpu==0.32.0` is supported again: the 0.2.1 exclusion is replaced by a
  runtime shim that corrects that release's queue work-done CFFI callback
  signature (its bundled wgpu-native v29 added a `WGPUStringView`
  parameter the Python codegen missed). The shim activates only on
  wgpu-py 0.32.0.

## [0.2.1] - 2026-07-30

### Fixed

- Exclude `wgpu==0.32.0`: that upstream release breaks
  `queue.on_submitted_work_done_sync()` (TypeError from a callback signature
  mismatch against wgpu-native v27) on every platform, which crashed all GPU
  entry points on a fresh install. `wgpu>=0.29,!=0.32.0` resolves to a working
  build until upstream ships a fix.

## [0.2.0] - 2026-07-30

### Changed

- Package layout now mirrors the simulation pipeline (`crystal` → `physics` →
  `{lambert, energy}` → `gpu` → `engine` → `io` → `api`).
- Default dynamical solver is Smith iterative (`solver="smith_iterative"`): a
  BiCGSTAB Krylov solver over fixed-rank Smith iterates (rank 16), producing
  per-bin patterns plus the voltage-integrated total. Requires WebGPU
  `shader-f16`. Pass `solver="lu_smith"` for the previous dense LU–Smith path
  (`rank` applies only to `lu_smith`).
- Dense LU–Smith host code is split into stage modules under
  `ebsdsim.gpu.dynamical` (`workspace` / `score` / `assemble` / `solve` /
  `intensity` / `chunks`) with a thin `kernels` façade.
- Internal simulation cell renamed to `SimCell` / `SimAtom` (nm); public
  `api.Cell` / `api.Atom` remain ångström specs.
- Master-pattern loader lives at `ebsdsim.io.load` (Lambert math shared with
  `ebsdsim.lambert`).
- Simulation keywords are one `SimParams` dataclass (`ebsdsim.engine.params`)
  instead of being re-declared on each entry point; `master_pattern_from_cif`
  now forwards `**kwargs` to `master_pattern`.
- `Atom` / `Cell` / `Material` are defined in `ebsdsim.crystal.material` and
  `MasterPattern` in `ebsdsim.engine.results`; both are re-exported from
  `ebsdsim` and `ebsdsim.api`, so existing imports are unaffected.
- Orbit expansion for hand-built `Material` inputs now uses the same
  International Tables Hall-operator path as CIF ingest. **This changes
  symmetry-expanded sites for 24 dual-origin space groups** (48, 50, 59, 68,
  70, 85, 86, 88, 125, 126, 129, 130, 133, 134, 137, 138, 141, 142, 201, 203,
  222, 224, 227, 228) — see *Fixed*. Other space groups are unaffected.
- `folding_symbol` and `build_pg_k_grid` now require the space group, and the
  number-only symbol lookup (`pg_num_to_symbol` / `unoriented_pg_symbol`) has
  been removed entirely, so an orientation-ambiguous point group can no longer
  be resolved from its number alone.

### Fixed

- Hand-built `Material` inputs used a legacy operator table that produced wrong
  symmetry orbits for the 24 dual-origin space groups, including incorrect site
  multiplicities. Space group 227 with an atom at (⅛, ⅛, ⅛) — the diamond site —
  expanded to 16 sites instead of 8. Both ingest paths now use Hall operators.
  Orbit expansion is also canonically sorted, so results no longer depend on the
  order symmetry operators happen to be enumerated in.
- CIF ingest now applies the documented default Debye–Waller factor
  **B_iso = 0.5 Å² (0.005 nm²)** when `_atom_site_B_iso_or_equiv` /
  `_atom_site_U_iso_or_equiv` are missing or non-positive (including explicit
  `0`, which is unphysical at finite temperature), matching the Material path.
  The CIF reader warns and substitutes the default before simulation cell build.
- LU–Smith chunk planning now respects
  `max_compute_workgroups_per_dimension` (in addition to storage-buffer size),
  so large Bethe systems no longer dispatch illegal 1-D workgroup counts.
- The GPU Lambert rasterizer fills sheets in bounded per-view bands instead of
  stacking every energy bin into one dispatch, so the storage-buffer binding
  limit is no longer hit at large `halfw` with many bins (bitwise-identical
  output).

### Notes

- Patterns from CIFs that previously ran with B=0 (no U/B tags, or explicit
  non-positive U/B) should be regenerated if Debye–Waller matters for the use
  case.

## [0.1.10] - 2026-07-16

### Fixed

- Structure-factor (and SGH) phase sums no longer treat zero-padded orbit slots as
  real atoms at the origin. Dense stacking of per-site orbits left short
  multiplicities padded with `(0,0,0)`; summing `cos`/`sin` over those pads
  inflated `|U|`, Bethe beam counts, and dynamical intensities whenever site
  multiplicities differed within a cell. Equal-multiplicity / single-orbit
  crystals (e.g. Ni) were unaffected. Present since 0.1.0.
- `expi_vec` no longer triggers a spurious `log1p` divide-by-zero warning when
  evaluating the exponential integral for tiny arguments (vectorized `np.where`
  was computing both branches).
- CIF ingest now applies the documented default Debye–Waller factor
  **B_iso = 0.5 Å² (0.005 nm²)** when `_atom_site_B_iso_or_equiv` /
  `_atom_site_U_iso_or_equiv` are missing or non-positive, matching the Material
  path. A console message reports how many sites received the default.

### Notes

- Master patterns saved before 0.1.10 for crystals with **unequal** site
  multiplicities should be regenerated. Equal-multiplicity cells are unchanged.
  Patterns from CIFs that previously ran with B=0 (no U/B tags) should also be
  regenerated if Debye–Waller matters for the use case.

## [0.1.9] - 2026-07-16

### Changed

- CIF ingest now uses the vendored `ebsdsim.cif_reader` package (NumPy only)
  instead of PyCifRW. Structures are standardized to the International Tables
  setting on load (dual-origin groups use origin choice 2) and expanded with
  matching Hall operators, not legacy `SG_OP_DATA`.
- Master-pattern metadata from CIF includes `cif_input` (as-read snapshot) and
  IT-standard setting stamps on `cell` (`setting`, `origin_choice`,
  `transformed`, `P`, `p`, …).

### Fixed

- Corrected Lambert fundamental-sector folding for several point groups whose
  orientation was wrong. These are grouped by cause below. In every case the
  fundamental sector (and, for the orientation bugs, the point-group operators)
  used to fold the sphere did not match the crystal, so the affected master
  patterns were sampled and expanded over the wrong region.
  - Monoclinic `2`, `m`, `2/m` now fold in the unique-b setting (matching the IT
    cells ebsdsim simulates), not unique-c. Affects space groups 3-15.
  - Monoclinic `2/m` fundamental sector was `{z>=0, x>=0}`, which left half the
    sphere uncovered because the `m_y` mirror flips only y. Corrected to
    `{z>=0, y>=0}`. Affects space groups 10-15.
  - Trigonal and secondary-axis orientations that `pg_from_sg` cannot
    distinguish are now selected from the space-group number: `312`/`31m`/`-31m`
    (space groups 149, 151, 153, 157, 159, 162, 163), `-4m2` (115-120), and
    `-62m` (189, 190). Previously these folded with the point-group axes rotated
    30 or 45 degrees.
- Verified the folding point-group selection against each crystal's actual
  Cartesian symmetry (derived from its space-group operators) for all 230 space
  groups across multiple cell metrics per system.

### Notes

- Master patterns saved before 0.1.9 for the affected space groups (3-15,
  115-120, 149, 151, 153, 157, 159, 162, 163, 189, 190) store fundamental-sector
  data sampled over the wrong region and cannot be repaired in place; regenerate
  them. All other space groups are unaffected and their saved files remain valid.

### Removed

- Dependency on PyCifRW.

## [0.1.8] - 2026-06-25

### Added

- `exact_slow_cpu` on `master_pattern` / `master_pattern_from_cif`: full-rank CPU
  Lyapunov via batched `numpy.linalg.eig` (GPU dynamical assembly unchanged).
- `verbosity` (`0`, `1`, or `2`, default `0`): run banner, per-bin MC
  weights/timing, and (at level 2) dynamical beam counts and chunk throughput.
- `ebsdsim.lyapunov_cpu` helpers and unit tests.

### Changed

- Shortened `README.md`; development, releases, and parameter tables moved to
  `CONTRIBUTING.md` and Sphinx (`docs/installation.rst`, `docs/parameters.rst`).

## [0.1.7] - 2026-06-15

### Changed

- Shared `dynamical_voltages_kv` helper for surrogate and GPU MC voltage assignment.

## [0.1.6] - 2026-06-15

### Added

- Sphinx API documentation (`docs/`), Read the Docs config (`.readthedocs.yaml`),
  and a CI docs build job. Hosted at [ebsdsim.readthedocs.io](https://ebsdsim.readthedocs.io/).
- NumPy-style docstrings on the public API.
- `Fe_gamma.cif` regression fixture (high-temperature γ-Fe, spaced `F m 3 m` symbol).

### Fixed

- CIF tag lookup is case-insensitive (e.g. `_symmetry_space_group_name_H-M`).
- Hermann–Mauguin symbols without an IT number (e.g. `F m 3 m`) resolve to the
  correct space group and point group when building a cell from CIF.
- `bin_voltages_kv` in saved master patterns uses ``beam_kv - i * energy_binwidth``
  (e.g. 20, 19, 18 kV at 1 keV width for a 20 kV beam).

## [0.1.5] - 2026-06-14

### Fixed

- P1 (triclinic) master patterns: point group `1` now uses an empty fundamental-sector
  normal set so the Lambert grid covers the full hemisphere(s) instead of failing with
  “No FS normals for PG symbol '1'” ([#3](https://github.com/ZacharyVarley/ebsdsim/issues/3)).

### Changed

- `LookupPrefetcher` builds the next voltage's diff lookup on **one background thread**
  (`ThreadPoolExecutor`, `max_workers=1`) instead of a process pool. Process pools
  required OS-specific `fork`/`spawn` handling ([#1](https://github.com/ZacharyVarley/ebsdsim/issues/1),
  [#2](https://github.com/ZacharyVarley/ebsdsim/pull/2)) and caused `BrokenProcessPool`
  on macOS when forking after wgpu/threads were already active ([#3](https://github.com/ZacharyVarley/ebsdsim/issues/3)).
  Threading is the same on macOS, Windows, and Linux: NumPy lookup work overlaps GPU
  bins without forking or pickling `DiffLookupGeometry`.
- `build_lookup_cache` is sequential only (removed unused parallel pool path).
- GPU/API tests use `dmin=0.05` (package default); avoid `dmin > 0.05` in tests.

### Added

- `tests/test_pg_grid.py` for P1 FS normals and k-grid coverage.
- `scripts/gpu_util_gan.py` — optional per-bin lookup-wait and `nvidia-smi` utilization
  profiling (`python scripts/gpu_util_gan.py Ni` or `GaN`).

## [0.1.4] - 2026-06-14

### Changed

- CIF parsing now uses [PyCifRW](https://pypi.org/project/PyCifRW/) instead of a
  custom tokenizer/parser.

### Fixed

- On macOS/Linux, diff-lookup multiprocessing uses the `fork` start method so
  `LookupPrefetcher` and parallel lookup builds work from plain scripts (fixes
  spawn re-import of `__main__`). Thanks to
  [Håkon Wiik Ånes](https://github.com/hakonanes) ([#2](https://github.com/ZacharyVarley/ebsdsim/pull/2)).

## [0.1.3] - 2026-06-11

### Changed

- Master pattern output (`pattern`, `data`, `integrated`, and saved `.npz` arrays) is
  always **raw** dynamical intensities. Display scaling is applied only on demand via
  `lambert_data()` / `reconstruct()` / `RasterizeOptions`, never baked into simulation
  results.
- Display normalization API: `normalize="minmax"` | `"robust"` | `None` replaces the
  old boolean `normalize` / `robust` flags. Robust mode uses configurable percentiles
  (`robust_p_low` / `robust_p_high`, default 1st–99th).
- `ebsdsim.__version__` is read from `ebsdsim._version` (single source of truth for
  releases; works in editable checkouts, not only when installed from PyPI).

### Added

- `ebsdsim.normalize` with `NormalizeMode` and `scale_fs_channel` for on-demand display
  scaling.
- `ebsdsim.weights` with site weights (occupancy × multiplicity) for site marginals.
- Saved `.npz` files include `site_weights`; `bin_weights` are the exact Monte Carlo
  energy marginal weights used when forming the energy-integrated pattern.
- Tests for normalization, site weights, and Lambert display scaling.

### Fixed

- `MasterPattern.lambert_data(normalize=...)` reshapes embedded point-group operators
  correctly (flat PG tables from `pg_ops` are now accepted).
- Standalone `mploader` remains NumPy-only (scaling helpers are duplicated inline).
- Release workflow and setuptools version discovery: lazy `ebsdsim` package `__init__` so
  reading `__version__` does not import NumPy/wgpu before dependencies are installed.

## [0.1.2] - 2026-06-11

### Fixed

- PyPI README: markdown banner image with absolute `raw.githubusercontent.com` URL (PyPI strips HTML `<img>` and does not resolve relative paths). Drop redundant PyPI version badge; restore CI badge now that the repo is public.

## [0.1.1] - 2026-06-11

### Fixed

- PyPI README: use PNG banner (PyPI blocks SVG) and shields.io badges (GitHub Actions badges do not render for private repos).

## [0.1.0] - 2026-06-08

### Added

- GPU-accelerated dynamical EBSD master-pattern simulation via WebGPU/wgpu-py.
- `master_pattern` / `master_pattern_from_cif` public API with surrogate MC (default) and optional GPU Monte Carlo.
- Compressed `.npz` export with embedded point-group operators for offline expansion.
- NumPy-only `mploader` for reading saved patterns without a GPU.
- Preset CIFs (Ni, GaN), examples notebooks, and regression tests.

[0.1.3]: https://github.com/ZacharyVarley/ebsdsim/releases/tag/v0.1.3
[0.1.2]: https://github.com/ZacharyVarley/ebsdsim/releases/tag/v0.1.2
[0.1.1]: https://github.com/ZacharyVarley/ebsdsim/releases/tag/v0.1.1
[0.1.0]: https://github.com/ZacharyVarley/ebsdsim/releases/tag/v0.1.0
