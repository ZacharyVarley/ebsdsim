![ebsdsim: dynamical EBSD master patterns](https://raw.githubusercontent.com/ZacharyVarley/ebsdsim/main/docs/ebsdsim-banner.png)

# ebsdsim

[![CI](https://github.com/ZacharyVarley/ebsdsim/actions/workflows/ci.yml/badge.svg)](https://github.com/ZacharyVarley/ebsdsim/actions/workflows/ci.yml)
[![Documentation](https://readthedocs.org/projects/ebsdsim/badge/?version=latest)](https://ebsdsim.readthedocs.io/)
[![Python](https://img.shields.io/pypi/pyversions/ebsdsim)](https://pypi.org/project/ebsdsim/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21908721.svg)](https://doi.org/10.5281/zenodo.21908721)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/ZacharyVarley/ebsdsim/blob/main/LICENSE)

ebsdsim computes dynamical EBSD master patterns from crystal structures on the GPU. Input is a CIF
file, a unit cell with its atoms, or an entry of the bundled crystal library. Master patterns are
saved as raw intensities in compressed `.npz` files, and display scaling is applied when you load
them.

- User documentation: [ebsdsim.readthedocs.io](https://ebsdsim.readthedocs.io/)
- Web app, no installation needed: [zacharyvarley.github.io/ebsdsim](https://zacharyvarley.github.io/ebsdsim/)

## Installation

```bash
pip install ebsdsim
```

Wheels are built for Linux, macOS, and Windows on x86-64 and ARM64. NumPy is the only Python
dependency. Simulations require a GPU with a Vulkan, Metal, or Direct3D 12 driver. See the
[installation guide](https://ebsdsim.readthedocs.io/en/latest/installation.html) for GPU drivers and
source builds.

## Quick start

Master pattern of GaN at 20 kV and 70° tilt:

```python
import ebsdsim as es

mp = es.master_pattern_from_cif(
    "GaN",             # or a CIF file, or a COD number such as 7234259
    voltage_kv=20.0,
    sigma_deg=70.0,
    halfw=250,         # 501 x 501 pixels; the default 500 gives 1001 x 1001
    level="standard",  # or "fast", "accurate", "highest"
)
mp.save("GaN-master-pattern.npz")
```

Backscatter yield and mean depth, without diffraction:

```python
with es.Engine() as eng:
    eng.read_cif(es.presets()["Ni"])
    e = eng.electrons()
    print(e["electrons_back"], e["mean_depth_nm"])
```

Crystal library search:

```python
for c in es.search(elements=["Fe", "S"], only=True, density=(4.8, 5.2), b="room"):
    print(c["cod_id"], c["formula"], c["mineral"], c["density"])
```

[`examples/01_quick_start.ipynb`](examples/01_quick_start.ipynb) is a longer example. Scripts written
for ebsdsim 0.2 still run, and options that no longer apply are ignored with a warning.

## Crystal library

54,462 inorganic crystals from the [Crystallography Open Database](https://www.crystallography.net/cod/)
ship with the package as a plain NumPy archive, [`data/crystals.npz`](data/crystals.npz). Entries are
marked when their Debye-Waller factors were not measured, or not at room temperature. The
[library page](https://ebsdsim.readthedocs.io/en/latest/library.html) describes the search options and
the file.

## Method

### Backscatter yield

ebsdsim solves the electron transport equation for a flat, tilted sample. The solution is the
backscatter yield as a function of energy, depth, and exit direction. Elastic cross sections are
computed for each element with relativistic partial waves, and energy losses follow from the
absorption spectra of the elements through dielectric theory. The solver is deterministic, and no
parameter is fitted to measured yields.

### Dynamical diffraction

The energy spectrum is divided into bins, and each bin is simulated at its own voltage. The signal
from a source decays exponentially along its path to the surface, with an escape length from the
transport solution. The crystal potential uses the electron scattering factors of Weickenmeier and Kohl
and a Debye-Waller factor for every site.

ebsdsim selects one of two solvers for each energy bin. Short escape lengths use a multislice
calculation. By reciprocity, the wave starts at an emitting atom and propagates to the surface, so one
Fourier grid covers all exit directions that differ by a reciprocal lattice vector of the slice plane.
Long escape lengths use a many-beam calculation in which neighboring exit directions share their strong
beams and weak beams enter through perturbation theory. The `"highest"` level solves every exit
direction separately with all beams.

## Accuracy

The `level` option trades accuracy for speed.

| `level` | Median error | Relative time |
| --- | --- | --- |
| `"fast"` | 13% | 1 |
| `"standard"` (default) | 9% | 2 |
| `"accurate"` | 7% | 6 |
| `"highest"` | 5% | 3000 |

Errors are rms differences from a converged many-beam solution at the same escape length, relative to
the standard deviation of the pattern, for ten test crystals at 20 kV.
Relative time is the computing time per exit direction.

After the first energy bin, ebsdsim recomputes a sample of exit directions more accurately to estimate
the error of the pattern. The pattern is recomputed at a finer setting when the estimate is too large,
and a warning is issued when the error may still be large. See
[Self-check](https://ebsdsim.readthedocs.io/en/latest/parameters.html#self-check).

## Web app

```bash
ebsdsim
```

starts the web app at `http://127.0.0.1:4190/`. The app searches the crystal library, opens CIF and
`.npz` files, and shows the crystal, the backscatter yield, and the dynamical pattern. Master patterns
are drawn as a globe or in Lambert and stereographic projections, and saved in the same `.npz` format.
All computation runs on your own GPU, and no data is uploaded. Chrome or Edge 137 or later is required.

## Documentation

- [Quick start](https://ebsdsim.readthedocs.io/en/latest/quickstart.html)
- [Simulation parameters](https://ebsdsim.readthedocs.io/en/latest/parameters.html)
- [Crystal library](https://ebsdsim.readthedocs.io/en/latest/library.html)
- [API reference](https://ebsdsim.readthedocs.io/en/latest/api.html)
- [Changelog](CHANGELOG.md)

The engine is written in Zig and WGSL on [wgpu-native](https://github.com/gfx-rs/wgpu-native), and compiled
to WebAssembly for the web app. [CONTRIBUTING.md](CONTRIBUTING.md) covers development and releases.

## Citation

If you use ebsdsim in published work, please cite:

Varley, Z., & Ånes, H. W. (2026). *ebsdsim: GPU-accelerated dynamical simulation of EBSD Kikuchi master patterns* [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.21908721

See [CITATION.cff](CITATION.cff) for a machine-readable form.

## License

The code is available under the MIT license, see [LICENSE](LICENSE). The crystal library contains data from
the [Crystallography Open Database](https://www.crystallography.net/cod/), which are in the public domain
([CC0 1.0](data/CC0-1.0.txt)). See [data/COD-NOTICE.txt](data/COD-NOTICE.txt) for the source and references.
