![ebsdsim: dynamical EBSD master patterns](https://raw.githubusercontent.com/ZacharyVarley/ebsdsim/main/docs/ebsdsim-banner.png)

# ebsdsim

[![CI](https://github.com/ZacharyVarley/ebsdsim/actions/workflows/ci.yml/badge.svg)](https://github.com/ZacharyVarley/ebsdsim/actions/workflows/ci.yml)
[![Documentation](https://readthedocs.org/projects/ebsdsim/badge/?version=latest)](https://ebsdsim.readthedocs.io/)
[![Python](https://img.shields.io/pypi/pyversions/ebsdsim)](https://pypi.org/project/ebsdsim/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21908721.svg)](https://doi.org/10.5281/zenodo.21908721)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

ebsdsim computes EBSD master patterns from a crystal structure: the intensity of the
backscattered electrons in every direction, with dynamical diffraction, on the GPU. You give it a
CIF, a cell and its atoms, or one of 54,462 crystals that come with it, the beam's energy and the
sample's tilt.

It works in two steps:

1. **The electrons.** The transport equation gives how many electrons come back, with how much
   energy, in which direction and from which depth. It is computed from each atom's own potential,
   with nothing fitted to measurements, and solved directly, without a Monte Carlo simulation.
2. **The diffraction.** For each energy bin, the intensity that leaves the crystal is solved in every
   direction, with one of two solvers:
   - *Folded waves*, for short ways out of the crystal. The wave of one emitter flies up through
     the lattice planes. All exit directions that differ by a reciprocal lattice vector of the
     plane are solved at once, by fast Fourier transforms.
   - *Tiles*, for long ways out. Neighboring directions share one set of about 100 to 200 strong
     beams. The other beams are added by perturbation.

The result is saved as raw intensities in a compressed `.npz`; display scaling is applied when you
load it. The file format is the one of ebsdsim 0.2.

One engine, written in Zig and WGSL on [wgpu-native](https://github.com/gfx-rs/wgpu-native)
(Vulkan, Metal, Direct3D 12), serves the Python package and the web app (compiled to WebAssembly,
on the browser's WebGPU). NumPy is the one Python dependency.

User documentation is at [ebsdsim.readthedocs.io](https://ebsdsim.readthedocs.io/).

**Without installing anything:** [zacharyvarley.github.io/ebsdsim](https://zacharyvarley.github.io/ebsdsim/) runs it in
your browser, on your own graphics card (Chrome or Edge 137 or later).

## Installation

```bash
pip install ebsdsim
```

The wheels carry the engine and wgpu-native for Linux, macOS and Windows (x86-64 and
ARM64). Simulations need a GPU; loading saved files needs NumPy alone. See the
[installation guide](https://ebsdsim.readthedocs.io/en/latest/installation.html)
for GPU drivers and building from source.

## Quick start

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

The electrons alone:

```python
with es.Engine() as eng:
    eng.read_cif(es.presets()["Ni"])
    e = eng.electrons()
    print(e["electrons_back"], e["mean_depth_nm"])
```

Any crystal of the library, which holds the inorganic entries of the Crystallography Open Database:

```python
for c in es.search(elements=["Fe", "S"], only=True, density=(4.8, 5.2), b="room"):
    print(c["cod_id"], c["formula"], c["mineral"], c["density"])
```

It is one plain `.npz` file, [`data/crystals.npz`](data/crystals.npz), described in the
[docs](https://ebsdsim.readthedocs.io/en/latest/library.html). See also
[`examples/01_quick_start.ipynb`](examples/01_quick_start.ipynb).

Scripts written for ebsdsim 0.2 still run. Options that no longer have an effect (`rank`,
`mc_backend`, the Bethe parameters and others) are ignored, with one warning that names them.

## Accuracy and speed

`level` sets how much work goes into a direction. Measured at 20 kV on an RTX 5070:

| `level` | Error, median (worst) of ten crystals | Time per direction and energy bin | 1001 x 1001 master of Ni | of GaN |
| --- | --- | --- | --- | --- |
| `"fast"` | 13% (33%) | 1.0 µs | 0.2 s | 1.3 s |
| `"standard"` (default) | 9% (23%) | 1.8 µs | 0.5 s | 3.1 s |
| `"accurate"` | 7% (17%) | 6.3 µs | 0.7 s | 14 s |
| `"highest"` | 4% (9%) | 0.8 to 3 ms | 6 minutes | 1.7 hours |

- The error is the rms difference from the full solution, divided by the pattern's contrast. It is
  the error of the diffraction alone. The full solution is the wave equation, integrated with all
  beams that still change the answer, for the same way out of the crystal.
- The worst case is a garnet. At 10 kV its error is 67%, 41% and 24% at the three levels (3, 6 and 14 µs).
- After its first energy bin a pattern's error is measured on 512 directions. When it is too large the pattern is
  computed again, finer, at up to 10 µs a direction, and when it may still be wrong there is a warning. With
  `depth="elastic"`, the default, that concerns one crystal in seven. With `"thermal"` it is most of them, and
  about one in ten stays wrong.
  [What depth means](https://ebsdsim.readthedocs.io/en/latest/parameters.html#where-the-way-out-starts), and the
  [self-check](https://ebsdsim.readthedocs.io/en/latest/parameters.html#the-self-check).
- The self-check adds 0.05 to 0.15 s to these times. The web app needs 1.3 to 2 times as long. A first run takes 1 to
  7 s more there, and about 1 s in Python, because the GPU's driver compiles the kernels. Most of them serve every
  crystal, so that the next one needs only a few of its own.
- These times are from one card. On others the engine picks kernels to suit: with subgroups or without, and
  for 32 KB of workgroup memory or more. AMD, Intel and Apple GPUs have not been timed.
- Sharp patterns such as silicon's need more pixels than the default (see `halfw` in the
  [parameters](https://ebsdsim.readthedocs.io/en/latest/parameters.html)).

The electrons take about 0.1 s. The share that comes back agrees with published measurements to 0.009
(median of 695 values, 39 materials, beam straight down) and to 0.028 on tilted samples (115 values,
11 materials).

## What is left out

- Bremsstrahlung. It changes the number of electrons that come back by less than 0.2%.
- The sample is flat and uniform: no surface roughness, no coating, no texture.

## The web app

```bash
ebsdsim
```

serves the web app on `http://127.0.0.1:4190/` and opens it in the browser (Chrome or Edge 137 or
later). The same app is at [zacharyvarley.github.io/ebsdsim](https://zacharyvarley.github.io/ebsdsim/). Search the crystal library or open a CIF, edit the cell and sites, see the depth and energy of
the backscattered electrons, simulate, look at the master on a globe or in the Lambert and stereographic
projections, one energy bin (or, if asked for, one atom site) at a time, and save the `.npz`. Crystals whose Debye-Waller
factors were not measured at room temperature are marked. In the crystal and the pattern a drag turns the view,
a drag with shift or the right button moves it, scrolling or a pinch zooms, and Ctrl with scrolling twists it. It also opens `.npz` files written by the Python package.
Nothing leaves the machine.

From a checkout: `zig build wasm`, then `node scripts/serve.mjs`.

## Documentation

- [Quick start](https://ebsdsim.readthedocs.io/en/latest/quickstart.html)
- [Simulation parameters](https://ebsdsim.readthedocs.io/en/latest/parameters.html)
- [Crystal library](https://ebsdsim.readthedocs.io/en/latest/library.html)
- [API reference](https://ebsdsim.readthedocs.io/en/latest/api.html)
- [Changelog](CHANGELOG.md)

Development and releases: [CONTRIBUTING.md](CONTRIBUTING.md).

## Citation

If you use ebsdsim in published work, please cite:

Varley, Z., & Ånes, H. W. (2026). *ebsdsim: GPU-accelerated dynamical simulation of EBSD Kikuchi master patterns* [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.21908721

See [CITATION.cff](CITATION.cff) for a machine-readable form.

## License

MIT, see [LICENSE](LICENSE).
