# BeamPropagationLab

**Design a laser beam with first-order Gaussian optics, then check it with a sampled field that tells you when its own numbers cannot be trusted.**

Release candidate 0.1.1rc4 · MIT licence · Python 3.10 or newer · simulation only, no measured data

![A 4x beam expander, the shifted focus of a clipped beam, and the result of five grid sizes](https://raw.githubusercontent.com/MR-AMJAD/BeamPropagationLab/main/docs/images/hero.png)

*Three demonstrations calculated with this package. Middle: a clipped, weakly focused beam is brightest far in front of the focal plane, which first-order optics cannot show. Right: coarse grids give a wrong radius and are marked.*

* **Gaussian beams**: waist, Rayleigh range, divergence, wavefront radius, Gouy phase, M², q parameter, ABCD systems, telescopes, separate tangential and sagittal sections
* **Sampled fields**: angular spectrum, Fresnel and Fraunhofer propagation, lenses, apertures, masks, defocus, Zernike aberrations, detector pixels, encircled energy
* **Checks on every field**: aliasing, wraparound, window, resolution, evanescent waves, paraxial error, power and memory
* **Inputs with units**: `"50 um"` works everywhere a length is expected

## Engineering problem

First-order optics predicts the size of a laser beam quickly, but knows nothing about clipping, diffraction rings or aberrations. A sampled field does, and
fails silently when the grid is too coarse or the window too small: the picture looks smooth and the power is conserved, but the radius is wrong. This package
answers three questions together:

* What does the ideal Gaussian beam do in this system?
* What do apertures and aberrations change?
* Is the sampled result limited by physics or by the grid?

## Installation

Python 3.10 or newer, in a virtual environment:

```
python -m pip install "beampropagationlab[figures]"
python -m beampropagationlab demo --out demo_report
```

pip fetches numpy, matplotlib and the shared package `opticalagent-core` from PyPI. The last command calculates eight demonstrations and writes
`demo_report/REPORT.html` with JSON, CSV and PNG files. Without `[figures]` the package needs no matplotlib and writes everything except the PNG files.

## Example

A 4x expander, first with ABCD matrices and then with a sampled field:

```python
import beampropagationlab as bp
from beampropagationlab import analysis

beam = bp.GaussianBeam("0.5 mm", "633 nm")                      # 1/e2 intensity radius of the waist, vacuum wavelength
expander = bp.Telescope.design(4, "300 mm")
system = expander.system(before_mm=60, after_mm=240)
out = system.propagate(beam).output.x
print(f"lenses {expander.f1_mm:g} and {expander.f2_mm:g} mm")
print(f"first order: radius {out.radius_mm():.4f} mm, half angle {1e3 * out.divergence_rad:.4f} mrad")

source = bp.gaussian(bp.Grid.square(1024, "5 mm"), beam)
field = bp.run(source, system, outputs={2: bp.Grid(1024, 0.0115)})[-1]
print(f"sampled:     radius {analysis.second_moments(field)['radius_x_mm']:.4f} mm, power {field.power_w:.6f} W, checks: {field.status}")
```

```text
lenses 60 and 240 mm
first order: radius 2.0000 mm, half angle 0.1007 mrad
sampled:     radius 2.0000 mm, power 1.000000 W, checks: ok
```

And a grid that is too coarse:

```python
import warnings
import beampropagationlab as bp
from beampropagationlab import analysis

warnings.simplefilter("ignore")                                 # the warning would say the same
beam, lens = bp.GaussianBeam(0.5, 633), bp.System([bp.ThinLens(50), bp.Space(40)])
print(f"first order    radius {lens.propagate(beam).output.x.radius_mm():.3f} mm")
for grid in (bp.Grid.square(128, 4), bp.suggest_grid(0.5, 3 * 0.5 / 50, 633)):
    field = bp.run(bp.gaussian(grid, beam), lens)[-1]
    failed = sorted({c.code for c in field.checks if c.level == "unreliable"})
    print(f"{grid.nx:4d} samples   radius {analysis.second_moments(field)['radius_x_mm']:.3f} mm   power {field.power_w:.3f} W   {field.status} {failed}")
```

```text
first order    radius 0.101 mm
 128 samples   radius 0.393 mm   power 1.000 W   unreliable ['ALIASING', 'PHASE_SAMPLING']
 576 samples   radius 0.101 mm   power 1.000 W   ok []
```

The power is right in both cases. Conserved power is therefore no proof of a good grid. With `strict=True` an unreliable step raises an error.

## Aberrations

![Focus without error, with defocus, astigmatism and coma](https://raw.githubusercontent.com/MR-AMJAD/BeamPropagationLab/main/docs/images/aberrations.png)

## Scientific methods

*Gaussian beams.* The beam parameter $q = s + i z_R$ with $z_R = \pi w_0^2 / (M^2 \lambda)$ passes through a system as $q' = (A q + B)/(C q + D)$.

*Sampled fields.* The angular spectrum method multiplies the Fourier transform $U$ of the field by

$$
H(f) = \exp\left[ i k z \left( \sqrt{1 - \lambda^2 f^2} - 1 \right) \right] .
$$

The constant phase $e^{ikz}$ is left out for all components, also for those with $\lambda f > 1$, which decay. The spectrum is limited in frequency after Matsushima and
Shimobaba. Fresnel and Fraunhofer propagation to a free output grid use a matrix Fourier transform.

| quantity | meaning here |
|---|---|
| beam radius `w` | radius where the intensity is 1/e² of the axis value; the field is 1/e there |
| divergence | far-field half angle at 1/e² intensity; the full angle has its own name |
| `wavelength_nm` | vacuum wavelength; the index `n` gives the wavelength in the medium |
| `Field.u` | complex amplitude, time dependence exp(-iωt); \|u\|² is the intensity in W/mm² |
| wavefront error | additional optical path, positive; Zernike coefficients in waves RMS, order of Noll |
| M² > 1 | gives widths only; field, Gouy phase and peak intensity are refused, because the beam is not known well enough |

Formulas and Fourier conventions: [docs/METHODS.md](https://github.com/MR-AMJAD/BeamPropagationLab/blob/main/docs/METHODS.md). Step by step: [docs/TUTORIAL.md](https://github.com/MR-AMJAD/BeamPropagationLab/blob/main/docs/TUTORIAL.md). How to check a result: [docs/TUTORIAL_2.md](https://github.com/MR-AMJAD/BeamPropagationLab/blob/main/docs/TUTORIAL_2.md).

## Validation evidence

Seventeen benchmark cases compare the package with closed forms and with numerical integrals that are written separately and share no code with it. The
limits were fixed in a file before the recorded run.

| benchmark | largest error | limit |
|---|---|---|
| free-space Gaussian beam, field, three methods | 3.7e-6 | 1e-3 |
| 4x telescope, field | 4.0e-5 | 1e-2 |
| Airy pattern, profile | 7.8e-6 of the axis value | 1e-3 |
| rectangular aperture, sinc² profile | 5.4e-5 of the axis value | 1e-3 |
| focus of a clipped Gaussian beam, profile | 1.3e-5 of the axis value | 1e-3 |
| defocus and Zernike aberrations, image points | 1.8e-4 of the ideal axis value | 1e-3 |
| near field of a rectangular aperture | 2.3e-3 of the incident intensity | 1e-2 |
| width of rings and flat profiles | 5.8e-4 | 1e-3 |
| five deliberately bad grids | all five called unreliable, errors 6 to 106 % | |
| power behind an aperture, 50 samples per radius | **5.2e-3** | **2e-3, failed** |

111 of 112 limits are met.

All rows, also the failed one: [docs/VALIDATION.md](https://github.com/MR-AMJAD/BeamPropagationLab/blob/main/docs/VALIDATION.md). Seven more cases: [docs/VALIDATION_EXTENDED.md](https://github.com/MR-AMJAD/BeamPropagationLab/blob/main/docs/VALIDATION_EXTENDED.md). Decaying light, index, backward steps and convergence: [docs/NEAR_FIELD.md](https://github.com/MR-AMJAD/BeamPropagationLab/blob/main/docs/NEAR_FIELD.md). These are comparisons of calculations, not of an experiment, and the author of the package also
wrote the benchmark. No equivalence to a commercial physical-optics program is claimed; an optional file-based comparison is prepared but has not been done.

## Numerical limitations

* Scalar, monochromatic, coherent light. No polarisation, no high-NA vector effects, no partial coherence, no pulses.
* Ideal thin lenses. No real lens surfaces, coatings, reflections or absorption.
* The checks find known numerical problems. "ok" is not a guarantee; repeat with a finer grid.
* Sharp apertures: the power summed over a coarse grid is slightly low. This is the one failed benchmark row.
  `clipped_power(field, radius)` integrates the power in front of the opening instead and is right to 1e-6 for smooth beams with 25 or more samples per beam radius: [docs/APERTURES.md](https://github.com/MR-AMJAD/BeamPropagationLab/blob/main/docs/APERTURES.md).
  Its error estimate covers the integration only and is not a bound; `refine_clipped_power` repeats the calculation on nested grids.
* Going backwards cannot restore light that has decayed. It is removed and the field is marked.

More in [docs/LIMITATIONS.md](https://github.com/MR-AMJAD/BeamPropagationLab/blob/main/docs/LIMITATIONS.md).

## Reproducibility

With the package installed, from this folder (about two minutes):

```
python -m unittest discover -s tests
python -m validation.run
python -m validation.nearfield
python -m validation.aperture
python -m validation.scope
```

Comparison with other programs is opt-in. It needs pytest and HCIPy, which are not dependencies of this package:

```powershell
$env:EXTERNAL_REFERENCE = "1"; python -m pytest -rs validation/external
```

`validation.run` and `validation.aperture` end with exit status 1, because each has one known failed row. The limits are stored in files
beside the benchmarks and were fixed before the recorded runs. The figures come from `python docs/figures/readme_figures.py`.

## Dependencies

| package | needed for |
|---|---|
| numpy 1.24 or newer | all calculations |
| opticalagent-core 0.9 | beam parameter, matrices, Zernike polynomials, units, reports |
| matplotlib 3.7 or newer (extra `figures`) | PNG files |

Versions and licences: [DEPENDENCIES.md](https://github.com/MR-AMJAD/BeamPropagationLab/blob/main/DEPENDENCIES.md).

## Status

Version 0.1.1rc4 was tested on Windows 11 with Python 3.12 and 3.13. Windows is the supported platform. Linux, macOS, Python 3.10 and 3.11 are untested; the workflow in `.github/workflows` is prepared for Ubuntu and Windows but has not run yet. The interface can still change before version 1.0.

## The seven repositories

Each repository can be used alone.

| repository | what it does | installation |
|---|---|---|
| [OpticalAgent](https://github.com/MR-AMJAD/OpticalAgent) | the application: requirement, selection, diagnosis, correction, verification, report | PyPI, with the next three |
| [WavefrontLab](https://github.com/MR-AMJAD/WavefrontLab) | aberrations, sensorless adaptive optics, modulator calibration | PyPI |
| [ThreePhotonSim](https://github.com/MR-AMJAD/ThreePhotonSim) | vectorial focusing and multiphoton excitation | PyPI |
| [OptoMechanicalDesigner](https://github.com/MR-AMJAD/OptoMechanicalDesigner) | lens mounts, clearances, CAD export, tolerance yield | PyPI |
| [ImagingMetrologyLab](https://github.com/MR-AMJAD/ImagingMetrologyLab) | point spread function, MTF, beam profile and camera noise from images | PyPI |
| [BeamPropagationLab](https://github.com/MR-AMJAD/BeamPropagationLab) | Gaussian beams and sampled scalar propagation with numerical checks | PyPI |
| [UltrafastLab](https://github.com/MR-AMJAD/UltrafastLab) | femtosecond pulses, dispersion and relative multiphoton excitation | PyPI |

## Citation

If BeamPropagationLab helps your work, please cite it with the data in [CITATION.cff](https://github.com/MR-AMJAD/BeamPropagationLab/blob/main/CITATION.cff); GitHub offers them under *Cite this repository*.
State the version, because results can change between versions.

## References

* H. Kogelnik and T. Li, Appl. Opt. 5, 1550 (1966). [doi:10.1364/AO.5.001550](https://doi.org/10.1364/AO.5.001550)
* S. A. Self, Appl. Opt. 22, 658 (1983). [doi:10.1364/AO.22.000658](https://doi.org/10.1364/AO.22.000658)
* K. Matsushima and T. Shimobaba, Opt. Express 17, 19662 (2009). [doi:10.1364/OE.17.019662](https://doi.org/10.1364/OE.17.019662)

The full list is in [REFERENCES.md](https://github.com/MR-AMJAD/BeamPropagationLab/blob/main/REFERENCES.md).

## Licence

MIT. See [LICENSE](https://github.com/MR-AMJAD/BeamPropagationLab/blob/main/LICENSE).
