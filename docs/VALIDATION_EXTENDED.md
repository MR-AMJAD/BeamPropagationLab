# Extended validation

Recorded run of `python -m validation.extended validation/extended_results.json` with Python 3.12.4 and numpy 2.5.5, package 0.1.1rc4.

**87 of 87 limits met.** Comparison of calculations; nothing was measured. Package and benchmark have the same author.

The references are closed forms in `validation/extended_references.py`. They import neither this package nor opticalagent-core. The limits in
`validation/extended_limits.json` were written before the first run and not changed.

**First run: 85 of 87 limits met.** The two failed rows of X03 showed an error of the package: decaying components had a wrong phase relative to propagating ones. It
was corrected in 0.1.1.dev1. The main benchmark had said that no case covers decaying components; this one does now.

X05, the ring aperture, is close to its limit. Its inner and outer edges are both sampled with cells of 0.01 mm.

| case | quantity | rows met | largest error | limit |
|---|---|---|---|---|
| X01 Higher Hermite-Gauss and Laguerre-Gauss modes | field of a higher mode | 24/24 | 2.4e-05 | 0.001 |
| X01 Higher Hermite-Gauss and Laguerre-Gauss modes | power of a higher mode | 24/24 | 2.2e-15 | 1e-06 |
| X02 Talbot self-images | self-image of a grating | 2/2 | 4.4e-16 | 1e-09 |
| X03 Steep and decaying grating orders | field of a steep or decaying grating order | 4/4 | 3.1e-15 | 1e-09 |
| X04 Bright spot behind an opaque disc | axis intensity behind a disc | 3/3 | 3.7e-04 | 0.01 |
| X04 Bright spot behind an opaque disc | disc plus hole equals free beam | 3/3 | 2.5e-16 | 1e-12 |
| X05 Ring aperture and two slits | focal profile (absolute, axis = 1) | 2/2 | 9.7e-04 | 0.001 |
| X06 Imaging with two lenses | field after 4f imaging | 1/1 | 5.1e-08 | 0.01 |
| X07 Random lens systems | radius behind a random system | 12/12 | 1.2e-15 | 1e-10 |
| X07 Random lens systems | curvature behind a random system (relative to 1 / Rayleigh range) | 12/12 | 2.9e-15 | 1e-10 |

## What the cases test

* **X01 Higher Hermite-Gauss and Laguerre-Gauss modes.** Six higher modes over 0.5 and 1.5 Rayleigh ranges, with phase, Gouy phase and vortex direction. The other benchmark uses the lowest mode only.
* **X02 Talbot self-images.** A sharp grating must reproduce itself after the Talbot distance and shifted by half a period after half of it.
* **X03 Steep and decaying grating orders.** Orders at 18 and 53 degrees, far beyond the paraxial range, and orders that decay because the period is below the wavelength.
* **X04 Bright spot behind an opaque disc.** The bright spot on the axis behind an opaque disc. Disc and hole together must give the free beam (Babinet).
* **X05 Ring aperture and two slits.** Focal patterns of a ring aperture and of two slits.
* **X06 Imaging with two lenses.** An object without symmetry through two lenses: position, inversion, size and amplitude.
* **X07 Random lens systems.** Twelve random systems of positive and negative lenses against complex 2 x 2 matrices. First-order optics only.
