# Known limitations

**Physics**

* Scalar, monochromatic, fully coherent light. Vector effects matter for steep focusing (roughly NA above 0.5); this package does not calculate them.
* Thin elements. The phase of a lens is the paraxial parabola. An angular-spectrum calculation behind it shows the spherical aberration of that parabola, not of a real lens.
* No reflection, absorption, scattering, thermal effects or nonlinear optics.
* Simple astigmatism only; no rotated elements in the first-order part. Curved surfaces at an angle are missing.
* M² > 1: no field and no profile. A clipped beam with M² > 1 cannot be calculated.
* First-order results are refused above a half angle of 1 rad and carry a note above 0.2 rad.

**Numerics**

* The checks look for known problems with fixed limits. They can miss a problem and can be too strict. Example of the second: the coarse phase of a lens is
  flagged even if the next step is a direct sum to the focus, where the lens phase cancels.
* ALIASING looks at the power close to the largest frequency. A field that is already completely aliased when you pass it in can look clean.
* The phase test of a mask reads the present field modulo 2π, so the present field must be sampled well. Wrapped maps cannot be tested.
* REPLICA is strict: it also flags a compact beam in a very wide output window.
* Rim cells: the power behind a sharp aperture, summed from the samples, is low by about dx/(3a) for uniform light. With 50 samples per aperture radius a Gaussian beam
  cut at half its radius is 0.5 % low, above the 0.2 % limit of the benchmark. Use `covered_area_w` or `clipped_power`; see [APERTURES.md](APERTURES.md).
* The error estimate of `clipped_power` covers the integration only. Errors that the field already has from its sampling, window or propagation are not in it, nor is the difference between
  paraxial and exact theory. It is an estimate, not a bound. At sharp edges it is too small; such results are marked. `field_status` repeats the checks of the field.
* `refine_clipped_power` repeats a calculation on nested grids and shows sampling and window separately. An error that is the same on all grids stays invisible. *Unresolved* means that the number is not supported.
* `angular_spectrum` is exact scalar propagation, `fresnel` and the Gaussian-beam formulas are paraxial. For a waist of 0.1 mm at 633 nm after 250 mm the power in a circle of half the beam radius differs by
  9e-7 between them. That is the reason for the failed row A06 in [APERTURES.md](APERTURES.md).
* The solution for decaying light is exact within scalar theory only. Near structures of the size of the wavelength the real field is a vector field; agreement with a scalar reference does not show that the model is valid there.
* A backward step cannot restore decayed light. EVANESCENT marks every field with more than 1 % of it, also numerically exact forward steps; see [NEAR_FIELD.md](NEAR_FIELD.md).
* The error of a sharp aperture does not fall smoothly with the grid, because the fixed window and the band limit remove a small part of the steep light (benchmark V10).
* `width_at` reads one line. A ring that is off the axis or not symmetric on the grid has a single brightest sample, and the line through it need not be the widest; set
  `center_mm` for such fields.
* No scaled or moving coordinate system: a beam that changes its size strongly needs an output grid.
* Double precision on the CPU only.

**Evidence**

* All comparisons are with calculations. There is no measurement.
* Package and benchmark have the same author. The references are independent in method, not in person.
* No comparison with a commercial physical-optics program has been made.
* Tested on Windows 11 with Python 3.12 and 3.13. Linux, macOS, Python 3.10 and 3.11 are untested.
