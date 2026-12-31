# Changelog

## 0.1.1

* First public package release. Optical calculations are unchanged from 0.1.1rc4. Validation records and examples have been regenerated for 0.1.1.

## 0.1.1rc4 (candidate, not published)

* No change of any calculation. The recorded studies were run again with the same limits.
* New, opt-in: `validation/external/test_external_beam.py` compares BP-07 and BP-16 with HCIPy. It runs only with `EXTERNAL_REFERENCE=1` and with those programs installed; they are not dependencies.
* Corrected: the test that repeats the stored examples looked in a folder that does not exist and was therefore skipped. It now runs.

## 0.1.1rc3 (candidate, not published)

* The propagation, the apertures and all earlier benchmarks are unchanged. V06 and one row of A06 stay failed with their limits.
* **Corrected explanation of the failed row A06.** The difference of 9e-7 is not a sampling or propagation error. It is the difference between exact scalar propagation, which the row uses, and the paraxial
  formula, which is its reference; see [docs/APERTURES.md](docs/APERTURES.md).
* `clipped_power` states what its estimate covers (`scope`) and repeats the status of the field (`field_status`); new `as_dict()`.
* New: `refine_clipped_power`, an optional diagnostic on nested grids. It separates integration, sampling and window, says *unresolved* when they do not agree, and judges the field for a further step.
* The engine `clipped_focus` returns the power of the masked samples and the integral in front of the opening as two separate values.
* New: `python -m validation.scope`, oblique orders with mixed propagating and decaying light, the cause of A06, and nested grids.

## 0.1.1rc2 (candidate for the first publication)

* Packaging for PyPI. The calculations are those of 0.1.1rc1; the recorded benchmarks were run again with the same limits. The stored examples name the version that made them.

## 0.1.1rc1 (never published)

* README with the common structure of the family; installation takes `opticalagent-core` from PyPI. No program file changed.
Contains everything of 0.1.1.dev1, with the corrected `angular_spectrum`. No 0.1.0 or 0.1.1.dev1 was ever published.

* New: `clipped_power`, the power inside a circle as an integral over the exact circle, with an error estimate. The aperture functions and their power steps are unchanged,
  and benchmark row V06 stays failed. Study: [docs/APERTURES.md](docs/APERTURES.md).
* New: near-field benchmark with seven cases, `python -m validation.nearfield`, see [docs/NEAR_FIELD.md](docs/NEAR_FIELD.md).
* The package states Windows as its operating system, because nothing else has been tested.

## 0.1.1.dev1 (development version, not released)

* Corrected: `angular_spectrum` left the common phase exp(ikz) out for propagating components but not for decaying ones, so decaying components had a wrong
  phase relative to the others. It matters only within about one wavelength of a structure that is finer than the wavelength.
* Faster: propagation on the same grid calculates its transfer function on a quarter of the frequencies and transforms only rows that are not empty.
  Fields without decaying components agree with 0.1.0 within 1e-11.
* New: extended benchmark with seven further cases, `python -m validation.extended`, see [docs/VALIDATION_EXTENDED.md](docs/VALIDATION_EXTENDED.md).
* New: tutorial 2, [docs/TUTORIAL_2.md](docs/TUTORIAL_2.md).

## 0.1.0 (development version, not released)

First version.

Second candidate of this version:

* Corrected: `analysis.width_at` cut through the first of several equally bright samples. Behind hard apertures and for flat profiles rounding chose the line. In the
  new benchmark case the old error was up to 2.9 % for rings and 89 % for a uniformly lit hole. Such fields are now cut through their centroid. Fields with one brightest line
  give the same numbers as before.
* New: `width_at(..., center_mm=(x, y))`. Two separate, equally bright spots on different lines now need it.
* New benchmark case V17.

Contents:

* Gaussian beams, ABCD systems, telescopes, simple astigmatism.
* Sampled scalar fields: angular spectrum, Fresnel, Fraunhofer and focal-plane propagation, elements, aberrations, detector.
* Checks and power steps on every field, memory limit.
* Eight demonstrations, three command-line engines, benchmark with seventeen cases.
