# Validation

Recorded run of `python -m validation.run validation/results.json` with Python 3.12.4 and numpy 2.5.5, package 0.1.1rc4.

**111 of 112 limits met, 1 not met, 6 values without a limit.** Everything here is a comparison of calculations. Nothing was measured.

## How it was done

* References: `validation/references.py`. Closed forms and Gauss-Legendre or trapezium integrals, written separately. The file imports neither this package nor
  opticalagent-core and uses no FFT.
* Limits: `validation/limits.json`, with a reason for each. They were written before the first development run and no limit was raised afterwards.
  SHA-256 of the file: `e617436f160bc7a882b65cec175b13b4d965a2bf3832ae0a622bd1cbe34fd51e`.
* During development the first run met 89 of 100 limits. What changed after it:
  * set-ups of the benchmark itself: output window wider than the period of the sum (V01, 6 rows), window too small for an exact round trip (V08, 2 rows), a bad
    setting that happened to give the right axis value (V11, 1 row);
  * the package: a check of the resolution of the *result* was missing (V11, 1 row; now RESOLUTION after every propagation);
  * a real limitation: power summed behind a coarse aperture (V06, 1 row). It stays failed. The new value `covered_area_w` was added with its own limit.
    A separate study, [APERTURES.md](APERTURES.md), compares other methods; it changes neither the method nor the limit of V06.
* A unit test found one more error before the recorded run: the band limit removed evanescent components at once, instead of letting them decay. It is corrected. No
  case of this benchmark covers it, because the light travels far more than one wavelength; case X03 of the [extended benchmark](VALIDATION_EXTENDED.md)
  and the [near-field benchmark](NEAR_FIELD.md) do.
* V17 was added later, together with the correction of `width_at`. Its limit was fixed before its first run. The uncorrected function misses it in 6 of 9 rows. The
  other limits are unchanged.
* Package and benchmark have the same author, so this is not an external validation.

## Failed rows

* V06 Clipping by a circular aperture, transmitted power, a = 0.5 w: 0.39140 against 0.39347, error 5.25e-03, limit 0.002, status caution. The beam is cut at half its radius with 50 samples per aperture radius.

Two numbers belong to this row and must not be mixed:

* *Power of the masked samples*, which is what V06 tests: 0.391404, relative error 5.25e-03, above the limit. **The row is failed.**
* *Integral over the circle in front of the opening*, `clipped_power`: 0.393469, relative error 2e-16. It is another quantity from another field and does not repair the sampled field behind the opening. It does not change the result of V06.

## Largest error of each quantity

Errors are relative unless the quantity says otherwise. "status" is the worst status that the checks gave to these fields.

| case | quantity | rows | largest error | limit | result | status |
|---|---|---|---|---|---|---|
| V01 Free-space Gaussian beam | radius | 9 | 1.8e-06 | 0.0001 | pass | ok |
| V01 Free-space Gaussian beam | field | 9 | 3.7e-06 | 0.001 | pass | ok |
| V01 Free-space Gaussian beam | axis phase (rad) | 9 | 4.9e-07 | 0.0001 | pass | ok |
| V02 Gaussian beam focused by a thin lens | waist radius | 6 | 9.1e-14 | 0.001 | pass | ok |
| V02 Gaussian beam focused by a thin lens | waist position / Rayleigh range | 6 | 9.9e-14 | 0.01 | pass | ok |
| V03 Gaussian beam through a 4x telescope | output radius | 2 | 9.4e-08 | 0.001 | pass | ok |
| V03 Gaussian beam through a 4x telescope | field | 1 | 4.0e-05 | 0.01 | pass | ok |
| V04 Circular aperture, Airy pattern | profile (absolute, axis = 1) | 2 | 7.8e-06 | 0.001 | pass | caution |
| V04 Circular aperture, Airy pattern | axis intensity | 1 | 7.8e-06 | 0.001 | pass | caution |
| V04 Circular aperture, Airy pattern | first dark ring | 1 | 5.0e-08 | 0.001 | pass |  |
| V04 Circular aperture, Airy pattern | encircled energy (absolute) | 3 | 1.8e-04 | 0.003 | pass | caution |
| V05 Rectangular aperture, sinc-squared pattern | profile (absolute, axis = 1) | 3 | 5.4e-05 | 0.001 | pass | caution |
| V06 Clipping by a circular aperture | transmitted power | 3 | 5.2e-03 | 0.002 | **1 failed** | caution |
| V06 Clipping by a circular aperture | transmitted power from open areas | 3 | 9.8e-06 | 0.0005 | pass | caution |
| V06 Clipping by a circular aperture | elliptic estimate | 1 | 2.1e-14 | 1e-06 | pass |  |
| V07 Power conservation | power change | 4 | 2.2e-16 | 1e-12 | pass | ok |
| V08 Forward and backward propagation | field after the round trip | 2 | 1.1e-11 | 1e-10 | pass | ok |
| V09 Fresnel against angular spectrum | field difference of the methods | 3 | 3.2e-07 | 0.001 | pass | ok |
| V10 Grid refinement | axis intensity at the finest grid | 1 | 1.4e-03 | 0.005 | pass | caution |
| V10 Grid refinement | observed order | 1 | 1.3 (smallest) | 1 | pass |  |
| V11 Deliberately bad settings and their correction | bad setting | 5 | 0.062 (smallest) | 0.05 | pass | unreliable |
| V11 Deliberately bad settings and their correction | corrected setting | 5 | 2.0e-04 | 0.001 | pass | ok |
| V12 Diffraction of a clipped Gaussian beam | axis intensity | 1 | 1.3e-05 | 0.002 | pass | caution |
| V12 Diffraction of a clipped Gaussian beam | focus profile (absolute, axis = 1) | 1 | 1.3e-05 | 0.001 | pass | caution |
| V13 Defocus and aberrations | axis intensity with defocus (absolute) | 4 | 6.9e-05 | 0.001 | pass | caution |
| V13 Defocus and aberrations | image points with Zernike error (absolute) | 5 | 1.8e-04 | 0.001 | pass | caution |
| V13 Defocus and aberrations | defocus equals focal shift | 1 | 2.5e-06 | 0.001 | pass | caution |
| V14 First-order against sampled propagation | radius | 4 | 3.4e-06 | 0.001 | pass | ok |
| V15 Near field of a rectangular aperture | profile (absolute, plane wave = 1) | 1 | 2.3e-03 | 0.01 | pass | caution |
| V16 First-order conventions | distance | 3 | 3.3e-16 | 1e-09 | pass |  |
| V16 First-order conventions | matrix determinant (absolute) | 3 | 1.1e-16 | 1e-12 | pass |  |
| V17 Width of rings and flat profiles | 1/e2 width | 9 | 5.8e-04 | 0.001 | pass | caution |

V11 tests the checks: a bad setting passes if its error is at least 5 % *and* it is called unreliable; the corrected setting passes if its error is at most 0.1 % and it is not
called unreliable. V10 needs an observed order of at least 1.

## Deliberately bad settings (V11)

| problem | error, bad | failed checks | error, corrected |
|---|---|---|---|
| fast lens on a coarse grid, radius halfway to the focus | 106 % | ALIASING, PHASE_SAMPLING | 0.02 % |
| window too small (wraparound), axis intensity | 7 % | WINDOW, WRAPAROUND | 5.5e-06 % |
| output wider than the period of the sum, power | 104 % | POWER, REPLICA | 4.4e-14 % |
| focus on a grid that is too coarse, axis intensity | 6 % | RESOLUTION | 0.0032 % |
| beam with too few samples, radius | 65 % | RESOLUTION | 0 % |

## Grid refinement (V10)

Axis intensity 90 mm behind a hole of 0.5 mm radius, 633 nm, window 2.5 mm, against the exact Rayleigh-Sommerfeld value.

| samples | relative error |
|---|---|
| 128 | 2.9e-02 |
| 256 | 1.3e-02 |
| 512 | 1.6e-03 |
| 1024 | 8.3e-04 |
| 2048 | 1.4e-03 |

The error does not fall smoothly. At the finest grids the window dominates: with the same sample distance and a wider padded window it changes from +1.4e-3 to
-0.8e-3. Without the band limit it would be 3.4e-2.

## Values without a limit

| case | what | value | reference | difference |
|---|---|---|---|---|
| V12 | near-field profile, 400 mm behind the aperture | 0.8655 | 0.8662 | 8.0e-04 |
| V14 | first-order radius for a clipped beam, aperture 0.7 w: first-order optics does not apply | 0.03022 | 0.05865 | 4.8e-01 |

The first-order radius of a clipped beam is listed to show where first-order optics stops being valid.

## Not done

* Comparison with a commercial physical-optics program. `python -m validation.external_comparison write readings.csv` prepares three cases for it.
* Comparison with a measurement.
* The complete list of all rows is in `validation/results.json`.
