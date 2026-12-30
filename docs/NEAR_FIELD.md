# Near field and conventions

Recorded run of `python -m validation.nearfield validation/nearfield_results.json` with Python 3.12.4, numpy 2.5.5, package 0.1.1rc4.

**74 of 74 limits met.** Comparison of calculations; nothing was measured. Package and benchmark have the same author.

The limits in `validation/nearfield_limits.json` were written before the first run and not changed (SHA-256 `8e9ad0fe1f77f7e00ab31857f6c9d0449fb5f153205b93c808ba81ea8d81d8d6`). The references are closed forms for gratings and,
for small spots, the first Rayleigh-Sommerfeld integral. That integral adds spherical waves, so it never separates propagating from decaying light and uses no Fourier transform.

**The error this benchmark is about.** Version 0.1.0 was never published. It left the common phase exp(ikz) out for propagating components but kept it, by omission, in decaying ones.
The amplitude ratio of a decaying to a propagating component was therefore wrong by |exp(-ikz) - 1| times the decayed amplitude. The same benchmark with the
old propagation meets 59 of 74 limits:

| quantity | old, largest error | now, largest error |
|---|---|---|
| complex ratio of two grating orders | 9.1e-1 | 8.9e-16 |
| field of a spot of 0.2 to 1 wavelengths radius, relative to its largest value | 4.4e-1 | 8.9e-03 |

The amplitudes alone were right, so a test of the decay did not notice it. Beams with a radius of several wavelengths or more are not affected.

| case | quantity | rows met | largest error | limit |
|---|---|---|---|---|
| N01 Phase and decay of a grating order | complex ratio of two orders | 18/18 | 8.9e-16 | 1e-09 |
| N01 Phase and decay of a grating order | decay of the amplitude | 9/9 | 6.7e-16 | 1e-09 |
| N02 Spots near the wavelength against spherical waves | field of a spot near the wavelength | 12/12 | 8.9e-03 | 0.01 |
| N03 Convergence in the near field | field of the finest grid | 1/1 | 4.1e-05 | 0.01 |
| N04 Index and wavelength | same wavelength in the medium, same field | 3/3 | 2.2e-16 | 1e-12 |
| N04 Index and wavelength | order in a medium | 6/6 | 1.3e-15 | 1e-09 |
| N05 Backward steps | round trip of the propagating part | 2/2 | 4.0e-15 | 1e-09 |
| N05 Backward steps | decaying part left after a backward step | 1/1 | 3.6e-16 | 1e-12 |
| N06 Power with decaying light | power after the step | 3/3 | 4.4e-16 | 1e-09 |
| N06 Power with decaying light | power lost equals the recorded step | 3/3 | 0.0e+00 | 1e-12 |
| N07 Padding, band limit and sampling | wrong setting is marked | 16/16 | 9.9e-05 of those called ok | 0.001 |

## What was checked

* **Many oblique orders at once** (scope study, `python -m validation.scope`, package 0.1.1rc4). Eight orders with positive and negative directions, up to near the largest frequency of the grid, propagating and decaying ones mixed, for
  the indices 1, 1.33, 1.5 and 2.4, an even and an odd grid with unequal steps, and distances from 0 to 40 wavelengths. Largest error of a complex ratio to the undiffracted order: 4e-14, limit 1e-9. At distance zero
  the field is returned unchanged. The share of decaying light in the check EVANESCENT agrees with the exact share within 1e-17; 32 of 32 moved fields are marked *unreliable* for it, although the scalar solution is right.
* **Phase and decay (N01).** Six periods from 3 to 0.5 wavelengths, three distances. A component below the wavelength must decay by exp(-kz√(λ²/p² - 1)) and must not get a phase of its own.
* **Small spots (N02).** Radii 0.2, 0.4 and 1 wavelength, distances 0.05 to 3 wavelengths.
* **Index and wavelength (N04).** `wavelength_nm` is the vacuum wavelength. A period of 0.9 vacuum wavelengths decays in vacuum and propagates at n = 1.5. Vacuum wavelengths 400 to 1550 nm.
* **Backward steps (N05).** What propagates is restored to rounding. What has decayed is not restored: a backward step removes it, so half of the modulation amplitude of the example is missing and the
  field is marked *unreliable*. This is a limit of the method, not an error that a finer grid removes.
* **Power (N06).** With decaying light the sum of |u|² falls with the distance. This is not absorption: decaying light carries no power along z in this medium. The recorded power step equals the loss.
* **Padding, band limit, sampling (N07).** Sixteen settings. Each one either has an error below 1e-3 or is not called *ok*.

## Convergence (N03)

Spot of 0.4 wavelengths radius. Left: 0.2 wavelengths behind it, window 32 wavelengths. Right: 1 wavelength behind it, 16 samples per wavelength.

| samples | sample distance (wavelengths) | error | | window (wavelengths) | error, band limit on | error, band limit off |
|---|---|---|---|---|---|---|
| 32 | 1 | 3.7e-01 | | 4 | 2.8e-02 | 2.8e-02 |
| 64 | 0.5 | 8.8e-02 | | 8 | 7.1e-03 | 7.1e-03 |
| 128 | 0.25 | 5.6e-05 | | 16 | 1.7e-03 | 1.7e-03 |
| 256 | 0.125 | 4.1e-05 | | 32 | 4.0e-04 | 4.0e-04 |
| 512 | 0.0625 | 4.1e-05 | | 64 | 1.5e-04 | 1.5e-04 |

The sample distance must be below half a wavelength; then the window decides. The error falls about as 1 / window², because light at grazing angles leaves every finite window.

## Reading the status

The check EVANESCENT marks every field with more than 1 % decaying light as *unreliable*, also a forward step that is numerically exact, as most rows above are. This is meant as a warning about the model:
such light needs vector theory near real structures, and it is lost in a backward step. It says nothing about the sampling.
