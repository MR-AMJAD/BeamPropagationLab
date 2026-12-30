# Power behind a circular opening

Recorded run of `python -m validation.aperture validation/aperture_results.json` with Python 3.12.4, numpy 2.5.5, package 0.1.1rc4.

**V06 of the main benchmark stays a failed row.** Its method, its limit of 0.002 and its result are unchanged. This study compares its method with others and describes the new function
`clipped_power`. Its own limits were written before the first run and not changed (SHA-256 `03998b6f0837be34a79be01fa7adcdb80d87308057cf8cb8b523a30121303083`).

## Why the sum is low

A cell on the rim is open to a share c. For diffraction the FIELD must be weighted with c. The summed power then contains c², but the true power contains c. A weight of c^(1/2) gives the right power and a
wrong diffracted field. Opening or closing whole cells is a compromise that depends on how the circle happens to meet the grid. Largest errors for 21 hole radii from 0.3 to 0.5 mm (grid of V06, axis
intensity 300 mm behind the hole):

| weight of the field | error of the power | error of the axis intensity |
|---|---|---|
| open share c | 1.04 % | 0.10 % |
| root of c | 0.01 % | 1.93 % |
| whole cells | 0.30 % | 0.49 % |

So the field stays as it is, and the power is calculated separately from the field in front of the opening.

## Methods, on the grid and beam of V06

| method | a = 0.5 w | a = 1 w | a = 1.5 w | below 0.002 in all three |
|---|---|---|---|---|
| summed | 5.2e-03 | 1.1e-03 | 1.2e-04 | **no** |
| weights 12x12 | 1.8e-06 | 9.8e-06 | 1.3e-06 | yes |
| coverage | 2.7e-05 | 1.1e-05 | 1.7e-06 | yes |
| supersampled 2x | 2.6e-03 | 5.3e-04 | 5.7e-05 | **no** |
| supersampled 4x | 1.3e-03 | 2.6e-04 | 2.8e-05 | yes |
| quadrature | 2.2e-16 | 6.2e-15 | 3.8e-15 | yes |

*summed* is V06. *weights 12x12* is `covered_area_w` of the power step. *coverage* uses the open share in closed form. *supersampled* interpolates the field to a finer grid first. *quadrature* is
`clipped_power(field, radius)`: Gauss-Legendre rule in the radius, equal steps in the angle, intensity between the samples from polynomials of degree 7.

## Convergence

Gaussian beam, opening of half the beam radius, relative error:

| samples per beam radius | summed | weights 12x12 | coverage | supersampled 4x | quadrature |
|---|---|---|---|---|---|
| 8 | 7.3e-02 | 5.5e-03 | 5.0e-03 | 1.7e-02 | 5.7e-07 |
| 16 | 3.5e-02 | 7.6e-04 | 1.2e-03 | 8.4e-03 | 2.4e-09 |
| 32 | 1.7e-02 | 2.5e-04 | 2.8e-04 | 4.1e-03 | 9.5e-12 |
| 64 | 8.4e-03 | 2.7e-05 | 6.8e-05 | 2.0e-03 | 3.8e-14 |
| 128 | 4.1e-03 | 5.9e-07 | 1.7e-05 | not run | 2.2e-16 |

The sum converges with first order, the open shares with second order. The numbers of the 12 x 12 weights scatter because their own error of the area can cancel the rest. The quadrature reaches rounding.

## Time and memory

One desktop computer that was also busy with other work, opening of half the beam radius, window of six beam radii. Memory is the largest amount that Python allocated during the call, without the field itself.

| samples | method | error | time (s) | memory (MiB) |
|---|---|---|---|---|
| 256 | summed | 1.3e-02 | 0.002 | 4 |
| 256 | weights 12x12 | 1.3e-04 | 0.002 | 4 |
| 256 | coverage | 1.5e-04 | 0.002 | 4 |
| 256 | supersampled 2x | 5.6e-03 | 0.022 | 18 |
| 256 | supersampled 4x | 3.0e-03 | 0.101 | 72 |
| 256 | supersampled 8x | 1.5e-03 | 0.489 | 288 |
| 256 | quadrature | 9.9e-13 | 0.006 | 4 |
| 512 | summed | 5.6e-03 | 0.010 | 14 |
| 512 | weights 12x12 | 8.7e-06 | 0.009 | 14 |
| 512 | coverage | 3.1e-05 | 0.013 | 16 |
| 512 | supersampled 2x | 3.0e-03 | 0.107 | 72 |
| 512 | supersampled 4x | 1.5e-03 | 0.472 | 288 |
| 512 | quadrature | 4.0e-15 | 0.021 | 13 |
| 1024 | summed | 3.0e-03 | 0.045 | 56 |
| 1024 | weights 12x12 | 1.2e-05 | 0.039 | 56 |
| 1024 | coverage | 9.2e-06 | 0.050 | 65 |
| 1024 | supersampled 2x | 1.5e-03 | 0.527 | 288 |
| 1024 | quadrature | 1.4e-15 | 0.080 | 24 |

Supersampling costs most and helps least: it divides the first-order error by the factor only.

## Other beams

Quadrature: beside the axis (three distances), elliptical beam, diverging beam: 6 of 6 limits met. Largest error 9.2e-07, limit 1e-6.

## The error estimate, and where it fails

`clipped_power` compares with polynomials of degree 3 and with half the nodes. 22 of 23 rows meet the rule "error below estimate, or status not *ok*".

* **Missed and kept:** diverging beam after 250 mm, a = 0.5 w. The relative error is 9.2e-07, 7.6 times the estimate. The row, its reference and its limit are unchanged; the reason is in the next section.
* The estimate covers the integration over the circle and nothing else: not the sampling, window or propagation of the field, and not the theory behind it. It is not a bound.
* Fields with a sharp edge near the circle: the estimate was up to 5.7 times too small. Where it was too small, the status was *caution*. Give the field in front of all openings instead.

| field in front of the circle | error | estimate | status |
|---|---|---|---|
| already cut at 1.02 a | 6.2e-04 | 7.1e-04 | ok |
| already cut at 1.005 a | 3.0e-03 | 1.2e-03 | caution |
| already cut at a | 7.0e-03 | 1.2e-03 | caution |
| already cut at a / 1.5 | 8.1e-03 | 3.3e-02 | unreliable |

The first version of the estimate took the difference of the two integrals. It called all three fields with an edge at or just outside the circle *ok*. It was replaced by the integral of the absolute difference before
the recorded run.

## Why the diverging beam is missed

Earlier texts named the propagation or its sampling as the cause. That was wrong. The scope study (`python -m validation.scope`, package 0.1.1rc4, limits in `validation/scope_limits.json`)
compares the same power with a second reference: a sum over plane waves with the exact square root, by quadrature, without a Fourier transform and without this package.

| calculation | relative difference to the paraxial closed form (reference of the row) | relative difference to a reference of the same theory |
|---|---|---|
| angular spectrum, grid of A06 | 9.2e-07 | 1.5e-12 |
| angular spectrum, half the step | 9.2e-07 | 1.3e-12 |
| angular spectrum, twice the window | 9.2e-07 | 6.2e-13 |
| fresnel, grid of A06 | 2.1e-13 | 2.1e-13 |
| fresnel, half the step | 2.2e-16 | 2.2e-16 |
| fresnel, twice the window | 2.1e-13 | 2.1e-13 |

The row uses `angular_spectrum`, which is exact scalar propagation, and compares it with the Gaussian-beam formula, which is paraxial. For a waist of 0.1 mm after 250 mm the two theories differ by 9.24e-07
in this power. A finer grid or a wider window does not change that, and no estimate made from grids can show it. Compare `fresnel` with paraxial formulas and `angular_spectrum` with exact ones.

## Nested grids: `refine_clipped_power`

An optional diagnostic. It repeats source, propagation and integration with half the sample distance, with twice the window and with both, and lists three changes separately: integration, sampling
and window. It says *converged* or *unresolved*, gives the reasons, keeps the results of all grids and judges in `field_for_propagation` whether the complex field may be used for a further step.

| case | error of the power | status | error of the field | field for a further step |
|---|---|---|---|---|
| diverging beam of A06, angular spectrum | 1.5e-12 | converged | - | - |
| diverging beam of A06, fresnel | 2.1e-13 | converged | 6.7e-16 | ok |
| collimated beam, angular spectrum | 4.9e-11 | converged | - | - |
| collimated beam, fresnel | 4.6e-11 | converged | 1.1e-12 | ok |
| small waist, angular spectrum | 1.2e-09 | converged | - | - |
| small waist, fresnel | 1.2e-09 | converged | 8.6e-16 | ok |
| step too coarse for the waist, angular spectrum | 2.3e-02 | unresolved | - | - |
| step too coarse for the waist, fresnel | 2.3e-02 | unresolved | 7.9e-02 | unreliable |
| step slightly coarse, angular spectrum | 8.5e-06 | unresolved | - | - |
| step slightly coarse, fresnel | 8.5e-06 | unresolved | 1.1e-07 | caution |
| window too small, angular spectrum | 1.5e-03 | unresolved | - | - |
| window too small, fresnel | 1.5e-03 | unresolved | 2.5e-02 | unreliable |
| window slightly small, angular spectrum | 1.6e-10 | converged | - | - |
| window slightly small, fresnel | 1.6e-10 | converged | 9.0e-09 | ok |

References: exact plane-wave sum for the angular spectrum, closed forms for Fresnel; the error of the field is given where a closed form of the field exists. No result called *converged* was wrong by more
than 1e-06 and no field called *ok* by more than 0.001, in these 14 calculations. This is evidence for these cases, not a bound. A difference that is the same on all grids stays invisible, such as the one above.

## Limits of `clipped_power`

* Circular openings inside the window only. For rectangles use `covered_area_w`, where the open share is exact.
* Smooth intensity at the circle.
* It returns a power. The field behind the opening and its summed power do not change.
