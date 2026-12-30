# Methods

Lengths in mm, wavelengths in nm (vacuum), angles in rad, power in W, intensity in W/mm². Text with a unit is converted; text without a unit is refused.

## 1. Gaussian beams

With λ = λ₀ / n, waist radius w₀ (1/e² intensity) and s = z − z_waist:

| quantity | formula |
|---|---|
| Rayleigh range | z_R = π w₀² / (M² λ) |
| radius | w = w₀ √(1 + s²/z_R²) |
| wavefront radius | R = s + z_R²/s; positive behind the waist (diverging) |
| half angle | θ = M² λ / (π w₀), paraxial |
| Gouy phase | ψ = atan(s / z_R), fundamental mode only |
| parameter | q = s + i z_R, so 1/q = 1/R − i M² λ / (π w²) |
| axis intensity | 2P / (π w²), fundamental mode only |

q uses the phase convention exp(+iωt) of Kogelnik and Li. Sampled fields use exp(−iωt); the conversion happens in `field.gaussian`.

**M².** The second-moment radius (two standard deviations) of any paraxial beam follows w² = w₀² + θ² s². M² and one waist fix this curve, but neither profile nor
phase. The same M² can belong to very different beams. For M² > 1 the package therefore returns radii, waists and angles only.

**Widths.** `convert_width` converts between 1/e², 1/e, FWHM and standard deviation of field or intensity. It is valid for a Gaussian profile only.

## 2. ABCD systems

Rays are (height, physical slope). q' = (A q + B) / (C q + D).

| element | matrix |
|---|---|
| space d | 1, d; 0, 1 |
| thin lens, curved mirror (f = R/2) | 1, 0; −1/f, 1 |
| surface n₁ → n₂, radius R > 0 if the centre lies downstream | 1, 0; −(n₂ − n₁)/(n₂ R), n₁/n₂ |
| flat surface at angle θ₁, tangential, r = cos θ₂ / cos θ₁ | r, 0; 0, n₁/(n₂ r) |
| flat surface at angle θ₁, sagittal | 1, 0; 0, n₁/n₂ |
| mirror at angle θ | f = (R/2) cos θ tangential, R/(2 cos θ) sagittal |

The determinant is n₁/n₂ in physical slopes and 1 in reduced slopes (n times slope, `reduced_matrix`; reduced q = q/n).

x is the tangential and y the sagittal section. They are independent only if all principal axes lie along x and y (simple astigmatism).
Curved surfaces at an angle are not included. The Gouy phase of a section is the sum of −arg(A + B/q) over the elements; the fundamental mode gets the mean of both sections.

An aperture does not change the beam in first-order optics. The blocked share is an estimate for an undisturbed Gaussian beam: exp(−2a²/w²) if round, an integral if elliptical.

## 3. Sampled fields

* Sample i of an axis with N samples lies at (i − ⌊N/2⌋) d. The window is N d wide.
* Power = Σ |u|² dx dy. The constant phase exp(ikz) of the path is left out.
* Fourier transform U(f) = ∫ u(x) exp(−i2πfx) dx. Frequencies in 1/mm, spacing 1/(N d), largest frequency 1/(2d). A frequency f belongs to the angle sin θ = λ f.

### Propagation

| function | formula | output grid |
|---|---|---|
| `angular_spectrum` | multiply U by exp(ikz(√(1 − λ²f²) − 1)) | same |
| `fresnel` | multiply U by exp(−iπλz f²) | same |
| `fresnel(output=...)` | exp(iπr₂²/λz)/(iλz) · FT{u exp(iπr₁²/λz)} at f = r₂/(λz) | free |
| `fraunhofer` | the same without the inner factor | free |
| `focal_plane` | the same for z = f directly behind an ideal lens; the lens cancels the inner factor exactly | free |

The first two pad the field with zeros (`pad=2`) and remove components that would travel further sideways than the padded window allows (band limit after Matsushima
and Shimobaba). The others evaluate the sum as two matrix products, which needs no padding and lets you choose the output spacing.

Components with λf > 1 decay (evanescent): their factor is exp(−kz√(λ²f² − 1)) · exp(−ikz). The second part is there because exp(ikz) is left out for all components; the wave itself has
no phase that grows with z. Going backwards they would grow without bound, so they are removed and reported.

### Elements

* Lens: phase −k r²/(2f). Defocus: 2πW ρ², W in waves at the pupil edge. Zernike terms: unit RMS over the pupil (Noll), coefficient in waves RMS.
* Aperture: the field in rim cells is multiplied by the open share of the cell. The diffracted field is then accurate, while the sum of |u|² in rim cells is too small.
  `covered_area_w` in the power step has no such error. `hard=True` opens or closes whole cells.
* `clipped_power(field, radius)`: polar integral of the intensity in front of the opening, interpolated with polynomials of degree 7, with an estimate of the
  integration error (its `scope` says what is not covered). It changes no field.
* `refine_clipped_power(calculate, grid, radius)`: the whole calculation on nested grids. With P1 on the grid used, P2 with half the step, P2' the finer field at the first sample positions and P3 with
  twice the window, it lists |P2 − P2'| (integration), |P2' − P1| (sampling of input and propagation) and |P3 − P1| (window), each relative to P1.
* Curved surface: thin phase with the first-order power, no reflection loss.

## 4. Checks

Every step adds checks with a value and two limits. The status of a field is the worst check of its history: *ok*, *caution* or *unreliable*. Unreliable steps issue a warning, or an
error with `strict=True`, and figures carry the words UNRELIABLE GRID.

| code | value | caution | unreliable |
|---|---|---|---|
| RESOLUTION | sample distance / size of beam, aperture or result | 1/8 | 1/4 |
| PHASE_SAMPLING | power where the phase changes by more than 0.9 π between neighbours | 1e-4 | 1e-2 |
| ALIASING | power above 0.9 of the largest frequency, or the same phase test for the direct sum | 1e-3 | 1e-2 |
| WRAPAROUND | power that would leave the padded window sideways | 1e-3 | 1e-2 |
| WINDOW | power outside the window | 1e-3 (source 1e-4, chosen output 1e-2) | 5e-2 (source 1e-2, chosen output never) |
| EVANESCENT | power that does not propagate | 1e-6 | 1e-2 |
| PARAXIAL | relative field difference between paraxial and exact transfer function | 0.1 | 0.5 |
| FAR_FIELD | relative field error of the far-field approximation | 0.1 | 0.5 |
| REPLICA | output width / period of the sampled sum | 1 | 1 |
| OUTPUT_RESOLUTION | output spacing / (λz / used input width) | 0.5 | 1 |
| RIM_POWER | power missing in rim cells | 1e-3 | 2e-2 |
| POWER | power gained | 1e-3 | 1e-2 |

The limits are engineering choices. A caution often means only that a wide pattern leaves the chosen window.

Before large arrays are allocated the memory is estimated; more than 2 GiB is refused (`set_memory_limit`).

## 5. Numbers from an intensity

* `second_moments`: radius = 2σ. Behind a sharp aperture the ideal moment is infinite, so the value depends on the window; see `outer_share`.
* `width_at`: full width of a cut at a chosen level. The cut runs through the brightest sample. If samples on several lines are equally bright within 1e-9 (rings, flat
  profiles), it runs through the centroid; `center_mm` sets it. If the centre is darker than the level, the result is the width of one side of the ring. `encircled_energy`: give the total power yourself if light lies outside the window.
* `detector`: exact overlap of uniform cells with square pixels, no noise.
* `converge`: doubles the grid until a value settles. This is evidence, not proof.

Choosing a grid: for a lens f and the largest used radius r, dx < λf/(2r); the window should hold at least 4 w to each side. `suggest_grid` applies both.

Speed on one desktop computer, Python 3.12:

| calculation | time | memory |
|---|---|---|
| first order, telescope | 0.1 ms | |
| angular spectrum 256², 512², 1024², 2048² (padded to twice the size) | 0.05, 0.2, 1.1, 4.7 s | 21, 82, 328, 1312 MiB |
| focal plane 512² to 256² | 0.09 s | 26 MiB |

Use 256 or 512 samples for interactive work and 1024 or more for a final check.
