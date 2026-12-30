"""Free-space propagation of sampled scalar fields.

Fourier transform: U(fx, fy) = integral u(x, y) exp(-i 2 pi (fx x + fy y)) dx dy, frequencies in 1/mm, spacing 1 / (N d), largest
frequency 1 / (2 d).  With the time dependence exp(-i omega t) a component travels at the angle sin(theta) = lambda f.

Same grid (transfer function, FFT with zero padding)
  angular_spectrum   H = exp(i k z (sqrt(1 - lambda^2 f^2) - 1)), exact for a scalar field in a uniform medium
  fresnel            H = exp(-i pi lambda z f^2), paraxial
Free output grid (direct sum, evaluated as a matrix Fourier transform; no wraparound, output spacing chosen freely)
  fresnel(output=)   u2 = exp(i pi r2^2 / lambda z) / (i lambda z)  FT{ u1 exp(i pi r1^2 / lambda z) }  at f = r2 / (lambda z)
  fraunhofer         the same without the input factor; far field
  focal_plane        back focal plane of an ideal thin lens, where the lens cancels the input factor exactly
The factor exp(i k z) is left out everywhere.
"""
from __future__ import annotations

import math

import numpy as np

from .checks import grade, need_memory
from .field import BAND, Field, Grid, aliased_fraction, element, feature_check
from .quantities import read
from .system import Space, System

EXTENT = 0.999                     # power share that defines the used width of the input
DEFAULT = 256                      # samples of an output grid that is not given: eight per wavelength x distance / used width


def _spectrum_grid(nx, ny, g: Grid):
    return np.fft.fftfreq(nx, g.dx_mm)[None, :], np.fft.fftfreq(ny, g.dy_mm)[:, None]


def _share(P, where, total) -> float:
    return float(P[np.broadcast_to(where, P.shape)].sum() / total) if total > 0 else 0.0


def _fold(P) -> np.ndarray:
    """Adds the values at +f and -f on both axes of an FFT array: result for the frequencies 0 to the largest one."""
    for ax in (0, 1):
        P = np.moveaxis(P, ax, 0)
        n, m = P.shape[0], P.shape[0] // 2 + 1
        q = P[:m].copy()
        q[1:n - m + 1] += P[:m - 1:-1]
        P = np.moveaxis(q, 0, ax)
    return P


def _multiply(U, H) -> None:
    """U *= H in place, where H holds the frequencies from 0 up and is even on both axes."""
    (ny, nx), (my, mx) = U.shape, H.shape
    for uy, hy in ((slice(None, my), slice(None)), (slice(my, None), slice(ny - my, 0, -1))):
        U[uy, :mx] *= H[hy]
        U[uy, mx:] *= H[hy, nx - mx:0:-1]


def _outside(P, x, y, total) -> float:
    """Share of the power where a condition on fx or a condition on fy holds."""
    return max(0.0, 1 - float(P[~y[:, 0]][:, ~x[0]].sum()) / total) if total > 0 and (x.any() or y.any()) else 0.0


def _relative_difference(P, total, phase) -> float:
    """|| (exp(i phase) - 1) U || / || U || for a phase error that is weighted with the power P."""
    return math.sqrt(float((P * (2 - 2 * np.cos(phase))).sum() / total)) if total > 0 else 0.0


def _paraxial_error(k, lam2f2, z):
    s = np.minimum(lam2f2, 1.0)
    return k * z * (np.sqrt(1 - s) - 1 + s / 2)


PARAXIAL = "relative field difference between the paraxial and the exact transfer function"


def _transfer(field: Field, z, exact: bool, pad: int, band_limit: bool, strict: bool) -> Field:
    z = read(z, "mm", "distance")
    if isinstance(pad, bool) or int(pad) != pad or pad < 1:
        raise ValueError("pad must be a whole number of at least 1")
    g, lam, k = field.grid, field.wavelength_mm, field.k
    nx, ny = int(pad) * g.nx, int(pad) * g.ny
    need_memory(nx * ny)
    name = f"{'angular spectrum' if exact else 'Fresnel transfer'} {z:g} mm"
    if z == 0:
        return field.with_step(field.u, name)
    U = np.zeros((ny, nx), complex)
    U[:g.ny, :g.nx] = field.u                                  # the position in the padded array only shifts input and output together
    U[:g.ny] = np.fft.fft(U[:g.ny], axis=1)                    # the other rows are zero
    U = np.fft.fft(U, axis=0)
    P = _fold(U.real ** 2 + U.imag ** 2)                       # the transfer function depends on |fx| and |fy| only, so a quarter of it is enough
    fx, fy = np.arange(P.shape[1])[None, :] / (nx * g.dx_mm), np.arange(P.shape[0])[:, None] / (ny * g.dy_mm)
    s = (lam * fx) ** 2 + (lam * fy) ** 2
    total = float(P.sum())
    checks = [grade("ALIASING", _outside(P, fx > BAND * 0.5 / g.dx_mm, fy > BAND * 0.5 / g.dy_mm, total), 1e-3, 1e-2,
                    "share of the power close to the largest frequency of the grid")]
    decays = (0.5 * lam / g.dx_mm) ** 2 + (0.5 * lam / g.dy_mm) ** 2 >= 1
    gone = s >= 1 if decays else None
    if decays:
        checks.append(grade("EVANESCENT", _share(P, gone, total), 1e-6, 1e-2, "share of the power in components that do not propagate"))
    if exact:
        root = np.sqrt(np.abs(1 - s))
        H = np.exp(1j * k * z * (root - 1))
        if decays:                                             # exp(i k z) is left out here too
            H[gone] = np.exp(-abs(k * z) * root[gone] - 1j * k * z) if z > 0 else 0.0
        # a component must not travel further sideways than the padded window allows (Matsushima and Shimobaba 2009)
        far_x = lam * fx * math.sqrt((2 * z / (nx * g.dx_mm)) ** 2 + 1) > 1
        far_y = lam * fy * math.sqrt((2 * z / (ny * g.dy_mm)) ** 2 + 1) > 1
    else:
        H = np.exp(-1j * math.pi * z * lam * fx ** 2) * np.exp(-1j * math.pi * z * lam * fy ** 2)
        far_x, far_y = 2 * lam * abs(z) * fx > nx * g.dx_mm, 2 * lam * abs(z) * fy > ny * g.dy_mm
        checks.append(grade("PARAXIAL", _relative_difference(P, total, _paraxial_error(k, s, z)), 0.1, 0.5, PARAXIAL))
    if decays:                                                 # an evanescent component decays, it does not travel sideways
        far = (far_x | far_y) & ~gone
        lost = _share(P, far, total)
        if band_limit:
            H[far] = 0
    else:
        lost = _outside(P, far_x, far_y, total)
        if band_limit:
            H[:, far_x[0]] = 0
            H[far_y[:, 0]] = 0
    checks.append(grade("WRAPAROUND", lost, 1e-3, 1e-2,
                        "share of the power that leaves the padded window sideways " + ("(removed)" if band_limit else "(comes back on the other side)")))
    kept = float((P * (H.real ** 2 + H.imag ** 2)).sum()) / (nx * ny)      # power in the whole padded window, by Parseval's theorem
    _multiply(U, H)
    del P, H
    out = np.fft.ifft(np.fft.ifft(U, axis=0)[:g.ny], axis=1)[:, :g.nx].copy()
    inside = float((out.real ** 2 + out.imag ** 2).sum())
    checks.append(grade("WINDOW", max(0.0, 1 - inside / kept) if kept > 0 else 0.0, 1e-3, 5e-2, "share of the power outside the output window"))
    checks.append(feature_check(out.real ** 2 + out.imag ** 2, g))
    return field.with_step(out, name, "left the window, evanescent or removed", checks, strict, z_mm=field.z_mm + z)


def angular_spectrum(field: Field, z_mm, pad: int = 2, band_limit: bool = True, strict: bool = False) -> Field:
    """Propagate by ``z_mm`` on the same grid.  Negative distances go back; evanescent components cannot be recovered and are removed."""
    return _transfer(field, z_mm, True, pad, band_limit, strict)


def used_width(field: Field) -> tuple[float, float]:
    """Full widths, centred on the axis, that contain 99.9 % of the power in x and in y."""
    I, out = field.intensity, []
    for ax, c, d in ((0, field.grid.x, field.grid.dx_mm), (1, field.grid.y, field.grid.dy_mm)):
        p = I.sum(axis=ax)
        order = np.argsort(np.abs(c), kind="stable")
        cum = np.cumsum(p[order])
        k = min(int(np.searchsorted(cum, EXTENT * cum[-1])), c.size - 1)
        out.append(2 * abs(float(c[order][k])) + d)
    return tuple(out)


def matrix_transform(u, g: Grid, fx, fy) -> np.ndarray:
    """integral u exp(-i 2 pi (fx x + fy y)) dx dy for free lists of frequencies."""
    return (np.exp(-2j * math.pi * np.outer(fy, g.y)) @ u) @ np.exp(-2j * math.pi * np.outer(g.x, fx)) * g.area


def _chirp(g: Grid, c: float) -> np.ndarray:
    """exp(i c (x^2 + y^2)) as a product of two short lists."""
    return np.exp(1j * c * g.x ** 2)[None, :] * np.exp(1j * c * g.y ** 2)[:, None]


def _direct(field: Field, z: float, output: Grid | None, mode: str, name: str, strict: bool) -> Field:
    g, lam, k = field.grid, field.wavelength_mm, field.k
    period = lam * abs(z) / g.dx_mm, lam * abs(z) / g.dy_mm    # the sampled sum repeats with this period in the output plane
    wide = used_width(field)
    out = output or Grid(DEFAULT, min(lam * abs(z) / (8 * wide[0]), period[0] / DEFAULT), DEFAULT, min(lam * abs(z) / (8 * wide[1]), period[1] / DEFAULT))
    need_memory(g.nx * g.ny + out.nx * out.ny + out.nx * g.nx + out.ny * g.ny, 3)
    r2 = g.r2()
    chirp = k * r2 / (2 * z)
    I = field.intensity
    total = float(I.sum())
    checks = [grade("ALIASING", aliased_fraction(field, chirp if mode == "fresnel" else None), 1e-3, 1e-2,
                    "share of the power where the integrand changes too fast for the sample distance")]
    if mode == "fraunhofer":
        mean = float((I * chirp).sum() / total) if total else 0.0
        checks.append(grade("FAR_FIELD", _relative_difference(I, total, chirp - mean), 0.1, 0.5, "relative field error caused by the far-field approximation"))
    if mode != "fraunhofer":
        u = field.u * np.exp(-1j * chirp) if mode == "focal" else field.u
        if mode == "focal" and aliased_fraction(field, -chirp) > 1e-2:          # estimate the angles from the geometry instead
            s, P, tot = r2 / z ** 2, I, total
        else:
            U = np.fft.fft2(u)
            fx, fy = _spectrum_grid(g.nx, g.ny, g)
            s, P = (lam * fx) ** 2 + (lam * fy) ** 2, U.real ** 2 + U.imag ** 2
            tot = float(P.sum())
        checks.append(grade("PARAXIAL", _relative_difference(P, tot, _paraxial_error(k, s, z)), 0.1, 0.5, PARAXIAL))
    ratio = max(out.width_mm[0] / period[0], out.width_mm[1] / period[1])
    checks.append(grade("REPLICA", ratio, 1.0 + 1e-9, 1.0 + 1e-9, "output width / period of the sampled sum"))
    checks.append(grade("OUTPUT_RESOLUTION", max(out.dx_mm * wide[0], out.dy_mm * wide[1]) / (lam * abs(z)), 0.5, 1.0,
                        "output sample distance / (wavelength x distance / used input width)"))
    u1 = field.u * _chirp(g, k / (2 * z)) if mode == "fresnel" else field.u
    lz = lam * z
    u2 = matrix_transform(u1, g, out.x / lz, out.y / lz)
    u2 *= _chirp(out, k / (2 * z)) / (1j * lz)
    before = field.power_w
    new = field.with_step(u2, name, "outside the output grid", (), grid=out, z_mm=field.z_mm + z)
    checks.append(grade("WINDOW", max(0.0, 1 - new.power_w / before) if before > 0 else 0.0, 1e-2, 1.0, "share of the power outside the output grid"))
    checks.append(grade("POWER", max(0.0, new.power_w / before - 1) if before > 0 else 0.0, 1e-3, 1e-2, "power gained, which free space cannot do"))
    checks.append(feature_check(new.intensity, out))
    return field.with_step(u2, name, "outside the output grid", checks, strict, grid=out, z_mm=field.z_mm + z)


def fresnel(field: Field, z_mm, output: Grid | None = None, pad: int = 2, band_limit: bool = True, strict: bool = False) -> Field:
    """Paraxial propagation: on the same grid, or onto ``output`` with the direct sum."""
    if output is None:
        return _transfer(field, z_mm, False, pad, band_limit, strict)
    z = read(z_mm, "mm", "distance", nonzero=True)
    return _direct(field, z, output, "fresnel", f"Fresnel integral {z:g} mm", strict)


def fraunhofer(field: Field, z_mm, output: Grid | None = None, strict: bool = False) -> Field:
    """Far field.  FAR_FIELD tells whether the distance is large enough.  Without ``output`` a grid is chosen that resolves the central pattern."""
    z = read(z_mm, "mm", "distance", nonzero=True)
    return _direct(field, z, output, "fraunhofer", f"Fraunhofer {z:g} mm", strict)


def focal_plane(field: Field, f_mm, output: Grid | None = None, strict: bool = False) -> Field:
    """Field in the back focal plane of an ideal thin lens (f > 0) that stands in the plane of ``field``.

    The fast lens phase never has to be sampled, so a coarse pupil grid is enough.
    """
    f = read(f_mm, "mm", "focal length", positive=True)
    return _direct(field, f, output, "focal", f"lens f = {f:g} mm to its focal plane", strict)


def run(field: Field, system: System, outputs: dict | None = None, method: str = "angular_spectrum", strict: bool = False) -> list[Field]:
    """Send a sampled field through the elements of a first-order ``System``; returns the field behind every element.

    ``outputs`` gives a new grid for a ``Space`` by its position in the list (0 = first element); the direct Fresnel sum is used there.
    """
    if method not in ("angular_spectrum", "fresnel"):
        raise ValueError("method must be 'angular_spectrum' or 'fresnel'")
    outputs = dict(outputs or {})
    wrong = [i for i in outputs if not (0 <= i < len(system.elements) and isinstance(system.elements[i], Space))]
    if wrong:
        raise ValueError(f"outputs {wrong} do not belong to a Space")
    if abs(field.n - system.n_in) > 1e-12:
        raise ValueError("field and system start in different media")
    planes = [field]
    for i, e in enumerate(system.elements):
        if isinstance(e, Space):
            if i in outputs:
                field = fresnel(field, e.length_mm, outputs[i], strict=strict)
            elif e.length_mm > 0:
                field = (angular_spectrum if method == "angular_spectrum" else fresnel)(field, e.length_mm, strict=strict)
        else:
            field = element(field, e, strict)
        planes.append(field)
    return planes


def suggest_grid(radius_mm, half_angle_rad, wavelength_nm, n: float = 1.0, window: float = 4.0, oversampling: float = 1.5) -> Grid:
    """Square grid for a beam of 1/e^2 RADIUS ``radius_mm`` whose steepest used ray has ``half_angle_rad``.

    The window is ``window`` radii to each side.  The sample distance is lambda / (2 sin(angle)) divided by ``oversampling``, and at
    most a sixteenth of the diameter.
    """
    w = read(radius_mm, "mm", "radius", positive=True)
    a = read(half_angle_rad, "rad", "half angle", positive=True)
    lam = read(wavelength_nm, "nm", "wavelength", positive=True) * 1e-6 / n
    if a >= math.pi / 2 or window <= 0 or oversampling < 1:
        raise ValueError("the angle must be below 90 degrees, the window positive and the oversampling at least 1")
    dx = min(lam / (2 * math.sin(a)) / oversampling, w / 8)
    need = max(16, math.ceil(2 * window * w / dx - 1e-9))
    size = min(m for a in range(40) for b in range(4) for c in range(3) if (m := 2 ** (a + 1) * 3 ** b * 5 ** c) >= need)      # quick FFT sizes
    return Grid.square(size, 2 * window * w)
