"""Sampled scalar fields: grid, light sources, apertures, masks, lenses and aberrations.

Conventions
* Time dependence exp(-i omega t): a wave that travels forward has the phase exp(+i k z), a diverging wave exp(+i k r^2 / 2R).
  (The q parameter of ``beam`` uses the opposite sign, as in the paper of Kogelnik and Li.)
* |u|^2 is the intensity in W/mm^2 and the power is sum |u|^2 dx dy.  The constant phase exp(i k z) of the path is left out.
* Sample i of an axis lies at (i - N // 2) d, so x = 0 is always a sample.
* Positive wavefront error W means additional optical path: phase exp(+i 2 pi W) with W in vacuum waves.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from opticalagent_core.zernike import noll_to_nm, zernike

from .beam import sections
from .checks import Check, grade, need_memory, report, worst
from .quantities import index, read
from .system import CircularAperture, CurvedMirror, CylindricalLens, Interface, RectangularAperture, ThinLens

BAND = 0.9                         # power beyond this fraction of the largest representable frequency counts as aliased
PHASE_STEP = 0.9 * math.pi         # largest trusted phase change between neighbouring samples


@dataclass(frozen=True)
class Grid:
    nx: int
    dx_mm: float
    ny: int | None = None
    dy_mm: float | None = None

    def __post_init__(self):
        put = lambda k, v: object.__setattr__(self, k, v)
        put("dx_mm", read(self.dx_mm, "mm", "sample distance", positive=True))
        put("dy_mm", self.dx_mm if self.dy_mm is None else read(self.dy_mm, "mm", "sample distance", positive=True))
        put("ny", self.nx if self.ny is None else self.ny)
        for k in ("nx", "ny"):
            n = getattr(self, k)
            if isinstance(n, bool) or int(n) != n or n < 8:
                raise ValueError(f"{k} must be a whole number of at least 8")
            put(k, int(n))

    @classmethod
    def square(cls, n: int, width_mm) -> "Grid":
        """``n`` by ``n`` samples over the full width ``width_mm`` = n dx."""
        return cls(n, read(width_mm, "mm", "window width", positive=True) / n)

    @property
    def shape(self) -> tuple[int, int]:
        return self.ny, self.nx                # first array axis is y

    @property
    def width_mm(self) -> tuple[float, float]:
        return self.nx * self.dx_mm, self.ny * self.dy_mm

    @property
    def area(self) -> float:
        return self.dx_mm * self.dy_mm

    @property
    def x(self) -> np.ndarray:
        return (np.arange(self.nx) - self.nx // 2) * self.dx_mm

    @property
    def y(self) -> np.ndarray:
        return (np.arange(self.ny) - self.ny // 2) * self.dy_mm

    def r2(self, center=(0.0, 0.0)) -> np.ndarray:
        return (self.x[None, :] - center[0]) ** 2 + (self.y[:, None] - center[1]) ** 2

    def as_dict(self) -> dict:
        return {"nx": self.nx, "ny": self.ny, "dx_mm": self.dx_mm, "dy_mm": self.dy_mm, "width_x_mm": self.width_mm[0], "width_y_mm": self.width_mm[1]}


@dataclass(frozen=True)
class PowerStep:
    name: str
    before_w: float
    after_w: float
    reason: str = ""
    covered_area_w: float | None = None      # apertures: power weighted with the open area of every cell


@dataclass(frozen=True, eq=False)
class Field:
    u: np.ndarray
    grid: Grid
    wavelength_nm: float
    n: float = 1.0
    z_mm: float = 0.0
    checks: tuple[Check, ...] = ()
    steps: tuple[PowerStep, ...] = ()

    def __post_init__(self):
        put = lambda k, v: object.__setattr__(self, k, v)
        u = np.asarray(self.u, complex)
        if u.shape != self.grid.shape:
            raise ValueError(f"field of shape {u.shape} does not fit the grid {self.grid.shape}")
        if not np.isfinite(u).all():
            raise ValueError("the field contains values that are not finite")
        put("u", u)
        put("wavelength_nm", read(self.wavelength_nm, "nm", "wavelength", positive=True))
        put("n", index(self.n))

    @property
    def wavelength_mm(self) -> float:
        """Wavelength in the medium."""
        return self.wavelength_nm * 1e-6 / self.n

    @property
    def k(self) -> float:
        return 2 * math.pi / self.wavelength_mm

    @property
    def intensity(self) -> np.ndarray:
        return self.u.real ** 2 + self.u.imag ** 2

    @property
    def power_w(self) -> float:
        return float(self.intensity.sum() * self.grid.area)

    @property
    def status(self) -> str:
        """``ok``, ``caution`` or ``unreliable``: the worst check of the whole history."""
        return worst(self.checks)

    def with_step(self, u, name: str, reason: str = "", checks=(), strict: bool = False, **changes) -> "Field":
        checks = tuple(replace(c, step=name) for c in checks)
        report(checks, strict)
        before = self.steps[-1].after_w if self.steps else self.power_w
        new = replace(self, u=u, checks=self.checks + checks, **changes)
        return replace(new, steps=self.steps + (PowerStep(name, before, new.power_w, reason),))

    def summary(self) -> dict:
        return {"grid": self.grid.as_dict(), "wavelength_vacuum_nm": self.wavelength_nm, "refractive_index": self.n, "z_mm": self.z_mm,
                "power_w": self.power_w, "status": self.status, "checks": [c.as_dict() for c in self.checks],
                "power_steps": [{"step": s.name, "power_before_w": s.before_w, "power_after_w": s.after_w,
                                 "reason": s.reason, **({} if s.covered_area_w is None else {"covered_area_power_w": s.covered_area_w})} for s in self.steps]}


# ------------------------------------------------------------------------------------------------ phase sampling
def aliased_fraction(field: Field, extra_phase: np.ndarray | None = None) -> float:
    """Share of the power where the phase changes by more than 0.9 pi between neighbours, once ``extra_phase`` (rad, not wrapped) is
    added.  The present phase is read modulo 2 pi, so the present field itself must be sampled well."""
    I, worst_ = field.intensity, 0.0
    total = I.sum()
    if total == 0:
        return 0.0
    for ax in (0, 1):
        a, b = [slice(None)] * 2, [slice(None)] * 2
        a[ax], b[ax] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        step = np.angle(field.u[b] * np.conj(field.u[a]))
        if extra_phase is not None:
            step = step + (extra_phase[b] - extra_phase[a])
        weight = np.minimum(I[a], I[b])
        worst_ = max(worst_, float(weight[np.abs(step) > PHASE_STEP].sum() / total))
    return worst_


def _phase(field: Field, phase, name: str, strict: bool, wrapped: bool = False) -> Field:
    checks = [] if wrapped else [grade("PHASE_SAMPLING", aliased_fraction(field, phase), 1e-4, 1e-2,
                                       "share of the power where the phase changes too fast for the sample distance")]
    return field.with_step(field.u * np.exp(1j * phase), name, "phase only", checks, strict)


# ------------------------------------------------------------------------------------------------ light sources
def plane_wave(grid: Grid, wavelength_nm, intensity_w_mm2: float = 1.0, n: float = 1.0) -> Field:
    """Uniform wave along z that fills the window.  Its power is that of the window, so cut it with an aperture first."""
    if not (math.isfinite(intensity_w_mm2) and intensity_w_mm2 > 0):
        raise ValueError("intensity must be positive")
    need_memory(grid.nx * grid.ny, 2)
    return Field(np.full(grid.shape, math.sqrt(intensity_w_mm2), complex), grid, wavelength_nm, n)


def gaussian(grid: Grid, beam, power_w: float = 1.0, z_mm=0.0, center_mm=(0.0, 0.0), strict: bool = False) -> Field:
    """Fundamental Gaussian mode of ``beam`` (round or astigmatic) in the plane ``z_mm`` of the beam."""
    two, z = sections(beam), read(z_mm, "mm", "z")
    for s in (two.x, two.y):
        if s.m2 > 1 + 1e-9:
            raise ValueError(f"M^2 = {s.m2:g} does not define a coherent field; sampled propagation needs a known field (M^2 = 1)")
    if not (math.isfinite(power_w) and power_w > 0):
        raise ValueError("power must be positive")
    need_memory(grid.nx * grid.ny, 3)
    wx, wy = two.x.radius_mm(z), two.y.radius_mm(z)
    k = 2 * math.pi / two.x.wavelength_medium_mm
    X, Y = (grid.x - center_mm[0])[None, :], (grid.y - center_mm[1])[:, None]
    cx, cy = (1 / s.curvature_radius_mm(z) for s in (two.x, two.y))
    phase = k / 2 * (cx * X ** 2 + cy * Y ** 2) - (two.x.gouy_rad(z) + two.y.gouy_rad(z)) / 2
    amp = math.sqrt(2 * power_w / (math.pi * wx * wy)) * np.exp(-(X / wx) ** 2 - (Y / wy) ** 2)
    out = Field(amp * np.exp(1j * phase), grid, two.wavelength_nm, two.n, z)
    flat = replace(out, u=amp)
    checks = [resolution(2 * wx / grid.dx_mm, 2 * wy / grid.dy_mm, "samples across the 1/e^2 diameter"),
              grade("WINDOW", max(0.0, 1 - out.power_w / power_w), 1e-4, 1e-2, "share of the beam outside the window"),
              grade("PHASE_SAMPLING", aliased_fraction(flat, phase), 1e-4, 1e-2,
                    "share of the power where the phase changes too fast for the sample distance")]
    checks = tuple(replace(c, step="Gaussian source") for c in checks)
    report(checks, strict)
    return replace(out, checks=checks, steps=(PowerStep("Gaussian source", power_w, out.power_w, "power outside the window"),))


def feature_check(intensity: np.ndarray, grid: Grid) -> Check:
    """Samples across the effective diameter (power squared / sum of squares of the marginal; the 1/e^2 diameter for a Gaussian beam)."""
    n = []
    for ax in (0, 1):
        p = intensity.sum(axis=ax)
        s = float((p * p).sum())
        n.append(2 / math.sqrt(math.pi) * float(p.sum()) ** 2 / s if s > 0 else math.inf)
    return resolution(*n, "samples across the effective diameter of the result")


def resolution(sx: float, sy: float, what: str) -> Check:
    """Graded as sample distance / feature size: caution below 8 samples, unreliable below 4."""
    s = min(sx, sy)
    return grade("RESOLUTION", 1 / s if s > 0 else math.inf, 1 / 8, 1 / 4, f"1 / ({what})")


# ------------------------------------------------------------------------------------------------ apertures and masks
def disk(grid: Grid, radius_mm: float, center=(0.0, 0.0), sub: int = 12) -> np.ndarray:
    """Share of each sample cell that lies inside a circle (0 to 1)."""
    r = np.sqrt(grid.r2(center))
    half = math.hypot(grid.dx_mm, grid.dy_mm) / 2
    out = (r < radius_mm).astype(float)
    iy, ix = np.nonzero(np.abs(r - radius_mm) <= half)
    if iy.size:
        t = (np.arange(sub) + 0.5) / sub - 0.5
        X = grid.x[ix][:, None, None] - center[0] + t[None, None, :] * grid.dx_mm
        Y = grid.y[iy][:, None, None] - center[1] + t[None, :, None] * grid.dy_mm
        out[iy, ix] = (X ** 2 + Y ** 2 <= radius_mm ** 2).mean(axis=(1, 2))
    return out


def rectangle(grid: Grid, wx: float, wy: float, center=(0.0, 0.0)) -> np.ndarray:
    def part(x, w, d):
        return np.clip((w / 2 - np.abs(x)) / d + 0.5, 0, min(1.0, w / d))
    return part(grid.y - center[1], wy, grid.dy_mm)[:, None] * part(grid.x - center[0], wx, grid.dx_mm)[None, :]


def _aperture(field: Field, cover: np.ndarray, samples, name: str, hard: bool, strict: bool) -> Field:
    if hard:
        cover = (cover >= 0.5).astype(float)
    I = field.intensity
    area, summed = float((I * cover).sum() * field.grid.area), float((I * cover ** 2).sum() * field.grid.area)
    checks = [resolution(*samples, "samples across the aperture"),
              grade("RIM_POWER", 1 - summed / area if area > 0 else 0.0, 1e-3, 2e-2, "power missing in the partly covered cells of the rim")]
    new = field.with_step(field.u * cover, name, "blocked by the aperture", checks, strict)
    return replace(new, steps=new.steps[:-1] + (replace(new.steps[-1], covered_area_w=area),))


def circular_aperture(field: Field, radius_mm, center_mm=(0.0, 0.0), hard: bool = False, strict: bool = False) -> Field:
    """Circular opening of RADIUS ``radius_mm``.

    The FIELD in cells on the rim is weighted with the open area, which keeps the diffracted field accurate.  The power summed from the
    samples is then slightly low, by about dx / (3 a) for uniform light; the power step also gives ``covered_area_w``, which does not have
    this error.  ``hard=True`` opens or closes whole cells.
    """
    a = read(radius_mm, "mm", "aperture radius", positive=True)
    return _aperture(field, disk(field.grid, a, center_mm), (2 * a / field.grid.dx_mm, 2 * a / field.grid.dy_mm), "circular aperture", hard, strict)


def rectangular_aperture(field: Field, width_x_mm, width_y_mm, center_mm=(0.0, 0.0), hard: bool = False, strict: bool = False) -> Field:
    """Rectangular opening with FULL widths."""
    wx, wy = read(width_x_mm, "mm", "aperture width", positive=True), read(width_y_mm, "mm", "aperture width", positive=True)
    return _aperture(field, rectangle(field.grid, wx, wy, center_mm), (wx / field.grid.dx_mm, wy / field.grid.dy_mm), "rectangular aperture", hard, strict)


def _values(field: Field, mask, name: str) -> np.ndarray:
    if callable(mask):
        mask = mask(field.grid.x[None, :], field.grid.y[:, None])
    mask = np.asarray(mask)
    if np.iscomplexobj(mask):
        raise ValueError(f"{name} must be real")
    mask = np.broadcast_to(mask.astype(float), field.grid.shape)
    if not np.isfinite(mask).all():
        raise ValueError(f"{name} contains values that are not finite")
    return mask


def amplitude_mask(field: Field, mask) -> Field:
    """Multiply by a FIELD transmission between 0 and 1 (array, or function of x and y in mm).  The intensity gets its square."""
    m = _values(field, mask, "the amplitude mask")
    if m.min() < 0 or m.max() > 1:
        raise ValueError("a passive amplitude mask must stay between 0 and 1")
    return field.with_step(field.u * m, "amplitude mask", "absorbed by the mask")


def phase_mask(field: Field, phase_rad, wrapped: bool = False, strict: bool = False) -> Field:
    """Add a phase in rad (array, or function of x and y in mm).  Say ``wrapped=True`` for a map with 2 pi jumps; its sampling
    cannot be checked, which is recorded as a caution."""
    p = _values(field, phase_rad, "the phase mask")
    out = _phase(field, p, "phase mask", strict, wrapped)
    if wrapped:
        c = Check("PHASE_SAMPLING", "caution", 0.0, 0.0, 0.0, "sampling of a wrapped phase map cannot be checked", "phase mask")
        out = replace(out, checks=out.checks + (c,))
    return out


def aberration(field: Field, pupil_radius_mm, waves_rms: dict, strict: bool = False) -> Field:
    """Zernike wavefront error in vacuum waves RMS over the pupil: ``{noll_index: coefficient}`` (Noll order and normalisation).

    Light outside the pupil radius is refused, because the polynomials are defined inside only.
    """
    a = read(pupil_radius_mm, "mm", "pupil radius", positive=True)
    r = np.sqrt(field.grid.r2())
    edge = max(field.grid.dx_mm, field.grid.dy_mm)
    if float(field.intensity[r > a + edge].sum()) > 1e-9 * float(field.intensity.sum()):
        raise ValueError("there is light outside the pupil radius; apply an aperture first")
    lit = r <= a + 2 * edge
    rho, th, W = r[lit] / a, np.arctan2(*np.broadcast_arrays(field.grid.y[:, None], field.grid.x[None, :]))[lit], np.zeros(field.grid.shape)
    for j, c in waves_rms.items():
        if int(j) != j or not math.isfinite(float(c)):
            raise ValueError("Zernike coefficients need whole Noll indices and finite values")
        noll_to_nm(int(j))
        W[lit] += float(c) * zernike(int(j), rho, th)
    return _phase(field, 2 * math.pi * W, "aberration", strict)


def defocus(field: Field, pupil_radius_mm, waves_edge: float, strict: bool = False) -> Field:
    """Wavefront error ``waves_edge`` rho^2 in vacuum waves (value at the pupil edge, W020; not RMS)."""
    a = read(pupil_radius_mm, "mm", "pupil radius", positive=True)
    return _phase(field, 2 * math.pi * float(waves_edge) * field.grid.r2() / a ** 2, "defocus", strict)


# ------------------------------------------------------------------------------------------------ elements of a system
def element(field: Field, e, strict: bool = False) -> Field:
    """Thin elements of ``system`` acting on a sampled field."""
    g, X2, Y2 = field.grid, field.grid.x[None, :] ** 2, field.grid.y[:, None] ** 2
    if isinstance(e, ThinLens):
        return _phase(field, -field.k / (2 * e.f_mm) * (X2 + Y2), f"lens f = {e.f_mm:g} mm", strict)
    if isinstance(e, CylindricalLens):
        return _phase(field, -field.k / (2 * e.f_mm) * np.broadcast_to(X2 if e.axis == "x" else Y2, g.shape), f"cylindrical lens f = {e.f_mm:g} mm", strict)
    if isinstance(e, CurvedMirror):
        c = math.cos(e.angle_rad)
        return _phase(field, -field.k / e.radius_mm * (X2 / c + Y2 * c), "curved mirror", strict)
    if isinstance(e, Interface):
        k0 = field.k / field.n
        bend = 0.0 if math.isinf(e.radius_mm) else -k0 * (e.n2 - field.n) / (2 * e.radius_mm)
        return replace(_phase(field, bend * (X2 + Y2), "interface (no reflection loss)", strict), n=e.n2)
    if isinstance(e, CircularAperture):
        return circular_aperture(field, e.radius_mm, strict=strict)
    if isinstance(e, RectangularAperture):
        return rectangular_aperture(field, e.width_x_mm, e.width_y_mm, strict=strict)
    raise TypeError(f"{type(e).__name__} has no sampled counterpart")
