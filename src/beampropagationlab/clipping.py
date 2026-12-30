"""Power through a circular opening, integrated over the exact circle instead of summed over samples.

``circular_aperture`` weights the FIELD of a rim cell with its open share c, so the summed power contains c^2 where the true power
contains c.  No weight can serve both: diffraction needs c, power needs c^(1/2).  ``clipped_power`` therefore leaves the field alone and
integrates the intensity IN FRONT of the opening.  Its error estimate covers that integration and nothing else.  ``refine_clipped_power``
repeats the whole calculation on nested grids and lists the parts of the numerical error separately.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np

from .checks import LEVELS, MemoryLimitError, SamplingError, grade
from .field import Field, Grid
from .quantities import read

METHODS = ("quadrature", "coverage")
BLOCK = 1 << 14                    # points per block, which bounds the memory
SCOPE = ("integration over the circle only; not included: errors that the field already has from its sampling, its window or the propagation, "
         "and the difference between the paraxial and the exact theory.  An estimate, not a bound")
MODEL = "nested grids cannot show an error that is the same on every grid, for example that of the paraxial approximation or of wrong input data"


@dataclass(frozen=True)
class ClippedPower:
    power_w: float
    error_estimate_w: float | None   # of the INTEGRATION, from a coarser calculation; evidence, not a bound (see ``scope``)
    method: str
    points: int
    field_status: str = "ok"         # worst check of the field that was given; "ok" does not prove that the field is right
    scope = SCOPE

    @property
    def status(self) -> str:
        """Status of the INTEGRATION: ``ok`` up to an estimated relative error of 1e-3, ``unreliable`` above 1e-2, ``caution`` between or
        without an estimate.  The state of the field is in ``field_status``."""
        if self.error_estimate_w is None:
            return "caution"
        return grade("CLIPPED_POWER", self.error_estimate_w / self.power_w if self.power_w > 0 else math.inf, 1e-3, 1e-2, "").level

    def as_dict(self) -> dict:
        return {"power_w": self.power_w, "integration_error_estimate_w": self.error_estimate_w, "integration_status": self.status,
                "field_status": self.field_status, "method": self.method, "points": self.points, "scope_of_the_estimate": self.scope}


def circle_coverage(grid: Grid, radius_mm: float, center_mm=(0.0, 0.0)) -> np.ndarray:
    """Share of each sample cell inside a circle, in closed form (0 to 1)."""
    a = float(radius_mm)

    def corner(x, y):
        """Area of the disc inside the rectangle from its centre to (x, y), with the sign of x y."""
        s, x, y = np.sign(x) * np.sign(y), np.minimum(np.abs(x), a), np.minimum(np.abs(y), a)
        part = lambda t: (t * np.sqrt(np.maximum(a * a - t * t, 0)) + a * a * np.arcsin(t / a)) / 2
        cut = np.sqrt(np.maximum(a * a - y * y, 0))
        return s * np.where(x <= cut, x * y, cut * y + part(x) - part(np.minimum(cut, x)))
    edges = lambda c, d, mid: np.append(c - d / 2, c[-1] + d / 2) - mid
    F = corner(edges(grid.x, grid.dx_mm, center_mm[0])[None, :], edges(grid.y, grid.dy_mm, center_mm[1])[:, None])
    return np.clip(np.diff(np.diff(F, axis=0), axis=1) / grid.area, 0, 1)


def _stencil(p, first, d, n, order):
    """First index and Lagrange weights of the ``order`` samples around every point ``p``."""
    t = (p - first) / d
    i = np.clip(np.floor(t).astype(int) - order // 2 + 1, 0, n - order)
    t = (t - i)[:, None]
    w = np.ones((p.size, order))
    for j in range(order):
        for m in range(order):
            if m != j:
                w[:, j] *= (t[:, 0] - m) / (j - m)
    return i[:, None] + np.arange(order), w


def _polar(I, g: Grid, a, center, nr, nt) -> tuple[float, float]:
    """Gauss-Legendre rule in the radius and trapezium rule in the angle, intensity from local polynomials of degree 7.

    Second value: integral of the ABSOLUTE difference to polynomials of degree 3, so that errors of opposite sign along a sharp edge add up.
    """
    r, wr = np.polynomial.legendre.leggauss(nr)
    r, wr = a / 2 * (r + 1), a / 2 * wr
    t, total, spread = 2 * math.pi * (np.arange(nt) + 0.5) / nt, 0.0, 0.0
    step = max(1, BLOCK // nt)
    for k in range(0, nr, step):
        q = r[k:k + step, None]
        x, y, w = (center[0] + q * np.cos(t)).ravel(), (center[1] + q * np.sin(t)).ravel(), np.repeat(q[:, 0] * wr[k:k + step], nt)
        v = []
        for order in (8, 4):
            (ix, wx), (iy, wy) = _stencil(x, g.x[0], g.dx_mm, g.nx, order), _stencil(y, g.y[0], g.dy_mm, g.ny, order)
            v.append(np.einsum("pi,pij,pj->p", wy, I[iy[:, :, None], ix[:, None, :]], wx))
        total += float(w @ v[0])
        spread += float(w @ np.abs(v[0] - v[1]))
    return total * 2 * math.pi / nt, spread * 2 * math.pi / nt


def clipped_power(field: Field, radius_mm, center_mm=(0.0, 0.0), method: str = "quadrature") -> ClippedPower:
    """Power of ``field`` that falls into a circle of RADIUS ``radius_mm``.  Give the field in front of the aperture, not behind it.

    ``quadrature``  polar integration of the interpolated intensity, with an estimate of the integration error (not of errors that the
                    field already has).  The circle must lie inside the window.
    ``coverage``    sum of intensity x open share of the cell, open share in closed form.  Second order in the sample distance, no estimate.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    a = read(radius_mm, "mm", "aperture radius", positive=True)
    center = tuple(read(v, "mm", "aperture centre") for v in center_mm)
    g, I = field.grid, field.intensity
    if method == "coverage":
        return ClippedPower(float((I * circle_coverage(g, a, center)).sum() * g.area), None, method, I.size, field.status)
    if center[0] - a < g.x[0] or center[0] + a > g.x[-1] or center[1] - a < g.y[0] or center[1] + a > g.y[-1]:
        raise ValueError("the circle does not lie inside the window; use method='coverage' or a larger window")
    n = math.ceil(a / min(g.dx_mm, g.dy_mm))
    nr, nt = max(16, n), max(64, 8 * n)
    best, spread = _polar(I, g, a, center, nr, nt)
    fewer = _polar(I, g, a, center, nr // 2, nt // 2)[0]
    return ClippedPower(best, spread + abs(best - fewer), method, nr * nt, field.status)


def _difference(a, b) -> float:
    """|| a - b || / || b ||"""
    size = float(np.linalg.norm(b))
    return float(np.linalg.norm(a - b)) / size if size > 0 else math.inf


def refine_clipped_power(calculate, grid: Grid, radius_mm, center_mm=(0.0, 0.0), tolerance: float = 1e-6, field_tolerance: float = 1e-3) -> dict:
    """Optional diagnostic: the whole calculation again with half the sample distance, with twice the window, and with both.

    ``calculate(grid)`` returns the field in front of the opening on exactly the grid that it is given.  Source and propagation must be inside
    it; otherwise their errors stay hidden.  Relative changes of the power:

    ``integration``  same finer field, all samples against every second one
    ``sampling``     finer field at the first sample positions against the first field: sampling of the input and of the propagation
    ``window``       twice the window against the first one

    ``status`` is "converged" when no change exceeds ``tolerance``, all integrations are ok and no field is unreliable; in every other case,
    also when a grid needs too much memory, it is "unresolved" and ``reasons`` says why.  The complex field is judged separately, because a
    right power does not make a right phase: ``field_for_propagation`` is "ok" up to a relative change of ``field_tolerance``, "unreliable"
    above ten times that, and never better than the checks of the first field.
    """
    if not (0 < tolerance < 1 and 0 < field_tolerance < 0.1):
        raise ValueError("tolerance must lie between 0 and 1, field_tolerance between 0 and 0.1")
    if grid.nx % 2 or grid.ny % 2:
        raise ValueError("nested grids need an even number of samples on both axes")
    rows, reasons, fields, power = [], [], {}, {}
    for name, wide, fine in (("used", 1, 1), ("half the step", 1, 2), ("twice the window", 2, 1), ("both", 2, 2)):
        g = Grid(wide * fine * grid.nx, grid.dx_mm / fine, wide * fine * grid.ny, grid.dy_mm / fine)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")                # the status of every grid is in the table
                f = calculate(g)
        except (MemoryLimitError, SamplingError) as e:
            if name == "used":
                raise
            reasons.append(f"{name}: {e}")
            continue
        if f.grid != g:
            raise ValueError("calculate must return its field on the grid that it was given")
        p = clipped_power(f, radius_mm, center_mm)
        power[name] = p.power_w
        first = power["used"]
        rows.append({"grid": name, "nx": g.nx, "ny": g.ny, "dx_mm": g.dx_mm, "dy_mm": g.dy_mm, **p.as_dict(),
                     "relative_change": abs(p.power_w - first) / first if first > 0 else math.inf})
        if p.status != "ok":
            reasons.append(f"{name}: the integration is {p.status}")
        if f.status == "unreliable":
            reasons.append(f"{name}: the field is unreliable")
        if name != "both":
            fields[name] = f
    used, first = fields["used"], power["used"]
    change, field_change = dict.fromkeys(("integration", "sampling", "window")), dict.fromkeys(("sampling", "window"))
    if "half the step" in fields:
        same = Field(fields["half the step"].u[::2, ::2], grid, used.wavelength_nm, used.n)
        at_first = clipped_power(same, radius_mm, center_mm).power_w
        change["integration"], change["sampling"] = abs(power["half the step"] - at_first), abs(at_first - first)
        field_change["sampling"] = _difference(used.u, same.u)
    if "twice the window" in fields:
        change["window"] = abs(power["twice the window"] - first)
        y, x = grid.ny // 2, grid.nx // 2
        field_change["window"] = _difference(used.u, fields["twice the window"].u[y:y + grid.ny, x:x + grid.nx])
    change = {k: None if v is None else v / first if first > 0 else math.inf for k, v in change.items()}
    for k, v in (*change.items(), ("both", rows[-1]["relative_change"] if rows[-1]["grid"] == "both" else None)):
        if v is not None and not v <= tolerance:
            reasons.append(f"{k}: relative change {v:.2g} of the power exceeds {tolerance:g}")
    known = [v for v in field_change.values() if v is not None]
    level = "caution" if len(known) < 2 else "ok"
    if known:
        level = max(level, grade("FIELD", max(known), field_tolerance, 10 * field_tolerance, "").level, key=LEVELS.index)
    return {"status": "unresolved" if reasons else "converged", "reasons": reasons, "power_w": first, "relative_change_of_the_power": change,
            "relative_change_of_the_field": field_change, "field_for_propagation": max(level, used.status, key=LEVELS.index), "not_covered": MODEL, "rows": rows}
