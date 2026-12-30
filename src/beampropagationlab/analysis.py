"""Numbers read from a sampled intensity: centroid, second moments, widths, encircled energy, detector pixels."""
from __future__ import annotations

import math

import numpy as np

from .field import Field, Grid, disk
from .quantities import read

TIE = 1e-9          # samples count as equally bright within this relative difference; far above rounding, far below a visible difference


def _weights(field: Field):
    I = field.intensity
    t = float(I.sum())
    if not t > 0:
        raise ValueError("the field carries no power")
    return I, t


def centroid(field: Field) -> tuple[float, float]:
    I, t = _weights(field)
    return float(I.sum(axis=0) @ field.grid.x / t), float(I.sum(axis=1) @ field.grid.y / t)


def second_moments(field: Field) -> dict:
    """Centred second moments.  ``radius_*_mm`` = 2 sigma, which equals the 1/e^2 radius for a Gaussian profile only.

    Light far from the axis counts strongly.  Behind a sharp aperture the moment of the ideal pattern is infinite, so the
    value then depends on the window; ``outer_share`` is the part of the moment that comes from the outer tenth of the window.
    """
    I, t = _weights(field)
    cx, cy = centroid(field)
    x, y = field.grid.x - cx, field.grid.y - cy
    px, py = I.sum(axis=0) / t, I.sum(axis=1) / t
    xx, yy, xy = float(px @ x ** 2), float(py @ y ** 2), float(y @ I @ x / t)
    edge = lambda p, c, half: float((p * c ** 2)[np.abs(c) > 0.9 * half].sum() / max(float(p @ c ** 2), 1e-300))
    outer = max(edge(px, x, field.grid.width_mm[0] / 2), edge(py, y, field.grid.width_mm[1] / 2))
    return {"xx_mm2": xx, "yy_mm2": yy, "xy_mm2": xy, "radius_x_mm": 2 * math.sqrt(xx), "radius_y_mm": 2 * math.sqrt(yy), "outer_share": outer}


def axis_value(field: Field) -> float:
    """Intensity on the axis x = y = 0 (always a sample)."""
    return float(field.intensity[field.grid.ny // 2, field.grid.nx // 2])


def cut(field: Field, axis: str = "x") -> tuple[np.ndarray, np.ndarray]:
    """Coordinate and intensity along a line through the axis."""
    if axis == "x":
        return field.grid.x, field.intensity[field.grid.ny // 2]
    if axis == "y":
        return field.grid.y, field.intensity[:, field.grid.nx // 2]
    raise ValueError("axis must be 'x' or 'y'")


def _line(field: Field, I: np.ndarray, level: float, axis: str, center_mm) -> np.ndarray:
    """Profile along ``axis``; see ``width_at`` for the choice of the line."""
    across, lines = (field.grid.y, I) if axis == "x" else (field.grid.x, I.T)
    if center_mm is not None:
        at = float(center_mm[1 if axis == "x" else 0])
        if not across[0] <= at <= across[-1]:
            raise ValueError("center_mm lies outside the window")
        return lines[int(np.argmin(np.abs(across - at)))]
    peak = lines.max(axis=1)
    bright = np.flatnonzero(peak >= peak.max() * (1 - TIE))
    if bright.size == 1:
        return lines[bright[0]]
    i = int(np.argmin(np.abs(across - centroid(field)[1 if axis == "x" else 0])))
    if not peak[i] > level * peak.max():
        raise ValueError("the field has equally bright separate spots; choose the line with center_mm")
    return lines[i]


def width_at(field: Field, level: float = math.exp(-2), axis: str = "x", center_mm=None) -> float:
    """FULL width where the intensity falls to ``level`` of the maximum of a cut (first crossing from the maximum of the cut outwards,
    linear interpolation of the logarithm).  ``level=0.5`` is the FWHM.

    The cut runs through the brightest sample.  Rings and flat profiles have equally bright samples (within 1e-9) on several lines;
    then the cut runs through the centroid, so that rounding does not choose the line.  ``center_mm=(x, y)`` sets the line yourself.
    """
    if not 0 < level < 1:
        raise ValueError("level must lie between 0 and 1")
    if axis not in ("x", "y"):
        raise ValueError("axis must be 'x' or 'y'")
    I, _ = _weights(field)
    c, p = field.grid.x if axis == "x" else field.grid.y, _line(field, I, level, axis, center_mm)
    if not p.max() > 0:
        raise ValueError("the chosen line carries no light")
    p = np.log(np.maximum(p / p.max(), 1e-300))
    m, goal, ends = int(np.argmax(p)), math.log(level), []
    for step in (1, -1):
        i = m
        while p[i] > goal:
            i += step
            if not 0 <= i < p.size:
                raise ValueError("the profile does not fall to this level inside the window")
        j = i - step
        ends.append(c[j] + (c[i] - c[j]) * (goal - p[j]) / (p[i] - p[j]))
    return float(abs(ends[0] - ends[1]))


def encircled_energy(field: Field, radii_mm, center_mm=(0.0, 0.0), total_w: float | None = None) -> np.ndarray:
    """Power inside circles of the given RADII divided by ``total_w``.

    ``total_w`` should be the power that enters the plane.  The default is the power inside the window, which gives too large values
    when light falls outside.
    """
    total = field.power_w if total_w is None else float(total_w)
    if not total > 0:
        raise ValueError("the total power must be positive")
    I, g, out = field.intensity, field.grid, []
    half = min((g.nx - g.nx // 2 - 1) * g.dx_mm - abs(center_mm[0]), (g.ny - g.ny // 2 - 1) * g.dy_mm - abs(center_mm[1]))
    for r in np.atleast_1d(np.asarray(radii_mm, float)):
        if not 0 < r <= half * (1 + 1e-9):
            raise ValueError(f"radius {r:g} mm does not fit into the window (largest {half:g} mm)")
        out.append(float((I * disk(g, r, center_mm)).sum() * g.area / total))
    return np.array(out)


def detector(field: Field, pixel_mm, pixels: tuple[int, int] | int, center_mm=(0.0, 0.0)) -> dict:
    """Power (W) that falls on every pixel of an ideal detector: 100 % fill factor, no noise.

    Each sample is treated as a uniform cell, so the power inside the detector is kept exactly.
    """
    p = read(pixel_mm, "mm", "pixel size", positive=True)
    nx, ny = (pixels, pixels) if isinstance(pixels, int) else pixels
    if nx < 1 or ny < 1:
        raise ValueError("the detector needs at least one pixel")
    g = field.grid

    def overlap(c, d, n, mid):
        lo = (np.arange(n) - n / 2) * p + mid
        return np.clip(np.minimum(lo[:, None] + p, c + d / 2) - np.maximum(lo[:, None], c - d / 2), 0, None) / d
    power = overlap(g.y, g.dy_mm, ny, center_mm[1]) @ field.intensity @ overlap(g.x, g.dx_mm, nx, center_mm[0]).T * g.area
    return {"power_w": power, "x_mm": (np.arange(nx) - (nx - 1) / 2) * p + center_mm[0], "y_mm": (np.arange(ny) - (ny - 1) / 2) * p + center_mm[1],
            "collected_share": float(power.sum() / field.power_w), "samples_per_pixel": p / max(g.dx_mm, g.dy_mm)}


def refine(grid: Grid, factor: int = 2) -> Grid:
    """Same window with ``factor`` times more samples."""
    return Grid(grid.nx * factor, grid.dx_mm / factor, grid.ny * factor, grid.dy_mm / factor)


def difference(a: Field, b: Field) -> float:
    """Relative L2 difference of two fields on the same grid after the best constant phase."""
    if a.grid != b.grid:
        raise ValueError("the fields are on different grids")
    dot = np.vdot(b.u, a.u)
    turn = dot / abs(dot) if abs(dot) > 0 else 1.0
    return float(np.linalg.norm(a.u - turn * b.u) / np.linalg.norm(b.u))


def converge(calculate, start: int, value, tolerance: float = 1e-3, max_steps: int = 4) -> dict:
    """Repeat ``calculate(n)`` with doubled ``n`` until ``value(field)`` changes by less than ``tolerance`` (relative).

    Agreement of two grids is evidence for convergence, not a proof.
    """
    rows, n = [], int(start)
    for _ in range(max_steps):
        f = calculate(n)
        v = float(value(f))
        change = None if not rows else abs(v - rows[-1]["value"]) / max(abs(v), 1e-300)
        rows.append({"n": n, "value": v, "relative_change": change, "status": f.status})
        if change is not None and change <= tolerance and f.status != "unreliable":
            return {"converged": True, "rows": rows}
        n *= 2
    return {"converged": False, "rows": rows}
