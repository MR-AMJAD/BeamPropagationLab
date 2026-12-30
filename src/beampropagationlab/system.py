"""First-order systems: elements in the order in which the light meets them.

Ray vector (height in mm, slope in rad) with PHYSICAL slopes, so a refraction from n1 to n2 has the determinant n1 / n2.  In reduced
coordinates (n times slope) every determinant is 1; ``System.reduced_matrix`` gives that form.

Surface radius R > 0: the centre of curvature lies downstream.  x is the tangential plane (the plane of incidence of tilted
elements), y the sagittal plane.
"""
from __future__ import annotations

import cmath
import math
from dataclasses import dataclass

from opticalagent_core import gaussian as core
from opticalagent_core.paraxial import IDENTITY, matmul, space, thin_lens

from .beam import AstigmaticBeam, GaussianBeam, sections
from .quantities import index, read


def _set(obj, **values):
    for k, v in values.items():
        object.__setattr__(obj, k, v)


@dataclass(frozen=True)
class Space:
    length_mm: float

    def __post_init__(self):
        _set(self, length_mm=read(self.length_mm, "mm", "distance"))
        if self.length_mm < 0:
            raise ValueError("a distance in a system must not be negative")

    def matrix(self, n, axis):
        return space(self.length_mm), n


@dataclass(frozen=True)
class ThinLens:
    """Ideal thin lens, f > 0 converging.  ``f`` holds in the medium that surrounds the lens."""
    f_mm: float

    def __post_init__(self):
        _set(self, f_mm=read(self.f_mm, "mm", "focal length", nonzero=True))

    def matrix(self, n, axis):
        return thin_lens(self.f_mm), n


@dataclass(frozen=True)
class CylindricalLens:
    f_mm: float
    axis: str = "x"               # the direction in which the lens has power

    def __post_init__(self):
        _set(self, f_mm=read(self.f_mm, "mm", "focal length", nonzero=True))
        if self.axis not in ("x", "y"):
            raise ValueError("axis must be 'x' or 'y'")

    def matrix(self, n, axis):
        return (thin_lens(self.f_mm) if axis == self.axis else IDENTITY), n


@dataclass(frozen=True)
class Interface:
    """Refraction into index ``n2`` at normal incidence; spherical if ``radius_mm`` is finite."""
    n2: float
    radius_mm: float = math.inf

    def __post_init__(self):
        _set(self, n2=index(self.n2, "n2"), radius_mm=read(self.radius_mm, "mm", "surface radius", nonzero=True, infinite=True))

    def matrix(self, n, axis):
        c = 0.0 if math.isinf(self.radius_mm) else -(self.n2 - n) / (self.n2 * self.radius_mm)
        return ((1.0, 0.0), (c, n / self.n2)), self.n2


@dataclass(frozen=True)
class TiltedInterface:
    """Flat surface with the angle of incidence ``angle_rad`` in the x plane."""
    n2: float
    angle_rad: float

    def __post_init__(self):
        _set(self, n2=index(self.n2, "n2"), angle_rad=read(self.angle_rad, "rad", "angle of incidence"))
        if not abs(self.angle_rad) < math.pi / 2:
            raise ValueError("the angle of incidence must be below 90 degrees")

    def matrix(self, n, axis):
        s = n * math.sin(self.angle_rad) / self.n2
        if abs(s) >= 1:
            raise ValueError("total internal reflection: no transmitted beam")
        if axis == "y":
            return ((1.0, 0.0), (0.0, n / self.n2)), self.n2
        r = math.sqrt(1 - s * s) / math.cos(self.angle_rad)       # cos(refracted) / cos(incident)
        return ((r, 0.0), (0.0, n / (self.n2 * r))), self.n2


@dataclass(frozen=True)
class CurvedMirror:
    """Spherical mirror, ``radius_mm`` > 0 concave, used at ``angle_rad`` in the x plane.  The path is drawn unfolded."""
    radius_mm: float
    angle_rad: float = 0.0

    def __post_init__(self):
        _set(self, radius_mm=read(self.radius_mm, "mm", "mirror radius", nonzero=True), angle_rad=read(self.angle_rad, "rad", "angle of incidence"))
        if not abs(self.angle_rad) < math.pi / 2:
            raise ValueError("the angle of incidence must be below 90 degrees")

    def matrix(self, n, axis):
        c = math.cos(self.angle_rad)
        return thin_lens(self.radius_mm / 2 * (c if axis == "x" else 1 / c)), n


@dataclass(frozen=True)
class CircularAperture:
    """Aperture of RADIUS ``radius_mm``.  First-order optics only estimates the blocked power; the beam itself is not changed."""
    radius_mm: float

    def __post_init__(self):
        _set(self, radius_mm=read(self.radius_mm, "mm", "aperture radius", positive=True))

    def matrix(self, n, axis):
        return IDENTITY, n

    def blocked(self, wx: float, wy: float) -> float:
        a = self.radius_mm
        if abs(wx / wy - 1) < 1e-12:
            return core.clipping_loss(wx, a)
        m = 2000                                                  # midpoint rule in the angle that parametrises x = a sin t
        t = [(-0.5 + (i + 0.5) / m) * math.pi for i in range(m)]
        inside = sum(math.exp(-2 * (a * math.sin(v) / wx) ** 2) * math.erf(math.sqrt(2) * a * math.cos(v) / wy) * math.cos(v) for v in t)
        return max(0.0, 1.0 - inside * a * math.pi / m * math.sqrt(2 / math.pi) / wx)


@dataclass(frozen=True)
class RectangularAperture:
    """Aperture of FULL widths ``width_x_mm`` and ``width_y_mm``."""
    width_x_mm: float
    width_y_mm: float

    def __post_init__(self):
        _set(self, width_x_mm=read(self.width_x_mm, "mm", "aperture width", positive=True),
             width_y_mm=read(self.width_y_mm, "mm", "aperture width", positive=True))

    def matrix(self, n, axis):
        return IDENTITY, n

    def blocked(self, wx: float, wy: float) -> float:
        return 1.0 - math.erf(self.width_x_mm / (math.sqrt(2) * wx)) * math.erf(self.width_y_mm / (math.sqrt(2) * wy))


APERTURES = (CircularAperture, RectangularAperture)


def _names(elements) -> list[str]:
    return [f"{i + 1} {type(e).__name__}" for i, e in enumerate(elements)]


@dataclass(frozen=True)
class Plane:
    """Beam directly behind an element."""
    name: str
    z_mm: float
    beam: AstigmaticBeam          # reference plane = this plane
    blocked_estimate: float | None = None

    def as_dict(self) -> dict:
        d = {"plane": self.name, "z_mm": self.z_mm, **{f"radius_{a}_mm": getattr(self.beam, a).radius_mm() for a in "xy"},
             "refractive_index": self.beam.n}
        if self.blocked_estimate is not None:
            d["blocked_power_estimate"] = self.blocked_estimate
        return d


@dataclass(frozen=True)
class Trace:
    planes: tuple[Plane, ...]
    gouy_x_rad: float | None      # accumulated Gouy phase of each section; the fundamental mode gets the mean of both
    gouy_y_rad: float | None

    @property
    def output(self) -> AstigmaticBeam:
        return self.planes[-1].beam


class System:
    def __init__(self, elements, n_in: float = 1.0):
        self.elements, self.n_in = tuple(elements), index(n_in)
        for e in self.elements:
            if not hasattr(e, "matrix"):
                raise TypeError(f"not an element of a system: {e!r}")

    @property
    def n_out(self) -> float:
        n = self.n_in
        for e in self.elements:
            n = e.matrix(n, "x")[1]
        return n

    @property
    def length_mm(self) -> float:
        return sum(e.length_mm for e in self.elements if isinstance(e, Space))

    def matrix(self, axis: str = "x"):
        """Physical ray matrix of one section (``x`` tangential, ``y`` sagittal)."""
        m, n = IDENTITY, self.n_in
        for e in self.elements:
            step, n = e.matrix(n, axis)
            m = matmul(step, m)
        return m

    def reduced_matrix(self, axis: str = "x"):
        (a, b), (c, d) = self.matrix(axis)
        return (a, b / self.n_in), (c * self.n_out, d * self.n_out / self.n_in)

    def propagate(self, beam) -> Trace:
        """Follow a ``GaussianBeam`` or ``AstigmaticBeam`` from its reference plane through all elements."""
        two = sections(beam)
        if abs(two.n - self.n_in) > 1e-12:
            raise ValueError(f"the beam is defined for index {two.n:g} but the system starts in index {self.n_in:g}")
        z, n, planes = 0.0, self.n_in, [Plane("input", 0.0, two)]
        phase = {"x": 0.0, "y": 0.0}
        for name, e in zip(_names(self.elements), self.elements):
            new, n2 = {}, n
            for axis in "xy":
                old = getattr(two, axis)
                m, n2 = e.matrix(n, axis)
                q = old.q()
                phase[axis] -= cmath.phase(m[0][0] + m[0][1] / q)
                new[axis] = GaussianBeam.from_q(core.abcd(q, m), old.wavelength_nm, old.m2, n2)
            two, n = AstigmaticBeam(new["x"], new["y"]), n2
            z += e.length_mm if isinstance(e, Space) else 0.0
            lost = e.blocked(two.x.radius_mm(), two.y.radius_mm()) if isinstance(e, APERTURES) else None
            planes.append(Plane(name, z, two, lost))
        coherent = two.x.m2 <= 1 + 1e-9 and two.y.m2 <= 1 + 1e-9
        return Trace(tuple(planes), *((phase["x"], phase["y"]) if coherent else (None, None)))

    def envelope(self, beam, points: int = 200) -> list[dict]:
        """Radii along the whole system for a plot: rows with z_mm, radius_x_mm and radius_y_mm."""
        total, rows, here = self.length_mm, [], self.propagate(beam).planes
        for before, e in zip(here, self.elements):
            if isinstance(e, Space) and e.length_mm > 0:
                k = max(2, round(points * e.length_mm / total))
                for i in range(k + 1):
                    d = e.length_mm * i / k
                    rows.append({"z_mm": before.z_mm + d, "radius_x_mm": before.beam.x.radius_mm(d), "radius_y_mm": before.beam.y.radius_mm(d)})
        return rows


def _lens_pair(magnification: float, length_mm: float, kind: str) -> tuple[float, float]:
    if kind == "keplerian":
        return length_mm / (1 + magnification), length_mm * magnification / (1 + magnification)
    if kind == "galilean":
        if magnification <= 1:
            raise ValueError("a Galilean expander with a negative first lens needs a magnification above 1")
        return -length_mm / (magnification - 1), length_mm * magnification / (magnification - 1)
    raise ValueError("kind must be 'keplerian' or 'galilean'")


@dataclass(frozen=True)
class Telescope:
    """Two thin lenses.  ``spacing_mm`` defaults to f1 + f2 (afocal)."""
    f1_mm: float
    f2_mm: float
    spacing_mm: float | None = None

    def __post_init__(self):
        f1, f2 = (read(getattr(self, k), "mm", k, nonzero=True) for k in ("f1_mm", "f2_mm"))
        d = f1 + f2 if self.spacing_mm is None else read(self.spacing_mm, "mm", "spacing")
        if not d > 0:
            raise ValueError(f"the lenses would be {d:g} mm apart; the spacing must be positive")
        _set(self, f1_mm=f1, f2_mm=f2, spacing_mm=d)

    @classmethod
    def design(cls, magnification: float, length_mm, kind: str = "keplerian") -> "Telescope":
        """Afocal beam expander with |beam magnification| = ``magnification`` and the given lens spacing."""
        m = float(magnification)
        if not (math.isfinite(m) and m > 0):
            raise ValueError("magnification must be positive")
        return cls(*_lens_pair(m, read(length_mm, "mm", "length", positive=True), kind))

    @property
    def magnification(self) -> float:
        """Signed ray-height magnification -f2 / f1 of the afocal arrangement (negative = inverted)."""
        return -self.f2_mm / self.f1_mm

    @property
    def is_afocal(self) -> bool:
        return abs(self.spacing_mm - self.f1_mm - self.f2_mm) <= 1e-9 * self.spacing_mm

    def system(self, before_mm: float = 0.0, after_mm: float = 0.0, n_in: float = 1.0) -> System:
        return System([Space(before_mm), ThinLens(self.f1_mm), Space(self.spacing_mm), ThinLens(self.f2_mm), Space(after_mm)], n_in)
