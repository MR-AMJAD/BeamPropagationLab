"""Gaussian beams in first-order optics.

Conventions
* ``w`` is a RADIUS: where the intensity is 1/e^2 of its axis value, which is where the field amplitude is 1/e.
* ``wavelength_nm`` is always the VACUUM wavelength; in a medium of index n the wavelength is lambda0 / n.
* ``z_mm`` is measured from the reference plane of the beam, positive along the propagation.
* q = (z - z_waist) + i z_R is the PHYSICAL parameter, 1/q = 1/R - i M^2 lambda0 / (pi n w^2) (phase exp(+i omega t), as in
  opticalagent_core.gaussian).  The reduced parameter is q / n.  R > 0 means a diverging beam.
* The divergence is the far-field HALF angle at 1/e^2 intensity.  The full angle is twice as large.
* M^2 scales the second-moment width: w(z)^2 = w0^2 + (M^2 lambda0 / (pi n w0))^2 (z - z_waist)^2.  It says nothing about the shape
  or the phase of the beam, so quantities that need a known coherent field are refused for M^2 > 1.
"""
from __future__ import annotations

import cmath
import math
from dataclasses import dataclass

from opticalagent_core import gaussian as core

from .quantities import index, read

ANGLE_CAUTION_RAD, ANGLE_LIMIT_RAD = 0.2, 1.0

# width of a Gaussian profile for the 1/e^2 intensity radius w = 1.  Field and intensity definitions are listed separately.
WIDTHS = {
    "intensity 1/e2 radius": 1.0, "intensity 1/e2 diameter": 2.0,
    "intensity 1/e radius": math.sqrt(0.5), "intensity 1/e diameter": math.sqrt(2.0),
    "intensity FWHM": math.sqrt(2.0 * math.log(2.0)), "intensity HWHM": math.sqrt(0.5 * math.log(2.0)),
    "field 1/e radius": 1.0, "field 1/e diameter": 2.0, "field 1/e2 radius": math.sqrt(2.0),
    "field FWHM": 2.0 * math.sqrt(math.log(2.0)),
    "standard deviation": 0.5, "D4sigma diameter": 2.0,
}


def convert_width(value: float, given: str, wanted: str) -> float:
    """Convert between width definitions.  Valid for a Gaussian profile only."""
    for name in (given, wanted):
        if name not in WIDTHS:
            raise ValueError(f"unknown width definition {name!r}; known: {', '.join(WIDTHS)}")
    if not (math.isfinite(value) and value > 0):
        raise ValueError("a width must be positive and finite")
    return value * WIDTHS[wanted] / WIDTHS[given]


@dataclass(frozen=True)
class GaussianBeam:
    """A round beam, or one principal section of a simple astigmatic beam."""

    w0_mm: float
    wavelength_nm: float
    waist_z_mm: float = 0.0       # position of the waist seen from the reference plane; + = downstream
    m2: float = 1.0
    n: float = 1.0

    def __post_init__(self):
        put = lambda k, v: object.__setattr__(self, k, v)
        put("w0_mm", read(self.w0_mm, "mm", "waist radius", positive=True))
        put("wavelength_nm", read(self.wavelength_nm, "nm", "wavelength", positive=True))
        put("waist_z_mm", read(self.waist_z_mm, "mm", "waist position"))
        put("n", index(self.n))
        m2 = float(self.m2)
        if not (math.isfinite(m2) and m2 >= 1.0 - 1e-12):
            raise ValueError(f"M^2 must be at least 1, got {self.m2!r}")
        put("m2", max(1.0, m2))
        if self.divergence_rad >= ANGLE_LIMIT_RAD:
            raise ValueError(f"far-field half angle {self.divergence_rad:.3g} rad: the waist is too small for a paraxial Gaussian beam")

    # ---- other ways to define a beam
    @classmethod
    def from_q(cls, q: complex, wavelength_nm, m2: float = 1.0, n: float = 1.0) -> "GaussianBeam":
        """Beam whose physical parameter in the reference plane is ``q`` (mm)."""
        q = complex(q)
        if not (cmath.isfinite(q) and q.imag > 0):
            raise ValueError("q must be finite with a positive imaginary part (the Rayleigh range)")
        lam = core.nm_to_mm(read(wavelength_nm, "nm", "wavelength", positive=True)) / index(n)
        w = core.waist(q, lam, float(m2))
        return cls(w.w0_mm, wavelength_nm, w.distance_mm, m2, n)

    @classmethod
    def from_radius(cls, w_mm, curvature_radius_mm, wavelength_nm, m2: float = 1.0, n: float = 1.0) -> "GaussianBeam":
        """Beam with radius ``w_mm`` and wavefront radius ``curvature_radius_mm`` in the reference plane (``math.inf`` = flat)."""
        w = read(w_mm, "mm", "beam radius", positive=True)
        r = read(curvature_radius_mm, "mm", "wavefront radius", nonzero=True, infinite=True)
        lam = core.nm_to_mm(read(wavelength_nm, "nm", "wavelength", positive=True)) / index(n)
        return cls.from_q(1.0 / complex(0.0 if math.isinf(r) else 1.0 / r, -lam * float(m2) / (math.pi * w * w)), wavelength_nm, m2, n)

    @classmethod
    def from_divergence(cls, half_angle, wavelength_nm, waist_z_mm=0.0, m2: float = 1.0, n: float = 1.0) -> "GaussianBeam":
        """Beam with the given far-field HALF angle (rad, or text such as ``"0.5 mrad"``)."""
        a = read(half_angle, "rad", "half angle", positive=True)
        lam = core.nm_to_mm(read(wavelength_nm, "nm", "wavelength", positive=True)) / index(n)
        return cls(float(m2) * lam / (math.pi * a), wavelength_nm, waist_z_mm, m2, n)

    # ---- properties of the whole beam
    @property
    def wavelength_medium_mm(self) -> float:
        return core.nm_to_mm(self.wavelength_nm) / self.n

    @property
    def rayleigh_mm(self) -> float:
        return core.rayleigh_range(self.w0_mm, self.wavelength_medium_mm, self.m2)

    @property
    def confocal_parameter_mm(self) -> float:
        return 2.0 * self.rayleigh_mm

    @property
    def divergence_rad(self) -> float:
        """Far-field half angle at 1/e^2 intensity (paraxial)."""
        return self.m2 * self.wavelength_medium_mm / (math.pi * self.w0_mm)

    @property
    def full_divergence_rad(self) -> float:
        return 2.0 * self.divergence_rad

    @property
    def beam_parameter_product_mm_mrad(self) -> float:
        """Waist radius times half angle, in the medium."""
        return 1e3 * self.w0_mm * self.divergence_rad

    # ---- properties at a plane
    def q(self, z_mm=0.0) -> complex:
        return complex(read(z_mm, "mm", "z") - self.waist_z_mm, self.rayleigh_mm)

    def reduced_q(self, z_mm=0.0) -> complex:
        return self.q(z_mm) / self.n

    def radius_mm(self, z_mm=0.0) -> float:
        return core.radius(self.q(z_mm), self.wavelength_medium_mm, self.m2)

    def diameter_mm(self, z_mm=0.0) -> float:
        return 2.0 * self.radius_mm(z_mm)

    def curvature_radius_mm(self, z_mm=0.0) -> float:
        c = core.curvature(self.q(z_mm))
        return math.inf if c == 0 else 1.0 / c

    def gouy_rad(self, z_mm=0.0) -> float:
        """Gouy phase atan((z - z_waist) / z_R) of the fundamental mode."""
        self._need_coherent("the Gouy phase")
        return math.atan2(read(z_mm, "mm", "z") - self.waist_z_mm, self.rayleigh_mm)

    def peak_intensity(self, power_w: float, z_mm=0.0) -> float:
        """Axis intensity 2 P / (pi w^2) in W/mm^2 of the fundamental mode."""
        self._need_coherent("the peak intensity")
        p = float(power_w)
        if not (math.isfinite(p) and p >= 0):
            raise ValueError("power must be finite and not negative")
        return 2.0 * p / (math.pi * self.radius_mm(z_mm) ** 2)

    def _need_coherent(self, what: str) -> None:
        if self.m2 > 1.0 + 1e-9:
            raise ValueError(f"{what} is not defined by M^2 = {self.m2:g}: the shape and phase of such a beam are unknown")

    def moved(self, distance_mm) -> "GaussianBeam":
        """The same beam seen from a plane ``distance_mm`` further downstream."""
        return GaussianBeam(self.w0_mm, self.wavelength_nm, self.waist_z_mm - read(distance_mm, "mm", "distance"), self.m2, self.n)

    def notes(self) -> list[str]:
        if self.divergence_rad > ANGLE_CAUTION_RAD:
            return [f"half angle {self.divergence_rad:.3g} rad is large for the paraxial model"]
        return []

    def as_dict(self, z_mm=0.0) -> dict:
        """Plain numbers with the unit in each name."""
        r = self.curvature_radius_mm(z_mm)
        return {"wavelength_vacuum_nm": self.wavelength_nm, "refractive_index": self.n, "m2": self.m2,
                "waist_radius_mm": self.w0_mm, "waist_diameter_mm": 2 * self.w0_mm, "waist_position_mm": self.waist_z_mm,
                "rayleigh_range_mm": self.rayleigh_mm, "divergence_half_angle_mrad": 1e3 * self.divergence_rad,
                "divergence_full_angle_mrad": 1e3 * self.full_divergence_rad, "radius_mm": self.radius_mm(z_mm),
                "wavefront_radius_mm": None if math.isinf(r) else r,
                "gouy_phase_rad": self.gouy_rad(z_mm) if self.m2 <= 1.0 + 1e-9 else None, "notes": self.notes()}


@dataclass(frozen=True)
class AstigmaticBeam:
    """Two independent principal sections: ``x`` (tangential) and ``y`` (sagittal).

    Valid for simple astigmatism, with the principal axes of the beam and of every element along x and y.
    """

    x: GaussianBeam
    y: GaussianBeam

    def __post_init__(self):
        if self.x.wavelength_nm != self.y.wavelength_nm or abs(self.x.n - self.y.n) > 1e-12:
            raise ValueError("both sections need the same wavelength and refractive index")

    @property
    def wavelength_nm(self) -> float:
        return self.x.wavelength_nm

    @property
    def n(self) -> float:
        return self.x.n

    @property
    def waist_separation_mm(self) -> float:
        """Distance from the x waist to the y waist (astigmatic difference)."""
        return self.y.waist_z_mm - self.x.waist_z_mm

    def ellipticity(self, z_mm=0.0) -> float:
        """Smaller divided by larger radius."""
        a, b = self.x.radius_mm(z_mm), self.y.radius_mm(z_mm)
        return min(a, b) / max(a, b)

    def moved(self, distance_mm) -> "AstigmaticBeam":
        return AstigmaticBeam(self.x.moved(distance_mm), self.y.moved(distance_mm))

    def as_dict(self, z_mm=0.0) -> dict:
        return {"x": self.x.as_dict(z_mm), "y": self.y.as_dict(z_mm)}


def sections(beam) -> AstigmaticBeam:
    return beam if isinstance(beam, AstigmaticBeam) else AstigmaticBeam(beam, beam)
