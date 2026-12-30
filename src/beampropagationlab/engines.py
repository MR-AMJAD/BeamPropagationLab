"""Typed engines of this package (inputs with units and defaults, plain-data outputs)."""
from __future__ import annotations

import math

from opticalagent_core.registry import EngineSpec, optional, required
from opticalagent_core.runs import InputError

from . import analysis as an
from .beam import GaussianBeam
from .clipping import clipped_power
from .demos import plain
from .field import Grid, circular_aperture, gaussian
from .propagate import focal_plane
from .system import System, Telescope, ThinLens


def _engine(fn):
    """Report refused values as input errors of the command line."""
    def run(x: dict) -> dict:
        try:
            return plain(fn(x))
        except (TypeError, ValueError) as e:
            raise InputError(str(e)) from e
    return run


def _beam(x: dict) -> GaussianBeam:
    return GaussianBeam(x["waist_radius_mm"], x["wavelength_nm"], 0.0, x["m2"], x.get("n_medium", 1.0))


def _gaussian(x: dict) -> dict:
    return _beam(x).as_dict(x["z_mm"])


def _telescope(x: dict) -> dict:
    t = Telescope(x["f1_mm"], x["f2_mm"], x["spacing_mm"])
    trace = t.system(x["space_before_mm"], x["space_after_mm"]).propagate(_beam(x))
    return {"magnification_of_ray_height": t.magnification, "spacing_mm": t.spacing_mm, "afocal": t.is_afocal, "planes": [p.as_dict() for p in trace.planes],
            "output_beam": trace.output.x.as_dict()}


def _focus(x: dict) -> dict:
    w, a, f, lam = x["beam_radius_mm"], x["aperture_radius_mm"], x["focal_length_mm"], x["wavelength_nm"]
    beam = GaussianBeam(w, lam)
    width = min(8 * w, max(2.5 * a, 4.5 * w))
    free = gaussian(Grid.square(x["samples"], width), beam)
    src = circular_aperture(free, a)
    exact = 1 - math.exp(-2 * (a / w) ** 2)
    integral = clipped_power(free, a).as_dict() if a < free.grid.x[-1] else None
    spot = lam * 1e-6 * f / (math.pi * min(w, a))
    q = focal_plane(src, f, Grid(201, 12 * spot / 201))
    first = System([ThinLens(f)]).propagate(beam).output.x
    return {"transmitted_share_formula": exact, "power_behind_the_aperture": {
                "sum_of_the_masked_samples_w": src.power_w, "relative_error_of_the_masked_samples": src.power_w / exact - 1, "integral_in_front_of_the_aperture": integral,
                "note": "for 1 W in the beam; the masked samples are the field that is propagated, the integral does not correct them"},
            "focal_plane_radius_sampled_mm": an.width_at(q) / 2,
            "focal_plane_radius_first_order_mm": first.radius_mm(f), "axis_intensity_W_per_mm2_for_1_W": an.axis_value(q), "field": q.summary()}


run_gaussian, run_telescope, run_focus = _engine(_gaussian), _engine(_telescope), _engine(_focus)
FIRST_ORDER = ("paraxial", "simple astigmatism only", "M^2 scales the width and says nothing about shape or phase")
BEAM = {"waist_radius_mm": required("mm"), "wavelength_nm": required("nm"), "m2": optional("", 1.0)}

ENGINES = (
    EngineSpec("gaussian_beam", "Gaussian beam at one plane", run_gaussian, {**BEAM, "n_medium": optional("", 1.0), "z_mm": optional("mm", 0.0)},
               ("radius", "wavefront radius", "divergence"), FIRST_ORDER),
    EngineSpec("telescope", "Gaussian beam through two thin lenses", run_telescope,
               {**BEAM, "f1_mm": required("mm"), "f2_mm": required("mm"), "spacing_mm": optional("mm", None), "space_before_mm": optional("mm", 0.0), "space_after_mm": optional("mm", 0.0)},
               ("beam behind each element",), FIRST_ORDER),
    EngineSpec("clipped_focus", "Focus of a clipped Gaussian beam (sampled field)", run_focus,
               {"wavelength_nm": required("nm"), "beam_radius_mm": required("mm"), "aperture_radius_mm": required("mm"), "focal_length_mm": required("mm"), "samples": optional("", 512)},
               ("focal-plane radius", "axis intensity", "numerical checks"), ("scalar", "paraxial", "ideal thin lens"), ("numpy",), "s"),
)
