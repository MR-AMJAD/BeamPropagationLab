"""Opt-in comparison of BeamPropagationLab with HCIPy.  Not part of the normal test run and not a dependency of the package.

    set EXTERNAL_REFERENCE=1, then  python -m pytest -rs test_external_beam.py

BP-07  decaying and propagating scalar components, the same input samples in both programs
BP-16  power of a Gaussian beam through a decentred circular opening
Numerical comparison only.  Nothing here says anything about hardware, vector fields or HCIPy in general.
"""
import importlib.util
import math
import os

import pytest

if os.environ.get("EXTERNAL_REFERENCE") != "1":
    pytest.skip("opt-in: set EXTERNAL_REFERENCE=1", allow_module_level=True)
missing = [m for m in ("beampropagationlab", "hcipy") if importlib.util.find_spec(m) is None]
if missing:
    pytest.skip("not installed: " + ", ".join(missing), allow_module_level=True)

# a package that is installed but cannot be imported is an error, not a skip
import beampropagationlab as bp
import hcipy as hc
import numpy as np
from beampropagationlab.clipping import clipped_power


def grid(g):
    return hc.CartesianGrid(hc.RegularCoords([g.dx_mm * 1e-3, g.dy_mm * 1e-3], [g.nx, g.ny], [g.x[0] * 1e-3, g.y[0] * 1e-3]))


@pytest.mark.parametrize("distance", (0.05, 0.3, 0.9))
@pytest.mark.parametrize("radius", (0.2, 0.45, 1.1))
def test_bp07_openings_below_the_wavelength(radius, distance):
    lam = 1e-3                                                             # mm
    g = bp.Grid.square(256, 16 * lam)
    f = bp.circular_aperture(bp.plane_wave(g, 1000), radius * lam)
    assert g.dx_mm >= lam * distance * lam / g.width_mm[0], "HCIPy would change to a sampled kernel"
    w = hc.Wavefront(hc.Field(f.u.ravel().astype(complex), grid(g)), 1e-6)
    r = np.asarray(hc.AngularSpectrumPropagator(grid(g), distance * lam * 1e-3, num_oversampling=1)(w).electric_field).reshape(g.shape)
    t = bp.angular_spectrum(f, distance * lam, band_limit=False).u
    assert np.isfinite(r).all() and np.isfinite(t).all()
    turn = np.vdot(r, t)
    error = np.linalg.norm(t - turn / abs(turn) * r) / np.linalg.norm(r)
    assert error <= 1e-8


def test_bp16_power_through_an_opening():
    a, centre, w = 0.6, (0.25, -0.1), 1.0                                 # mm
    h = hc.make_supersampled_grid(grid(bp.Grid(200, 0.02)), 16)
    I = 2 / (math.pi * (w * 1e-3) ** 2) * np.exp(-2 * (h.x ** 2 + h.y ** 2) / (w * 1e-3) ** 2)
    r = float((I * hc.make_circular_aperture(2e-3 * a, np.array(centre) * 1e-3)(h) * h.weights).sum())
    t = clipped_power(bp.gaussian(bp.Grid(400, 0.02), bp.GaussianBeam(w, 1030)), a, centre).power_w
    assert math.isfinite(r) and abs(t / r - 1) <= 1e-4
