"""Aperture study: five ways to get the power behind a circular opening.   python -m validation.aperture [results.json]

V06 of the main benchmark stays as it is, with its limit and its failed row.  This study compares its method with others:

  summed        what V06 does: sum of |c u|^2, with the open share c of the cell as weight of the field
  weights 12x12 ``covered_area_w`` of the power step: sum of c |u|^2, c from 12 x 12 points per cell
  coverage      the same with c in closed form
  supersampled  field interpolated by an FFT to a grid 2, 4 or 8 times finer, then as in ``summed``
  quadrature    polar integration of the interpolated intensity (``beampropagationlab.clipped_power``)

Time and memory depend on the computer.
"""
import hashlib
import json
import math
import platform
import sys
import time
import tracemalloc
import warnings
from pathlib import Path

import numpy as np

import beampropagationlab as bp
from beampropagationlab import analysis as an
from beampropagationlab.field import disk

from . import references as ref

NM = 633.0
LAM = NM * 1e-6
HERE = Path(__file__).resolve().parent
LARGEST = 2400                     # samples per side of the finest supersampled grid; larger ones are left out to bound the memory


def offset_reference(a, w, d, n=400):
    """Share of a round Gaussian beam inside a circle of radius a whose centre is d away from the axis; radial integral."""
    r, wr = ref.nodes(0, a, n)
    t = 2 * np.pi * (np.arange(256) + 0.5) / 256
    mean = np.exp(4 * d / w ** 2 * np.multiply.outer(r, np.cos(t) - 1)).mean(axis=1)
    return float((wr * r) @ (np.exp(-2 * (r - d) ** 2 / w ** 2) * mean) * 4 / w ** 2)


def supersample(f, factor):
    """Band-limited interpolation of the field on ``factor`` times more samples; sample 0 of the window keeps its place."""
    g = f.grid
    U = np.fft.fftshift(np.fft.fft2(f.u))
    big = np.zeros((factor * g.ny, factor * g.nx), complex)
    y, x = factor * g.ny // 2 - g.ny // 2, factor * g.nx // 2 - g.nx // 2
    big[y:y + g.ny, x:x + g.nx] = U
    fine = bp.Grid(factor * g.nx, g.dx_mm / factor, factor * g.ny, g.dy_mm / factor)
    return bp.Field(np.fft.ifft2(np.fft.ifftshift(big)) * factor ** 2, fine, f.wavelength_nm, f.n)


def summed(f, a, c=(0.0, 0.0)):
    return bp.circular_aperture(f, a, c).power_w


METHODS = {"summed": summed, "weights 12x12": lambda f, a, c=(0.0, 0.0): bp.circular_aperture(f, a, c).steps[-1].covered_area_w,
           "coverage": lambda f, a, c=(0.0, 0.0): bp.clipped_power(f, a, c, "coverage").power_w,
           "supersampled 2x": lambda f, a, c=(0.0, 0.0): summed(supersample(f, 2), a, c), "supersampled 4x": lambda f, a, c=(0.0, 0.0): summed(supersample(f, 4), a, c),
           "supersampled 8x": lambda f, a, c=(0.0, 0.0): summed(supersample(f, 8), a, c), "quadrature": lambda f, a, c=(0.0, 0.0): bp.clipped_power(f, a, c).power_w}


def fits(name, n):
    return n * (int(name[13:-1]) if name.startswith("super") else 1) <= LARGEST


def beam(n, width, w=1.0):
    return bp.gaussian(bp.Grid.square(n, width), bp.GaussianBeam(w, NM))


def cases():
    """(id, text, limit name, field, radius, centre, reference)"""
    f = bp.gaussian(bp.Grid(600, 0.01), bp.GaussianBeam(1.0, NM))
    for k in (0.5, 1.0, 1.5):
        yield "A01", f"grid and beam of V06, a = {k:g} w", "power, fine grid", f, k, (0.0, 0.0), ref.clipped(k, 1)
    for n in (48, 96, 192, 384, 768):
        for k in (0.5, 1.0):
            yield "A02", f"{n // 6} samples per beam radius, a = {k:g} w", "power, fine grid" if n >= 150 else "power, 8 samples per beam radius", beam(n, 6), k, (0.0, 0.0), ref.clipped(k, 1)
    for d in (0.1234, 0.5, 1.0):
        yield "A03", f"centre {d:g} w beside the beam, a = 0.7 w", "power, fine grid", f, 0.7, (d * math.cos(0.4), d * math.sin(0.4)), offset_reference(0.7, 1, d)
    e = bp.gaussian(bp.Grid(600, 0.01), bp.AstigmaticBeam(bp.GaussianBeam(1.0, NM), bp.GaussianBeam(0.6, NM)))
    for a in (0.4, 0.9):
        yield "A04", f"elliptical beam 1 : 0.6, a = {a:g}", "power, fine grid", e, a, (0.0, 0.0), ref.clipped_elliptic(a, 1.0, 0.6)
    g = bp.angular_spectrum(bp.gaussian(bp.Grid(512, 0.01), bp.GaussianBeam(0.1, NM)), 250)
    w = ref.gaussian_radius(0.1, LAM, 250)
    yield "A05", "diverging beam after 250 mm, a = 0.5 w", "power, fine grid", g, w / 2, (0.0, 0.0), ref.clipped(w / 2, w)


def field_weights():
    """Which weight of the rim cells is right for the field?  Axis intensity 300 mm behind the hole and power, grid of V06, 21 hole radii."""
    f = bp.gaussian(bp.Grid(600, 0.01), bp.GaussianBeam(1.0, NM))
    k, z = 2 * math.pi / LAM, 300.0
    found = {}
    for a in np.linspace(0.3, 0.5, 21):
        c = 1 - 1j * k / (2 * z)
        want = abs(math.sqrt(2 / math.pi) * k / (2 * z) * (1 - np.exp(-a * a * c)) / c) ** 2
        share = disk(f.grid, a)
        for name, m in (("open share c", share), ("root of c", np.sqrt(share)), ("whole cells", (share >= 0.5) * 1.0)):
            h = bp.Field(f.u * m, f.grid, NM)
            o = bp.fresnel(h, z, bp.Grid(64, 0.02))
            found.setdefault(name, []).append((h.power_w / ref.clipped(a, 1) - 1, an.axis_value(o) / want - 1))
    for name, e in found.items():
        yield {"weight": name, "largest power error": float(np.abs(e).max(axis=0)[0]), "largest axis intensity error": float(np.abs(e).max(axis=0)[1])}


def edges():
    """Fields that are not smooth at the circle: the estimate must cover the error or the status must not be ok."""
    f = bp.gaussian(bp.Grid(600, 0.01), bp.GaussianBeam(1.0, NM))
    for text, first, a in (("already cut at 1.02 a", 0.51, 0.5), ("already cut at 1.005 a", 0.5025, 0.5), ("already cut at a", 0.5, 0.5), ("already cut at a / 1.5", 0.4, 0.6)):
        p = bp.clipped_power(bp.circular_aperture(f, first), a)
        want = ref.clipped(min(first, a), 1)
        yield text, p, abs(p.power_w - want), want


def cost(sizes=(256, 512, 1024)):
    for n in sizes:
        f = beam(n, 6)
        for name, go in METHODS.items():
            if not fits(name, n):
                continue
            t = []
            for _ in range(3):
                s = time.perf_counter()
                go(f, 0.5)
                t.append(time.perf_counter() - s)
            tracemalloc.start()
            v = go(f, 0.5)
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            yield {"samples": n, "method": name, "error": abs(v / ref.clipped(0.5, 1) - 1), "seconds": min(t), "peak_MiB": peak / 2 ** 20}


def study(with_cost=True):
    raw = (HERE / "aperture_limits.json").read_bytes()
    limits, v06, rows = json.loads(raw), json.loads((HERE / "limits.json").read_text(encoding="utf-8"))["V06"]["transmitted power"], []
    for key, text, limit, f, a, c, want in cases():
        for name, go in METHODS.items():
            if not fits(name, f.grid.nx):
                continue
            v = go(f, a, c)
            e = abs(v / want - 1)
            r = {"id": key, "case": text, "method": name, "value": v, "reference": want, "error": e, "meets_V06_limit": bool(e <= v06), "limit": None, "passed": None}
            if name == "quadrature":
                r |= {"limit": limits[limit], "passed": bool(e <= limits[limit])}
            rows.append(r)
        p = bp.clipped_power(f, a, c)
        q = abs(p.power_w - want) / max(p.error_estimate_w, 1e-13)
        rows.append({"id": "A06", "case": text, "method": "error above its estimate", "value": abs(p.power_w - want), "reference": p.error_estimate_w, "error": q,
                     "limit": limits["error above its estimate"], "passed": bool(q <= 1), "status": p.status})
    for text, p, e, want in edges():
        rows.append({"id": "A07", "case": text, "method": "error above its estimate", "value": e / want, "reference": p.error_estimate_w / want, "error": e / p.error_estimate_w,
                     "limit": limits["error above its estimate"], "passed": bool(e <= p.error_estimate_w or p.status != "ok"), "status": p.status})
    return {"python": platform.python_version(), "numpy": np.__version__, "package": bp.__version__, "limits_sha256": hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(),
            "V06_limit": v06, "rows": rows, "field_weights": list(field_weights()), "cost": list(cost()) if with_cost else []}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    warnings.simplefilter("ignore")
    d = study()
    for r in d["rows"]:
        print(f"{r['id']} {r['case']:44s} {r['method']:26s} error {r['error']:8.1e}" + ("" if r["passed"] is None else f"  limit {r['limit']:g} {'met' if r['passed'] else 'MISSED'} {r.get('status', '')}"))
    for r in d["field_weights"] + d["cost"]:
        print({k: v if isinstance(v, (str, int)) else float(f"{v:.3g}") for k, v in r.items()})
    bad = [r for r in d["rows"] if r["passed"] is False]
    print(f"{sum(r['passed'] is True for r in d['rows'])} of {sum(r['passed'] is not None for r in d['rows'])} limits met")
    if argv:
        Path(argv[0]).write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8", newline="\n")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
