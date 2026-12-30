"""Extended benchmark: cases that the main benchmark does not contain.   python -m validation.extended [results.json]

Each function yields (quantity, value, reference, error, extra).  References: ``extended_references.py``; limits: ``extended_limits.json``.
"""
import hashlib
import json
import math
import platform
import sys
import warnings
from pathlib import Path

import numpy as np

import beampropagationlab as bp
from beampropagationlab import analysis as an

from . import extended_references as ref

NM = 633.0
LAM = NM * 1e-6
HERE = Path(__file__).resolve().parent


def row(quantity, value, reference, error, case="", **extra):
    return {"quantity": quantity, "case": case, "value": float(value), "reference": float(reference), "error": float(error), **extra}


def norm(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def x01():
    w0 = 0.1
    zr = math.pi * w0 ** 2 / LAM
    g = bp.Grid(512, 0.0075)
    X, Y = np.meshgrid(g.x, g.y)
    modes = [(f"Hermite-Gauss {m}{n}", lambda z, m=m, n=n: ref.hermite_gauss(X, Y, m, n, w0, LAM, z)) for m, n in ((1, 0), (2, 1), (3, 2))]
    modes += [(f"Laguerre-Gauss p = {p}, l = {l:+d}", lambda z, p=p, l=l: ref.laguerre_gauss(X, Y, p, l, w0, LAM, z)) for p, l in ((0, 1), (1, -2), (2, 0))]
    for name, mode in modes:
        for z in (0.5 * zr, 1.5 * zr):
            for how, go in (("angular spectrum", bp.angular_spectrum), ("Fresnel", bp.fresnel)):
                f = go(bp.Field(mode(0.0), g, NM), z)
                c = f"{name}, {how}, z = {z / zr:g} z_R"
                yield row("field of a higher mode", 0, 0, norm(f.u, mode(z)), c, status=f.status)
                yield row("power of a higher mode", f.power_w, 1, abs(f.power_w - 1), c, status=f.status)


def x02():
    """A field that repeats inside the window needs no padding: the FFT then treats it exactly."""
    period, n = 0.08, 32
    g = bp.Grid(8 * n, period / n)
    line = ((np.arange(g.nx) % n) < n // 2).astype(float)
    f = bp.Field(np.tile(line, (g.ny, 1)), g, NM)
    talbot = 2 * period ** 2 / LAM
    for name, z, want in (("whole Talbot distance", talbot, line), ("half of it, shifted by half a period", talbot / 2, np.roll(line, n // 2))):
        u = bp.fresnel(f, z, pad=1, band_limit=False).u
        yield row("self-image of a grating", 0, 0, np.abs(np.abs(u[0]) ** 2 - want ** 2).max(), name)


def x03():
    for name, period, z in (("order at 18 degrees", 0.002, 0.05), ("order at 53 degrees", 0.0008, 0.05), ("decaying order", 0.0005, 0.0001), ("decaying order", 0.0005, 0.0004)):
        g = bp.Grid(16 * 16, period / 16)
        x = np.broadcast_to(g.x, g.shape)
        f = bp.angular_spectrum(bp.Field(1 + 0.5 * np.cos(2 * math.pi * x / period), g, NM), z, pad=1, band_limit=False)
        yield row("field of a steep or decaying grating order", 0, 0, np.abs(f.u - ref.cosine_grating(x, period, 0.5, LAM, z)).max(), f"{name}, {1e6 * z:g} nm")


def x04():
    w, g = 0.8, bp.Grid(1024, 0.005)
    beam = bp.gaussian(g, bp.GaussianBeam(w, NM))
    for a, z in ((0.2, 300.0), (0.3, 300.0), (0.3, 600.0)):
        hole = bp.circular_aperture(beam, a)
        disc = bp.Field(beam.u - hole.u, g, NM)
        f = bp.angular_spectrum(disc, z)
        r = ref.disc_axis(a, w, LAM, z)
        c = f"disc radius {a:g} mm, {z:g} mm behind it"
        yield row("axis intensity behind a disc", an.axis_value(f), r, abs(an.axis_value(f) / r - 1), c, status=f.status)
        whole = bp.angular_spectrum(beam, z).u
        yield row("disc plus hole equals free beam", 0, 0, norm(f.u + bp.angular_spectrum(hole, z).u, whole), c)


def x05():
    a, b, foc = 2.0, 1.2, 200.0
    g = bp.Grid(512, 0.01)
    p = bp.circular_aperture(bp.plane_wave(g, NM), a)
    q = bp.Field(p.u - bp.circular_aperture(bp.plane_wave(g, NM), b).u, g, NM)
    x, I = an.cut(bp.focal_plane(q, foc, bp.Grid(501, 0.001)))
    r = ref.annulus(x, a, b, LAM, foc)
    yield row("focal profile (absolute, axis = 1)", 1, 1, np.abs(I / (math.pi * (a * a - b * b) / (LAM * foc)) ** 2 - r).max(), "ring aperture")
    s, d = 0.1, 0.5
    g = bp.Grid(400, 0.004)
    q = sum(bp.rectangular_aperture(bp.plane_wave(g, NM), s, 1.0, center_mm=(c, 0)).u for c in (-d / 2, d / 2))
    x, I = an.cut(bp.focal_plane(bp.Field(q, g, NM), foc, bp.Grid(501, 0.004)))
    yield row("focal profile (absolute, axis = 1)", 1, 1, np.abs(I / (2 * s * 1.0 / (LAM * foc)) ** 2 - ref.double_slit(x, s, d, LAM, foc)).max(), "two slits")


def x06():
    """An object without symmetry must come out inverted, magnified and with the right amplitude."""
    f1, f2 = 60.0, 150.0
    spots = ((0.25, 0.1, 0.22, 1.0), (-0.3, -0.15, 0.3, 0.6j))
    make = lambda x, y: sum(c * np.exp(-((x - a) ** 2 + (y - b) ** 2) / w ** 2) for a, b, w, c in spots)
    g = bp.Grid(1024, 0.005)
    X, Y = np.meshgrid(g.x, g.y)
    s = bp.System([bp.Space(f1), bp.ThinLens(f1), bp.Space(f1 + f2), bp.ThinLens(f2), bp.Space(f2)])
    f = bp.run(bp.Field(make(X, Y), g, NM), s, {2: bp.Grid(1024, 0.0075)})[-1]
    X, Y = np.meshgrid(f.grid.x, f.grid.y)
    e = f1 / f2 * make(-X * f1 / f2, -Y * f1 / f2)
    t = np.vdot(e, f.u)
    yield row("field after 4f imaging", 0, 0, norm(f.u * abs(t) / t, e), "magnification -2.5", status=f.status)


def x07():
    rng = np.random.default_rng(20261224)
    for i in range(12):
        w0 = float(rng.uniform(0.2, 1.5))
        parts = []
        for _ in range(int(rng.integers(2, 5))):
            parts += [("space", float(rng.uniform(20, 400))), ("lens", float(rng.choice([-1, 1]) * rng.uniform(40, 400)))]
        parts.append(("space", float(rng.uniform(20, 400))))
        o = bp.System([bp.Space(v) if k == "space" else bp.ThinLens(v) for k, v in parts]).propagate(bp.GaussianBeam(w0, NM)).output.x
        w, c = ref.matrix_chain(w0, LAM, parts)
        yield row("radius behind a random system", o.radius_mm(), w, abs(o.radius_mm() / w - 1), f"system {i + 1}, {len(parts)} elements")
        yield row("curvature behind a random system (relative to 1 / Rayleigh range)", 1 / o.curvature_radius_mm(), c, abs(1 / o.curvature_radius_mm() - c) * o.rayleigh_mm, f"system {i + 1}")


CASES = {"X01": ("Higher Hermite-Gauss and Laguerre-Gauss modes", x01), "X02": ("Talbot self-images", x02), "X03": ("Steep and decaying grating orders", x03),
         "X04": ("Bright spot behind an opaque disc", x04), "X05": ("Ring aperture and two slits", x05), "X06": ("Imaging with two lenses", x06), "X07": ("Random lens systems", x07)}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    raw = (HERE / "extended_limits.json").read_bytes()
    limits, rows = json.loads(raw), []
    warnings.simplefilter("ignore")
    for key, (title, fn) in CASES.items():
        for r in fn():
            r |= {"id": key, "limit": limits[r["quantity"]]}
            r["passed"] = bool(r["error"] <= r["limit"])
            rows.append(r)
        mine = [r for r in rows if r["id"] == key]
        for q in dict.fromkeys(r["quantity"] for r in mine):
            part = [r for r in mine if r["quantity"] == q]
            print(f"{key} {title:48s} {q:66s} {sum(r['passed'] for r in part):2d}/{len(part):<2d} largest {max(r['error'] for r in part):8.1e}  limit {limits[q]:g}")
    bad = [r for r in rows if not r["passed"]]
    print(f"{len(rows) - len(bad)} of {len(rows)} limits met")
    if argv:
        d = {"python": platform.python_version(), "numpy": np.__version__, "package": bp.__version__, "limits_sha256": hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(), "rows": rows}
        Path(argv[0]).write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
