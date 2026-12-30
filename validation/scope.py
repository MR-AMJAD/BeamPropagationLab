"""Scope study: oblique mixtures of propagating and decaying light, and what the error estimate of clipped_power covers.

    python -m validation.scope [results.json]

It adds rows to nothing: V06 of the main benchmark and A06 of the aperture study keep their methods, references, limits and failed rows.
References: ``scope_references.py``; limits: ``scope_limits.json``.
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

from . import references as closed
from . import scope_references as ref

NM = 633.0
LAM = NM * 1e-6
HERE = Path(__file__).resolve().parent


def row(quantity, case, value, reference, error, **extra):
    return {"quantity": quantity, "case": case, "value": float(value), "reference": float(reference), "error": float(error), **extra}


GRIDS = {"even, equal steps": ((48, 0.21), (48, 0.21)), "odd, unequal steps": ((45, 0.23), (63, 0.17))}          # samples, step in wavelengths of the medium
ORDERS = ((3, 2), (-4, 5), (7, -6), (-9, -8), (0, 13), (-15, 1), (18, 17), (-20, 21))                            # positive and negative, up to near the largest frequency


def s01():
    """Eight oblique orders and the undiffracted one in one field.  Every order is read from the result by projection."""
    for text, ((nx, dx), (ny, dy)) in GRIDS.items():
        for n in (1.0, 1.33, 1.5, 2.4):
            lam = LAM / n
            g = bp.Grid(nx, dx * lam, ny, dy * lam)
            wave = lambda p, q: np.exp(2j * math.pi * (p * g.x[None, :] / g.width_mm[0] + q * g.y[:, None] / g.width_mm[1]))
            amp = [0.12 * np.exp(1j * i) for i in range(len(ORDERS))]
            f = bp.Field(1 + sum(c * wave(*o) for c, o in zip(amp, ORDERS)), g, NM, n)
            share = 0.12 ** 2 * sum((lam * p / g.width_mm[0]) ** 2 + (lam * q / g.width_mm[1]) ** 2 > 1 for p, q in ORDERS) / (1 + 0.12 ** 2 * len(ORDERS))
            for z in (0.0, 0.07, 0.4, 2.5, 40.0):
                out = bp.angular_spectrum(f, z * lam, pad=1, band_limit=False)
                zero, worst, kind = out.u.mean(), 0.0, [0, 0]
                for c, (p, q) in zip(amp, ORDERS):
                    fx, fy = p / g.width_mm[0], q / g.width_mm[1]
                    kind[lam * math.hypot(fx, fy) > 1] += 1
                    worst = max(worst, abs((out.u * wave(-p, -q)).mean() / zero / c - ref.oblique_order(fx, fy, lam, z * lam)))
                case = f"{text}, index {n:g}, distance {z:g} wavelengths, {kind[0]} propagating and {kind[1]} decaying orders"
                yield row("complex ratio of oblique orders", case, worst, 0, worst, status=out.status)
                if z:
                    v = next(c.value for c in out.checks if c.code == "EVANESCENT")
                    yield row("share of decaying light in the check", case, v, share, abs(v - share), status=out.status)
                else:
                    yield row("field after the distance zero", case, 0, 0, np.abs(out.u - f.u).max(), status=out.status)


DIVERGING = 0.1, 250.0                                          # waist and distance of row A06


def s02():
    """The missed row A06 again: same field, same circle, two theories."""
    w0, z = DIVERGING
    w = closed.gaussian_radius(w0, LAM, z)
    a, paraxial = w / 2, closed.clipped(w / 2, w)
    exact, check = (ref.power_in_circle(w0, LAM, z, a, e) for e in (True, False))
    yield row("reference by plane waves, paraxial, against the closed form", "diverging beam", check, paraxial, abs(check / paraxial - 1))
    yield row("exact against paraxial theory", "diverging beam", exact, paraxial, abs(exact / paraxial - 1))
    for name, go, same in (("angular spectrum", bp.angular_spectrum, exact), ("fresnel", bp.fresnel, paraxial)):
        for text, n, d in (("grid of A06", 512, 0.01), ("half the step", 1024, 0.005), ("twice the window", 1024, 0.01)):
            p = bp.clipped_power(go(bp.gaussian(bp.Grid(n, d), bp.GaussianBeam(w0, NM)), z), a)
            extra = {"status": p.field_status, "estimate": p.error_estimate_w / p.power_w}
            yield row("power against the paraxial closed form", f"{name}, {text}", p.power_w, paraxial, abs(p.power_w / paraxial - 1), **extra)
            yield row("power against a reference of the same theory", f"{name}, {text}", p.power_w, same, abs(p.power_w / same - 1), **extra)


BEAMS = (("diverging beam of A06", 0.1, 250.0, 512, 0.01), ("collimated beam", 0.5, 400.0, 256, 0.02), ("small waist", 0.03, 15.0, 384, 0.006),
         ("step too coarse for the waist", 0.03, 15.0, 128, 0.03), ("step slightly coarse", 0.1, 100.0, 128, 0.04), ("window too small", 0.1, 400.0, 128, 0.01),
         ("window slightly small", 0.1, 250.0, 256, 0.008))


def s03():
    """Nested grids: is a result that they call converged right?  Exact references for the angular spectrum, closed forms for Fresnel."""
    for text, w0, z, n, d in BEAMS:
        a = closed.gaussian_radius(w0, LAM, z) / 2
        for name, go, exact in (("angular spectrum", bp.angular_spectrum, True), ("fresnel", bp.fresnel, False)):
            g = bp.Grid(n, d)
            r = bp.refine_clipped_power(lambda q: go(bp.gaussian(q, bp.GaussianBeam(w0, NM)), z), g, a)
            want = ref.power_in_circle(w0, LAM, z, a) if exact else closed.clipped(a, 2 * a)
            say = {"status": r["status"], "changes": r["relative_change_of_the_power"], "reasons": r["reasons"]}
            yield row("power called converged", f"{text}, {name}", r["power_w"], want, abs(r["power_w"] / want - 1), **say)
            if not exact:                                       # the closed form of the complex field is paraxial
                u = closed.gaussian_field(g.x[None, :], g.y[:, None], w0, LAM, z)
                got = go(bp.gaussian(g, bp.GaussianBeam(w0, NM)), z).u
                e = float(np.linalg.norm(got - u) / np.linalg.norm(u))
                yield row("field called ok for propagation", f"{text}, {name}", e, 0, e, status=r["field_for_propagation"], changes=r["relative_change_of_the_field"])


CASES = {"S01": ("Oblique orders, propagating and decaying", s01), "S02": ("Cause of the missed row A06", s02), "S03": ("Nested grids", s03)}
RIGHT = {"power called converged": "converged", "field called ok for propagation": "ok"}          # a row passes if it is right or not called so


def study():
    raw = (HERE / "scope_limits.json").read_bytes().replace(b"\r\n", b"\n")
    limits, rows = json.loads(raw), []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for key, (_, fn) in CASES.items():
            for r in fn():
                q, limit = r["quantity"], limits.get(r["quantity"])
                r |= {"id": key, "limit": limit, "passed": None if limit is None else bool(r["error"] <= limit or (q in RIGHT and r["status"] != RIGHT[q]))}
                rows.append(r)
    return {"python": platform.python_version(), "numpy": np.__version__, "package": bp.__version__, "limits_sha256": hashlib.sha256(raw).hexdigest(), "rows": rows}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    d = study()
    for q in dict.fromkeys((r["id"], r["quantity"]) for r in d["rows"]):
        part = [r for r in d["rows"] if (r["id"], r["quantity"]) == q]
        print(f"{q[0]} {q[1]:62s} {sum(r['passed'] is True for r in part):3d}/{len(part):<3d} largest {max(r['error'] for r in part):8.1e}  limit {part[0]['limit']}")
    bad = [r for r in d["rows"] if r["passed"] is False]
    for r in bad:
        print("MISSED", r["id"], r["quantity"], r["case"], f"{r['error']:.3g}", r.get("status"))
    print(f"{sum(r['passed'] is True for r in d['rows'])} of {sum(r['passed'] is not None for r in d['rows'])} limits met")
    if argv:
        Path(argv[0]).write_text(json.dumps(d, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
