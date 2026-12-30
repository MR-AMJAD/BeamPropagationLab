"""Near-field benchmark: decaying light, index and wavelength, backward steps, padding, power.   python -m validation.nearfield [results.json]

Each function yields (quantity, value, reference, error, extra).  References: ``nearfield_references.py``; limits: ``nearfield_limits.json``.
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

from . import nearfield_references as ref
from . import references as closed

NM = 633.0
LAM = NM * 1e-6
HERE = Path(__file__).resolve().parent


def row(quantity, value, reference, error, case="", **extra):
    return {"quantity": quantity, "case": case, "value": float(value), "reference": float(reference), "error": float(error), **extra}


def grating(period, nm=NM, n=1.0, depth=0.5, samples=16, periods=16):
    g = bp.Grid(samples * periods, period / samples)
    x = np.broadcast_to(g.x, g.shape)
    return bp.Field(1 + depth * np.cos(2 * math.pi * x / period), g, nm, n)


def ratio(f, period, depth=0.5):
    """Complex amplitude of the first order divided by that of the undiffracted order, 1 in the source plane."""
    u = f.u[0]
    return (u * np.exp(-2j * math.pi * f.grid.x / period)).mean() * 2 / depth / u.mean()


def n01():
    for p in (3.0, 1.25, 1.02, 0.98, 0.8, 0.5):
        for z in (0.05, 0.2, 1.0):
            f = bp.angular_spectrum(grating(p * LAM), z * LAM, pad=1, band_limit=False)
            got, want = ratio(f, p * LAM), ref.order(p * LAM, LAM, z * LAM)
            c = f"period {p:g}, distance {z:g} wavelengths, {'propagates' if p > 1 else 'decays'}"
            yield row("complex ratio of two orders", abs(got), abs(want), abs(got - want), c, status=f.status)
            if p < 1:
                yield row("decay of the amplitude", abs(got), abs(want), abs(abs(got) - abs(want)), c, status=f.status)


def spot(n, window, w, z, **how):
    """Largest error of a spot relative to its largest value, on the axis cut inside three spot radii."""
    g = bp.Grid.square(n, window * LAM)
    f = bp.angular_spectrum(bp.Field(np.exp(-g.r2() / (w * LAM) ** 2), g, NM), z * LAM, **how)
    keep = np.flatnonzero((g.x >= 0) & (g.x <= 3 * w * LAM))
    want = ref.gaussian_spot(g.x[keep], w * LAM, LAM, z * LAM)
    return np.abs(f.u[n // 2, keep] - want).max() / np.abs(want).max(), f


def n02():
    for w in (0.2, 0.4, 1.0):
        for z in (0.05, 0.2, 1.0, 3.0):
            e, f = spot(512, 32, w, z)
            yield row("field of a spot near the wavelength", 0, 0, e, f"radius {w:g}, distance {z:g} wavelengths", status=f.status)


def n03():
    """Sample distance at a fixed window, then window at a fixed sample distance."""
    for n in (32, 64, 128, 256, 512):
        e, f = spot(n, 32, 0.4, 0.2)
        yield row("sample distance" if n < 512 else "field of the finest grid", 0, 0, e, f"{n} samples, window 32 wavelengths", status=f.status)
    for window in (4, 8, 16, 32, 64):
        for band in (True, False):
            e, f = spot(16 * window, window, 0.4, 1.0, band_limit=band)
            yield row("window", 0, 0, e, f"window {window} wavelengths, band limit {'on' if band else 'off'}", status=f.status)


def n04():
    n = 1.5
    for p in (0.5, 0.9, 2.0):                                  # in vacuum wavelengths; 0.9 decays in vacuum and propagates in the medium
        z = 0.3 * LAM
        a = bp.angular_spectrum(grating(p * LAM, NM, n), z, pad=1, band_limit=False)
        b = bp.angular_spectrum(grating(p * LAM, NM / n), z, pad=1, band_limit=False)
        c = f"period {p:g} vacuum wavelengths, index {n:g}"
        yield row("same wavelength in the medium, same field", 0, 0, np.abs(a.u - b.u).max(), c)
        yield row("order in a medium", abs(ratio(a, p * LAM)), abs(ref.order(p * LAM, LAM / n, z)), abs(ratio(a, p * LAM) - ref.order(p * LAM, LAM / n, z)), c)
    for nm in (400.0, 1064.0, 1550.0):
        lam = nm * 1e-6
        f = bp.angular_spectrum(grating(0.7 * lam, nm), 0.2 * lam, pad=1, band_limit=False)
        yield row("order in a medium", abs(ratio(f, 0.7 * lam)), abs(ref.order(0.7 * lam, lam, 0.2 * lam)), abs(ratio(f, 0.7 * lam) - ref.order(0.7 * lam, lam, 0.2 * lam)), f"vacuum wavelength {nm:g} nm, period 0.7 wavelengths")


def n05():
    """Backward steps restore what propagates and never what has decayed."""
    f = grating(1.3 * LAM)
    back = bp.angular_spectrum(bp.angular_spectrum(f, 2 * LAM, pad=1, band_limit=False), -2 * LAM, pad=1, band_limit=False)
    yield row("round trip of the propagating part", 0, 0, np.abs(back.u - f.u).max(), "period 1.3 wavelengths", status=back.status)
    f = grating(0.8 * LAM)
    back = bp.angular_spectrum(bp.angular_spectrum(f, 0.1 * LAM, pad=1, band_limit=False), -0.1 * LAM, pad=1, band_limit=False)
    yield row("round trip of the propagating part", abs(back.u.mean()), 1, abs(back.u.mean() - 1), "undiffracted order, other order decays", status=back.status)
    yield row("decaying part left after a backward step", abs(ratio(back, 0.8 * LAM)), 0, abs(ratio(back, 0.8 * LAM)), "period 0.8 wavelengths", status=back.status)
    yield row("field missing after the round trip", np.abs(back.u - f.u).max(), 0.5, np.abs(back.u - f.u).max(), "period 0.8 wavelengths", status=back.status)


def n06():
    for p, z in ((1.3, 0.5), (0.8, 0.1), (0.5, 0.05)):
        f = grating(p * LAM)
        g = bp.angular_spectrum(f, z * LAM, pad=1, band_limit=False)
        area = f.grid.nx * f.grid.ny * f.grid.area
        want = area * (1 + 0.125 * abs(ref.order(p * LAM, LAM, z * LAM)) ** 2)
        yield row("power after the step", g.power_w, want, abs(g.power_w / want - 1), f"period {p:g}, distance {z:g} wavelengths", status=g.status)
        s = g.steps[-1]
        yield row("power lost equals the recorded step", s.before_w - s.after_w, f.power_w - g.power_w, abs((s.before_w - s.after_w) - (f.power_w - g.power_w)) / f.power_w, f"period {p:g}")


def n07():
    """A setting passes if its error is below the limit or if it is not called ok."""
    w0 = 0.05
    for pad in (1, 2, 4):
        for band in (True, False):
            for z in (30.0, 200.0):
                g = bp.Grid(128, 0.006)
                f = bp.angular_spectrum(bp.gaussian(g, bp.GaussianBeam(w0, NM)), z, pad=pad, band_limit=band)
                r = closed.gaussian_field(g.x[None, :], g.y[:, None], w0, LAM, z)
                yield row("wrong setting is marked", 0, 0, np.linalg.norm(f.u - r) / np.linalg.norm(r), f"beam, padding {pad}, band limit {'on' if band else 'off'}, {z:g} mm", status=f.status)
    for n in (64, 128, 256, 1024):
        e, f = spot(n, 32, 0.4, 0.2)
        yield row("wrong setting is marked", 0, 0, e, f"spot of 0.4 wavelengths, sample distance {32 / n:g} wavelengths", status=f.status)


CASES = {"N01": ("Phase and decay of a grating order", n01), "N02": ("Spots near the wavelength against spherical waves", n02), "N03": ("Convergence in the near field", n03),
         "N04": ("Index and wavelength", n04), "N05": ("Backward steps", n05), "N06": ("Power with decaying light", n06), "N07": ("Padding, band limit and sampling", n07)}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    raw = (HERE / "nearfield_limits.json").read_bytes()
    limits, rows = json.loads(raw), []
    warnings.simplefilter("ignore")
    for key, (title, fn) in CASES.items():
        for r in fn():
            r |= {"id": key, "limit": limits.get(r["quantity"])}
            r["passed"] = None if r["limit"] is None else bool(r["error"] <= r["limit"] or (r["quantity"] == "wrong setting is marked" and r["status"] != "ok"))
            rows.append(r)
        mine = [r for r in rows if r["id"] == key]
        for q in dict.fromkeys(r["quantity"] for r in mine):
            part = [r for r in mine if r["quantity"] == q]
            print(f"{key} {title:48s} {q:44s} {sum(r['passed'] is True for r in part):2d}/{len(part):<2d} largest {max(r['error'] for r in part):8.1e}  limit {limits.get(q)}")
    bad = [r for r in rows if r["passed"] is False]
    print(f"{sum(r['passed'] is True for r in rows)} of {sum(r['passed'] is not None for r in rows)} limits met")
    if argv:
        d = {"python": platform.python_version(), "numpy": np.__version__, "package": bp.__version__, "limits_sha256": hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(), "rows": rows}
        Path(argv[0]).write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8", newline="\n")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
