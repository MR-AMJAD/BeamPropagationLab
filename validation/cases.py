"""The seventeen benchmark cases.  Each function yields (quantity, value, reference, error, extra) and calculates the reference with
``references`` only.  Limits are in ``limits.json``."""
import math
import warnings

import numpy as np

import beampropagationlab as bp
from beampropagationlab import analysis as an
from beampropagationlab.checks import SamplingWarning
from beampropagationlab.field import element
from beampropagationlab.propagate import matrix_transform

from . import references as ref

rel = lambda v, r: abs(v / r - 1)
NM = 633.0
LAM = NM * 1e-6


def row(quantity, value, reference, error, case="", **extra):
    return {"quantity": quantity, "case": case, "value": float(value), "reference": float(reference), "error": float(error), **extra}


def v01():
    w0 = 0.1
    b = bp.GaussianBeam(w0, NM)
    zr = math.pi * w0 ** 2 / LAM
    for k in (0.5, 1.0, 3.0):
        z = k * zr
        for name, go in (("angular spectrum", bp.angular_spectrum), ("Fresnel transfer", bp.fresnel), ("Fresnel integral", lambda f, z: bp.fresnel(f, z, bp.Grid(400, 0.004 * math.hypot(1, k))))):
            f = go(bp.gaussian(bp.Grid(400, 0.008), b), z)
            X, Y = np.meshgrid(f.grid.x, f.grid.y)
            r = ref.gaussian_field(X, Y, w0, LAM, z)
            c = f"{name}, z = {k:g} z_R"
            yield row("radius", an.second_moments(f)["radius_x_mm"], ref.gaussian_radius(w0, LAM, z), rel(an.second_moments(f)["radius_x_mm"], ref.gaussian_radius(w0, LAM, z)), c, status=f.status)
            yield row("field", 0, 0, np.linalg.norm(f.u - r) / np.linalg.norm(r), c, status=f.status)
            p = np.angle(f.u[200, 200])
            yield row("axis phase (rad)", p, -math.atan(k), abs(p + math.atan(k)), c, status=f.status)


def v02():
    for w0, s, foc in ((0.5, 80.0, 120.0), (0.2, 300.0, 150.0), (1.0, 0.0, 200.0)):
        w1, s1 = ref.self_lens(w0, LAM, s, foc)
        zr1 = math.pi * w1 ** 2 / LAM
        c = f"w0 {w0:g}, s {s:g}, f {foc:g} mm"
        out = bp.System([bp.Space(s), bp.ThinLens(foc)]).propagate(bp.GaussianBeam(w0, NM)).output.x
        yield row("waist radius", out.w0_mm, w1, rel(out.w0_mm, w1), "first order, " + c)
        yield row("waist position / Rayleigh range", out.waist_z_mm, s1, abs(out.waist_z_mm - s1) / zr1, "first order, " + c)
        wl = ref.gaussian_radius(w0, LAM, s)
        g = bp.Grid(1024, 8 * wl / 1024)
        behind = element(bp.gaussian(g, bp.GaussianBeam(w0, NM), z_mm=s), bp.ThinLens(foc))
        z = s1 + zr1 * np.array([-0.6, -0.3, 0.0, 0.3, 0.6])
        fs = [bp.fresnel(behind, v, bp.Grid(256, w1 / 24)) for v in z]
        w2 = [an.second_moments(f)["radius_x_mm"] ** 2 for f in fs]
        p = np.polyfit(z - s1, w2, 2)
        z0 = -p[1] / (2 * p[0])
        yield row("waist radius", math.sqrt(np.polyval(p, z0)), w1, rel(math.sqrt(np.polyval(p, z0)), w1), "sampled, " + c, status=fs[2].status)
        yield row("waist position / Rayleigh range", z0 + s1, s1, abs(z0) / zr1, "sampled, " + c, status=fs[2].status)


def _telescope():
    w0, f1, f2, before, after = 0.5, 60.0, 240.0, 60.0, 240.0
    s = bp.Telescope(f1, f2).system(before, after)
    g = bp.Grid(1024, 5 / 1024)
    f = bp.run(bp.gaussian(g, bp.GaussianBeam(w0, NM)), s, {2: bp.Grid(1024, 0.0115)})[-1]
    wa, sa = ref.self_lens(w0, LAM, before, f1)
    wb, sb = ref.self_lens(wa, LAM, f1 + f2 - sa, f2)
    return s, f, wb, sb, after


def v03():
    s, f, wb, sb, after = _telescope()
    w = ref.gaussian_radius(wb, LAM, after - sb)
    o = s.propagate(bp.GaussianBeam(0.5, NM)).output.x
    yield row("output radius", o.radius_mm(), w, rel(o.radius_mm(), w), "first order")
    r = an.second_moments(f)["radius_x_mm"]
    yield row("output radius", r, w, rel(r, w), "sampled", status=f.status)
    X, Y = np.meshgrid(f.grid.x, f.grid.y)
    e = ref.gaussian_field(X, Y, wb, LAM, after - sb)
    t = np.vdot(e, f.u)
    yield row("field", 0, 0, np.linalg.norm(f.u - e * t / abs(t)) / np.linalg.norm(e), "sampled", status=f.status)


def _airy(n=512, a=2.0, foc=200.0):
    g = bp.Grid(n, 2.56 * a / n)
    p = bp.circular_aperture(bp.plane_wave(g, NM), a)
    return p, bp.focal_plane(p, foc, bp.Grid(501, 0.001))


def v04():
    a, foc = 2.0, 200.0
    p, f = _airy()
    unit = LAM * foc / (2 * math.pi * a)
    I0 = (math.pi * a * a / (LAM * foc)) ** 2
    x, I = an.cut(f)
    r = ref.airy(x / unit)
    yield row("profile (absolute, axis = 1)", I.max() / I0, 1, np.abs(I / I0 - r).max(), "x cut", status=f.status)
    d = np.sqrt(f.grid.r2())
    pick = (d > 0) & (np.arange(d.size).reshape(d.shape) % 997 == 0)
    yield row("profile (absolute, axis = 1)", 0, 0, np.abs(f.intensity[pick] / I0 - ref.airy(d[pick] / unit)).max(), "points in all directions", status=f.status)
    yield row("axis intensity", an.axis_value(f), I0, rel(an.axis_value(f), I0), status=f.status)
    zero = ref.first_zero_j1() * unit
    k = np.linspace(0.97, 1.03, 61) * zero
    amp = matrix_transform(p.u, p.grid, k / (LAM * foc), np.array([0.0]))[0].real
    j = int(np.argmin(np.abs(amp)))
    found = k[j - 1] - amp[j - 1] * (k[j + 1] - k[j - 1]) / (amp[j + 1] - amp[j - 1])
    yield row("first dark ring", found, zero, rel(found, zero))
    v = np.array([2.0, ref.first_zero_j1(), 7.0156])
    e = an.encircled_energy(f, v * unit, total_w=math.pi * a * a)
    for vi, ei, ri in zip(v, e, ref.airy_energy(v)):
        yield row("encircled energy (absolute)", ei, ri, abs(ei - ri), f"v = {vi:.3f}", status=f.status)


def v05():
    wx, wy, z = 0.6, 0.35, 150.0
    p = bp.rectangular_aperture(bp.plane_wave(bp.Grid(300, 0.004), NM), wx, wy)
    f = bp.focal_plane(p, z, bp.Grid(301, 0.004))
    I0 = (wx * wy / (LAM * z)) ** 2
    for ax, w in (("x", wx), ("y", wy)):
        x, I = an.cut(f, ax)
        yield row("profile (absolute, axis = 1)", I.max() / I0, 1, np.abs(I / I0 - ref.sinc2(x, w, LAM, z)).max(), f"{ax} cut, lens focus", status=f.status)
    far = 40000.0
    q = bp.fraunhofer(p, far, bp.Grid(301, 1.0))
    x, I = an.cut(q)
    yield row("profile (absolute, axis = 1)", 1, 1, np.abs(I / (wx * wy / (LAM * far)) ** 2 - ref.sinc2(x, wx, LAM, far)).max(), "far field at 40 m", status=q.status)


def v06():
    w = 1.0
    for k in (0.5, 1.0, 1.5):
        f = bp.circular_aperture(bp.gaussian(bp.Grid(600, 0.01), bp.GaussianBeam(w, NM)), k * w)
        yield row("transmitted power", f.power_w, ref.clipped(k * w, w), rel(f.power_w, ref.clipped(k * w, w)), f"a = {k:g} w", status=f.status)
        v = f.steps[-1].covered_area_w
        yield row("transmitted power from open areas", v, ref.clipped(k * w, w), rel(v, ref.clipped(k * w, w)), f"a = {k:g} w", status=f.status)
    b = bp.AstigmaticBeam(bp.GaussianBeam(1.0, NM), bp.GaussianBeam(0.6, NM))
    t = 1 - bp.System([bp.CircularAperture(0.9)]).propagate(b).planes[-1].blocked_estimate
    yield row("elliptic estimate", t, ref.clipped_elliptic(0.9, 1.0, 0.6), rel(t, ref.clipped_elliptic(0.9, 1.0, 0.6)), "first order")


def _aberrated_beam(n=384, width=6.0):
    f = bp.gaussian(bp.Grid(n, width / n), bp.GaussianBeam(0.4, NM), power_w=0.25)
    return bp.phase_mask(f, lambda x, y: 1.5 * np.exp(-(x ** 2 + (y - 0.2) ** 2) / 0.2))


def v07():
    f = _aberrated_beam()
    for name, g in (("angular spectrum", bp.angular_spectrum(f, 500)), ("Fresnel transfer", bp.fresnel(f, 500)), ("lens", element(f, bp.ThinLens(400))), ("phase mask", f)):
        yield row("power change", g.power_w, 0.25, rel(g.power_w, 0.25), name, status=g.status)


def v08():
    f = _aberrated_beam()
    for name, go in (("angular spectrum", bp.angular_spectrum), ("Fresnel transfer", bp.fresnel)):
        b = go(go(f, 400), -400)
        yield row("field after the round trip", 0, 0, np.linalg.norm(b.u - f.u) / np.linalg.norm(f.u), name, status=b.status)


def v09():
    f = _aberrated_beam(512)
    for z in (100.0, 500.0, 1000.0):
        a, b = bp.angular_spectrum(f, z), bp.fresnel(f, z)
        yield row("field difference of the methods", 0, 0, an.difference(b, a), f"z = {z:g} mm", status=b.status)


def v10():
    a, z = 0.5, 90.0
    r = ref.axis_circular(a, z, LAM)
    errors = []
    for n in (128, 256, 512, 1024, 2048):
        f = bp.angular_spectrum(bp.circular_aperture(bp.plane_wave(bp.Grid(n, 2.5 / n), NM), a), z)
        errors.append(rel(an.axis_value(f), r))
        last = n == 2048
        yield row("axis intensity at the finest grid" if last else "axis intensity, coarser grid (no limit)", an.axis_value(f), r, errors[-1], f"N = {n}", status=f.status, **({} if last else {"no_limit": True}))
    order = -np.polyfit(np.log2([128, 256, 512, 1024, 2048]), np.log2(errors), 1)[0]
    yield row("observed order", order, 1.0, order, "slope over five grids", at_least=True)


def v11():
    """Pairs of a deliberately bad and a corrected calculation of the same quantity."""
    def pair(name, make, bad, good, truth):
        for label, arg in (("bad", bad), ("corrected", good)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SamplingWarning)
                v, st, codes = make(arg)
            yield row(f"{label} setting", v, truth, rel(v, truth), name, status=st, codes=codes)
    out = lambda f, v: (v, f.status, sorted({c.code for c in f.checks if c.level == "unreliable"}))

    def lens(n):
        f = bp.angular_spectrum(element(bp.gaussian(bp.Grid(n, 8.0 / n), bp.GaussianBeam(1.0, NM)), bp.ThinLens(50.0)), 25)
        return out(f, an.second_moments(f)["radius_x_mm"])
    w1, s1 = ref.self_lens(1.0, LAM, 0, 50.0)
    yield from pair("fast lens on a coarse grid, radius halfway to the focus", lens, 256, 2048, ref.gaussian_radius(w1, LAM, 25 - s1))

    def small(width):
        f = bp.angular_spectrum(bp.gaussian(bp.Grid(round(width / 0.01), 0.01), bp.GaussianBeam(0.05, NM)), 300, band_limit=False)
        return out(f, an.axis_value(f))
    w = ref.gaussian_radius(0.05, LAM, 300)
    yield from pair("window too small (wraparound), axis intensity", small, 0.8, 10.0, 2 / (math.pi * w * w))

    def replica(dx):
        f = bp.fresnel(bp.gaussian(bp.Grid(round(1.2 / dx), dx), bp.GaussianBeam(0.1, NM)), 200, bp.Grid(300, 0.02))
        return out(f, f.power_w)
    yield from pair("output wider than the period of the sum, power", replica, 0.04, 0.01, 1.0)

    def spot(n):
        f = bp.angular_spectrum(element(bp.gaussian(bp.Grid(n, 3.0 / n), bp.GaussianBeam(0.4, NM)), bp.ThinLens(100.0)), 100)
        return out(f, an.axis_value(f))
    w1, s1 = ref.self_lens(0.4, LAM, 0, 100.0)
    yield from pair("focus on a grid that is too coarse, axis intensity", spot, 64, 1024, 2 / (math.pi * ref.gaussian_radius(w1, LAM, 100 - s1) ** 2))

    def narrow(dx):
        g = bp.Grid(round(0.02 / dx) * 4, dx)
        f = bp.gaussian(g, bp.GaussianBeam(0.005, NM))
        return out(f, an.second_moments(f)["radius_x_mm"])
    yield from pair("beam with too few samples, radius", narrow, 0.008, 0.0005, 0.005)


def v12():
    w, a, foc = 1.0, 0.8, 150.0
    f = bp.focal_plane(bp.circular_aperture(bp.gaussian(bp.Grid(640, 0.00625), bp.GaussianBeam(w, NM)), a), foc, bp.Grid(301, 0.0008))
    amp = lambda rho: math.sqrt(2 / math.pi) / w * np.exp(-rho ** 2 / w ** 2)
    lens = lambda rho: -math.pi * rho ** 2 / (LAM * foc)
    x, I = an.cut(f)
    r = np.abs(ref.radial_fresnel(np.abs(x), foc, LAM, a, amp, lens)) ** 2
    yield row("axis intensity", an.axis_value(f), r.max(), rel(an.axis_value(f), r.max()), "focus of the clipped beam", status=f.status)
    yield row("focus profile (absolute, axis = 1)", 1, 1, np.abs(I - r).max() / r.max(), "focus of the clipped beam", status=f.status)
    z = 400.0
    n = bp.angular_spectrum(bp.circular_aperture(bp.gaussian(bp.Grid(1200, 0.005), bp.GaussianBeam(w, NM)), a), z)
    x, I = an.cut(n)
    s = slice(400, 801, 5)
    r = np.abs(ref.radial_fresnel(np.abs(x[s]), z, LAM, a, amp)) ** 2
    yield row("near-field profile (no limit)", I[600], r[40], np.abs(I[s] - r).max() / r.max(), "400 mm behind the aperture", status=n.status, no_limit=True)


def v13():
    a, foc = 1.0, 100.0
    p = bp.circular_aperture(bp.plane_wave(bp.Grid(256, 0.01), NM), a)
    I0 = (math.pi * a * a / (LAM * foc)) ** 2
    out = bp.Grid(101, 0.002)
    for W in (0.25, 0.5, 1.0, 1.7):
        f = bp.focal_plane(bp.defocus(p, a, W), foc, out)
        yield row("axis intensity with defocus (absolute)", an.axis_value(f) / I0, ref.defocus_axis(W), abs(an.axis_value(f) / I0 - ref.defocus_axis(W)), f"W020 = {W:g} waves", status=f.status)
    for name, c in (("astigmatism", {6: 0.1}), ("oblique astigmatism", {5: 0.15}), ("coma", {7: 0.12, 8: -0.05}), ("spherical", {11: 0.08}), ("mixture", {4: 0.05, 5: 0.04, 6: -0.06, 7: 0.05, 8: 0.07, 11: 0.05})):
        f = bp.focal_plane(bp.aberration(p, a, c), foc, out)
        i = np.array([50, 60, 45, 70, 38]), np.array([50, 55, 64, 50, 30])
        r = ref.aberrated(out.x[i[1]], out.y[i[0]], c, a, foc, LAM)
        v = f.intensity[i] / I0
        yield row("image points with Zernike error (absolute)", v[0], r[0], np.abs(v - r).max(), name, status=f.status)
    z = 101.5
    W = a * a / (2 * LAM) * (1 / z - 1 / foc)
    shifted = bp.fresnel(element(bp.circular_aperture(bp.plane_wave(bp.Grid(1024, 0.0025), NM), a), bp.ThinLens(foc)), z, out)
    v = an.axis_value(shifted) / (math.pi * a * a / (LAM * z)) ** 2
    yield row("defocus equals focal shift", v, ref.defocus_axis(W), abs(v - ref.defocus_axis(W)), f"plane 1.5 mm behind the focus, W020 = {W:.3f} waves", status=shifted.status)


def v14():
    b = bp.GaussianBeam(0.4, NM)
    s = bp.System([bp.Space(100), bp.ThinLens(300), bp.Space(80), bp.CylindricalLens(250, "y"), bp.Space(60), bp.Interface(1.5, 200.0), bp.Space(50)])
    f = bp.run(bp.gaussian(bp.Grid(512, 0.01), b), s)[-1]

    def section(fy):                                          # own q propagation, 1/q = 1/R + i lam / (pi w^2)
        q = 1 / complex(0, LAM / (math.pi * 0.16)) + 100
        q = 1 / (1 / q - 1 / 300) + 80
        q = 1 / (1 / q - (1 / 250 if fy else 0)) + 60
        q = 1 / (1 / (1.5 * q) - 0.5 / (1.5 * 200)) + 50
        return math.sqrt(LAM / 1.5 / (math.pi * abs((1 / q).imag)))
    o, m = s.propagate(b).output, an.second_moments(f)
    for ax, r in (("x", section(False)), ("y", section(True))):
        yield row("radius", getattr(o, ax).radius_mm(), r, rel(getattr(o, ax).radius_mm(), r), f"first order, {ax}")
        yield row("radius", m[f"radius_{ax}_mm"], r, rel(m[f"radius_{ax}_mm"], r), f"sampled, {ax}", status=f.status)
    c = bp.focal_plane(bp.circular_aperture(bp.gaussian(bp.Grid(512, 0.01), bp.GaussianBeam(1.0, NM)), 0.7), 150, bp.Grid(301, 0.001))
    w = an.width_at(c) / 2
    yield row("first-order radius for a clipped beam (no limit)", LAM * 150 / math.pi, w, rel(LAM * 150 / math.pi, w), "aperture 0.7 w: first-order optics does not apply", status=c.status, no_limit=True)


def v15():
    wx, wy, z = 1.0, 0.6, 120.0
    f = bp.angular_spectrum(bp.rectangular_aperture(bp.plane_wave(bp.Grid(1500, 0.002), NM), wx, wy), z)
    x, I = an.cut(f)
    s = slice(250, 1251, 7)
    r = np.abs(ref.slit_fresnel(x[s], wx, z, LAM) * ref.slit_fresnel(0.0, wy, z, LAM)[0]) ** 2
    yield row("profile (absolute, plane wave = 1)", I[750], np.interp(0, x[s], r), np.abs(I[s] - r).max(), "x cut 120 mm behind the aperture", status=f.status)


def v16():
    r = ref.surface_image(80.0, 1.0, 1.5, 25.0)
    m = bp.System([bp.Space(80), bp.Interface(1.5, 25.0)]).matrix()
    v = -m[0][1] / m[1][1]
    yield row("distance", v, r, rel(v, r), "image behind one spherical surface")
    n, t = 1.45, 5.0
    a = math.atan(n)
    s = bp.System([bp.TiltedInterface(n, a), bp.Space(t / math.cos(math.asin(math.sin(a) / n))), bp.TiltedInterface(1.0, math.asin(math.sin(a) / n))])
    for ax, d in zip("xy", ref.brewster_plate(t, n)):
        M = s.matrix(ax)
        yield row("distance", M[0][1], d, rel(M[0][1], d), f"plate at Brewster's angle, {ax}")
        yield row("matrix determinant (absolute)", M[0][0] * M[1][1] - M[0][1] * M[1][0], 1, abs(M[0][0] * M[1][1] - M[0][1] * M[1][0] - 1), f"plate, {ax}")
    M = bp.System([bp.Interface(1.5, 25.0), bp.Space(3)]).reduced_matrix()
    d = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    yield row("matrix determinant (absolute)", d, 1, abs(d - 1), "reduced coordinates")


def v17():
    """Fields with rings or a flat top: several samples are equally bright, and the width must still be the one through the centre."""
    w, level = 1.0, math.exp(-2)
    f = bp.circular_aperture(bp.plane_wave(bp.Grid(1024, 0.005), NM), 1.0)
    yield row("1/e2 width", an.width_at(f), 2.0, rel(an.width_at(f), 2.0), "plane wave inside a hole of 2 mm diameter", status=f.status)
    amp = lambda rho: math.sqrt(2 / math.pi) / w * np.exp(-rho ** 2 / w ** 2)
    r = np.linspace(0, 1.6, 641)
    for a, z in ((0.7, 100.0), (1.0, 100.0), (1.0, 700.0), (1.3, 700.0)):
        f = bp.angular_spectrum(bp.circular_aperture(bp.gaussian(bp.Grid(1024, 0.005), bp.GaussianBeam(w, NM)), a), z)
        t = ref.ring_width(r, np.abs(ref.radial_fresnel(r, z, LAM, a, amp, n=400)) ** 2, level)
        for axis in "xy":
            yield row("1/e2 width", an.width_at(f, level, axis), t, rel(an.width_at(f, level, axis), t), f"hole a = {a:g} w, {z:g} mm behind it, {axis}", status=f.status)


CASES = {
    "V01": ("Free-space Gaussian beam", v01), "V02": ("Gaussian beam focused by a thin lens", v02), "V03": ("Gaussian beam through a 4x telescope", v03),
    "V04": ("Circular aperture, Airy pattern", v04), "V05": ("Rectangular aperture, sinc-squared pattern", v05), "V06": ("Clipping by a circular aperture", v06),
    "V07": ("Power conservation", v07), "V08": ("Forward and backward propagation", v08), "V09": ("Fresnel against angular spectrum", v09),
    "V10": ("Grid refinement", v10), "V11": ("Deliberately bad settings and their correction", v11), "V12": ("Diffraction of a clipped Gaussian beam", v12),
    "V13": ("Defocus and aberrations", v13), "V14": ("First-order against sampled propagation", v14), "V15": ("Near field of a rectangular aperture", v15),
    "V16": ("First-order conventions", v16), "V17": ("Width of rings and flat profiles", v17)}
