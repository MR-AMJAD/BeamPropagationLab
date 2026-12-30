"""Reference values that do not use beampropagationlab or opticalagent-core.

Closed forms and Gauss-Legendre integrals, written separately and with another numerical method than the FFT engine.
Angles in rad, lengths in mm, wavelengths lam in mm in the medium.
"""
import math

import numpy as np


def nodes(a, b, n):
    x, w = np.polynomial.legendre.leggauss(n)
    return (b - a) / 2 * x + (a + b) / 2, (b - a) / 2 * w


def bessel(order, x):
    """J_order(x) = mean over t of cos(order t - x sin t); the trapezium rule converges geometrically for a periodic integrand."""
    x = np.atleast_1d(np.asarray(x, float))
    m = int(np.max(np.abs(x), initial=0)) + 60
    t = 2 * np.pi * np.arange(2 * m) / (2 * m)
    out = np.empty(x.shape)
    for i in np.ndindex(x.shape):
        out[i] = np.mean(np.cos(order * t - x[i] * np.sin(t)))
    return out


# ---- Gaussian beams, closed form
def gaussian_radius(w0, lam, z, m2=1.0):
    return math.sqrt(w0 ** 2 + (m2 * lam * z / (math.pi * w0)) ** 2)


def gaussian_field(x, y, w0, lam, z):
    """Fundamental mode of unit power, time dependence exp(-i omega t), without exp(ikz)."""
    zr = math.pi * w0 ** 2 / lam
    c = 1 / complex(1, z / zr)
    return math.sqrt(2 / math.pi) / w0 * c * np.exp(-(x ** 2 + y ** 2) / w0 ** 2 * c)


def self_lens(w0, lam, s, f, m2=1.0):
    """Waist behind a thin lens (S. A. Self 1983): (new waist radius, distance from the lens); s = waist to lens."""
    zr = math.pi * w0 ** 2 / (lam * m2)
    m = 1 / math.sqrt((1 - s / f) ** 2 + (zr / f) ** 2)
    return m * w0, f + m * m * (s - f)


def clipped(a, w):
    return 1 - math.exp(-2 * a * a / (w * w))


def clipped_elliptic(a, wx, wy, n=400):
    """Transmitted share of an elliptical Gaussian beam through a circle, polar integration."""
    r, wr = nodes(0, a, n)
    t = 2 * np.pi * np.arange(n) / n
    I = 2 / (math.pi * wx * wy) * np.exp(-2 * r[:, None] ** 2 * ((np.cos(t) / wx) ** 2 + (np.sin(t) / wy) ** 2))
    return float((wr * r) @ I.mean(axis=1) * 2 * np.pi)


# ---- diffraction
def airy(v):
    """Intensity (axis = 1) for v = 2 pi a r / (lam z)."""
    v = np.atleast_1d(np.asarray(v, float))
    out = np.ones(v.shape)
    k = np.abs(v) > 1e-9
    out[k] = (2 * bessel(1, v[k]) / v[k]) ** 2
    return out


def airy_energy(v):
    return 1 - bessel(0, v) ** 2 - bessel(1, v) ** 2


def first_zero_j1():
    a, b = 3.0, 4.5
    for _ in range(60):
        m = (a + b) / 2
        a, b = (m, b) if bessel(1, m)[0] > 0 else (a, m)
    return (a + b) / 2


def sinc2(x, width, lam, z):
    v = np.pi * width * np.asarray(x, float) / (lam * z)
    return np.where(np.abs(v) < 1e-12, 1.0, np.sin(v) / np.where(v == 0, 1, v)) ** 2


def radial_fresnel(r, z, lam, a, amplitude, extra_phase=lambda rho: 0 * rho, n=1500):
    """Field at radius r behind a round, rotationally symmetric aperture (Fresnel integral), without exp(ikz)."""
    rho, w = nodes(0, a, n)
    k = 2 * math.pi / lam
    src = amplitude(rho) * np.exp(1j * (k * rho ** 2 / (2 * z) + extra_phase(rho))) * rho * w
    r = np.atleast_1d(np.asarray(r, float))
    J = bessel(0, np.outer(r, rho) * k / z)
    return k / (1j * z) * np.exp(1j * k * r ** 2 / (2 * z)) * (J @ src)


def ring_width(r, intensity, level):
    """Full width of a round pattern on a line through its centre, from a radial profile that stays above the level inside its brightest radius."""
    top = int(np.argmax(intensity))
    goal = level * intensity[top]
    if intensity[:top + 1].min() <= goal:
        raise ValueError("the centre is darker than the level")
    i = top + int(np.argmax(intensity[top:] < goal))
    return 2 * float(np.interp(-goal, -intensity[i - 1:i + 1], r[i - 1:i + 1]))


def axis_circular(a, z, lam):
    """Exact axis intensity behind a round hole in a unit plane wave (first Rayleigh-Sommerfeld integral)."""
    k, d = 2 * math.pi / lam, math.hypot(a, z)
    return abs(1 - z / d * np.exp(1j * k * (d - z))) ** 2


def slit_fresnel(x, width, z, lam, n=3000):
    """One-dimensional Fresnel integral of a slit in a unit plane wave (the field of a rectangle is a product of two)."""
    s, w = nodes(-width / 2, width / 2, n)
    x = np.atleast_1d(np.asarray(x, float))
    return np.exp(1j * math.pi * (x[:, None] - s) ** 2 / (lam * z)) @ w / np.sqrt(1j * lam * z)


# ---- aberrations; polynomials written out by hand, unit RMS on the pupil
POLYNOMIALS = {
    4: lambda r, t: math.sqrt(3) * (2 * r ** 2 - 1),
    5: lambda r, t: math.sqrt(6) * r ** 2 * np.sin(2 * t),
    6: lambda r, t: math.sqrt(6) * r ** 2 * np.cos(2 * t),
    7: lambda r, t: math.sqrt(8) * (3 * r ** 3 - 2 * r) * np.sin(t),
    8: lambda r, t: math.sqrt(8) * (3 * r ** 3 - 2 * r) * np.cos(t),
    11: lambda r, t: math.sqrt(5) * (6 * r ** 4 - 6 * r ** 2 + 1),
}


def aberrated(x, y, waves, a, f, lam, n=200):
    """Intensity at focal-plane points relative to the ideal axis value: polar integration over the pupil."""
    r, wr = nodes(0, 1, n)
    t = 2 * np.pi * np.arange(2 * n) / (2 * n)
    R, T = r[:, None], t[None, :]
    W = sum(c * POLYNOMIALS[j](R, T) for j, c in waves.items()) + 0 * R * T
    out = []
    for p, q in zip(np.atleast_1d(x), np.atleast_1d(y)):
        e = np.exp(2j * np.pi * (W - a * R * (p * np.cos(T) + q * np.sin(T)) / (lam * f)))
        out.append(abs(2 * (wr * r) @ e.mean(axis=1)) ** 2)
    return np.array(out)


def defocus_axis(waves):
    """Axis intensity for a wavefront error waves * rho^2."""
    return 1.0 if waves == 0 else (math.sin(math.pi * waves) / (math.pi * waves)) ** 2


# ---- first-order optics
def surface_image(s, n1, n2, radius):
    """Image distance behind one spherical surface: n2 / s' = (n2 - n1) / R - n1 / s, with s > 0 a real object in front."""
    return n2 / ((n2 - n1) / radius - n1 / s)


def brewster_plate(t, n):
    """Equivalent air lengths of a plate at Brewster's angle: (tangential, sagittal), Kogelnik et al. 1972."""
    p = math.sqrt(n * n + 1)
    return t * p / n ** 4, t * p / n ** 2
