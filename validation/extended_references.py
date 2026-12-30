"""Closed forms for the extended benchmark.  No import of beampropagationlab or opticalagent-core.

Lengths in mm, wavelength in the medium, time dependence exp(-i omega t), without exp(ikz).
"""
import math

import numpy as np

from .references import bessel


def _parts(w0, lam, z):
    zr = math.pi * w0 ** 2 / lam
    return w0 * math.hypot(1, z / zr), z / (z * z + zr * zr), math.atan(z / zr)          # radius, 1/R, Gouy angle


def hermite(n, x):
    a, b = np.ones_like(x), 2 * x
    if n == 0:
        return a
    for k in range(1, n):
        a, b = b, 2 * x * b - 2 * k * a
    return b


def hermite_gauss(x, y, m, n, w0, lam, z):
    """Mode TEM_mn of unit power."""
    w, c, g = _parts(w0, lam, z)
    s = math.sqrt(2) / w
    amp = math.sqrt(2 / (math.pi * 2 ** (m + n) * math.factorial(m) * math.factorial(n))) / w
    r2 = x * x + y * y
    return amp * hermite(m, s * x) * hermite(n, s * y) * np.exp(-r2 / w ** 2 + 1j * math.pi * r2 * c / lam - 1j * (m + n + 1) * g)


def laguerre_gauss(x, y, p, l, w0, lam, z):
    """Mode with radial index p and azimuthal index l (phase exp(i l phi)) of unit power."""
    w, c, g = _parts(w0, lam, z)
    r2, a = x * x + y * y, abs(l)
    t = 2 * r2 / w ** 2
    poly = sum((-1) ** k * math.comb(p + a, p - k) * t ** k / math.factorial(k) for k in range(p + 1))
    amp = math.sqrt(2 * math.factorial(p) / (math.pi * math.factorial(p + a))) / w
    return amp * t ** (a / 2) * poly * np.exp(-r2 / w ** 2 + 1j * math.pi * r2 * c / lam - 1j * (2 * p + a + 1) * g + 1j * l * np.arctan2(y, x))


def cosine_grating(x, period, depth, lam, z):
    """Field 1 + depth cos(2 pi x / period) after the distance z, exact scalar theory.  A period below the wavelength gives decaying orders."""
    s = 1 - (lam / period) ** 2
    k = 2 * math.pi / lam
    order = np.exp(1j * k * z * (math.sqrt(s) - 1)) if s >= 0 else math.exp(-k * z * math.sqrt(-s)) * np.exp(-1j * k * z)
    return 1 + depth * np.cos(2 * math.pi * x / period) * order


def disc_axis(a, w, lam, z):
    """Intensity on the axis behind an opaque disc of radius a in the waist of a Gaussian beam of unit power (Fresnel integral, closed form)."""
    k = 2 * math.pi / lam
    c = 1 / w ** 2 - 1j * k / (2 * z)
    return abs(math.sqrt(2 / math.pi) / w * k / (2 * z) * np.exp(-a * a * c) / c) ** 2


def annulus(r, a, b, lam, f):
    """Focal intensity of a uniformly lit ring between the radii b and a, relative to the axis."""
    def part(q):
        v = 2 * math.pi * q * np.abs(np.asarray(r, float)) / (lam * f)
        out = np.ones(v.shape)
        out[v > 1e-9] = 2 * bessel(1, v[v > 1e-9]) / v[v > 1e-9]
        return q * q * out
    return ((part(a) - part(b)) / (a * a - b * b)) ** 2


def double_slit(x, width, distance, lam, f):
    v = np.asarray(x, float) / (lam * f)
    return (np.sinc(width * v) * np.cos(math.pi * distance * v)) ** 2


def matrix_chain(w0, lam, elements):
    """Radius and curvature behind a list of ('space', L) and ('lens', f), by complex 2 x 2 matrices acting on the ray (1, 1/q)."""
    y, u = 1 + 0j, 1 / complex(0, -math.pi * w0 ** 2 / lam)
    for kind, v in elements:
        if kind == "space":
            y = y + v * u
        else:
            u = u - y / v
    return math.sqrt(lam / (math.pi * abs((u / y).imag))), (u / y).real
