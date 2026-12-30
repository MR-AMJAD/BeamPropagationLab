"""References for the near-field benchmark.  No import of beampropagationlab or opticalagent-core, no Fourier transform.

Lengths in mm, wavelength in the medium, time dependence exp(-i omega t), without exp(ikz).
"""
import math

import numpy as np

from .references import nodes


def order(period, lam, z):
    """Factor of a grating order of the given period relative to the undiffracted order.  Below the wavelength it decays."""
    s, k = 1 - (lam / period) ** 2, 2 * math.pi / lam
    if s >= 0:
        return complex(np.exp(1j * k * z * (math.sqrt(s) - 1)))
    return complex(math.exp(-k * z * math.sqrt(-s)) * np.exp(-1j * k * z))


def _bessel_i0_scaled(x):
    """exp(-x) I0(x) as a mean over the angle."""
    t = 2 * np.pi * (np.arange(256) + 0.5) / 256
    return np.exp(np.multiply.outer(x, np.cos(t) - 1)).mean(axis=-1)


def gaussian_spot(x, w, lam, z):
    """Field at the distance x from the axis behind the plane field exp(-r^2 / w^2): first Rayleigh-Sommerfeld integral.

    u(P) = 1/(2 pi) integral u0 (z / d) (1/d - i k) exp(i k d) / d dA, d = distance from the source point.  It adds spherical waves, not plane
    waves, so propagating and decaying parts are never separated.  In polar coordinates around the foot of P the angle can be done first.
    """
    k, out = 2 * math.pi / lam, []
    for c in np.atleast_1d(np.asarray(x, float)):
        end, total = abs(c) + 8 * w, 0.0
        cuts = np.concatenate([[0.0], np.geomspace(z / 8, end, 40)]) if z / 8 < end else np.array([0.0, end])
        for a, b in zip(cuts[:-1], cuts[1:]):
            r, wr = nodes(a, b, 40)
            d = np.hypot(r, z)
            source = np.exp(-((r - abs(c)) / w) ** 2) * _bessel_i0_scaled(2 * r * abs(c) / w ** 2)
            total += np.sum(wr * r * source * z / d ** 2 * (1 / d - 1j * k) * np.exp(1j * k * (d - z)))
        out.append(total)
    return np.array(out)
