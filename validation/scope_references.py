"""References for the scope study.  No import of beampropagationlab or opticalagent-core, no Fourier transform.  Lengths in mm."""
import math

import numpy as np

from .references import nodes


def oblique_order(fx, fy, lam, z):
    """exp(i k z (sqrt(1 - lam^2 f^2) - 1)) of one plane wave; for lam f > 1 the root is +i sqrt(lam^2 f^2 - 1) and the wave decays."""
    s, k = 1 - lam * lam * (fx * fx + fy * fy), 2 * math.pi / lam
    root = math.sqrt(s) if s >= 0 else 1j * math.sqrt(-s)
    return complex(np.exp(1j * k * z * root) * np.exp(-1j * k * z))


def _j0(x):
    """Bessel function as a mean over the angle; exact to rounding for arguments below about 1500."""
    t = math.pi * (np.arange(800) + 0.5) / 800
    return np.cos(np.multiply.outer(x, np.sin(t))).mean(axis=-1)


def power_in_circle(w0, lam, z, a, exact=True, n=3000, m=80):
    """Power of a Gaussian beam (1 W, waist w0 at z = 0) inside the radius a after the distance z: sum over its plane waves on radial
    nodes, then a radial integral.  ``exact`` uses the square root, otherwise its paraxial expansion."""
    k = 2 * math.pi / lam
    q, wq = nodes(0, 14 / w0, n)
    r, wr = nodes(0, a, m)
    phase = k * z * (np.sqrt(1 - (q / k) ** 2) - 1) if exact else -z * q * q / (2 * k)
    part = math.sqrt(2 / math.pi) * w0 / 2 * np.exp(-(q * w0 / 2) ** 2 + 1j * phase) * q * wq
    u = np.array([np.sum(_j0(v * q) * part) for v in r])
    return float(np.sum(wr * r * np.abs(u) ** 2) * 2 * math.pi)
