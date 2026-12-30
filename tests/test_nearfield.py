"""Decaying light, and the recorded near-field and aperture runs again."""
import contextlib
import hashlib
import io
import json
import math
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

import beampropagationlab as bp
from validation import aperture, nearfield

HERE = Path(nearfield.__file__).resolve().parent
LAM = 633e-6


def wave(period, n=1.0):
    g = bp.Grid(128, period * LAM / 16)
    return bp.Field(1 + 0.5 * np.exp(2j * math.pi * np.broadcast_to(g.x, g.shape) / (period * LAM)), g, 633, n)


def orders(f, period):
    turn = np.exp(-2j * math.pi * f.grid.x / (period * LAM))
    return f.u[0].mean(), 2 * (f.u[0] * turn).mean()


class Decaying(unittest.TestCase):
    def go(self, f, *z):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for v in z:
                f = bp.angular_spectrum(f, v * LAM, pad=1, band_limit=False)
        return f

    def test_no_phase_of_its_own(self):
        """A decaying component keeps its phase, so relative to the undiffracted light it turns by -k z."""
        for z in (0.1, 0.25, 0.6):
            zero, one = orders(self.go(wave(0.7), z), 0.7)
            self.assertAlmostEqual(math.remainder(np.angle(one / zero) + 2 * math.pi * z, 2 * math.pi), 0, 9)
            self.assertAlmostEqual(abs(one / zero), math.exp(-2 * math.pi * z * math.sqrt(1 / 0.49 - 1)), 9)

    def test_two_steps_equal_one_step(self):
        self.assertLess(np.abs(self.go(wave(0.8), 0.1, 0.15).u - self.go(wave(0.8), 0.25).u).max(), 1e-12)

    def test_continuous_at_the_limit(self):
        a, b = (orders(self.go(wave(p), 0.3), p)[1] for p in (1 - 1e-9, 1 + 1e-9))
        self.assertLess(abs(a - b), 1e-3)

    def test_the_index_decides_what_decays(self):
        codes = lambda f: {c.code: c.level for c in f.checks}
        self.assertEqual(codes(self.go(wave(0.8), 0.1))["EVANESCENT"], "unreliable")
        self.assertEqual(codes(self.go(wave(0.8, 1.5), 0.1))["EVANESCENT"], "ok")

    def test_backward_steps_lose_it(self):
        f = self.go(wave(0.8), 0.1, -0.1)
        self.assertAlmostEqual(abs(orders(f, 0.8)[0]), 1, 12)
        self.assertLess(abs(orders(f, 0.8)[1]), 1e-12)
        self.assertEqual(f.status, "unreliable")


class Recorded(unittest.TestCase):
    def stored(self, name):
        d = json.loads((HERE / f"{name}_results.json").read_text(encoding="utf-8"))
        self.assertEqual(d["limits_sha256"], hashlib.sha256((HERE / f"{name}_limits.json").read_bytes().replace(b"\r\n", b"\n")).hexdigest())
        self.assertEqual(d["package"], bp.__version__)
        return d["rows"]

    def test_near_field(self):
        old = self.stored("nearfield")
        self.assertFalse([r for r in old if r["passed"] is False])
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            nearfield.main([str(Path(t) / "r.json")])
            new = json.loads((Path(t) / "r.json").read_text(encoding="utf-8"))["rows"]
        key = lambda r: (r["id"], r["quantity"], r["case"], r["passed"], r.get("status"))
        self.assertEqual([key(r) for r in new], [key(r) for r in old])

    def test_apertures(self):
        old = self.stored("aperture")
        self.assertEqual([(r["id"], r["case"]) for r in old if r["passed"] is False], [("A06", "diverging beam after 250 mm, a = 0.5 w")])
        missed = {(r["case"], r["method"]) for r in old if r["id"] == "A01" and not r["meets_V06_limit"]}
        self.assertEqual(missed, {("grid and beam of V06, a = 0.5 w", "summed"), ("grid and beam of V06, a = 0.5 w", "supersampled 2x")})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            new = aperture.study(with_cost=False)["rows"]
        key = lambda r: (r["id"], r["case"], r["method"], r["passed"], r.get("meets_V06_limit"), r.get("status"))
        self.assertEqual([key(r) for r in new], [key(r) for r in old])


if __name__ == "__main__":
    unittest.main()
