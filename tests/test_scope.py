"""What the error estimate of a power covers, the nested grids, and the recorded scope study."""
import hashlib
import io
import contextlib
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

import beampropagationlab as bp
from opticalagent_core.runs import execute
from beampropagationlab.cli import registry
from validation import references as closed

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "validation"
BEAM = bp.GaussianBeam(0.1, 633)
RADIUS = closed.gaussian_radius(0.1, 633e-6, 100) / 2


def fresnel(g):
    return bp.fresnel(bp.gaussian(g, BEAM), 100)


class Estimate(unittest.TestCase):
    def test_scope_is_part_of_the_result(self):
        p = bp.clipped_power(bp.gaussian(bp.Grid(200, 0.03), bp.GaussianBeam(1.0, 633)), 0.5)
        d = json.loads(json.dumps(p.as_dict(), allow_nan=False))
        self.assertIn("integration", d["scope_of_the_estimate"])
        self.assertIn("not a bound", d["scope_of_the_estimate"])
        self.assertEqual((d["integration_status"], d["field_status"]), ("ok", "ok"))

    def test_state_of_the_field_is_repeated(self):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f = fresnel(bp.Grid(40, 0.01))
        self.assertEqual(f.status, "unreliable")
        self.assertEqual(bp.clipped_power(f, RADIUS).field_status, "unreliable")
        self.assertEqual(bp.clipped_power(f, RADIUS, method="coverage").field_status, "unreliable")

    def test_engine_keeps_two_powers_apart(self):
        inputs = {"wavelength_nm": 633, "beam_radius_mm": 1.0, "aperture_radius_mm": 0.5, "focal_length_mm": 100}
        d = execute(registry(), "clipped_focus", inputs)
        d = (d if isinstance(d, dict) else d.outputs)
        p = json.loads(json.dumps(d.get("outputs", d)))["power_behind_the_aperture"]
        self.assertLess(p["relative_error_of_the_masked_samples"], -1e-3)
        self.assertAlmostEqual(p["integral_in_front_of_the_aperture"]["power_w"], closed.clipped(0.5, 1), 6)


class NestedGrids(unittest.TestCase):
    def test_good_grid(self):
        r = bp.refine_clipped_power(fresnel, bp.Grid(256, 0.01), RADIUS)
        self.assertEqual((r["status"], r["field_for_propagation"], r["reasons"]), ("converged", "ok", []))
        self.assertLess(abs(r["power_w"] / closed.clipped(1, 2) - 1), 1e-6)
        self.assertEqual([x["grid"] for x in r["rows"]], ["used", "half the step", "twice the window", "both"])
        json.dumps(r, allow_nan=False)

    def test_causes_are_separated(self):
        coarse = lambda g: bp.fresnel(bp.gaussian(g, bp.GaussianBeam(0.03, 633)), 15)
        for go, g, a, cause in ((coarse, bp.Grid(128, 0.03), closed.gaussian_radius(0.03, 633e-6, 15) / 2, "sampling"), (fresnel, bp.Grid(64, 0.01), RADIUS, "window")):
            r = bp.refine_clipped_power(go, g, a)
            c = r["relative_change_of_the_power"]
            self.assertEqual((r["status"], max(c, key=c.get)), ("unresolved", cause))
            self.assertNotEqual(r["field_for_propagation"], "ok")
            self.assertTrue(r["reasons"])

    def test_theory_error_is_not_seen_and_the_result_says_so(self):
        r = bp.refine_clipped_power(lambda g: bp.angular_spectrum(bp.gaussian(g, BEAM), 100), bp.Grid(256, 0.01), RADIUS)
        self.assertEqual(r["status"], "converged")
        self.assertIn("paraxial", r["not_covered"])

    def test_missing_grid_is_unresolved(self):
        def small_only(g):
            if g.nx > 256:
                raise bp.MemoryLimitError("too large")
            return fresnel(g)
        r = bp.refine_clipped_power(small_only, bp.Grid(256, 0.01), RADIUS)
        self.assertEqual((r["status"], len(r["rows"]), r["relative_change_of_the_power"]["window"]), ("unresolved", 1, None))
        self.assertNotEqual(r["field_for_propagation"], "ok")

    def test_refused(self):
        g = bp.Grid(256, 0.01)
        for bad in (lambda: bp.refine_clipped_power(fresnel, bp.Grid(255, 0.01), RADIUS), lambda: bp.refine_clipped_power(fresnel, g, RADIUS, tolerance=0),
                    lambda: bp.refine_clipped_power(lambda q: fresnel(g), g, RADIUS), lambda: bp.refine_clipped_power(fresnel, g, RADIUS, field_tolerance=math.nan)):
            with self.assertRaises(ValueError):
                bad()


class Study(unittest.TestCase):
    def test_record_and_repeat(self):
        from validation import scope
        stored = json.loads((HERE / "scope_results.json").read_text(encoding="utf-8"))
        self.assertEqual(stored["limits_sha256"], hashlib.sha256((HERE / "scope_limits.json").read_bytes().replace(b"\r\n", b"\n")).hexdigest())
        self.assertEqual(stored["package"], bp.__version__)
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()):
            scope.main([str(Path(t) / "r.json")])
            new = json.loads((Path(t) / "r.json").read_text(encoding="utf-8"))
        key = lambda r: (r["id"], r["quantity"], r["case"], r["passed"], r.get("status"))
        self.assertEqual([key(r) for r in new["rows"]], [key(r) for r in stored["rows"]])

    def test_references_are_separate(self):
        text = (HERE / "scope_references.py").read_text(encoding="utf-8")
        self.assertNotIn("import beampropagationlab", text)
        self.assertNotIn("fft", text)


if __name__ == "__main__":
    unittest.main()
