import math
import unittest

import numpy as np

import beampropagationlab as bp
from beampropagationlab.clipping import circle_coverage
from beampropagationlab.field import disk
from validation import references as ref
from validation.aperture import offset_reference

G = bp.Grid(200, 0.03)
F = bp.gaussian(G, bp.GaussianBeam(1.0, 633))


class Coverage(unittest.TestCase):
    def test_area_of_the_circle(self):
        for a, c in ((1.0, (0, 0)), (0.7, (0.211, -0.137)), (0.01, (0.004, 0.003))):
            share = circle_coverage(G, a, c)
            self.assertAlmostEqual(share.sum() * G.area / (math.pi * a * a), 1, 11)
            self.assertTrue(((share >= 0) & (share <= 1)).all())

    def test_single_cells_on_a_grid_with_two_spacings(self):
        g = bp.Grid(40, 0.05, 30, 0.08)
        self.assertLess(np.abs(circle_coverage(g, 0.61, (0.02, 0.03)) - disk(g, 0.61, (0.02, 0.03), sub=200)).max(), 1e-3)

    def test_circle_larger_than_the_window(self):
        self.assertAlmostEqual(circle_coverage(G, 100.0).min(), 1, 10)


class Power(unittest.TestCase):
    def test_closed_form(self):
        for a in (0.2, 0.5, 1.0, 2.0):
            p = bp.clipped_power(F, a)
            self.assertAlmostEqual(p.power_w / ref.clipped(a, 1), 1, 8)
            self.assertEqual(p.status, "ok")
            self.assertAlmostEqual(bp.clipped_power(F, a, method="coverage").power_w / ref.clipped(a, 1), 1, 2)

    def test_accuracy_and_estimate_on_a_coarse_and_a_fine_grid(self):
        p = bp.clipped_power(bp.gaussian(bp.Grid.square(48, 6), bp.GaussianBeam(1.0, 633)), 0.5)
        self.assertLess(abs(p.power_w / ref.clipped(0.5, 1) - 1), 1.5e-6)
        p = bp.clipped_power(F, 1.0)
        self.assertLess(p.error_estimate_w, 1e-5 * p.power_w)

    def test_errors_of_opposite_sign_along_an_edge_add_up(self):
        f = bp.circular_aperture(bp.gaussian(bp.Grid(600, 0.01), bp.GaussianBeam(1.0, 633)), 0.5025)
        self.assertNotEqual(bp.clipped_power(f, 0.5).status, "ok")

    def test_centre_and_units(self):
        want = offset_reference(0.6, 1, math.hypot(0.4, 0.3))
        self.assertAlmostEqual(bp.clipped_power(F, "600 um", (0.4, -0.3)).power_w, want, 8)
        g = bp.Grid(220, 0.03, 260, 0.022)                     # different spacing on the two axes, beam and circle both off the axis
        f = bp.gaussian(g, bp.GaussianBeam(1.0, 633), center_mm=(0.2, -0.1))
        self.assertAlmostEqual(bp.clipped_power(f, 0.6, (0.6, 0.2)).power_w, want, 8)

    def test_power_scales_and_phase_does_not_matter(self):
        g = bp.phase_mask(F, lambda x, y: 9 * x ** 2 - 5 * y)
        self.assertAlmostEqual(bp.clipped_power(g, 0.5).power_w, bp.clipped_power(F, 0.5).power_w, 13)
        self.assertAlmostEqual(bp.clipped_power(bp.amplitude_mask(F, 0.5), 0.5).power_w, 0.25 * bp.clipped_power(F, 0.5).power_w, 13)

    def test_sharp_edges_and_coarse_grids_are_not_ok(self):
        self.assertNotEqual(bp.clipped_power(bp.circular_aperture(F, 0.5), 0.5).status, "ok")
        coarse = bp.gaussian(bp.Grid(16, 0.4), bp.GaussianBeam(1.0, 633))
        p = bp.clipped_power(coarse, 1.0)
        self.assertNotEqual(p.status, "ok")
        self.assertLess(abs(p.power_w - ref.clipped(1, 1)), p.error_estimate_w)
        self.assertEqual(bp.clipped_power(F, 0.5, method="coverage").status, "caution")          # no estimate, so never ok

    def test_blocks_do_not_change_the_result(self):
        from beampropagationlab import clipping
        old, clipping.BLOCK = clipping.BLOCK, 100
        try:
            small = bp.clipped_power(F, 1.0)
        finally:
            clipping.BLOCK = old
        self.assertAlmostEqual(small.power_w, bp.clipped_power(F, 1.0).power_w, 14)

    def test_refused(self):
        for bad in (lambda: bp.clipped_power(F, 3.5), lambda: bp.clipped_power(F, 1, (2.5, 0)), lambda: bp.clipped_power(F, 1, (0, -2.5)), lambda: bp.clipped_power(F, 1, (0, 2.5)), lambda: bp.clipped_power(F, -1),
                    lambda: bp.clipped_power(F, math.nan), lambda: bp.clipped_power(F, 1, method="sum")):
            with self.assertRaises(ValueError):
                bad()

    def test_the_aperture_itself_is_unchanged(self):
        """V06 stays a failed row: the power of the field behind the aperture is still the plain sum."""
        f = bp.circular_aperture(bp.gaussian(bp.Grid(600, 0.01), bp.GaussianBeam(1.0, 633)), 0.5)
        self.assertAlmostEqual(f.power_w / ref.clipped(0.5, 1) - 1, -5.25e-3, 4)


if __name__ == "__main__":
    unittest.main()
