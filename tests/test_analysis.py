import math
import unittest

import numpy as np

import beampropagationlab as bp
from beampropagationlab import analysis as an
from validation import references as ref

F = bp.gaussian(bp.Grid(300, 0.01), bp.GaussianBeam(0.4, 633), power_w=2)


class Numbers(unittest.TestCase):
    def test_widths(self):
        self.assertAlmostEqual(an.width_at(F), 0.8, 4)
        self.assertAlmostEqual(an.width_at(F, 0.5, "y"), 0.4 * math.sqrt(2 * math.log(2)), 3)
        with self.assertRaisesRegex(ValueError, "window"):
            an.width_at(F, 1e-40)
        for bad in (0, 1, 2):
            with self.assertRaises(ValueError):
                an.width_at(F, bad)

    def test_width_does_not_depend_on_rounding(self):
        """Rings and flat tops have several equally bright samples.  Noise of the size of rounding must not choose the cut."""
        g = bp.Grid(256, 0.02)
        clipped = bp.circular_aperture(bp.gaussian(g, bp.GaussianBeam(1.0, 633)), 1.0)
        rng = np.random.default_rng(3)
        for name, f in (("flat top", bp.circular_aperture(bp.plane_wave(g, 633), 1.0)), ("ring", bp.angular_spectrum(clipped, 700)), ("ring", bp.angular_spectrum(clipped, 100))):
            I = f.intensity
            self.assertGreater(len(set(np.argwhere(I >= I.max() * (1 - 1e-9))[:, 0])), 1, name)
            for axis in "xy":
                want = an.width_at(f, axis=axis, center_mm=(0, 0))
                for _ in range(8):
                    noisy = bp.Field(f.u * (1 + 1e-15 * rng.standard_normal(f.u.shape)), g, 633)
                    self.assertAlmostEqual(an.width_at(noisy, axis=axis), want, 9, name)

    def test_width_of_a_flat_top_is_its_diameter(self):
        f = bp.circular_aperture(bp.plane_wave(bp.Grid(512, 0.01), 633), 1.0)
        for axis in "xy":
            self.assertAlmostEqual(an.width_at(f, 0.5, axis), 2.0, delta=1.01 * f.grid.dx_mm)      # a hard edge is known to one sample

    def test_width_away_from_the_axis(self):
        g = bp.Grid(300, 0.01)
        spot = lambda x, y: np.exp(-((g.x[None, :] - x) ** 2 + (g.y[:, None] - y) ** 2) / 0.16)
        for x, y in ((0.3, -0.5), (0.305, 0.495)):                      # on a sample, between samples
            f = bp.Field(spot(x, y), g, 633)
            for axis in "xy":
                self.assertAlmostEqual(an.width_at(f, axis=axis), 0.8, 3)
        two = bp.Field(spot(0, -0.8) + spot(0, 0.8), g, 633)
        with self.assertRaisesRegex(ValueError, "center_mm"):
            an.width_at(two)
        self.assertAlmostEqual(an.width_at(two, center_mm=(0, 0.8)), 0.8, 3)
        with self.assertRaisesRegex(ValueError, "outside"):
            an.width_at(two, center_mm=(0, 9))
        with self.assertRaisesRegex(ValueError, "axis"):
            an.width_at(two, axis="z")

    def test_brightest_line_is_kept_when_it_is_unique(self):
        """A weaker, wider spot moves the centroid, but the width stays that of the brightest spot."""
        g = bp.Grid(300, 0.01)
        spot = lambda x, y, w: np.exp(-((g.x[None, :] - x) ** 2 + (g.y[:, None] - y) ** 2) / w ** 2)
        f = bp.Field(spot(0.2, -0.7, 0.2) + 0.9 * spot(-0.3, 0.6, 0.3), g, 633)
        for axis in "xy":
            self.assertAlmostEqual(an.width_at(f, axis=axis), 0.4, 3)

    def test_flat_top_away_from_the_axis(self):
        f = bp.circular_aperture(bp.plane_wave(bp.Grid(512, 0.01), 633), 0.5, center_mm=(0.3, -1.4))
        for axis in "xy":
            self.assertAlmostEqual(an.width_at(f, axis=axis), 1.0, delta=1.01 * f.grid.dx_mm)

    def test_encircled_energy(self):
        r = np.array([0.1, 0.4, 1.0])
        np.testing.assert_allclose(an.encircled_energy(F, r), 1 - np.exp(-2 * r ** 2 / 0.16), atol=2e-4)
        np.testing.assert_allclose(an.encircled_energy(F, r, total_w=4), (1 - np.exp(-2 * r ** 2 / 0.16)) / 2, atol=2e-4)
        for bad in (0, -1, 2.0):
            with self.assertRaises(ValueError):
                an.encircled_energy(F, bad)

    def test_rotated_ellipse_has_a_cross_moment(self):
        g = bp.Grid(200, 0.02)
        x, y = g.x[None, :], g.y[:, None]
        f = bp.Field(np.exp(-((x + y) / 0.6) ** 2 - ((x - y) / 1.2) ** 2), g, 633)
        m = an.second_moments(f)
        self.assertLess(m["xy_mm2"], 0)
        self.assertAlmostEqual(m["xx_mm2"], m["yy_mm2"], 12)

    def test_moment_of_a_diffraction_pattern_depends_on_the_window(self):
        p = bp.circular_aperture(bp.plane_wave(bp.Grid(256, 0.01), 633), 1.0)
        a, b = (an.second_moments(bp.focal_plane(p, 100, bp.Grid(n, 0.004))) for n in (100, 400))
        self.assertGreater(b["radius_x_mm"], 1.4 * a["radius_x_mm"])
        self.assertGreater(b["outer_share"], 0.05)
        self.assertLess(an.second_moments(F)["outer_share"], 1e-6)

    def test_detector_keeps_power(self):
        d = an.detector(F, "33 um", (60, 60))
        self.assertAlmostEqual(d["power_w"].sum(), 2, 4)
        d = an.detector(F, 0.05, (3, 5), center_mm=(0.1, 0))
        self.assertEqual(d["power_w"].shape, (5, 3))
        want = 2 * (math.erf(math.sqrt(2) * 0.175 / 0.4) - math.erf(math.sqrt(2) * 0.025 / 0.4)) / 2 * math.erf(math.sqrt(2) * 0.125 / 0.4)
        self.assertAlmostEqual(d["power_w"].sum(), want, 3)

    def test_converge(self):
        make = lambda n: bp.focal_plane(bp.circular_aperture(bp.plane_wave(bp.Grid(n, 2.56 / n), 633), 1.0), 100, bp.Grid(51, 0.002))
        r = an.converge(make, 64, an.axis_value, 1e-3)
        self.assertTrue(r["converged"])
        self.assertFalse(an.converge(make, 32, an.axis_value, 1e-15, 2)["converged"])

    def test_empty_field(self):
        z = bp.Field(np.zeros((16, 16)), bp.Grid(16, 0.1), 633)
        with self.assertRaisesRegex(ValueError, "no power"):
            an.centroid(z)


class References(unittest.TestCase):
    """The reference functions themselves against tabulated values."""

    def test_bessel(self):
        self.assertAlmostEqual(ref.first_zero_j1(), 3.8317059702, 9)
        self.assertAlmostEqual(ref.bessel(0, 2.4048255577)[0], 0, 9)
        self.assertAlmostEqual(ref.airy_energy(3.8317059702)[0], 0.83778, 5)

    def test_radial_integral_against_closed_forms(self):
        r = np.array([0.0, 0.05, 0.1])
        u = ref.radial_fresnel(r, 100, 633e-6, 1.0, lambda p: np.exp(-p ** 2 / 0.04) * math.sqrt(2 / math.pi) / 0.2)
        np.testing.assert_allclose(u, ref.gaussian_field(r, 0, 0.2, 633e-6, 100), atol=1e-9)

    def test_references_do_not_use_the_package(self):
        import inspect
        self.assertNotIn("import beampropagationlab", inspect.getsource(ref))
        self.assertNotIn("import opticalagent", inspect.getsource(ref))


if __name__ == "__main__":
    unittest.main()
