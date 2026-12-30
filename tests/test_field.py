import math
import unittest
import warnings

import numpy as np

import beampropagationlab as bp
from beampropagationlab import analysis as an
from beampropagationlab.checks import SamplingWarning, grade
from beampropagationlab.field import disk, element

G = bp.Grid(200, 0.02)


class GridAndSources(unittest.TestCase):
    def test_grid(self):
        g = bp.Grid(9, 0.5, 8, 0.25)
        self.assertEqual(g.shape, (8, 9))
        self.assertEqual(g.x[4], 0)
        self.assertEqual(g.y[4], 0)
        self.assertEqual(g.width_mm, (4.5, 2.0))
        self.assertEqual(bp.Grid.square(100, "2 mm").dx_mm, 0.02)
        for bad in ((7, 1), (10.5, 1), (True, 1), (10, 0), (10, math.nan)):
            with self.assertRaises(ValueError):
                bp.Grid(*bad)

    def test_gaussian_power_center_and_moments(self):
        f = bp.gaussian(G, bp.GaussianBeam(0.4, 633), power_w=0.3, center_mm=(0.2, -0.1))
        self.assertAlmostEqual(f.power_w, 0.3, 9)
        for got, want in zip(an.centroid(f), (0.2, -0.1)):
            self.assertAlmostEqual(got, want, 9)
        self.assertAlmostEqual(an.second_moments(f)["radius_x_mm"], 0.4, 6)
        self.assertEqual(f.status, "ok")

    def test_m2_beam_has_no_field(self):
        with self.assertRaisesRegex(ValueError, "coherent"):
            bp.gaussian(G, bp.GaussianBeam(0.4, 633, m2=1.1))

    def test_bad_fields(self):
        with self.assertRaises(ValueError):
            bp.Field(np.ones((3, 3)), G, 633)
        u = np.ones(G.shape)
        u[0, 0] = np.nan
        with self.assertRaises(ValueError):
            bp.Field(u, G, 633)

    def test_source_checks(self):
        with self.assertWarns(SamplingWarning):
            self.assertEqual(bp.gaussian(G, bp.GaussianBeam(0.03, 633)).status, "unreliable")
        with self.assertRaises(bp.SamplingError):
            bp.gaussian(G, bp.GaussianBeam(2.0, 633), strict=True)                  # window too small
        with self.assertRaises(bp.SamplingError):
            bp.gaussian(bp.Grid(200, 0.05), bp.GaussianBeam(0.02, 633), z_mm=200, strict=True)      # curvature not sampled


class Apertures(unittest.TestCase):
    def test_disk_area_and_coverage(self):
        for r in (0.311, 0.5, 1.234):
            c = disk(G, r)
            self.assertAlmostEqual(c.sum() * G.area / (math.pi * r * r), 1, 3)
            self.assertTrue(0 <= c.min() and c.max() <= 1)

    def test_power_steps(self):
        f = bp.circular_aperture(bp.gaussian(G, bp.GaussianBeam(0.5, 633)), 0.5)
        s = f.steps[-1]
        self.assertEqual(s.after_w, f.power_w)
        self.assertAlmostEqual(s.covered_area_w, 1 - math.exp(-2), 3)
        self.assertLess(s.after_w, s.covered_area_w)
        h = bp.circular_aperture(bp.gaussian(G, bp.GaussianBeam(0.5, 633)), 0.5, hard=True)
        self.assertEqual(set(np.unique(np.abs(h.u) > 0)), {True, False})
        self.assertAlmostEqual(h.steps[-1].covered_area_w, h.power_w, 14)

    def test_rectangle_uses_full_widths(self):
        f = bp.rectangular_aperture(bp.plane_wave(G, 633), 1.0, 0.61)
        self.assertAlmostEqual(f.steps[-1].covered_area_w, 0.61, 12)

    def test_small_aperture_is_flagged(self):
        with self.assertWarns(SamplingWarning):
            self.assertEqual(bp.circular_aperture(bp.plane_wave(G, 633), 0.03).status, "unreliable")


class Masks(unittest.TestCase):
    f = bp.gaussian(G, bp.GaussianBeam(0.5, 633))

    def test_amplitude_mask_acts_on_the_field(self):
        self.assertAlmostEqual(bp.amplitude_mask(self.f, 0.5).power_w, 0.25 * self.f.power_w, 12)
        half = bp.amplitude_mask(self.f, lambda x, y: (x > 0) * 1.0)
        self.assertLess(abs(half.power_w - 0.5), 0.05)
        for bad in (1.5, -0.1, 1j, np.nan, np.ones((3, 3))):
            with self.assertRaises(ValueError):
                bp.amplitude_mask(self.f, bad)

    def test_phase_keeps_power_and_flags_steep_masks(self):
        g = bp.phase_mask(self.f, lambda x, y: 3 * x)
        self.assertAlmostEqual(g.power_w, self.f.power_w, 13)
        with self.assertWarns(SamplingWarning):
            self.assertEqual(bp.phase_mask(self.f, lambda x, y: 170 * x).status, "unreliable")
        w = bp.phase_mask(self.f, lambda x, y: np.mod(30 * x, 2 * np.pi), wrapped=True)
        self.assertEqual(w.status, "caution")

    def test_zernike_is_rms_and_needs_a_pupil(self):
        p = bp.circular_aperture(bp.plane_wave(G, 633), 1.0)
        a = bp.aberration(p, 1.0, {6: 0.05})
        c, W = np.abs(p.u), np.angle(a.u * np.conj(p.u)) / (2 * math.pi)
        self.assertAlmostEqual(math.sqrt((c * W ** 2).sum() / c.sum()), 0.05, 4)
        with self.assertRaisesRegex(ValueError, "outside the pupil"):
            bp.aberration(self.f, 0.5, {4: 0.1})
        for bad in ({0: 1}, {4.5: 1}, {4: math.nan}):
            with self.assertRaises(ValueError):
                bp.aberration(p, 1.0, bad)

    def test_defocus_equals_a_lens(self):
        waves = -1 / (2 * 633e-6 * 1000)                       # edge value of a lens f = 1000 mm at 1 mm
        a, b = bp.defocus(self.f, 1.0, waves), element(self.f, bp.ThinLens(1000))
        self.assertLess(np.abs(a.u - b.u).max(), 1e-10)

    def test_elements_without_counterpart(self):
        with self.assertRaises(TypeError):
            element(self.f, bp.TiltedInterface(1.5, 0.1))

    def test_nan_is_never_ok(self):
        self.assertEqual(grade("X", math.nan, 1, 2, "").level, "unreliable")


if __name__ == "__main__":
    warnings.simplefilter("error")
    unittest.main()
