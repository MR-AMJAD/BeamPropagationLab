import math
import unittest
import warnings

import numpy as np

import beampropagationlab as bp
from beampropagationlab import analysis as an
from beampropagationlab.checks import SamplingWarning
from beampropagationlab.propagate import matrix_transform
from validation import references as ref

LAM = 633e-6
B = bp.GaussianBeam(0.1, 633)
G = bp.Grid(256, 0.01)
F = bp.gaussian(G, B)


class FreeSpace(unittest.TestCase):
    def test_all_methods_against_the_closed_form(self):
        z = B.rayleigh_mm
        for f in (bp.angular_spectrum(F, z), bp.fresnel(F, z), bp.fresnel(F, z, bp.Grid(200, 0.008))):
            want = ref.gaussian_field(f.grid.x[None, :], f.grid.y[:, None], 0.1, LAM, z)
            self.assertLess(np.linalg.norm(f.u - want) / np.linalg.norm(want), 1e-4)
            self.assertEqual(f.status, "ok")
            self.assertEqual(f.z_mm, z)

    def test_source_away_from_the_waist(self):
        f = bp.gaussian(G, B, z_mm=40)
        want = ref.gaussian_field(G.x[None, :], G.y[:, None], 0.1, LAM, 40)
        self.assertLess(np.abs(f.u - want).max() / np.abs(want).max(), 1e-9)

    def test_two_steps_equal_one_step(self):
        a = bp.angular_spectrum(bp.angular_spectrum(F, 20), 20)
        self.assertLess(an.difference(a, bp.angular_spectrum(F, 40)), 1e-9)

    def test_medium_shortens_the_wavelength(self):
        n = bp.gaussian(G, bp.GaussianBeam(0.1, 633, n=1.5))
        a, b = bp.fresnel(n, 60), bp.fresnel(F, 40)
        self.assertLess(np.abs(a.u - b.u).max(), 1e-9)

    def test_tilted_wave_moves_sideways(self):
        a = 0.01
        t = bp.phase_mask(F, lambda x, y: 2 * math.pi / LAM * a * x)
        self.assertAlmostEqual(an.centroid(bp.angular_spectrum(t, 30))[0], 30 * math.tan(math.asin(a)), 5)
        self.assertAlmostEqual(an.centroid(bp.fresnel(t, 30))[0], 0.3, 8)

    def test_odd_and_rectangular_grids(self):
        g = bp.Grid(201, 0.012, 161, 0.015)
        f = bp.gaussian(g, B)
        for h in (bp.angular_spectrum(f, 40), bp.fresnel(f, 40, bp.Grid(99, 0.012, 121, 0.01))):
            self.assertLess(max(map(abs, an.centroid(h))), 1e-9)
            self.assertAlmostEqual(an.second_moments(h)["radius_y_mm"] / B.radius_mm(40), 1, 4)

    def test_backward(self):
        self.assertLess(an.difference(bp.angular_spectrum(bp.angular_spectrum(F, 50), -50), F), 1e-9)
        back = bp.fresnel(bp.fresnel(F, 50, bp.Grid(256, 0.01)), -50, G)
        self.assertLess(an.difference(back, F), 1e-6)

    def test_zero_distance(self):
        self.assertIs(type(bp.angular_spectrum(F, 0)), bp.Field)
        np.testing.assert_array_equal(bp.angular_spectrum(F, 0).u, F.u)
        with self.assertRaises(ValueError):
            bp.fresnel(F, 0, G)

    def test_fourier_convention(self):
        g = bp.Grid(64, 0.1)
        u = np.exp(2j * np.pi * 0.7 * g.x)[None, :] * np.exp(-g.r2())
        fx = np.linspace(-2, 2, 81)
        T = np.abs(matrix_transform(u, g, fx, np.array([0.0])))[0]
        self.assertAlmostEqual(fx[T.argmax()], 0.7, 6)
        self.assertAlmostEqual(T.max(), math.pi, 3)             # integral of exp(-r^2)


class Far(unittest.TestCase):
    p = bp.circular_aperture(bp.plane_wave(bp.Grid(256, 0.01), 633), 1.0)

    def test_focal_plane_equals_lens_and_fresnel(self):
        p = bp.circular_aperture(bp.gaussian(bp.Grid(512, 0.005), bp.GaussianBeam(0.8, 633)), 1.0)
        o = bp.Grid(101, 0.002)
        a = bp.focal_plane(p, 150, o)
        b = bp.fresnel(bp.run(p, bp.System([bp.ThinLens(150)]))[-1], 150, o)
        self.assertLess(an.difference(a, b), 1e-9)

    def test_fraunhofer_distance_check(self):
        o = bp.Grid(101, 0.5)
        self.assertNotEqual(bp.fraunhofer(self.p, 50000, o).status, "unreliable")
        with self.assertWarnsRegex(SamplingWarning, "FAR_FIELD"):
            bp.fraunhofer(self.p, 500, bp.Grid(101, 0.02))

    def test_default_grid_resolves_the_pattern(self):
        f = bp.fraunhofer(self.p, 50000)
        self.assertNotEqual(f.status, "unreliable")
        self.assertGreater(f.power_w / self.p.power_w, 0.95)


class Checks(unittest.TestCase):
    def codes(self, make, level="unreliable"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f = make()
        return {c.code for c in f.checks if c.level == level}

    def test_each_problem_is_named(self):
        small = bp.gaussian(bp.Grid(64, 0.02), bp.GaussianBeam(0.1, 633))
        steep = bp.gaussian(bp.Grid(128, 0.0002), bp.GaussianBeam(0.001, 633))
        noise = bp.Field(np.random.default_rng(1).standard_normal(G.shape), G, 633)
        fine = bp.Field(np.random.default_rng(1).standard_normal((64, 64)), bp.Grid(64, 0.0002), 633)
        self.assertIn("WRAPAROUND", self.codes(lambda: bp.angular_spectrum(small, 900)))
        self.assertIn("WINDOW", self.codes(lambda: bp.angular_spectrum(small, 900, pad=4)))
        self.assertIn("ALIASING", self.codes(lambda: bp.angular_spectrum(noise, 1)))
        self.assertIn("PARAXIAL", self.codes(lambda: bp.fresnel(steep, 3)))
        self.assertNotIn("PARAXIAL", {c.code for c in bp.angular_spectrum(steep, 0.02).checks})
        self.assertIn("EVANESCENT", self.codes(lambda: bp.angular_spectrum(fine, 0.001)))
        self.assertIn("REPLICA", self.codes(lambda: bp.fresnel(F, 100, bp.Grid(100, 0.1))))
        self.assertIn("OUTPUT_RESOLUTION", self.codes(lambda: bp.focal_plane(F, 5, bp.Grid(16, 0.05))))
        self.assertIn("RESOLUTION", self.codes(lambda: bp.focal_plane(F, 5, bp.Grid(16, 0.05))))

    def test_strict_mode_raises(self):
        small = bp.gaussian(bp.Grid(64, 0.02), bp.GaussianBeam(0.1, 633))
        with self.assertRaises(bp.SamplingError):
            bp.angular_spectrum(small, 900, strict=True)
        with self.assertRaises(bp.SamplingError):
            bp.run(small, bp.System([bp.Space(900)]), strict=True)

    def test_status_is_remembered(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f = bp.angular_spectrum(bp.gaussian(bp.Grid(64, 0.02), bp.GaussianBeam(0.1, 633)), 900)
        self.assertEqual(bp.angular_spectrum(f, 0).status, "unreliable")

    def test_band_limit_removes_the_wraparound(self):
        g = bp.gaussian(bp.Grid(80, 0.01), bp.GaussianBeam(0.05, 633))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cut, kept = (bp.angular_spectrum(g, 300, pad=1, band_limit=v) for v in (True, False))
        share = next(c.value for c in cut.checks if c.code == "WRAPAROUND")
        self.assertGreater(share, 0.1)
        self.assertAlmostEqual(cut.power_w, g.power_w * (1 - share), 9)
        self.assertAlmostEqual(kept.power_w, g.power_w, 9)

    def test_evanescent_component_decays(self):
        g = bp.Grid(64, LAM / 8)                                # 16 periods of half a wavelength fit exactly
        f = bp.Field(np.broadcast_to(np.exp(2j * math.pi * 2 / LAM * g.x), g.shape), g, 633)
        z = LAM / 5
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a, back = bp.angular_spectrum(f, z, pad=1), bp.angular_spectrum(f, -z, pad=1)
        self.assertAlmostEqual(a.power_w / f.power_w, math.exp(-2 * 2 * math.pi / LAM * math.sqrt(3) * z), 9)
        self.assertLess(back.power_w, 1e-20 * f.power_w)        # removed, never amplified

    def test_memory_limit(self):
        old = bp.set_memory_limit(10 ** 7)
        try:
            with self.assertRaises(bp.MemoryLimitError):
                bp.angular_spectrum(F, 10)
            with self.assertRaises(bp.MemoryLimitError):
                bp.plane_wave(bp.Grid(100000, 0.001), 633)      # refused before anything is allocated
        finally:
            bp.set_memory_limit(old)
        with self.assertRaises(ValueError):
            bp.set_memory_limit(0)

    def test_refused_arguments(self):
        for f in (lambda: bp.angular_spectrum(F, math.nan), lambda: bp.angular_spectrum(F, 1, pad=0), lambda: bp.angular_spectrum(F, 1, pad=1.5), lambda: bp.focal_plane(F, -5),
                  lambda: bp.run(F, bp.System([bp.ThinLens(5)]), {0: G}), lambda: bp.run(F, bp.System([bp.Space(5)]), method="x"), lambda: bp.run(F, bp.System([bp.Space(5)], 1.5))):
            with self.assertRaises(ValueError):
                f()

    def test_suggested_grid_passes_its_own_checks(self):
        for w, foc in ((0.5, 50), (0.3, 100)):
            g = bp.suggest_grid(w, 3 * w / foc, 633)
            f = bp.run(bp.gaussian(g, bp.GaussianBeam(w, 633)), bp.System([bp.ThinLens(foc), bp.Space(0.7 * foc)]))[-1]
            self.assertEqual(f.status, "ok")


class SystemRun(unittest.TestCase):
    def test_against_first_order(self):
        s = bp.System([bp.Space(50), bp.ThinLens(150), bp.Space(40), bp.CylindricalLens(200, "x"), bp.CurvedMirror(500, "30 deg"), bp.Space(30), bp.Interface(1.5, -90.0), bp.Space(20)])
        b = bp.GaussianBeam(0.3, 633)
        for method in ("angular_spectrum", "fresnel"):
            f = bp.run(bp.gaussian(bp.Grid(400, 0.008), b), s, method=method)
            o, m = s.propagate(b).output, an.second_moments(f[-1])
            self.assertEqual(len(f), 9)
            self.assertEqual(f[-1].n, 1.5)
            self.assertAlmostEqual(m["radius_x_mm"] / o.x.radius_mm(), 1, 4)
            self.assertAlmostEqual(m["radius_y_mm"] / o.y.radius_mm(), 1, 4)

    def test_phase_of_the_mode(self):
        s = bp.Telescope(60, 240).system(60, 240)
        f = bp.run(bp.gaussian(bp.Grid(1024, 5 / 1024), bp.GaussianBeam(0.5, 633)), s, {2: bp.Grid(1024, 0.0115)})[-1]
        t = s.propagate(bp.GaussianBeam(0.5, 633))
        turn = np.angle(f.u[512, 512]) + (t.gouy_x_rad + t.gouy_y_rad) / 2
        self.assertAlmostEqual(math.remainder(turn, 2 * math.pi), 0, 3)


if __name__ == "__main__":
    unittest.main()
