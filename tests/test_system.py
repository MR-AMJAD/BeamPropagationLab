import math
import unittest

from beampropagationlab import (AstigmaticBeam, CircularAperture, CurvedMirror, CylindricalLens, GaussianBeam, Interface, RectangularAperture, Space, System,
                                Telescope, ThinLens, TiltedInterface)
from validation import references as ref

B = GaussianBeam(0.4, 633)
det = lambda m: m[0][0] * m[1][1] - m[0][1] * m[1][0]


class Elements(unittest.TestCase):
    def test_flat_interface_keeps_the_waist_radius(self):
        out = System([Space(100), Interface(1.5)]).propagate(B).output.x
        self.assertAlmostEqual(out.w0_mm, 0.4, 12)
        self.assertAlmostEqual(out.waist_z_mm, -150, 9)         # the waist seems 1.5 times further away
        self.assertEqual(out.n, 1.5)
        self.assertAlmostEqual(out.divergence_rad * 1.5, B.divergence_rad, 15)      # Snell

    def test_curved_interface_focuses(self):
        m = System([Interface(1.5, 50.0)]).matrix()
        self.assertAlmostEqual(m[1][0], -0.5 / 75, 15)
        self.assertAlmostEqual(det(m), 1 / 1.5, 14)
        self.assertAlmostEqual(det(System([Interface(1.5, 50.0)]).reduced_matrix()), 1, 14)

    def test_thick_lens_against_the_lensmaker_equation(self):
        n, r1, r2, t = 1.5, 40.0, -60.0, 5.0
        m = System([Interface(n, r1), Space(t), Interface(1.0, r2)]).matrix()
        power = (n - 1) * (1 / r1 - 1 / r2 + (n - 1) * t / (n * r1 * r2))
        self.assertAlmostEqual(-m[1][0], power, 14)

    def test_tilted_surfaces(self):
        flat, tilted = System([Interface(1.5)]), System([TiltedInterface(1.5, 0.0)])
        self.assertEqual(flat.matrix(), tilted.matrix())
        a = math.atan(1.45)
        for ax, d in zip("xy", ref.brewster_plate(3.0, 1.45)):
            inner = math.asin(math.sin(a) / 1.45)
            m = System([TiltedInterface(1.45, a), Space(3 / math.cos(inner)), TiltedInterface(1.0, inner)]).matrix(ax)
            self.assertAlmostEqual(m[0][1], d, 12)
        with self.assertRaisesRegex(ValueError, "total internal"):
            System([TiltedInterface(1.0, 0.8)], n_in=1.5).matrix()

    def test_mirror_and_cylinder_split_the_foci(self):
        c = math.cos(math.radians(20))
        out = System([CurvedMirror(200, "20 deg")]).propagate(GaussianBeam(2.0, 633)).output
        self.assertAlmostEqual(out.x.waist_z_mm, 100 * c, 0)
        self.assertAlmostEqual(out.y.waist_z_mm, 100 / c, 0)
        cyl = System([CylindricalLens(100, "y")]).propagate(B).output
        self.assertEqual(cyl.x.waist_z_mm, 0)
        self.assertGreater(cyl.y.waist_z_mm, 0)

    def test_aperture_estimates(self):
        for a, wx, wy in ((0.5, 1, 1), (0.9, 1, 0.6), (1.4, 0.7, 1.1)):
            self.assertAlmostEqual(1 - CircularAperture(a).blocked(wx, wy), ref.clipped_elliptic(a, wx, wy), 9)
        self.assertAlmostEqual(RectangularAperture(2, 100).blocked(1, 1), 1 - math.erf(math.sqrt(2)), 12)
        self.assertEqual(System([CircularAperture(0.1)]).propagate(B).output.x, B)

    def test_refused(self):
        for f in (lambda: Space(-1), lambda: ThinLens(0), lambda: ThinLens(math.inf), lambda: CylindricalLens(5, "z"), lambda: Interface(0.9), lambda: Interface(1.5, 0),
                  lambda: TiltedInterface(1.5, 2), lambda: CircularAperture(0), lambda: RectangularAperture(1, -1), lambda: Telescope(-100, 50), lambda: Telescope.design(0, 10),
                  lambda: Telescope.design(0.5, 10, "galilean"), lambda: Telescope.design(2, 10, "x"), lambda: CurvedMirror(100, "90 deg")):
            with self.assertRaises(ValueError):
                f()
        with self.assertRaises(TypeError):
            System(["lens"])
        with self.assertRaisesRegex(ValueError, "index"):
            System([Space(1)], n_in=1.5).propagate(B)


class Propagation(unittest.TestCase):
    def test_lens_against_self(self):
        for s, f, m2 in ((80, 120, 1), (300, 150, 1.7), (50, -100, 1)):
            w, d = ref.self_lens(0.4, 633e-6, s, f, m2)
            o = System([Space(s), ThinLens(f)]).propagate(GaussianBeam(0.4, 633, m2=m2)).output.x
            self.assertAlmostEqual(o.w0_mm / w, 1, 12)
            self.assertAlmostEqual(o.waist_z_mm, d, 8)
            self.assertAlmostEqual(o.m2, m2, 12)

    def test_parameter_product_is_invariant(self):
        s = System([Space(50), Interface(1.5, 80.0), Space(4), Interface(1.0, -60.0), Space(200), ThinLens(75)])
        o = s.propagate(GaussianBeam(0.4, 633, m2=1.4)).output.x
        self.assertAlmostEqual(o.beam_parameter_product_mm_mrad, GaussianBeam(0.4, 633, m2=1.4).beam_parameter_product_mm_mrad, 12)

    def test_gouy_phase_through_a_focus(self):
        t = System([Space(100)]).propagate(GaussianBeam(0.05, 633, 50))
        self.assertAlmostEqual(t.gouy_x_rad, 2 * math.atan(50 / GaussianBeam(0.05, 633).rayleigh_mm), 12)
        self.assertIsNone(System([Space(1)]).propagate(GaussianBeam(0.05, 633, m2=1.2)).gouy_x_rad)

    def test_planes_and_envelope(self):
        s = System([Space(10), ThinLens(50), Space(30), CircularAperture(0.2)])
        t = s.propagate(B)
        self.assertEqual([p.z_mm for p in t.planes], [0, 10, 10, 40, 40])
        self.assertGreater(t.planes[-1].blocked_estimate, 0)
        e = s.envelope(B)
        self.assertAlmostEqual(e[-1]["radius_x_mm"], t.output.x.radius_mm(), 14)
        self.assertEqual(s.length_mm, 40)

    def test_astigmatic_input_stays_independent(self):
        a = AstigmaticBeam(GaussianBeam(0.3, 633), GaussianBeam(0.2, 633, 50))
        s = System([Space(100), ThinLens(80)])
        o = s.propagate(a).output
        self.assertEqual(o.y, s.propagate(a.y).output.x)


class Telescopes(unittest.TestCase):
    def test_design(self):
        for kind, sign in (("keplerian", -1), ("galilean", 1)):
            t = Telescope.design(4, 300, kind)
            self.assertAlmostEqual(t.magnification, 4 * sign, 12)
            self.assertAlmostEqual(t.spacing_mm, 300, 9)
            self.assertTrue(t.is_afocal)
            m = t.system().matrix()
            self.assertAlmostEqual(m[1][0], 0, 15)
            self.assertAlmostEqual(m[0][0], 4 * sign, 12)

    def test_waist_in_the_focal_plane_is_magnified_exactly(self):
        o = Telescope(60, 240).system(60, 240).propagate(GaussianBeam(0.5, 633)).output.x
        self.assertAlmostEqual(o.w0_mm, 2.0, 12)
        self.assertAlmostEqual(o.waist_z_mm, 0, 6)


if __name__ == "__main__":
    unittest.main()
