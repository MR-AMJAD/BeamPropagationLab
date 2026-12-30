import cmath
import math
import unittest

from opticalagent_core.units import Quantity, UnitError

from beampropagationlab import AstigmaticBeam, GaussianBeam, convert_width
from beampropagationlab.beam import WIDTHS


class Units(unittest.TestCase):
    def test_text_numbers_and_quantities_agree(self):
        a = GaussianBeam(0.05, 633.0, 20.0)
        self.assertEqual(a, GaussianBeam("50 um", "0.633 um", "2 cm"))
        self.assertAlmostEqual(GaussianBeam(Quantity(50, "um"), 633).w0_mm, 0.05, 15)

    def test_refused_inputs(self):
        for bad in ((0, 633), (-1, 633), (math.nan, 633), (math.inf, 633), (1, 0), (1, -5), ("1 rad", 633), ("1", 633), (True, 633), (None, 633), (1j, 633), ([1], 633)):
            with self.subTest(bad=bad), self.assertRaises((ValueError, UnitError)):
                GaussianBeam(*bad)
        for kw in ({"m2": 0.9}, {"m2": math.inf}, {"n": 0.5}, {"n": math.nan}, {"waist_z_mm": math.inf}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                GaussianBeam(1, 633, **kw)

    def test_waist_below_the_paraxial_range_is_refused(self):
        with self.assertRaises(ValueError):
            GaussianBeam("0.15 um", 633)
        self.assertTrue(GaussianBeam("0.8 um", 633).notes())


class Formulas(unittest.TestCase):
    b = GaussianBeam(0.5, 633)

    def test_known_values(self):
        zr = math.pi * 0.25 / 633e-6
        self.assertAlmostEqual(self.b.rayleigh_mm, zr, 9)
        self.assertAlmostEqual(self.b.radius_mm(zr), 0.5 * math.sqrt(2), 12)
        self.assertAlmostEqual(self.b.curvature_radius_mm(zr), 2 * zr, 6)
        self.assertAlmostEqual(self.b.gouy_rad(zr), math.pi / 4, 12)
        self.assertEqual(self.b.curvature_radius_mm(0), math.inf)
        self.assertAlmostEqual(self.b.peak_intensity(1), 2 / (math.pi * 0.25), 12)

    def test_radius_diameter_half_and_full_angle(self):
        self.assertEqual(self.b.diameter_mm(10), 2 * self.b.radius_mm(10))
        self.assertEqual(self.b.full_divergence_rad, 2 * self.b.divergence_rad)
        far = 1e7
        self.assertAlmostEqual(self.b.radius_mm(far) / far / self.b.divergence_rad, 1, 6)

    def test_vacuum_wavelength_in_a_medium(self):
        g = GaussianBeam(0.5, 633, n=1.5)
        self.assertAlmostEqual(g.rayleigh_mm / self.b.rayleigh_mm, 1.5, 12)
        self.assertAlmostEqual(g.divergence_rad * 1.5, self.b.divergence_rad, 15)
        self.assertAlmostEqual(g.reduced_q().imag, self.b.rayleigh_mm, 9)

    def test_m2(self):
        g = GaussianBeam(0.5, 633, m2=2.5)
        self.assertAlmostEqual(g.divergence_rad, 2.5 * self.b.divergence_rad, 15)
        self.assertAlmostEqual(g.rayleigh_mm * 2.5, self.b.rayleigh_mm, 9)
        for f in (g.gouy_rad, lambda: g.peak_intensity(1)):
            with self.assertRaisesRegex(ValueError, "M\\^2"):
                f()
        self.assertIsNone(g.as_dict()["gouy_phase_rad"])

    def test_constructors_return_the_same_beam(self):
        a = GaussianBeam(0.3, 633, 150, 1.3, 1.2)
        for b in (GaussianBeam.from_q(a.q(), 633, 1.3, 1.2), GaussianBeam.from_radius(a.radius_mm(), a.curvature_radius_mm(), 633, 1.3, 1.2),
                  GaussianBeam.from_divergence(a.divergence_rad, 633, 150, 1.3, 1.2)):
            self.assertAlmostEqual(b.w0_mm, 0.3, 12)
            self.assertAlmostEqual(b.waist_z_mm, 150, 8)
        self.assertEqual(GaussianBeam.from_radius(0.3, math.inf, 633).waist_z_mm, 0)
        for q in (1 + 0j, 1 - 1j, complex(math.nan, 1)):
            with self.assertRaises(ValueError):
                GaussianBeam.from_q(q, 633)

    def test_q_definition_and_moved(self):
        a = GaussianBeam(0.3, 633, 150)
        i = 1 / a.q(40)
        self.assertAlmostEqual(i.real, 1 / a.curvature_radius_mm(40), 12)
        self.assertAlmostEqual(-i.imag, 633e-6 / (math.pi * a.radius_mm(40) ** 2), 12)
        self.assertLess(i.real, 0)                              # converging in front of the waist
        self.assertAlmostEqual(cmath.phase(a.q(150)), math.pi / 2)
        self.assertAlmostEqual(a.moved(40).radius_mm(), a.radius_mm(40), 14)

    def test_astigmatic(self):
        a = AstigmaticBeam(GaussianBeam(0.3, 633), GaussianBeam(0.2, 633, 50))
        self.assertEqual(a.waist_separation_mm, 50)
        self.assertLess(a.ellipticity(), 1)
        with self.assertRaises(ValueError):
            AstigmaticBeam(GaussianBeam(0.3, 633), GaussianBeam(0.2, 800))


class Widths(unittest.TestCase):
    def test_definitions_against_the_profile(self):
        half = lambda level, field: math.sqrt(-math.log(level) / (1 if field else 2))      # field exp(-r^2), intensity exp(-2 r^2)
        for name, value in (("intensity 1/e2 radius", half(math.exp(-2), 0)), ("intensity 1/e radius", half(math.exp(-1), 0)), ("intensity HWHM", half(0.5, 0)),
                            ("field 1/e radius", half(math.exp(-1), 1)), ("field 1/e2 radius", half(math.exp(-2), 1)), ("field FWHM", 2 * half(0.5, 1))):
            self.assertAlmostEqual(WIDTHS[name], value, 12, name)

    def test_convert(self):
        self.assertAlmostEqual(convert_width(1.0, "intensity 1/e2 diameter", "intensity FWHM"), 0.588705, 6)
        self.assertEqual(convert_width(2.0, "field 1/e radius", "intensity 1/e2 radius"), 2.0)
        for bad in (("x", "field FWHM", 1), ("field FWHM", "x", 1), ("field FWHM", "field FWHM", -1)):
            with self.assertRaises(ValueError):
                convert_width(bad[2], bad[0], bad[1])


if __name__ == "__main__":
    unittest.main()
