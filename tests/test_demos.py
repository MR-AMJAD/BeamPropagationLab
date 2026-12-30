import csv
import importlib.util
import json
import re
import tempfile
import unittest
from pathlib import Path

from beampropagationlab import demos

HAS_PNG = importlib.util.find_spec("matplotlib") is not None


class Demonstrations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name)
        cls.index = demos.demo(cls.out)
        cls.d = {n: json.loads((cls.out / n / "result.json").read_text(encoding="utf-8")) for n in demos.DEMOS}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_files(self):
        for n in demos.DEMOS:
            f = self.out / n
            html = (f / "REPORT.html").read_text(encoding="utf-8")
            self.assertIn("<svg", html)
            self.assertNotRegex(html, r"(src|href)='https?:")
            self.assertTrue(list(f.glob("*.csv")))
            for t in f.glob("*.csv"):
                rows = list(csv.reader(t.read_text(encoding="utf-8").splitlines()))
                self.assertGreater(len(rows), 1)
                self.assertEqual(len({len(r) for r in rows}), 1)

    @unittest.skipUnless(HAS_PNG, "matplotlib is not installed")
    def test_png(self):
        for n in demos.DEMOS:
            files = list((self.out / n).glob("*.png"))
            self.assertTrue(files)
            for p in files:
                self.assertTrue(p.read_bytes().startswith(b"\x89PNG"))
                self.assertNotIn(b"tEXt", p.read_bytes())

    def test_numbers(self):
        r = {n[0]: d["results"] for n, d in self.d.items()}
        self.assertLess(r["1"]["field_difference_to_ideal_mode"], 1e-3)
        self.assertLess(r["2"]["largest_relative_radius_difference"], 1e-6)
        self.assertLess(r["3"]["largest_difference_of_transmitted_power"], 1e-4)
        self.assertLess(r["4"]["largest_sampled_position_difference_mm"], 1e-6)
        self.assertLess(r["5"]["brightest_plane_sampled_mm"], 300)
        self.assertAlmostEqual(r["7"]["FWHM_over_lambda_N"], 1.029, 3)
        self.assertAlmostEqual(r["7"]["energy_in_first_dark_ring"], 0.8378, 3)

    def test_the_bad_grid_is_labelled(self):
        d = self.d["8_inadequate_grid"]
        self.assertEqual(d["results"]["bad_grid"]["status"], "unreliable")
        self.assertEqual(d["results"]["corrected"]["status"], "ok")
        self.assertGreater(abs(d["results"]["radius_bad_grid_mm"] / d["results"]["radius_first_order_mm"] - 1), 0.5)
        html = (self.out / "8_inadequate_grid/REPORT.html").read_text(encoding="utf-8")
        self.assertEqual(len(re.findall("UNRELIABLE GRID", html)), 1)

    def test_no_other_demo_uses_an_unreliable_field(self):
        for n in demos.DEMOS:
            if not n.startswith("8"):
                self.assertNotIn('"unreliable"', json.dumps([self.d[n]["results"], {k: t for k, t in self.d[n]["tables"].items()}]).replace('"unreliable":', ""))


if __name__ == "__main__":
    unittest.main()
