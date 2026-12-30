import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from validation import external_comparison as ext
from validation.cases import CASES
from validation.run import benchmark

HERE = Path(__file__).resolve().parents[1] / "validation"
KNOWN = {("V06", "transmitted power", "a = 0.5 w")}


class Recorded(unittest.TestCase):
    d = json.loads((HERE / "results.json").read_text(encoding="utf-8"))

    def test_limits_are_those_of_the_run(self):
        self.assertEqual(hashlib.sha256((HERE / "limits.json").read_bytes().replace(b"\r\n", b"\n")).hexdigest(), self.d["limits_sha256"])

    def test_every_case_is_recorded_and_failures_are_kept(self):
        self.assertEqual({r["id"] for r in self.d["rows"]}, set(CASES))
        self.assertEqual({(r["id"], r["quantity"], r["case"]) for r in self.d["rows"] if r["passed"] is False}, KNOWN)
        self.assertEqual(self.d["failed"], len(KNOWN))


class Repeated(unittest.TestCase):
    """The complete benchmark again; the outcomes must be those of the recorded run."""

    def test_same_outcomes(self):
        new = benchmark()["rows"]
        key = lambda r: (r["id"], r["quantity"], r["case"], r["passed"], r.get("status"))
        self.assertEqual([key(r) for r in new], [key(r) for r in Recorded.d["rows"]])


class External(unittest.TestCase):
    def test_empty_rows_stay_open_and_values_need_a_source(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "r.csv"
            ext.write(p)
            self.assertEqual({r["state"] for r in ext.check(p)}, {"not done"})
            with self.assertRaises(FileExistsError):
                ext.write(p)
            rows = list(csv.DictReader(p.read_text(encoding="utf-8").splitlines()))
            rows[0]["external_value"] = rows[0]["beampropagationlab_value"]
            for source, ok in (("", False), ("test", True)):
                rows[0]["external_source"] = source
                with p.open("w", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, ext.FIELDS)
                    w.writeheader()
                    w.writerows(rows)
                if ok:
                    self.assertAlmostEqual(ext.check(p)[0]["relative_difference"], 0, 7)
                else:
                    with self.assertRaises(ValueError):
                        ext.check(p)


if __name__ == "__main__":
    unittest.main()
