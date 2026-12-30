"""The extended benchmark gives the recorded verdicts again."""
import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import beampropagationlab

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "validation"
KNOWN = set()          # rows that miss their limit and are kept


@unittest.skipUnless((HERE / "extended_results.json").is_file(), "validation folder not present next to the tests")
class Extended(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stored = json.loads((HERE / "extended_results.json").read_text(encoding="utf-8"))
        sys.path.insert(0, str(ROOT))

    @classmethod
    def tearDownClass(cls):
        sys.path.remove(str(ROOT))

    def test_record(self):
        self.assertEqual(self.stored["limits_sha256"], hashlib.sha256((HERE / "extended_limits.json").read_bytes().replace(b"\r\n", b"\n")).hexdigest())
        self.assertEqual(self.stored["package"], beampropagationlab.__version__)
        self.assertEqual({(r["id"], r["case"]) for r in self.stored["rows"] if not r["passed"]}, KNOWN)

    def test_repeat(self):
        from validation import extended
        with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()):
            extended.main([str(Path(t) / "r.json")])
            new = json.loads((Path(t) / "r.json").read_text(encoding="utf-8"))
        key = lambda r: (r["id"], r["quantity"], r["case"], r["passed"])
        self.assertEqual([key(r) for r in new["rows"]], [key(r) for r in self.stored["rows"] if r["id"] not in new.get("skipped", [])])


if __name__ == "__main__":
    unittest.main()
