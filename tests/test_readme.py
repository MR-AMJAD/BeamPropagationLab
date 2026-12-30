"""Runs the Python examples of the README and the tutorial and compares their output with the text shown below each of them."""
import contextlib
import io
import re
import unittest
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"


@unittest.skipUnless(README.is_file(), "README.md not present next to the tests")
class Readme(unittest.TestCase):
    def test_examples_print_what_is_shown(self):
        pairs = re.findall(r"```python\n(.*?)```\n+```text\n(.*?)```", README.read_text(encoding="utf-8"), re.S)
        self.assertTrue(pairs)
        for code, shown in pairs:
            out = io.StringIO()
            with contextlib.redirect_stdout(out), warnings.catch_warnings():
                exec(compile(code, "README.md", "exec"), {"__name__": "readme"})
            self.assertEqual(out.getvalue(), shown)

    def test_tutorials(self):
        """One namespace for all blocks of a document, because each block continues the one before it."""
        for name, count in (("TUTORIAL.md", 5), ("TUTORIAL_2.md", 6)):
            pairs, space = re.findall(r"```python\n(.*?)```\n+```text\n(.*?)```", (ROOT / "docs" / name).read_text(encoding="utf-8"), re.S), {"__name__": "tutorial"}
            self.assertEqual(len(pairs), count)
            for code, shown in pairs:
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    exec(compile(code, name, "exec"), space)
                self.assertEqual(out.getvalue(), shown)

    def test_local_links_and_images_exist(self):
        links = re.findall(r"\]\(([^)]+)\)", README.read_text(encoding="utf-8"))
        local = [t for t in links if not t.startswith("https://")]
        self.assertTrue(local)
        self.assertEqual([t for t in local if not (ROOT / t).is_file()], [])


if __name__ == "__main__":
    unittest.main()
