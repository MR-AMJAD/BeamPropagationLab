"""Package boundary, reference examples and command line of the installed package (run with the package installed)."""
import ast
import contextlib
import io
import json
import math
import tempfile
import unittest
from importlib.metadata import requires, version
from pathlib import Path

import beampropagationlab
from beampropagationlab import cli

PKG = Path(beampropagationlab.__file__).resolve().parent
RESULTS = Path(__file__).resolve().parents[1] / "examples"
ALLOWED = {"__future__", "cmath", "csv", "dataclasses", "io", "json", "math", "pathlib", "sys", "warnings", "numpy", "matplotlib",
           "opticalagent_core"}
FAMILY = {"opticalagent", "opticalagent_core", "threephotonsim", "beampropagationlab", "optomechanicaldesigner", "beampropagationlab", "imagingmetrologylab"}


class Boundary(unittest.TestCase):
    def test_imports(self):
        bad = []
        for f in PKG.rglob("*.py"):
            for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    roots = [a.name.split(".")[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    roots = [node.module.split(".")[0]]
                else:
                    continue
                bad += [f"{f.name}: {r}" for r in roots if r not in ALLOWED | {"beampropagationlab"}]
        self.assertEqual(bad, [])

    def test_version(self):
        self.assertEqual(version("beampropagationlab"), beampropagationlab.__version__)

    def test_declared_requirements(self):
        names = {r.split(";")[0].split(">")[0].split("<")[0].split("=")[0].strip().replace("-", "_")
                 for r in requires("beampropagationlab") or [] if "extra ==" not in r}
        self.assertEqual(names, {"numpy", "opticalagent_core"})
        self.assertLessEqual(names & FAMILY, ALLOWED)

    def test_matplotlib_is_imported_only_on_use(self):
        for f in PKG.rglob("*.py"):
            for node in ast.parse(f.read_text(encoding="utf-8")).body:
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    self.assertNotIn("matplotlib", ast.unparse(node), f.name)

    def test_no_process_or_evaluation(self):
        for f in PKG.rglob("*.py"):
            src = f.read_text(encoding="utf-8")
            for token in ("subprocess", "os.system", "eval(", "exec(", "Dispatch("):
                self.assertNotIn(token, src, f.name)


def close(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-12)
    return a == b


class CommandLine(unittest.TestCase):
    def call(self, *args):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli.main(list(args))
        return code, buf.getvalue()

    def test_examples_match_shipped_results_and_verify(self):
        if not RESULTS.is_dir():
            self.skipTest("examples not present next to the tests")
        with tempfile.TemporaryDirectory() as d:
            for folder in cli.regenerate_examples(Path(d)):
                new, old = (json.loads((root / folder.name / "outputs.json").read_text(encoding="utf-8"))
                            for root in (Path(d), RESULTS))
                self.assertTrue(close(new, old), folder.name)
            self.assertEqual(self.call("verify", str(folder))[0], 0)

    def test_engines_and_input_errors(self):
        code, text = self.call("engines")
        self.assertEqual(code, 0)
        for spec in cli.ENGINES:
            self.assertIn(spec.name, text)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(self.call("run", spec.name, "--set", "no_such_input=1")[0], 2)

    def test_refused_values_are_input_errors(self):
        for args in (("gaussian_beam", "waist_radius_mm=-1", "wavelength_nm=633"), ("gaussian_beam", "waist_radius_mm=1", "wavelength_nm=633", "m2=0.5"),
                     ("telescope", "waist_radius_mm=1", "wavelength_nm=633", "f1_mm=-50", "f2_mm=20"),
                     ("clipped_focus", "wavelength_nm=633", "beam_radius_mm=1", "aperture_radius_mm=0", "focal_length_mm=100"),
                     ("clipped_focus", "wavelength_nm=633", "beam_radius_mm=1", "aperture_radius_mm=1", "focal_length_mm=100", "samples=100000")):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(self.call("run", args[0], "--set", *args[1:])[0], 2, args)
            self.assertIn("input error", err.getvalue())

    def test_units_in_text(self):
        a = self.call("run", "gaussian_beam", "--set", "waist_radius_mm=50 um", "wavelength_nm=633")
        self.assertEqual(a, self.call("run", "gaussian_beam", "--set", "waist_radius_mm=0.05", "wavelength_nm=633"))
        self.assertEqual(a[0], 0)


if __name__ == "__main__":
    unittest.main()
