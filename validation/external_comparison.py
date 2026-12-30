"""Optional comparison with any external program, by files only.  No program is started and nothing is measured here.

  python -m validation.external_comparison write  readings.csv    three defined cases with this package's values, one empty column
  python -m validation.external_comparison check  readings.csv    differences for the rows that were filled in

Set up each case in the external program from its description, type the value into ``external_value`` and the program and version into
``external_source``.  Empty rows stay "not done".  A difference is a difference between two models, not a proof for either of them.
"""
import argparse
import csv
import math
import sys
from pathlib import Path

import beampropagationlab as bp
from beampropagationlab import analysis as an

FIELDS = ["case", "description", "quantity", "unit", "beampropagationlab_value", "external_value", "external_source"]


def cases():
    lam = 633.0
    f = bp.System([bp.Space(80), bp.ThinLens(120)]).propagate(bp.GaussianBeam(0.5, lam)).output.x
    text = "Gaussian beam 633 nm, 1/e2 waist radius 0.5 mm, 80 mm in front of an ideal lens f = 120 mm, no aperture"
    yield "E1", text, "waist radius behind the lens", "mm", f.w0_mm
    yield "E1", text, "distance lens to waist", "mm", f.waist_z_mm
    q = bp.focal_plane(bp.circular_aperture(bp.gaussian(bp.Grid(640, 0.00625), bp.GaussianBeam(1.0, lam)), 0.8), 150, bp.Grid(301, 0.0008))
    text = "Gaussian beam 633 nm, 1 W, flat phase, 1/e2 radius 1 mm at a circular aperture of radius 0.8 mm directly at an ideal lens f = 150 mm"
    yield "E2", text, "axis intensity in the focal plane", "W/mm2", an.axis_value(q)
    yield "E2", text, "1/e2 radius of the intensity in the focal plane", "mm", an.width_at(q) / 2
    p = bp.circular_aperture(bp.plane_wave(bp.Grid(512, 0.01), lam), 2.0)
    q = bp.focal_plane(p, 200, bp.Grid(401, 0.0005))
    text = "uniform plane wave 633 nm, circular aperture of radius 2 mm at an ideal lens f = 200 mm"
    yield "E3", text, "FWHM in the focal plane", "mm", an.width_at(q, 0.5)
    yield "E3", text, "share of power within radius 0.03 mm", "", float(an.encircled_energy(q, 0.03, total_w=math.pi * 4)[0])


def write(path: Path) -> None:
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(FIELDS)
        for c in cases():
            w.writerow([*c[:4], f"{c[4]:.8g}", "", ""])


def check(path: Path) -> list[dict]:
    out = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if not r["external_value"].strip():
                out.append({**r, "relative_difference": None, "state": "not done"})
                continue
            v = float(r["external_value"])
            if not math.isfinite(v) or not r["external_source"].strip():
                raise ValueError(f"{r['case']} {r['quantity']}: a finite value and its source are needed")
            out.append({**r, "relative_difference": v / float(r["beampropagationlab_value"]) - 1, "state": "entered by hand"})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m validation.external_comparison")
    ap.add_argument("action", choices=("write", "check"))
    ap.add_argument("file", type=Path)
    a = ap.parse_args(argv)
    if a.action == "write":
        write(a.file)
        return 0
    for r in check(a.file):
        print(r["case"], r["quantity"], r["state"], "" if r["relative_difference"] is None else f"{r['relative_difference']:+.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
