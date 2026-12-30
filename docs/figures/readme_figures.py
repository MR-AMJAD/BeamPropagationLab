"""Figures of the README, calculated by this package.  Run from the repository folder:  python docs/figures/readme_figures.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from style import BAD, GOOD, INK, MUTED, SERIES, figure, glow, save  # noqa: E402

from beampropagationlab import demos  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "images"
ACCENT = "#338ced"


def hero(d5, d8, d1):
    f = figure(4.3, "Three questions about one laser beam", "Invented values, 633 nm.  Left: first-order optics.  Middle and right: sampled field, first-order optics dashed.", ACCENT)
    e = d1["tables"]["envelope"]
    a = f.add_axes((0.065, 0.15, 0.25, 0.58), title="Does the 4x expander work?", xlabel="z (mm)", ylabel="1/e² intensity radius (mm)")
    z, w = np.array(e["z_mm"]), np.array(e["radius_mm"])
    a.fill_between(z, -w, w, color=ACCENT, alpha=0.35, linewidth=0)
    a.plot(z, w, color=ACCENT)
    a.plot(z, -w, color=ACCENT)
    for x in (60, 360):
        a.axvline(x, color=MUTED, linewidth=1, linestyle=":")
    t = d5["tables"]["axis"]
    b = f.add_axes((0.395, 0.15, 0.25, 0.58), title="Where is the focus of a clipped beam?", xlabel="distance from the lens (mm)", ylabel="axis intensity (W/mm² per W)")
    b.plot(t["z_mm"], t["axis_intensity_sampled_W_mm2"], color=SERIES[1])
    b.plot(t["z_mm"], t["axis_intensity_first_order_W_mm2"], color=INK, linestyle="--", linewidth=1.3)
    b.axvline(400, color=MUTED, linewidth=1, linestyle=":")
    b.text(396, 1.5, "focal plane", color=MUTED, fontsize=8, ha="right")
    b.set_ylim(0, 26)
    r = d8["tables"]["refinement"]
    c = f.add_axes((0.735, 0.15, 0.25, 0.58), title="Is the grid good enough?", xlabel="samples across the window", ylabel="calculated radius (mm)")
    ok = [s != "unreliable" for s in r["numerical_status"]]
    pos = np.arange(len(ok))
    c.bar(pos, r["radius_mm"], color=[GOOD if k else BAD for k in ok], width=0.6)
    c.axhline(d8["results"]["radius_first_order_mm"], color=INK, linestyle="--", linewidth=1.3)
    c.set_xticks(pos, [str(n) for n in r["samples"]])
    c.text(0.98, 0.95, "red: the checks say\n\"unreliable\"", color=MUTED, fontsize=8.5, ha="right", va="top", transform=c.transAxes)
    save(f, OUT / "hero.png")


def aberrations():
    from beampropagationlab import Grid, aberration, analysis, circular_aperture, defocus, focal_plane, plane_wave
    p = circular_aperture(plane_wave(Grid(256, 0.01), 633), 1.0)
    cases = {"ideal": p, "defocus, 0.5 wave at the edge": defocus(p, 1.0, 0.5), "astigmatism, 0.1 wave RMS": aberration(p, 1.0, {6: 0.1}), "coma, 0.1 wave RMS": aberration(p, 1.0, {8: 0.1})}
    f = figure(3.5, "Focus of an f/50 lens with wavefront errors", "Square root of the intensity, all divided by the ideal axis value.  Each map is 0.22 mm wide.", ACCENT)
    I0 = None
    for i, (name, field) in enumerate(cases.items()):
        q = focal_plane(field, 100, Grid(221, 0.001))
        I0 = I0 or analysis.axis_value(q)
        a = f.add_axes((0.035 + 0.243 * i, 0.03, 0.22, 0.66))
        a.imshow(np.sqrt(q.intensity / I0), cmap=glow(ACCENT), vmin=0, vmax=1, origin="lower", interpolation="bilinear")
        a.set_title(name, fontsize=9.5)
        a.text(0.04, 0.05, f"axis value {analysis.axis_value(q) / I0:.2f}", color=INK, fontsize=9, transform=a.transAxes)
        a.set(xticks=[], yticks=[])
    save(f, OUT / "aberrations.png")


if __name__ == "__main__":
    hero(demos.physical_against_first_order(), demos.bad_grid(), demos.beam_expander())
    aberrations()
