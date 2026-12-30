"""Eight demonstrations with invented values.  Every number and curve is calculated when the demonstration runs."""
from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np

from opticalagent_core.report import Svg, render

from . import __version__, analysis as an
from .beam import GaussianBeam
from .checks import SamplingWarning
from .field import Grid, aberration, circular_aperture, defocus, element, gaussian, plane_wave
from .figures import csv_text, curve, image, save_png, svg, text_table
from .propagate import angular_spectrum, focal_plane, fresnel, run, suggest_grid
from .system import Space, System, Telescope, ThinLens

NM = 633.0
LAM = NM * 1e-6


def beam_expander():
    beam, tel = GaussianBeam(0.5, NM), Telescope.design(4, 300)
    before, after = 60.0, 240.0
    s = tel.system(before, after)
    tr, env = s.propagate(beam), s.envelope(beam)
    planes = run(gaussian(Grid.square(1024, 5.0), beam), s, {2: Grid(1024, 0.0115)})
    out = planes[-1]
    mid = fresnel(planes[2], tel.f1_mm, Grid(200, 0.001))
    waist = System([Space(before), ThinLens(tel.f1_mm)]).propagate(beam).output.x
    o, x, I = tr.output.x, *an.cut(out)
    ideal = np.exp(-2 * (x / o.radius_mm()) ** 2)
    table = {"plane": ["first lens", "internal focus", "output"],
             "radius_first_order_mm": [tr.planes[1].beam.x.radius_mm(), waist.radius_mm(tel.f1_mm), o.radius_mm()],
             "radius_sampled_mm": [an.second_moments(f)["radius_x_mm"] for f in (planes[1], mid, out)], "numerical_status": [f.status for f in (planes[1], mid, out)]}
    pick = slice(0, None, 4)
    return {
        "title": "A 4x beam expander", "inputs": {"wavelength_nm": NM, "input_waist_radius_mm": 0.5, "f1_mm": tel.f1_mm, "f2_mm": tel.f2_mm,
                                                   "spacing_mm": tel.spacing_mm, "space_before_mm": before, "space_after_mm": after},
        "results": {"magnification_of_ray_height": tel.magnification, "output": o.as_dict(), "gouy_phase_total_rad": tr.gouy_x_rad,
                    "field_difference_to_ideal_mode": an.difference(out, gaussian(out.grid, o)), "sampled_output": out.summary()},
        "tables": {"planes": table, "envelope": {"z_mm": [r["z_mm"] for r in env], "radius_mm": [r["radius_x_mm"] for r in env]},
                   "output_cut": {"x_mm": x[pick], "sampled_relative": I[pick] / an.axis_value(out), "gaussian_relative": ideal[pick]}},
        "figures": {"envelope": curve("Beam through the expander, first order", "z (mm)", "1/e2 intensity radius (mm)",
                                      [{"name": "beam edge", "x": [r["z_mm"] for r in env], "y": [r["radius_x_mm"] for r in env]}],
                                      vlines=[(before, "lens 1"), (before + tel.spacing_mm, "lens 2")]),
                    "output": curve("Output profile 240 mm behind lens 2", "x (mm)", "intensity / axis value",
                                    [{"name": "sampled field", "x": x, "y": I / an.axis_value(out), "width": 3.2, "color": "#84b9f3"},
                                     {"name": "Gaussian of first-order radius", "x": x, "y": ideal, "dash": True, "color": "#191919"}], [out], xlim=(-5, 5))},
        "notes": ["The expander is afocal: spacing f1 + f2.  The input waist lies in the front focal plane of lens 1, so the output waist lies in the back focal plane of lens 2.",
                  "Between the lenses the field is carried to a wider grid with the direct Fresnel sum."]}


def focusing():
    beam, f = GaussianBeam(1.0, NM), 100.0
    s = System([ThinLens(f)]).propagate(beam).output.x
    behind = element(gaussian(Grid.square(1024, 8.0), beam), ThinLens(f))
    zr = s.rayleigh_mm
    z = s.waist_z_mm + zr * np.arange(-4, 4.5, 0.5)
    fields = [fresnel(behind, v, Grid(160, 10 * s.radius_mm(v) / 160)) for v in z]
    r = np.array([an.second_moments(v)["radius_x_mm"] for v in fields])
    first = np.array([s.radius_mm(v) for v in z])
    fine = np.linspace(z[0], z[-1], 200)
    foc = fields[8]
    return {
        "title": "Focusing a collimated Gaussian beam", "inputs": {"wavelength_nm": NM, "input_waist_radius_mm": 1.0, "focal_length_mm": f},
        "results": {"focus": s.as_dict(s.waist_z_mm), "waist_before_focal_plane_um": 1e3 * (f - s.waist_z_mm), "largest_relative_radius_difference": float(np.max(np.abs(r / first - 1))),
                    "axis_intensity_for_1_W_per_mm2": {"formula": s.peak_intensity(1.0, s.waist_z_mm), "sampled": an.axis_value(foc)}, "sampled_focus": foc.summary()},
        "tables": {"radius_near_focus": {"z_mm": z, "radius_first_order_um": 1e3 * first, "radius_sampled_um": 1e3 * r, "numerical_status": [v.status for v in fields]}},
        "figures": {"caustic": curve("Radius near the focus of a 100 mm lens", "distance from the waist (mm)", "1/e2 radius (um)",
                                     [{"name": "first order", "x": fine - s.waist_z_mm, "y": [1e3 * s.radius_mm(v) for v in fine]},
                                      {"name": "sampled field", "x": z - s.waist_z_mm, "y": 1e3 * r, "points": True}], fields, ylim=(0, 1.1e3 * float(first.max()))),
                    "focus": image(foc, "Intensity in the waist", 0.06)},
        "notes": ["Radius of the sampled field = two standard deviations, equal to the 1/e2 radius of a Gaussian profile."]}


def aperture_clipping():
    w, f = 1.0, 150.0
    src, out = gaussian(Grid(640, 0.0125), GaussianBeam(w, NM)), Grid(301, 0.0012)
    free = focal_plane(src, f, out)
    ratio, rows, curves, used = [0.5, 0.7, 1.0, 1.5, 2.0], [], [], []
    for k in ratio:
        p = circular_aperture(src, k * w)
        q = focal_plane(p, f, out)
        used.append(q)
        rows.append((1 - math.exp(-2 * k * k), p.steps[-1].covered_area_w, an.axis_value(q) / an.axis_value(free), 1e3 * an.width_at(q) / 2, q.status))
        if k in (0.5, 1.0, 2.0):
            x, I = an.cut(q)
            curves.append({"name": f"a = {k:g} w", "x": 1e3 * x, "y": I / an.axis_value(free)})
    c = list(zip(*rows))
    x, I = an.cut(free)
    curves.append({"name": "no aperture", "x": 1e3 * x, "y": I / an.axis_value(free), "dash": True, "color": "#191919"})
    return {
        "title": "Aperture clipping of a Gaussian beam", "inputs": {"wavelength_nm": NM, "beam_radius_mm": w, "focal_length_mm": f, "aperture_radius_over_beam_radius": ratio},
        "results": {"radius_without_aperture_um": 1e3 * an.width_at(free) / 2, "largest_difference_of_transmitted_power": max(abs(a - b) for a, b in zip(c[0], c[1]))},
        "tables": {"clipping": {"aperture_radius_over_w": ratio, "transmitted_formula": c[0], "transmitted_sampled": c[1], "focus_axis_intensity_relative": c[2],
                                "focus_1_e2_radius_um": c[3], "numerical_status": c[4]}},
        "figures": {"profiles": curve("Focus behind apertures of different size", "x (um)", "intensity / value without aperture", curves, used, xlim=(-120, 120)),
                    "rings": image(used[0], "a = 0.5 w: rings appear", 0.15, power=0.4)},
        "notes": ["Transmitted power formula: 1 - exp(-2 a^2 / w^2) for a centred round beam.", "Same incident power in all cases."]}


def lens_displacement():
    w0, f, d0 = 0.2, 100.0, 200.0
    beam, shift = GaussianBeam(w0, NM), np.linspace(-150, 150, 61)

    def behind(d):
        return System([Space(d), ThinLens(f)]).propagate(beam).output.x
    b = [behind(d0 + v) for v in shift]
    pos = np.array([v + x.waist_z_mm for v, x in zip(shift, b)])             # measured from the nominal lens position
    pts, sampled, used = [-150.0, -75.0, 0.0, 75.0, 150.0], [], []
    for v in pts:
        x = behind(d0 + v)
        r0 = beam.radius_mm(d0 + v)
        g = Grid(512, 10 * r0 / 512)
        u = element(gaussian(g, beam, z_mm=d0 + v), ThinLens(f))
        zs = x.waist_z_mm + x.rayleigh_mm * np.array([-0.5, 0, 0.5])
        fs = [fresnel(u, z, Grid(200, 10 * x.w0_mm / 200)) for z in zs]
        used += fs
        c = np.polyfit(zs, [an.second_moments(q)["radius_x_mm"] ** 2 for q in fs], 2)
        z0 = -c[1] / (2 * c[0])
        sampled.append((v + z0, math.sqrt(np.polyval(c, z0))))
    ray = [v + 1 / (1 / f - 1 / (d0 + v)) if d0 + v > 1.2 * f else math.nan for v in shift]
    return {
        "title": "Waist movement caused by lens displacement", "inputs": {"wavelength_nm": NM, "input_waist_radius_mm": w0, "input_rayleigh_range_mm": beam.rayleigh_mm, "focal_length_mm": f, "nominal_distance_mm": d0},
        "results": {"nominal_waist_position_mm": b[30].waist_z_mm, "nominal_waist_radius_mm": b[30].w0_mm,
                    "waist_shift_per_mm_of_lens_shift": float((pos[31] - pos[29]) / (shift[31] - shift[29])),
                    "largest_sampled_position_difference_mm": max(abs(p[0] - np.interp(v, shift, pos)) for v, p in zip(pts, sampled))},
        "tables": {"displacement": {"lens_shift_mm": shift, "waist_position_mm": pos, "waist_radius_um": [1e3 * x.w0_mm for x in b]},
                   "sampled": {"lens_shift_mm": pts, "waist_position_mm": [p[0] for p in sampled], "waist_radius_um": [1e3 * p[1] for p in sampled]}},
        "figures": {"position": curve("Waist position when the lens moves", "lens shift (mm)", "waist position (mm)",
                                      [{"name": "Gaussian beam", "x": shift, "y": pos}, {"name": "ray optics", "x": shift, "y": ray, "dash": True, "color": "#666666"},
                                       {"name": "sampled", "x": pts, "y": [p[0] for p in sampled], "points": True, "color": "#f47230"}], used, ylim=(-60, 420)),
                    "radius": curve("Waist radius when the lens moves", "lens shift (mm)", "waist radius (um)",
                                    [{"name": "Gaussian beam", "x": shift, "y": [1e3 * x.w0_mm for x in b]}, {"name": "sampled", "x": pts, "y": [1e3 * p[1] for p in sampled], "points": True}], used)},
        "notes": ["Positions are measured from the nominal lens position.", "In ray optics the image moves to infinity when the waist reaches the front focal plane.  The waist of a Gaussian beam does not."]}


def physical_against_first_order():
    w, a, f = 0.5, 0.5, 400.0
    s = System([ThinLens(f)]).propagate(GaussianBeam(w, NM)).output.x
    u = element(circular_aperture(gaussian(Grid(512, 0.005), GaussianBeam(w, NM)), a), ThinLens(f))
    z = np.linspace(120, 480, 37)
    fs = [fresnel(u, v, Grid(180, 0.0125)) for v in z]
    I = np.array([an.axis_value(q) for q in fs])
    P = u.steps[1].covered_area_w
    ideal = np.array([P * s.peak_intensity(1.0, v) for v in z])
    k = int(np.argmax(I))
    c = np.polyfit(z[k - 1:k + 2], I[k - 1:k + 2], 2)
    best = -c[1] / (2 * c[0])
    q = fresnel(u, best, Grid(180, 0.0125))
    x, J = an.cut(q)
    g = P * s.peak_intensity(1.0, best) * np.exp(-2 * (x / s.radius_mm(best)) ** 2)
    return {
        "title": "Physical optics against first-order propagation", "inputs": {"wavelength_nm": NM, "beam_radius_mm": w, "aperture_radius_mm": a, "focal_length_mm": f},
        "results": {"fresnel_number_of_the_aperture": a * a / (LAM * f), "waist_position_first_order_mm": s.waist_z_mm, "brightest_plane_sampled_mm": float(best),
                    "radius_first_order_in_that_plane_mm": s.radius_mm(best), "radius_sampled_mm": an.width_at(q) / 2, "axis_intensity_sampled_over_first_order": float(an.axis_value(q) / g.max()),
                    "sampled_plane": q.summary()},
        "tables": {"axis": {"z_mm": z, "axis_intensity_sampled_W_mm2": I, "axis_intensity_first_order_W_mm2": ideal, "numerical_status": [v.status for v in fs]}},
        "figures": {"axis": curve("Axis intensity behind lens and aperture", "distance from the lens (mm)", "intensity for 1 W input (W/mm2)",
                                  [{"name": "sampled field", "x": z, "y": I}, {"name": "first order, same power", "x": z, "y": ideal, "dash": True, "color": "#666666"}], fs,
                                  vlines=[(f, "focal plane")]),
                    "profile": curve("Profile in the brightest plane", "x (mm)", "intensity for 1 W input (W/mm2)",
                                     [{"name": "sampled field", "x": x, "y": J}, {"name": "first order, same power", "x": x, "y": g, "dash": True, "color": "#666666"}], [q], xlim=(-1, 1))},
        "notes": ["The aperture radius equals the beam radius.  First-order optics knows only the lost power; it does not see diffraction at the rim.",
                  "The Fresnel number is close to 1, where the brightest plane lies clearly in front of the focal plane."]}


def aberrations():
    a, f = 1.0, 100.0
    p = circular_aperture(plane_wave(Grid(256, 0.01), NM), a)
    out = Grid(241, 0.001)
    ref = focal_plane(p, f, out)
    cases = {"ideal": p, "defocus 0.5 wave at the edge": defocus(p, a, 0.5), "astigmatism 0.1 wave RMS": aberration(p, a, {6: 0.1}),
             "coma 0.1 wave RMS": aberration(p, a, {8: 0.1}), "spherical 0.1 wave RMS": aberration(p, a, {11: 0.1})}
    rms = [0.0, 0.5 / math.sqrt(12), 0.1, 0.1, 0.1]
    fs = {k: focal_plane(v, f, out) for k, v in cases.items()}
    I0 = an.axis_value(ref)
    peak = [float(v.intensity.max()) / I0 for v in fs.values()]
    return {
        "title": "Defocus and wavefront aberration", "inputs": {"wavelength_nm": NM, "pupil_radius_mm": a, "focal_length_mm": f, "f_number": f / (2 * a)},
        "results": {"ideal": ref.summary()},
        "tables": {"aberrations": {"case": list(cases), "wavefront_error_waves_rms": rms, "axis_intensity_relative": [an.axis_value(v) / I0 for v in fs.values()],
                                   "highest_intensity_relative": peak, "exp_minus_variance": [math.exp(-(2 * math.pi * r) ** 2) for r in rms], "numerical_status": [v.status for v in fs.values()]}},
        "figures": {f"psf_{i}": image(v, k, 0.11, relative_to=I0, power=0.5) for i, (k, v) in enumerate(fs.items())},
        "notes": ["All maps are divided by the axis intensity of the ideal case.  The colour shows the square root, so that weak rings are visible.",
                  "Zernike coefficients follow Noll and are RMS values over the pupil.", "exp(-variance) is the usual approximation for small errors, listed for comparison."]}


def circular_pupil():
    a, f = 2.0, 200.0
    p = circular_aperture(plane_wave(Grid(512, 0.01), NM), a)
    q = focal_plane(p, f, Grid(401, 0.0005))
    x, I = an.cut(q)
    dark = 1.2196698912665045 * LAM * f / (2 * a)
    r = np.linspace(0.002, 0.098, 49)
    e = an.encircled_energy(q, r, total_w=p.steps[-1].covered_area_w)
    m = int(np.argmin(np.where((x > 0.5 * dark) & (x < 1.5 * dark), I, np.inf)))
    c = np.polyfit(x[m - 1:m + 2], I[m - 1:m + 2], 2)
    det = an.detector(q, "3.45 um", 41)
    return {
        "title": "Diffraction-limited circular aperture", "inputs": {"wavelength_nm": NM, "aperture_radius_mm": a, "focal_length_mm": f, "f_number": f / (2 * a)},
        "results": {"first_dark_ring_formula_um": 1e3 * dark, "first_dark_ring_sampled_um": float(-1e3 * c[1] / (2 * c[0])), "FWHM_um": 1e3 * an.width_at(q, 0.5),
                    "FWHM_over_lambda_N": an.width_at(q, 0.5) / (LAM * f / (2 * a)), "axis_intensity_W_mm2": an.axis_value(q), "axis_intensity_formula_W_mm2": (math.pi * a * a / (LAM * f)) ** 2,
                    "energy_in_first_dark_ring": float(an.encircled_energy(q, dark, total_w=p.steps[-1].covered_area_w)[0]),
                    "detector": {"pixel_um": 3.45, "brightest_pixel_share": float(det["power_w"].max() / p.steps[-1].covered_area_w), "samples_per_pixel": det["samples_per_pixel"]}, "sampled": q.summary()},
        "tables": {"profile": {"x_um": 1e3 * x[200:], "relative_intensity": I[200:] / I[200]}, "encircled_energy": {"radius_um": 1e3 * r, "share_of_power_through_aperture": e}},
        "figures": {"pattern": image(q, "Airy pattern", 0.098, power=0.4),
                    "profile": curve("Airy profile", "radius (um)", "log10(intensity / axis value)", [{"name": "", "x": 1e3 * x[200:], "y": np.log10(np.maximum(I[200:] / I[200], 1e-7))}], [q],
                                     vlines=[(1e3 * dark, "1.22 lambda N")], ylim=(-6, 0.2)),
                    "energy": curve("Encircled energy", "radius (um)", "share of the transmitted power", [{"name": "", "x": 1e3 * r, "y": e}], [q], vlines=[(1e3 * dark, "first dark ring")], ylim=(0, 1))},
        "notes": ["Unit intensity 1 W/mm2 in the aperture."]}


def bad_grid():
    w, width, f, z = 0.5, 4.0, 50.0, 40.0
    beam = GaussianBeam(w, NM)
    s = System([ThinLens(f)]).propagate(beam).output.x
    sizes, fields = [64, 128, 256, 512, 1024], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SamplingWarning)
        for n in sizes:
            fields.append(angular_spectrum(element(gaussian(Grid.square(n, width), beam), ThinLens(f)), z))
    r = [an.second_moments(q)["radius_x_mm"] for q in fields]
    good = suggest_grid(w, 3 * w / f, NM)
    fixed = angular_spectrum(element(gaussian(good, beam), ThinLens(f)), z)
    truth = s.radius_mm(z)
    bad, (x, I), (xf, If) = fields[1], an.cut(fields[1]), an.cut(fixed)
    failed = [", ".join(sorted({c.code for c in q.checks if c.level == "unreliable"})) or "none" for q in fields]
    return {
        "title": "An inadequate FFT grid and its correction", "inputs": {"wavelength_nm": NM, "beam_radius_mm": w, "focal_length_mm": f, "distance_mm": z, "window_mm": width},
        "results": {"radius_first_order_mm": truth, "radius_bad_grid_mm": r[1], "radius_suggested_grid_mm": an.second_moments(fixed)["radius_x_mm"], "axis_intensity_first_order_W_mm2": s.peak_intensity(1.0, z),
                    "axis_intensity_bad_grid_W_mm2": an.axis_value(bad), "axis_intensity_suggested_grid_W_mm2": an.axis_value(fixed), "suggested_grid": good.as_dict(), "bad_grid": bad.summary(), "corrected": fixed.summary()},
        "tables": {"refinement": {"samples": sizes, "sample_distance_um": [1e3 * width / n for n in sizes], "radius_mm": r, "relative_error": [v / truth - 1 for v in r], "numerical_status": [q.status for q in fields], "failed_checks": failed}},
        "figures": {"bad": curve(f"{sizes[1]} samples", "x (mm)", "intensity (W/mm2)", [{"name": "", "x": x, "y": I, "color": "#ec4647"}], [bad]),
                    "good": curve(f"{good.nx} samples, suggested by suggest_grid", "x (mm)", "intensity (W/mm2)",
                                  [{"name": "sampled field", "x": xf, "y": If, "width": 3.2, "color": "#84b9f3"},
                                   {"name": "first order", "x": xf, "y": s.peak_intensity(1.0, z) * np.exp(-2 * (xf / truth) ** 2), "dash": True, "color": "#191919"}], [fixed], xlim=(-0.5, 0.5))},
        "notes": ["Rule: the lens phase may change by less than pi between neighbours, so dx < lambda f / (2 r) at the largest used radius r.",
                  "The total power is correct on every grid.  Conserved power is therefore no proof of a sufficient grid."]}


DEMOS = {"1_beam_expander": beam_expander, "2_focusing": focusing, "3_aperture_clipping": aperture_clipping, "4_lens_displacement": lens_displacement,
         "5_physical_against_first_order": physical_against_first_order, "6_aberrations": aberrations, "7_circular_aperture": circular_pupil, "8_inadequate_grid": bad_grid}


def plain(v):
    """Numpy values as plain JSON types."""
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [plain(x) for x in v]
    if isinstance(v, np.generic):
        v = v.item()
    return None if isinstance(v, float) and not math.isfinite(v) else v


def write(name: str, out_dir: Path) -> Path:
    """Run one demonstration and write result.json, one CSV per table, PNG figures (with matplotlib) and REPORT.html."""
    d, folder = DEMOS[name](), Path(out_dir) / name
    folder.mkdir(parents=True, exist_ok=True)
    data = plain({"demonstration": name, "package_version": __version__, "kind": "simulation with invented values", **{k: d[k] for k in ("title", "inputs", "results", "tables", "notes")}})
    (folder / "result.json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8", newline="\n")
    for k, t in d["tables"].items():
        (folder / f"{k}.csv").write_text(csv_text(t), encoding="utf-8", newline="\n")
    for k, g in d["figures"].items():
        save_png(g, folder / f"{k}.png")
    short = {k: v for k, v in data["results"].items() if not (isinstance(v, dict) and "checks" in v)}
    sections = [("Inputs", data["inputs"])] + [(g.caption or "First-order result", Svg(svg(g))) for g in d["figures"].values()] + [("Results", short)]
    sections += [(f"Table {k}", text_table(t)) for k, t in d["tables"].items() if len(next(iter(t.values()))) <= 40]
    for k, v in data["results"].items():
        if isinstance(v, dict) and "checks" in v:
            sections.append((f"Numerical checks: {k}", text_table({c: [r[c] for r in v["checks"]] for c in ("step", "code", "level", "value", "caution", "unreliable")})))
    (folder / "REPORT.html").write_text(render(d["title"], sections, assumptions=["Scalar, monochromatic, coherent light; thin ideal lenses; no reflection or absorption."] + d["notes"],
                                               validity=["Radius means the 1/e2 intensity radius.", "Checks compare a value with its caution and unreliable limits; they find known numerical problems, not all possible ones."],
                                               reproducibility={"command": "python -m beampropagationlab demo", "demonstration": name, "package_version": __version__}), encoding="utf-8", newline="\n")
    return folder


def demo(out_dir: Path) -> Path:
    """All demonstrations and an index page."""
    out_dir = Path(out_dir)
    sections = []
    for name in DEMOS:
        folder = write(name, out_dir)
        sections.append((name, {"report": f"{name}/REPORT.html", "files": ", ".join(sorted(p.name for p in folder.iterdir()))}))
    path = out_dir / "REPORT.html"
    path.write_text(render("BeamPropagationLab demonstrations", sections, assumptions=["All values are invented."], reproducibility={"command": "python -m beampropagationlab demo", "package_version": __version__}),
                    encoding="utf-8", newline="\n")
    return path
