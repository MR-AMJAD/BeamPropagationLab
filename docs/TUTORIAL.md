# Tutorial: from a beam to a checked focus

Every block continues the one before it. All values are invented.

## 1. Describe the beam

```python
import math
import beampropagationlab as bp
from beampropagationlab import analysis

beam = bp.GaussianBeam("0.4 mm", "633 nm", m2=1.0)
print(f"Rayleigh range {beam.rayleigh_mm:.0f} mm, half angle {1e3 * beam.divergence_rad:.3f} mrad")
print(f"FWHM at the waist {bp.convert_width(beam.w0_mm, 'intensity 1/e2 radius', 'intensity FWHM'):.3f} mm")
```

```text
Rayleigh range 794 mm, half angle 0.504 mrad
FWHM at the waist 0.471 mm
```

## 2. Send it through a system

```python
system = bp.System([bp.Space(200), bp.CircularAperture(0.5), bp.ThinLens(100), bp.Space(100)])
trace = system.propagate(beam)
for plane in trace.planes:
    blocked = "" if plane.blocked_estimate is None else f"   blocked about {100 * plane.blocked_estimate:.1f} %"
    print(f"{plane.name:18s} radius {plane.beam.x.radius_mm():.4f} mm{blocked}")
print(f"waist {trace.output.x.waist_z_mm:+.3f} mm from the last plane")
```

```text
input              radius 0.4000 mm
1 Space            radius 0.4125 mm
2 CircularAperture radius 0.4125 mm   blocked about 5.3 %
3 ThinLens         radius 0.4125 mm
4 Space            radius 0.0504 mm
waist +1.561 mm from the last plane
```

The aperture blocks several percent. First-order optics now has no answer to what the focus looks like.

## 3. Calculate the field

The lens is quick to handle with `focal_plane`, which never samples the steep lens phase:

```python
grid = bp.suggest_grid(beam.radius_mm(200), 0.01, 633)
at_lens = bp.circular_aperture(bp.gaussian(grid, beam, z_mm=200), 0.5)
focus = bp.focal_plane(at_lens, 100, bp.Grid(256, "1 um"))
print(f"transmitted {at_lens.steps[-1].covered_area_w:.4f} W of 1 W")
print(f"1/e2 radius in the focal plane {1e3 * analysis.width_at(focus) / 2:.1f} um, first order {1e3 * trace.output.x.radius_mm():.1f} um")
print(focus.status, [(c.code, c.step) for c in focus.checks if c.level != "ok"])
```

```text
transmitted 0.9469 W of 1 W
1/e2 radius in the focal plane 61.3 um, first order 50.4 um
caution [('RIM_POWER', 'circular aperture'), ('WINDOW', 'lens f = 100 mm to its focal plane')]
```

## 4. Look at the cautions

A caution is a question, not an error. WINDOW says how much light lies outside the output grid. RIM_POWER says that the summed power behind the aperture is slightly low. Neither
changes the central profile. Confirm it with finer grids:

```python
def calculate(n):
    source = bp.gaussian(bp.Grid.square(n, 3.4), beam, z_mm=200)
    return bp.focal_plane(bp.circular_aperture(source, 0.5), 100, bp.Grid(256, "1 um"))

result = analysis.converge(calculate, 128, analysis.axis_value, tolerance=1e-3)
for row in result["rows"]:
    print(row["n"], f"{row['value']:.1f} W/mm2")
print("converged:", result["converged"])
```

```text
128 156.5 W/mm2
256 156.5 W/mm2
converged: True
```

## 5. Move the lens, add an aberration

```python
for error in (0.0, 0.05, 0.1):
    field = bp.focal_plane(bp.aberration(at_lens, 0.5, {11: error}), 100, focus.grid)
    print(f"spherical {error:.2f} waves RMS: axis intensity {analysis.axis_value(field) / analysis.axis_value(focus):.3f} of the ideal value")
```

```text
spherical 0.00 waves RMS: axis intensity 1.000 of the ideal value
spherical 0.05 waves RMS: axis intensity 0.922 of the ideal value
spherical 0.10 waves RMS: axis intensity 0.684 of the ideal value
```

The eight finished demonstrations show the same steps for a beam expander, a lens displacement, a circular aperture and a bad grid: `python -m beampropagationlab demo --out demo_report`.
