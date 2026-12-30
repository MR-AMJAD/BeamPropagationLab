# Tutorial 2: is this result right?

The [first tutorial](TUTORIAL.md) goes from a beam to a focus. This one shows how to find out whether a calculated field can be trusted: with a second method, with a formula, and by
reading the checks when something is wrong. Every block continues the one before it. All values are invented.

## 1. Two methods, one answer

A soft-edged beam passes a small phase bump. The transfer function (`fresnel` without an output grid) and the direct sum (`fresnel` with one) share almost no code. If both agree, a
mistake would have to be in both.

```python
import numpy as np
import beampropagationlab as bp
from beampropagationlab import analysis

source = bp.phase_mask(bp.gaussian(bp.Grid.square(512, 8), bp.GaussianBeam(0.7, 633)), lambda x, y: 1.5 * np.exp(-((x - 0.3) ** 2 + y ** 2) / 0.2))
same_grid = bp.fresnel(source, 1500)
direct = bp.fresnel(source, 1500, output=source.grid)
print(f"difference {analysis.difference(same_grid, direct):.1e} of the field")
print(same_grid.status, direct.status)
```

```text
difference 3.6e-13 of the field
ok ok
```

## 2. A number that you can work out on paper

The intensity on the axis behind a round hole is known in closed form: 4 sin²(π N / 2) times the incident intensity, with the Fresnel number N = a² / (λ z). For N = 1 it is four times the
incident light, for N = 2 the centre is dark.

```python
a, nm = 0.5, 633
hole = bp.circular_aperture(bp.plane_wave(bp.Grid.square(1024, 2.4), nm), a)
for N in (1.0, 1.5, 2.0):
    z = a * a / (nm * 1e-6 * N)
    behind = bp.fresnel(hole, z, output=bp.Grid(65, 0.01))
    print(f"N = {N}: {analysis.axis_value(behind):.3f} calculated, {4 * np.sin(np.pi * N / 2) ** 2:.3f} expected")
```

```text
N = 1.0: 4.000 calculated, 4.000 expected
N = 1.5: 2.000 calculated, 2.000 expected
N = 2.0: 0.000 calculated, 0.000 expected
```

## 3. A grid that is too coarse

A lens with a short focal length turns the phase quickly at the rim of the beam. If neighbouring samples differ by more than half a wave, the sampled field is a different field. The
package still returns numbers, but it says so:

```python
from beampropagationlab.field import element

import warnings
beam = bp.GaussianBeam(1.0, 633)
for n in (128, 512):
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        behind_lens = element(bp.gaussian(bp.Grid.square(n, 6), beam), bp.ThinLens(60))
        out = bp.angular_spectrum(behind_lens, 30)
    problems = sorted({c.code for c in out.checks if c.level == "unreliable"})
    print(f"{n} samples: {out.status}, {problems}, radius {analysis.width_at(out) / 2:.3f} mm")
print(f"first order: {bp.System([bp.ThinLens(60), bp.Space(30)]).propagate(beam).output.x.radius_mm():.3f} mm")
```

```text
128 samples: unreliable, ['ALIASING', 'PHASE_SAMPLING'], radius 0.218 mm
512 samples: caution, [], radius 0.502 mm
first order: 0.500 mm
```

`strict=True` turns the warning into an error. Use it in scripts that nobody watches:

```python
try:
    element(bp.gaussian(bp.Grid.square(128, 6), beam), bp.ThinLens(60), strict=True)
except bp.SamplingError as e:
    print("refused:", str(e)[:60] + "...")
```

```text
refused: lens f = 60 mm: PHASE_SAMPLING: share of the power where the...
```

## 4. Light that leaves the window

The transfer function repeats the window periodically. Light that travels out on one side would come back on the other. A tilted beam shows it:

```python
grid = bp.Grid.square(512, 4)
tilted = bp.phase_mask(bp.gaussian(grid, bp.GaussianBeam(0.3, 633)), lambda x, y: 2 * np.pi * x * 6)
for z in (200, 1200):
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        out = bp.angular_spectrum(tilted, z)
    x, _ = analysis.centroid(out)
    print(f"{z} mm: expected x = {z * 6 * 633e-6:.2f} mm, found {x:.2f} mm, power left {out.power_w:.3f} W, {out.status}")
```

```text
200 mm: expected x = 0.76 mm, found 0.76 mm, power left 1.000 W, ok
1200 mm: expected x = 4.56 mm, found -0.02 mm, power left 0.006 W, unreliable
```

At 1200 mm the beam has left the window. The power that is left says it, and so does the status. A wider grid or an output grid that is moved to where the beam goes is the remedy.

## 5. Follow the power

Every step records how much light it lost and why. The sum explains the difference between input and output:

```python
path = bp.circular_aperture(bp.gaussian(bp.Grid.square(512, 8), bp.GaussianBeam(1.0, 633)), 1.2)
path = bp.focal_plane(path, 200, bp.Grid(200, "2 um"))
for s in path.steps:
    print(f"{s.name:38s} {s.after_w:.4f} W")
print(path.status, [c.code for c in path.checks if c.level != "ok"])
```

```text
Gaussian source                        1.0000 W
circular aperture                      0.9432 W
lens f = 200 mm to its focal plane     0.9361 W
ok []
```

## What to remember

1. Read `status`. "unreliable" means that the number is probably wrong, "caution" that a question is open.
2. Repeat with twice the samples, or with `analysis.converge`.
3. Compare one case with a second method or a formula before you trust a hundred cases.
4. The checks look at the sampling. They cannot know whether your system is described correctly.
