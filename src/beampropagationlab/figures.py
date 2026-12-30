"""Figures of sampled fields and beams as SVG (always) and PNG (with matplotlib).  A result that a check calls unreliable says so in
the title, so that a smooth curve cannot hide a bad grid."""
from __future__ import annotations

import csv
import io
from pathlib import Path

import numpy as np

from opticalagent_core.figure import SEQUENTIAL, Figure, to_svg

from .checks import worst
from .field import Field

MARK = {"ok": "", "caution": "", "unreliable": "UNRELIABLE GRID: "}
NOTE = {"ok": "numerical checks: ok", "caution": "numerical checks: caution, see the list", "unreliable": "numerical checks failed: do not use"}


def status_of(fields) -> str:
    return worst([c for f in fields for c in f.checks])


def curve(title: str, xlabel: str, ylabel: str, series: list, fields=(), **options) -> Figure:
    """Line figure.  ``series`` holds dicts with name, x, y; ``fields`` are the sampled fields behind the curves."""
    st = status_of(fields)
    clean = [{**s, "x": [float(v) for v in s["x"]], "y": [float(v) for v in s["y"]]} for s in series]
    return Figure(MARK[st] + title, xlabel, ylabel, series=clean, caption=NOTE[st] if fields else "", **{"width": 560.0, "height": 290.0, **options})


def image(field: Field, title: str, half_width_mm: float | None = None, unit: str = "um", relative_to: float | None = None, power: float = 1.0) -> Figure:
    """Intensity map divided by ``relative_to`` (default: its own maximum).  ``power`` < 1 lifts weak rings and is named in the label."""
    g, scale = field.grid, {"um": 1e3, "mm": 1.0}[unit]
    half = half_width_mm or min(g.width_mm) / 2
    ix, iy = np.nonzero(np.abs(g.x) <= half * (1 + 1e-9))[0], np.nonzero(np.abs(g.y) <= half * (1 + 1e-9))[0]
    step = max(1, -(-max(ix.size, iy.size) // 260))
    I = field.intensity[iy[0]:iy[-1] + 1, ix[0]:ix[-1] + 1]
    I = I[: I.shape[0] // step * step, : I.shape[1] // step * step].reshape(I.shape[0] // step, step, I.shape[1] // step, step).mean(axis=(1, 3))
    z = (I / (relative_to or float(field.intensity.max()))) ** power
    x0, y0 = (g.x[ix[0]] - g.dx_mm / 2) * scale, (g.y[iy[0]] - g.dy_mm / 2) * scale
    label = "I / I0" if power == 1 else f"(I / I0)^{power:g}"
    return Figure(MARK[field.status] + title, f"x ({unit})", f"y ({unit})", equal=True, width=330.0, height=300.0, caption=NOTE[field.status],
                  image={"z": z.tolist(), "x0": x0, "x1": x0 + z.shape[1] * step * g.dx_mm * scale, "y0": y0, "y1": y0 + z.shape[0] * step * g.dy_mm * scale,
                         "lo": 0.0, "hi": 1.0, "stops": SEQUENTIAL, "label": label})


def svg(fig: Figure) -> str:
    return to_svg(fig)


class _Canvas:
    """The drawing methods of the core figure on a matplotlib axis (origin at the top left, units = SVG units)."""

    def __init__(self, ax):
        self.ax = ax

    def text(self, x, y, s, size, color, anchor="start", bold=False, rotate=False):
        if s:
            ha = {"start": "left", "middle": "center", "end": "right"}[anchor]
            self.ax.text(x, y, str(s).replace("$", r"\$"), fontsize=size, color=color, ha=ha, va="baseline" if not rotate else "center",
                         fontweight="bold" if bold else "normal", rotation=90 if rotate else 0)

    def line(self, pts, color, width=1.0, dash=False, clip=None):
        from matplotlib.patches import Rectangle
        x, y = zip(*pts)
        drawn, = self.ax.plot(x, y, color=color, linewidth=width, linestyle=(0, (4, 3)) if dash else "-", solid_joinstyle="round")
        if clip:
            drawn.set_clip_path(Rectangle(clip[:2], clip[2], clip[3], transform=self.ax.transData))

    def rect(self, x, y, w, h, color):
        from matplotlib.patches import Rectangle
        self.ax.add_patch(Rectangle((x, y), w, h, color=color, linewidth=0))

    def dot(self, x, y, r, color):
        self.ax.plot([x], [y], "o", color=color, markersize=2.4 * r, markeredgewidth=0)

    def image(self, x, y, w, h, iw, ih, data):
        self.ax.imshow(np.frombuffer(data, np.uint8).reshape(ih, iw, 3), extent=(x, x + w, y + h, y), aspect="auto", interpolation="nearest")


def save_png(fig: Figure, path: Path, dpi: int = 200) -> bool:
    """Write the figure as PNG.  Returns False if matplotlib is not installed."""
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure as Canvas
    except ImportError:
        return False
    page = Canvas(figsize=(fig.width / 72, (fig.height + (16 if fig.caption else 0)) / 72), facecolor="white")
    FigureCanvasAgg(page)
    ax = page.add_axes((0, 0, 1, 1))
    fig.draw(_Canvas(ax))
    if fig.caption:
        ax.text(8, fig.height + 9, fig.caption, fontsize=7.5, color="#666666", va="center")
    ax.set(xlim=(0, fig.width), ylim=(fig.height + (16 if fig.caption else 0), 0))
    ax.axis("off")
    page.savefig(path, dpi=dpi, metadata={"Software": None})
    return True


def csv_text(columns: dict) -> str:
    """Table with one column per entry; the unit belongs into the column name."""
    rows, out = list(zip(*columns.values(), strict=True)), io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(columns)
    w.writerows([f"{v:.9g}" if isinstance(v, (float, np.floating)) else v for v in r] for r in rows)
    return out.getvalue()


def text_table(columns: dict) -> str:
    body = [[f"{v:.5g}" if isinstance(v, (float, np.floating)) else str(v) for v in r] for r in zip(*columns.values(), strict=True)]
    wide = [max(len(str(k)), *(len(r[i]) for r in body)) for i, k in enumerate(columns)]
    return "\n".join("  ".join(str(v).rjust(w) for v, w in zip(r, wide)) for r in [list(columns), *body])
