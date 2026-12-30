"""Gaussian beams and sampled scalar fields with checks of the numerical sampling (simulation)."""
__version__ = "0.1.1rc4"

from .beam import AstigmaticBeam, GaussianBeam, convert_width
from .checks import MemoryLimitError, SamplingError, SamplingWarning, set_memory_limit
from .clipping import ClippedPower, clipped_power, refine_clipped_power
from .field import Field, Grid, aberration, amplitude_mask, circular_aperture, defocus, gaussian, phase_mask, plane_wave, rectangular_aperture
from .propagate import angular_spectrum, focal_plane, fraunhofer, fresnel, run, suggest_grid
from .system import (CircularAperture, CurvedMirror, CylindricalLens, Interface, RectangularAperture, Space, System, Telescope, ThinLens,
                     TiltedInterface)

__all__ = ["AstigmaticBeam", "CircularAperture", "ClippedPower", "CurvedMirror", "CylindricalLens", "Field", "GaussianBeam", "Grid", "Interface",
           "MemoryLimitError", "RectangularAperture", "SamplingError", "SamplingWarning", "Space", "System", "Telescope", "ThinLens",
           "TiltedInterface", "aberration", "amplitude_mask", "angular_spectrum", "circular_aperture", "clipped_power", "convert_width", "defocus",
           "focal_plane", "fraunhofer", "fresnel", "gaussian", "phase_mask", "plane_wave", "rectangular_aperture", "refine_clipped_power", "run",
           "set_memory_limit", "suggest_grid"]
