"""Reading of inputs with units.  Plain numbers are in the unit of the argument name (mm, nm, rad); text carries its unit."""
from __future__ import annotations

import math

from opticalagent_core.units import Quantity, UnitError, convert, parse_quantity


def read(value, unit: str, name: str = "value", *, positive: bool = False, nonzero: bool = False,
         infinite: bool = False) -> float:
    """``value`` as a float in ``unit``.  Accepts a number, text such as ``"50 um"`` or a core ``Quantity``."""
    if isinstance(value, bool) or value is None or isinstance(value, complex):
        raise ValueError(f"{name} must be a number or text with a unit, got {value!r}")
    if isinstance(value, Quantity):
        value = value.to(unit)
    elif isinstance(value, str):
        number, given = parse_quantity(value)
        if not given:
            raise UnitError(f"{name}: text {value!r} has no unit; write for example '{value.strip()} {unit}'")
        value = convert(number, given, unit)
    try:
        value = float(value)
    except TypeError:
        raise ValueError(f"{name} must be a number or text with a unit, got {value!r}") from None
    if math.isnan(value) or (math.isinf(value) and not infinite):
        raise ValueError(f"{name} must be finite")
    if positive and not value > 0:
        raise ValueError(f"{name} must be greater than zero, got {value:g} {unit}")
    if nonzero and value == 0:
        raise ValueError(f"{name} must not be zero")
    return value


def index(value, name: str = "refractive index") -> float:
    value = float(value)
    if not (math.isfinite(value) and value >= 1.0):
        raise ValueError(f"{name} must be a finite number of at least 1, got {value!r}")
    return value
