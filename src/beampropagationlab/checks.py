"""Numerical checks that travel with every sampled field, and the memory limit."""
from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass

LEVELS = ("ok", "caution", "unreliable")
DEFAULT_MEMORY = 2 * 1024 ** 3
_memory = DEFAULT_MEMORY


class SamplingError(ValueError):
    """Raised in strict mode when a check says that the numbers cannot be trusted."""


class SamplingWarning(UserWarning):
    """Issued when a check says that the numbers cannot be trusted."""


class MemoryLimitError(ValueError):
    """The calculation would need more memory than allowed."""


@dataclass(frozen=True)
class Check:
    code: str
    level: str
    value: float
    caution: float
    unreliable: float
    message: str
    step: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def grade(code: str, value: float, caution: float, unreliable: float, message: str, step: str = "") -> Check:
    value = float(value)
    level = "unreliable" if not value <= unreliable else "caution" if value > caution else "ok"      # NaN is unreliable
    return Check(code, level, value, caution, unreliable, message, step)


def worst(checks) -> str:
    return max((c.level for c in checks), key=LEVELS.index, default="ok")


def report(checks, strict: bool) -> None:
    bad = [c for c in checks if c.level == "unreliable"]
    if bad:
        text = "; ".join(f"{c.step}: {c.code}: {c.message} ({c.value:.3g}, limit {c.unreliable:g})" for c in bad)
        if strict:
            raise SamplingError(text)
        warnings.warn(text, SamplingWarning, stacklevel=4)


def set_memory_limit(size: int = DEFAULT_MEMORY) -> int:
    """Set the largest allowed estimate in bytes and return the previous value."""
    global _memory
    if not size > 0:
        raise ValueError("the memory limit must be positive")
    old, _memory = _memory, int(size)
    return old


def need_memory(samples: int, arrays: float = 5.0) -> int:
    """Estimate for ``arrays`` complex arrays of ``samples`` values; raises before anything is allocated."""
    size = int(16 * samples * arrays)
    if size > _memory:
        raise MemoryLimitError(f"about {size / 1024 ** 3:.1f} GiB needed, limit {_memory / 1024 ** 3:.1f} GiB: use fewer samples, less padding "
                               "or set_memory_limit")
    return size
