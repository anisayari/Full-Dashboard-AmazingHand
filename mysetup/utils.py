from __future__ import annotations

import math
from numbers import Real
from typing import Any


def finite_angle(value: float) -> float:
    """Reject invalid readings before min/max could turn them into a limit."""
    angle = float(value)
    if not math.isfinite(angle):
        raise ValueError("Motor angle must be finite")
    return angle


def clamp_angle(value: float, lo: float, hi: float) -> float:
    return max(lo, min(finite_angle(value), hi))


def deg_to_rad(value_deg: float) -> float:
    return math.radians(float(value_deg))


def rad_to_deg(value_rad: float) -> float:
    return finite_angle(math.degrees(float(value_rad)))


def parse_position_response(raw: Any) -> float:
    """Normalize rustypot read_present_position output to a scalar radians value."""
    if isinstance(raw, Real):
        return float(raw)
    if isinstance(raw, (list, tuple)) and raw:
        return float(raw[0])

    # numpy support without hard dependency
    shape = getattr(raw, "shape", None)
    if shape is not None and len(shape) >= 1:
        try:
            return float(raw[0])
        except Exception:  # pragma: no cover
            pass

    raise ValueError(f"Unsupported position payload: {raw!r}")
