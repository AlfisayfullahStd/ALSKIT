"""Explicit yaw control modes for ArduPilot flight operations."""

from __future__ import annotations

from enum import Enum
from typing import Optional, Tuple, Union

from alskit.core.geo import wrap_angle_360


class YawMode(str, Enum):
    """Defines how vehicle heading is controlled during navigation and body moves."""

    ARDUPILOT = "ardupilot"  # Leave yaw entirely to ArduPilot WP_YAW_BEHAVIOR
    AUTO = "auto"            # Automatically turn toward travel / waypoint bearing
    LOCK = "lock"            # Keep current (or fixed) heading steady


YawSpec = Union[None, str, YawMode, int, float]


def parse_yaw_spec(
    yaw: YawSpec, default_mode: YawMode | str = YawMode.AUTO
) -> Tuple[YawMode, Optional[float]]:
    """Resolve a user-supplied yaw argument into (YawMode, optional_fixed_heading_deg)."""
    if isinstance(default_mode, str):
        default_mode = YawMode(default_mode.lower())

    if yaw is None:
        return (default_mode, None)

    if isinstance(yaw, bool):
        raise ValueError("yaw cannot be a boolean; use 'auto', 'lock', 'ardupilot', or degrees.")

    if isinstance(yaw, (int, float)):
        return (YawMode.LOCK, wrap_angle_360(float(yaw)))

    if isinstance(yaw, YawMode):
        return (yaw, None)

    if isinstance(yaw, str):
        return (YawMode(yaw.strip().lower()), None)

    raise TypeError(f"Unsupported yaw specification: {yaw!r}")
