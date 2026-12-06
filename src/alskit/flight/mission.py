"""Structured Waypoint model and legacy WAYPOINT_MATRIX converter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Optional

from alskit.flight.yaw import YawMode, YawSpec


@dataclass
class Waypoint:
    """Declarative mission waypoint with optional yaw, vision centering, and servo drop."""

    lat: float
    lon: float
    alt: float
    yaw: YawSpec = YawMode.AUTO
    vision: bool = False
    vision_tol: float = 0.08
    vision_timeout: float = 50.0
    vision_climb_max: float = 2.0
    servo: bool = False
    servo_ch: int = 5
    servo_pwm: float = 1900.0
    stabilize_sec: float = 0.8
    apply_drift: bool = True
    name: str = ""


def waypoints_from_matrix(
    matrix: Iterable[Iterable[Any]],
    default_servo_ch: int = 5,
    default_servo_pwm: float = 1900.0,
    servo_pwm_by_index: Optional[dict[int, float]] = None,
    vision_tol_by_index: Optional[dict[int, float]] = None,
) -> list[Waypoint]:
    """Convert legacy `[lat, lon, alt, flag_yaw, flag_vision, flag_servo]` rows into Waypoints."""
    waypoints: list[Waypoint] = []
    for idx, row in enumerate(matrix):
        items = list(row)
        if len(items) < 3:
            raise ValueError(f"Waypoint row {idx} must have at least [lat, lon, alt]: {items}")
        lat, lon, alt = float(items[0]), float(items[1]), float(items[2])
        flag_yaw = int(items[3]) if len(items) > 3 else 1
        flag_vision = bool(int(items[4])) if len(items) > 4 else False
        flag_servo = bool(int(items[5])) if len(items) > 5 else False

        yaw: YawSpec = YawMode.AUTO if flag_yaw == 1 else YawMode.ARDUPILOT
        pwm = (
            servo_pwm_by_index.get(idx, default_servo_pwm)
            if servo_pwm_by_index
            else default_servo_pwm
        )
        v_tol = (
            vision_tol_by_index.get(idx, 0.08)
            if vision_tol_by_index
            else 0.08
        )
        waypoints.append(
            Waypoint(
                lat=lat,
                lon=lon,
                alt=alt,
                yaw=yaw,
                vision=flag_vision,
                vision_tol=v_tol,
                servo=flag_servo,
                servo_ch=default_servo_ch,
                servo_pwm=pwm,
                name=f"WP{idx + 1}",
            )
        )
    return waypoints
