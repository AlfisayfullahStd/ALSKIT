"""RC manual override, geofence, battery, GPS health, and link safety guards."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Iterable, Optional

from alskit.core.exceptions import (
    GPSHealthError,
    GeofenceViolationError,
    LinkLostError,
    LowBatteryError,
    ManualOverrideError,
)
from alskit.core.geo import haversine_distance
from alskit.core.types import BatteryStatus, DroneState, GPS, GPSHealth

DEFAULT_OVERRIDE_MODES: tuple[str, ...] = (
    "LOITER",
    "POSHOLD",
    "ALT_HOLD",
    "STABILIZE",
    "RTL",
    "LAND",
)


@dataclass
class SafetyLimits:
    """Configurable flight safety envelope and failsafe thresholds."""

    max_alt_m: Optional[float] = None
    min_alt_m: float = 0.0
    max_radius_m: Optional[float] = None
    min_battery_v: Optional[float] = None
    min_battery_pct: Optional[float] = None
    low_battery_action: str = "RTL"  # "RTL", "LAND", or "RAISE"
    require_gps_fix: bool = False
    min_satellites: int = 6
    max_hdop: float = 2.5
    check_link: bool = False


class ManualOverrideGuard:
    """Checks vehicle mode and immediately aborts autonomy if pilot takes over via RC."""

    def __init__(
        self,
        override_modes: Iterable[str] = DEFAULT_OVERRIDE_MODES,
        enabled: bool = True,
    ):
        self.override_modes = {m.upper() for m in override_modes}
        self.enabled = bool(enabled)

    def is_overridden(self, state: DroneState) -> bool:
        if not self.enabled:
            return False
        return state.mode.upper() in self.override_modes

    def check(self, state: DroneState) -> None:
        if self.is_overridden(state):
            raise ManualOverrideError(state.mode)


class SafetyMonitor:
    """Combines RC manual override, link check, battery failsafe, GPS health, and geofence."""

    def __init__(
        self,
        override_guard: Optional[ManualOverrideGuard] = None,
        limits: Optional[SafetyLimits] = None,
    ):
        self.override_guard = override_guard or ManualOverrideGuard()
        self.limits = limits or SafetyLimits()

    def check_state(
        self,
        state: DroneState,
        battery: Optional[BatteryStatus] = None,
        on_low_battery: Optional[Callable[[str], None]] = None,
    ) -> None:
        if self.limits.check_link and not state.connected:
            raise LinkLostError("Connection to flight controller lost.")

        self.override_guard.check(state)

        if battery is not None:
            low_v = (
                self.limits.min_battery_v is not None
                and battery.voltage > 0.1
                and battery.voltage < self.limits.min_battery_v
            )
            low_pct = (
                self.limits.min_battery_pct is not None
                and battery.remaining_pct >= 0.0
                and battery.remaining_pct < self.limits.min_battery_pct
            )
            if low_v or low_pct:
                if on_low_battery is not None:
                    on_low_battery(self.limits.low_battery_action.upper())
                raise LowBatteryError(battery.voltage, battery.remaining_pct)

    def check_gps_health(self, health: Optional[GPSHealth]) -> None:
        if not self.limits.require_gps_fix:
            return
        if health is None:
            raise GPSHealthError(0, 0, 99.9, "No GPS health telemetry received.")
        if not health.is_healthy(
            min_sats=self.limits.min_satellites,
            max_hdop=self.limits.max_hdop,
            min_fix=3,
        ):
            raise GPSHealthError(health.fix_type, health.satellites, health.hdop)

    def validate_altitude(self, alt_m: float) -> None:
        if alt_m < self.limits.min_alt_m:
            raise GeofenceViolationError("min_alt_m", alt_m, self.limits.min_alt_m)
        if self.limits.max_alt_m is not None and alt_m > self.limits.max_alt_m:
            raise GeofenceViolationError("max_alt_m", alt_m, self.limits.max_alt_m)

    def validate_gps_target(
        self, lat: float, lon: float, alt_m: float, home_gps: Optional[GPS]
    ) -> None:
        self.validate_altitude(alt_m)
        if self.limits.max_radius_m is not None and home_gps is not None:
            dist = haversine_distance(home_gps.lat, home_gps.lon, lat, lon)
            if dist > self.limits.max_radius_m:
                raise GeofenceViolationError("max_radius_m", dist, self.limits.max_radius_m)

    def validate_local_target(self, x_east: float, y_north: float, z_up: float) -> None:
        self.validate_altitude(z_up)
        if self.limits.max_radius_m is not None:
            dist = math.hypot(x_east, y_north)
            if dist > self.limits.max_radius_m:
                raise GeofenceViolationError("max_radius_m", dist, self.limits.max_radius_m)
