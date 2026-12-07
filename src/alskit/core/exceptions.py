"""Custom exceptions raised by the ALSKIT framework."""

from __future__ import annotations


class AlskitError(Exception):
    """Base exception for all ALSKIT errors."""


class ManualOverrideError(AlskitError):
    """Raised immediately when the RC pilot switches out of GUIDED mode."""

    def __init__(self, mode: str, message: str | None = None):
        self.mode = mode
        msg = message or f"Manual RC override detected: flight mode changed to '{mode}'."
        super().__init__(msg)


class MissionTimeoutError(AlskitError):
    """Raised when a flight maneuver or wait condition exceeds its timeout."""


class BackendNotAvailableError(AlskitError):
    """Raised when an optional dependency, backend, or system binary is missing."""


class DisarmedError(AlskitError):
    """Raised when a flight command requires the vehicle to be armed."""


class VisionSourceError(AlskitError):
    """Raised when a camera or video source fails to open or read."""


class GeofenceViolationError(AlskitError):
    """Raised when a commanded target or altitude violates SafetyLimits."""

    def __init__(
        self,
        reason: str,
        value: float,
        limit: float,
        message: str | None = None,
    ):
        self.reason = reason
        self.value = float(value)
        self.limit = float(limit)
        msg = message or f"Geofence violation ({reason}): {value:.2f} exceeds limit {limit:.2f}."
        super().__init__(msg)


class LowBatteryError(AlskitError):
    """Raised when battery voltage or remaining percentage drops below safe threshold."""

    def __init__(
        self,
        voltage: float,
        remaining_pct: float,
        message: str | None = None,
    ):
        self.voltage = float(voltage)
        self.remaining_pct = float(remaining_pct)
        msg = message or f"Low battery failsafe triggered ({voltage:.2f}V, {remaining_pct:.1f}%)."
        super().__init__(msg)


class GPSHealthError(AlskitError):
    """Raised when GPS fix/satellites/HDOP do not meet safety requirements."""

    def __init__(
        self,
        fix_type: int,
        satellites: int,
        hdop: float,
        message: str | None = None,
    ):
        self.fix_type = int(fix_type)
        self.satellites = int(satellites)
        self.hdop = float(hdop)
        msg = message or (
            f"Unhealthy GPS (fix={fix_type}, sats={satellites}, hdop={hdop:.2f})."
        )
        super().__init__(msg)


class LinkLostError(AlskitError):
    """Raised when connection/heartbeat to the flight controller is lost."""
