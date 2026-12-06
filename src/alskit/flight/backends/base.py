"""Abstract flight backend interface separating Drone API from transport protocols."""

from __future__ import annotations

from abc import ABC, abstractmethod
import time
from typing import Optional

from alskit.core.types import BatteryStatus, DroneState, GPS, GPSHealth, Pose, VisionObservation


class FlightBackend(ABC):
    """Protocol-agnostic backend interface (MAVROS, pymavlink, or Mock)."""

    @abstractmethod
    def connect(self) -> None:
        """Initialize connection/subscriptions and wait until ready if needed."""

    @abstractmethod
    def close(self) -> None:
        """Cleanly close threads, connections, or ROS nodes."""

    def now(self) -> float:
        """Backend clock timestamp in seconds (wall or simulated)."""
        return time.time()

    def sleep(self, seconds: float) -> None:
        """Sleep for the requested duration (may be accelerated by mock backends)."""
        if seconds > 0:
            time.sleep(seconds)

    @abstractmethod
    def get_state(self) -> DroneState:
        """Return latest connection, arming, and flight mode status."""

    @abstractmethod
    def get_pose(self) -> Optional[Pose]:
        """Return latest local ENU pose and compass yaw, or None if unavailable."""

    @abstractmethod
    def get_gps(self) -> Optional[GPS]:
        """Return latest global WGS84 GPS fix, or None if unavailable."""

    @abstractmethod
    def get_vision(self) -> Optional[VisionObservation]:
        """Return latest vision target observation, or None."""

    def get_rangefinder(self) -> Optional[float]:
        """Return downward rangefinder/Lidar height in meters, or None if unavailable."""
        return None

    def get_battery(self) -> Optional[BatteryStatus]:
        """Return latest battery voltage/current/percentage, or None if unavailable."""
        return None

    def get_gps_health(self) -> Optional[GPSHealth]:
        """Return GPS fix type, satellite count, and HDOP, or None if unavailable."""
        return None

    def get_param(self, name: str) -> Optional[float]:
        """Read an ArduPilot parameter value by name."""
        _ = name
        return None

    def set_param(self, name: str, value: float) -> bool:
        """Set an ArduPilot parameter value by name."""
        _ = (name, value)
        return False

    @abstractmethod
    def arm(self, value: bool = True) -> bool:
        """Arm or disarm the vehicle."""

    @abstractmethod
    def set_mode(self, mode: str) -> bool:
        """Switch ArduPilot flight mode (e.g. 'GUIDED', 'LAND', 'RTL')."""

    @abstractmethod
    def takeoff(self, altitude_m: float) -> bool:
        """Command takeoff to target relative altitude (meters)."""

    @abstractmethod
    def land(self) -> bool:
        """Command landing."""

    @abstractmethod
    def send_body_velocity(
        self,
        forward: float = 0.0,
        right: float = 0.0,
        up: float = 0.0,
        yaw_rate_deg_s: Optional[float] = None,
    ) -> None:
        """Send continuous body-frame velocity command in intuitive axes (+fwd, +right, +up)."""

    def send_local_position(
        self,
        x_east: float,
        y_north: float,
        z_up: float,
        yaw_deg: Optional[float] = None,
        ignore_yaw: bool = True,
    ) -> None:
        """Send local ENU position setpoint (meters from local origin) for indoor/non-GPS flight."""
        raise NotImplementedError("send_local_position is not supported by this backend.")

    @abstractmethod
    def send_global_position(
        self,
        lat: float,
        lon: float,
        alt: float,
        yaw_deg: Optional[float] = None,
        ignore_yaw: bool = True,
    ) -> None:
        """Send 3D global GPS setpoint (relative altitude in meters)."""

    @abstractmethod
    def send_yaw(
        self,
        angle_deg: float,
        relative: bool = False,
        yaw_rate_deg_s: float = 40.0,
        direction: Optional[int] = None,
    ) -> None:
        """Command yaw rotation (compass degrees or relative delta degrees)."""

    def send_landing_target(
        self,
        forward_m: float,
        right_m: float,
        distance_m: float,
    ) -> None:
        """Send precision landing target offset in body frame (optional ArduPilot PLND)."""
        _ = (forward_m, right_m, distance_m)

    @abstractmethod
    def trigger_servo(self, channel: int, pwm: float) -> bool:
        """Set servo output PWM on the given auxiliary channel."""
