"""Deterministic in-memory mock drone backend for offline simulation and unit tests."""

from __future__ import annotations

import collections
import math
import time
from typing import Any, Optional

from alskit.core.geo import (
    body_to_enu,
    enu_to_body,
    gps_delta_meters,
    offset_gps_meters,
    wrap_angle_180,
    wrap_angle_360,
)
from alskit.core.types import (
    BatteryStatus,
    DroneState,
    GPS,
    GPSHealth,
    Pose,
    VisionObservation,
)
from alskit.flight.backends.base import FlightBackend


class MockBackend(FlightBackend):
    """Fast deterministic physics + GPS + Lidar + Battery + simulated camera target backend."""

    def __init__(
        self,
        home_lat: float = -7.95236071,
        home_lon: float = 112.61381494,
        initial_mode: str = "GUIDED",
        initial_yaw_deg: float = 0.0,
        realtime: bool = False,
        cruise_speed_mps: float = 2.0,
        climb_speed_mps: float = 1.0,
        max_log_len: int = 2000,
    ):
        self.home_lat = float(home_lat)
        self.home_lon = float(home_lon)
        self.realtime = bool(realtime)
        self.cruise_speed_mps = float(cruise_speed_mps)
        self.climb_speed_mps = float(climb_speed_mps)

        self._sim_time = 0.0
        self._state = DroneState(connected=True, armed=False, mode=initial_mode.upper())
        self._pose = Pose(x=0.0, y=0.0, z=0.0, yaw_deg=wrap_angle_360(initial_yaw_deg))
        self._gps = GPS(lat=self.home_lat, lon=self.home_lon, alt=0.0)
        self._battery = BatteryStatus(voltage=16.4, current=4.5, remaining_pct=95.0)
        self._gps_health = GPSHealth(fix_type=3, satellites=14, hdop=0.8)
        self._rangefinder_override: Optional[float] = None
        self.params: dict[str, float] = {
            "WP_YAW_BEHAVIOR": 1.0,
            "WPNAV_SPEED": 500.0,
            "RTL_ALT": 1500.0,
        }

        self._target_yaw_deg: Optional[float] = None
        self._yaw_rate_deg_s: float = 60.0

        self._vision_target_gps: Optional[tuple[float, float]] = None
        self._vision_target_local: Optional[tuple[float, float]] = None
        self._vision_target_label: str = "box"
        self._vision_lost_windows: list[tuple[float, float]] = []
        self._manual_vision: Optional[VisionObservation] = None

        self.servo_log: list[tuple[int, float, float]] = []
        self.yaw_cmd_log: collections.deque[dict[str, Any]] = collections.deque(maxlen=max_log_len)
        self.global_cmd_log: collections.deque[dict[str, Any]] = collections.deque(maxlen=max_log_len)
        self.local_cmd_log: collections.deque[dict[str, Any]] = collections.deque(maxlen=max_log_len)
        self.velocity_cmd_log: collections.deque[dict[str, Any]] = collections.deque(maxlen=max_log_len)
        self.landing_target_log: collections.deque[dict[str, Any]] = collections.deque(maxlen=max_log_len)

    def connect(self) -> None:
        self._state = DroneState(
            connected=True, armed=self._state.armed, mode=self._state.mode
        )

    def close(self) -> None:
        pass

    def now(self) -> float:
        return self._sim_time

    def sleep(self, seconds: float) -> None:
        if seconds <= 0:
            return
        if self.realtime:
            time.sleep(seconds)
        self.step(seconds)

    def step(self, dt: float) -> None:
        """Advance internal clock and yaw animation by dt seconds."""
        self._sim_time += float(dt)
        if self._target_yaw_deg is not None:
            diff = wrap_angle_180(self._target_yaw_deg - self._pose.yaw_deg)
            max_step = self._yaw_rate_deg_s * dt
            if abs(diff) <= max_step:
                new_yaw = self._target_yaw_deg
                self._target_yaw_deg = None
            else:
                new_yaw = wrap_angle_360(
                    self._pose.yaw_deg + math.copysign(max_step, diff)
                )
            self._pose = Pose(x=self._pose.x, y=self._pose.y, z=self._pose.z, yaw_deg=new_yaw)

    def set_connected(self, connected: bool) -> None:
        self._state = DroneState(
            connected=bool(connected), armed=self._state.armed, mode=self._state.mode
        )

    def set_battery(self, voltage: float, remaining_pct: float = 100.0, current: float = 5.0) -> None:
        self._battery = BatteryStatus(
            voltage=float(voltage), current=float(current), remaining_pct=float(remaining_pct)
        )

    def set_gps_health(self, fix_type: int, satellites: int, hdop: float) -> None:
        self._gps_health = GPSHealth(
            fix_type=int(fix_type), satellites=int(satellites), hdop=float(hdop)
        )

    def set_rangefinder(self, distance_m: Optional[float]) -> None:
        self._rangefinder_override = None if distance_m is None else float(distance_m)

    def set_ground_target(
        self,
        lat: float,
        lon: float,
        label: str = "box",
        lost_windows: Optional[list[tuple[float, float]]] = None,
    ) -> None:
        """Place a virtual ground target at GPS (lat, lon) for downward camera simulation."""
        self._vision_target_gps = (float(lat), float(lon))
        self._vision_target_local = None
        self._vision_target_label = label
        self._vision_lost_windows = list(lost_windows) if lost_windows else []

    def set_local_target(
        self,
        x_east: float,
        y_north: float,
        label: str = "box",
        lost_windows: Optional[list[tuple[float, float]]] = None,
    ) -> None:
        """Place a virtual ground target at local ENU (x_east, y_north) meters."""
        self._vision_target_local = (float(x_east), float(y_north))
        self._vision_target_gps = None
        self._vision_target_label = label
        self._vision_lost_windows = list(lost_windows) if lost_windows else []

    def set_vision_observation(self, obs: Optional[VisionObservation]) -> None:
        """Override simulated vision with an explicit observation."""
        self._manual_vision = obs

    def _sync_gps_from_pose(self) -> None:
        lat, lon = offset_gps_meters(
            self.home_lat, self.home_lon, north_m=self._pose.y, east_m=self._pose.x
        )
        self._gps = GPS(lat=lat, lon=lon, alt=self._pose.z)

    def get_state(self) -> DroneState:
        return self._state

    def get_pose(self) -> Optional[Pose]:
        return self._pose

    def get_gps(self) -> Optional[GPS]:
        return self._gps

    def get_rangefinder(self) -> Optional[float]:
        if self._rangefinder_override is not None:
            return self._rangefinder_override
        return self._pose.z

    def get_battery(self) -> Optional[BatteryStatus]:
        return self._battery

    def get_gps_health(self) -> Optional[GPSHealth]:
        return self._gps_health

    def get_param(self, name: str) -> Optional[float]:
        return self.params.get(str(name))

    def set_param(self, name: str, value: float) -> bool:
        self.params[str(name)] = float(value)
        return True

    def get_vision(self) -> Optional[VisionObservation]:
        if self._manual_vision is not None:
            return self._manual_vision
        if self._vision_target_gps is None and self._vision_target_local is None:
            return VisionObservation(
                detected=False, timestamp=self._sim_time, tracking_mode="SEARCHING"
            )
        for t0, t1 in self._vision_lost_windows:
            if t0 <= self._sim_time <= t1:
                return VisionObservation(
                    detected=False, timestamp=self._sim_time, tracking_mode="SEARCHING"
                )
        if self._vision_target_local is not None:
            tx, ty = self._vision_target_local
            d_east = tx - self._pose.x
            d_north = ty - self._pose.y
        else:
            t_lat, t_lon = self._vision_target_gps  # type: ignore[misc]
            d_north, d_east = gps_delta_meters(self._gps.lat, self._gps.lon, t_lat, t_lon)

        fwd, right = enu_to_body(d_east, d_north, self._pose.yaw_deg)
        return VisionObservation(
            detected=True,
            label=self._vision_target_label,
            forward_m=fwd,
            right_m=right,
            z_m=max(0.2, self._pose.z),
            timestamp=self._sim_time,
            tracking_mode="AI_DIRECT",
        )

    def arm(self, value: bool = True) -> bool:
        self._state = DroneState(connected=self._state.connected, armed=bool(value), mode=self._state.mode)
        return True

    def set_mode(self, mode: str) -> bool:
        self._state = DroneState(
            connected=self._state.connected, armed=self._state.armed, mode=str(mode).upper()
        )
        return True

    def takeoff(self, altitude_m: float) -> bool:
        self._state = DroneState(connected=self._state.connected, armed=True, mode=self._state.mode)
        self._pose = Pose(
            x=self._pose.x, y=self._pose.y, z=float(altitude_m), yaw_deg=self._pose.yaw_deg
        )
        self._sync_gps_from_pose()
        return True

    def land(self) -> bool:
        self._pose = Pose(x=self._pose.x, y=self._pose.y, z=0.0, yaw_deg=self._pose.yaw_deg)
        self._sync_gps_from_pose()
        self._state = DroneState(connected=self._state.connected, armed=False, mode="LAND")
        return True

    def send_body_velocity(
        self,
        forward: float = 0.0,
        right: float = 0.0,
        up: float = 0.0,
        yaw_rate_deg_s: Optional[float] = None,
    ) -> None:
        self.velocity_cmd_log.append(
            {
                "t": self._sim_time,
                "forward": forward,
                "right": right,
                "up": up,
                "yaw_rate": yaw_rate_deg_s,
            }
        )
        dt = 0.05
        east_v, north_v = body_to_enu(forward, right, self._pose.yaw_deg)
        new_yaw = self._pose.yaw_deg
        if yaw_rate_deg_s is not None:
            new_yaw = wrap_angle_360(new_yaw + yaw_rate_deg_s * dt)
        self._pose = Pose(
            x=self._pose.x + east_v * dt,
            y=self._pose.y + north_v * dt,
            z=max(0.0, self._pose.z + up * dt),
            yaw_deg=new_yaw,
        )
        self._sync_gps_from_pose()

    def send_local_position(
        self,
        x_east: float,
        y_north: float,
        z_up: float,
        yaw_deg: Optional[float] = None,
        ignore_yaw: bool = True,
    ) -> None:
        self.local_cmd_log.append(
            {
                "t": self._sim_time,
                "x_east": x_east,
                "y_north": y_north,
                "z_up": z_up,
                "yaw_deg": yaw_deg,
                "ignore_yaw": ignore_yaw,
            }
        )
        dt = 0.05
        d_east = float(x_east) - self._pose.x
        d_north = float(y_north) - self._pose.y
        dist = math.hypot(d_east, d_north)
        max_step = self.cruise_speed_mps * dt
        if dist > 1e-6:
            scale = min(1.0, max_step / dist)
            step_e = d_east * scale
            step_n = d_north * scale
        else:
            step_e, step_n = 0.0, 0.0

        dz = float(z_up) - self._pose.z
        max_z = self.climb_speed_mps * dt
        step_z = math.copysign(min(abs(dz), max_z), dz) if abs(dz) > 1e-6 else 0.0

        new_yaw = self._pose.yaw_deg
        if not ignore_yaw and yaw_deg is not None:
            new_yaw = wrap_angle_360(yaw_deg)

        self._pose = Pose(
            x=self._pose.x + step_e,
            y=self._pose.y + step_n,
            z=max(0.0, self._pose.z + step_z),
            yaw_deg=new_yaw,
        )
        self._sync_gps_from_pose()

    def send_global_position(
        self,
        lat: float,
        lon: float,
        alt: float,
        yaw_deg: Optional[float] = None,
        ignore_yaw: bool = True,
    ) -> None:
        self.global_cmd_log.append(
            {
                "t": self._sim_time,
                "lat": lat,
                "lon": lon,
                "alt": alt,
                "yaw_deg": yaw_deg,
                "ignore_yaw": ignore_yaw,
            }
        )
        dt = 0.05
        d_north, d_east = gps_delta_meters(self._gps.lat, self._gps.lon, lat, lon)
        dist = math.hypot(d_north, d_east)
        max_step = self.cruise_speed_mps * dt
        if dist > 1e-6:
            scale = min(1.0, max_step / dist)
            step_e = d_east * scale
            step_n = d_north * scale
        else:
            step_e, step_n = 0.0, 0.0

        dz = float(alt) - self._pose.z
        max_z = self.climb_speed_mps * dt
        step_z = math.copysign(min(abs(dz), max_z), dz) if abs(dz) > 1e-6 else 0.0

        new_yaw = self._pose.yaw_deg
        if not ignore_yaw and yaw_deg is not None:
            new_yaw = wrap_angle_360(yaw_deg)

        self._pose = Pose(
            x=self._pose.x + step_e,
            y=self._pose.y + step_n,
            z=max(0.0, self._pose.z + step_z),
            yaw_deg=new_yaw,
        )
        self._sync_gps_from_pose()

    def send_yaw(
        self,
        angle_deg: float,
        relative: bool = False,
        yaw_rate_deg_s: float = 40.0,
        direction: Optional[int] = None,
    ) -> None:
        self.yaw_cmd_log.append(
            {
                "t": self._sim_time,
                "angle_deg": angle_deg,
                "relative": relative,
                "yaw_rate": yaw_rate_deg_s,
                "direction": direction,
            }
        )
        self._yaw_rate_deg_s = max(10.0, float(yaw_rate_deg_s))
        if relative:
            sign = 1.0 if direction is None or direction >= 0 else -1.0
            delta = angle_deg if direction is None else abs(angle_deg) * sign
            self._target_yaw_deg = wrap_angle_360(self._pose.yaw_deg + delta)
        else:
            self._target_yaw_deg = wrap_angle_360(angle_deg)

    def send_landing_target(
        self,
        forward_m: float,
        right_m: float,
        distance_m: float,
    ) -> None:
        self.landing_target_log.append(
            {
                "t": self._sim_time,
                "forward_m": forward_m,
                "right_m": right_m,
                "distance_m": distance_m,
            }
        )

    def trigger_servo(self, channel: int, pwm: float) -> bool:
        self.servo_log.append((int(channel), float(pwm), self._sim_time))
        return True
