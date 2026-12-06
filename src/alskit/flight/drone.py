"""High-level ergonomic Drone API hiding ArduPilot/MAVROS/MAVLink boilerplate."""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from alskit.core.config import load_config
from alskit.core.exceptions import MissionTimeoutError
from alskit.core.geo import (
    bearing_deg,
    body_to_enu,
    gps_delta_meters,
    haversine_distance,
    wrap_angle_180,
    wrap_angle_360,
)
from alskit.core.recorder import TelemetryRecorder
from alskit.core.types import (
    BatteryStatus,
    CenterResult,
    DroneState,
    GPS,
    GPSHealth,
    Pose,
    VisionObservation,
)
from alskit.flight.backends.base import FlightBackend
from alskit.flight.backends.mavlink import MavlinkBackend
from alskit.flight.backends.mavros import MavrosBackend
from alskit.flight.backends.mock import MockBackend
from alskit.flight.controllers import VisionCenteringConfig, VisionCenteringController
from alskit.flight.mission import Waypoint, waypoints_from_matrix
from alskit.flight.safety import (
    DEFAULT_OVERRIDE_MODES,
    ManualOverrideGuard,
    SafetyLimits,
    SafetyMonitor,
)
from alskit.flight.search import generate_grid_offsets, generate_spiral_offsets
from alskit.flight.yaw import YawMode, YawSpec, parse_yaw_spec


def _build_backend(backend: str | FlightBackend, **kwargs: Any) -> FlightBackend:
    if isinstance(backend, FlightBackend):
        return backend
    name = str(backend).strip().lower()
    if name == "mavros":
        return MavrosBackend(**kwargs)
    if name == "mavlink":
        return MavlinkBackend(**kwargs)
    if name == "mock":
        return MockBackend(**kwargs)
    raise ValueError(f"Unknown backend '{backend}'. Choose 'mavros', 'mavlink', or 'mock'.")


class Drone:
    """Human-intuitive autonomous drone controller for ArduPilot (MAVROS, MAVLink, Mock)."""

    def __init__(
        self,
        backend: str | FlightBackend = "mavros",
        yaw_mode: YawMode | str = YawMode.AUTO,
        override_modes: Iterable[str] = DEFAULT_OVERRIDE_MODES,
        acceptance_radius: float = 0.40,
        alt_tolerance: float = 0.35,
        waypoint_timeout: float = 60.0,
        loop_hz: float = 10.0,
        vision_config: Optional[VisionCenteringConfig] = None,
        altitude_source: str = "auto",
        safety_limits: Optional[SafetyLimits] = None,
        log_path: Optional[str | Path] = None,
        auto_connect: bool = False,
        **backend_kwargs: Any,
    ):
        self.backend = _build_backend(backend, **backend_kwargs)
        self.yaw_mode = YawMode(yaw_mode.lower()) if isinstance(yaw_mode, str) else yaw_mode
        self.safety = ManualOverrideGuard(override_modes=override_modes)
        self.limits = safety_limits or SafetyLimits()
        self.safety_monitor = SafetyMonitor(override_guard=self.safety, limits=self.limits)

        self.acceptance_radius = float(acceptance_radius)
        self.alt_tolerance = float(alt_tolerance)
        self.waypoint_timeout = float(waypoint_timeout)
        self.loop_hz = float(loop_hz)
        self.vision_config = vision_config or VisionCenteringConfig()

        alt_src = altitude_source.strip().lower()
        if alt_src not in ("auto", "baro", "rangefinder"):
            raise ValueError("altitude_source must be 'auto', 'baro', or 'rangefinder'.")
        self.altitude_source = alt_src

        self.recorder: Optional[TelemetryRecorder] = (
            TelemetryRecorder(log_path) if log_path else None
        )

        self._shift_lat = 0.0
        self._shift_lon = 0.0
        self._home_gps: Optional[GPS] = None
        self._last_goto_target: Optional[tuple[float, float]] = None

        if auto_connect:
            self.connect()

    @classmethod
    def from_config(cls, source_cfg: str | Path | Mapping[str, Any]) -> "Drone":
        """Build a configured Drone instance from a YAML/JSON file or dict."""
        cfg = load_config(source_cfg)
        d_cfg = cfg.get("drone", cfg)
        safety_cfg = cfg.get("safety", d_cfg.get("safety", {}))
        vision_cfg = cfg.get("vision_centering", d_cfg.get("vision_centering", {}))
        b_kwargs = dict(d_cfg.get("backend_args", {}))

        limits = SafetyLimits(
            max_alt_m=safety_cfg.get("max_alt_m"),
            min_alt_m=float(safety_cfg.get("min_alt_m", 0.0)),
            max_radius_m=safety_cfg.get("max_radius_m"),
            min_battery_v=safety_cfg.get("min_battery_v"),
            min_battery_pct=safety_cfg.get("min_battery_pct"),
            low_battery_action=str(safety_cfg.get("low_battery_action", "RTL")),
            require_gps_fix=bool(safety_cfg.get("require_gps_fix", False)),
            min_satellites=int(safety_cfg.get("min_satellites", 6)),
            max_hdop=float(safety_cfg.get("max_hdop", 2.5)),
            check_link=bool(safety_cfg.get("check_link", False)),
        )
        vc = VisionCenteringConfig(**vision_cfg) if vision_cfg else None

        return cls(
            backend=d_cfg.get("backend", "mavros"),
            yaw_mode=d_cfg.get("yaw_mode", "auto"),
            acceptance_radius=float(d_cfg.get("acceptance_radius", 0.40)),
            alt_tolerance=float(d_cfg.get("alt_tolerance", 0.35)),
            waypoint_timeout=float(d_cfg.get("waypoint_timeout", 60.0)),
            loop_hz=float(d_cfg.get("loop_hz", 10.0)),
            altitude_source=str(d_cfg.get("altitude_source", "auto")),
            safety_limits=limits,
            vision_config=vc,
            log_path=d_cfg.get("log_path"),
            **b_kwargs,
        )

    # ------------------------------------------------------------------
    # Lifecycle & Context Manager
    # ------------------------------------------------------------------
    def connect(self) -> "Drone":
        self.backend.connect()
        if self._home_gps is None and self.gps is not None:
            self._home_gps = self.gps
        self._log_event("connect", {"mode": self.mode})
        return self

    def close(self) -> None:
        try:
            if self.backend.get_state().connected:
                self.brake()
        except Exception:
            pass
        try:
            self.backend.close()
        finally:
            if self.recorder is not None:
                self.recorder.close()

    def __enter__(self) -> "Drone":
        return self.connect()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _log_event(self, event: str, extra: Optional[Mapping[str, Any]] = None) -> None:
        if self.recorder is None:
            return
        p = self.pose
        g = self.gps
        payload: dict[str, Any] = {
            "mode": self.mode,
            "armed": self.is_armed,
            "alt_m": round(self.altitude, 3),
            "yaw_deg": round(self.yaw_deg, 2),
        }
        if p is not None:
            payload.update({"x_east": round(p.x, 3), "y_north": round(p.y, 3), "z_up": round(p.z, 3)})
        if g is not None:
            payload.update({"lat": g.lat, "lon": g.lon})
        if extra:
            payload.update(extra)
        self.recorder.log(event, payload, timestamp=self.backend.now())

    def _on_low_battery(self, action: str) -> None:
        self._log_event("low_battery_failsafe", {"action": action})
        if action in ("RTL", "LAND"):
            self.backend.set_mode(action)

    def _check_safety(self) -> None:
        self.safety_monitor.check_state(
            self.state,
            battery=self.battery,
            on_low_battery=self._on_low_battery,
        )

    # ------------------------------------------------------------------
    # Telemetry Properties
    # ------------------------------------------------------------------
    @property
    def state(self) -> DroneState:
        return self.backend.get_state()

    @property
    def pose(self) -> Optional[Pose]:
        return self.backend.get_pose()

    @property
    def gps(self) -> Optional[GPS]:
        return self.backend.get_gps()

    @property
    def rangefinder_m(self) -> Optional[float]:
        return self.backend.get_rangefinder()

    @property
    def battery(self) -> Optional[BatteryStatus]:
        return self.backend.get_battery()

    @property
    def gps_health(self) -> Optional[GPSHealth]:
        return self.backend.get_gps_health()

    @property
    def yaw_deg(self) -> float:
        p = self.pose
        return p.yaw_deg if p is not None else 0.0

    @property
    def altitude(self) -> float:
        rf = self.rangefinder_m
        if self.altitude_source == "rangefinder" and rf is not None:
            return rf
        if self.altitude_source == "auto" and rf is not None and 0.02 <= rf <= 10.0:
            return rf
        p = self.pose
        if p is not None:
            return p.z
        g = self.gps
        return g.alt if g is not None else 0.0

    @property
    def vision(self) -> Optional[VisionObservation]:
        return self.backend.get_vision()

    @property
    def is_armed(self) -> bool:
        return self.state.armed

    @property
    def mode(self) -> str:
        return self.state.mode

    # ------------------------------------------------------------------
    # ArduPilot Parameter Helpers
    # ------------------------------------------------------------------
    def get_param(self, name: str) -> Optional[float]:
        return self.backend.get_param(name)

    def set_param(self, name: str, value: float) -> bool:
        ok = self.backend.set_param(name, value)
        self._log_event("set_param", {"name": name, "value": value, "ok": ok})
        return ok

    # ------------------------------------------------------------------
    # Mode, Arming, Takeoff, Landing
    # ------------------------------------------------------------------
    def wait_guided(self, timeout: Optional[float] = None) -> None:
        """Block until the vehicle enters GUIDED or GUIDED_NOGPS mode."""
        t0 = self.backend.now()
        while True:
            if self.mode.upper() in ("GUIDED", "GUIDED_NOGPS"):
                return
            if timeout is not None and (self.backend.now() - t0) >= timeout:
                raise MissionTimeoutError("Timed out waiting for GUIDED mode.")
            self.backend.sleep(0.1)

    def set_mode(self, mode: str) -> bool:
        return self.backend.set_mode(mode)

    def arm(self, timeout: float = 5.0) -> bool:
        self.backend.arm(True)
        t0 = self.backend.now()
        while (self.backend.now() - t0) < timeout:
            if self.is_armed:
                return True
            self.backend.sleep(0.1)
        return self.is_armed

    def disarm(self) -> bool:
        return self.backend.arm(False)

    def takeoff(self, altitude_m: float = 1.2, timeout: float = 20.0) -> None:
        """Validate safety envelope, arm if needed, and climb to target relative altitude."""
        self.safety_monitor.validate_altitude(float(altitude_m))
        if self._home_gps is None and self.gps is not None:
            self._home_gps = self.gps
        if not self.is_armed:
            self.arm()
        self.backend.takeoff(float(altitude_m))
        self._log_event("takeoff", {"target_alt_m": altitude_m})
        t0 = self.backend.now()
        while (self.backend.now() - t0) < timeout:
            self._check_safety()
            if self.altitude >= float(altitude_m) * 0.85:
                return
            self.backend.sleep(0.1)
        raise MissionTimeoutError(f"Takeoff to {altitude_m:.2f}m timed out.")

    def land(self, timeout: float = 30.0) -> None:
        """Switch to LAND and wait until disarmed."""
        self._log_event("land")
        self.backend.land()
        t0 = self.backend.now()
        while (self.backend.now() - t0) < timeout:
            if not self.is_armed:
                return
            self.backend.sleep(0.2)

    # ------------------------------------------------------------------
    # Intuitive Body-Frame Motion (+forward, +right, +up)
    # ------------------------------------------------------------------
    def brake(self) -> None:
        self.backend.send_body_velocity(0.0, 0.0, 0.0)

    def hover(self, seconds: float = 1.0) -> None:
        """Hold zero body velocity continuously for `seconds`."""
        t0 = self.backend.now()
        period = 1.0 / max(self.loop_hz, 1.0)
        while (self.backend.now() - t0) < seconds:
            self._check_safety()
            self.backend.send_body_velocity(0.0, 0.0, 0.0)
            self.backend.sleep(period)

    def velocity(
        self,
        forward: float = 0.0,
        right: float = 0.0,
        up: float = 0.0,
        duration: float = 1.0,
        yaw_rate_deg_s: Optional[float] = None,
    ) -> None:
        """Stream constant body velocity for `duration` seconds, then brake."""
        t0 = self.backend.now()
        period = 1.0 / max(self.loop_hz, 1.0)
        try:
            while (self.backend.now() - t0) < duration:
                self._check_safety()
                self.backend.send_body_velocity(
                    forward=forward, right=right, up=up, yaw_rate_deg_s=yaw_rate_deg_s
                )
                self.backend.sleep(period)
        finally:
            self.brake()

    def move(
        self,
        forward: float = 0.0,
        right: float = 0.0,
        up: float = 0.0,
        speed: float = 0.5,
        yaw: YawSpec = None,
        pos_tol: float = 0.15,
        timeout: float = 30.0,
    ) -> None:
        """Move relative to the drone's current heading (+forward, +right, +up in meters)."""
        dist_total = math.sqrt(forward**2 + right**2 + up**2)
        if dist_total < 1e-4:
            return

        mode, fixed_yaw = parse_yaw_spec(yaw, default_mode=self.yaw_mode)
        if fixed_yaw is not None:
            self.yaw(fixed_yaw, wait=True)
        elif mode == YawMode.AUTO and (abs(forward) > 0.1 or abs(right) > 0.1):
            move_bearing = wrap_angle_360(
                self.yaw_deg + math.degrees(math.atan2(right, forward))
            )
            if abs(wrap_angle_180(move_bearing - self.yaw_deg)) >= 6.0:
                self.yaw(move_bearing, wait=True)
                forward = math.hypot(forward, right)
                right = 0.0

        start_pose = self.pose
        if start_pose is None:
            dur = dist_total / max(float(speed), 0.1)
            scale = float(speed) / dist_total
            self.velocity(forward * scale, right * scale, up * scale, duration=dur)
            return

        d_east, d_north = body_to_enu(forward, right, start_pose.yaw_deg)
        target_x = start_pose.x + d_east
        target_y = start_pose.y + d_north
        target_z = max(0.1, start_pose.z + up)
        self.safety_monitor.validate_local_target(target_x, target_y, target_z)

        hold_heading = fixed_yaw if fixed_yaw is not None else start_pose.yaw_deg
        t0 = self.backend.now()
        period = 1.0 / max(self.loop_hz, 1.0)
        try:
            while (self.backend.now() - t0) < timeout:
                self._check_safety()
                curr = self.pose
                if curr is None:
                    self.backend.sleep(period)
                    continue

                ex = target_x - curr.x
                ey = target_y - curr.y
                ez = target_z - curr.z
                rem = math.sqrt(ex**2 + ey**2 + ez**2)
                if rem <= pos_tol:
                    self._log_event("move_done", {"forward": forward, "right": right, "up": up})
                    return

                psi = math.radians(curr.yaw_deg)
                rem_fwd = ex * math.sin(psi) + ey * math.cos(psi)
                rem_right = ex * math.cos(psi) - ey * math.sin(psi)

                gain = 1.2
                v_fwd = rem_fwd * gain
                v_right = rem_right * gain
                v_up = ez * gain
                v_norm = math.sqrt(v_fwd**2 + v_right**2 + v_up**2)
                if v_norm > speed and v_norm > 1e-6:
                    s = float(speed) / v_norm
                    v_fwd, v_right, v_up = v_fwd * s, v_right * s, v_up * s

                yaw_rate = None
                if mode == YawMode.LOCK:
                    yaw_err = wrap_angle_180(hold_heading - curr.yaw_deg)
                    if abs(yaw_err) > 2.0:
                        yaw_rate = float(max(-40.0, min(40.0, yaw_err * 1.5)))

                self.backend.send_body_velocity(
                    forward=v_fwd, right=v_right, up=v_up, yaw_rate_deg_s=yaw_rate
                )
                self.backend.sleep(period)
        finally:
            self.brake()

        raise MissionTimeoutError(f"move() timed out after {timeout:.1f}s.")

    def forward(self, meters: float, speed: float = 0.5, yaw: YawSpec = None) -> None:
        self.move(forward=float(meters), speed=speed, yaw=yaw)

    def backward(self, meters: float, speed: float = 0.5, yaw: YawSpec = YawMode.LOCK) -> None:
        self.move(forward=-float(meters), speed=speed, yaw=yaw)

    def right(self, meters: float, speed: float = 0.5, yaw: YawSpec = YawMode.LOCK) -> None:
        self.move(right=float(meters), speed=speed, yaw=yaw)

    def left(self, meters: float, speed: float = 0.5, yaw: YawSpec = YawMode.LOCK) -> None:
        self.move(right=-float(meters), speed=speed, yaw=yaw)

    def up(self, meters: float, speed: float = 0.4, yaw: YawSpec = YawMode.LOCK) -> None:
        self.move(up=float(meters), speed=speed, yaw=yaw)

    def down(self, meters: float, speed: float = 0.4, yaw: YawSpec = YawMode.LOCK) -> None:
        self.move(up=-float(meters), speed=speed, yaw=yaw)

    # ------------------------------------------------------------------
    # Yaw Control
    # ------------------------------------------------------------------
    def yaw(
        self,
        heading_deg: float,
        rate: float = 40.0,
        wait: bool = True,
        tol_deg: float = 5.0,
        timeout: float = 15.0,
    ) -> None:
        """Rotate to an absolute compass heading (0=North, 90=East, 180=South, 270=West)."""
        target = wrap_angle_360(heading_deg)
        diff = wrap_angle_180(target - self.yaw_deg)
        if abs(diff) < tol_deg:
            return
        direction = 1 if diff >= 0 else -1
        self.backend.send_yaw(target, relative=False, yaw_rate_deg_s=rate, direction=direction)
        if not wait:
            return
        t0 = self.backend.now()
        while (self.backend.now() - t0) < timeout:
            self._check_safety()
            if abs(wrap_angle_180(target - self.yaw_deg)) <= tol_deg:
                return
            self.backend.sleep(0.05)

    def yaw_rel(
        self,
        delta_deg: float,
        rate: float = 40.0,
        wait: bool = True,
        tol_deg: float = 5.0,
        timeout: float = 15.0,
    ) -> None:
        """Rotate relative to current heading (+ clockwise/right, - counter-clockwise/left)."""
        if abs(delta_deg) < tol_deg:
            return
        target = wrap_angle_360(self.yaw_deg + delta_deg)
        direction = 1 if delta_deg >= 0 else -1
        self.backend.send_yaw(
            abs(delta_deg), relative=True, yaw_rate_deg_s=rate, direction=direction
        )
        if not wait:
            return
        t0 = self.backend.now()
        while (self.backend.now() - t0) < timeout:
            self._check_safety()
            if abs(wrap_angle_180(target - self.yaw_deg)) <= tol_deg:
                return
            self.backend.sleep(0.05)

    # ------------------------------------------------------------------
    # Local Indoor Navigation (Non-GPS ENU)
    # ------------------------------------------------------------------
    def goto_local(
        self,
        x_east: float,
        y_north: float,
        z_up: float,
        yaw: YawSpec = None,
        radius: Optional[float] = None,
        alt_tol: Optional[float] = None,
        timeout: Optional[float] = None,
    ) -> None:
        """Fly to a local ENU coordinate `(x_east, y_north, z_up)` meters (for indoor/VIO/OptFlow)."""
        self.safety_monitor.validate_local_target(float(x_east), float(y_north), float(z_up))
        r_tol = self.acceptance_radius if radius is None else float(radius)
        z_tol = self.alt_tolerance if alt_tol is None else float(alt_tol)
        max_t = self.waypoint_timeout if timeout is None else float(timeout)
        mode, fixed_yaw = parse_yaw_spec(yaw, default_mode=self.yaw_mode)

        while self.pose is None:
            self._check_safety()
            self.backend.sleep(0.1)

        hold_heading = fixed_yaw if fixed_yaw is not None else self.yaw_deg
        if mode == YawMode.AUTO:
            p = self.pose
            dx, dy = float(x_east) - p.x, float(y_north) - p.y
            if math.hypot(dx, dy) > 0.5:
                desired_bearing = wrap_angle_360(math.degrees(math.atan2(dx, dy)))
                if abs(wrap_angle_180(desired_bearing - self.yaw_deg)) >= 6.0:
                    self.yaw(desired_bearing, wait=False)

        t0 = self.backend.now()
        period = 1.0 / max(self.loop_hz, 1.0)
        while (self.backend.now() - t0) < max_t:
            self._check_safety()
            p = self.pose
            if p is None:
                self.backend.sleep(period)
                continue

            if mode == YawMode.LOCK:
                self.backend.send_local_position(
                    x_east, y_north, z_up, yaw_deg=hold_heading, ignore_yaw=False
                )
            else:
                self.backend.send_local_position(x_east, y_north, z_up, ignore_yaw=True)

            dist = math.hypot(p.x - float(x_east), p.y - float(y_north))
            alt_err = abs(self.altitude - float(z_up))
            if dist <= r_tol and alt_err <= z_tol:
                self._log_event("goto_local_done", {"x": x_east, "y": y_north, "z": z_up})
                return
            self.backend.sleep(period)

        raise MissionTimeoutError(
            f"goto_local({x_east:.2f}, {y_north:.2f}, {z_up:.2f}) timed out after {max_t:.1f}s."
        )

    # ------------------------------------------------------------------
    # GPS Navigation & Shift Calibration
    # ------------------------------------------------------------------
    def lock_home(
        self, ref_lat: float, ref_lon: float, samples: int = 15
    ) -> tuple[float, float]:
        """Measure averaged ground GPS and store reference shift for subsequent goto() calls."""
        self.safety_monitor.check_gps_health(self.gps_health)
        while self.gps is None:
            self._check_safety()
            self.backend.sleep(0.1)

        lats, lons = [], []
        for _ in range(max(1, int(samples))):
            g = self.gps
            if g is not None:
                lats.append(g.lat)
                lons.append(g.lon)
            self.backend.sleep(0.05)

        avg_lat = sum(lats) / len(lats)
        avg_lon = sum(lons) / len(lons)
        self._home_gps = GPS(lat=avg_lat, lon=avg_lon, alt=self.altitude)
        self._shift_lat = avg_lat - float(ref_lat)
        self._shift_lon = avg_lon - float(ref_lon)
        self._log_event("lock_home", {"shift_lat": self._shift_lat, "shift_lon": self._shift_lon})
        return (self._shift_lat, self._shift_lon)

    def reset_shift(self) -> None:
        self._shift_lat = 0.0
        self._shift_lon = 0.0

    def goto(
        self,
        lat: float,
        lon: float,
        alt: float,
        yaw: YawSpec = None,
        radius: Optional[float] = None,
        alt_tol: Optional[float] = None,
        timeout: Optional[float] = None,
        use_shift: bool = True,
    ) -> None:
        """Fly to a 3D GPS coordinate with safety geofence and clean YawMode handling."""
        target_lat = float(lat) + (self._shift_lat if use_shift else 0.0)
        target_lon = float(lon) + (self._shift_lon if use_shift else 0.0)
        target_alt = float(alt)

        self.safety_monitor.check_gps_health(self.gps_health)
        self.safety_monitor.validate_gps_target(
            target_lat, target_lon, target_alt, self._home_gps
        )

        self._last_goto_target = (target_lat, target_lon)
        r_tol = self.acceptance_radius if radius is None else float(radius)
        z_tol = self.alt_tolerance if alt_tol is None else float(alt_tol)
        max_t = self.waypoint_timeout if timeout is None else float(timeout)

        mode, fixed_yaw = parse_yaw_spec(yaw, default_mode=self.yaw_mode)

        while self.gps is None:
            self._check_safety()
            self.backend.sleep(0.1)

        if self._home_gps is None:
            self._home_gps = self.gps

        hold_heading = fixed_yaw if fixed_yaw is not None else self.yaw_deg
        if mode == YawMode.AUTO:
            g = self.gps
            if haversine_distance(g.lat, g.lon, target_lat, target_lon) > 0.5:
                desired_bearing = bearing_deg(g.lat, g.lon, target_lat, target_lon)
                if abs(wrap_angle_180(desired_bearing - self.yaw_deg)) >= 6.0:
                    self.yaw(desired_bearing, wait=False)

        t0 = self.backend.now()
        period = 1.0 / max(self.loop_hz, 1.0)
        while (self.backend.now() - t0) < max_t:
            self._check_safety()
            g = self.gps
            if g is None:
                self.backend.sleep(period)
                continue

            if mode == YawMode.ARDUPILOT:
                self.backend.send_global_position(
                    target_lat, target_lon, target_alt, ignore_yaw=True
                )
            elif mode == YawMode.LOCK:
                self.backend.send_global_position(
                    target_lat,
                    target_lon,
                    target_alt,
                    yaw_deg=hold_heading,
                    ignore_yaw=False,
                )
            else:
                self.backend.send_global_position(
                    target_lat, target_lon, target_alt, ignore_yaw=True
                )

            dist = haversine_distance(g.lat, g.lon, target_lat, target_lon)
            alt_err = abs(self.altitude - target_alt)
            if dist <= r_tol and alt_err <= z_tol:
                self._log_event("goto_done", {"lat": target_lat, "lon": target_lon, "alt": target_alt})
                return

            self.backend.sleep(period)

        raise MissionTimeoutError(
            f"goto({target_lat:.7f}, {target_lon:.7f}, {target_alt:.2f}) timed out after {max_t:.1f}s."
        )

    # ------------------------------------------------------------------
    # Search Patterns, Vision Centering, Precision Landing & Servo
    # ------------------------------------------------------------------
    def _run_search_offsets(
        self,
        offsets: Sequence[tuple[float, float]],
        speed: float,
        stop_on_detect: bool,
        yaw: YawSpec,
        timeout: float,
    ) -> bool:
        start_pose = self.pose
        if start_pose is None:
            return False

        mode, fixed_yaw = parse_yaw_spec(yaw, default_mode=YawMode.LOCK)
        hold_heading = fixed_yaw if fixed_yaw is not None else start_pose.yaw_deg
        if fixed_yaw is not None:
            self.yaw(fixed_yaw, wait=True)

        t0 = self.backend.now()
        period = 1.0 / max(self.loop_hz, 1.0)
        try:
            for fwd_off, right_off in offsets:
                d_east, d_north = body_to_enu(fwd_off, right_off, start_pose.yaw_deg)
                tx = start_pose.x + d_east
                ty = start_pose.y + d_north
                self.safety_monitor.validate_local_target(tx, ty, start_pose.z)

                while (self.backend.now() - t0) < timeout:
                    self._check_safety()
                    obs = self.vision
                    if stop_on_detect and obs is not None and obs.detected:
                        self.brake()
                        self._log_event("search_found", {"label": obs.label})
                        return True

                    curr = self.pose
                    if curr is None:
                        self.backend.sleep(period)
                        continue
                    ex, ey = tx - curr.x, ty - curr.y
                    if math.hypot(ex, ey) <= 0.25:
                        break

                    psi = math.radians(curr.yaw_deg)
                    rem_fwd = ex * math.sin(psi) + ey * math.cos(psi)
                    rem_right = ex * math.cos(psi) - ey * math.sin(psi)
                    v_fwd = rem_fwd * 1.2
                    v_right = rem_right * 1.2
                    v_norm = math.hypot(v_fwd, v_right)
                    if v_norm > speed and v_norm > 1e-6:
                        s = float(speed) / v_norm
                        v_fwd, v_right = v_fwd * s, v_right * s

                    yaw_rate = None
                    if mode == YawMode.LOCK:
                        y_err = wrap_angle_180(hold_heading - curr.yaw_deg)
                        if abs(y_err) > 2.0:
                            yaw_rate = float(max(-40.0, min(40.0, y_err * 1.5)))
                    self.backend.send_body_velocity(
                        forward=v_fwd, right=v_right, up=0.0, yaw_rate_deg_s=yaw_rate
                    )
                    self.backend.sleep(period)
                if (self.backend.now() - t0) >= timeout:
                    break
        finally:
            self.brake()
        return False

    def search_spiral(
        self,
        max_radius: float = 5.0,
        step: float = 1.0,
        speed: float = 0.6,
        stop_on_detect: bool = True,
        yaw: YawSpec = YawMode.LOCK,
        timeout: float = 60.0,
    ) -> bool:
        """Fly an expanding square spiral around current position; returns True if target detected."""
        offsets = generate_spiral_offsets(max_radius=max_radius, step=step)
        return self._run_search_offsets(offsets, speed=speed, stop_on_detect=stop_on_detect, yaw=yaw, timeout=timeout)

    def search_grid(
        self,
        width: float = 6.0,
        height: float = 6.0,
        spacing: float = 1.5,
        speed: float = 0.6,
        stop_on_detect: bool = True,
        yaw: YawSpec = YawMode.LOCK,
        timeout: float = 90.0,
    ) -> bool:
        """Fly a lawnmower grid centered at current position; returns True if target detected."""
        offsets = generate_grid_offsets(width=width, height=height, spacing=spacing)
        return self._run_search_offsets(offsets, speed=speed, stop_on_detect=stop_on_detect, yaw=yaw, timeout=timeout)

    def center_target(
        self,
        tol: Optional[float] = None,
        hold_sec: Optional[float] = None,
        timeout: Optional[float] = None,
        climb_max: Optional[float] = None,
        stabilize_sec: float = 0.0,
        apply_drift: bool = True,
        config: Optional[VisionCenteringConfig] = None,
    ) -> CenterResult:
        """Run closed-loop visual centering and optionally shift future waypoints by measured drift."""
        if stabilize_sec > 0:
            self.hover(stabilize_sec)

        cfg = config or self.vision_config
        overrides: dict[str, Any] = {}
        if tol is not None:
            overrides["hold_tol_m"] = float(tol)
        if hold_sec is not None:
            overrides["hold_req_sec"] = float(hold_sec)
        if timeout is not None:
            overrides["timeout_sec"] = float(timeout)
        if climb_max is not None:
            overrides["climb_max_m"] = float(climb_max)
        if overrides:
            cfg = replace(cfg, **overrides)

        ctrl = VisionCenteringController(self.backend, self.safety, cfg)
        result = ctrl.run(initial_alt=self.altitude, override=cfg)

        drift_m = 0.0
        if apply_drift and result.gps is not None and self._last_goto_target is not None:
            t_lat, t_lon = self._last_goto_target
            d_lat = result.gps.lat - t_lat
            d_lon = result.gps.lon - t_lon
            d_north, d_east = gps_delta_meters(t_lat, t_lon, result.gps.lat, result.gps.lon)
            drift_m = math.hypot(d_north, d_east)
            self._shift_lat += d_lat
            self._shift_lon += d_lon

        final_res = CenterResult(
            locked=result.locked,
            gps=result.gps,
            err_forward_m=result.err_forward_m,
            err_right_m=result.err_right_m,
            drift_m=drift_m,
            elapsed_s=result.elapsed_s,
        )
        self._log_event(
            "center_target",
            {
                "locked": final_res.locked,
                "err_fwd": final_res.err_forward_m,
                "err_right": final_res.err_right_m,
                "drift_m": final_res.drift_m,
            },
        )
        return final_res

    def land_on_target(
        self,
        stages: Sequence[float] = (2.5, 1.2, 0.5),
        tol_stages: Optional[Sequence[float]] = None,
        hold_sec: float = 0.5,
        use_mavlink_plnd: bool = False,
        climb_max: float = 1.5,
        descend_speed: float = 0.4,
    ) -> CenterResult:
        """Multi-stage precision landing: descend step-by-step while centering, then LAND."""
        tols = list(tol_stages) if tol_stages is not None else [0.20, 0.12, 0.06]
        last_res = CenterResult(False, self.gps, 0.0, 0.0, 0.0, 0.0)

        for idx, alt_stage in enumerate(stages):
            self._check_safety()
            curr_alt = self.altitude
            if curr_alt > alt_stage + 0.15:
                self.down(curr_alt - float(alt_stage), speed=descend_speed)
            tol = tols[min(idx, len(tols) - 1)]
            last_res = self.center_target(
                tol=tol, hold_sec=hold_sec, climb_max=climb_max, apply_drift=False
            )
            if use_mavlink_plnd:
                obs = self.vision
                if obs is not None and obs.detected:
                    self.backend.send_landing_target(
                        obs.forward_m, obs.right_m, max(self.altitude, 0.1)
                    )

        self.land()
        return last_res

    def servo(
        self,
        ch: int = 5,
        pwm: float = 1900.0,
        settle_before: float = 0.0,
        settle_after: float = 0.0,
    ) -> bool:
        """Trigger payload servo on AUX channel `ch` with PWM value."""
        if settle_before > 0:
            self.backend.sleep(settle_before)
        ok = self.backend.trigger_servo(int(ch), float(pwm))
        self._log_event("servo", {"ch": ch, "pwm": pwm, "ok": ok})
        if settle_after > 0:
            self.backend.sleep(settle_after)
        return ok

    # ------------------------------------------------------------------
    # Waypoint Mission Runner
    # ------------------------------------------------------------------
    def run_waypoints(
        self,
        waypoints: Sequence[Waypoint] | Sequence[Sequence[Any]],
        lock_first_as_home: bool = False,
        land_at_end: bool = False,
    ) -> list[CenterResult]:
        """Execute a list of Waypoints (or legacy WAYPOINT_MATRIX rows)."""
        items = list(waypoints)
        if not items:
            return []

        if not isinstance(items[0], Waypoint):
            parsed = waypoints_from_matrix(items)
        else:
            parsed = list(items)  # type: ignore[arg-type]

        if lock_first_as_home:
            self.lock_home(parsed[0].lat, parsed[0].lon)
            parsed = parsed[1:]

        center_results: list[CenterResult] = []
        for wp in parsed:
            self._check_safety()
            self.goto(wp.lat, wp.lon, wp.alt, yaw=wp.yaw)
            if wp.vision:
                res = self.center_target(
                    tol=wp.vision_tol,
                    timeout=wp.vision_timeout,
                    climb_max=wp.vision_climb_max,
                    stabilize_sec=wp.stabilize_sec,
                    apply_drift=wp.apply_drift,
                )
                center_results.append(res)
            if wp.servo:
                self.servo(
                    ch=wp.servo_ch,
                    pwm=wp.servo_pwm,
                    settle_before=0.5,
                    settle_after=1.0,
                )

        if land_at_end:
            self.land()
        return center_results
