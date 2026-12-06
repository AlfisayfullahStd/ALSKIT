"""Direct ArduPilot MAVLink flight backend via pymavlink (no ROS2/MAVROS required)."""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Optional, Tuple

from alskit.core.exceptions import BackendNotAvailableError
from alskit.core.geo import wrap_angle_360
from alskit.core.types import (
    BatteryStatus,
    DroneState,
    GPS,
    GPSHealth,
    Pose,
    VisionObservation,
)
from alskit.flight.backends.base import FlightBackend

COPTER_MODE_NAMES = {
    0: "STABILIZE",
    2: "ALT_HOLD",
    3: "AUTO",
    4: "GUIDED",
    5: "LOITER",
    6: "RTL",
    9: "LAND",
    16: "POSHOLD",
    20: "GUIDED_NOGPS",
}


def body_to_mavlink_frd(
    forward: float, right: float, up: float
) -> Tuple[float, float, float]:
    """Convert intuitive body velocity (+forward, +right, +up) to ArduPilot MAV_FRAME_BODY_OFFSET_NED (FRD: +fwd, +right, +down)."""
    return (float(forward), float(right), -float(up))


def enu_to_mavlink_ned(
    east: float, north: float, up: float
) -> Tuple[float, float, float]:
    """Convert local ENU position (+east, +north, +up) to MAV_FRAME_LOCAL_NED (+north, +east, +down)."""
    return (float(north), float(east), -float(up))


class MavlinkBackend(FlightBackend):
    """FlightBackend speaking direct MAVLink to ArduPilot over UDP, TCP, or serial."""

    def __init__(
        self,
        connection: str = "udp:127.0.0.1:14550",
        baud: int = 57600,
        source_system: int = 255,
    ):
        self.connection_str = connection
        self.baud = int(baud)
        self.source_system = int(source_system)

        self._mavutil: Any = None
        self._conn: Any = None
        self._running = False
        self._rx_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._tx_lock = threading.Lock()

        self._state = DroneState()
        self._pose: Optional[Pose] = None
        self._gps: Optional[GPS] = None
        self._gps_health: Optional[GPSHealth] = None
        self._battery: Optional[BatteryStatus] = None
        self._rangefinder: Optional[float] = None
        self._vision: Optional[VisionObservation] = None
        self._params: dict[str, float] = {}

    def connect(self) -> None:
        if self._conn is not None:
            return
        try:
            from pymavlink import mavutil  # type: ignore
        except ImportError as exc:
            raise BackendNotAvailableError(
                "pymavlink is required for MavlinkBackend. Install with: pip install alskit[mavlink]"
            ) from exc

        self._mavutil = mavutil
        self._conn = mavutil.mavlink_connection(
            self.connection_str,
            baud=self.baud,
            source_system=self.source_system,
        )
        self._conn.wait_heartbeat(timeout=10)
        self._running = True
        self._rx_thread = threading.Thread(target=self._rx_loop, daemon=True)
        self._rx_thread.start()

    def close(self) -> None:
        self._running = False
        if self._rx_thread is not None and self._rx_thread.is_alive():
            self._rx_thread.join(timeout=0.5)
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def _rx_loop(self) -> None:
        mavutil = self._mavutil
        while self._running and self._conn is not None:
            msg = self._conn.recv_match(blocking=True, timeout=0.2)
            if msg is None:
                continue
            mtype = msg.get_type()
            if mtype == "HEARTBEAT":
                armed = bool(msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
                mode = COPTER_MODE_NAMES.get(msg.custom_mode, str(msg.custom_mode))
                with self._lock:
                    self._state = DroneState(connected=True, armed=armed, mode=mode)
            elif mtype == "GLOBAL_POSITION_INT":
                with self._lock:
                    self._gps = GPS(
                        lat=msg.lat / 1e7,
                        lon=msg.lon / 1e7,
                        alt=msg.relative_alt / 1000.0,
                    )
            elif mtype == "GPS_RAW_INT":
                with self._lock:
                    self._gps_health = GPSHealth(
                        fix_type=int(msg.fix_type),
                        satellites=int(msg.satellites_visible),
                        hdop=float(msg.eph) / 100.0 if msg.eph != 65535 else 99.9,
                    )
            elif mtype == "SYS_STATUS":
                with self._lock:
                    self._battery = BatteryStatus(
                        voltage=float(msg.voltage_battery) / 1000.0,
                        current=float(msg.current_battery) / 100.0 if msg.current_battery >= 0 else 0.0,
                        remaining_pct=float(msg.battery_remaining) if msg.battery_remaining >= 0 else 100.0,
                    )
            elif mtype == "DISTANCE_SENSOR":
                with self._lock:
                    self._rangefinder = float(msg.current_distance) / 100.0
            elif mtype == "RANGEFINDER":
                with self._lock:
                    self._rangefinder = float(msg.distance)
            elif mtype == "PARAM_VALUE":
                pid = msg.param_id.decode("utf-8", errors="ignore").rstrip("\x00") if isinstance(msg.param_id, bytes) else str(msg.param_id).rstrip("\x00")
                with self._lock:
                    self._params[pid] = float(msg.param_value)
            elif mtype == "LOCAL_POSITION_NED":
                with self._lock:
                    prev_yaw = self._pose.yaw_deg if self._pose else 0.0
                    self._pose = Pose(
                        x=float(msg.y),
                        y=float(msg.x),
                        z=float(-msg.z),
                        yaw_deg=prev_yaw,
                    )
            elif mtype == "ATTITUDE":
                yaw_deg = wrap_angle_360(math.degrees(msg.yaw))
                with self._lock:
                    if self._pose is not None:
                        self._pose = Pose(
                            x=self._pose.x,
                            y=self._pose.y,
                            z=self._pose.z,
                            yaw_deg=yaw_deg,
                        )

    def inject_vision(self, obs: VisionObservation) -> None:
        """Push an in-process VisionObservation directly (for zero-ROS single-script setups)."""
        with self._lock:
            self._vision = obs

    def get_state(self) -> DroneState:
        with self._lock:
            return self._state

    def get_pose(self) -> Optional[Pose]:
        with self._lock:
            return self._pose

    def get_gps(self) -> Optional[GPS]:
        with self._lock:
            return self._gps

    def get_vision(self) -> Optional[VisionObservation]:
        with self._lock:
            return self._vision

    def get_rangefinder(self) -> Optional[float]:
        with self._lock:
            return self._rangefinder

    def get_battery(self) -> Optional[BatteryStatus]:
        with self._lock:
            return self._battery

    def get_gps_health(self) -> Optional[GPSHealth]:
        with self._lock:
            return self._gps_health

    def get_param(self, name: str) -> Optional[float]:
        key = str(name)
        with self._lock:
            self._params.pop(key, None)
        with self._tx_lock:
            self._conn.mav.param_request_read_send(
                self._conn.target_system,
                self._conn.target_component,
                key.encode("utf-8"),
                -1,
            )
        deadline = time.time() + 2.0
        while time.time() < deadline:
            with self._lock:
                if key in self._params:
                    return self._params[key]
            time.sleep(0.05)
        return None

    def set_param(self, name: str, value: float) -> bool:
        key = str(name)
        with self._tx_lock:
            self._conn.mav.param_set_send(
                self._conn.target_system,
                self._conn.target_component,
                key.encode("utf-8"),
                float(value),
                self._mavutil.mavlink.MAV_PARAM_TYPE_REAL32,
            )
        return True

    def arm(self, value: bool = True) -> bool:
        with self._tx_lock:
            self._conn.mav.command_long_send(
                self._conn.target_system,
                self._conn.target_component,
                self._mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                0,
                1.0 if value else 0.0,
                0,
                0,
                0,
                0,
                0,
                0,
            )
        return True

    def set_mode(self, mode: str) -> bool:
        mode_map = self._conn.mode_mapping()
        mode_u = mode.upper()
        if mode_u not in mode_map:
            return False
        mode_id = mode_map[mode_u]
        with self._tx_lock:
            self._conn.set_mode(mode_id)
        return True

    def takeoff(self, altitude_m: float) -> bool:
        with self._tx_lock:
            self._conn.mav.command_long_send(
                self._conn.target_system,
                self._conn.target_component,
                self._mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                float(altitude_m),
            )
        return True

    def land(self) -> bool:
        return self.set_mode("LAND")

    def send_body_velocity(
        self,
        forward: float = 0.0,
        right: float = 0.0,
        up: float = 0.0,
        yaw_rate_deg_s: Optional[float] = None,
    ) -> None:
        vx, vy, vz = body_to_mavlink_frd(forward, right, up)
        mask = 0b0000111111000111
        if yaw_rate_deg_s is None:
            mask |= 1 << 11
            yr = 0.0
        else:
            yr = math.radians(float(yaw_rate_deg_s))
        with self._tx_lock:
            self._conn.mav.set_position_target_local_ned_send(
                int(time.time() * 1000) & 0xFFFFFFFF,
                self._conn.target_system,
                self._conn.target_component,
                self._mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED,
                mask,
                0,
                0,
                0,
                vx,
                vy,
                vz,
                0,
                0,
                0,
                0,
                yr,
            )

    def send_local_position(
        self,
        x_east: float,
        y_north: float,
        z_up: float,
        yaw_deg: Optional[float] = None,
        ignore_yaw: bool = True,
    ) -> None:
        pn, pe, pd = enu_to_mavlink_ned(x_east, y_north, z_up)
        mask = 0b0000111111111000
        if ignore_yaw or yaw_deg is None:
            mask |= 1 << 10
            yaw_rad = 0.0
        else:
            yaw_rad = math.radians(wrap_angle_360(yaw_deg))
        with self._tx_lock:
            self._conn.mav.set_position_target_local_ned_send(
                int(time.time() * 1000) & 0xFFFFFFFF,
                self._conn.target_system,
                self._conn.target_component,
                self._mavutil.mavlink.MAV_FRAME_LOCAL_NED,
                mask,
                pn,
                pe,
                pd,
                0,
                0,
                0,
                0,
                0,
                0,
                yaw_rad,
                0,
            )

    def send_global_position(
        self,
        lat: float,
        lon: float,
        alt: float,
        yaw_deg: Optional[float] = None,
        ignore_yaw: bool = True,
    ) -> None:
        mask = 0b0000111111111000
        if ignore_yaw or yaw_deg is None:
            mask |= 1 << 10
            yaw_rad = 0.0
        else:
            yaw_rad = math.radians(wrap_angle_360(yaw_deg))
        with self._tx_lock:
            self._conn.mav.set_position_target_global_int_send(
                int(time.time() * 1000) & 0xFFFFFFFF,
                self._conn.target_system,
                self._conn.target_component,
                self._mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
                mask,
                int(round(lat * 1e7)),
                int(round(lon * 1e7)),
                float(alt),
                0,
                0,
                0,
                0,
                0,
                0,
                yaw_rad,
                0,
            )

    def send_yaw(
        self,
        angle_deg: float,
        relative: bool = False,
        yaw_rate_deg_s: float = 40.0,
        direction: Optional[int] = None,
    ) -> None:
        dir_val = (1.0 if angle_deg >= 0 else -1.0) if direction is None else float(1 if direction >= 0 else -1)
        with self._tx_lock:
            self._conn.mav.command_long_send(
                self._conn.target_system,
                self._conn.target_component,
                self._mavutil.mavlink.MAV_CMD_CONDITION_YAW,
                0,
                float(abs(angle_deg) if relative else wrap_angle_360(angle_deg)),
                float(abs(yaw_rate_deg_s)),
                dir_val,
                1.0 if relative else 0.0,
                0,
                0,
                0,
            )

    def send_landing_target(
        self,
        forward_m: float,
        right_m: float,
        distance_m: float,
    ) -> None:
        d = max(float(distance_m), 0.1)
        angle_x = math.atan2(right_m, d)
        angle_y = math.atan2(forward_m, d)
        with self._tx_lock:
            self._conn.mav.landing_target_send(
                int(time.time() * 1e6),
                0,
                self._mavutil.mavlink.MAV_FRAME_BODY_FRD,
                angle_x,
                angle_y,
                d,
                0.0,
                0.0,
            )

    def trigger_servo(self, channel: int, pwm: float) -> bool:
        with self._tx_lock:
            self._conn.mav.command_long_send(
                self._conn.target_system,
                self._conn.target_component,
                self._mavutil.mavlink.MAV_CMD_DO_SET_SERVO,
                0,
                float(channel),
                float(pwm),
                0,
                0,
                0,
                0,
                0,
            )
        return True
