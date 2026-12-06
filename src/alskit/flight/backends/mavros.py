"""ROS2 / MAVROS flight backend with intuitive body-frame translation."""

from __future__ import annotations

import json
import math
import threading
import time
from typing import Any, Optional, Tuple

from alskit.core.exceptions import BackendNotAvailableError
from alskit.core.geo import compass_yaw_deg_to_enu_rad, quat_to_compass_yaw_deg
from alskit.core.types import (
    BatteryStatus,
    DroneState,
    GPS,
    GPSHealth,
    Pose,
    VisionObservation,
)
from alskit.flight.backends.base import FlightBackend


def body_to_mavros_flu(
    forward: float, right: float, up: float
) -> Tuple[float, float, float]:
    """Convert intuitive body velocity (+forward, +right, +up) to MAVROS BODY_NED (actually FLU: +fwd, +left, +up)."""
    return (float(forward), -float(right), float(up))


class MavrosBackend(FlightBackend):
    """FlightBackend communicating with ArduPilot over ROS2 MAVROS topics and services."""

    def __init__(
        self,
        node_name: str = "alskit_drone",
        namespace: str = "/mavros",
        vision_topic: str = "/drone/detections",
        rangefinder_topic: str = "/mavros/distance_sensor/hrlv_ez4_pub",
        battery_topic: str = "/mavros/battery",
    ):
        self.node_name = node_name
        self.namespace = namespace.rstrip("/")
        self.vision_topic = vision_topic
        self.rangefinder_topic = rangefinder_topic
        self.battery_topic = battery_topic

        self._rclpy: Any = None
        self._node: Any = None
        self._executor: Any = None
        self._spin_thread: Optional[threading.Thread] = None
        self._owns_rclpy = False

        self._PositionTarget: Any = None
        self._GlobalPositionTarget: Any = None
        self._LandingTarget: Any = None
        self._CommandBool: Any = None
        self._SetMode: Any = None
        self._CommandTOL: Any = None
        self._CommandLong: Any = None
        self._ParamGet: Any = None
        self._ParamSet: Any = None
        self._ParamValue: Any = None

        self._global_pub: Any = None
        self._vel_pub: Any = None
        self._plnd_pub: Any = None
        self._arm_client: Any = None
        self._mode_client: Any = None
        self._takeoff_client: Any = None
        self._cmd_client: Any = None
        self._param_get_client: Any = None
        self._param_set_client: Any = None

        self._lock = threading.Lock()
        self._state = DroneState()
        self._pose: Optional[Pose] = None
        self._gps: Optional[GPS] = None
        self._gps_health: Optional[GPSHealth] = None
        self._battery: Optional[BatteryStatus] = None
        self._rangefinder: Optional[float] = None
        self._vision: Optional[VisionObservation] = None

    def connect(self) -> None:
        if self._node is not None:
            return
        try:
            import rclpy  # type: ignore
            from rclpy.executors import MultiThreadedExecutor  # type: ignore
            from rclpy.node import Node  # type: ignore
            from rclpy.qos import (  # type: ignore
                DurabilityPolicy,
                HistoryPolicy,
                QoSProfile,
                ReliabilityPolicy,
                qos_profile_sensor_data,
            )
            from geometry_msgs.msg import PoseStamped  # type: ignore
            from mavros_msgs.msg import GlobalPositionTarget, PositionTarget, State  # type: ignore
            from mavros_msgs.srv import CommandBool, CommandLong, CommandTOL, SetMode  # type: ignore
            from sensor_msgs.msg import BatteryState, NavSatFix, Range  # type: ignore
            from std_msgs.msg import String  # type: ignore
        except ImportError as exc:
            raise BackendNotAvailableError(
                "ROS2 (rclpy, mavros_msgs, geometry_msgs, sensor_msgs, std_msgs) is required for MavrosBackend. "
                "Source your ROS2 workspace first, or use backend='mavlink' / backend='mock'."
            ) from exc

        self._rclpy = rclpy
        self._PositionTarget = PositionTarget
        self._GlobalPositionTarget = GlobalPositionTarget
        self._CommandBool = CommandBool
        self._SetMode = SetMode
        self._CommandTOL = CommandTOL
        self._CommandLong = CommandLong

        try:
            from mavros_msgs.msg import LandingTarget, ParamValue  # type: ignore
            from mavros_msgs.srv import ParamGet, ParamSet  # type: ignore

            self._LandingTarget = LandingTarget
            self._ParamValue = ParamValue
            self._ParamGet = ParamGet
            self._ParamSet = ParamSet
        except ImportError:
            pass

        if not rclpy.ok():
            rclpy.init()
            self._owns_rclpy = True

        node = Node(self.node_name)
        self._node = node

        qos_mavros = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        qos_vision = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        ns = self.namespace
        self._global_pub = node.create_publisher(
            GlobalPositionTarget, f"{ns}/setpoint_raw/global", 10
        )
        self._vel_pub = node.create_publisher(
            PositionTarget, f"{ns}/setpoint_raw/local", qos_profile_sensor_data
        )
        if self._LandingTarget is not None:
            self._plnd_pub = node.create_publisher(
                self._LandingTarget, f"{ns}/landing_target/raw", 10
            )

        node.create_subscription(State, f"{ns}/state", self._on_state, qos_mavros)
        node.create_subscription(
            PoseStamped, f"{ns}/local_position/pose", self._on_pose, qos_profile_sensor_data
        )
        node.create_subscription(
            NavSatFix, f"{ns}/global_position/global", self._on_gps, qos_mavros
        )
        node.create_subscription(
            BatteryState, self.battery_topic, self._on_battery, qos_mavros
        )
        if self.rangefinder_topic:
            node.create_subscription(
                Range, self.rangefinder_topic, self._on_rangefinder, qos_profile_sensor_data
            )
        if self.vision_topic:
            node.create_subscription(
                String, self.vision_topic, self._on_vision, qos_vision
            )

        self._arm_client = node.create_client(CommandBool, f"{ns}/cmd/arming")
        self._mode_client = node.create_client(SetMode, f"{ns}/set_mode")
        self._takeoff_client = node.create_client(CommandTOL, f"{ns}/cmd/takeoff")
        self._cmd_client = node.create_client(CommandLong, f"{ns}/cmd/command")
        if self._ParamGet is not None and self._ParamSet is not None:
            self._param_get_client = node.create_client(self._ParamGet, f"{ns}/param/get")
            self._param_set_client = node.create_client(self._ParamSet, f"{ns}/param/set")

        self._executor = MultiThreadedExecutor()
        self._executor.add_node(node)
        self._spin_thread = threading.Thread(target=self._executor.spin, daemon=True)
        self._spin_thread.start()
        time.sleep(0.3)

    def close(self) -> None:
        if self._executor is not None:
            try:
                self._executor.shutdown()
            except Exception:
                pass
            self._executor = None
        if self._node is not None:
            try:
                self._node.destroy_node()
            except Exception:
                pass
            self._node = None
        if self._owns_rclpy and self._rclpy is not None and self._rclpy.ok():
            try:
                self._rclpy.shutdown()
            except Exception:
                pass
            self._owns_rclpy = False

    def now(self) -> float:
        if self._node is not None:
            return self._node.get_clock().now().nanoseconds / 1e9
        return time.time()

    def _on_state(self, msg: Any) -> None:
        with self._lock:
            self._state = DroneState(
                connected=bool(getattr(msg, "connected", True)),
                armed=bool(getattr(msg, "armed", False)),
                mode=str(getattr(msg, "mode", "UNKNOWN")),
            )

    def _on_pose(self, msg: Any) -> None:
        p = msg.pose.position
        q = msg.pose.orientation
        yaw_deg = quat_to_compass_yaw_deg(q.x, q.y, q.z, q.w)
        with self._lock:
            self._pose = Pose(x=float(p.x), y=float(p.y), z=float(p.z), yaw_deg=yaw_deg)

    def _on_gps(self, msg: Any) -> None:
        status_val = getattr(getattr(msg, "status", None), "status", -1)
        fix_type = 3 if status_val >= 0 else 0
        with self._lock:
            self._gps = GPS(
                lat=float(msg.latitude),
                lon=float(msg.longitude),
                alt=float(msg.altitude),
            )
            self._gps_health = GPSHealth(
                fix_type=fix_type,
                satellites=10 if fix_type >= 3 else 0,
                hdop=1.0 if fix_type >= 3 else 99.9,
            )

    def _on_battery(self, msg: Any) -> None:
        pct = float(getattr(msg, "percentage", 1.0)) * 100.0
        with self._lock:
            self._battery = BatteryStatus(
                voltage=float(getattr(msg, "voltage", 0.0)),
                current=float(getattr(msg, "current", 0.0)),
                remaining_pct=pct,
            )

    def _on_rangefinder(self, msg: Any) -> None:
        r = float(getattr(msg, "range", -1.0))
        if math.isfinite(r) and r >= 0.0:
            with self._lock:
                self._rangefinder = r

    def _on_vision(self, msg: Any) -> None:
        try:
            data = json.loads(msg.data)
            detected = bool(data.get("detected", False))
            label = data.get("label")
            mode = str(data.get("tracking_mode", "SEARCHING"))
            x_m = data.get("x_m")
            y_m = data.get("y_m")
            z_m = data.get("z_m")
            if detected and x_m is not None and y_m is not None:
                obs = VisionObservation(
                    detected=True,
                    label=str(label) if label is not None else "TARGET",
                    forward_m=float(y_m),
                    right_m=float(x_m),
                    z_m=float(z_m) if z_m is not None else None,
                    timestamp=self.now(),
                    tracking_mode=mode,
                )
            else:
                obs = VisionObservation(
                    detected=False,
                    label=str(label) if label is not None else None,
                    timestamp=self.now(),
                    tracking_mode=mode,
                )
            with self._lock:
                self._vision = obs
        except Exception:
            pass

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
        if self._param_get_client is None or not self._param_get_client.wait_for_service(timeout_sec=1.5):
            return None
        req = self._ParamGet.Request(param_id=str(name))
        fut = self._param_get_client.call_async(req)
        deadline = time.time() + 2.0
        while not fut.done() and time.time() < deadline:
            time.sleep(0.02)
        if not fut.done() or fut.result() is None or not fut.result().success:
            return None
        val = fut.result().value
        return float(val.real if getattr(val, "real", 0.0) != 0.0 else val.integer)

    def set_param(self, name: str, value: float) -> bool:
        if self._param_set_client is None or not self._param_set_client.wait_for_service(timeout_sec=1.5):
            return False
        pv = self._ParamValue(integer=int(value) if float(value).is_integer() else 0, real=float(value))
        req = self._ParamSet.Request(param_id=str(name), value=pv)
        fut = self._param_set_client.call_async(req)
        deadline = time.time() + 2.0
        while not fut.done() and time.time() < deadline:
            time.sleep(0.02)
        return bool(fut.done() and fut.result() is not None and fut.result().success)

    def arm(self, value: bool = True) -> bool:
        if not self._arm_client.wait_for_service(timeout_sec=2.0):
            return False
        req = self._CommandBool.Request(value=bool(value))
        self._arm_client.call_async(req)
        return True

    def set_mode(self, mode: str) -> bool:
        if not self._mode_client.wait_for_service(timeout_sec=2.0):
            return False
        req = self._SetMode.Request(custom_mode=str(mode).upper())
        self._mode_client.call_async(req)
        return True

    def takeoff(self, altitude_m: float) -> bool:
        if not self._takeoff_client.wait_for_service(timeout_sec=3.0):
            return False
        req = self._CommandTOL.Request(altitude=float(altitude_m))
        self._takeoff_client.call_async(req)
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
        PT = self._PositionTarget
        vx, vy, vz = body_to_mavros_flu(forward, right, up)
        msg = PT()
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.coordinate_frame = PT.FRAME_BODY_NED
        mask = (
            PT.IGNORE_PX
            | PT.IGNORE_PY
            | PT.IGNORE_PZ
            | PT.IGNORE_AFX
            | PT.IGNORE_AFY
            | PT.IGNORE_AFZ
            | PT.IGNORE_YAW
        )
        if yaw_rate_deg_s is None:
            mask |= PT.IGNORE_YAW_RATE
        else:
            msg.yaw_rate = -math.radians(float(yaw_rate_deg_s))
        msg.type_mask = mask
        msg.velocity.x = vx
        msg.velocity.y = vy
        msg.velocity.z = vz
        self._vel_pub.publish(msg)

    def send_local_position(
        self,
        x_east: float,
        y_north: float,
        z_up: float,
        yaw_deg: Optional[float] = None,
        ignore_yaw: bool = True,
    ) -> None:
        PT = self._PositionTarget
        msg = PT()
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.coordinate_frame = PT.FRAME_LOCAL_NED
        mask = (
            PT.IGNORE_VX
            | PT.IGNORE_VY
            | PT.IGNORE_VZ
            | PT.IGNORE_AFX
            | PT.IGNORE_AFY
            | PT.IGNORE_AFZ
            | PT.IGNORE_YAW_RATE
        )
        if ignore_yaw or yaw_deg is None:
            mask |= PT.IGNORE_YAW
        else:
            msg.yaw = compass_yaw_deg_to_enu_rad(yaw_deg)
        msg.type_mask = mask
        msg.position.x = float(x_east)
        msg.position.y = float(y_north)
        msg.position.z = float(z_up)
        self._vel_pub.publish(msg)

    def send_global_position(
        self,
        lat: float,
        lon: float,
        alt: float,
        yaw_deg: Optional[float] = None,
        ignore_yaw: bool = True,
    ) -> None:
        GPT = self._GlobalPositionTarget
        msg = GPT()
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.coordinate_frame = GPT.FRAME_GLOBAL_REL_ALT
        mask = (
            GPT.IGNORE_VX
            | GPT.IGNORE_VY
            | GPT.IGNORE_VZ
            | GPT.IGNORE_AFX
            | GPT.IGNORE_AFY
            | GPT.IGNORE_AFZ
            | GPT.IGNORE_YAW_RATE
        )
        if ignore_yaw or yaw_deg is None:
            mask |= GPT.IGNORE_YAW
        else:
            msg.yaw = compass_yaw_deg_to_enu_rad(yaw_deg)
        msg.type_mask = mask
        msg.latitude = float(lat)
        msg.longitude = float(lon)
        msg.altitude = float(alt)
        self._global_pub.publish(msg)

    def send_yaw(
        self,
        angle_deg: float,
        relative: bool = False,
        yaw_rate_deg_s: float = 40.0,
        direction: Optional[int] = None,
    ) -> None:
        if not self._cmd_client.wait_for_service(timeout_sec=1.0):
            return
        req = self._CommandLong.Request()
        req.command = 115
        req.param1 = float(abs(angle_deg) if relative else (angle_deg % 360.0))
        req.param2 = float(abs(yaw_rate_deg_s))
        if direction is None:
            req.param3 = 1.0 if angle_deg >= 0 else -1.0
        else:
            req.param3 = float(1 if direction >= 0 else -1)
        req.param4 = 1.0 if relative else 0.0
        self._cmd_client.call_async(req)

    def send_landing_target(
        self,
        forward_m: float,
        right_m: float,
        distance_m: float,
    ) -> None:
        if self._plnd_pub is None or self._LandingTarget is None:
            return
        d = max(float(distance_m), 0.1)
        msg = self._LandingTarget()
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.frame = 8  # MAV_FRAME_BODY_FRD
        msg.angle = [math.atan2(right_m, d), math.atan2(forward_m, d)]
        msg.distance = d
        self._plnd_pub.publish(msg)

    def trigger_servo(self, channel: int, pwm: float) -> bool:
        if not self._cmd_client.wait_for_service(timeout_sec=2.0):
            return False
        req = self._CommandLong.Request()
        req.command = 183
        req.param1 = float(channel)
        req.param2 = float(pwm)
        self._cmd_client.call_async(req)
        return True
