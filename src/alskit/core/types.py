"""Shared dataclasses and types for ALSKIT vision and flight subsystems."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import Any, Mapping, Optional, Tuple
import numpy as np


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsics for metric pixel->world projection."""

    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_fov(
        cls,
        width: int,
        height: int,
        hfov_deg: float,
        vfov_deg: Optional[float] = None,
    ) -> "CameraIntrinsics":
        fx = (float(width) / 2.0) / math.tan(math.radians(float(hfov_deg) / 2.0))
        if vfov_deg is None:
            fy = fx
        else:
            fy = (float(height) / 2.0) / math.tan(math.radians(float(vfov_deg) / 2.0))
        return cls(fx=fx, fy=fy, cx=float(width) / 2.0, cy=float(height) / 2.0)


@dataclass
class Frame:
    """Single video frame captured from a source."""

    image: np.ndarray
    index: int
    timestamp: float
    width: int
    height: int
    cam_wait_ms: float = 0.0

    def copy(self) -> "Frame":
        return Frame(
            image=self.image.copy(),
            index=self.index,
            timestamp=self.timestamp,
            width=self.width,
            height=self.height,
            cam_wait_ms=self.cam_wait_ms,
        )


@dataclass
class Detection:
    """Single object detection in pixel coordinates."""

    label: str
    cx: float
    cy: float
    w: float
    h: float
    conf: float = 1.0
    cls_id: int = -1

    @property
    def area(self) -> float:
        return float(self.w * self.h)

    @property
    def xyxy(self) -> Tuple[int, int, int, int]:
        x1 = int(self.cx - self.w / 2.0)
        y1 = int(self.cy - self.h / 2.0)
        x2 = int(self.cx + self.w / 2.0)
        y2 = int(self.cy + self.h / 2.0)
        return (x1, y1, x2, y2)


@dataclass
class TargetState:
    """Combined detection, tracking, and metric offset state for a frame."""

    detected: bool = False
    label: Optional[str] = None
    mode: str = "SEARCHING"
    cx: Optional[float] = None
    cy: Optional[float] = None
    w: float = 0.0
    h: float = 0.0
    lost_frames: int = 0
    x_m: Optional[float] = None
    y_m: Optional[float] = None
    z_m: Optional[float] = None
    up_m: Optional[float] = None
    mount: str = "downward"
    cm_per_px: Optional[float] = None
    drop_point_px: Optional[Tuple[int, int]] = None
    detections: list[Detection] = field(default_factory=list)
    ai_ms: float = 0.0
    comp_ms: float = 0.0
    cam_wait_ms: float = 0.0
    fps: float = 0.0
    frame_index: int = 0
    timestamp: float = 0.0
    frame_size: Optional[Tuple[int, int]] = field(default=None, repr=False)

    def with_updates(self, **kwargs: Any) -> "TargetState":
        return replace(self, **kwargs)

    def offset(
        self,
        fwd_cm: float = 0.0,
        left_cm: float = 0.0,
        real_cm: Mapping[str, float] | float | None = None,
        default_real_cm: float = 50.0,
        frame_size: Optional[Tuple[int, int]] = None,
        mount: str = "downward",
        altitude_m: Optional[float] = None,
        intrinsics: Optional[CameraIntrinsics] = None,
    ) -> "TargetState":
        """Compute metric X/Y/Z (and optional up_m) offsets relative to camera center."""
        from alskit.vision.geometry import OffsetCalculator

        calc = OffsetCalculator(
            real_cm=real_cm,
            default_real_cm=default_real_cm,
            offset_fwd_cm=fwd_cm,
            offset_left_cm=left_cm,
            mount=mount,
            intrinsics=intrinsics,
        )
        return calc(self, frame_size=frame_size, altitude_m=altitude_m)

    def to_payload(self) -> dict[str, Any]:
        """Serialize target state to the legacy-compatible ROS2 JSON dictionary."""
        return {
            "timestamp": round(float(self.timestamp), 4),
            "frame": int(self.frame_index),
            "detected": bool(self.detected),
            "label": self.label if self.detected else None,
            "tracking_mode": self.mode if self.detected else "SEARCHING",
            "mount": self.mount,
            "x_m": self.x_m if self.detected else None,
            "y_m": self.y_m if self.detected else None,
            "z_m": self.z_m if self.detected else None,
            "up_m": self.up_m if self.detected else None,
            "latency_ms": round(float(self.comp_ms), 2),
            "ai_ms": round(float(self.ai_ms), 2),
            "cam_wait_ms": round(float(self.cam_wait_ms), 2),
            "all_detections": [
                {
                    "label": d.label,
                    "cx": round(d.cx, 1),
                    "cy": round(d.cy, 1),
                    "w": round(d.w, 1),
                    "h": round(d.h, 1),
                    "conf": round(d.conf, 3),
                }
                for d in self.detections
            ],
        }


@dataclass(frozen=True)
class GPS:
    """Global WGS84 position."""

    lat: float
    lon: float
    alt: float = 0.0


@dataclass(frozen=True)
class Pose:
    """Local ENU position (meters) and compass yaw heading (degrees, 0=North, +CW)."""

    x: float
    y: float
    z: float
    yaw_deg: float = 0.0


@dataclass(frozen=True)
class DroneState:
    """Vehicle connection, arming, and flight mode status."""

    connected: bool = False
    armed: bool = False
    mode: str = "UNKNOWN"


@dataclass(frozen=True)
class BatteryStatus:
    """Vehicle battery telemetry."""

    voltage: float = 0.0
    current: float = 0.0
    remaining_pct: float = 100.0


@dataclass(frozen=True)
class GPSHealth:
    """Vehicle GPS fix quality telemetry."""

    fix_type: int = 0
    satellites: int = 0
    hdop: float = 99.9

    def is_healthy(
        self,
        min_sats: int = 6,
        max_hdop: float = 2.5,
        min_fix: int = 3,
    ) -> bool:
        return (
            self.fix_type >= min_fix
            and self.satellites >= min_sats
            and self.hdop <= max_hdop
        )


@dataclass(frozen=True)
class VisionObservation:
    """Latest target observation in intuitive drone body coordinates (meters)."""

    detected: bool = False
    label: Optional[str] = None
    forward_m: float = 0.0
    right_m: float = 0.0
    z_m: Optional[float] = None
    timestamp: float = 0.0
    tracking_mode: str = "SEARCHING"


@dataclass(frozen=True)
class CenterResult:
    """Outcome of a closed-loop vision centering maneuver."""

    locked: bool
    gps: Optional[GPS]
    err_forward_m: float
    err_right_m: float
    drift_m: float
    elapsed_s: float
