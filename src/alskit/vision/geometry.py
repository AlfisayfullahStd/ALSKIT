"""Pixel-to-metric offset calculation for downward and forward-facing drone cameras."""

from __future__ import annotations

from typing import Mapping, Optional, Tuple

from alskit.core.types import CameraIntrinsics, TargetState


class OffsetCalculator:
    """Convert pixel detections into metric drone body offsets.

    Supports:
    - `mount="downward"` (default): `x_m` (+right), `y_m` (+forward), `z_m` (distance/height).
      Uses pinhole intrinsics + `altitude_m` (e.g. from Lidar) when both are supplied,
      or falls back to known object width `real_cm`.
    - `mount="forward"`: `x_m` (+right), `up_m` (+up), `y_m` & `z_m` (forward depth).
    """

    def __init__(
        self,
        real_cm: Mapping[str, float] | float | None = None,
        default_real_cm: float = 50.0,
        offset_fwd_cm: float = 0.0,
        offset_left_cm: float = 0.0,
        mount: str = "downward",
        intrinsics: Optional[CameraIntrinsics] = None,
    ):
        if isinstance(real_cm, (int, float)):
            self.real_cm_map: dict[str, float] = {}
            self.default_real_cm = float(real_cm)
        elif real_cm is not None:
            self.real_cm_map = {k.lower(): float(v) for k, v in real_cm.items()}
            self.default_real_cm = float(default_real_cm)
        else:
            self.real_cm_map = {}
            self.default_real_cm = float(default_real_cm)

        self.offset_fwd_cm = float(offset_fwd_cm)
        self.offset_left_cm = float(offset_left_cm)
        self.mount = mount.strip().lower()
        if self.mount not in ("downward", "forward"):
            raise ValueError(f"Unsupported camera mount '{mount}'. Use 'downward' or 'forward'.")
        self.intrinsics = intrinsics

    def _ref_cm_and_px(self, state: TargetState) -> tuple[float, float]:
        label = (state.label or "").lower()
        ref_cm = self.default_real_cm
        matched_key = None
        for key, val in self.real_cm_map.items():
            if key in label:
                ref_cm = val
                matched_key = key
                break
        denom = max(state.w, state.h) if (matched_key == "box" or "box" in label) else state.w
        return (ref_cm, denom)

    def _cm_per_px(self, state: TargetState) -> Optional[float]:
        ref_cm, denom = self._ref_cm_and_px(state)
        if denom <= 1e-6:
            return None
        return ref_cm / denom

    def __call__(
        self,
        state: TargetState,
        frame_size: Optional[Tuple[int, int]] = None,
        altitude_m: Optional[float] = None,
    ) -> TargetState:
        size = frame_size or state.frame_size
        if not state.detected or state.cx is None or state.cy is None or not size:
            return state.with_updates(
                x_m=None,
                y_m=None,
                z_m=None,
                up_m=None,
                mount=self.mount,
                cm_per_px=None,
                drop_point_px=None,
            )

        cam_w, cam_h = int(size[0]), int(size[1])
        cam_x, cam_y = cam_w / 2.0, cam_h / 2.0

        if self.mount == "forward":
            ref_cm, px_w = self._ref_cm_and_px(state)
            if self.intrinsics is not None and px_w > 1e-6:
                depth_m = (self.intrinsics.fx * (ref_cm / 100.0)) / px_w
                x_m = ((state.cx - self.intrinsics.cx) / self.intrinsics.fx) * depth_m
                up_m = ((self.intrinsics.cy - state.cy) / self.intrinsics.fy) * depth_m
                cm_per_px = (ref_cm / px_w)
            else:
                cm_per_px = self._cm_per_px(state)
                if cm_per_px is None or cm_per_px <= 0:
                    return state
                x_m = ((state.cx - cam_x) * cm_per_px) / 100.0
                up_m = ((cam_y - state.cy) * cm_per_px) / 100.0
                depth_m = (cam_w * cm_per_px) / 100.0

            return state.with_updates(
                x_m=round(x_m, 4),
                y_m=round(depth_m, 4),
                z_m=round(depth_m, 4),
                up_m=round(up_m, 4),
                mount="forward",
                cm_per_px=cm_per_px,
                drop_point_px=None,
                frame_size=(cam_w, cam_h),
            )

        # Downward mount
        if self.intrinsics is not None and altitude_m is not None and altitude_m > 0.05:
            x_m = (
                ((state.cx - self.intrinsics.cx) / self.intrinsics.fx) * altitude_m
                + (self.offset_left_cm / 100.0)
            )
            y_m = (
                ((self.intrinsics.cy - state.cy) / self.intrinsics.fy) * altitude_m
                + (self.offset_fwd_cm / 100.0)
            )
            z_m = round(float(altitude_m), 4)
            cm_per_px = (altitude_m * 100.0) / max(self.intrinsics.fx, 1e-6)
            dpx = int(self.intrinsics.cx - (self.offset_left_cm / cm_per_px))
            dpy = int(self.intrinsics.cy + (self.offset_fwd_cm / cm_per_px))
            drop_point = (dpx, dpy) if (0 <= dpx < cam_w and 0 <= dpy < cam_h) else None
            return state.with_updates(
                x_m=round(x_m, 4),
                y_m=round(y_m, 4),
                z_m=z_m,
                up_m=None,
                mount="downward",
                cm_per_px=cm_per_px,
                drop_point_px=drop_point,
                frame_size=(cam_w, cam_h),
            )

        cm_per_px = self._cm_per_px(state)
        if cm_per_px is None or cm_per_px <= 0:
            return state

        drone_x_cm = ((state.cx - cam_x) * cm_per_px) + self.offset_left_cm
        drone_y_cm = ((cam_y - state.cy) * cm_per_px) + self.offset_fwd_cm
        z_m = round((cam_w * cm_per_px) / 100.0, 4)

        dpx = int(cam_x - (self.offset_left_cm / cm_per_px))
        dpy = int(cam_y + (self.offset_fwd_cm / cm_per_px))
        drop_point = (dpx, dpy) if (0 <= dpx < cam_w and 0 <= dpy < cam_h) else None

        return state.with_updates(
            x_m=round(drone_x_cm / 100.0, 4),
            y_m=round(drone_y_cm / 100.0, 4),
            z_m=z_m,
            up_m=None,
            mount="downward",
            cm_per_px=cm_per_px,
            drop_point_px=drop_point,
            frame_size=(cam_w, cam_h),
        )
