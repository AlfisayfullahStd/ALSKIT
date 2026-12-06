"""Heads-up display (HUD) overlay renderer for ALSKIT vision frames."""

from __future__ import annotations

import numpy as np

from alskit.core.exceptions import BackendNotAvailableError
from alskit.core.types import Frame, TargetState


class HUD:
    """Draws bounding boxes, Kalman hold status, drop point, crosshair, and FPS stats."""

    def __init__(
        self,
        show_drop_point: bool = True,
        show_center: bool = True,
        show_stats: bool = True,
        show_all_boxes: bool = False,
    ):
        self.show_drop_point = show_drop_point
        self.show_center = show_center
        self.show_stats = show_stats
        self.show_all_boxes = show_all_boxes
        self._cv2 = None

    def _ensure_cv2(self):
        if self._cv2 is None:
            try:
                import cv2  # type: ignore

                self._cv2 = cv2
            except ImportError as exc:
                raise BackendNotAvailableError(
                    "OpenCV (cv2) is required for HUD rendering. Install with: pip install alskit[vision]"
                ) from exc
        return self._cv2

    def draw(
        self,
        frame: Frame | np.ndarray,
        state: TargetState,
        copy: bool = True,
    ) -> np.ndarray:
        cv2 = self._ensure_cv2()
        img = frame.image if isinstance(frame, Frame) else frame
        canvas = img.copy() if copy else img
        h, w = canvas.shape[:2]
        cam_x, cam_y = w // 2, h // 2

        if self.show_all_boxes and state.detections:
            for det in state.detections:
                x1, y1, x2, y2 = det.xyxy
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (160, 160, 160), 1)

        if state.detected and state.cx is not None and state.cy is not None:
            is_hold = state.lost_frames > 0
            color = (0, 165, 255) if is_hold else (0, 255, 0)
            x1 = int(state.cx - state.w / 2.0)
            y1 = int(state.cy - state.h / 2.0)
            x2 = int(x1 + state.w)
            y2 = int(y1 + state.h)

            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            cv2.circle(canvas, (int(state.cx), int(state.cy)), 5, (0, 0, 255), -1)

            tag_mode = "REAL" if not is_hold else f"HOLD({state.lost_frames})"
            label = (state.label or "TARGET").upper()
            if state.x_m is not None and state.y_m is not None:
                info = (
                    f"{label} [{tag_mode}] | "
                    f"X:{state.x_m * 100.0:+.1f}cm Y:{state.y_m * 100.0:+.1f}cm"
                )
            else:
                info = f"{label} [{tag_mode}]"
            cv2.putText(
                canvas,
                info,
                (max(x1, 4), max(y1 - 10, 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )

            if self.show_drop_point and state.drop_point_px is not None:
                dpx, dpy = state.drop_point_px
                cv2.drawMarker(
                    canvas, (dpx, dpy), (0, 255, 0), cv2.MARKER_TILTED_CROSS, 16, 2
                )
                cv2.putText(
                    canvas,
                    "DROP POINT",
                    (dpx + 10, dpy + 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (0, 255, 0),
                    1,
                )

        if self.show_center:
            cv2.drawMarker(
                canvas, (cam_x, cam_y), (0, 255, 255), cv2.MARKER_CROSS, 20, 2
            )

        if self.show_stats:
            hud_text = (
                f"AI:{state.ai_ms:.1f}ms | Comp:{state.comp_ms:.1f}ms | {state.fps:.1f} FPS"
            )
            cv2.putText(
                canvas,
                hud_text,
                (15, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )

        return canvas
