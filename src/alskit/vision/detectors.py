"""Object detectors (YOLO, OpenCV ArUco, custom callable) for ALSKIT."""

from __future__ import annotations

from abc import ABC, abstractmethod
import os
import threading
import time
from typing import Callable, Iterable, Mapping, Optional, Sequence
import numpy as np

from alskit.core.exceptions import BackendNotAvailableError
from alskit.core.types import Detection, Frame, TargetState


def _unwrap_frame(frame: Frame | np.ndarray) -> tuple[np.ndarray, int, float, float]:
    if isinstance(frame, Frame):
        return frame.image, frame.index, frame.timestamp, frame.cam_wait_ms
    h, w = frame.shape[:2]
    _ = (w, h)
    return frame, 0, time.time(), 0.0


def select_best_detection(
    detections: Sequence[Detection],
    priority: Optional[Sequence[str]] = None,
) -> Optional[Detection]:
    """Select the primary target using optional label priority substrings, then largest area."""
    if not detections:
        return None

    if priority:
        for key in priority:
            key_l = key.lower()
            matches = [d for d in detections if key_l in d.label.lower()]
            if matches:
                return max(matches, key=lambda d: d.area)
        return None

    return max(detections, key=lambda d: (d.area, d.conf))


class BaseDetector(ABC):
    """Abstract detector mapping a Frame (or ndarray) into a TargetState."""

    @abstractmethod
    def detect(self, frame: Frame | np.ndarray) -> TargetState:
        """Run inference on a single frame."""

    def __call__(self, frame: Frame | np.ndarray) -> TargetState:
        return self.detect(frame)


class Yolo(BaseDetector):
    """Ergonomic wrapper around Ultralytics YOLO (.pt, .onnx, .engine TensorRT).

    Filters noise boxes, enforces optional per-class minimum pixel dimensions,
    and picks the highest-priority / largest detection.
    """

    def __init__(
        self,
        model: str = "model/yui.engine",
        imgsz: int = 640,
        conf: float = 0.30,
        priority: Optional[Sequence[str]] = None,
        classes: Optional[Sequence[str]] = None,
        min_size: Optional[Mapping[str, float]] = None,
        min_box_px: int = 14,
        max_area_ratio: float = 0.95,
        device: Optional[str] = None,
        half: bool = False,
    ):
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as exc:
            raise BackendNotAvailableError(
                "ultralytics is required for Yolo detector. Install with: pip install alskit[vision]"
            ) from exc

        self.model_path = str(model)
        self.model = YOLO(self.model_path)
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.priority = list(priority) if priority else None
        self.classes = [c.lower() for c in classes] if classes else None
        self.min_size = {k.lower(): float(v) for k, v in min_size.items()} if min_size else {}
        self.min_box_px = int(min_box_px)
        self.max_area_ratio = float(max_area_ratio)
        self.device = device
        self.half = half
        self._lock = threading.Lock()

    def set_target(
        self,
        priority: Optional[Sequence[str]] = None,
        classes: Optional[Sequence[str]] = None,
        min_size: Optional[Mapping[str, float]] = None,
    ) -> None:
        """Dynamically switch target priority/classes/min_size mid-mission."""
        with self._lock:
            if priority is not None:
                self.priority = list(priority) if priority else None
            if classes is not None:
                self.classes = [c.lower() for c in classes] if classes else None
            if min_size is not None:
                self.min_size = {k.lower(): float(v) for k, v in min_size.items()}

    def detect(self, frame: Frame | np.ndarray) -> TargetState:
        image, frame_idx, ts, cam_wait_ms = _unwrap_frame(frame)
        cam_h, cam_w = image.shape[:2]

        with self._lock:
            priority = list(self.priority) if self.priority else None
            classes = list(self.classes) if self.classes else None
            min_size = dict(self.min_size)

        t0 = time.perf_counter()
        predict_kwargs = {
            "imgsz": self.imgsz,
            "conf": self.conf,
            "verbose": False,
        }
        if self.device is not None:
            predict_kwargs["device"] = self.device
        if self.half:
            predict_kwargs["half"] = True

        results = self.model.predict(image, **predict_kwargs)[0]
        ai_ms = (time.perf_counter() - t0) * 1000.0

        valid: list[Detection] = []
        names = getattr(self.model, "names", {})

        for box in results.boxes:
            cls_id = int(box.cls[0])
            raw_name = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else names[cls_id]
            label = str(raw_name).lower()
            conf_val = float(box.conf[0]) if hasattr(box, "conf") and box.conf is not None else 1.0
            x1, y1, x2, y2 = map(float, box.xyxy[0])
            w, h = x2 - x1, y2 - y1

            if w < self.min_box_px or h < self.min_box_px:
                continue
            if w > self.max_area_ratio * cam_w and h > self.max_area_ratio * cam_h:
                continue
            if classes is not None and not any(c in label for c in classes):
                continue

            rejected_by_min = False
            for key, min_px in min_size.items():
                if key in label and (w < min_px or h < min_px):
                    rejected_by_min = True
                    break
            if rejected_by_min:
                continue

            valid.append(
                Detection(
                    label=label,
                    cx=(x1 + x2) / 2.0,
                    cy=(y1 + y2) / 2.0,
                    w=w,
                    h=h,
                    conf=conf_val,
                    cls_id=cls_id,
                )
            )

        best = select_best_detection(valid, priority=priority)
        if best is not None:
            return TargetState(
                detected=True,
                label=best.label,
                mode="AI_DIRECT",
                cx=best.cx,
                cy=best.cy,
                w=best.w,
                h=best.h,
                lost_frames=0,
                detections=valid,
                ai_ms=ai_ms,
                cam_wait_ms=cam_wait_ms,
                frame_index=frame_idx,
                timestamp=ts,
                frame_size=(cam_w, cam_h),
            )

        return TargetState(
            detected=False,
            label=None,
            mode="SEARCHING",
            detections=valid,
            ai_ms=ai_ms,
            cam_wait_ms=cam_wait_ms,
            frame_index=frame_idx,
            timestamp=ts,
            frame_size=(cam_w, cam_h),
        )


class ArucoDetector(BaseDetector):
    """Lightweight OpenCV ArUco marker detector requiring no neural network weights."""

    def __init__(self, dictionary: str = "DICT_4X4_50", min_size: int = 20):
        try:
            import cv2  # type: ignore
        except ImportError as exc:
            raise BackendNotAvailableError(
                "OpenCV (cv2) is required for ArucoDetector. Install with: pip install alskit[vision]"
            ) from exc

        self._cv2 = cv2
        self.min_size = int(min_size)
        dict_id = getattr(cv2.aruco, dictionary, None)
        if dict_id is None:
            raise ValueError(f"Unknown OpenCV ArUco dictionary: {dictionary}")
        aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
        params = cv2.aruco.DetectorParameters()
        self._detector = cv2.aruco.ArucoDetector(aruco_dict, params)

    def detect(self, frame: Frame | np.ndarray) -> TargetState:
        image, frame_idx, ts, cam_wait_ms = _unwrap_frame(frame)
        cam_h, cam_w = image.shape[:2]
        t0 = time.perf_counter()
        corners, ids, _ = self._detector.detectMarkers(image)
        ai_ms = (time.perf_counter() - t0) * 1000.0

        valid: list[Detection] = []
        if ids is not None and len(ids) > 0:
            for c, marker_id in zip(corners, ids.flatten()):
                pts = c.reshape(-1, 2)
                x1, y1 = float(pts[:, 0].min()), float(pts[:, 1].min())
                x2, y2 = float(pts[:, 0].max()), float(pts[:, 1].max())
                w, h = x2 - x1, y2 - y1
                if w < self.min_size or h < self.min_size:
                    continue
                valid.append(
                    Detection(
                        label=f"aruco_{int(marker_id)}",
                        cx=(x1 + x2) / 2.0,
                        cy=(y1 + y2) / 2.0,
                        w=w,
                        h=h,
                        conf=1.0,
                        cls_id=int(marker_id),
                    )
                )

        best = select_best_detection(valid)
        if best is not None:
            return TargetState(
                detected=True,
                label=best.label,
                mode="AI_DIRECT",
                cx=best.cx,
                cy=best.cy,
                w=best.w,
                h=best.h,
                detections=valid,
                ai_ms=ai_ms,
                cam_wait_ms=cam_wait_ms,
                frame_index=frame_idx,
                timestamp=ts,
                frame_size=(cam_w, cam_h),
            )

        return TargetState(
            detected=False,
            mode="SEARCHING",
            detections=[],
            ai_ms=ai_ms,
            cam_wait_ms=cam_wait_ms,
            frame_index=frame_idx,
            timestamp=ts,
            frame_size=(cam_w, cam_h),
        )


class FnDetector(BaseDetector):
    """Wrap any user function `fn(image_or_frame) -> Detection | list[Detection] | None`."""

    def __init__(
        self,
        fn: Callable[[Frame | np.ndarray], Detection | Iterable[Detection] | None],
        priority: Optional[Sequence[str]] = None,
    ):
        self.fn = fn
        self.priority = list(priority) if priority else None
        self._lock = threading.Lock()

    def set_target(self, priority: Optional[Sequence[str]] = None) -> None:
        """Dynamically switch target priority substrings."""
        with self._lock:
            self.priority = list(priority) if priority else None

    def detect(self, frame: Frame | np.ndarray) -> TargetState:
        image, frame_idx, ts, cam_wait_ms = _unwrap_frame(frame)
        cam_h, cam_w = image.shape[:2]

        t0 = time.perf_counter()
        raw = self.fn(frame)
        ai_ms = (time.perf_counter() - t0) * 1000.0

        if raw is None:
            valid: list[Detection] = []
        elif isinstance(raw, Detection):
            valid = [raw]
        else:
            valid = list(raw)

        with self._lock:
            priority = list(self.priority) if self.priority else None
        best = select_best_detection(valid, priority=priority)
        if best is not None:
            return TargetState(
                detected=True,
                label=best.label,
                mode="AI_DIRECT",
                cx=best.cx,
                cy=best.cy,
                w=best.w,
                h=best.h,
                detections=valid,
                ai_ms=ai_ms,
                cam_wait_ms=cam_wait_ms,
                frame_index=frame_idx,
                timestamp=ts,
                frame_size=(cam_w, cam_h),
            )

        return TargetState(
            detected=False,
            mode="SEARCHING",
            detections=valid,
            ai_ms=ai_ms,
            cam_wait_ms=cam_wait_ms,
            frame_index=frame_idx,
            timestamp=ts,
            frame_size=(cam_w, cam_h),
        )
