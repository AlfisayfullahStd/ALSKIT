"""Declarative vision pipeline orchestrating source -> detect -> track -> offset -> outputs."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Callable, Mapping, Optional, Sequence

from alskit.core.config import load_config
from alskit.core.types import CameraIntrinsics, Frame, TargetState
from alskit.vision.detectors import ArucoDetector, BaseDetector, Yolo
from alskit.vision.geometry import OffsetCalculator
from alskit.vision.hud import HUD
from alskit.vision.outputs import BaseOutput, Output
from alskit.vision.sources import BaseSource, Camera
from alskit.vision.tracker import BaseTracker, Kalman


class Pipeline:
    """Composable vision pipeline with automatic timing, FPS, config loading, and cleanup."""

    def __init__(
        self,
        source: BaseSource,
        detect: BaseDetector,
        track: Optional[BaseTracker] = None,
        offset: Optional[OffsetCalculator] = None,
        hud: bool | HUD = True,
        outputs: Optional[Sequence[BaseOutput] | BaseOutput] = None,
        altitude_provider: Optional[Callable[[], Optional[float]]] = None,
    ):
        self.source = source
        self.detect = detect
        self.track = track
        self.offset = offset
        self.altitude_provider = altitude_provider
        self._last_loop_t = time.perf_counter()

        if outputs is None:
            self.output = Output(hud=hud)
        elif isinstance(outputs, Output):
            self.output = outputs
        elif isinstance(outputs, BaseOutput):
            self.output = Output(outputs, hud=hud)
        else:
            self.output = Output(*outputs, hud=hud)

    def set_target(self, **kwargs: Any) -> None:
        """Forward dynamic target changes (priority/classes/min_size) to the detector."""
        fn = getattr(self.detect, "set_target", None)
        if callable(fn):
            fn(**kwargs)

    @classmethod
    def from_config(cls, source_cfg: str | Path | Mapping[str, Any]) -> "Pipeline":
        """Build a Pipeline from a YAML/JSON file or dictionary."""
        cfg = load_config(source_cfg)

        src_cfg = cfg.get("source", {})
        size = tuple(src_cfg.get("size", (640, 360)))
        cam = Camera(
            src=src_cfg.get("src", 0),
            size=(int(size[0]), int(size[1])),
            fourcc=src_cfg.get("fourcc", "MJPG"),
            fps=src_cfg.get("fps"),
            backend=src_cfg.get("backend", "auto"),
            buffer_size=int(src_cfg.get("buffer_size", 1)),
            threaded=bool(src_cfg.get("threaded", True)),
        )

        det_cfg = cfg.get("detect", {})
        det_type = str(det_cfg.get("type", "yolo")).lower()
        if det_type == "aruco":
            detector: BaseDetector = ArucoDetector(
                dictionary=det_cfg.get("dictionary", "DICT_4X4_50"),
                min_size=int(det_cfg.get("min_size", 20)),
            )
        else:
            detector = Yolo(
                model=det_cfg.get("model", "model/yui.engine"),
                imgsz=int(det_cfg.get("imgsz", 640)),
                conf=float(det_cfg.get("conf", 0.30)),
                priority=det_cfg.get("priority"),
                classes=det_cfg.get("classes"),
                min_size=det_cfg.get("min_size"),
            )

        trk_cfg = cfg.get("track")
        tracker: Optional[BaseTracker] = None
        if trk_cfg is None or trk_cfg is True:
            tracker = Kalman()
        elif isinstance(trk_cfg, Mapping) and trk_cfg.get("enabled", True):
            tracker = Kalman(
                hold_frames=int(trk_cfg.get("hold_frames", 10)),
                process_noise=float(trk_cfg.get("process_noise", 1e-2)),
                measurement_noise=float(trk_cfg.get("measurement_noise", 0.5)),
            )

        off_cfg = cfg.get("offset")
        offset_calc: Optional[OffsetCalculator] = None
        if isinstance(off_cfg, Mapping):
            intrinsics = None
            if "hfov_deg" in off_cfg:
                intrinsics = CameraIntrinsics.from_fov(
                    width=int(size[0]),
                    height=int(size[1]),
                    hfov_deg=float(off_cfg["hfov_deg"]),
                    vfov_deg=float(off_cfg["vfov_deg"]) if "vfov_deg" in off_cfg else None,
                )
            offset_calc = OffsetCalculator(
                real_cm=off_cfg.get("real_cm"),
                default_real_cm=float(off_cfg.get("default_real_cm", 50.0)),
                offset_fwd_cm=float(off_cfg.get("fwd_cm", 0.0)),
                offset_left_cm=float(off_cfg.get("left_cm", 0.0)),
                mount=str(off_cfg.get("mount", "downward")),
                intrinsics=intrinsics,
            )

        out_cfg = cfg.get("outputs", {})
        hud_flag = bool(cfg.get("hud", True))
        output = Output(
            mtx=out_cfg.get("mtx"),
            mjpeg=out_cfg.get("mjpeg"),
            topic=out_cfg.get("topic"),
            record=out_cfg.get("record"),
            window=out_cfg.get("window", False),
            hud=hud_flag,
            fps=int(out_cfg.get("fps", 25)),
            encoder=str(out_cfg.get("encoder", "auto")),
        )
        return cls(
            source=cam,
            detect=detector,
            track=tracker,
            offset=offset_calc,
            hud=hud_flag,
            outputs=output,
        )

    def step(self) -> Optional[tuple[Frame, TargetState]]:
        """Process a single frame through detect -> track -> offset -> outputs."""
        frame = self.source.read()
        if frame is None:
            return None

        t_start = time.perf_counter()
        state = self.detect(frame)
        if self.track is not None:
            state = self.track(state)
        if self.offset is not None:
            alt_m = self.altitude_provider() if self.altitude_provider else None
            state = self.offset(state, frame_size=(frame.width, frame.height), altitude_m=alt_m)

        now = time.perf_counter()
        comp_ms = (now - t_start) * 1000.0
        fps = 1.0 / max(now - self._last_loop_t, 1e-4)
        self._last_loop_t = now

        state = state.with_updates(comp_ms=comp_ms, fps=fps)
        self.output.send(frame, state)
        return (frame, state)

    def run(self, max_frames: Optional[int] = None) -> int:
        """Run the pipeline continuously until EOF, max_frames, or KeyboardInterrupt."""
        count = 0
        try:
            while max_frames is None or count < max_frames:
                res = self.step()
                if res is None:
                    break
                count += 1
        except KeyboardInterrupt:
            pass
        finally:
            self.close()
        return count

    def close(self) -> None:
        try:
            self.output.close()
        finally:
            self.source.close()
