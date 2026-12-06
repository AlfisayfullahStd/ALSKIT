"""Streaming, ROS2 topic, window, and multiplexed outputs for ALSKIT vision."""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
import logging
from pathlib import Path
import queue
import shutil
import subprocess
import threading
import time
from typing import Any, Callable, Optional, Sequence
import numpy as np

from alskit.core.exceptions import BackendNotAvailableError
from alskit.core.types import Frame, TargetState
from alskit.vision.hud import HUD


class BaseOutput(ABC):
    """Abstract vision output sink."""

    is_visual: bool = False

    @abstractmethod
    def send(self, frame: Frame | np.ndarray, target: TargetState) -> None:
        """Emit frame and/or target state."""

    def close(self) -> None:
        """Cleanly shut down background threads or subprocesses."""

    def __enter__(self) -> "BaseOutput":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _extract_image(frame: Frame | np.ndarray) -> np.ndarray:
    return frame.image if isinstance(frame, Frame) else frame


def _detect_ffmpeg_h264_encoder() -> str:
    """Pick the best available H.264 encoder from ffmpeg -encoders."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return "libx264"
    try:
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        out = proc.stdout + proc.stderr
        for candidate in ("h264_nvenc", "h264_v4l2m2m", "libx264"):
            if candidate in out:
                return candidate
    except Exception:
        pass
    return "libx264"


class MediaMTX(BaseOutput):
    """Non-blocking RTSP H.264 streamer pushing frames to MediaMTX via FFmpeg.

    Holds only the latest frame in memory so the AI inference loop is never stalled
    by network or encoder backpressure.
    """

    is_visual = True

    def __init__(
        self,
        url: str = "rtsp://localhost:8554/cam",
        fps: int = 25,
        encoder: str = "auto",
        bitrate: str = "1500k",
        preset: str = "ultrafast",
        transport: str = "tcp",
        extra_args: Optional[Sequence[str]] = None,
    ):
        if not shutil.which("ffmpeg"):
            raise BackendNotAvailableError(
                "ffmpeg binary not found in PATH. Install ffmpeg to stream to MediaMTX."
            )
        self.url = url
        self.fps = max(1, int(fps))
        self.encoder = (
            _detect_ffmpeg_h264_encoder() if encoder == "auto" else str(encoder)
        )
        self.bitrate = str(bitrate)
        self.preset = str(preset)
        self.transport = str(transport)
        self.extra_args = list(extra_args) if extra_args else []

        self._lock = threading.Lock()
        self._latest: Optional[np.ndarray] = None
        self._size: Optional[tuple[int, int]] = None
        self._proc: Optional[subprocess.Popen] = None
        self._running = True
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _build_cmd(self, width: int, height: int) -> list[str]:
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(self.fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            self.encoder,
            "-b:v",
            self.bitrate,
            "-pix_fmt",
            "yuv420p",
        ]
        if self.encoder == "libx264":
            cmd.extend(["-preset", self.preset, "-tune", "zerolatency"])
        elif self.encoder == "h264_nvenc":
            cmd.extend(["-preset", "p1", "-tune", "ull"])
        cmd.extend(self.extra_args)
        cmd.extend(["-f", "rtsp", "-rtsp_transport", self.transport, self.url])
        return cmd

    def _start_proc(self, width: int, height: int) -> None:
        self._stop_proc()
        self._size = (width, height)
        self._proc = subprocess.Popen(
            self._build_cmd(width, height),
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def _stop_proc(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
            except Exception:
                pass
            try:
                self._proc.terminate()
                self._proc.wait(timeout=1.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

    def _worker(self) -> None:
        interval = 1.0 / self.fps
        while self._running:
            t0 = time.perf_counter()
            with self._lock:
                frame = self._latest
            if frame is not None:
                h, w = frame.shape[:2]
                if self._proc is None or self._proc.poll() is not None or self._size != (w, h):
                    self._start_proc(w, h)
                if self._proc is not None and self._proc.stdin is not None:
                    try:
                        self._proc.stdin.write(frame.tobytes())
                        self._proc.stdin.flush()
                    except (BrokenPipeError, OSError):
                        self._stop_proc()
                        time.sleep(0.5)
            elapsed = time.perf_counter() - t0
            sleep_s = interval - elapsed
            if sleep_s > 0:
                time.sleep(sleep_s)

    def send(self, frame: Frame | np.ndarray, target: TargetState) -> None:
        _ = target
        img = _extract_image(frame)
        with self._lock:
            self._latest = img

    def close(self) -> None:
        self._running = False
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._stop_proc()


class MJPEGStream(BaseOutput):
    """Lightweight Flask MJPEG HTTP server for browser/debug preview."""

    is_visual = True

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 5000,
        path: str = "/",
        quality: int = 40,
        fps: int = 25,
    ):
        try:
            import cv2  # type: ignore
            from flask import Flask, Response  # type: ignore
        except ImportError as exc:
            raise BackendNotAvailableError(
                "Flask and OpenCV are required for MJPEGStream. Install with: pip install alskit[vision,web]"
            ) from exc

        logging.getLogger("werkzeug").setLevel(logging.ERROR)
        self._cv2 = cv2
        self._quality = int(quality)
        self._interval = 1.0 / max(1, int(fps))
        self._lock = threading.Lock()
        self._latest: Optional[np.ndarray] = None
        self._running = True

        app = Flask(__name__)
        app.add_url_rule(
            path,
            "alskit_mjpeg_stream",
            lambda: Response(
                self._gen_stream(),
                mimetype="multipart/x-mixed-replace; boundary=frame",
            ),
        )
        self._thread = threading.Thread(
            target=lambda: app.run(host=host, port=int(port), debug=False, use_reloader=False),
            daemon=True,
        )
        self._thread.start()

    def _gen_stream(self):
        while self._running:
            with self._lock:
                frame = self._latest
            if frame is not None:
                ok, jpg = self._cv2.imencode(
                    ".jpg", frame, [self._cv2.IMWRITE_JPEG_QUALITY, self._quality]
                )
                if ok:
                    yield (
                        b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                        + jpg.tobytes()
                        + b"\r\n"
                    )
            time.sleep(self._interval)

    def send(self, frame: Frame | np.ndarray, target: TargetState) -> None:
        _ = target
        img = _extract_image(frame)
        with self._lock:
            self._latest = img

    def close(self) -> None:
        self._running = False


class RosTopic(BaseOutput):
    """Publishes `TargetState.to_payload()` JSON to a ROS2 `std_msgs/String` topic."""

    is_visual = False

    def __init__(
        self,
        topic: str = "/drone/detections",
        node_name: str = "alskit_vision",
        node: Any = None,
        best_effort: bool = True,
    ):
        try:
            import rclpy  # type: ignore
            from rclpy.node import Node  # type: ignore
            from rclpy.qos import (  # type: ignore
                DurabilityPolicy,
                HistoryPolicy,
                QoSProfile,
                ReliabilityPolicy,
            )
            from std_msgs.msg import String  # type: ignore
        except ImportError as exc:
            raise BackendNotAvailableError(
                "ROS2 (rclpy and std_msgs) is required for RosTopic output. Source your ROS2 setup.bash first."
            ) from exc

        self._rclpy = rclpy
        self._String = String
        self._owns_node = node is None
        self._owns_rclpy = False

        if self._owns_node:
            if not rclpy.ok():
                rclpy.init()
                self._owns_rclpy = True
            self._node = Node(node_name)
        else:
            self._node = node

        reliability = (
            ReliabilityPolicy.BEST_EFFORT if best_effort else ReliabilityPolicy.RELIABLE
        )
        qos = QoSProfile(
            reliability=reliability,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self._pub = self._node.create_publisher(String, topic, qos)

    def send(self, frame: Frame | np.ndarray, target: TargetState) -> None:
        _ = frame
        msg = self._String()
        msg.data = json.dumps(target.to_payload())
        self._pub.publish(msg)

    def close(self) -> None:
        if self._owns_node and self._node is not None:
            try:
                self._node.destroy_node()
            except Exception:
                pass
            self._node = None
        if self._owns_rclpy and self._rclpy.ok():
            try:
                self._rclpy.shutdown()
            except Exception:
                pass


class Window(BaseOutput):
    """Local OpenCV preview window (useful on desktop or X11/Wayland)."""

    is_visual = True

    def __init__(self, title: str = "ALSKIT Vision", quit_key: str = "q"):
        try:
            import cv2  # type: ignore
        except ImportError as exc:
            raise BackendNotAvailableError(
                "OpenCV (cv2) is required for Window output. Install with: pip install alskit[vision]"
            ) from exc
        self._cv2 = cv2
        self.title = title
        self.quit_code = ord(quit_key[0]) if quit_key else ord("q")
        self.closed = False

    def send(self, frame: Frame | np.ndarray, target: TargetState) -> None:
        _ = target
        if self.closed:
            return
        self._cv2.imshow(self.title, _extract_image(frame))
        key = self._cv2.waitKey(1) & 0xFF
        if key == self.quit_code:
            self.closed = True
            self.close()

    def close(self) -> None:
        try:
            self._cv2.destroyWindow(self.title)
        except Exception:
            pass


class CallbackOutput(BaseOutput):
    """Invoke a custom user callback `fn(frame, target)` on every step."""

    is_visual = False

    def __init__(self, fn: Callable[[Frame | np.ndarray, TargetState], Any]):
        self.fn = fn

    def send(self, frame: Frame | np.ndarray, target: TargetState) -> None:
        self.fn(frame, target)


class VideoRecorder(BaseOutput):
    """Non-blocking background MP4/AVI video recorder using OpenCV VideoWriter."""

    is_visual = True

    def __init__(
        self,
        path: str | Path = "logs/flight.mp4",
        fps: float = 25.0,
        codec: str = "mp4v",
        max_queue: int = 4,
    ):
        try:
            import cv2  # type: ignore
        except ImportError as exc:
            raise BackendNotAvailableError(
                "OpenCV (cv2) is required for VideoRecorder. Install with: pip install alskit[vision]"
            ) from exc

        self._cv2 = cv2
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = max(1.0, float(fps))
        self.codec = str(codec)
        self._queue: queue.Queue[Optional[np.ndarray]] = queue.Queue(maxsize=max(1, int(max_queue)))
        self._writer: Any = None
        self._running = True
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _open_writer(self, width: int, height: int) -> None:
        fourcc = self._cv2.VideoWriter_fourcc(*self.codec)
        writer = self._cv2.VideoWriter(str(self.path), fourcc, self.fps, (width, height))
        if not writer.isOpened() and self.codec.lower() != "mjpg":
            fourcc = self._cv2.VideoWriter_fourcc(*"MJPG")
            writer = self._cv2.VideoWriter(str(self.path), fourcc, self.fps, (width, height))
        self._writer = writer

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                break
            h, w = item.shape[:2]
            if self._writer is None:
                self._open_writer(w, h)
            if self._writer is not None and self._writer.isOpened():
                self._writer.write(item)

    def send(self, frame: Frame | np.ndarray, target: TargetState) -> None:
        _ = target
        if not self._running:
            return
        img = _extract_image(frame).copy()
        if self._queue.full():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self._queue.put_nowait(img)
        except queue.Full:
            pass

    def close(self) -> None:
        if not self._running:
            return
        self._running = False
        while True:
            try:
                self._queue.put(None, timeout=0.2)
                break
            except queue.Full:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._writer is not None:
            self._writer.release()
            self._writer = None


class Output(BaseOutput):
    """Unified one-line output multiplexer: HUD + MediaMTX + MJPEG + VideoRecorder + ROS2 topic + Window.

    Example:
        out = Output(mtx="rtsp://localhost:8554/cam", topic="/drone/detections", record="logs/run.mp4")
        out.send(frame, det)
    """

    def __init__(
        self,
        *sinks: BaseOutput | Callable[[Frame | np.ndarray, TargetState], Any],
        mtx: Optional[str] = None,
        mjpeg: Optional[int] = None,
        topic: Optional[str] = None,
        record: Optional[str | Path] = None,
        window: bool | str = False,
        hud: bool | HUD = True,
        callbacks: Optional[Sequence[Callable[[Frame | np.ndarray, TargetState], Any]]] = None,
        fps: int = 25,
        encoder: str = "auto",
        mjpeg_quality: int = 40,
        record_codec: str = "mp4v",
    ):
        self.sinks: list[BaseOutput] = []
        for sink in sinks:
            if isinstance(sink, BaseOutput):
                self.sinks.append(sink)
            elif callable(sink):
                self.sinks.append(CallbackOutput(sink))
            else:
                raise TypeError(f"Unsupported output sink: {sink!r}")
        if mtx:
            self.sinks.append(MediaMTX(url=mtx, fps=fps, encoder=encoder))
        if mjpeg is not None:
            self.sinks.append(MJPEGStream(port=int(mjpeg), fps=fps, quality=mjpeg_quality))
        if topic:
            self.sinks.append(RosTopic(topic=topic))
        if record:
            self.sinks.append(VideoRecorder(path=record, fps=fps, codec=record_codec))
        if window:
            title = window if isinstance(window, str) else "ALSKIT Vision"
            self.sinks.append(Window(title=title))
        if callbacks:
            for cb in callbacks:
                self.sinks.append(CallbackOutput(cb))

        if isinstance(hud, HUD):
            self.hud: Optional[HUD] = hud
        elif hud:
            self.hud = HUD()
        else:
            self.hud = None

        self._last_t = time.perf_counter()

    def send(self, frame: Frame | np.ndarray, target: TargetState) -> None:
        now = time.perf_counter()
        dt = max(now - self._last_t, 1e-4)
        self._last_t = now
        if target.fps <= 0.0:
            target = target.with_updates(fps=1.0 / dt)

        has_visual = any(s.is_visual for s in self.sinks)
        visual_img: Optional[np.ndarray] = None
        if has_visual and self.hud is not None:
            visual_img = self.hud.draw(frame, target, copy=True)

        for sink in self.sinks:
            if sink.is_visual and visual_img is not None:
                sink.send(visual_img, target)
            else:
                sink.send(frame, target)

    def close(self) -> None:
        for sink in self.sinks:
            try:
                sink.close()
            except Exception:
                pass
