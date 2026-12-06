"""Video and camera capture sources for ALSKIT."""

from __future__ import annotations

from abc import ABC, abstractmethod
import sys
import threading
import time
from typing import Iterable, Iterator, Optional, Tuple, Union
import numpy as np

from alskit.core.exceptions import BackendNotAvailableError, VisionSourceError
from alskit.core.types import Frame


def _require_cv2():
    try:
        import cv2  # type: ignore

        return cv2
    except ImportError as exc:
        raise BackendNotAvailableError(
            "OpenCV (cv2) is required for Camera source. Install with: pip install alskit[vision]"
        ) from exc


class BaseSource(ABC):
    """Abstract video frame source supporting iteration and context management."""

    @property
    @abstractmethod
    def size(self) -> Tuple[int, int]:
        """Return (width, height) of frames produced by this source."""

    @abstractmethod
    def read(self) -> Optional[Frame]:
        """Return the latest Frame, or None if not available."""

    def close(self) -> None:
        """Release underlying capture resources."""

    def __enter__(self) -> "BaseSource":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __iter__(self) -> Iterator[Frame]:
        while True:
            frame = self.read()
            if frame is None:
                break
            yield frame


class Camera(BaseSource):
    """Zero-wait threaded camera / RTSP / video file capture source.

    By default on Linux with an integer device index, tries V4L2 with MJPG
    and buffer size 1 for ultra-low shutter latency.
    """

    def __init__(
        self,
        src: Union[int, str] = 0,
        size: Optional[Tuple[int, int]] = (640, 360),
        fourcc: Optional[str] = "MJPG",
        fps: Optional[float] = None,
        backend: str = "auto",
        buffer_size: int = 1,
        threaded: bool = True,
        wait_timeout: float = 2.0,
    ):
        cv2 = _require_cv2()
        self._cv2 = cv2
        self.src = src
        self.threaded = threaded
        self.wait_timeout = float(wait_timeout)
        self._frame_idx = 0

        self.cap = self._open_capture(src, backend)
        if not self.cap or not self.cap.isOpened():
            raise VisionSourceError(f"Failed to open video source: {src!r}")

        if fourcc and isinstance(src, int):
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        if size is not None:
            w_req, h_req = int(size[0]), int(size[1])
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w_req)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h_req)
        else:
            w_req, h_req = 640, 480
        if fps is not None:
            self.cap.set(cv2.CAP_PROP_FPS, float(fps))
        if buffer_size is not None:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, int(buffer_size))

        self._w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or w_req
        self._h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or h_req

        self._lock = threading.Lock()
        self._latest: Optional[np.ndarray] = None
        self._running = True
        self._eof = False
        self._thread: Optional[threading.Thread] = None

        if self.threaded:
            self._thread = threading.Thread(target=self._update, daemon=True)
            self._thread.start()

    def _open_capture(self, src: Union[int, str], backend: str):
        cv2 = self._cv2
        b = backend.lower()
        if b == "v4l2":
            return cv2.VideoCapture(src, cv2.CAP_V4L2)
        if b == "gstreamer":
            return cv2.VideoCapture(src, cv2.CAP_GSTREAMER)
        if b == "ffmpeg":
            return cv2.VideoCapture(src, cv2.CAP_FFMPEG)
        if b == "dshow":
            return cv2.VideoCapture(src, cv2.CAP_DSHOW)

        if isinstance(src, int) and sys.platform.startswith("linux"):
            cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
            if cap.isOpened():
                return cap
        return cv2.VideoCapture(src)

    @property
    def size(self) -> Tuple[int, int]:
        return (self._w, self._h)

    def _update(self) -> None:
        while self._running:
            ret, img = self.cap.read()
            if ret and img is not None:
                with self._lock:
                    self._latest = img
                    self._h, self._w = img.shape[:2]
            else:
                if isinstance(self.src, str) and not self.src.startswith(("rtsp://", "http://", "https://")):
                    self._eof = True
                    break
                time.sleep(0.005)

    def read(self) -> Optional[Frame]:
        t0 = time.perf_counter()
        if not self.threaded:
            ret, img = self.cap.read()
            if not ret or img is None:
                return None
            self._h, self._w = img.shape[:2]
            self._frame_idx += 1
            return Frame(
                image=img,
                index=self._frame_idx,
                timestamp=time.time(),
                width=self._w,
                height=self._h,
                cam_wait_ms=(time.perf_counter() - t0) * 1000.0,
            )

        deadline = time.perf_counter() + self.wait_timeout
        while self._running:
            with self._lock:
                img = self._latest.copy() if self._latest is not None else None
            if img is not None:
                self._frame_idx += 1
                return Frame(
                    image=img,
                    index=self._frame_idx,
                    timestamp=time.time(),
                    width=img.shape[1],
                    height=img.shape[0],
                    cam_wait_ms=(time.perf_counter() - t0) * 1000.0,
                )
            if self._eof or time.perf_counter() >= deadline:
                return None
            time.sleep(0.002)
        return None

    def close(self) -> None:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.5)
        if self.cap is not None:
            self.cap.release()


class ArraySource(BaseSource):
    """In-memory frame source backed by an iterable of NumPy BGR images (useful for tests/replay)."""

    def __init__(self, frames: Iterable[np.ndarray], fps: Optional[float] = None):
        self._frames = list(frames)
        self._fps = fps
        self._idx = 0
        if self._frames:
            h, w = self._frames[0].shape[:2]
            self._size = (w, h)
        else:
            self._size = (0, 0)

    @property
    def size(self) -> Tuple[int, int]:
        return self._size

    def read(self) -> Optional[Frame]:
        if self._idx >= len(self._frames):
            return None
        if self._fps and self._idx > 0:
            time.sleep(1.0 / self._fps)
        img = self._frames[self._idx].copy()
        self._idx += 1
        h, w = img.shape[:2]
        self._size = (w, h)
        return Frame(
            image=img,
            index=self._idx,
            timestamp=time.time(),
            width=w,
            height=h,
            cam_wait_ms=0.0,
        )
