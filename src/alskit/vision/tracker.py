"""Pure-NumPy 4-state constant-velocity Kalman tracker for ALSKIT."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional
import numpy as np

from alskit.core.types import TargetState


class BaseTracker(ABC):
    """Abstract target state smoother / occlusion predictor."""

    @abstractmethod
    def update(self, state: TargetState) -> TargetState:
        """Update tracker with the current frame's detection output."""

    @abstractmethod
    def reset(self) -> None:
        """Reset internal filter state."""

    def __call__(self, state: TargetState) -> TargetState:
        return self.update(state)


class Kalman(BaseTracker):
    """4-state [x, y, vx, vy] constant-velocity Kalman filter with occlusion hold.

    Implemented in pure NumPy so it works even without OpenCV installed,
    while matching standard OpenCV `cv2.KalmanFilter(4, 2)` equations.
    """

    def __init__(
        self,
        hold_frames: int = 10,
        process_noise: float = 1e-2,
        measurement_noise: float = 0.5,
        dt: float = 1.0,
    ):
        self.hold_frames = int(hold_frames)
        self.process_noise = float(process_noise)
        self.measurement_noise = float(measurement_noise)
        self.dt = float(dt)

        self._F = np.array(
            [
                [1.0, 0.0, self.dt, 0.0],
                [0.0, 1.0, 0.0, self.dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        self._H = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        self._Q = np.eye(4, dtype=np.float32) * self.process_noise
        self._R = np.eye(2, dtype=np.float32) * self.measurement_noise
        self._I4 = np.eye(4, dtype=np.float32)

        self._x = np.zeros((4, 1), dtype=np.float32)
        self._P = np.eye(4, dtype=np.float32)
        self._lost = self.hold_frames + 10
        self._last_w = 50.0
        self._last_h = 50.0
        self._last_label: Optional[str] = None

    def reset(self) -> None:
        self._x = np.zeros((4, 1), dtype=np.float32)
        self._P = np.eye(4, dtype=np.float32)
        self._lost = self.hold_frames + 10
        self._last_w = 50.0
        self._last_h = 50.0
        self._last_label = None

    def _predict(self) -> np.ndarray:
        self._x = self._F @ self._x
        self._P = self._F @ self._P @ self._F.T + self._Q
        return self._x

    def _correct(self, z: np.ndarray) -> np.ndarray:
        y = z - (self._H @ self._x)
        S = self._H @ self._P @ self._H.T + self._R
        K = self._P @ self._H.T @ np.linalg.inv(S)
        self._x = self._x + (K @ y)
        self._P = (self._I4 - (K @ self._H)) @ self._P
        return self._x

    def update(self, state: TargetState) -> TargetState:
        if state.detected and state.cx is not None and state.cy is not None:
            self._last_label = state.label
            self._last_w = float(state.w)
            self._last_h = float(state.h)

            if self._lost >= self.hold_frames:
                self._x = np.array(
                    [[float(state.cx)], [float(state.cy)], [0.0], [0.0]],
                    dtype=np.float32,
                )
                self._P = np.eye(4, dtype=np.float32)
                cx, cy = float(state.cx), float(state.cy)
            else:
                self._predict()
                est = self._correct(
                    np.array([[float(state.cx)], [float(state.cy)]], dtype=np.float32)
                )
                cx, cy = float(est[0, 0]), float(est[1, 0])

            self._lost = 0
            return state.with_updates(
                detected=True,
                label=self._last_label,
                mode="AI_DIRECT",
                cx=cx,
                cy=cy,
                w=self._last_w,
                h=self._last_h,
                lost_frames=0,
            )

        self._lost += 1
        if self._lost < self.hold_frames and self._last_label is not None:
            pred = self._predict()
            cx, cy = float(pred[0, 0]), float(pred[1, 0])
            return state.with_updates(
                detected=True,
                label=self._last_label,
                mode="KALMAN_HOLD",
                cx=cx,
                cy=cy,
                w=self._last_w,
                h=self._last_h,
                lost_frames=self._lost,
            )

        return state.with_updates(
            detected=False,
            label=None,
            mode="SEARCHING",
            cx=None,
            cy=None,
            lost_frames=self._lost,
        )
