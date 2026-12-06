"""Closed-loop PI visual servoing and auto-climb search controller."""

from __future__ import annotations

import collections
from dataclasses import dataclass, replace
import math
from typing import Optional
import numpy as np

from alskit.core.types import CenterResult
from alskit.flight.backends.base import FlightBackend
from alskit.flight.safety import ManualOverrideGuard


@dataclass
class VisionCenteringConfig:
    """Tunable parameters for closed-loop downward-camera centering."""

    loop_hz: float = 12.0
    max_vel: float = 0.25
    min_vel: float = 0.08
    kp_forward: float = 0.40
    ki_forward: float = 0.05
    kp_right: float = 0.40
    ki_right: float = 0.05
    max_i: float = 0.15
    deadband_m: float = 0.07
    timeout_lost: float = 0.60
    hold_tol_m: float = 0.08
    hold_req_sec: float = 1.0
    timeout_sec: float = 50.0
    climb_wait_sec: float = 3.0
    climb_vel_z: float = 0.10
    climb_max_m: float = 2.0


class PIAxis:
    """Single-axis PI velocity controller with anti-windup and minimum kick threshold."""

    def __init__(
        self,
        kp: float,
        ki: float,
        max_i: float,
        min_vel: float,
        max_vel: float,
        deadband_m: float = 0.07,
    ):
        self.kp = float(kp)
        self.ki = float(ki)
        self.max_i = float(max_i)
        self.min_vel = float(min_vel)
        self.max_vel = float(max_vel)
        self.deadband_m = float(deadband_m)
        self.integral = 0.0

    def reset(self) -> None:
        self.integral = 0.0

    def decay(self, factor: float = 0.85) -> None:
        self.integral *= float(factor)

    def update(self, error: float, dt: float) -> float:
        self.integral = float(
            np.clip(self.integral + (error * dt), -self.max_i, self.max_i)
        )
        vel = self.kp * error + self.ki * self.integral
        if abs(error) > self.deadband_m and abs(vel) < self.min_vel and abs(vel) > 1e-6:
            vel = math.copysign(self.min_vel, vel)
        elif abs(error) > self.deadband_m and abs(vel) <= 1e-6:
            vel = math.copysign(self.min_vel, error)
        return float(np.clip(vel, -self.max_vel, self.max_vel))


class VisionCenteringController:
    """Centers the drone above a detected visual target using body-frame velocity."""

    def __init__(
        self,
        backend: FlightBackend,
        safety: ManualOverrideGuard,
        config: Optional[VisionCenteringConfig] = None,
    ):
        self.backend = backend
        self.safety = safety
        self.config = config or VisionCenteringConfig()

    def run(
        self,
        initial_alt: Optional[float] = None,
        override: Optional[VisionCenteringConfig] = None,
    ) -> CenterResult:
        cfg = override or self.config
        pose = self.backend.get_pose()
        curr_alt = pose.z if pose is not None else 1.2
        base_alt = curr_alt if initial_alt is None else float(initial_alt)
        max_alt = base_alt + cfg.climb_max_m

        pi_fwd = PIAxis(
            cfg.kp_forward, cfg.ki_forward, cfg.max_i, cfg.min_vel, cfg.max_vel, cfg.deadband_m
        )
        pi_right = PIAxis(
            cfg.kp_right, cfg.ki_right, cfg.max_i, cfg.min_vel, cfg.max_vel, cfg.deadband_m
        )

        win_len = max(int(round(cfg.hold_req_sec * cfg.loop_hz)), 4)
        hist_fwd: collections.deque[float] = collections.deque(maxlen=win_len)
        hist_right: collections.deque[float] = collections.deque(maxlen=win_len)

        t_start = self.backend.now()
        last_loop = t_start
        last_seen = t_start
        last_err_f = 0.0
        last_err_r = 0.0
        is_locked = False
        period = 1.0 / max(cfg.loop_hz, 1.0)

        try:
            while (self.backend.now() - t_start) < cfg.timeout_sec:
                self.safety.check(self.backend.get_state())

                now = self.backend.now()
                dt = float(np.clip(now - last_loop, 0.02, 0.10))
                last_loop = now

                pose = self.backend.get_pose()
                curr_alt = pose.z if pose is not None else base_alt
                obs = self.backend.get_vision()
                vision_age = (now - obs.timestamp) if (obs and obs.timestamp > 0) else 999.0

                if obs is not None and obs.detected and vision_age <= cfg.timeout_lost:
                    last_seen = now
                    err_f = float(obs.forward_m)
                    err_r = float(obs.right_m)
                    last_err_f, last_err_r = err_f, err_r

                    v_fwd = pi_fwd.update(err_f, dt)
                    v_right = pi_right.update(err_r, dt)
                    self.backend.send_body_velocity(forward=v_fwd, right=v_right, up=0.0)

                    hist_fwd.append(err_f)
                    hist_right.append(err_r)
                    if (
                        len(hist_fwd) == hist_fwd.maxlen
                        and max(abs(x) for x in hist_fwd) < cfg.hold_tol_m
                        and max(abs(x) for x in hist_right) < cfg.hold_tol_m
                    ):
                        is_locked = True
                        break
                else:
                    pi_fwd.decay(0.85)
                    pi_right.decay(0.85)
                    hist_fwd.clear()
                    hist_right.clear()

                    time_lost = now - last_seen
                    vz = 0.0
                    if time_lost >= cfg.climb_wait_sec and curr_alt < max_alt:
                        vz = cfg.climb_vel_z
                    self.backend.send_body_velocity(forward=0.0, right=0.0, up=vz)

                self.backend.sleep(period)
        finally:
            self.backend.send_body_velocity(forward=0.0, right=0.0, up=0.0)
            self.backend.sleep(0.2)

        return CenterResult(
            locked=is_locked,
            gps=self.backend.get_gps(),
            err_forward_m=last_err_f,
            err_right_m=last_err_r,
            drift_m=0.0,
            elapsed_s=max(0.0, self.backend.now() - t_start),
        )
