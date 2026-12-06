"""Contoh 5: Simulasi offline lengkap (tanpa ROS2, tanpa kamera fisik, tanpa drone).

Jalankan langsung:
    python examples/05_dry_run_mock.py
"""

import numpy as np

from alskit import (
    ArraySource,
    Detection,
    Drone,
    FnDetector,
    Kalman,
    MockBackend,
    OffsetCalculator,
    Pipeline,
)
from alskit.core.geo import offset_gps_meters


def demo_vision_offline():
    print("=== 1. Offline Vision Pipeline (ArraySource + FnDetector + Kalman + Offset) ===")
    blank_frames = [np.zeros((360, 640, 3), dtype=np.uint8) for _ in range(5)]

    def fake_detect(frame):
        # Simulasi frame ke-3 target sempat hilang (ditutup awan/blur) -> Kalman tetap HOLD!
        if frame.index == 3:
            return []
        return [Detection(label="box", cx=350.0 + frame.index * 2, cy=160.0, w=60.0, h=60.0)]

    logs = []
    pipe = Pipeline(
        source=ArraySource(blank_frames),
        detect=FnDetector(fake_detect, priority=["box"]),
        track=Kalman(hold_frames=10),
        offset=OffsetCalculator(real_cm={"box": 60.0}, offset_fwd_cm=3.3, offset_left_cm=-1.3),
        hud=False,
        outputs=[lambda _f, t: logs.append(t.to_payload())],
    )
    pipe.run()
    for row in logs:
        print(
            f"  Frame {row['frame']}: mode={row['tracking_mode']:<11} "
            f"label={row['label']} x_m={row['x_m']} y_m={row['y_m']} z_m={row['z_m']}"
        )


def demo_flight_offline():
    print("\n=== 2. Offline Flight Mission (MockBackend + Body Moves + Vision + Servo) ===")
    home_lat, home_lon = -7.95236071, 112.61381494
    target_lat, target_lon = offset_gps_meters(home_lat, home_lon, north_m=10.0, east_m=4.0)
    # Target nyata bergeser 0.8m ke utara dari koordinat teoretis
    real_target_lat, real_target_lon = offset_gps_meters(target_lat, target_lon, north_m=0.8, east_m=0.0)

    mock = MockBackend(home_lat=home_lat, home_lon=home_lon, realtime=False)
    mock.set_ground_target(real_target_lat, real_target_lon, label="box")

    with Drone(backend=mock, yaw_mode="auto") as drone:
        drone.wait_guided()
        drone.takeoff(2.0)
        print(f"  Takeoff OK | pose={drone.pose}")

        drone.forward(2.0, speed=0.8)
        drone.right(1.0, speed=0.8)
        print(f"  After forward(2)+right(1) | pose={drone.pose}")

        drone.goto(target_lat, target_lon, alt=2.0)
        res = drone.center_target(tol=0.10, hold_sec=0.5, apply_drift=True)
        print(
            f"  Vision Centering | locked={res.locked} err=({res.err_forward_m:+.3f}m, {res.err_right_m:+.3f}m) "
            f"drift={res.drift_m:.3f}m"
        )

        drone.servo(ch=5, pwm=1300)
        print(f"  Servo triggered | log={mock.servo_log}")

        drone.land()
        print(f"  Landed | armed={drone.is_armed} mode={drone.mode}")


if __name__ == "__main__":
    demo_vision_offline()
    demo_flight_offline()
