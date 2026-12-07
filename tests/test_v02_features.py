from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from alskit import (
    ArraySource,
    CameraIntrinsics,
    Detection,
    Drone,
    FnDetector,
    GPSHealthError,
    GeofenceViolationError,
    Kalman,
    LinkLostError,
    LowBatteryError,
    MockBackend,
    MultiCamera,
    OffsetCalculator,
    Output,
    Pipeline,
    SafetyLimits,
    TargetState,
    TelemetryRecorder,
    VideoRecorder,
    __version__,
)
from alskit.cli import main as cli_main
from alskit.flight.backends.mavlink import enu_to_mavlink_ned
from alskit.flight.search import generate_grid_offsets, generate_spiral_offsets

HAS_CV2 = importlib.util.find_spec("cv2") is not None


class TestVisionV02(unittest.TestCase):
    def test_intrinsics_pinhole_downward_and_forward_mount(self):
        intr = CameraIntrinsics.from_fov(640, 360, hfov_deg=90.0)
        self.assertAlmostEqual(intr.fx, 320.0, places=3)
        self.assertAlmostEqual(intr.cx, 320.0, places=3)
        self.assertAlmostEqual(intr.cy, 180.0, places=3)

        # Downward pinhole with Lidar altitude=2.0m: +160px right => 1.0m right
        st = TargetState(
            detected=True,
            label="box",
            cx=480.0,
            cy=180.0,
            w=40.0,
            h=40.0,
            frame_size=(640, 360),
        )
        res_down = st.offset(intrinsics=intr, altitude_m=2.0)
        self.assertAlmostEqual(res_down.x_m, 1.0, places=3)
        self.assertAlmostEqual(res_down.y_m, 0.0, places=3)
        self.assertAlmostEqual(res_down.z_m, 2.0, places=3)

        # Forward camera mount: gate 100cm wide appears 100px wide => depth = 3.2m
        st_front = TargetState(
            detected=True,
            label="gate",
            cx=420.0,   # +100px right
            cy=130.0,   # +50px up
            w=100.0,
            h=100.0,
            frame_size=(640, 360),
        )
        res_fwd = st_front.offset(
            real_cm={"gate": 100.0},
            mount="forward",
            intrinsics=intr,
        )
        self.assertEqual(res_fwd.mount, "forward")
        self.assertAlmostEqual(res_fwd.z_m, 3.2, places=3)
        self.assertAlmostEqual(res_fwd.x_m, 1.0, places=3)
        self.assertAlmostEqual(res_fwd.up_m, 0.5, places=3)

    def test_dynamic_target_switching(self):
        frames = [np.zeros((240, 320, 3), dtype=np.uint8) for _ in range(2)]
        det = FnDetector(
            lambda _f: [
                Detection("box", 100, 100, 40, 40),
                Detection("aruco", 200, 120, 30, 30),
            ],
            priority=["box"],
        )
        seen = []
        pipe = Pipeline(
            source=ArraySource(frames),
            detect=det,
            hud=False,
            outputs=[lambda _f, t: seen.append(t.label)],
        )
        pipe.step()
        pipe.set_target(priority=["aruco"])
        pipe.step()
        pipe.close()
        self.assertEqual(seen, ["box", "aruco"])

    def test_multicamera(self):
        frames_a = [np.zeros((180, 320, 3), dtype=np.uint8) for _ in range(4)]
        frames_b = [np.zeros((180, 320, 3), dtype=np.uint8) for _ in range(4)]

        pipe_a = Pipeline(
            source=ArraySource(frames_a),
            detect=FnDetector(lambda _f: [Detection("box", 160, 90, 40, 40)]),
            track=Kalman(),
            hud=False,
        )
        pipe_b = Pipeline(
            source=ArraySource(frames_b),
            detect=FnDetector(lambda _f: [Detection("gate", 120, 80, 50, 50)]),
            offset=OffsetCalculator(real_cm={"gate": 100.0}, mount="forward"),
            hud=False,
        )
        mc = MultiCamera({"down": pipe_a, "front": pipe_b})
        mc.run_until_done()

        self.assertEqual(mc.latest_target("down").label, "box")
        self.assertEqual(mc.latest_target("front").label, "gate")
        self.assertEqual(mc.latest_target("front").mount, "forward")

    @unittest.skipUnless(HAS_CV2, "OpenCV (cv2) not installed")
    def test_video_recorder(self):
        with tempfile.TemporaryDirectory() as tmp:
            vid_path = Path(tmp) / "out.mp4"
            frames = [np.zeros((180, 320, 3), dtype=np.uint8) for _ in range(4)]
            pipe = Pipeline(
                source=ArraySource(frames),
                detect=FnDetector(lambda _f: [Detection("box", 160, 90, 40, 40)]),
                track=Kalman(),
                outputs=Output(VideoRecorder(vid_path, fps=10), hud=True),
            )
            pipe.run()
            self.assertTrue(vid_path.exists())
            self.assertGreater(vid_path.stat().st_size, 0)

    def test_pipeline_from_config_yaml(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "vision.yaml"
            cfg_path.write_text(
                "\n".join(
                    [
                        "type: vision",
                        "source:",
                        "  src: 0",
                        "  size: [320, 240]",
                        "detect:",
                        "  type: aruco",
                        "  min_size: 20",
                        "offset:",
                        "  mount: downward",
                        "  hfov_deg: 70",
                    ]
                ),
                encoding="utf-8",
            )
            # Only verify config parsing fails at Camera(0) or succeeds cleanly; use dict for Aruco + mock source check
            from alskit.core.config import load_config

            loaded = load_config(cfg_path)
            self.assertEqual(loaded["detect"]["type"], "aruco")
            self.assertEqual(loaded["offset"]["hfov_deg"], 70)


class TestFlightV02(unittest.TestCase):
    def test_enu_to_mavlink_ned_sign(self):
        self.assertEqual(enu_to_mavlink_ned(east=2.0, north=5.0, up=3.0), (5.0, 2.0, -3.0))

    def test_search_pattern_generators(self):
        spiral = generate_spiral_offsets(max_radius=2.0, step=1.0)
        self.assertGreater(len(spiral), 4)
        self.assertEqual(spiral[0], (0.0, 0.0))

        grid = generate_grid_offsets(width=4.0, height=4.0, spacing=2.0)
        self.assertEqual(len(grid), 6)

    def test_safety_limits_geofence_battery_gps_link(self):
        mock = MockBackend(realtime=False)
        limits = SafetyLimits(
            max_alt_m=5.0,
            max_radius_m=10.0,
            min_battery_v=14.0,
            low_battery_action="RTL",
            require_gps_fix=True,
            min_satellites=6,
            max_hdop=2.5,
            check_link=True,
        )

        with Drone(backend=mock, safety_limits=limits, loop_hz=20.0) as drone:
            with self.assertRaises(GeofenceViolationError):
                drone.takeoff(8.0)

            drone.takeoff(2.0)

            with self.assertRaises(GeofenceViolationError):
                drone.goto_local(20.0, 0.0, 2.0)

            # GPS health fail
            mock.set_gps_health(fix_type=1, satellites=3, hdop=5.0)
            with self.assertRaises(GPSHealthError):
                drone.goto(mock.home_lat, mock.home_lon, 2.0)
            mock.set_gps_health(fix_type=3, satellites=12, hdop=0.9)

            # Low battery triggers RTL and raises LowBatteryError
            mock.set_battery(voltage=13.5, remaining_pct=15.0)
            with self.assertRaises(LowBatteryError):
                drone.hover(0.2)
            self.assertEqual(drone.mode, "RTL")

            # Link lost check
            mock.set_mode("GUIDED")
            mock.set_battery(voltage=16.0, remaining_pct=90.0)
            mock.set_connected(False)
            with self.assertRaises(LinkLostError):
                drone.hover(0.2)

    def test_altitude_sources_and_params(self):
        mock = MockBackend(realtime=False)
        with Drone(backend=mock, altitude_source="rangefinder") as drone:
            drone.takeoff(3.0)
            mock.set_rangefinder(1.23)
            self.assertAlmostEqual(drone.altitude, 1.23, places=2)
            self.assertEqual(drone.get_param("WP_YAW_BEHAVIOR"), 1.0)
            self.assertTrue(drone.set_param("WP_YAW_BEHAVIOR", 0.0))
            self.assertEqual(drone.get_param("WP_YAW_BEHAVIOR"), 0.0)

        with Drone(backend=mock, altitude_source="baro") as drone_baro:
            self.assertAlmostEqual(drone_baro.altitude, 3.0, places=2)

    def test_indoor_goto_search_precland_and_blackbox(self):
        mock = MockBackend(realtime=False)
        mock.set_local_target(x_east=1.5, y_north=1.5, label="pad")

        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "blackbox.jsonl"
            with Drone(backend=mock, yaw_mode="lock", loop_hz=20.0, log_path=log_path) as drone:
                drone.takeoff(2.0)
                drone.goto_local(1.0, 1.0, 2.0)
                self.assertAlmostEqual(drone.pose.x, 1.0, delta=0.4)
                self.assertAlmostEqual(drone.pose.y, 1.0, delta=0.4)

                found = drone.search_spiral(max_radius=2.0, step=1.0, stop_on_detect=True)
                self.assertTrue(found)

                res = drone.land_on_target(
                    stages=(1.5, 0.6),
                    tol_stages=(0.20, 0.10),
                    hold_sec=0.3,
                    use_mavlink_plnd=True,
                )
                self.assertTrue(res.locked)
                self.assertGreater(len(mock.landing_target_log), 0)
                self.assertFalse(drone.is_armed)

            lines = log_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertGreater(len(lines), 2)
            first = json.loads(lines[0])
            self.assertIn("event", first)

    def test_drone_from_config_yaml(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "mission.yaml"
            cfg_path.write_text(
                "\n".join(
                    [
                        "type: mission",
                        "drone:",
                        "  backend: mock",
                        "  yaw_mode: lock",
                        "  altitude_source: auto",
                        "safety:",
                        "  max_alt_m: 12.0",
                        "  max_radius_m: 50.0",
                    ]
                ),
                encoding="utf-8",
            )
            with Drone.from_config(cfg_path) as drone:
                self.assertEqual(drone.limits.max_alt_m, 12.0)
                self.assertEqual(drone.limits.max_radius_m, 50.0)
                drone.takeoff(2.0)
                self.assertTrue(drone.is_armed)

    def test_telemetry_recorder_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "tele.csv"
            with TelemetryRecorder(csv_path) as rec:
                rec.log("tick", {"alt": 1.5, "vx": 0.2})
                rec.log("tick", {"alt": 1.6, "vx": 0.0})
            rows = csv_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(rows), 3)  # header + 2 rows


class TestBenchCLI(unittest.TestCase):
    def test_version_and_bench_cli(self):
        self.assertEqual(__version__, "0.2.0")
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["bench", "--frames", "60", "--flight-steps", "40"])
        self.assertEqual(code, 0)
        out = buf.getvalue()
        self.assertIn("Full Pipeline step", out)
        self.assertIn("Memory delta", out)


if __name__ == "__main__":
    unittest.main()
