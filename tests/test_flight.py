import unittest

from alskit.core.exceptions import ManualOverrideError
from alskit.core.geo import offset_gps_meters
from alskit.core.types import VisionObservation
from alskit.flight import (
    Drone,
    MockBackend,
    Waypoint,
    YawMode,
    waypoints_from_matrix,
)
from alskit.flight.backends.mavlink import body_to_mavlink_frd
from alskit.flight.backends.mavros import body_to_mavros_flu


class TestBackendCoordinateSign(unittest.TestCase):
    def test_mavros_flu_conversion(self):
        # Intuitive (+fwd, +right, +up) -> MAVROS FLU (+fwd, -right, +up)
        self.assertEqual(body_to_mavros_flu(1.0, 2.0, 0.5), (1.0, -2.0, 0.5))

    def test_mavlink_frd_conversion(self):
        # Intuitive (+fwd, +right, +up) -> ArduPilot FRD (+fwd, +right, -up)
        self.assertEqual(body_to_mavlink_frd(1.0, 2.0, 0.5), (1.0, 2.0, -0.5))


class TestDroneMockFlight(unittest.TestCase):
    def test_body_moves_at_north_and_east_headings(self):
        mock = MockBackend(initial_yaw_deg=0.0, realtime=False)
        with Drone(backend=mock, yaw_mode="lock", loop_hz=20.0) as drone:
            drone.takeoff(2.0)
            drone.forward(2.0, speed=1.0)
            drone.right(1.0, speed=1.0)
            drone.up(1.0, speed=1.0)
            p = drone.pose
            self.assertIsNotNone(p)
            # Heading 0 deg (North): forward -> +y(North), right -> +x(East)
            self.assertAlmostEqual(p.x, 1.0, delta=0.2)
            self.assertAlmostEqual(p.y, 2.0, delta=0.2)
            self.assertAlmostEqual(p.z, 3.0, delta=0.2)

            # Rotate to East (90 deg) and move backward 1m -> -East
            drone.yaw(90.0)
            drone.backward(1.0, speed=1.0)
            p2 = drone.pose
            self.assertAlmostEqual(p2.x, 0.0, delta=0.25)
            self.assertAlmostEqual(p2.y, 2.0, delta=0.25)

    def test_yaw_mode_ardupilot_never_sends_condition_yaw(self):
        mock = MockBackend(realtime=False)
        dest_lat, dest_lon = offset_gps_meters(mock.home_lat, mock.home_lon, 5.0, 5.0)
        with Drone(backend=mock, yaw_mode="ardupilot", loop_hz=20.0) as drone:
            drone.takeoff(2.0)
            drone.goto(dest_lat, dest_lon, alt=2.0)
            self.assertEqual(len(mock.yaw_cmd_log), 0)
            self.assertTrue(all(cmd["ignore_yaw"] for cmd in mock.global_cmd_log))

    def test_yaw_mode_auto_rotates_and_lock_holds_yaw(self):
        mock = MockBackend(initial_yaw_deg=0.0, realtime=False)
        dest_lat, dest_lon = offset_gps_meters(mock.home_lat, mock.home_lon, 0.0, 6.0)
        with Drone(backend=mock, yaw_mode="auto", loop_hz=20.0) as drone:
            drone.takeoff(2.0)
            drone.goto(dest_lat, dest_lon, alt=2.0)
            # Heading should turn toward East (90 deg)
            self.assertGreater(len(mock.yaw_cmd_log), 0)
            self.assertAlmostEqual(drone.yaw_deg, 90.0, delta=8.0)

            # Override per-command to LOCK at 180 deg
            dest2_lat, dest2_lon = offset_gps_meters(dest_lat, dest_lon, 5.0, 0.0)
            drone.goto(dest2_lat, dest2_lon, alt=2.0, yaw=180.0)
            self.assertAlmostEqual(drone.yaw_deg, 180.0, delta=5.0)

    def test_vision_centering_auto_climb_and_drift(self):
        mock = MockBackend(realtime=False)
        wp_lat, wp_lon = offset_gps_meters(mock.home_lat, mock.home_lon, 5.0, 0.0)
        real_lat, real_lon = offset_gps_meters(wp_lat, wp_lon, 0.6, 0.4)
        mock.set_ground_target(real_lat, real_lon, label="box")

        with Drone(backend=mock, yaw_mode="auto", loop_hz=20.0) as drone:
            drone.takeoff(2.0)
            drone.goto(wp_lat, wp_lon, alt=2.0)
            # Hide target for 3.6s starting now to trigger auto-climb (climb_wait_sec=3.0)
            t0 = mock.now()
            mock.set_ground_target(real_lat, real_lon, label="box", lost_windows=[(t0 + 0.1, t0 + 3.7)])
            res = drone.center_target(tol=0.10, hold_sec=0.5, climb_max=2.0, apply_drift=True)
            self.assertTrue(res.locked)
            self.assertGreater(drone.altitude, 2.0)
            self.assertGreater(res.drift_m, 0.5)

            # Next goto should automatically incorporate the drift shift
            drone.goto(wp_lat, wp_lon, alt=1.5)
            self.assertAlmostEqual(drone.gps.lat, real_lat, delta=1e-5)
            self.assertAlmostEqual(drone.gps.lon, real_lon, delta=1e-5)

    def test_manual_override_aborts_immediately(self):
        mock = MockBackend(realtime=False)
        dest_lat, dest_lon = offset_gps_meters(mock.home_lat, mock.home_lon, 50.0, 0.0)

        with self.assertRaises(ManualOverrideError) as ctx:
            with Drone(backend=mock, loop_hz=20.0) as drone:
                drone.takeoff(2.0)
                # Inject mode change during loop via velocity command hook or before goto
                mock.set_mode("LOITER")
                drone.goto(dest_lat, dest_lon, alt=2.0)
        self.assertEqual(ctx.exception.mode, "LOITER")

    def test_waypoints_and_legacy_matrix(self):
        mock = MockBackend(realtime=False)
        p1_lat, p1_lon = offset_gps_meters(mock.home_lat, mock.home_lon, 2.0, 0.0)
        matrix = [
            [mock.home_lat, mock.home_lon, 1.0, 1, 0, 0],
            [p1_lat, p1_lon, 2.0, 1, 0, 1],
        ]
        wps = waypoints_from_matrix(matrix)
        self.assertEqual(len(wps), 2)
        self.assertEqual(wps[1].yaw, YawMode.AUTO)
        self.assertTrue(wps[1].servo)

        with Drone(backend=mock, loop_hz=20.0) as drone:
            drone.takeoff(1.5)
            drone.run_waypoints(matrix, lock_first_as_home=True, land_at_end=True)
            self.assertEqual(len(mock.servo_log), 1)
            self.assertFalse(drone.is_armed)


if __name__ == "__main__":
    unittest.main()
