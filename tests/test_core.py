import math
import unittest

from alskit.core.geo import (
    bearing_deg,
    body_to_enu,
    compass_yaw_deg_to_enu_rad,
    enu_to_body,
    gps_delta_meters,
    haversine_distance,
    offset_gps_meters,
    quat_to_compass_yaw_deg,
    wrap_angle_180,
    wrap_angle_360,
)
from alskit.core.types import Detection, TargetState


class TestGeoHelpers(unittest.TestCase):
    def test_wrap_angles(self):
        self.assertAlmostEqual(wrap_angle_360(-90.0), 270.0)
        self.assertAlmostEqual(wrap_angle_360(450.0), 90.0)
        self.assertAlmostEqual(wrap_angle_180(270.0), -90.0)
        self.assertAlmostEqual(wrap_angle_180(-270.0), 90.0)

    def test_offset_and_haversine_and_bearing(self):
        lat0, lon0 = -7.95236071, 112.61381494
        lat_n, lon_e = offset_gps_meters(lat0, lon0, north_m=10.0, east_m=0.0)
        dist = haversine_distance(lat0, lon0, lat_n, lon_e)
        self.assertAlmostEqual(dist, 10.0, delta=0.05)
        self.assertAlmostEqual(bearing_deg(lat0, lon0, lat_n, lon_e), 0.0, delta=0.5)

        lat2, lon2 = offset_gps_meters(lat0, lon0, north_m=0.0, east_m=15.0)
        self.assertAlmostEqual(bearing_deg(lat0, lon0, lat2, lon2), 90.0, delta=0.5)
        dn, de = gps_delta_meters(lat0, lon0, lat2, lon2)
        self.assertAlmostEqual(dn, 0.0, delta=0.05)
        self.assertAlmostEqual(de, 15.0, delta=0.05)

    def test_body_enu_roundtrip(self):
        for yaw in (0.0, 45.0, 90.0, 180.0, 270.0, 315.0):
            e, n = body_to_enu(3.0, -1.5, yaw)
            f, r = enu_to_body(e, n, yaw)
            self.assertAlmostEqual(f, 3.0, places=6)
            self.assertAlmostEqual(r, -1.5, places=6)

        # Facing North (0 deg): +forward = +North, +right = +East
        e, n = body_to_enu(2.0, 1.0, 0.0)
        self.assertAlmostEqual(e, 1.0, places=6)
        self.assertAlmostEqual(n, 2.0, places=6)

        # Facing East (90 deg): +forward = +East, +right = -North (South)
        e, n = body_to_enu(2.0, 1.0, 90.0)
        self.assertAlmostEqual(e, 2.0, places=6)
        self.assertAlmostEqual(n, -1.0, places=6)

    def test_quaternion_compass_conversion(self):
        # ENU yaw = 0 rad (facing East) -> compass = 90 deg
        self.assertAlmostEqual(quat_to_compass_yaw_deg(0.0, 0.0, 0.0, 1.0), 90.0, places=5)
        # ENU yaw = +90 deg (facing North) -> quat(z=sin(45), w=cos(45)) -> compass = 0 deg
        s = math.sin(math.pi / 4.0)
        c = math.cos(math.pi / 4.0)
        self.assertAlmostEqual(quat_to_compass_yaw_deg(0.0, 0.0, s, c), 0.0, places=5)
        self.assertAlmostEqual(compass_yaw_deg_to_enu_rad(0.0), math.pi / 2.0, places=5)


class TestTypes(unittest.TestCase):
    def test_target_state_payload(self):
        st = TargetState(
            detected=True,
            label="box",
            mode="AI_DIRECT",
            cx=320.0,
            cy=180.0,
            w=60.0,
            h=60.0,
            x_m=0.05,
            y_m=-0.02,
            z_m=1.2,
            detections=[Detection("box", 320.0, 180.0, 60.0, 60.0, 0.95)],
            ai_ms=4.5,
            comp_ms=6.2,
            cam_wait_ms=0.3,
            frame_index=7,
            timestamp=100.0,
        )
        payload = st.to_payload()
        self.assertEqual(payload["frame"], 7)
        self.assertTrue(payload["detected"])
        self.assertEqual(payload["tracking_mode"], "AI_DIRECT")
        self.assertEqual(payload["x_m"], 0.05)
        self.assertEqual(payload["y_m"], -0.02)
        self.assertEqual(len(payload["all_detections"]), 1)


if __name__ == "__main__":
    unittest.main()
