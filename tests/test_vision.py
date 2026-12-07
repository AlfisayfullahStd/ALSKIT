import importlib.util
import unittest
import numpy as np

from alskit.core.types import Detection, TargetState
from alskit.vision import (
    ArraySource,
    CallbackOutput,
    FnDetector,
    HUD,
    Kalman,
    OffsetCalculator,
    Output,
    Pipeline,
)
from alskit.vision.detectors import select_best_detection

HAS_CV2 = importlib.util.find_spec("cv2") is not None


class TestVisionSubsystem(unittest.TestCase):
    def test_priority_selection(self):
        dets = [
            Detection("aruco", 100, 100, 80, 80),
            Detection("box", 200, 200, 40, 40),
        ]
        best = select_best_detection(dets, priority=["box", "aruco"])
        self.assertIsNotNone(best)
        self.assertEqual(best.label, "box")

    def test_kalman_track_and_hold(self):
        kf = Kalman(hold_frames=5)
        s1 = kf(TargetState(detected=True, label="box", cx=100.0, cy=100.0, w=50.0, h=50.0))
        self.assertTrue(s1.detected)
        self.assertEqual(s1.mode, "AI_DIRECT")
        self.assertAlmostEqual(s1.cx, 100.0, places=3)

        s2 = kf(TargetState(detected=True, label="box", cx=110.0, cy=105.0, w=50.0, h=50.0))
        self.assertEqual(s2.mode, "AI_DIRECT")
        self.assertGreater(s2.cx, 100.0)

        # Simulate 4 dropped frames -> KALMAN_HOLD
        for i in range(4):
            s_lost = kf(TargetState(detected=False))
            self.assertTrue(s_lost.detected)
            self.assertEqual(s_lost.mode, "KALMAN_HOLD")
            self.assertEqual(s_lost.lost_frames, i + 1)

        # 5th dropped frame reaches hold_frames=5 -> SEARCHING
        s_gone = kf(TargetState(detected=False))
        self.assertFalse(s_gone.detected)
        self.assertEqual(s_gone.mode, "SEARCHING")

    def test_offset_calculator_and_shorthand(self):
        # 640x360 frame, box=60px => 60cm/60px = 1.0 cm/px
        st = TargetState(
            detected=True,
            label="box",
            mode="AI_DIRECT",
            cx=340.0,  # +20px right of 320 -> +20cm
            cy=160.0,  # +20px above 180 -> +20cm forward
            w=60.0,
            h=60.0,
            frame_size=(640, 360),
        )
        res = st.offset(fwd_cm=3.3, left_cm=-1.3, real_cm={"box": 60.0})
        self.assertAlmostEqual(res.x_m, (20.0 - 1.3) / 100.0, places=4)
        self.assertAlmostEqual(res.y_m, (20.0 + 3.3) / 100.0, places=4)
        self.assertAlmostEqual(res.z_m, 6.4, places=4)
        self.assertIsNotNone(res.drop_point_px)

    def test_pipeline_with_array_source(self):
        frames = [np.zeros((360, 640, 3), dtype=np.uint8) for _ in range(4)]

        def detect_fn(frame):
            if frame.index == 2:
                return []
            return [Detection("box", cx=330.0, cy=170.0, w=60.0, h=60.0)]

        captured = []
        pipe = Pipeline(
            source=ArraySource(frames),
            detect=FnDetector(detect_fn),
            track=Kalman(hold_frames=10),
            offset=OffsetCalculator(real_cm={"box": 60.0}),
            hud=False,
            outputs=Output(CallbackOutput(lambda _f, t: captured.append(t)), hud=False),
        )
        processed = pipe.run()
        self.assertEqual(processed, 4)
        self.assertEqual(len(captured), 4)
        self.assertEqual(captured[1].mode, "KALMAN_HOLD")

    @unittest.skipUnless(HAS_CV2, "OpenCV (cv2) not installed")
    def test_pipeline_with_hud_drawing(self):
        frames = [np.zeros((360, 640, 3), dtype=np.uint8) for _ in range(2)]
        visual_frames = []

        class VisualSpy(CallbackOutput):
            is_visual = True

        out = Output(
            VisualSpy(lambda img, _t: visual_frames.append(img)),
            hud=HUD(),
        )
        pipe = Pipeline(
            source=ArraySource(frames),
            detect=FnDetector(lambda _f: [Detection("box", cx=330.0, cy=170.0, w=60.0, h=60.0)]),
            track=Kalman(hold_frames=10),
            offset=OffsetCalculator(real_cm={"box": 60.0}),
            outputs=out,
        )
        processed = pipe.run()
        self.assertEqual(processed, 2)
        self.assertEqual(len(visual_frames), 2)
        self.assertEqual(visual_frames[0].shape, (360, 640, 3))
        self.assertGreater(int(visual_frames[0].sum()), 0)


if __name__ == "__main__":
    unittest.main()
