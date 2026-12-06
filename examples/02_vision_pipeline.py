"""Contoh 2: Vision deklaratif dengan Pipeline (otomatis hitung FPS, latency, & cleanup)."""

from alskit.vision import (
    Camera,
    Kalman,
    MJPEGStream,
    MediaMTX,
    OffsetCalculator,
    Pipeline,
    RosTopic,
    Yolo,
)

Pipeline(
    source=Camera(0, size=(640, 360)),
    detect=Yolo("model/yui.engine", conf=0.30, priority=["box", "aruco"], min_size={"aruco": 50}),
    track=Kalman(hold_frames=10),
    offset=OffsetCalculator(real_cm={"box": 60, "aruco": 50}, offset_fwd_cm=3.3, offset_left_cm=-1.3),
    hud=True,
    outputs=[
        MediaMTX("rtsp://localhost:8554/cam", fps=25, encoder="auto"),
        MJPEGStream(port=5000),  # opsional fallback browser
        RosTopic("/drone/detections"),
    ],
).run()
