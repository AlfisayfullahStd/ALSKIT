"""Contoh 1: Vision detection + Kalman + MediaMTX + ROS2 topic dalam ~15 baris."""

from alskit.vision import Camera, Kalman, Output, Yolo

cam = Camera(0, size=(640, 360))
yolo = Yolo(
    "model/yui.engine",
    imgsz=640,
    conf=0.30,
    priority=["box", "aruco"],
    min_size={"aruco": 50},
)
kalman = Kalman(hold_frames=10)
out = Output(
    mtx="rtsp://localhost:8554/cam",
    topic="/drone/detections",
    hud=True,
)

try:
    for frame in cam:
        det = yolo(frame)
        det = kalman(det)
        det = det.offset(
            fwd_cm=3.3,
            left_cm=-1.3,
            real_cm={"box": 60, "aruco": 50},
        )
        out.send(frame, det)
except KeyboardInterrupt:
    pass
finally:
    out.close()
    cam.close()
