# ALSKIT (`alskit` v0.2.0)

Framework Python lengkap, modular, dan siap di-install lewat `pip` untuk **Computer Vision Drone (YOLO + Kalman + MediaMTX/RTSP + Video Recorder + ROS2)** dan **Kontrol Penerbangan ArduPilot (MAVROS / Direct MAVLink / Mock Simulator)**.

Dirancang agar boilerplate 300+ baris berubah menjadi script misi 15-25 baris yang ringkas, aman terhadap RC override / geofence / baterai rendah, dan bebas bingung sumbu koordinat.

---

## Fitur Utama

- **Vision dalam 10-15 Baris:** `Camera`, `Yolo` (`.pt` / `.onnx` / `.engine` TensorRT), `ArucoDetector`, `FnDetector`, `Kalman` (4-state pure NumPy), `OffsetCalculator` (kamera **bawah** & kamera **depan** + fusi intrinsics/Lidar), `HUD`, `MultiCamera`, dan `Output`.
- **Streaming + Rekaman Bersamaan:** `MediaMTX` RTSP non-blocking (`h264_nvenc` / `h264_v4l2m2m` / `libx264`), `MJPEGStream`, `VideoRecorder` (`.mp4` background thread), dan `RosTopic`.
- **Dynamic Target Switching:** Ganti prioritas deteksi (`pipeline.set_target(priority=["aruco"])`) di tengah misi tanpa restart node vision.
- **Kontrol Drone Intuitif:** Konsisten memakai `+forward` (maju), `-forward` (mundur), `+right` (kanan), `-right` (kiri), `+up` (naik), `-up` (turun) — otomatis diterjemahkan ke FLU (MAVROS) atau FRD (ArduPilot MAVLink).
- **3 Mode Yaw Eksplisit:** `"ardupilot"`, `"auto"`, `"lock"`, atau override sudut/mode per perintah (`drone.goto(..., yaw=90)`).
- **Safety Envelope & Sensor Real-World:**
  - `ManualOverrideGuard`: langsung stop jika RC pindah ke `LOITER`/`POSHOLD`/`RTL`/`LAND`/`STABILIZE`/`ALT_HOLD`.
  - `SafetyLimits`: geofence `max_alt_m`, `max_radius_m`, failsafe `min_battery_v` / `min_battery_pct`, dan `require_gps_fix`.
  - Telemetri `rangefinder_m` (Lidar dengan `altitude_source="auto"|"rangefinder"|"baro"`), `battery`, `gps_health`, serta blackbox `TelemetryRecorder` (`.jsonl`/`.csv`).
- **Misi Indoor & Lapangan Lengkap:** `goto_local()` (non-GPS), `search_spiral()`, `search_grid()`, `land_on_target()` (multi-stage + MAVLink `LANDING_TARGET`), `get_param()` / `set_param()`, dan konfigurasi YAML (`alskit run mission.yaml`).
- **Testing & Benchmark Terintegrasi:** `alskit doctor`, `alskit bench`, dan `MockBackend` untuk simulasi offline.

---

## Instalasi via `pip`

```bash
# 1. Install core dari folder project (mode editable)
pip install -e .

# 2. Dengan semua fitur opsional (OpenCV, Ultralytics, Flask, pymavlink, PyYAML)
pip install -e ".[all]"

# 3. Atau pilih per kebutuhan:
pip install -e ".[vision,config]"   # YOLO, OpenCV, YAML
pip install -e ".[mavlink]"         # Direct ArduPilot MAVLink tanpa ROS2
pip install -e ".[dev]"             # pytest, ruff, mypy
```

> **Catatan ROS2 / Jetson:** Gunakan venv `--system-site-packages` lalu `pip install -e . --no-deps` agar `rclpy` & OpenCV/PyTorch bawaan Jetson tidak tertimpa. Detailnya ada di [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md).

---

## Quickstart 1: Vision + Kalman + MediaMTX + Record + ROS2

```python
from alskit.vision import Camera, Kalman, Output, Yolo

cam    = Camera(0, size=(640, 360))
yolo   = Yolo("model/yui.engine", conf=0.30, priority=["box", "aruco"], min_size={"aruco": 50})
kalman = Kalman(hold_frames=10)
out    = Output(
    mtx="rtsp://localhost:8554/cam",
    topic="/drone/detections",
    record="logs/flight.mp4",
    hud=True,
)

for frame in cam:
    det = yolo(frame)
    det = kalman(det)
    det = det.offset(fwd_cm=3.3, left_cm=-1.3, real_cm={"box": 60, "aruco": 50})
    out.send(frame, det)
```

Atau jalankan langsung dari YAML:
```bash
alskit run examples/vision_config.yaml
```

---

## Quickstart 2: Misi Drone + Safety + Search + Precision Landing

```python
from alskit import Drone, SafetyLimits, ManualOverrideError

limits = SafetyLimits(max_alt_m=15.0, max_radius_m=80.0, min_battery_v=14.2)

try:
    with Drone(
        backend="mavros",
        yaw_mode="auto",
        altitude_source="auto",
        safety_limits=limits,
        log_path="logs/blackbox.jsonl",
    ) as drone:
        drone.wait_guided()
        drone.lock_home(ref_lat=-7.95236071, ref_lon=112.61381494)
        drone.takeoff(1.5)

        drone.forward(2.0)
        drone.goto(-7.95261362, 112.61375264, alt=3.0)

        if not (drone.vision and drone.vision.detected):
            drone.search_spiral(max_radius=4.0, step=1.0)

        drone.center_target(tol=0.10, climb_max=2.0, apply_drift=True)
        drone.servo(ch=5, pwm=1300)
        drone.land_on_target(stages=(2.0, 1.0, 0.5))
except ManualOverrideError as e:
    print(f"Pilot mengambil alih via RC ({e.mode}).")
```

Coba simulasi & benchmark offline sekarang:
```bash
python examples/05_dry_run_mock.py
python examples/06_indoor_search_and_precland.py
python -m alskit.cli bench --frames 300
```

---

## Dokumentasi Lengkap

- [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md) — Instalasi `pip`, venv ROS2/Jetson, MediaMTX, `alskit doctor`.
- [docs/VISION.md](docs/VISION.md) — `Camera`, `Yolo`, `Kalman`, kamera depan vs bawah, intrinsics, `MultiCamera`, `VideoRecorder`, YAML config.
- [docs/FLIGHT.md](docs/FLIGHT.md) — Konvensi sumbu, mode Yaw, `SafetyLimits`, Lidar/Baterai, `goto_local`, `search_spiral`/`search_grid`, `land_on_target`, param helper.
- [docs/TESTING_AND_SITL.md](docs/TESTING_AND_SITL.md) — Unit test, `alskit bench`, `ruff`/`mypy`, ArduPilot SITL, dan checklist bench test.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Struktur package dan cara membuat custom plugin/backend.
