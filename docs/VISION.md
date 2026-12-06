# Dokumentasi Vision & Streaming (`alskit.vision`)

Modul `alskit.vision` menggantikan ratusan baris kode kamera thread, YOLO inference, Kalman filter, kalkulasi offset, HUD OpenCV, Flask MJPEG, MediaMTX RTSP, dan ROS2 publisher dengan blok bangunan yang ringkas dan dapat dirangkai bebas.

---

## 1. Dua Gaya Penulisan

### Gaya A: Loop Singkat (Fleksibel kalau mau selipkan logika custom)
```python
from alskit.vision import Camera, Kalman, Output, Yolo

cam    = Camera(0, size=(640, 360))
yolo   = Yolo("model/yui.engine", conf=0.30, priority=["box", "aruco"], min_size={"aruco": 50})
kalman = Kalman(hold_frames=10)
out    = Output(mtx="rtsp://localhost:8554/cam", topic="/drone/detections", hud=True)

for frame in cam:
    det = yolo(frame)
    det = kalman(det)
    det = det.offset(fwd_cm=3.3, left_cm=-1.3, real_cm={"box": 60, "aruco": 50})
    out.send(frame, det)
```

### Gaya B: `Pipeline` Deklaratif
```python
from alskit.vision import Camera, Kalman, MediaMTX, OffsetCalculator, Pipeline, RosTopic, Yolo

Pipeline(
    source=Camera(0, size=(640, 360)),
    detect=Yolo("model/yui.engine", conf=0.30, priority=["box", "aruco"], min_size={"aruco": 50}),
    track=Kalman(hold_frames=10),
    offset=OffsetCalculator(real_cm={"box": 60, "aruco": 50}, offset_fwd_cm=3.3, offset_left_cm=-1.3),
    hud=True,
    outputs=[
        MediaMTX("rtsp://localhost:8554/cam", fps=25),
        RosTopic("/drone/detections"),
    ],
).run()
```

---

## 2. Referensi Komponen

### `Camera(src=0, size=(640, 360), fourcc="MJPG", fps=None, backend="auto", buffer_size=1, threaded=True)`
- `src`: Index kamera (`0`, `1`), path file video (`"test.mp4"`), URL RTSP, atau GStreamer pipeline.
- `threaded=True`: Mengambil frame di background thread sehingga `read()` selalu mendapat frame terbaru tanpa antrean buffer lama (zero-wait shutter).
- Di Linux dengan `src` integer, otomatis mencoba `CAP_V4L2` terlebih dahulu lalu fallback ke default.

### `Yolo(model, imgsz=640, conf=0.30, priority=None, classes=None, min_size=None, min_box_px=14, max_area_ratio=0.95)`
- Mendukung format `.pt`, `.onnx`, maupun TensorRT `.engine`.
- `priority=["box", "aruco"]`: Memilih target berdasarkan urutan prioritas substring nama kelas, lalu area bounding box terbesar.
- `min_size={"aruco": 50}`: Menolak deteksi jika lebar/tinggi kurang dari batas piksel tertentu.
- `classes=["box", "aruco"]`: Whitelist kelas tertentu saja.

### `ArucoDetector(dictionary="DICT_4X4_50", min_size=20)`
Detektor marker ArUco murni OpenCV (tanpa model AI). Menghasilkan label `aruco_<id>`.

### `FnDetector(fn, priority=None)`
Membungkus fungsi Python biasa menjadi detektor kompatibel ALSKIT (misalnya deteksi warna HSV atau simulasi):
```python
from alskit.vision import Detection, FnDetector

def detect_red(frame):
    # ... proses frame.image ...
    return [Detection(label="red_pad", cx=320, cy=180, w=50, h=50)]

detector = FnDetector(detect_red)
```

### `Kalman(hold_frames=10, process_noise=1e-2, measurement_noise=0.5, dt=1.0)`
Filter Kalman 4-state `[x, y, vx, vy]` berbasis NumPy murni:
- Saat target terdeteksi: mode menjadi `"AI_DIRECT"` (`lost_frames=0`).
- Saat target hilang sementara (`lost_frames < hold_frames`): memprediksi posisi berdasar kecepatan terakhir dengan mode `"KALMAN_HOLD"`.
- Saat hilang melewati `hold_frames`: reset dan mode kembali `"SEARCHING"`.

### `OffsetCalculator` / `det.offset(...)`
Menghitung posisi metrik target terhadap titik pusat kamera dan offset mounting kamera-ke-dropper:
- `real_cm`: Dictionary ukuran nyata objek dalam cm (contoh `{"box": 60, "aruco": 50}`) atau satu angka float.
- `fwd_cm` / `offset_fwd_cm`: Offset dropper terhadap kamera ke arah depan (+cm).
- `left_cm` / `offset_left_cm`: Offset dropper terhadap kamera ke arah kiri (+cm, negatif berarti kanan).
- Output di `TargetState`:
  - `x_m`: Offset horizontal kanan (+) / kiri (-) dalam meter.
  - `y_m`: Offset horizontal depan (+) / belakang (-) dalam meter.
  - `z_m`: Estimasi jarak/ketinggian berbasis skala piksel (`cam_w * cm_per_px / 100`).
  - `drop_point_px`: Koordinat piksel titik jatuh payload.

### `Output(...)` & Output Individual
- `MediaMTX(url, fps=25, encoder="auto", bitrate="1500k", transport="tcp")`: Push RTSP H.264 non-blocking via `ffmpeg`.
- `MJPEGStream(host="0.0.0.0", port=5000, quality=40, fps=25)`: Server HTTP MJPEG ringan berbasis Flask.
- `VideoRecorder(path="logs/flight.mp4", fps=25, codec="mp4v")`: Rekam video HUD di background thread tanpa memperlambat AI loop (bisa juga lewat `Output(..., record="logs/flight.mp4")`).
- `RosTopic(topic="/drone/detections", best_effort=True)`: Publish JSON ke ROS2 topic.
- `Window(title="ALSKIT Vision", quit_key="q")`: Preview window OpenCV lokal.
- `CallbackOutput(fn)` atau cukup pass fungsi `fn(frame, target)` ke `Pipeline(outputs=[...])`.

---

## 3. Fitur Lanjutan Vision (v0.2.0)

### Kamera Depan (`mount="forward"`) & Pinhole Intrinsics + Lidar
Untuk misi melewati gawang atau menghindari halangan, gunakan `mount="forward"` sehingga `OffsetCalculator` menghitung `x_m` (+kanan), `up_m` (+atas), dan `z_m` (jarak kedalaman):
```python
from alskit.vision import CameraIntrinsics, OffsetCalculator

intr = CameraIntrinsics.from_fov(width=640, height=360, hfov_deg=70.0)
offset_front = OffsetCalculator(real_cm={"gate": 120.0}, mount="forward", intrinsics=intr)
```
Untuk kamera **bawah**, jika `intrinsics` diberikan dan `altitude_m` dari Lidar diteruskan lewat `altitude_provider=lambda: drone.rangefinder_m` di `Pipeline`, perhitungan `x_m/y_m` memakai proyeksi pinhole akurat tanpa bergantung pada ukuran kotak bounding box.

### Dynamic Target Switching & Multi-Kamera
- Ganti target di tengah misi: `pipeline.set_target(priority=["aruco"], min_size={"aruco": 40})`
- Jalankan 2 kamera sekaligus (bawah + depan):
  ```python
  from alskit.vision import MultiCamera

  with MultiCamera({"down": pipe_down, "front": pipe_front}) as cams:
      t_down = cams.latest_target("down")
      t_front = cams.latest_target("front")
  ```

### Menjalankan dari YAML Config
Lihat [examples/vision_config.yaml](../examples/vision_config.yaml), lalu jalankan:
```bash
alskit run examples/vision_config.yaml
```

---

## 4. Format JSON ROS2 Payload (`/drone/detections`)

`TargetState.to_payload()` menghasilkan struktur JSON yang kompatibel 100% dengan controller lama maupun controller baru:
```json
{
  "timestamp": 1733500000.1234,
  "frame": 42,
  "detected": true,
  "label": "box",
  "tracking_mode": "AI_DIRECT",
  "x_m": 0.125,
  "y_m": -0.042,
  "z_m": 2.45,
  "latency_ms": 8.41,
  "ai_ms": 6.12,
  "cam_wait_ms": 0.21,
  "all_detections": [
    {"label": "box", "cx": 332.0, "cy": 185.0, "w": 62.0, "h": 60.0, "conf": 0.91}
  ]
}
```
