# Panduan Testing, Profiling Efisiensi, & ArduPilot SITL

Untuk memastikan kode misi dan framework tetap bebas bug sekaligus hemat CPU/RAM di companion computer (Jetson/Mini-PC), gunakan alur pengujian bertingkat berikut:

---

## 1. Automated Unit Tests (`unittest` / `pytest`)

Jalankan seluruh test suite di laptop (tanpa hardware, tanpa ROS2, selesai dalam beberapa detik):
```bash
python -m unittest discover -s tests -v
```

Jika sudah menginstall extra `dev` (`pip install -e ".[dev]"`):
```bash
pytest --cov=alskit --cov-report=term-missing
ruff check src tests
mypy src/alskit
```

---

## 2. Benchmark Kecepatan & Cek Memory Leak (`alskit bench`)

Jalankan benchmark bawaan untuk mengukur overhead murni framework (Kalman, OffsetCalculator, HUD, Pipeline, loop kontrol flight) dan pertumbuhan memori (`tracemalloc`):
```bash
alskit bench --frames 300
```
*(Di Windows jika `Scripts/` belum ada di `PATH`, gunakan `python -m alskit.cli bench --frames 300`.)*

Kamu juga bisa menjadikannya quality gate di CI dengan `--fail-ms`:
```bash
alskit bench --frames 300 --fail-ms 5.0
```

---

## 3. Simulasi Firmware Asli dengan ArduPilot SITL

`MockBackend` memverifikasi logika Python, tetapi **ArduPilot SITL** memverifikasi perilaku EKF, `type_mask`, `WP_YAW_BEHAVIOR`, dan `CONDITION_YAW` yang sesungguhnya.

1. Jalankan ArduCopter SITL di Linux / WSL2:
   ```bash
   sim_vehicle.py -v ArduCopter --console --map
   ```
2. Uji script langsung lewat MAVLink (`udp:127.0.0.1:14550`):
   ```bash
   python examples/07_sitl_ardupilot.py
   ```
3. Uji simulasi **RC Override**: saat drone sedang bergerak di SITL, ketik `mode LOITER` di konsol SITL dan pastikan script Python langsung berhenti melempar `ManualOverrideError`.
4. Uji Vision dengan **Replay Video**: rekam video lapangan (`flight_cam.mp4`) lalu jalankan:
   ```bash
   alskit vision --model model/yui.engine --source flight_cam.mp4 --mtx rtsp://localhost:8554/cam --record logs/replay_hud.mp4
   ```

---

## 4. Checklist Sebelum Terbang (Props OFF -> Props ON)

1. `alskit doctor` — pastikan semua modul, CUDA/TensorRT, dan `ffmpeg` encoder (`h264_nvenc`/`libx264`) terbaca `[OK]`.
2. **Props OFF di meja:**
   - Gerakkan target di depan kamera -> cek tanda `x_m` (`+` kanan) dan `y_m` (`+` depan) sudah sesuai orientasi fisik kamera.
   - Pastikan `SafetyLimits` (`max_alt_m`, `max_radius_m`, `min_battery_v`) aktif.
   - Uji ubah switch RC dari `GUIDED` ke `LOITER` -> script harus langsung berhenti.
3. Aktifkan `log_path="logs/flight.jsonl"` dan `record="logs/hud.mp4"` agar setiap uji terbang memiliki rekaman video + data blackbox lengkap.
