# Panduan Instalasi & Setup (`GETTING_STARTED`)

## 1. Instalasi lewat `pip`

### Install dari folder lokal (Editable Mode)
Cocok saat kamu masih mengembangkan script misi atau memodifikasi framework:
```bash
cd ALSKIT
pip install -e .
```

### Install dengan modul opsional (`extras`)
`alskit` sengaja hanya mewajibkan `numpy` di core agar tetap ringan di mesin apa pun. Tambahkan extra sesuai kebutuhan:

| Perintah | Yang Diinstall | Kapan Dipakai |
| :--- | :--- | :--- |
| `pip install -e .` | Core + `MockBackend` + `Kalman` + `CLI` | Testing, simulasi offline, atau env yang sudah punya OpenCV/YOLO dari sistem |
| `pip install -e ".[vision]"` | `opencv-python`, `ultralytics` | PC/Laptop untuk detection YOLO & ArUco |
| `pip install -e ".[web]"` | `flask` | Jika memakai `MJPEGStream` |
| `pip install -e ".[mavlink]"` | `pymavlink` | Jika ingin kontrol ArduPilot langsung tanpa ROS2/MAVROS |
| `pip install -e ".[all]"` | Semua di atas | Workstation lengkap |

### Install dari GitHub / Wheel di PC atau Drone lain
Jika repo ini di-push ke GitHub, di Jetson/companion computer tinggal jalankan:
```bash
pip install "git+https://github.com/AlfisayfullahStd/ALSKIT.git"
```
Atau build file `.whl` sekali lalu copy ke drone:
```bash
pip install build
python -m build
pip install dist/alskit-0.2.0-py3-none-any.whl
```

---

## 2. Rilis Otomatis ke PyPI (GitHub Actions Trusted Publishing)

Repository ini sudah dilengkapi [.github/workflows/publish.yml](../.github/workflows/publish.yml) untuk auto-test, build, validasi `twine`, dan upload ke PyPI setiap kali kamu push git tag versi (misal `v0.2.0`).

### Setup 1 Kali di PyPI & GitHub:
1. Buka **PyPI → Your Account → Publishing → Add a new pending publisher** (atau di menu **Publishing** project jika sudah pernah upload).
2. Isi:
   - **PyPI Project Name:** `alskit` (atau nama paket di `pyproject.toml`)
   - **Owner & Repository:** akun/nama repo GitHub kamu
   - **Workflow name:** `publish.yml`
   - **Environment name:** `pypi`
3. Di GitHub repo, buka **Settings → Environments → New environment**, beri nama **`pypi`** (opsional: aktifkan rule perlindungan sebelum rilis).

### Cara Rilis Versi Baru:
```bash
# 1. Update versi di pyproject.toml & src/alskit/__init__.py, lalu commit
git tag v0.2.0
git push origin main --tags
```
GitHub Actions otomatis menjalankan unit test, benchmark, `python -m build`, `twine check`, lalu mengupload ke PyPI tanpa perlu token manual!

---

## 3. Integrasi dengan ROS2 & Jetson (Orin / Xavier / Nano)

Di Jetson atau Ubuntu dengan ROS2 (`humble`/`jazzy`), `rclpy`, `mavros_msgs`, dan OpenCV/TensorRT biasanya sudah terinstall di level sistem (atau via wheel NVIDIA khusus JetPack).

**Tips penting agar tidak bentrok:**
1. Buat virtual environment dengan `--system-site-packages`:
   ```bash
   python3 -m venv ~/drone_venv --system-site-packages
   source ~/drone_venv/bin/activate
   ```
2. Source ROS2 terlebih dahulu sebelum menjalankan script:
   ```bash
   source /opt/ros/humble/setup.bash
   ```
3. Install `alskit` tanpa menimpa OpenCV/PyTorch bawaan Jetson:
   ```bash
   pip install -e . --no-deps
   ```
   *(Flag `--no-deps` memastikan `pip` tidak menimpa PyTorch/OpenCV CUDA bawaan Jetson dengan versi CPU dari PyPI.)*

---

## 3. Setup MediaMTX + FFmpeg untuk Video Streaming

Agar `Output(mtx="rtsp://localhost:8554/cam")` bisa mem-publish stream H.264 low-latency:

1. **Jalankan MediaMTX server** (bisa di companion computer drone atau ground station):
   - Download binary `mediamtx` sesuai arsitektur (`linux_arm64` untuk Jetson/Raspberry Pi, `linux_amd64` untuk PC), lalu jalankan:
     ```bash
     ./mediamtx
     ```
   - Port default RTSP: `8554`, WebRTC browser: `8889`, HLS: `8888`.
2. **Pastikan `ffmpeg` terinstall:**
   ```bash
   sudo apt install ffmpeg
   ```
   `alskit.vision.MediaMTX(encoder="auto")` otomatis mendeteksi encoder terbaik di mesinmu (`h264_nvenc` -> `h264_v4l2m2m` -> `libx264`).
3. **Buka stream dari Ground Control / Laptop:**
   - **Browser (WebRTC ultra-low latency):** `http://<IP_DRONE>:8889/cam`
   - **VLC / ffplay (RTSP):** `rtsp://<IP_DRONE>:8554/cam`

---

## 4. Verifikasi dengan `alskit doctor`

Jalankan perintah berikut untuk mengecek semua dependency, CUDA, `ffmpeg`, `mediamtx`, dan ROS2 sekaligus:
```bash
alskit doctor
```

Contoh output:
```text
ALSKIT Environment Doctor (alskit v0.1.0)
--------------------------------------------------------
Python       : 3.12.x (...)
[OK] numpy       : 1.26.4         (Core math & Kalman)
[OK] cv2         : 4.10.0         (OpenCV camera & HUD)
[OK] ultralytics : 8.3.0          (YOLO detector)
[--] flask       : missing        (MJPEG HTTP stream)
[OK] pymavlink   : 2.4.41         (Direct MAVLink backend)
[OK] rclpy       : installed      (ROS2 runtime)
[OK] mavros_msgs : installed      (ROS2 MAVROS messages)
[OK] ffmpeg      : /usr/bin/ffmpeg (h264_nvenc, libx264)
--------------------------------------------------------
```
