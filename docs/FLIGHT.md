# Dokumentasi Kontrol Penerbangan ArduPilot (`alskit.flight`)

Modul `alskit.flight` dibuat supaya kamu tidak perlu lagi bertarung dengan:
- `type_mask` MAVROS / MAVLink yang rawan salah bit,
- perbedaan sumbu FLU (MAVROS) vs FRD (ArduPilot MAVLink) vs ENU,
- loop 10-20 Hz manual di setiap aksi hanya agar ArduPilot tidak berhenti,
- konflik antara `CONDITION_YAW` dan `WP_YAW_BEHAVIOR`,
- pengecekan mode RC override di puluhan `while` loop.

---

## 1. Konvensi Sumbu Manusiawi (Konsisten di Semua Backend)

Di seluruh API `Drone`:
- `+forward` = **maju** (ke arah hidung drone), `-forward` = **mundur**
- `+right` = **kanan**, `-right` = **kiri**
- `+up` = **naik**, `-up` = **turun**
- `yaw` = **arah kompas (derajat)**: `0°` = Utara, `90°` = Timur, `180°` = Selatan, `270°` = Barat. Putaran positif (`+`) selalu searah jarum jam (**kanan**).

Di balik layar, `alskit` otomatis menerjemahkan ke konvensi masing-masing backend:
- `MavrosBackend`: `FRAME_BODY_NED` ROS2 (sebenarnya FLU) -> `(vx=+forward, vy=-right, vz=+up)`
- `MavlinkBackend`: `MAV_FRAME_BODY_OFFSET_NED` ArduPilot (FRD) -> `(vx=+forward, vy=+right, vz=-up)`

---

## 2. Pengaturan Yaw (`yaw_mode` & Override Per Perintah)

Atur perilaku default saat inisialisasi `Drone(yaw_mode=...)`:

| Mode | Perilaku | Kapan Dipakai |
| :--- | :--- | :--- |
| `"ardupilot"` | Mengirim `IGNORE_YAW` dan **tidak pernah** mengirim `CONDITION_YAW`. ArduPilot memegang penuh kendali lewat parameter `WP_YAW_BEHAVIOR`. | Saat kamu ingin mengikuti setting Mission Planner/ArduPilot 100%. |
| `"auto"` *(default)* | Otomatis mengarahkan hidung drone ke arah tujuan waypoint atau arah gerak. | Misi waypoint umum dengan kamera/sensor menghadap depan. |
| `"lock"` | Mengunci heading saat ini (atau sudut kompas tertentu). | Gerak presisi (maju, mundur, geser samping, drop payload) agar drone tidak ikut berputar. |

Kamu juga bisa meng-override yaw untuk **satu perintah saja**:
```python
drone.goto(lat, lon, alt=3.0, yaw="ardupilot")  # Ikuti aturan ArduPilot untuk WP ini
drone.goto(lat, lon, alt=1.0, yaw="lock")       # Kunci heading saat turun
drone.goto(lat, lon, alt=2.0, yaw=90)           # Hadap Timur (90 deg) selama menuju WP
drone.move(forward=2.0, right=1.0, yaw="lock")  # Geser diagonal tanpa memutar badan
```

---

## 3. Daftar Lengkap Method `Drone`

### Koneksi & Lifecycle
- `with Drone(backend="mavros", yaw_mode="auto") as drone:` — otomatis connect dan brake+close saat keluar blok.
- `drone.wait_guided(timeout=None)` — tunggu sampai pilot/GCS masuk mode `GUIDED` atau `GUIDED_NOGPS`.
- `drone.arm()`, `drone.disarm()`, `drone.set_mode("GUIDED")`
- `drone.takeoff(altitude_m=1.2, timeout=20.0)` — otomatis arm jika belum, lalu naik hingga >=85% target ketinggian.
- `drone.land(timeout=30.0)` — switch ke `LAND` dan tunggu sampai disarmed.

### Gerak Relatif Badan Drone (Closed-Loop + Auto Brake)
- `drone.forward(meters, speed=0.5, yaw=None)`
- `drone.backward(meters, speed=0.5, yaw="lock")`
- `drone.right(meters, speed=0.5, yaw="lock")`
- `drone.left(meters, speed=0.5, yaw="lock")`
- `drone.up(meters, speed=0.4, yaw="lock")`
- `drone.down(meters, speed=0.4, yaw="lock")`
- `drone.move(forward=0, right=0, up=0, speed=0.5, yaw=None, pos_tol=0.15, timeout=30.0)`
- `drone.velocity(forward=0, right=0, up=0, duration=1.0, yaw_rate_deg_s=None)` — stream kecepatan konstan selama `duration` detik lalu rem.
- `drone.hover(seconds=1.0)` & `drone.brake()`

### Kontrol Yaw
- `drone.yaw(heading_deg, rate=40.0, wait=True)` — putar ke sudut kompas absolut `[0, 360)`.
- `drone.yaw_rel(delta_deg, rate=40.0, wait=True)` — putar relatif (`+90` kanan 90°, `-90` kiri 90°).

### Navigasi GPS, Home Shift, & Misi Waypoint
- `drone.lock_home(ref_lat, ref_lon, samples=15)` — mengunci titik GPS rata-rata saat drone di tanah dan menyimpan delta pergeseran agar semua koordinat misi otomatis terkalibrasi terhadap kondisi GPS hari itu.
- `drone.reset_shift()` — reset offset kalibrasi home & drift visi.
- `drone.goto(lat, lon, alt, yaw=None, radius=None, alt_tol=None, timeout=None, use_shift=True)` — terbang 3D (maju + naik/turun simultan) sampai masuk radius horizontal & toleransi ketinggian.
- `drone.run_waypoints(waypoints, lock_first_as_home=False, land_at_end=False)` — menjalankan list `Waypoint` maupun format matriks lama `[lat, lon, alt, flag_yaw, flag_vision, flag_servo]`.

### Vision Centering & Servo Payload
- `drone.center_target(tol=None, hold_sec=None, timeout=None, climb_max=None, stabilize_sec=0.0, apply_drift=True)`
  - Menjalankan PI controller anti-deadband (menembus deadband kemiringan ArduPilot).
  - **Auto-Climb Search:** Jika target hilang melebihi `climb_wait_sec` (default 3 detik), drone naik perlahan hingga maksimal `+climb_max` meter untuk memperluas bidang pandang kamera.
  - **Auto Drift Correction:** Jika `apply_drift=True`, selisih antara GPS target teoretis dan GPS aktual tempat target ditemukan otomatis ditambahkan ke shift seluruh `goto()` berikutnya.
- `drone.servo(ch=5, pwm=1900, settle_before=0.0, settle_after=0.0)` — mengaktifkan `MAV_CMD_DO_SET_SERVO`.

---

## 4. Memilih Backend: `mavros` vs `mavlink` vs `mock`

```python
# 1. ROS2 MAVROS (default, berlangganan /mavros/* dan /drone/detections)
drone = Drone(backend="mavros", namespace="/mavros", vision_topic="/drone/detections")

# 2. Direct MAVLink via pymavlink (tanpa ROS2! Cocok untuk script ringan)
drone = Drone(backend="mavlink", connection="udp:127.0.0.1:14550")
# atau serial USB/UART ke flight controller:
# drone = Drone(backend="mavlink", connection="/dev/ttyACM0", baud=115200)

# 3. Mock Simulator (untuk dry-run & unit test di laptop Windows/Linux)
drone = Drone(backend="mock")
```

> **Tip Zero-ROS Single Script:** Jika pakai `MavlinkBackend`, kamu bisa menjalankan YOLO + drone dalam **1 file Python saja** tanpa ROS2 dengan meneruskan hasil deteksi langsung lewat `drone.backend.inject_vision(VisionObservation(...))`!

---

## 5. Keamanan Lengkap (`ManualOverride` + `SafetyLimits`)

### RC Manual Override
Secara default, `override_modes` berisi `("LOITER", "POSHOLD", "ALT_HOLD", "STABILIZE", "RTL", "LAND")`.
Setiap iterasi di dalam `move()`, `goto()`, `goto_local()`, `search_spiral()`, `hover()`, `yaw()`, `takeoff()`, dan `center_target()` memantau `drone.state.mode`. Begitu pilot mengubah switch di remote RC ke salah satu mode tersebut, script langsung mengirim rem `(0, 0, 0)` dan melempar `ManualOverrideError`.

### Geofence, Baterai Failsafe, & GPS Health (`SafetyLimits`)
```python
from alskit import Drone, SafetyLimits

limits = SafetyLimits(
    max_alt_m=15.0,
    max_radius_m=80.0,
    min_battery_v=14.2,
    low_battery_action="RTL",
    require_gps_fix=True,
    min_satellites=6,
    max_hdop=2.5,
)
drone = Drone(backend="mavros", safety_limits=limits, altitude_source="auto", log_path="logs/blackbox.jsonl")
```

---

## 6. Fitur Lapangan Lanjutan (v0.2.0)

- **Lidar / Rangefinder (`altitude_source="auto"|"rangefinder"|"baro"`):** `drone.altitude` otomatis memakai pembacaan rangefinder untuk presisi ketinggian rendah (0.02-10m) dan fallback ke barometer/pose saat di luar jangkauan.
- **Navigasi Indoor Non-GPS (`goto_local`):** `drone.goto_local(x_east=2.0, y_north=3.0, z_up=1.5)` untuk misi dengan Optical Flow / VIO / Lidar SLAM.
- **Pola Pencarian Area:**
  - `drone.search_spiral(max_radius=5.0, step=1.0, stop_on_detect=True)`
  - `drone.search_grid(width=8.0, height=6.0, spacing=1.5, stop_on_detect=True)`
- **Precision Landing:** `drone.land_on_target(stages=(2.5, 1.2, 0.5), use_mavlink_plnd=True)` turun bertahap sambil centering dan mengirim `LANDING_TARGET` ke ArduPilot.
- **ArduPilot Parameter Helper:** `drone.get_param("WP_YAW_BEHAVIOR")` dan `drone.set_param("WPNAV_SPEED", 400)`.
- **YAML Mission Config:** Jalankan langsung lewat `alskit run examples/mission_config.yaml`.
