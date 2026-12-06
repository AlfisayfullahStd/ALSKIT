# Arsitektur & Ekstensibilitas ALSKIT

## Struktur Paket

```text
ALSKIT/
├── pyproject.toml                 # Konfigurasi pip install (setuptools src-layout)
├── README.md
├── docs/
│   ├── GETTING_STARTED.md
│   ├── VISION.md
│   ├── FLIGHT.md
│   └── ARCHITECTURE.md
├── examples/
│   ├── 01_vision_simple.py
│   ├── 02_vision_pipeline.py
│   ├── 03_flight_basic_moves.py
│   ├── 04_mission_gps_vision_drop.py
│   └── 05_dry_run_mock.py
├── src/alskit/
│   ├── __init__.py                # Top-level exports
│   ├── cli.py                     # CLI `alskit doctor`, `alskit vision`, `--version`
│   ├── core/
│   │   ├── types.py               # Frame, Detection, TargetState, GPS, Pose, DroneState, ...
│   │   ├── geo.py                 # Haversine, bearing, body<->ENU, quaternion->compass yaw
│   │   ├── exceptions.py          # ManualOverrideError, MissionTimeoutError, dll.
│   │   └── config.py              # Loader JSON/YAML
│   ├── vision/
│   │   ├── sources.py             # BaseSource, Camera (V4L2/RTSP threaded), ArraySource
│   │   ├── detectors.py           # BaseDetector, Yolo, ArucoDetector, FnDetector
│   │   ├── tracker.py             # BaseTracker, Kalman (pure NumPy)
│   │   ├── geometry.py            # OffsetCalculator (pixel -> cm/m & drop point)
│   │   ├── hud.py                 # HUD OpenCV overlay
│   │   ├── outputs.py             # MediaMTX, MJPEGStream, RosTopic, Window, Output
│   │   └── pipeline.py            # Pipeline runner
│   └── flight/
│       ├── yaw.py                 # YawMode (ardupilot / auto / lock)
│       ├── safety.py              # ManualOverrideGuard
│       ├── controllers.py         # PIAxis & VisionCenteringController
│       ├── mission.py             # Waypoint & legacy matrix adapter
│       ├── drone.py               # High-level Drone API
│       └── backends/
│           ├── base.py            # FlightBackend ABC
│           ├── mavros.py          # ROS2 MAVROS backend (FLU translation)
│           ├── mavlink.py         # Direct pymavlink backend (FRD translation)
│           └── mock.py            # Deterministic offline simulator
└── tests/
    ├── test_core.py
    ├── test_vision.py
    ├── test_flight.py
    └── test_cli.py
```

---

## Cara Membuat Komponen Custom

### 1. Custom Output (misal: rekam video MP4 atau kirim ke MQTT/WebSocket)
Cukup inherit `BaseOutput`:
```python
from alskit.vision import BaseOutput

class JsonLoggerOutput(BaseOutput):
    is_visual = False  # True jika butuh frame yang sudah digambari HUD

    def send(self, frame, target):
        if target.detected:
            print(target.to_payload())
```

### 2. Custom Detector (misal: ONNXRuntime langsung atau deteksi warna HSV)
Cukup inherit `BaseDetector` atau pakai `FnDetector`:
```python
from alskit.vision import BaseDetector, Detection, TargetState

class ColorPadDetector(BaseDetector):
    def detect(self, frame):
        # ... olah frame.image ...
        return TargetState(
            detected=True,
            label="pad",
            mode="AI_DIRECT",
            cx=320.0,
            cy=180.0,
            w=48.0,
            h=48.0,
            frame_size=(frame.width, frame.height),
        )
```

### 3. Custom Flight Backend (misal: Gazebo / DroneKit / PX4 bridge)
Inherit `FlightBackend` di `alskit.flight.backends.base` lalu teruskan instance-nya langsung ke `Drone(backend=MyBackend())`.
Semua fitur `Drone` (`forward`, `goto`, `center_target`, `run_waypoints`, `ManualOverrideGuard`, dan `YawMode`) akan langsung bekerja di atas backend barumu.
