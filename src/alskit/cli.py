"""ALSKIT command-line interface: `alskit doctor`, `alskit vision`, `alskit bench`, `alskit run`."""

from __future__ import annotations

import argparse
import importlib
import shutil
import subprocess
import sys
import time
import tracemalloc
from typing import Optional, Sequence

import numpy as np

from alskit import __version__


def _check_module(name: str) -> tuple[bool, str]:
    try:
        mod = importlib.import_module(name)
        ver = getattr(mod, "__version__", "installed")
        return (True, str(ver))
    except ImportError:
        return (False, "missing")


def _detect_ffmpeg_encoders() -> list[str]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return []
    try:
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        out = proc.stdout + proc.stderr
        return [
            enc
            for enc in ("h264_nvenc", "h264_v4l2m2m", "libx264")
            if enc in out
        ]
    except Exception:
        return []


def run_doctor() -> int:
    """Inspect environment capabilities and print a clean diagnostic summary."""
    print(f"ALSKIT Environment Doctor (alskit v{__version__})")
    print("-" * 58)
    print(f"Python       : {sys.version.split()[0]} ({sys.executable})")

    modules = [
        ("numpy", "Core math & Kalman"),
        ("yaml", "YAML config files"),
        ("cv2", "OpenCV camera & HUD"),
        ("ultralytics", "YOLO detector"),
        ("flask", "MJPEG HTTP stream"),
        ("pymavlink", "Direct MAVLink backend"),
        ("rclpy", "ROS2 runtime"),
        ("mavros_msgs", "ROS2 MAVROS messages"),
        ("torch", "PyTorch / CUDA runtime"),
        ("ruff", "Fast Python linter"),
        ("mypy", "Static type checker"),
    ]
    for mod_name, desc in modules:
        ok, info = _check_module(mod_name)
        tag = "[OK]" if ok else "[--]"
        print(f"{tag} {mod_name:<12}: {info:<14} ({desc})")

    if _check_module("torch")[0]:
        try:
            import torch  # type: ignore

            cuda_ok = bool(torch.cuda.is_available())
            dev = torch.cuda.get_device_name(0) if cuda_ok else "CPU only"
            print(f"{'[OK]' if cuda_ok else '[--]'} {'cuda':<12}: {dev}")
        except Exception:
            pass

    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        encs = _detect_ffmpeg_encoders()
        enc_str = ", ".join(encs) if encs else "no H.264 encoder detected"
        print(f"[OK] {'ffmpeg':<12}: {ffmpeg_path} ({enc_str})")
    else:
        print(f"[--] {'ffmpeg':<12}: not found in PATH (needed for MediaMTX RTSP push)")

    mtx_path = shutil.which("mediamtx")
    if mtx_path:
        print(f"[OK] {'mediamtx':<12}: {mtx_path}")
    else:
        print(f"[--] {'mediamtx':<12}: not found in PATH (run externally or via Docker)")

    print("-" * 58)
    return 0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return s[idx]


def run_bench(args: argparse.Namespace) -> int:
    """Measure framework CPU latency, throughput, and memory stability."""
    from alskit.core.types import CameraIntrinsics, Detection, TargetState
    from alskit.flight import Drone, MockBackend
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

    n_frames = max(20, int(args.frames))
    w, h = map(int, args.size.lower().split("x"))
    n_flight = max(20, int(args.flight_steps))

    print(f"ALSKIT Performance & Memory Benchmark (v{__version__})")
    print(f"Frame size: {w}x{h} | Frames: {n_frames} | Flight steps: {n_flight}")
    print("-" * 68)

    # 1. Kalman latency
    kf = Kalman(hold_frames=10)
    sample_det = TargetState(detected=True, label="box", cx=w * 0.52, cy=h * 0.48, w=60.0, h=60.0)
    kalman_ms: list[float] = []
    for _ in range(n_frames):
        t0 = time.perf_counter()
        _ = kf(sample_det)
        kalman_ms.append((time.perf_counter() - t0) * 1000.0)

    # 2. OffsetCalculator (intrinsics + lidar height)
    intr = CameraIntrinsics.from_fov(w, h, hfov_deg=70.0)
    off = OffsetCalculator(real_cm={"box": 60.0}, offset_fwd_cm=3.3, offset_left_cm=-1.3, intrinsics=intr)
    offset_ms: list[float] = []
    for _ in range(n_frames):
        t0 = time.perf_counter()
        _ = off(sample_det, frame_size=(w, h), altitude_m=2.5)
        offset_ms.append((time.perf_counter() - t0) * 1000.0)

    # 3. HUD draw latency (if cv2 available)
    hud_ms: list[float] = []
    has_cv2 = _check_module("cv2")[0]
    blank = np.zeros((h, w, 3), dtype=np.uint8)
    hud_state = off(sample_det, frame_size=(w, h), altitude_m=2.5)
    if has_cv2:
        hud = HUD()
        for _ in range(n_frames):
            t0 = time.perf_counter()
            _ = hud.draw(blank, hud_state, copy=True)
            hud_ms.append((time.perf_counter() - t0) * 1000.0)

    # 4. Full Pipeline step overhead + tracemalloc leak check
    frames = [blank for _ in range(n_frames)]

    class VisualSink(CallbackOutput):
        is_visual = True

    pipe = Pipeline(
        source=ArraySource(frames),
        detect=FnDetector(lambda _f: [Detection("box", w * 0.52, h * 0.48, 60.0, 60.0)]),
        track=Kalman(hold_frames=10),
        offset=off,
        outputs=Output(VisualSink(lambda _img, _t: None), hud=has_cv2),
    )

    tracemalloc.start()
    # Warm up first 10 frames before measuring memory delta
    for _ in range(min(10, n_frames)):
        pipe.step()
    snap_start = tracemalloc.take_snapshot()

    pipe_ms: list[float] = []
    while True:
        t0 = time.perf_counter()
        res = pipe.step()
        if res is None:
            break
        pipe_ms.append((time.perf_counter() - t0) * 1000.0)

    snap_end = tracemalloc.take_snapshot()
    tracemalloc.stop()
    pipe.close()

    mem_diff_kib = sum(stat.size_diff for stat in snap_end.compare_to(snap_start, "lineno")) / 1024.0

    # 5. Flight control loop benchmark (MockBackend)
    mock = MockBackend(realtime=False, max_log_len=200)
    t0 = time.perf_counter()
    with Drone(backend=mock, yaw_mode="lock", loop_hz=20.0) as drone:
        drone.takeoff(2.0)
        for _ in range(n_flight):
            mock.send_body_velocity(0.4, 0.1, 0.0)
            _ = drone.pose
            _ = drone.gps
    flight_total_ms = (time.perf_counter() - t0) * 1000.0
    flight_step_us = (flight_total_ms * 1000.0) / n_flight

    avg_pipe = sum(pipe_ms) / max(len(pipe_ms), 1)
    p95_pipe = _percentile(pipe_ms, 95.0)
    fps_cap = 1000.0 / max(avg_pipe, 1e-4)

    print(
        f"Kalman update       : avg={sum(kalman_ms)/len(kalman_ms):.4f} ms | "
        f"p95={_percentile(kalman_ms, 95):.4f} ms"
    )
    print(
        f"OffsetCalculator    : avg={sum(offset_ms)/len(offset_ms):.4f} ms | "
        f"p95={_percentile(offset_ms, 95):.4f} ms"
    )
    if hud_ms:
        print(
            f"HUD draw ({w}x{h})  : avg={sum(hud_ms)/len(hud_ms):.4f} ms | "
            f"p95={_percentile(hud_ms, 95):.4f} ms"
        )
    else:
        print("HUD draw            : skipped (cv2 not installed)")
    print(
        f"Full Pipeline step  : avg={avg_pipe:.4f} ms | p95={p95_pipe:.4f} ms | "
        f"max throughput={fps_cap:,.0f} FPS"
    )
    print(f"Flight Mock loop    : {flight_step_us:.2f} us/step ({n_flight} steps)")
    print(f"Memory delta        : {mem_diff_kib:+.2f} KiB over {len(pipe_ms)} frames")
    print("-" * 68)

    if args.fail_ms is not None and avg_pipe > float(args.fail_ms):
        print(f"[FAIL] Average pipeline overhead {avg_pipe:.3f}ms > limit {args.fail_ms:.3f}ms")
        return 1
    return 0


def run_config_cli(args: argparse.Namespace) -> int:
    from alskit.core.config import load_config
    from alskit.flight import Drone
    from alskit.vision import Pipeline

    cfg = load_config(args.config)
    kind = str(cfg.get("type", "vision" if "source" in cfg else "mission")).lower()
    if kind == "vision":
        print(f"Starting ALSKIT Vision Pipeline from {args.config}...")
        Pipeline.from_config(cfg).run()
        return 0
    if kind == "mission":
        print(f"Starting ALSKIT Mission from {args.config}...")
        m_cfg = cfg.get("mission", {})
        with Drone.from_config(cfg) as drone:
            if m_cfg.get("wait_guided", True):
                drone.wait_guided()
            if "home_ref" in m_cfg:
                ref = m_cfg["home_ref"]
                drone.lock_home(float(ref[0]), float(ref[1]))
            takeoff_alt = float(m_cfg.get("takeoff_alt", 1.5))
            drone.takeoff(takeoff_alt)
            wps = m_cfg.get("waypoints", [])
            if wps:
                drone.run_waypoints(
                    wps,
                    lock_first_as_home=bool(m_cfg.get("lock_first_as_home", False)),
                    land_at_end=bool(m_cfg.get("land_at_end", True)),
                )
            elif m_cfg.get("land_at_end", True):
                drone.land()
        return 0
    raise ValueError(f"Unknown config type '{kind}'. Expected 'vision' or 'mission'.")


def _parse_kv_floats(raw: Optional[str]) -> dict[str, float]:
    if not raw:
        return {}
    out: dict[str, float] = {}
    for pair in raw.split(","):
        pair = pair.strip()
        if "=" in pair:
            k, v = pair.split("=", 1)
            out[k.strip().lower()] = float(v.strip())
    return out


def run_vision_cli(args: argparse.Namespace) -> int:
    from alskit.vision import Camera, Kalman, OffsetCalculator, Output, Pipeline, Yolo

    w, h = map(int, args.size.lower().split("x"))
    src: int | str = int(args.source) if args.source.isdigit() else args.source
    priority = [p.strip() for p in args.priority.split(",") if p.strip()] if args.priority else None
    min_size = _parse_kv_floats(args.min_size)
    real_cm = _parse_kv_floats(args.real_cm) or {"box": 60.0, "aruco": 50.0}

    cam = Camera(src, size=(w, h))
    detector = Yolo(
        model=args.model,
        imgsz=args.imgsz,
        conf=args.conf,
        priority=priority,
        min_size=min_size,
    )
    tracker = Kalman(hold_frames=args.hold)
    offset = OffsetCalculator(
        real_cm=real_cm,
        offset_fwd_cm=args.fwd_cm,
        offset_left_cm=args.left_cm,
        mount=args.mount,
    )
    output = Output(
        mtx=args.mtx,
        mjpeg=args.mjpeg,
        topic=args.topic,
        record=args.record,
        window=args.window,
        hud=not args.no_hud,
        fps=args.fps,
    )

    print(f"ALSKIT Vision running | model={args.model} | source={src} ({w}x{h})")
    Pipeline(
        source=cam,
        detect=detector,
        track=tracker,
        offset=offset,
        outputs=output,
    ).run()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="alskit",
        description="ALSKIT CLI - Autonomous Drone Vision, Streaming & ArduPilot Flight Control",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"alskit {__version__}",
    )
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("doctor", help="Check installed Python packages, CUDA, ffmpeg, and ROS2.")

    bench = sub.add_parser("bench", help="Benchmark vision/flight overhead and memory stability.")
    bench.add_argument("--frames", type=int, default=300, help="Number of frames to benchmark")
    bench.add_argument("--size", default="640x360", help="Synthetic frame size WxH")
    bench.add_argument("--flight-steps", type=int, default=200, help="Mock flight loop iterations")
    bench.add_argument("--fail-ms", type=float, default=None, help="Fail if avg pipeline ms exceeds limit")

    run_p = sub.add_parser("run", help="Run a vision pipeline or flight mission from YAML/JSON config.")
    run_p.add_argument("config", help="Path to YAML or JSON config file")

    vis = sub.add_parser("vision", help="Run a quick YOLO + Kalman + Streaming vision node.")
    vis.add_argument("--model", required=True, help="Path to YOLO model (.pt, .onnx, .engine)")
    vis.add_argument("--source", default="0", help="Camera index (e.g. 0) or video/RTSP URL")
    vis.add_argument("--size", default="640x360", help="Capture resolution WxH (default: 640x360)")
    vis.add_argument("--imgsz", type=int, default=640, help="YOLO inference size")
    vis.add_argument("--conf", type=float, default=0.30, help="Confidence threshold")
    vis.add_argument("--priority", default="", help="Comma-separated label priorities (e.g. box,aruco)")
    vis.add_argument("--min-size", default="", help="Per-class min px (e.g. aruco=50)")
    vis.add_argument("--real-cm", default="box=60,aruco=50", help="Known real widths in cm")
    vis.add_argument("--fwd-cm", type=float, default=0.0, help="Camera forward offset in cm")
    vis.add_argument("--left-cm", type=float, default=0.0, help="Camera left offset in cm")
    vis.add_argument("--mount", default="downward", choices=["downward", "forward"], help="Camera mount orientation")
    vis.add_argument("--hold", type=int, default=10, help="Kalman occlusion hold frames")
    vis.add_argument("--mtx", default=None, help="MediaMTX RTSP push URL")
    vis.add_argument("--mjpeg", type=int, default=None, help="Optional Flask MJPEG port")
    vis.add_argument("--topic", default=None, help="Optional ROS2 JSON topic (e.g. /drone/detections)")
    vis.add_argument("--record", default=None, help="Optional MP4 path to record annotated video")
    vis.add_argument("--window", action="store_true", help="Show local OpenCV preview window")
    vis.add_argument("--no-hud", action="store_true", help="Disable HUD overlay drawing")
    vis.add_argument("--fps", type=int, default=25, help="Output stream target FPS")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "doctor":
        return run_doctor()
    if args.command == "bench":
        return run_bench(args)
    if args.command == "run":
        return run_config_cli(args)
    if args.command == "vision":
        return run_vision_cli(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
