"""Ergonomic computer vision, Kalman tracking, HUD, multi-camera, and streaming API."""

from alskit.core.types import CameraIntrinsics
from alskit.vision.detectors import ArucoDetector, BaseDetector, FnDetector, Yolo
from alskit.vision.geometry import OffsetCalculator
from alskit.vision.hud import HUD
from alskit.vision.multi import MultiCamera
from alskit.vision.outputs import (
    BaseOutput,
    CallbackOutput,
    MediaMTX,
    MJPEGStream,
    Output,
    RosTopic,
    VideoRecorder,
    Window,
)
from alskit.vision.pipeline import Pipeline
from alskit.vision.sources import ArraySource, BaseSource, Camera
from alskit.vision.tracker import BaseTracker, Kalman

__all__ = [
    "ArraySource",
    "ArucoDetector",
    "BaseDetector",
    "BaseOutput",
    "BaseSource",
    "BaseTracker",
    "CallbackOutput",
    "Camera",
    "CameraIntrinsics",
    "FnDetector",
    "HUD",
    "Kalman",
    "MJPEGStream",
    "MediaMTX",
    "MultiCamera",
    "OffsetCalculator",
    "Output",
    "Pipeline",
    "RosTopic",
    "VideoRecorder",
    "Window",
    "Yolo",
]
