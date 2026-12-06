"""Geographic, quaternion, and body<->ENU coordinate transformation helpers."""

from __future__ import annotations

import math
from typing import Tuple

EARTH_RADIUS_M = 6371000.0
METERS_PER_DEG_LAT = 111320.0


def wrap_angle_360(deg: float) -> float:
    """Wrap angle in degrees to [0, 360)."""
    res = float(deg) % 360.0
    if res >= 360.0 or abs(res - 360.0) < 1e-9:
        return 0.0
    return res


def wrap_angle_180(deg: float) -> float:
    """Wrap angle in degrees to [-180, 180)."""
    return ((float(deg) + 180.0) % 360.0) - 180.0


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle horizontal distance in meters between two WGS84 coordinates."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    a = min(1.0, max(0.0, a))
    return EARTH_RADIUS_M * (2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a)))


def gps_delta_meters(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> Tuple[float, float]:
    """Return local flat-earth displacement (north_m, east_m) from point 1 to point 2."""
    d_north = (lat2 - lat1) * METERS_PER_DEG_LAT
    cos_lat = max(1e-6, math.cos(math.radians((lat1 + lat2) * 0.5)))
    d_east = (lon2 - lon1) * METERS_PER_DEG_LAT * cos_lat
    return (d_north, d_east)


def offset_gps_meters(
    lat: float, lon: float, north_m: float, east_m: float
) -> Tuple[float, float]:
    """Offset a WGS84 coordinate by (north_m, east_m) meters."""
    d_lat = north_m / METERS_PER_DEG_LAT
    cos_lat = max(1e-6, math.cos(math.radians(lat)))
    d_lon = east_m / (METERS_PER_DEG_LAT * cos_lat)
    return (lat + d_lat, lon + d_lon)


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compass bearing in degrees [0, 360) from point 1 to point 2 (0=North, 90=East)."""
    d_north, d_east = gps_delta_meters(lat1, lon1, lat2, lon2)
    return wrap_angle_360(math.degrees(math.atan2(d_east, d_north)))


def quat_to_compass_yaw_deg(x: float, y: float, z: float, w: float) -> float:
    """Convert a ROS ENU quaternion (0 rad = East, +CCW) to compass heading (0=North, +CW)."""
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw_enu_rad = math.atan2(siny_cosp, cosy_cosp)
    return wrap_angle_360(90.0 - math.degrees(yaw_enu_rad))


def compass_yaw_deg_to_enu_rad(compass_deg: float) -> float:
    """Convert compass heading (0=North, +CW) to ROS ENU yaw in radians (0=East, +CCW)."""
    return math.radians(wrap_angle_180(90.0 - compass_deg))


def body_to_enu(
    forward_m: float, right_m: float, compass_yaw_deg: float
) -> Tuple[float, float]:
    """Convert intuitive body displacement (forward, right) at compass heading to ENU (east, north)."""
    psi = math.radians(compass_yaw_deg)
    # Forward unit vector in (east, north) is (sin(psi), cos(psi))
    # Right unit vector in (east, north) is (cos(psi), -sin(psi))
    east = forward_m * math.sin(psi) + right_m * math.cos(psi)
    north = forward_m * math.cos(psi) - right_m * math.sin(psi)
    return (east, north)


def enu_to_body(
    east_m: float, north_m: float, compass_yaw_deg: float
) -> Tuple[float, float]:
    """Convert ENU displacement (east, north) into intuitive body frame (forward, right)."""
    psi = math.radians(compass_yaw_deg)
    forward = east_m * math.sin(psi) + north_m * math.cos(psi)
    right = east_m * math.cos(psi) - north_m * math.sin(psi)
    return (forward, right)
