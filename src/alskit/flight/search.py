"""Deterministic area search pattern generators (spiral and lawnmower grid)."""

from __future__ import annotations

from typing import Tuple


def generate_spiral_offsets(
    max_radius: float = 5.0,
    step: float = 1.0,
) -> list[Tuple[float, float]]:
    """Generate expanding square-spiral waypoints `(forward_m, right_m)` from origin."""
    if max_radius <= 0 or step <= 0:
        return []
    points: list[Tuple[float, float]] = [(0.0, 0.0)]
    x, y = 0.0, 0.0  # forward, right
    leg_len = float(step)
    directions = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)]
    dir_idx = 0

    while True:
        for _ in range(2):
            df, dr = directions[dir_idx % 4]
            dir_idx += 1
            next_f = x + df * leg_len
            next_r = y + dr * leg_len
            if abs(next_f) > max_radius + 1e-6 and abs(next_r) > max_radius + 1e-6:
                return points
            x = max(-max_radius, min(max_radius, next_f))
            y = max(-max_radius, min(max_radius, next_r))
            points.append((round(x, 4), round(y, 4)))
            if abs(x) >= max_radius and abs(y) >= max_radius:
                return points
        leg_len += float(step)
        if leg_len > (2.0 * max_radius) + step:
            break
    return points


def generate_grid_offsets(
    width: float = 6.0,
    height: float = 6.0,
    spacing: float = 1.5,
) -> list[Tuple[float, float]]:
    """Generate centered boustrophedon (lawnmower) waypoints `(forward_m, right_m)`."""
    if width <= 0 or height <= 0 or spacing <= 0:
        return []
    half_w = float(width) / 2.0
    half_h = float(height) / 2.0
    points: list[Tuple[float, float]] = []

    r = -half_w
    row = 0
    while r <= half_w + 1e-6:
        r_clamped = min(r, half_w)
        if row % 2 == 0:
            points.append((-half_h, r_clamped))
            points.append((+half_h, r_clamped))
        else:
            points.append((+half_h, r_clamped))
            points.append((-half_h, r_clamped))
        r += float(spacing)
        row += 1
    return points
