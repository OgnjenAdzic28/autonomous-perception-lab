from __future__ import annotations

from apl.schema import Calibration


def image_point_to_camera(
    u: float, v: float, depth_m: float, calibration: Calibration
) -> tuple[float, float, float]:
    x = (u - calibration.cx) * depth_m / calibration.fx
    y = (v - calibration.cy) * depth_m / calibration.fy
    return (x, y, depth_m)


def image_point_to_bev(
    u: float, v: float, depth_m: float, calibration: Calibration
) -> tuple[float, float]:
    x, _y, z = image_point_to_camera(u, v, depth_m, calibration)
    return (x, z)
