from apl.geometry.projection import image_point_to_bev, image_point_to_camera
from apl.schema import Calibration


def test_projection_center_point_is_forward_axis() -> None:
    calibration = Calibration(fx=400.0, fy=400.0, cx=320.0, cy=180.0)
    assert image_point_to_camera(320.0, 180.0, 20.0, calibration) == (0.0, 0.0, 20.0)
    assert image_point_to_bev(320.0, 180.0, 20.0, calibration) == (0.0, 20.0)


def test_projection_offsets_x_deterministically() -> None:
    calibration = Calibration(fx=400.0, fy=400.0, cx=320.0, cy=180.0)
    assert image_point_to_bev(420.0, 180.0, 20.0, calibration) == (5.0, 20.0)
