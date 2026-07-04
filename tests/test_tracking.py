from apl.schema import Calibration, Detection
from apl.tracking import SimpleTracker


def test_tracker_keeps_stable_id_for_moving_box() -> None:
    tracker = SimpleTracker(iou_threshold=0.1)
    calibration = Calibration(fx=380.0, fy=380.0, cx=320.0, cy=180.0)
    first = [
        Detection(0, "car", 0.9, (100.0, 100.0, 180.0, 180.0), "fixture", 20.0),
    ]
    second = [
        Detection(1, "car", 0.9, (108.0, 100.0, 188.0, 180.0), "fixture", 19.0),
    ]
    assert tracker.update(first, calibration)[0].track_id == 1
    assert tracker.update(second, calibration)[0].track_id == 1


def test_tracker_preserves_source_track_id() -> None:
    tracker = SimpleTracker(iou_threshold=0.1)
    calibration = Calibration(fx=380.0, fy=380.0, cx=320.0, cy=180.0)
    detection = Detection(
        0,
        "cyclist",
        1.0,
        (100.0, 100.0, 180.0, 180.0),
        "kitti",
        12.0,
        source_track_id=42,
    )
    track = tracker.update([detection], calibration)[0]
    assert track.source_track_id == 42
