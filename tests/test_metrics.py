from apl.evaluation.detection_metrics import (
    evaluate_detections_against_ground_truth,
    summarize_detections,
)
from apl.evaluation.tracking_metrics import summarize_tracks
from apl.schema import Detection, Track


def test_detection_metrics_count_classes() -> None:
    detections = [
        Detection(0, "car", 0.9, (0.0, 0.0, 10.0, 10.0), "fixture"),
        Detection(0, "pedestrian", 0.7, (0.0, 0.0, 5.0, 10.0), "fixture"),
    ]
    metrics = summarize_detections(detections, frame_count=1)
    assert metrics["detection_count"] == 2
    assert metrics["class_counts"] == {"car": 1, "pedestrian": 1}


def test_detection_quality_matches_by_iou_and_class() -> None:
    detections = [
        Detection(0, "car", 0.9, (10.0, 10.0, 50.0, 50.0), "learned"),
        Detection(0, "pedestrian", 0.8, (80.0, 80.0, 100.0, 110.0), "learned"),
    ]
    ground_truth = [
        {"frame_index": 0, "class_name": "van", "bbox": [11.0, 11.0, 49.0, 49.0]},
        {"frame_index": 0, "class_name": "cyclist", "bbox": [200.0, 200.0, 240.0, 240.0]},
    ]
    metrics = evaluate_detections_against_ground_truth(detections, ground_truth)
    assert metrics["true_positive"] == 1
    assert metrics["false_positive"] == 0
    assert metrics["false_negative"] == 1
    assert metrics["ignored_prediction"] == 1
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 0.5


def test_tracking_metrics_track_lengths() -> None:
    tracks = [
        Track(0, 1, "car", 0.9, (0.0, 0.0, 1.0, 1.0), 10.0, 0.0, 10.0),
        Track(1, 1, "car", 0.9, (0.0, 0.0, 1.0, 1.0), 10.0, 0.0, 10.0),
        Track(1, 2, "pedestrian", 0.8, (0.0, 0.0, 1.0, 1.0), 8.0, 1.0, 8.0),
    ]
    metrics = summarize_tracks(tracks)
    assert metrics["track_count"] == 2
    assert metrics["max_track_length"] == 2


def test_tracking_metrics_estimate_source_fragmentation() -> None:
    tracks = [
        Track(0, 1, "car", 0.9, (0.0, 0.0, 1.0, 1.0), 10.0, 0.0, 10.0, 99),
        Track(1, 2, "car", 0.9, (0.0, 0.0, 1.0, 1.0), 10.0, 0.0, 10.0, 99),
    ]
    metrics = summarize_tracks(tracks)
    assert metrics["source_track_fragmentation"] == {99: 2}
    assert metrics["estimated_id_switches"] == 1


def test_tracking_metrics_id_switches_are_unknown_without_source_ids() -> None:
    tracks = [
        Track(0, 1, "car", 0.9, (0.0, 0.0, 1.0, 1.0), 10.0, 0.0, 10.0),
    ]
    metrics = summarize_tracks(tracks)
    assert metrics["estimated_id_switches"] is None
