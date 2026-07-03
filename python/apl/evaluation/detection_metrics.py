from __future__ import annotations

from collections import Counter
from typing import Any

from apl.schema import BBox, Detection, bbox_iou


def summarize_detections(
    detections: list[Detection],
    frame_count: int,
    ground_truth: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    classes = Counter(detection.class_name for detection in detections)
    confidences = [detection.confidence for detection in detections]
    summary: dict[str, Any] = {
        "frame_count": frame_count,
        "detection_count": len(detections),
        "detections_per_frame": len(detections) / max(1, frame_count),
        "class_counts": dict(sorted(classes.items())),
        "mean_confidence": sum(confidences) / max(1, len(confidences)),
    }
    if ground_truth is not None:
        summary["quality_at_iou_0_50"] = evaluate_detections_against_ground_truth(
            detections,
            ground_truth,
            iou_threshold=0.5,
        )
    return summary


def evaluate_detections_against_ground_truth(
    detections: list[Detection],
    ground_truth: list[dict[str, Any]],
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    gt_by_frame: dict[int, list[dict[str, Any]]] = {}
    detections_by_frame: dict[int, list[Detection]] = {}
    for label in ground_truth:
        frame_index = int(label["frame_index"])
        gt_by_frame.setdefault(frame_index, []).append(label)
    for detection in detections:
        detections_by_frame.setdefault(detection.frame_index, []).append(detection)

    true_positive = 0
    false_positive = 0
    false_negative = 0
    ignored_prediction = 0
    matched_ious: list[float] = []
    per_class: dict[str, Counter[str]] = {}
    evaluated_classes = {str(label["class_name"]) for label in ground_truth}

    for frame_index in sorted(set(gt_by_frame) | set(detections_by_frame)):
        frame_gt = gt_by_frame.get(frame_index, [])
        frame_detections = sorted(
            detections_by_frame.get(frame_index, []),
            key=lambda detection: detection.confidence,
            reverse=True,
        )
        matched_gt: set[int] = set()
        for detection in frame_detections:
            if not _class_in_scope(detection.class_name, evaluated_classes):
                ignored_prediction += 1
                continue
            best_index = -1
            best_iou = 0.0
            for index, label in enumerate(frame_gt):
                if index in matched_gt:
                    continue
                if not _classes_compatible(detection.class_name, str(label["class_name"])):
                    continue
                iou = bbox_iou(detection.bbox, _label_bbox(label))
                if iou > best_iou:
                    best_iou = iou
                    best_index = index
            pred_counter = per_class.setdefault(detection.class_name, Counter())
            if best_index >= 0 and best_iou >= iou_threshold:
                true_positive += 1
                pred_counter["tp"] += 1
                matched_gt.add(best_index)
                matched_ious.append(best_iou)
            else:
                false_positive += 1
                pred_counter["fp"] += 1
        missed = len(frame_gt) - len(matched_gt)
        false_negative += missed
        for index, label in enumerate(frame_gt):
            if index not in matched_gt:
                per_class.setdefault(str(label["class_name"]), Counter())["fn"] += 1

    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return {
        "ground_truth_count": len(ground_truth),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "ignored_prediction": ignored_prediction,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_matched_iou": sum(matched_ious) / max(1, len(matched_ious)),
        "per_class": {key: dict(value) for key, value in sorted(per_class.items())},
    }


def _label_bbox(label: dict[str, Any]) -> BBox:
    bbox = label["bbox"]
    return (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))


def _classes_compatible(predicted: str, actual: str) -> bool:
    if predicted == actual:
        return True
    vehicle_group = {"car", "van", "truck", "bus"}
    return predicted in vehicle_group and actual in vehicle_group


def _class_in_scope(predicted: str, evaluated_classes: set[str]) -> bool:
    return any(_classes_compatible(predicted, actual) for actual in evaluated_classes)
