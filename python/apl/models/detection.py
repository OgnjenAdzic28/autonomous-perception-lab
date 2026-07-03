from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from apl.schema import BBox, Detection, Frame, bbox_iou


@dataclass(frozen=True)
class _RawYoloDetection:
    raw_class: str
    class_name: str
    confidence: float
    bbox: BBox


class UltralyticsYoloDetector:
    def __init__(
        self,
        model_path: str = "yolo11n.pt",
        confidence_threshold: float = 0.25,
        image_size: int = 640,
        name: str = "ultralytics-yolo11n-coco",
    ) -> None:
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.image_size = image_size
        self.name = name
        self._model: Any | None = None

    def predict(self, frame: Frame) -> list[Detection]:
        model = self._load_model()
        results = model.predict(
            frame.image,
            imgsz=self.image_size,
            conf=self.confidence_threshold,
            verbose=False,
        )
        if not results:
            return []
        result = results[0]
        raw_detections: list[_RawYoloDetection] = []
        for box in result.boxes:
            class_id = int(box.cls.cpu().numpy()[0])
            raw_name = str(result.names[class_id])
            class_name = _normalize_coco_class(raw_name)
            if class_name is None:
                continue
            xyxy = box.xyxy.cpu().numpy()[0]
            raw_detections.append(
                _RawYoloDetection(
                    raw_class=raw_name,
                    class_name=class_name,
                    confidence=float(box.conf.cpu().numpy()[0]),
                    bbox=(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])),
                )
            )
        detections: list[Detection] = []
        for item in _merge_cyclists(raw_detections):
            detections.append(
                Detection(
                    frame_index=frame.frame_index,
                    class_name=item.class_name,
                    confidence=item.confidence,
                    bbox=item.bbox,
                    model=self.name,
                )
            )
        return detections

    def _load_model(self) -> Any:
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self.model_path)
        return self._model


class KittiLabelDetector:
    def __init__(
        self, confidence_threshold: float = 0.0, name: str = "kitti-tracking-ground-truth-labels"
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.name = name

    def predict(self, frame: Frame) -> list[Detection]:
        labels = frame.metadata.get("labels", [])
        if not isinstance(labels, list):
            return []
        detections: list[Detection] = []
        for label in labels:
            if not isinstance(label, dict):
                continue
            bbox = _bbox_or_none(label.get("bbox"))
            if bbox is None:
                continue
            confidence = 1.0
            if confidence < self.confidence_threshold:
                continue
            detections.append(
                Detection(
                    frame_index=frame.frame_index,
                    class_name=str(label.get("class_name", "unknown")),
                    confidence=confidence,
                    bbox=bbox,
                    model=self.name,
                    distance_m=float(label["distance_m"])
                    if label.get("distance_m") is not None
                    else None,
                    source_track_id=int(label["track_id"])
                    if label.get("track_id") is not None
                    else None,
                )
            )
        return detections


class DeterministicDetector:
    def __init__(
        self, confidence_threshold: float = 0.4, name: str = "deterministic-fixture-detector"
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.name = name

    def predict(self, frame: Frame) -> list[Detection]:
        i = frame.frame_index
        raw = [
            ("car", 0.91, (65 + i * 9, 183, 175 + i * 9, 256)),
            ("car", 0.84, (420 - i * 5, 160, 505 - i * 5, 222)),
            ("pedestrian", 0.73, (278 + i * 3, 154, 294 + i * 3, 224)),
            ("cyclist", 0.62, (500 - i * 2, 178, 550 - i * 2, 235)),
            ("traffic_cone", 0.31, (224, 205, 240, 245)),
        ]
        detections: list[Detection] = []
        for class_name, confidence, bbox in raw:
            if confidence < self.confidence_threshold:
                continue
            bbox_values = (
                float(bbox[0]),
                float(bbox[1]),
                float(bbox[2]),
                float(bbox[3]),
            )
            detections.append(
                Detection(
                    frame_index=frame.frame_index,
                    class_name=class_name,
                    confidence=confidence,
                    bbox=bbox_values,
                    model=self.name,
                )
            )
        return detections


def _bbox_or_none(value: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(value, tuple) and not isinstance(value, list):
        return None
    if len(value) != 4:
        return None
    if not all(isinstance(item, int | float) for item in value):
        return None
    return (float(value[0]), float(value[1]), float(value[2]), float(value[3]))


def _normalize_coco_class(class_name: str) -> str | None:
    mapping = {
        "person": "pedestrian",
        "bicycle": "cyclist",
        "car": "car",
        "motorcycle": "cyclist",
        "bus": "bus",
        "truck": "truck",
        "traffic light": "traffic_light",
        "stop sign": "traffic_sign",
    }
    return mapping.get(class_name)


def _merge_cyclists(items: list[_RawYoloDetection]) -> list[_RawYoloDetection]:
    people = [item for item in items if item.raw_class == "person"]
    bicycles = [item for item in items if item.raw_class in {"bicycle", "motorcycle"}]
    used_people: set[int] = set()
    used_bicycles: set[int] = set()
    merged: list[_RawYoloDetection] = []

    for bicycle_index, bicycle in enumerate(bicycles):
        best_person_index = -1
        best_score = 0.0
        for person_index, person in enumerate(people):
            if person_index in used_people:
                continue
            score = _cyclist_pair_score(person.bbox, bicycle.bbox)
            if score > best_score:
                best_score = score
                best_person_index = person_index
        if best_person_index >= 0 and best_score >= 0.15:
            person = people[best_person_index]
            used_people.add(best_person_index)
            used_bicycles.add(bicycle_index)
            merged.append(
                _RawYoloDetection(
                    raw_class="person+bicycle",
                    class_name="cyclist",
                    confidence=max(person.confidence, bicycle.confidence),
                    bbox=_union_bbox(person.bbox, bicycle.bbox),
                )
            )

    for item in items:
        if item.raw_class == "person":
            person_index = people.index(item)
            if person_index in used_people:
                continue
            merged.append(item)
        elif item.raw_class in {"bicycle", "motorcycle"}:
            bicycle_index = bicycles.index(item)
            if bicycle_index in used_bicycles:
                continue
            merged.append(item)
        else:
            merged.append(item)
    return merged


def _cyclist_pair_score(person: BBox, bicycle: BBox) -> float:
    iou = bbox_iou(person, bicycle)
    px1, py1, px2, py2 = person
    bx1, by1, bx2, by2 = bicycle
    horizontal_overlap = max(0.0, min(px2, bx2) - max(px1, bx1)) / max(
        1.0, min(px2 - px1, bx2 - bx1)
    )
    vertical_gap = max(0.0, by1 - py2)
    normalized_gap = vertical_gap / max(1.0, by2 - py1)
    return max(iou, horizontal_overlap * max(0.0, 1.0 - normalized_gap))


def _union_bbox(a: BBox, b: BBox) -> BBox:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
