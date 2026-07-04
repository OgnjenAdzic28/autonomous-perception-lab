from __future__ import annotations

from dataclasses import dataclass

from apl.geometry.projection import image_point_to_bev
from apl.schema import Calibration, Detection, Track, bbox_center_bottom, bbox_iou


@dataclass
class _State:
    track_id: int
    class_name: str
    bbox: tuple[float, float, float, float]
    source_track_id: int | None = None
    age: int = 0


class SimpleTracker:
    def __init__(self, iou_threshold: float = 0.15, max_age: int = 2) -> None:
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self._next_id = 1
        self._states: list[_State] = []

    def update(self, detections: list[Detection], calibration: Calibration) -> list[Track]:
        assigned_states: set[int] = set()
        tracks: list[Track] = []
        for detection in detections:
            best_state_index = -1
            best_iou = 0.0
            for index, state in enumerate(self._states):
                if index in assigned_states or state.class_name != detection.class_name:
                    continue
                iou = bbox_iou(state.bbox, detection.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_state_index = index
            if best_state_index >= 0 and best_iou >= self.iou_threshold:
                state = self._states[best_state_index]
                assigned_states.add(best_state_index)
                state.bbox = detection.bbox
                state.source_track_id = detection.source_track_id
                state.age = 0
            else:
                state = _State(
                    self._next_id,
                    detection.class_name,
                    detection.bbox,
                    source_track_id=detection.source_track_id,
                )
                self._next_id += 1
                self._states.append(state)
                assigned_states.add(len(self._states) - 1)
            distance = detection.distance_m if detection.distance_m is not None else 25.0
            u, v = bbox_center_bottom(detection.bbox)
            bev_x, bev_y = image_point_to_bev(u, v, distance, calibration)
            tracks.append(
                Track(
                    frame_index=detection.frame_index,
                    track_id=state.track_id,
                    class_name=detection.class_name,
                    confidence=detection.confidence,
                    bbox=detection.bbox,
                    distance_m=detection.distance_m,
                    bev_x_m=bev_x,
                    bev_y_m=bev_y,
                    source_track_id=detection.source_track_id,
                )
            )
        for index, state in enumerate(self._states):
            if index not in assigned_states:
                state.age += 1
        self._states = [state for state in self._states if state.age <= self.max_age]
        return tracks
