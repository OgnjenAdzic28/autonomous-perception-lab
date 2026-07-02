from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image

BBox = Tuple[float, float, float, float]


@dataclass(frozen=True)
class Calibration:
    fx: float
    fy: float
    cx: float
    cy: float
    camera_height_m: float = 1.55


@dataclass
class Frame:
    frame_index: int
    timestamp_s: float
    image: Image.Image
    calibration: Calibration
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Detection:
    frame_index: int
    class_name: str
    confidence: float
    bbox: BBox
    model: str
    distance_m: Optional[float] = None
    source_track_id: Optional[int] = None


@dataclass(frozen=True)
class Track:
    frame_index: int
    track_id: int
    class_name: str
    confidence: float
    bbox: BBox
    distance_m: Optional[float]
    bev_x_m: float
    bev_y_m: float
    source_track_id: Optional[int] = None


@dataclass(frozen=True)
class DepthSummary:
    frame_index: int
    min_m: float
    max_m: float
    mean_m: float
    model: str
    valid_pixel_count: int
    valid_pixel_ratio: float


def depth_to_summary(frame_index: int, depth: np.ndarray, model: str) -> DepthSummary:
    valid = np.isfinite(depth) & (depth > 0)
    valid_values = depth[valid]
    if valid_values.size == 0:
        min_m = 0.0
        max_m = 0.0
        mean_m = 0.0
    else:
        min_m = float(np.min(valid_values))
        max_m = float(np.max(valid_values))
        mean_m = float(np.mean(valid_values))
    return DepthSummary(
        frame_index=frame_index,
        min_m=min_m,
        max_m=max_m,
        mean_m=mean_m,
        model=model,
        valid_pixel_count=int(np.count_nonzero(valid)),
        valid_pixel_ratio=float(np.count_nonzero(valid) / depth.size),
    )


def bbox_center_bottom(bbox: BBox) -> Tuple[float, float]:
    x1, _y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, y2)


def bbox_area(bbox: BBox) -> float:
    x1, y1, x2, y2 = bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def bbox_iou(a: BBox, b: BBox) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = bbox_area((ix1, iy1, ix2, iy2))
    union = bbox_area(a) + bbox_area(b) - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def detection_to_json(detection: Detection) -> Dict[str, Any]:
    return {
        "frame_index": detection.frame_index,
        "class": detection.class_name,
        "confidence": detection.confidence,
        "bbox": list(detection.bbox),
        "model": detection.model,
        "distance_m": detection.distance_m,
        "source_track_id": detection.source_track_id,
    }


def track_to_json(track: Track) -> Dict[str, Any]:
    return {
        "frame_index": track.frame_index,
        "track_id": track.track_id,
        "class": track.class_name,
        "confidence": track.confidence,
        "bbox": list(track.bbox),
        "distance_m": track.distance_m,
        "source_track_id": track.source_track_id,
        "bev": {"x_m": track.bev_x_m, "y_m": track.bev_y_m},
    }


def depth_summary_to_json(summary: DepthSummary) -> Dict[str, Any]:
    return {
        "frame_index": summary.frame_index,
        "min_m": summary.min_m,
        "max_m": summary.max_m,
        "mean_m": summary.mean_m,
        "model": summary.model,
        "valid_pixel_count": summary.valid_pixel_count,
        "valid_pixel_ratio": summary.valid_pixel_ratio,
    }
