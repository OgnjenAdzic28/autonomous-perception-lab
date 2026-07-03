from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from apl.schema import Detection, Frame, bbox_center_bottom


class SyntheticDepthEstimator:
    def __init__(self, mode: str = "gradient", name: str = "synthetic-monocular-depth") -> None:
        self.mode = mode
        self.name = name

    def predict(self, frame: Frame) -> np.ndarray:
        width, height = frame.image.size
        y = np.linspace(42.0, 5.0, height, dtype=np.float32)[:, None]
        x_wave = np.sin(np.linspace(0, np.pi * 2, width, dtype=np.float32))[None, :] * 1.5
        depth = y + x_wave
        return np.clip(depth, 2.0, 60.0)

    def attach_distances(self, detections: list[Detection], depth: np.ndarray) -> list[Detection]:
        height, width = depth.shape
        enriched: list[Detection] = []
        for detection in detections:
            if detection.distance_m is not None:
                enriched.append(detection)
                continue
            u, v = bbox_center_bottom(detection.bbox)
            x = min(width - 1, max(0, int(round(u))))
            y = min(height - 1, max(0, int(round(v))))
            enriched.append(
                Detection(
                    frame_index=detection.frame_index,
                    class_name=detection.class_name,
                    confidence=detection.confidence,
                    bbox=detection.bbox,
                    model=detection.model,
                    distance_m=float(depth[y, x]),
                    source_track_id=detection.source_track_id,
                )
            )
        return enriched


class KittiVelodyneDepthEstimator(SyntheticDepthEstimator):
    def __init__(self, name: str = "kitti-velodyne-sparse-depth") -> None:
        super().__init__(mode="sparse-velodyne", name=name)

    def predict(self, frame: Frame) -> np.ndarray:
        velodyne_path = frame.metadata.get("velodyne_path")
        matrices = frame.metadata.get("calibration_matrices")
        if not isinstance(velodyne_path, str) or not isinstance(matrices, dict):
            return super().predict(frame)
        path = Path(velodyne_path)
        if not path.exists():
            return super().predict(frame)
        width, height = frame.image.size
        depth = np.full((height, width), np.nan, dtype=np.float32)
        points = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
        projected = _project_velodyne_to_image(points[:, :3], matrices)
        for u, v, z in projected:
            x = int(round(u))
            y = int(round(v))
            if 0 <= x < width and 0 <= y < height and z > 0:
                current = depth[y, x]
                if not np.isfinite(current) or z < current:
                    depth[y, x] = z
        return depth

    def attach_distances(self, detections: list[Detection], depth: np.ndarray) -> list[Detection]:
        enriched: list[Detection] = []
        height, width = depth.shape
        for detection in detections:
            if detection.distance_m is not None:
                enriched.append(detection)
                continue
            x1, y1, x2, y2 = detection.bbox
            x_start = max(0, int(np.floor(x1)))
            y_start = max(0, int(np.floor(y1)))
            x_end = min(width, int(np.ceil(x2)))
            y_end = min(height, int(np.ceil(y2)))
            crop = depth[y_start:y_end, x_start:x_end]
            valid = crop[np.isfinite(crop) & (crop > 0)]
            distance = float(np.median(valid)) if valid.size else None
            enriched.append(
                Detection(
                    frame_index=detection.frame_index,
                    class_name=detection.class_name,
                    confidence=detection.confidence,
                    bbox=detection.bbox,
                    model=detection.model,
                    distance_m=distance,
                    source_track_id=detection.source_track_id,
                )
            )
        return enriched


def _project_velodyne_to_image(points_xyz: np.ndarray, matrices: dict[str, Any]) -> np.ndarray:
    p2 = _matrix(matrices, "P2", (3, 4))
    r_rect = _matrix(matrices, "R_rect", (3, 3))
    tr_velo_cam = _matrix(matrices, "Tr_velo_cam", (3, 4))
    points_h = np.concatenate(
        [points_xyz.astype(np.float64), np.ones((points_xyz.shape[0], 1), dtype=np.float64)],
        axis=1,
    )
    cam = (tr_velo_cam @ points_h.T).T
    rect = (r_rect @ cam.T).T
    valid = rect[:, 2] > 0.1
    rect = rect[valid]
    rect_h = np.concatenate([rect, np.ones((rect.shape[0], 1), dtype=np.float64)], axis=1)
    image = (p2 @ rect_h.T).T
    uv = image[:, :2] / image[:, 2:3]
    return np.column_stack([uv[:, 0], uv[:, 1], rect[:, 2]])


def _matrix(matrices: dict[str, Any], key: str, shape: tuple[int, int]) -> np.ndarray:
    values = matrices.get(key)
    if not isinstance(values, list):
        raise ValueError(f"Missing KITTI calibration matrix {key}.")
    arr = np.asarray(values, dtype=np.float64)
    return arr.reshape(shape)
