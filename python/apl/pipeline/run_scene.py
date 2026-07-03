from __future__ import annotations

import shutil
import time
from math import ceil
from pathlib import Path
from typing import Any, Mapping, Optional

from PIL import Image

from apl.datasets import create_dataset_adapter
from apl.evaluation.depth_metrics import summarize_depth
from apl.evaluation.detection_metrics import summarize_detections
from apl.evaluation.tracking_metrics import summarize_tracks
from apl.geometry.bev import render_bev
from apl.io import load_yaml, write_json, write_jsonl
from apl.models import (
    DeterministicDetector,
    KittiLabelDetector,
    KittiVelodyneDepthEstimator,
    SyntheticDepthEstimator,
    UltralyticsYoloDetector,
)
from apl.schema import (
    DepthSummary,
    Detection,
    Track,
    depth_summary_to_json,
    depth_to_summary,
    detection_to_json,
    track_to_json,
)
from apl.tracking import SimpleTracker
from apl.visualization import render_overlay, write_video


def run_scene(config_path: Path, scene: int = 0, run_id: Optional[str] = None) -> Path:
    config = load_yaml(config_path)
    dataset_config = config.get("dataset", {})
    if not isinstance(dataset_config, Mapping):
        raise ValueError("config.dataset must be a mapping")
    pipeline_config = config.get("pipeline", {})
    if not isinstance(pipeline_config, Mapping):
        raise ValueError("config.pipeline must be a mapping")

    run_name = run_id or str(pipeline_config.get("run_id", f"run_{int(time.time())}"))
    output_root = Path(str(pipeline_config.get("output_root", "data/artifacts/runs")))
    output_dir = output_root / run_name
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, output_dir / "config.yaml")

    adapter = create_dataset_adapter(dataset_config)
    max_frames = int(pipeline_config.get("max_frames", 12))
    detector_cfg = pipeline_config.get("detector", {})
    depth_cfg = pipeline_config.get("depth", {})
    tracker_cfg = pipeline_config.get("tracker", {})
    render_cfg = pipeline_config.get("render", {})

    detector_name = str(_mapping_get(detector_cfg, "name", "deterministic-fixture-detector"))
    detector: Any
    if detector_name == "kitti-tracking-ground-truth-labels":
        detector = KittiLabelDetector(
            confidence_threshold=float(_mapping_get(detector_cfg, "confidence_threshold", 0.0)),
            name=detector_name,
        )
    elif detector_name.startswith("ultralytics-"):
        detector = UltralyticsYoloDetector(
            model_path=str(_mapping_get(detector_cfg, "model_path", "yolo11n.pt")),
            confidence_threshold=float(_mapping_get(detector_cfg, "confidence_threshold", 0.25)),
            image_size=int(_mapping_get(detector_cfg, "image_size", 640)),
            name=detector_name,
        )
    else:
        detector = DeterministicDetector(
            confidence_threshold=float(_mapping_get(detector_cfg, "confidence_threshold", 0.4)),
            name=detector_name,
        )
    depth_name = str(_mapping_get(depth_cfg, "name", "synthetic-monocular-depth"))
    depth_model: Any
    if depth_name == "kitti-velodyne-sparse-depth":
        depth_model = KittiVelodyneDepthEstimator(name=depth_name)
    else:
        depth_model = SyntheticDepthEstimator(
            mode=str(_mapping_get(depth_cfg, "mode", "gradient")),
            name=depth_name,
        )
    tracker = SimpleTracker(
        iou_threshold=float(_mapping_get(tracker_cfg, "iou_threshold", 0.15)),
        max_age=int(_mapping_get(tracker_cfg, "max_age", 2)),
    )
    fps = int(_mapping_get(render_cfg, "fps", 6))

    all_detections: list[Detection] = []
    all_tracks: list[Track] = []
    all_ground_truth: list[dict[str, Any]] = []
    depth_summaries: list[DepthSummary] = []
    overlay_frames: list[Image.Image] = []
    bev_frames: list[Image.Image] = []
    replay_frames: list[dict[str, Any]] = []
    stage_latency_ms: dict[str, list[float]] = {
        "detection": [],
        "depth": [],
        "tracking": [],
        "render": [],
    }

    for frame in adapter.iter_scene(scene=scene, max_frames=max_frames):
        all_ground_truth.extend(_frame_ground_truth(frame))
        start = time.perf_counter()
        detections = detector.predict(frame)
        stage_latency_ms["detection"].append(_elapsed_ms(start))

        start = time.perf_counter()
        depth = depth_model.predict(frame)
        detections = depth_model.attach_distances(detections, depth)
        depth_summary = depth_to_summary(frame.frame_index, depth, depth_model.name)
        depth_summaries.append(depth_summary)
        stage_latency_ms["depth"].append(_elapsed_ms(start))

        start = time.perf_counter()
        tracks = tracker.update(detections, frame.calibration)
        stage_latency_ms["tracking"].append(_elapsed_ms(start))

        start = time.perf_counter()
        overlay = render_overlay(frame.image, tracks, depth)
        bev = render_bev(tracks)
        combined = Image.new(
            "RGB", (overlay.width + bev.width, max(overlay.height, bev.height)), (18, 20, 22)
        )
        combined.paste(overlay, (0, 0))
        combined.paste(bev, (overlay.width, 0))
        overlay_frames.append(combined)
        bev_frames.append(bev)
        stage_latency_ms["render"].append(_elapsed_ms(start))

        all_detections.extend(detections)
        all_tracks.extend(tracks)
        replay_frames.append(
            {
                "frame_index": frame.frame_index,
                "timestamp_s": frame.timestamp_s,
                "detections": [detection_to_json(detection) for detection in detections],
                "tracks": [track_to_json(track) for track in tracks],
                "depth": depth_summary_to_json(depth_summary),
            }
        )

    write_jsonl(
        output_dir / "detections.jsonl", [detection_to_json(item) for item in all_detections]
    )
    write_jsonl(output_dir / "tracks.jsonl", [track_to_json(item) for item in all_tracks])
    write_jsonl(
        output_dir / "depth_summary.jsonl",
        [depth_summary_to_json(item) for item in depth_summaries],
    )
    write_video(output_dir / "overlay.mp4", overlay_frames, fps=fps)
    write_video(output_dir / "bev.mp4", bev_frames, fps=fps)
    write_json(
        output_dir / "replay.rrd",
        {
            "schema_version": 1,
            "project": "Autonomous Perception Lab",
            "dataset": adapter.name,
            "frames": replay_frames,
        },
    )

    frame_count = len(depth_summaries)
    metrics: dict[str, Any] = {
        "run_id": run_name,
        "dataset": adapter.name,
        "scene": scene,
        "artifacts": {
            "detections": "detections.jsonl",
            "tracks": "tracks.jsonl",
            "depth": "depth_summary.jsonl",
            "overlay": "overlay.mp4",
            "bev": "bev.mp4",
            "replay": "replay.rrd",
        },
        "detection": summarize_detections(all_detections, frame_count, all_ground_truth),
        "tracking": summarize_tracks(all_tracks),
        "depth": summarize_depth(depth_summaries),
        "latency_ms": {
            key: {
                "mean": sum(values) / max(1, len(values)),
                "p95": _percentile(values, 0.95),
            }
            for key, values in stage_latency_ms.items()
        },
        "limitations": [
            "BEV projection uses depth plus bottom-center box points, "
            "so locations are approximate.",
            "The default smoke path uses synthetic frames when public datasets are unavailable.",
        ],
    }
    write_json(output_dir / "metrics.json", metrics)
    return output_dir


def _elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, ceil(percentile * len(ordered)) - 1))
    return ordered[index]


def _mapping_get(value: Any, key: str, default: Any) -> Any:
    if isinstance(value, Mapping):
        return value.get(key, default)
    return default


def _frame_ground_truth(frame: Any) -> list[dict[str, Any]]:
    labels = frame.metadata.get("labels", [])
    if not isinstance(labels, list):
        return []
    rows: list[dict[str, Any]] = []
    for label in labels:
        if not isinstance(label, dict):
            continue
        bbox = label.get("bbox")
        if not isinstance(bbox, tuple) and not isinstance(bbox, list):
            continue
        if len(bbox) != 4:
            continue
        rows.append(
            {
                "frame_index": frame.frame_index,
                "class_name": str(label.get("class_name", "unknown")),
                "bbox": [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])],
                "source_track_id": label.get("track_id"),
            }
        )
    return rows
