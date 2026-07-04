#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from apl.io import read_jsonl, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze a real KITTI perception run.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("reports/metrics"))
    args = parser.parse_args()
    summary = analyze_run(args.run_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.out_dir / f"{args.run_dir.name}_analysis.json", summary)
    (args.out_dir / f"{args.run_dir.name}_analysis.md").write_text(
        _to_markdown(summary), encoding="utf-8"
    )
    print(args.out_dir / f"{args.run_dir.name}_analysis.json")


def analyze_run(run_dir: Path) -> dict[str, Any]:
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    detections = read_jsonl(run_dir / "detections.jsonl")
    tracks = read_jsonl(run_dir / "tracks.jsonl")
    class_counts = Counter(str(row["class"]) for row in detections)
    distances = [
        float(row["distance_m"]) for row in detections if row.get("distance_m") is not None
    ]
    by_track: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in tracks:
        by_track[int(row["track_id"])].append(row)
    track_lengths = {track_id: len(rows) for track_id, rows in sorted(by_track.items())}
    artifact_sizes = {
        path.name: path.stat().st_size
        for path in sorted(run_dir.iterdir())
        if path.is_file() and path.name != "config.yaml"
    }
    return {
        "run_dir": str(run_dir),
        "dataset": metrics["dataset"],
        "real_data_evidence": {
            "frames": "data/raw/kitti_tracking_sample/training/image_02/0000/*.png",
            "calibration": "data/raw/kitti_tracking_sample/training/calib/0000.txt",
            "labels": "data/raw/kitti_tracking_sample/training/label_02/0000.txt",
            "velodyne": "data/raw/kitti_tracking_sample/training/velodyne/0000/*.bin",
            "detector": _detector_name(detections),
            "depth": "kitti-velodyne-sparse-depth",
            "source": "KITTI Vision Benchmark Suite on AWS Open Data",
        },
        "frame_count": metrics["detection"]["frame_count"],
        "detection_count": len(detections),
        "class_counts": dict(sorted(class_counts.items())),
        "distance_m": {
            "min": min(distances) if distances else None,
            "mean": sum(distances) / len(distances) if distances else None,
            "max": max(distances) if distances else None,
        },
        "track_count": len(by_track),
        "track_lengths": track_lengths,
        "estimated_id_switches": metrics["tracking"].get("estimated_id_switches"),
        "mean_valid_depth_pixel_ratio": metrics["depth"].get("mean_valid_pixel_ratio"),
        "detection_quality": metrics["detection"].get("quality_at_iou_0_50"),
        "artifact_sizes_bytes": artifact_sizes,
        "still_approximate": _limitations_for(detections),
    }


def _to_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# KITTI Tracking Real Run Analysis",
        "",
        f"- Run: `{summary['run_dir']}`",
        f"- Dataset: `{summary['dataset']}`",
        f"- Frames: {summary['frame_count']}",
        f"- Detections: {summary['detection_count']}",
        f"- Tracks: {summary['track_count']}",
        f"- Estimated ID switches: {_format_optional(summary['estimated_id_switches'])}",
        f"- Mean valid sparse-depth pixels: {summary['mean_valid_depth_pixel_ratio']:.2%}",
        "",
        "## Real Data Evidence",
        "",
    ]
    for key, value in summary["real_data_evidence"].items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Class Counts", ""])
    for key, value in summary["class_counts"].items():
        lines.append(f"- {key}: {value}")
    quality = summary.get("detection_quality")
    if isinstance(quality, dict):
        lines.extend(
            [
                "",
                "## Detection Quality At IoU 0.50",
                "",
                f"- ground truth: {quality['ground_truth_count']}",
                f"- true positives: {quality['true_positive']}",
                f"- false positives: {quality['false_positive']}",
                f"- false negatives: {quality['false_negative']}",
                f"- ignored out-of-scope predictions: {quality['ignored_prediction']}",
                f"- precision: {quality['precision']:.3f}",
                f"- recall: {quality['recall']:.3f}",
                f"- F1: {quality['f1']:.3f}",
                f"- mean matched IoU: {quality['mean_matched_iou']:.3f}",
            ]
        )
    distance = summary["distance_m"]
    lines.extend(
        [
            "",
            "## Distance Summary",
            "",
            f"- min: {distance['min']:.2f} m",
            f"- mean: {distance['mean']:.2f} m",
            f"- max: {distance['max']:.2f} m",
            "",
            "## Track Lengths",
            "",
        ]
    )
    for key, value in summary["track_lengths"].items():
        lines.append(f"- track {key}: {value} frames")
    lines.extend(["", "## Still Approximate", ""])
    for item in summary["still_approximate"]:
        lines.append(f"- {item}")
    return "\n".join(lines) + "\n"


def _detector_name(detections: list[dict[str, Any]]) -> str:
    if not detections:
        return "none"
    return str(detections[0].get("model", "unknown"))


def _limitations_for(detections: list[dict[str, Any]]) -> list[str]:
    detector = _detector_name(detections)
    limitations = [
        "Sparse depth is real projected Velodyne LiDAR, not dense monocular depth.",
        "BEV projection uses a simple bottom-center image point and camera intrinsics.",
        "Tracker IDs are produced by the project tracker and are not forced to KITTI track IDs.",
    ]
    if detector == "kitti-tracking-ground-truth-labels":
        limitations.insert(
            0,
            "Detection boxes/classes are real KITTI annotations, not learned-model predictions.",
        )
    else:
        limitations.insert(
            0,
            "Detector is a COCO-pretrained YOLO model evaluated on KITTI labels "
            "without fine-tuning.",
        )
    return limitations


def _format_optional(value: Any) -> str:
    if value is None:
        return "n/a"
    return str(value)


if __name__ == "__main__":
    main()
