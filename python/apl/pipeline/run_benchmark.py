from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from apl.io import load_yaml, write_json
from apl.pipeline.run_scene import run_scene


def run_benchmark(config_path: Path, output_dir: Path = Path("reports/metrics")) -> Path:
    base = dict(load_yaml(config_path))
    thresholds = [0.25, 0.40, 0.55, 0.70]
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for threshold in thresholds:
        config = copy.deepcopy(base)
        pipeline = config.setdefault("pipeline", {})
        detector = pipeline.setdefault("detector", {})
        detector["confidence_threshold"] = threshold
        pipeline["run_id"] = f"benchmark_threshold_{str(threshold).replace('.', '_')}"
        temp_config = output_dir / f"benchmark_{threshold:.2f}.yaml"
        _write_yaml_like(temp_config, config)
        run_dir = run_scene(temp_config, scene=0)
        metrics = load_yaml(run_dir / "metrics.json")
        rows.append(
            {
                "threshold": threshold,
                "detections_per_frame": metrics["detection"]["detections_per_frame"],
                "track_count": metrics["tracking"]["track_count"],
                "mean_track_length": metrics["tracking"]["mean_track_length"],
                "detection_latency_ms": metrics["latency_ms"]["detection"]["mean"],
            }
        )
    summary_path = output_dir / "benchmark_summary.json"
    write_json(summary_path, {"threshold_ablation": rows})
    markdown = ["| threshold | detections/frame | track count | mean track length | detection ms |"]
    markdown.append("| --- | ---: | ---: | ---: | ---: |")
    for row in rows:
        latency = row["detection_latency_ms"]
        markdown.append(
            f"| {row['threshold']:.2f} | {row['detections_per_frame']:.2f} | "
            f"{row['track_count']} | {row['mean_track_length']:.2f} | {latency:.2f} |"
        )
    (output_dir / "threshold_ablation.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    return summary_path


def _write_yaml_like(path: Path, config: dict[str, Any]) -> None:
    import yaml

    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
