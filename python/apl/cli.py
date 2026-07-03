from __future__ import annotations

import argparse
from pathlib import Path

from apl.datasets import create_dataset_adapter
from apl.io import load_yaml
from apl.pipeline import run_benchmark, run_scene


def list_scenes_main() -> None:
    parser = argparse.ArgumentParser(description="List scenes for a configured dataset.")
    parser.add_argument(
        "--dataset",
        default="tiny",
        choices=["tiny", "nuscenes-mini", "kitti-smoke", "kitti-tracking"],
    )
    parser.add_argument("--root", default=None)
    args = parser.parse_args()
    root = (
        args.root
        or {
            "tiny": "tests/fixtures/tiny_scene",
            "nuscenes-mini": "data/raw/nuscenes",
            "kitti-smoke": "data/raw/kitti",
            "kitti-tracking": "data/raw/kitti_tracking_sample",
        }[args.dataset]
    )
    adapter = create_dataset_adapter(
        {
            "name": args.dataset,
            "root": root,
            "fallback_to_tiny": args.dataset == "nuscenes-mini",
        }
    )
    for index, scene_name in enumerate(adapter.list_scenes()):
        print(f"{index}: {scene_name}")


def run_scene_main() -> None:
    parser = argparse.ArgumentParser(description="Run one perception scene.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--scene", default=0, type=int)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    output_dir = run_scene(args.config, scene=args.scene, run_id=args.run_id)
    print(output_dir)


def run_benchmark_main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic benchmark ablations.")
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    output_path = run_benchmark(args.config)
    print(output_path)


def configured_dataset(config_path: Path) -> str:
    config = load_yaml(config_path)
    dataset = config.get("dataset", {})
    if isinstance(dataset, dict):
        return str(dataset.get("name", "unknown"))
    return "unknown"
