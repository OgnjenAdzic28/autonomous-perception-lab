#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path

from apl.datasets.adapters import (
    BaseDatasetAdapter,
    DatasetError,
    KittiAdapter,
    KittiTrackingAdapter,
    NuScenesAdapter,
    TinySceneAdapter,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify local dataset layout.")
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["tiny", "nuscenes-mini", "kitti-smoke", "kitti-tracking"],
    )
    parser.add_argument("--root", default=None)
    args = parser.parse_args()
    adapter: BaseDatasetAdapter
    if args.dataset == "tiny":
        adapter = TinySceneAdapter(Path(args.root or "tests/fixtures/tiny_scene"))
    elif args.dataset == "nuscenes-mini":
        adapter = NuScenesAdapter(
            Path(args.root or os.getenv("NUSCENES_ROOT", "data/raw/nuscenes"))
        )
    elif args.dataset == "kitti-smoke":
        adapter = KittiAdapter(Path(args.root or os.getenv("KITTI_ROOT", "data/raw/kitti")))
    else:
        adapter = KittiTrackingAdapter(
            Path(args.root or os.getenv("KITTI_TRACKING_ROOT", "data/raw/kitti_tracking_sample"))
        )
    try:
        checked = adapter.verify()
    except DatasetError as error:
        raise SystemExit(str(error)) from error
    print(f"{args.dataset}: ok")
    for item in checked:
        print(f"- {item}")
    if args.dataset == "kitti-tracking":
        velodyne = Path(
            args.root or os.getenv("KITTI_TRACKING_ROOT", "data/raw/kitti_tracking_sample")
        )
        velodyne = velodyne / "training" / "velodyne"
        print(f"- {velodyne} ({'present' if velodyne.exists() else 'missing optional velodyne'})")


if __name__ == "__main__":
    main()
