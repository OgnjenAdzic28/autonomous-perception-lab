#!/usr/bin/env bash
set -euo pipefail

scripts/fetch_kitti_sample.sh --tracking-sample
uv run apl-run-scene --config configs/kitti_tracking_real.yaml --scene 0
uv run apl-run-scene --config configs/kitti_tracking_yolo.yaml --scene 0
cargo run -q -p replay_viewer -- data/artifacts/runs/kitti_tracking_yolo
uv run python scripts/analyze_real_run.py --run-dir data/artifacts/runs/kitti_tracking_yolo
scripts/export_demo.sh data/artifacts/runs/kitti_tracking_yolo
echo "Real KITTI verification passed."
