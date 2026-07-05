# Autonomous Perception Lab

[![CI](https://github.com/OgnjenAdzic28/autonomous-perception-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/OgnjenAdzic28/autonomous-perception-lab/actions/workflows/ci.yml)
[![Hugging Face Space](https://img.shields.io/badge/Hugging%20Face-Live%20Demo-yellow)](https://huggingface.co/spaces/OgnjenAdzic28/autonomous-perception-lab)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](pyproject.toml)
[![Rust](https://img.shields.io/badge/rust-stable-orange)](Cargo.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Research-style autonomous driving perception stack with deterministic smoke
tests, real KITTI verification, learned object detection, sparse LiDAR depth
projection, multi-object tracking, approximate bird's-eye-view visualization,
metrics, video export, and a Rust replay parser.

The reviewer path is intentionally CPU-friendly: CI uses a tiny synthetic scene,
while `scripts/run_real_kitti.sh` fetches a small real KITTI tracking sample and
runs the full artifact path on real camera frames, labels, calibration, and
Velodyne point clouds.

**Live demo:** [Hugging Face Space](https://huggingface.co/spaces/OgnjenAdzic28/autonomous-perception-lab)

The Space includes a calibrated KITTI replay plus a short-video upload tab that
runs YOLO annotations on user-provided clips. Uploaded videos are 2D YOLO-only;
calibrated sparse depth, BEV, and tracking are demonstrated on the KITTI replay.

## Highlights

- Real KITTI tracking sample fetcher with official labels, calibration, RGB
  frames, and Velodyne point clouds.
- COCO-pretrained Ultralytics YOLO detector path plus a label-backed baseline.
- Sparse Velodyne projection into camera space for depth-aware visualization.
- Lightweight tracker, approximate BEV projection, replay JSON, overlay video,
  BEV video, and metrics exports.
- Rust replay parser for validating generated replay artifacts.
- CI-friendly synthetic fixture so reviewers can verify the pipeline without
  downloading large datasets.

## Current KITTI Results

`configs/kitti_tracking_yolo.yaml` evaluates sequence `0000`, frames
`000000`-`000011`.

| Metric | Value |
| --- | ---: |
| Evaluated frames | 12 |
| YOLO detections | 43 |
| Tracks produced | 8 |
| Detection precision @ IoU 0.50 | 0.615 |
| Detection recall @ IoU 0.50 | 0.649 |
| Detection F1 @ IoU 0.50 | 0.632 |
| Mean matched IoU | 0.697 |
| Sparse-depth pixel coverage | 4.38% |

## Quickstart

```bash
uv sync --extra dev
cargo fetch
scripts/run_smoke.sh --fixture tiny
```

Python 3.12+ is required.

Run the PRD command:

```bash
uv run apl-run-scene --config configs/nuscenes_mini.yaml --scene 0
```

If `data/raw/nuscenes` is unavailable, this config falls back to the deterministic
tiny fixture and still emits the full artifact set:

```text
data/artifacts/runs/nuscenes_mini_smoke/
  config.yaml
  metrics.json
  detections.jsonl
  tracks.jsonl
  depth_summary.jsonl
  replay.rrd
  overlay.mp4
  bev.mp4
```

## Commands

```bash
uv run apl-list-scenes --dataset tiny
uv run apl-list-scenes --dataset kitti-tracking
uv run apl-list-scenes --dataset nuscenes-mini
uv run apl-run-scene --config configs/tiny_smoke.yaml --scene 0
uv run apl-run-scene --config configs/kitti_tracking_real.yaml --scene 0
uv run apl-run-scene --config configs/kitti_tracking_yolo.yaml --scene 0
uv run apl-run-benchmark --config configs/nuscenes_mini.yaml
cargo run -p replay_viewer -- data/artifacts/runs/nuscenes_mini_smoke
scripts/export_demo.sh
```

## Repository Layout

```text
configs/                  Pipeline configs for tiny, nuScenes-style, and KITTI runs
python/apl/               Dataset adapters, models, geometry, tracking, evaluation, export
crates/                   Rust replay parser and typed replay structures
scripts/                  Dataset fetchers, smoke tests, real KITTI run, demo export
tests/                    Focused Python tests for metrics, geometry, tracking, pipeline
docs/                     Dataset, model, evaluation, deployment, and status notes
deploy/huggingface_space/ Gradio Space app and public demo assets
reports/                  Paper-style writeup and generated metric summaries
```

## Verification

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
cargo fmt --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --all
scripts/run_smoke.sh --fixture tiny
```

Full local verification with real data:

```bash
scripts/run_real_kitti.sh
```

## Dataset Setup

Raw datasets are not committed. See [docs/DATA.md](docs/DATA.md).

```bash
scripts/fetch_nuscenes_mini.sh
uv run python scripts/verify_data.py --dataset nuscenes-mini
scripts/fetch_kitti_sample.sh --tracking-sample
uv run python scripts/verify_data.py --dataset kitti-tracking
scripts/run_real_kitti.sh
```

`configs/kitti_tracking_yolo.yaml` runs a COCO-pretrained Ultralytics YOLO model
on real KITTI tracking images, evaluates it against official KITTI 2D labels,
tracks detections, projects sparse Velodyne depth, and exports replay artifacts.
`configs/kitti_tracking_real.yaml` remains as a label-backed upper-bound
baseline.

## Architecture

```mermaid
flowchart LR
  A["Dataset adapter"] --> B["2D detector"]
  B --> C["Depth estimator"]
  C --> D["Tracker"]
  D --> E["Approximate BEV projection"]
  E --> F["Overlay and BEV videos"]
  D --> G["Replay JSON"]
  G --> H["Rust replay_viewer parser"]
  D --> I["Metrics and ablations"]
```

Python owns dataset adapters, model wrappers, geometry, tracking, evaluation,
and video export. Rust owns typed replay parsing and validation.

## Report And Demo

- Live Hugging Face Space: [OgnjenAdzic28/autonomous-perception-lab](https://huggingface.co/spaces/OgnjenAdzic28/autonomous-perception-lab)
- Paper-style report: [reports/paper.md](reports/paper.md)
- Current status and claim boundary: [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md)
- Deployment notes: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)
- Metrics definitions: [docs/EVALUATION.md](docs/EVALUATION.md)
- Model plan: [docs/MODELS.md](docs/MODELS.md)

Generate demo assets locally:

```bash
scripts/export_demo.sh
```

Expected outputs:

```text
reports/demo/autonomous_perception_lab_60s.mp4
reports/demo/autonomous_perception_lab_short.gif
reports/demo/thumbnail.png
```

## Limitations

This repository does not claim self-driving readiness. The real KITTI run uses
a COCO-pretrained YOLO detector, a label-backed upper-bound baseline, and
projected Velodyne for sparse depth. BEV projection is approximate and uses
depth plus bottom-center box points, so it is intended for visualization and
research discussion rather than safety decisions.
