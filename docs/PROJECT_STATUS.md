# Project Status

This document keeps the repository honest about what is implemented today.

## Implemented And Verified

- Real KITTI tracking sample fetch from the official AWS Open Data mirror.
- Real camera frames from KITTI tracking sequence `0000`, frames `000000`-`000011`.
- Real KITTI calibration parsing.
- Real KITTI 2D/3D labels as a label-backed detection baseline.
- COCO-pretrained Ultralytics YOLO learned detector over real KITTI frames.
- Detection precision/recall/F1 evaluation against KITTI labels at IoU 0.50.
- Real KITTI Velodyne point cloud fetching and sparse depth projection.
- Multi-object tracking over the real KITTI detections.
- Source-track fragmentation and estimated ID switch metrics.
- Approximate BEV projection and side-by-side replay video export.
- Rust replay parser for generated replay artifacts.
- CI-safe synthetic smoke path that requires no dataset download.

## Current Real KITTI Run

Run:

```bash
scripts/run_real_kitti.sh
```

Evidence:

```text
data/artifacts/runs/kitti_tracking_yolo/
reports/metrics/kitti_tracking_yolo_analysis.md
reports/demo/autonomous_perception_lab_60s.mp4
```

Latest verified result:

- 12 real frames
- 43 learned YOLO detections evaluated against 37 KITTI labels
- detection quality at IoU 0.50: precision 0.615, recall 0.649, F1 0.632
- 8 project tracks generated from learned detections
- projected sparse Velodyne depth on about 4.38% of image pixels

## Not Yet Implemented

- Dense monocular depth from a pretrained model. Current real-data depth is
  sparse projected Velodyne LiDAR.
- Full nuScenes mini frame loading. nuScenes verification hooks and docs exist,
  but account-gated data is not downloaded automatically.
- A custom interactive Rust/WGPU viewer. The Rust layer currently validates and
  summarizes replay artifacts.

## Claim Boundary

This is now a real-data perception/replay pipeline with a learned detector,
sparse LiDAR depth, tracking, BEV projection, replay export, and quantitative
evaluation. It is not a self-driving system, not a leaderboard submission, and
the detector is not fine-tuned on KITTI.
