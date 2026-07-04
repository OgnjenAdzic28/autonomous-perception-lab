# Autonomous Perception Lab

## Abstract

Autonomous Perception Lab is a compact perception stack for driving scenes. It
loads a scene, produces 2D detections, estimates depth, tracks objects over time,
projects approximate bird's-eye-view positions, exports replay artifacts, and
records benchmark metrics. The committed v1 includes a deterministic tiny scene
for reproducible testing and dataset verification hooks for nuScenes mini and
KITTI.

## 1. Introduction

The project demonstrates the engineering shape of an autonomous driving
perception lab without claiming production autonomy. The goal is to connect
model wrappers, geometry, tracking, visual export, metrics, and Rust replay
parsing into one coherent artifact.

## 2. Dataset And Setup

The default smoke path uses synthetic frames generated in memory. The real-data
verification path uses KITTI tracking sequence `0000` from the official public
AWS Open Data mirror, with official calibration, labels, images, and Velodyne
point clouds. nuScenes mini and KITTI paths are documented in `docs/DATA.md`;
raw files are never committed.

## 3. Method

The pipeline normalizes detections into JSONL, estimates a per-pixel depth map,
samples distance at the bottom-center of each box, associates detections with an
IoU tracker, then projects image points into an approximate BEV plane using
camera intrinsics.

## 4. Experiments

The required threshold ablation runs confidence thresholds 0.25, 0.40, 0.55, and
0.70. It records detections per frame, track count, mean track length, and
detection latency. The KITTI learned-detector run uses a COCO-pretrained
Ultralytics YOLO model, evaluates it against official KITTI labels at IoU 0.50,
uses source track IDs for fragmentation checks where available, and projects
Velodyne point clouds for sparse depth.

## 5. Results

Run `uv run apl-run-benchmark --config configs/nuscenes_mini.yaml` to regenerate
`reports/metrics/benchmark_summary.json` and
`reports/metrics/threshold_ablation.md`. Run `scripts/run_real_kitti.sh` to
regenerate the learned YOLO/KITTI analysis. The latest learned-detector run on
12 KITTI tracking frames produced 43 detections and F1 0.632 at IoU 0.50 against
37 KITTI labels.

## 6. Failure Analysis

Five documented v1 failure cases:

1. Monocular depth can place tall objects too far away when the bottom of the box
   is occluded.
2. Similar adjacent cars can swap IDs if their boxes overlap heavily.
3. Cyclists with unusual silhouettes are sensitive to detector threshold.
4. BEV projection assumes a flat ground plane and ignores pitch/roll changes.
5. Small traffic cones disappear at high confidence thresholds, reducing scene
   completeness.

## 7. Runtime And Systems Notes

Python owns dataset adaptation, inference wrappers, tracking, metrics, and video
export. Rust owns replay schema parsing and validation through the
`replay_viewer` crate.

## 8. Limitations

The committed path is deterministic and CPU-friendly. It is not a safety system,
does not train a model, and does not ship public dataset files or private model
weights.

## 9. Future Work

Add real nuScenes frame loading through the official devkit, add YOLO/Depth
Anything adapters, compare ByteTrack against the baseline tracker, and replace
the summary replay CLI with a richer Rerun or WGPU viewer.

## References

- nuScenes: https://www.nuscenes.org/nuscenes
- KITTI: https://www.cvlibs.net/datasets/kitti/
- Rerun: https://rerun.io/docs/getting-started
