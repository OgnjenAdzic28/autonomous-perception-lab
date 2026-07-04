# KITTI Tracking Real Run Analysis

- Run: `data/artifacts/runs/kitti_tracking_real`
- Dataset: `kitti-tracking`
- Frames: 12
- Detections: 37
- Tracks: 4
- Estimated ID switches: 0
- Mean valid sparse-depth pixels: 4.38%

## Real Data Evidence

- frames: `data/raw/kitti_tracking_sample/training/image_02/0000/*.png`
- calibration: `data/raw/kitti_tracking_sample/training/calib/0000.txt`
- labels: `data/raw/kitti_tracking_sample/training/label_02/0000.txt`
- velodyne: `data/raw/kitti_tracking_sample/training/velodyne/0000/*.bin`
- detector: `kitti-tracking-ground-truth-labels`
- depth: `kitti-velodyne-sparse-depth`
- source: `KITTI Vision Benchmark Suite on AWS Open Data`

## Class Counts

- cyclist: 12
- pedestrian: 6
- van: 19

## Distance Summary

- min: 5.78 m
- mean: 15.32 m
- max: 40.29 m

## Track Lengths

- track 1: 12 frames
- track 2: 12 frames
- track 3: 6 frames
- track 4: 7 frames

## Still Approximate

- Detection boxes/classes are real KITTI annotations, not learned-model predictions.
- Sparse depth is real projected Velodyne LiDAR, not dense monocular depth.
- BEV projection uses a simple bottom-center image point and camera intrinsics.
- Tracker IDs are produced by the project tracker and are not forced to KITTI track IDs.
