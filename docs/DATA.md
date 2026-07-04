# Dataset Setup

Raw autonomous driving datasets are intentionally excluded from Git. The default
CI and smoke path uses deterministic synthetic frames so reviewers can validate
the pipeline without accounts, downloads, or GPU hardware.

## Tiny Fixture

```bash
uv run python scripts/verify_data.py --dataset tiny
uv run apl-run-scene --config configs/tiny_smoke.yaml --scene 0
```

Frames are generated in memory and are license-safe.

## nuScenes Mini

Expected root:

```bash
data/raw/nuscenes/
```

Required layout:

```text
data/raw/nuscenes/
  v1.0-mini/
    scene.json
    sample.json
  samples/
    CAM_FRONT/
```

Use:

```bash
scripts/fetch_nuscenes_mini.sh
uv run python scripts/verify_data.py --dataset nuscenes-mini
```

The fetch script does not embed credentials. If the official site requires a
login, download the mini split manually from https://www.nuscenes.org/nuscenes.

## KITTI Smoke

Expected root:

```bash
data/raw/kitti/
```

Required v1 folders:

```text
data/raw/kitti/
  training/
    image_2/
    calib/
```

Use:

```bash
scripts/fetch_kitti_sample.sh
uv run python scripts/verify_data.py --dataset kitti-smoke
```

## KITTI Tracking Sample

This is the real-data path used for local verification. It fetches official
KITTI tracking calibration and labels, then selectively extracts the first 12
left-camera frames and matching Velodyne point clouds from sequence `0000` from
the public AWS Open Data mirror without downloading the full image or point-cloud
archives.

```bash
scripts/fetch_kitti_sample.sh --tracking-sample
uv run python scripts/verify_data.py --dataset kitti-tracking
uv run apl-run-scene --config configs/kitti_tracking_real.yaml --scene 0
```

Expected local layout:

```text
data/raw/kitti_tracking_sample/
  training/
    calib/0000.txt
    label_02/0000.txt
    image_02/0000/000000.png
    velodyne/0000/000000.bin
```

License: KITTI on AWS is listed as Creative Commons
Attribution-NonCommercial-ShareAlike 3.0. Do not commit raw frames, labels, or
calibration files to Git.
