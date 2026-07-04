# Model Choices

The committed smoke pipeline uses deterministic lightweight model wrappers:

- `deterministic-fixture-detector`: emits stable car, pedestrian, cyclist, and
  traffic-cone detections on generated frames.
- `synthetic-monocular-depth`: emits a repeatable depth gradient used for
  distance summaries and approximate BEV projection.
- `kitti-tracking-ground-truth-labels`: uses official KITTI tracking labels as
  real detections for local real-data verification.
- `ultralytics-yolo11n-coco`: runs a COCO-pretrained Ultralytics YOLO model as
  the learned detector backend and evaluates outputs against KITTI labels.
- `kitti-velodyne-sparse-depth`: projects official KITTI Velodyne point clouds
  into the left camera to create sparse depth maps and depth overlays.

This keeps CI deterministic and avoids committing model weights.

## Planned Real Model Adapters

- Detection: Ultralytics YOLO or RT-DETR with normalized `Detection` output.
- Depth: Depth Anything or MiDaS with cached depth maps.
- Tracking: ByteTrack adapter beside the included centroid/IoU baseline.

Real adapters should preserve the same JSONL schema:

```json
{"frame_index": 0, "class": "car", "confidence": 0.91, "bbox": [65, 183, 175, 256], "model": "detector", "distance_m": 18.2}
```
