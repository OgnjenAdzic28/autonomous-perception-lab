#!/usr/bin/env bash
set -euo pipefail

RUN_DIR="${1:-data/artifacts/runs/kitti_tracking_yolo}"
if [[ ! -s "${RUN_DIR}/overlay.mp4" ]]; then
  uv run apl-run-scene --config configs/kitti_tracking_yolo.yaml --scene 0
fi
mkdir -p reports/demo
cp "${RUN_DIR}/overlay.mp4" reports/demo/autonomous_perception_lab_60s.mp4
uv run python - <<'PY'
from pathlib import Path
import imageio.v3 as iio
from PIL import Image

video = Path("reports/demo/autonomous_perception_lab_60s.mp4")
frames = list(iio.imiter(video))
if not frames:
    raise SystemExit("no frames in demo video")
Image.fromarray(frames[0]).save("reports/demo/thumbnail.png")
sample = [Image.fromarray(frame) for frame in frames[: min(12, len(frames))]]
sample[0].save(
    "reports/demo/autonomous_perception_lab_short.gif",
    save_all=True,
    append_images=sample[1:],
    duration=120,
    loop=0,
)
PY
echo "Demo assets exported under reports/demo/"
