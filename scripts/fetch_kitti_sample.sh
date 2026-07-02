#!/usr/bin/env bash
set -euo pipefail

ROOT="${KITTI_ROOT:-data/raw/kitti}"
TRACKING_ROOT="${KITTI_TRACKING_ROOT:-data/raw/kitti_tracking_sample}"

if [[ "${1:-}" == "--tracking-sample" ]]; then
  uv run python scripts/fetch_kitti_tracking_sample.py \
    --root "${TRACKING_ROOT}" \
    --sequence 0000 \
    --frames 12
  uv run python scripts/verify_data.py --dataset kitti-tracking --root "${TRACKING_ROOT}"
  exit 0
fi

echo "KITTI object benchmark expected at: ${ROOT}"
echo "Required v1 object folders:"
echo "  ${ROOT}/training/image_2"
echo "  ${ROOT}/training/calib"
echo
echo "For the real, small tracking sample used by this repo, run:"
echo "  scripts/fetch_kitti_sample.sh --tracking-sample"
echo
echo "Official benchmark: https://www.cvlibs.net/datasets/kitti/"
echo "AWS mirror: https://registry.opendata.aws/kitti/"
