#!/usr/bin/env bash
set -euo pipefail

ROOT="${NUSCENES_ROOT:-data/raw/nuscenes}"
echo "nuScenes mini expected at: ${ROOT}"
echo "If it is already downloaded, run:"
echo "  uv run python scripts/verify_data.py --dataset nuscenes-mini --root \"${ROOT}\""
echo
echo "Direct download may require nuScenes account credentials/session cookies."
echo "Official dataset page: https://www.nuscenes.org/nuscenes"
echo "Download the mini split, extract it so v1.0-mini/ and samples/ live under ${ROOT}."
