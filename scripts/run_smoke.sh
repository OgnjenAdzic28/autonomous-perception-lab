#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-}"
if [[ "${MODE}" == "--fixture" ]]; then
  FIXTURE="${2:-tiny}"
else
  FIXTURE="tiny"
fi

if [[ "${FIXTURE}" != "tiny" ]]; then
  echo "Only the tiny fixture smoke path is CI-safe." >&2
  exit 2
fi

uv run apl-run-scene --config configs/tiny_smoke.yaml --scene 0 --run-id smoke_tiny
test -s data/artifacts/runs/smoke_tiny/metrics.json
test -s data/artifacts/runs/smoke_tiny/detections.jsonl
test -s data/artifacts/runs/smoke_tiny/tracks.jsonl
test -s data/artifacts/runs/smoke_tiny/overlay.mp4
test -s data/artifacts/runs/smoke_tiny/bev.mp4
cargo run -q -p replay_viewer -- data/artifacts/runs/smoke_tiny
echo "Smoke test passed."
