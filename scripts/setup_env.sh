#!/usr/bin/env bash
set -euo pipefail

uv sync --extra dev
cargo fetch
echo "Environment ready. Run scripts/run_smoke.sh --fixture tiny"
