# Evaluation

The v1 benchmark is deterministic and designed to prove the complete artifact
path. It measures:

- detections per frame
- class counts
- mean confidence
- track count
- mean and max track length
- depth summary statistics
- sparse depth valid-pixel ratio
- stage latency means and p95 values
- source-track fragmentation and estimated ID switches when source IDs exist

Run:

```bash
uv run apl-run-benchmark --config configs/nuscenes_mini.yaml
scripts/run_real_kitti.sh
```

Outputs:

```text
reports/metrics/benchmark_summary.json
reports/metrics/threshold_ablation.md
reports/metrics/kitti_tracking_yolo_analysis.md
```

The BEV metric is qualitative in v1 because monocular depth and bottom-center
box projection are approximate. The report explicitly labels this limitation.
