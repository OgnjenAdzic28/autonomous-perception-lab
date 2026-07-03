from pathlib import Path

from apl.io import read_jsonl
from apl.pipeline import run_scene


def test_pipeline_smoke_outputs_artifacts() -> None:
    run_dir = run_scene(Path("configs/tiny_smoke.yaml"), scene=0, run_id="pytest_smoke")
    assert (run_dir / "metrics.json").exists()
    assert (run_dir / "detections.jsonl").exists()
    assert (run_dir / "tracks.jsonl").exists()
    assert (run_dir / "depth_summary.jsonl").exists()
    assert (run_dir / "overlay.mp4").stat().st_size > 0
    assert (run_dir / "bev.mp4").stat().st_size > 0
    assert (run_dir / "replay.rrd").exists()
    detections = read_jsonl(run_dir / "detections.jsonl")
    tracks = read_jsonl(run_dir / "tracks.jsonl")
    assert {"frame_index", "class", "confidence", "bbox", "model", "distance_m"} <= set(
        detections[0]
    )
    assert tracks[0]["track_id"] == tracks[4]["track_id"]


def test_pipeline_runs_real_kitti_sample_when_present() -> None:
    config = Path("configs/kitti_tracking_real.yaml")
    root = Path("data/raw/kitti_tracking_sample/training/image_02/0000")
    if not root.exists():
        return
    run_dir = run_scene(config, scene=0, run_id="pytest_kitti_real")
    detections = read_jsonl(run_dir / "detections.jsonl")
    depths = read_jsonl(run_dir / "depth_summary.jsonl")
    assert detections
    assert detections[0]["model"] == "kitti-tracking-ground-truth-labels"
    assert detections[0]["distance_m"] is not None
    assert detections[0]["source_track_id"] is not None
    assert depths[0]["model"] == "kitti-velodyne-sparse-depth"
    assert depths[0]["valid_pixel_count"] > 1000
    assert (run_dir / "overlay.mp4").stat().st_size > 0
