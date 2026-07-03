from pathlib import Path

import pytest
from apl.datasets.adapters import (
    DatasetError,
    KittiTrackingAdapter,
    NuScenesAdapter,
    TinySceneAdapter,
    create_dataset_adapter,
)


def test_tiny_dataset_lists_and_yields_frames() -> None:
    adapter = TinySceneAdapter(Path("tests/fixtures/tiny_scene"))
    frames = list(adapter.iter_scene(scene=0, max_frames=2))
    assert adapter.list_scenes() == ["tiny:synthetic-city-loop"]
    assert len(frames) == 2
    assert frames[0].image.size == (640, 360)


def test_missing_nuscenes_error_is_helpful(tmp_path: Path) -> None:
    adapter = NuScenesAdapter(tmp_path)
    with pytest.raises(DatasetError, match="nuScenes mini is not available"):
        adapter.verify()


def test_nuscenes_config_falls_back_to_tiny_when_requested(tmp_path: Path) -> None:
    adapter = create_dataset_adapter(
        {"name": "nuscenes-mini", "root": str(tmp_path), "fallback_to_tiny": True}
    )
    assert adapter.name == "tiny"
    assert adapter.list_scenes()[0].startswith("nuscenes-mini:")


def test_kitti_tracking_adapter_reads_real_sample_when_present() -> None:
    root = Path("data/raw/kitti_tracking_sample")
    if not root.exists():
        return
    adapter = KittiTrackingAdapter(root)
    scenes = adapter.list_scenes()
    assert "0000" in scenes
    frame = next(iter(adapter.iter_scene(scene=scenes.index("0000"), max_frames=1)))
    assert frame.image.size == (1242, 375)
    assert frame.calibration.fx > 700
    assert frame.metadata["labels"]
