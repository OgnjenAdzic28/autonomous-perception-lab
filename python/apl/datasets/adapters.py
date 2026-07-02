from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from PIL import Image, ImageDraw

from apl.schema import Calibration, Frame


class DatasetError(RuntimeError):
    """Raised when a dataset cannot be loaded or verified."""


class BaseDatasetAdapter:
    name = "base"

    def list_scenes(self) -> list[str]:
        raise NotImplementedError

    def iter_scene(self, scene: int, max_frames: int) -> Iterable[Frame]:
        raise NotImplementedError

    def verify(self) -> list[str]:
        raise NotImplementedError


class TinySceneAdapter(BaseDatasetAdapter):
    name = "tiny"

    def __init__(self, root: Path, source_label: str = "tiny") -> None:
        self.root = root
        self.source_label = source_label
        self.calibration = Calibration(fx=380.0, fy=380.0, cx=320.0, cy=180.0)

    def list_scenes(self) -> list[str]:
        return [f"{self.source_label}:synthetic-city-loop"]

    def verify(self) -> list[str]:
        return ["synthetic fixture generated in memory"]

    def iter_scene(self, scene: int, max_frames: int) -> Iterable[Frame]:
        if scene != 0:
            raise DatasetError("Tiny fixture contains one scene; use --scene 0.")
        total = max(1, max_frames)
        for index in range(total):
            yield Frame(
                frame_index=index,
                timestamp_s=index / 6.0,
                image=self._render_frame(index),
                calibration=self.calibration,
                metadata={"dataset": self.source_label, "scene": "synthetic-city-loop"},
            )

    def _render_frame(self, index: int) -> Image.Image:
        width, height = 640, 360
        image = Image.new("RGB", (width, height), (24, 29, 34))
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 210, width, height), fill=(43, 48, 50))
        draw.rectangle((0, 0, width, 210), fill=(58, 76, 88))
        for lane_x in (250, 320, 390):
            draw.line(
                (lane_x, 220, lane_x + (index % 3) - 1, height), fill=(190, 190, 170), width=2
            )
        draw.rectangle((65 + index * 9, 183, 175 + index * 9, 256), fill=(199, 72, 58))
        draw.rectangle((74 + index * 9, 191, 166 + index * 9, 235), outline=(35, 35, 35), width=2)
        draw.rectangle((420 - index * 5, 160, 505 - index * 5, 222), fill=(52, 132, 211))
        draw.rectangle((278 + index * 3, 170, 294 + index * 3, 224), fill=(230, 215, 132))
        draw.ellipse((282 + index * 3, 154, 292 + index * 3, 164), fill=(230, 215, 132))
        draw.polygon(
            [
                (500 - index * 2, 205),
                (520 - index * 2, 178),
                (550 - index * 2, 205),
                (542 - index * 2, 235),
                (508 - index * 2, 235),
            ],
            fill=(75, 190, 148),
        )
        return image


class NuScenesAdapter(BaseDatasetAdapter):
    name = "nuscenes-mini"

    def __init__(self, root: Path) -> None:
        self.root = root

    def verify(self) -> list[str]:
        required = [
            self.root / "v1.0-mini" / "scene.json",
            self.root / "v1.0-mini" / "sample.json",
            self.root / "samples" / "CAM_FRONT",
        ]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise DatasetError(
                "nuScenes mini is not available. Missing: "
                + ", ".join(missing)
                + ". Download from https://www.nuscenes.org/nuscenes or set NUSCENES_ROOT."
            )
        return [str(path) for path in required]

    def list_scenes(self) -> list[str]:
        self.verify()
        scene_path = self.root / "v1.0-mini" / "scene.json"
        scenes = json.loads(scene_path.read_text(encoding="utf-8"))
        return [str(scene.get("name", f"scene-{index}")) for index, scene in enumerate(scenes)]

    def iter_scene(self, scene: int, max_frames: int) -> Iterable[Frame]:
        raise DatasetError(
            "Real nuScenes frame loading requires the optional nuScenes devkit path. "
            "Use fallback_to_tiny for CI smoke runs or install the devkit for real scenes."
        )


class KittiAdapter(BaseDatasetAdapter):
    name = "kitti-smoke"

    def __init__(self, root: Path) -> None:
        self.root = root

    def verify(self) -> list[str]:
        required = [self.root / "training" / "image_2", self.root / "training" / "calib"]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise DatasetError(
                "KITTI smoke data is not available. Missing: "
                + ", ".join(missing)
                + ". See docs/DATA.md for object/tracking subset instructions."
            )
        return [str(path) for path in required]

    def list_scenes(self) -> list[str]:
        self.verify()
        images = sorted((self.root / "training" / "image_2").glob("*.png"))
        return [path.stem for path in images[:50]]

    def iter_scene(self, scene: int, max_frames: int) -> Iterable[Frame]:
        raise DatasetError(
            "KITTI adapter verification and scene listing are implemented; "
            "real image replay is v1.1."
        )


class KittiTrackingAdapter(BaseDatasetAdapter):
    name = "kitti-tracking"

    def __init__(self, root: Path) -> None:
        self.root = root

    @property
    def image_root(self) -> Path:
        return self.root / "training" / "image_02"

    @property
    def calib_root(self) -> Path:
        return self.root / "training" / "calib"

    @property
    def label_root(self) -> Path:
        return self.root / "training" / "label_02"

    @property
    def velodyne_root(self) -> Path:
        return self.root / "training" / "velodyne"

    def verify(self) -> list[str]:
        required = [self.image_root, self.calib_root, self.label_root]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise DatasetError(
                "KITTI tracking data is not available. Missing: "
                + ", ".join(missing)
                + ". Run scripts/fetch_kitti_sample.sh --tracking-sample."
            )
        sequences = self._sequence_ids()
        if not sequences:
            raise DatasetError(f"No KITTI tracking image sequences found under {self.image_root}.")
        return [str(path) for path in required]

    def list_scenes(self) -> list[str]:
        self.verify()
        return self._sequence_ids()

    def iter_scene(self, scene: int, max_frames: int) -> Iterable[Frame]:
        scenes = self.list_scenes()
        if scene < 0 or scene >= len(scenes):
            raise DatasetError(f"KITTI tracking scene index {scene} is out of range.")
        sequence = scenes[scene]
        calibration, matrices = _read_kitti_tracking_calibration(
            self.calib_root / f"{sequence}.txt"
        )
        labels_by_frame = _read_kitti_tracking_labels(self.label_root / f"{sequence}.txt")
        image_paths = sorted((self.image_root / sequence).glob("*.png"))[:max_frames]
        if not image_paths:
            raise DatasetError(f"No PNG frames found for KITTI tracking sequence {sequence}.")
        for path in image_paths:
            frame_index = int(path.stem)
            velodyne_path = self.velodyne_root / sequence / f"{path.stem}.bin"
            yield Frame(
                frame_index=frame_index,
                timestamp_s=frame_index / 10.0,
                image=Image.open(path).convert("RGB"),
                calibration=calibration,
                metadata={
                    "dataset": self.name,
                    "sequence": sequence,
                    "image_path": str(path),
                    "velodyne_path": str(velodyne_path) if velodyne_path.exists() else None,
                    "calibration_matrices": matrices,
                    "labels": labels_by_frame.get(frame_index, []),
                },
            )

    def _sequence_ids(self) -> list[str]:
        if not self.image_root.exists():
            return []
        return sorted(path.name for path in self.image_root.iterdir() if path.is_dir())


def create_dataset_adapter(config: Mapping[str, Any]) -> BaseDatasetAdapter:
    name = str(config.get("name", "tiny"))
    root = Path(str(config.get("root", "tests/fixtures/tiny_scene")))
    fallback = bool(config.get("fallback_to_tiny", False))
    if name == "tiny":
        return TinySceneAdapter(root)
    if name == "nuscenes-mini":
        adapter: BaseDatasetAdapter = NuScenesAdapter(root)
    elif name == "kitti-smoke":
        adapter = KittiAdapter(root)
    elif name == "kitti-tracking":
        adapter = KittiTrackingAdapter(root)
    else:
        raise DatasetError(
            f"Unsupported dataset '{name}'. "
            "Expected tiny, nuscenes-mini, kitti-smoke, or kitti-tracking."
        )
    if fallback:
        try:
            adapter.verify()
        except DatasetError:
            return TinySceneAdapter(root=Path("tests/fixtures/tiny_scene"), source_label=name)
    return adapter


def _read_kitti_tracking_calibration(path: Path) -> tuple[Calibration, dict[str, list[float]]]:
    if not path.exists():
        raise DatasetError(f"Missing KITTI tracking calibration file: {path}")
    matrices: dict[str, list[float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        if ":" in line:
            key, values = line.split(":", 1)
        else:
            key, values = line.split(maxsplit=1)
        matrices[key] = [float(value) for value in values.split()]
    p2 = matrices.get("P2")
    if p2 is None or len(p2) != 12:
        raise DatasetError(f"KITTI calibration file {path} does not contain a valid P2 matrix.")
    return Calibration(fx=p2[0], fy=p2[5], cx=p2[2], cy=p2[6]), matrices


def _read_kitti_tracking_labels(path: Path) -> dict[int, list[dict[str, Any]]]:
    if not path.exists():
        raise DatasetError(f"Missing KITTI tracking label file: {path}")
    by_frame: dict[int, list[dict[str, Any]]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 17:
            raise DatasetError(f"Unexpected KITTI tracking label format in {path}: {line}")
        frame = int(parts[0])
        track_id = int(parts[1])
        class_name = _normalize_kitti_class(parts[2])
        if class_name is None:
            continue
        bbox = tuple(float(value) for value in parts[6:10])
        location_x = float(parts[13])
        location_z = float(parts[15])
        by_frame.setdefault(frame, []).append(
            {
                "track_id": track_id,
                "class_name": class_name,
                "bbox": bbox,
                "distance_m": location_z,
                "location_x_m": location_x,
                "truncated": float(parts[3]),
                "occluded": int(parts[4]),
            }
        )
    return by_frame


def _normalize_kitti_class(class_name: str) -> str | None:
    mapping = {
        "Car": "car",
        "Van": "van",
        "Truck": "truck",
        "Pedestrian": "pedestrian",
        "Person_sitting": "pedestrian",
        "Cyclist": "cyclist",
        "Tram": "tram",
        "Misc": "misc",
    }
    return mapping.get(class_name)
