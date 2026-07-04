from __future__ import annotations

from pathlib import Path

import imageio.v3 as iio
import numpy as np
from PIL import Image


def write_video(path: Path, frames: list[Image.Image], fps: int = 6) -> None:
    if not frames:
        raise ValueError("Cannot write a video with zero frames.")
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = [np.asarray(_pad_for_h264(frame).convert("RGB")) for frame in frames]
    iio.imwrite(path, arrays, fps=fps, codec="libx264", macro_block_size=16)


def _pad_for_h264(frame: Image.Image) -> Image.Image:
    width, height = frame.size
    padded_width = ((width + 15) // 16) * 16
    padded_height = ((height + 15) // 16) * 16
    if (width, height) == (padded_width, padded_height):
        return frame
    padded = Image.new("RGB", (padded_width, padded_height), (18, 20, 22))
    padded.paste(frame.convert("RGB"), (0, 0))
    return padded
