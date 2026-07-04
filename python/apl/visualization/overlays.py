from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from apl.schema import Track


def render_overlay(image: Image.Image, tracks: list[Track], depth: np.ndarray) -> Image.Image:
    overlay = image.convert("RGB").copy()
    overlay = _apply_depth_overlay(overlay, depth)
    draw = ImageDraw.Draw(overlay)
    palette = [(239, 92, 80), (67, 156, 234), (243, 197, 83), (83, 198, 153)]
    for track in tracks:
        color = palette[track.track_id % len(palette)]
        x1, y1, x2, y2 = track.bbox
        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
        label = f"#{track.track_id} {track.class_name} {track.confidence:.2f}"
        if track.distance_m is not None:
            label += f" {track.distance_m:.1f}m"
        text_box = draw.textbbox((x1, y1), label)
        draw.rectangle(
            (text_box[0] - 2, text_box[1] - 2, text_box[2] + 4, text_box[3] + 2), fill=color
        )
        draw.text((x1 + 2, max(0, y1 - 14)), label, fill=(15, 18, 20))
    return overlay


def _apply_depth_overlay(image: Image.Image, depth: np.ndarray) -> Image.Image:
    valid = np.isfinite(depth) & (depth > 0)
    valid_count = int(np.count_nonzero(valid))
    if valid_count == 0:
        return image
    valid_values = depth[valid]
    min_depth = float(np.min(valid_values))
    max_depth = float(np.max(valid_values))
    denom = max(0.001, max_depth - min_depth)
    if valid_count / depth.size > 0.25:
        depth_norm = (depth - min_depth) / denom
        depth_image = np.asarray(np.clip(255 * (1.0 - depth_norm), 0, 255), dtype=np.uint8)
        tint = Image.fromarray(depth_image, mode="L").convert("RGB")
        tint = Image.merge(
            "RGB",
            (tint.getchannel("R"), Image.new("L", tint.size, 70), Image.new("L", tint.size, 110)),
        )
        return Image.blend(image, tint, 0.22)
    draw = ImageDraw.Draw(image)
    ys, xs = np.where(valid)
    stride = max(1, len(xs) // 4500)
    for x, y in zip(xs[::stride], ys[::stride], strict=False):
        norm = (float(depth[y, x]) - min_depth) / denom
        color = (int(255 * (1.0 - norm)), int(210 * norm), int(255 * norm))
        draw.ellipse((int(x) - 1, int(y) - 1, int(x) + 1, int(y) + 1), fill=color)
    return image
