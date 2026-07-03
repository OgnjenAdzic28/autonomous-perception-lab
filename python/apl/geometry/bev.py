from __future__ import annotations

from PIL import Image, ImageDraw

from apl.schema import Track


def render_bev(
    tracks: list[Track], size: tuple[int, int] = (320, 360), meters_forward: float = 45.0
) -> Image.Image:
    width, height = size
    image = Image.new("RGB", size, (25, 29, 32))
    draw = ImageDraw.Draw(image)
    ego_x = width // 2
    ego_y = height - 34
    draw.rectangle((ego_x - 12, ego_y - 20, ego_x + 12, ego_y + 18), fill=(235, 235, 225))
    for meters in (10, 20, 30, 40):
        y = ego_y - int((meters / meters_forward) * (height - 54))
        draw.arc(
            (ego_x - 4 * meters, y - 4 * meters, ego_x + 4 * meters, y + 4 * meters),
            200,
            340,
            fill=(75, 84, 90),
        )
        draw.text((8, y - 7), f"{meters}m", fill=(145, 154, 160))
    palette = [(239, 92, 80), (67, 156, 234), (243, 197, 83), (83, 198, 153)]
    for track in tracks:
        x = ego_x + int(track.bev_x_m * 5.5)
        y = ego_y - int((track.bev_y_m / meters_forward) * (height - 54))
        color = palette[track.track_id % len(palette)]
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color)
        draw.text((x + 7, y - 8), f"#{track.track_id}", fill=color)
    return image
