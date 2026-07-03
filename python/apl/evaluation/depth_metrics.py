from __future__ import annotations

from typing import Any

from apl.schema import DepthSummary


def summarize_depth(summaries: list[DepthSummary]) -> dict[str, Any]:
    means = [summary.mean_m for summary in summaries]
    valid_counts = [summary.valid_pixel_count for summary in summaries]
    valid_ratios = [summary.valid_pixel_ratio for summary in summaries]
    return {
        "depth_frame_count": len(summaries),
        "mean_depth_m": sum(means) / max(1, len(means)),
        "min_depth_m": min((summary.min_m for summary in summaries), default=0.0),
        "max_depth_m": max((summary.max_m for summary in summaries), default=0.0),
        "mean_valid_pixel_count": sum(valid_counts) / max(1, len(valid_counts)),
        "mean_valid_pixel_ratio": sum(valid_ratios) / max(1, len(valid_ratios)),
    }
