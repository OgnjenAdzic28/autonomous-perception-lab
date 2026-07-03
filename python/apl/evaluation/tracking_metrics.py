from __future__ import annotations

from collections import defaultdict
from typing import Any

from apl.schema import Track


def summarize_tracks(tracks: list[Track]) -> dict[str, Any]:
    by_id: dict[int, list[Track]] = defaultdict(list)
    project_ids_by_source: dict[int, set[int]] = defaultdict(set)
    for track in tracks:
        by_id[track.track_id].append(track)
        if track.source_track_id is not None:
            project_ids_by_source[track.source_track_id].add(track.track_id)
    lengths = [len(values) for values in by_id.values()]
    source_fragmentation = {
        source_id: len(project_ids)
        for source_id, project_ids in sorted(project_ids_by_source.items())
    }
    estimated_id_switches: int | None = None
    if source_fragmentation:
        estimated_id_switches = sum(max(0, count - 1) for count in source_fragmentation.values())
    return {
        "track_count": len(by_id),
        "mean_track_length": sum(lengths) / max(1, len(lengths)),
        "max_track_length": max(lengths) if lengths else 0,
        "track_ids": sorted(by_id),
        "source_track_count": len(project_ids_by_source),
        "source_track_fragmentation": source_fragmentation,
        "estimated_id_switches": estimated_id_switches,
    }
