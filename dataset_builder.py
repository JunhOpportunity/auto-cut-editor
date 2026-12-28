"""Join source-relative CapCut selections to match observations."""

import math
from pathlib import PurePosixPath

from capcut_parser import merge_intervals, path_key


def resolve_source(project, source_path, explicit_path=None):
    lookup = {path_key(source["path"]): source for source in project["sources"]}
    if explicit_path:
        key = path_key(explicit_path)
        if key not in lookup:
            raise ValueError("--source-path 값이 캡컷 타임라인의 원본 경로와 일치하지 않습니다.")
        return lookup[key]

    key = path_key(source_path)
    if key in lookup:
        return lookup[key]
    basename = PurePosixPath(key).name
    matches = [source for path, source in lookup.items() if PurePosixPath(path).name == basename]
    if len(matches) != 1:
        raise ValueError("프로젝트에서 원본을 하나로 특정할 수 없습니다. --source-path로 캡컷 원본 경로를 지정하세요.")
    return matches[0]


def build_dataset(analysis, project, source_path=None, window=10.0):
    source = resolve_source(project, analysis["video"], source_path)
    start = analysis["analysis_start"]
    end = analysis["analysis_end"]
    duration = analysis["duration_seconds"]
    stored_duration = source["duration_seconds"]
    if stored_duration and abs(stored_duration - duration) > 1.0:
        raise ValueError("캡컷 원본 길이와 분석 영상 길이가 1초 이상 다릅니다. 동일한 원본을 확인하세요.")
    if not 0 <= start < end <= duration + 0.001:
        raise ValueError("분석 범위가 영상 길이를 벗어났습니다.")
    if not math.isfinite(window) or window < 0.1:
        raise ValueError("--window는 0.1초 이상의 유한한 값이어야 합니다.")

    selections = merge_intervals(
        (max(start, left), min(end, right)) for left, right in source["selected_intervals"]
    )
    matches = []
    for match in analysis["matches"]:
        if match["start_time"] is None:
            continue
        left = max(start, match["start_time"])
        right = min(end, match["end_time"])
        if left < right:
            matches.append((left, right, match))
    matches.sort(key=lambda interval: interval[0])
    if any(previous[1] > current[0] for previous, current in zip(matches, matches[1:])):
        raise ValueError("경기 분석 JSON에 겹치는 경기 구간이 있습니다.")

    boundaries = {start, end}
    for left, right in selections:
        boundaries.update((left, right))
    for left, right, _ in matches:
        boundaries.update((left, right))

    rows = []
    selection_index = match_index = 0
    points = sorted(boundaries)
    for left, right in zip(points, points[1:]):
        while selection_index < len(selections) and selections[selection_index][1] <= left:
            selection_index += 1
        selected = selection_index < len(selections) and selections[selection_index][0] <= left

        while match_index < len(matches) and matches[match_index][1] <= left:
            match_index += 1
        match = matches[match_index][2] if match_index < len(matches) and matches[match_index][0] <= left else {}

        while left < right:
            stop = min(right, left + window)
            start_seconds, end_seconds = round(left, 6), round(stop, 6)
            if end_seconds > start_seconds:
                rows.append({
                    "start_seconds": start_seconds,
                    "end_seconds": end_seconds,
                    "duration_seconds": round(end_seconds - start_seconds, 6),
                    "selected": selected,
                    "match_id": match.get("match_id"),
                    "match_result": match.get("result"),
                })
            left = stop

    original_key = path_key(source["path"])
    clips = [clip for clip in project["clips"]
             if clip["source_path"] and path_key(clip["source_path"]) == original_key]
    return {
        "video": analysis["video"], "draft": project["draft"], "source_path": source["path"],
        "analysis_start": start, "analysis_end": end, "window_seconds": window,
        "matches": analysis["matches"], "clips": clips, "rows": rows,
    }
