"""Report CapCut source intervals that automatic candidates leave uncovered."""

from capcut_parser import merge_intervals
from dataset_builder import resolve_source
from highlight_candidates import cut_intervals, intersection, interval_seconds


def subtract_intervals(intervals, exclusions):
    """Subtract sorted, merged exclusions from sorted, merged intervals."""
    gaps = []
    i = 0
    for left, right in intervals:
        cursor = left
        while i < len(exclusions) and exclusions[i][0] < right:
            start, end = exclusions[i]
            if end > cursor:
                if start > cursor:
                    gaps.append([cursor, start])
                cursor = end
            if end >= right:
                break
            i += 1
        if cursor < right:
            gaps.append([cursor, right])
    return gaps


def find_cut_gaps(highlights, capcut, match_ids=None):
    source = resolve_source(capcut, highlights["video"])
    if source["duration_seconds"] is not None and abs(
        source["duration_seconds"] - highlights["duration_seconds"]
    ) > 1:
        raise ValueError("캡컷 원본과 분석 영상의 길이가 다릅니다.")

    matches = highlights["matches"]
    found_ids = {match["match_id"] for match in matches}
    if match_ids and set(match_ids) - found_ids:
        raise ValueError(f"분석 결과에 없는 경기 번호입니다. {sorted(set(match_ids) - found_ids)}")
    kept = merge_intervals(source["selected_intervals"])
    rows = []
    for match in matches:
        match_id = match["match_id"]
        if match_ids and match_id not in match_ids:
            continue
        edited = intersection(kept, [[match["start_time"], match["end_time"]]])
        candidates = match["candidates"]
        cuts = cut_intervals(candidates)
        gaps = []
        for index, (left, right) in enumerate(subtract_intervals(edited, cuts), 1):
            gaps.append({
                "gap_id": f"{match_id}-{index:02}",
                "start_seconds": left,
                "end_seconds": right,
                "duration_seconds": round(right - left, 6),
                "adjacent_candidate_ids": [
                    candidate["candidate_id"] for candidate in candidates
                    if abs(candidate["end_seconds"] - left) < 1e-6
                    or abs(candidate["start_seconds"] - right) < 1e-6
                ],
            })
        rows.append({
            "match_id": match_id, "result": match["result"],
            "edited_seconds": interval_seconds(edited),
            "covered_seconds": interval_seconds(intersection(edited, cuts)),
            "missed_seconds": round(sum(gap["duration_seconds"] for gap in gaps), 6),
            "gaps": gaps,
        })
    return {
        "video": highlights["video"], "draft": capcut["draft"],
        "match_ids": [row["match_id"] for row in rows],
        "gap_count": sum(len(row["gaps"]) for row in rows),
        "missed_seconds": round(sum(row["missed_seconds"] for row in rows), 6),
        "matches": rows,
    }
