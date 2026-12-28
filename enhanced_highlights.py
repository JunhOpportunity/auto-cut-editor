"""Join objective, team-wipe and result screens to elimination cut candidates."""

from copy import deepcopy

from dataset_builder import resolve_source
from highlight_candidates import compare_edits, cut_intervals, intersection, interval_seconds
from capcut_parser import merge_intervals


# Lead-in and minimum aftermath in seconds around each HUD event.
EVENT_PADDING = {
    "next_objective": (4, 5),
    "objective_engaged": (5, 5),
    "team_wipe": (6, 6),
    "match_result": (10, 3),
}


def result_event(match):
    if match["result"] not in {"win", "loss"}:
        return None
    for kind in ("BANNER", "ANNOUNCER_SUBTITLE"):
        evidence = match.get("evidence", {}).get(kind)
        if evidence and evidence["result"] == match["result"]:
            time = evidence["time"]
            return {
                "kind": "match_result", "time": time, "last_seen": time,
                "result": match["result"], "source": kind.lower(),
            }
    return None


def fuse_candidates(match, events, result_limit):
    pieces = []
    for base in match["candidates"]:
        pieces.append({
            "start_seconds": base["start_seconds"], "end_seconds": base["end_seconds"],
            "base_candidate_ids": [base["candidate_id"]], "notices": deepcopy(base["notices"]),
            "screen_events": [],
        })
    for event in events:
        lead, tail = EVENT_PADDING[event["kind"]]
        limit = result_limit if event["kind"] == "match_result" else match["end_time"]
        start = max(match["start_time"], event["time"] - lead)
        end = min(limit, event["last_seen"] + tail)
        if end > start:
            pieces.append({
                "start_seconds": round(start, 6), "end_seconds": round(end, 6),
                "base_candidate_ids": [], "notices": [], "screen_events": [event],
            })

    merged = []
    for piece in sorted(pieces, key=lambda item: (item["start_seconds"], item["end_seconds"])):
        if merged and piece["start_seconds"] <= merged[-1]["end_seconds"]:
            current = merged[-1]
            current["end_seconds"] = max(current["end_seconds"], piece["end_seconds"])
            for key in ("base_candidate_ids", "notices", "screen_events"):
                current[key].extend(piece[key])
        else:
            merged.append(piece)
    for piece in merged:
        piece["notice_count"] = len(piece["notices"])
        if piece["notices"]:
            piece["first_notice_time"] = min(n["time"] for n in piece["notices"])
            piece["last_notice_end"] = max(n["visible_until"] for n in piece["notices"])
    return merged


def validate_matches(baseline, analysis):
    if baseline["video"] != analysis["video"] or abs(
        baseline["duration_seconds"] - analysis["duration_seconds"]
    ) > 0.1:
        raise ValueError("하이라이트와 경기 분석의 원본 영상이 다릅니다.")
    reference = {match["match_id"]: match for match in analysis["matches"]}
    for match in baseline["matches"]:
        original = reference[match["match_id"]]
        if any(match[key] != original[key] for key in ("start_time", "end_time", "result")):
            raise ValueError("하이라이트와 경기 분석의 구간이 다릅니다. 동일 분석 결과를 사용하세요.")
    return reference


def enhance_highlights(baseline, analysis, hud_events, capcut):
    reference = validate_matches(baseline, analysis)
    enhanced = deepcopy(baseline)
    candidate_id = 0
    ordered_matches = sorted(reference.values(), key=lambda match: match["end_time"])
    for match in enhanced["matches"]:
        match_id = match["match_id"]
        events = list(hud_events.get(str(match_id), []))
        frame_result = result_event(reference[match_id])
        if frame_result:
            events.append(frame_result)
        events.sort(key=lambda event: (event["time"], event["kind"]))
        next_start = min(
            (other["start_time"] for other in ordered_matches
             if other["start_time"] is not None and other["start_time"] >= match["end_time"]
             and other["match_id"] != match_id),
            default=enhanced["duration_seconds"],
        )
        match["candidates"] = fuse_candidates(match, events, min(
            enhanced["duration_seconds"], next_start,
        ))
        match["screen_events"] = events
        for candidate in match["candidates"]:
            candidate_id += 1
            candidate["candidate_id"] = candidate_id
            candidate["match_id"] = match_id

    enhanced["candidate_count"] = candidate_id
    base = deepcopy(baseline)
    compare_edits(base, capcut)
    compare_edits(enhanced, capcut)
    base_stats = base["capcut_overlap"]
    new_stats = enhanced["capcut_overlap"]
    source = resolve_source(capcut, enhanced["video"])
    edited = merge_intervals(source["selected_intervals"])
    full_source_overlap = {}
    for key, report in (("baseline", base), ("enhanced", enhanced)):
        windows = cut_intervals(c for m in report["matches"] for c in m["candidates"])
        full_source_overlap[key] = interval_seconds(intersection(edited, windows))
    enhanced["comparison"] = {
        "baseline_candidate_count": base["candidate_count"],
        "enhanced_candidate_count": candidate_id,
        "baseline": base_stats,
        "enhanced": new_stats,
        "added_candidate_seconds": round(new_stats["candidate_seconds"] - base_stats["candidate_seconds"], 6),
        "recovered_edit_seconds_in_matches": round(new_stats["overlap_seconds"] - base_stats["overlap_seconds"], 6),
        "full_source_overlap_seconds": full_source_overlap,
        "baseline_by_match": {
            str(match["match_id"]): match["capcut_overlap"] for match in base["matches"]
        },
        "padding_seconds": {k: {"lead": v[0], "tail": v[1]} for k, v in EVENT_PADDING.items()},
    }
    return enhanced
