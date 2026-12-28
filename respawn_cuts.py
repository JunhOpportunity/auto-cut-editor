"""Protect meaningful death-view footage and compare proposed cuts against CapCut."""

import math

from capcut_parser import merge_intervals, path_key
from cut_gaps import subtract_intervals
from dataset_builder import resolve_source
from highlight_candidates import intersection, interval_seconds, percentage

REACTION_PADDING = 2.0


def subtitles_on_source(project, source):
    """Project edited subtitle time spans through ordinary 1x forward source clips."""
    intervals = []
    for clip in project["clips"]:
        origin, edited = clip["source_range"], clip["timeline_range"]
        if not origin or not edited or not clip["source_path"]:
            continue
        if path_key(clip["source_path"]) != path_key(source["path"]):
            continue
        if clip["speed"] != 1 or clip["reverse"]:
            continue
        if abs((origin["end"] - origin["start"]) - (edited["end"] - edited["start"])) > 0.1:
            continue
        for subtitle in project["subtitles"]:
            timeline = subtitle["timeline_range"]
            if not timeline or not subtitle["text"].strip():
                continue
            left = max(timeline["start"], edited["start"])
            right = min(timeline["end"], edited["end"])
            if right > left:
                offset = origin["start"] - edited["start"]
                intervals.append([left + offset, min(origin["end"], right + offset)])
    return merge_intervals(intervals)


def match_protection(respawn, overtime, reactions, subtitles, audio_reactions=()):
    start, end = respawn["start_seconds"], respawn["end_seconds"]
    waiting = [[start, end]]
    protection = {}
    if interval_seconds(intersection(waiting, overtime)) >= 1:
        protection["overtime"] = waiting
    for kind, cues in (
        ("reaction_marker", reactions), ("audio_reaction", audio_reactions), ("capcut_caption", subtitles),
    ):
        # A cue should touch this death interval before its padding is applied.
        cues_in_wait = intersection(waiting, cues)
        if cues_in_wait:
            protection[kind] = merge_intervals(
                (round(max(start, left - REACTION_PADDING), 6),
                 round(min(end, right + REACTION_PADDING), 6))
                for left, right in cues_in_wait
            )
    union = merge_intervals(pair for parts in protection.values() for pair in parts)
    overtime_only = protection.get("overtime", [])
    independent = merge_intervals(
        overtime_only + protection.get("reaction_marker", []) + protection.get("audio_reaction", [])
    )
    return {
        **respawn,
        "protection": protection,
        "exclude_after_overtime": subtract_intervals(waiting, overtime_only),
        "exclude_without_capcut_captions": subtract_intervals(waiting, independent),
        "exclude_candidates": subtract_intervals(waiting, union),
    }


def comparison(candidates, selected, scope):
    seconds = interval_seconds(candidates)
    cut = subtract_intervals(scope, selected)
    agreement = interval_seconds(intersection(candidates, cut))
    return {
        "candidate_seconds": seconds, "also_cut_in_capcut_seconds": agreement,
        "retained_in_capcut_seconds": interval_seconds(intersection(candidates, selected)),
        "percent_of_candidate_seconds_cut_in_capcut": percentage(agreement, seconds),
        "percent_of_capcut_cut_seconds_covered": percentage(agreement, interval_seconds(cut)),
    }


def marker_intervals(markers, duration):
    intervals = []
    for marker in markers:
        start, end = marker["start_seconds"], marker["end_seconds"]
        if not all(math.isfinite(x) for x in (start, end)) or not 0 <= start < end <= duration:
            raise ValueError("리액션 타임스탬프의 범위가 올바르지 않습니다.")
        intervals.append([start, end])
    return merge_intervals(intervals)


def build_respawn_report(analysis, matches, hud, capcut=None, reaction_markers=(),
                         *, audio_markers=(), use_capcut_captions=True):
    duration = analysis["duration_seconds"]
    selected = []
    captions = []
    if capcut:
        source = resolve_source(capcut, analysis["video"])
        if source["duration_seconds"] is not None and abs(source["duration_seconds"] - duration) > 1:
            raise ValueError("캡컷 원본과 영상의 길이가 다릅니다.")
        selected = merge_intervals(source["selected_intervals"])
        if use_capcut_captions:
            captions = subtitles_on_source(capcut, source)

    reactions = marker_intervals(reaction_markers, duration)
    audio_reactions = marker_intervals(audio_markers, duration)

    output = []
    for match in matches:
        states = hud[str(match["match_id"])]
        overtime = [[event["start_seconds"], event["end_seconds"]] for event in states["overtime"]]
        rows = []
        for i, event in enumerate(states["respawn"], 1):
            row = match_protection(event, overtime, reactions, captions, audio_reactions)
            row["id"] = f"{match['match_id']}-{i:02}"
            if capcut:
                row["retained_in_capcut_seconds"] = interval_seconds(intersection(
                    [[event["start_seconds"], event["end_seconds"]]], selected,
                ))
            rows.append(row)
        output.append({
            "match_id": match["match_id"], "result": match["result"],
            "start_time": match["start_time"], "end_time": match["end_time"],
            "overtime": states["overtime"], "respawn_intervals": rows,
        })

    rows = [event for match in output for event in match["respawn_intervals"]]
    all_detected = merge_intervals((r["start_seconds"], r["end_seconds"]) for r in rows)
    after_overtime = merge_intervals(span for r in rows for span in r["exclude_after_overtime"])
    without_captions = merge_intervals(span for r in rows for span in r["exclude_without_capcut_captions"])
    after_protection = merge_intervals(span for r in rows for span in r["exclude_candidates"])
    result = {
        "video": analysis["video"], "duration_seconds": duration, "matches": output,
        "detected_intervals": len(rows), "detected_seconds": interval_seconds(all_detected),
        "protected_seconds": interval_seconds(subtract_intervals(all_detected, after_protection)),
        "excluded_seconds": interval_seconds(after_protection),
        "exclusion_candidates": after_protection,
        "reaction_evidence": {
            "provided_reaction_markers": len(reaction_markers),
            "audio_reaction_intervals": len(audio_reactions), "capcut_caption_intervals": len(captions),
            "used_capcut_captions": bool(capcut and use_capcut_captions),
            "padding_seconds": REACTION_PADDING,
        },
    }
    if capcut:
        scope = merge_intervals((m["start_time"], m["end_time"]) for m in matches)
        kept_in_scope = intersection(scope, selected)
        result["capcut_comparison"] = {
            "draft": capcut["draft"],
            "original_hud_only": comparison(all_detected, kept_in_scope, scope),
            "with_overtime_protection": comparison(after_overtime, kept_in_scope, scope),
            "without_using_capcut_captions": comparison(without_captions, kept_in_scope, scope),
            "with_all_protection": comparison(after_protection, kept_in_scope, scope),
        }
        for match in output:
            span = [[match["start_time"], match["end_time"]]]
            raw = [[row["start_seconds"], row["end_seconds"]] for row in match["respawn_intervals"]]
            final = [cut for row in match["respawn_intervals"] for cut in row["exclude_candidates"]]
            match["capcut_comparison"] = {
                "original_hud_only": comparison(raw, intersection(kept_in_scope, span), span),
                "with_all_protection": comparison(final, intersection(kept_in_scope, span), span),
            }
    return result
