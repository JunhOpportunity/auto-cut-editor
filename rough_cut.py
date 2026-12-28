"""Build and validate a conservative first-pass edit plan on the source timeline."""

from pathlib import Path

from capcut_parser import merge_intervals
from cut_gaps import subtract_intervals
from dataset_builder import resolve_source
from highlight_candidates import intersection, interval_seconds, percentage

REVIEW_PADDING = 1.0


def source_scope(report):
    return merge_intervals((m["start_time"], m["end_time"]) for m in report["matches"])


def scope_identity(video, scope):
    stat = video.stat()
    return {"version": 1, "video": str(video.resolve()), "size": stat.st_size,
            "modified_ns": stat.st_mtime_ns, "scope": scope}


def spans_of(rows):
    return merge_intervals((row["start_seconds"], row["end_seconds"]) for row in rows)


def plan_rough_cut(respawns, sweep, features=None, visual=None):
    scope = source_scope(respawns)
    if not scope:
        raise ValueError("정리할 원본 구간이 없습니다.")
    duration = respawns["duration_seconds"]
    if scope[0][0] < 0 or scope[-1][1] > duration:
        raise ValueError("정리 구간이 원본 영상 밖에 있습니다.")
    if features is not None and (
        Path(features["video"]).resolve() != Path(respawns["video"]).resolve()
        or abs(features["duration_seconds"] - duration) > 0.1
    ):
        raise ValueError("리액션과 부활 대기 데이터의 원본이나 길이가 다릅니다.")

    waits = [row for match in respawns["matches"] for row in match["respawn_intervals"]]
    overtime = spans_of(row for match in respawns["matches"] for row in match["overtime"])
    death = intersection(scope, spans_of(waits))
    silence = intersection(scope, merge_intervals(sweep["silence_cut_intervals"]))
    overtime_waits = [
        [wait["start_seconds"], wait["end_seconds"]] for wait in waits
        if interval_seconds(intersection(
            [[wait["start_seconds"], wait["end_seconds"]]], overtime,
        )) >= 1.0
    ]
    protection = intersection(scope, merge_intervals(overtime + overtime_waits))

    audio_cues = [] if features is None else features["reaction_candidates"]
    visual_cues = [] if visual is None else visual["cues"]
    groups = {}
    for cue in sweep["review_cues"] + audio_cues + visual_cues:
        groups.setdefault(cue["evidence"], []).append(
            [cue["start_seconds"] - REVIEW_PADDING, cue["end_seconds"] + REVIEW_PADDING]
        )
    review_signals = {label: intersection(scope, merge_intervals(parts))
                      for label, parts in sorted(groups.items())}
    review = merge_intervals(piece for pieces in review_signals.values() for piece in pieces)
    raw_exclusions = merge_intervals(death + silence)
    unprotected = subtract_intervals(raw_exclusions, protection)
    queued_review = intersection(unprotected, review)
    exclusions = subtract_intervals(unprotected, review)

    return {
        "video": respawns["video"],
        "duration_seconds": duration,
        "scope_kind": respawns.get("scope_kind", "match_windows"),
        "scope": scope,
        "signals": {
            "death_wait": death, "silence": silence,
            "overtime": overtime, "review": review_signals,
        },
        "exclusion_candidates": exclusions,
        "review_required_before_exclusion": queued_review,
        "review_markers": review,
        "overtime_protected": protection,
        "keep_for_first_pass": subtract_intervals(scope, exclusions),
        "summary": {
            "scope_seconds": interval_seconds(scope),
            "death_wait_seconds": interval_seconds(death),
            "silence_seconds": interval_seconds(silence),
            "raw_candidate_seconds": interval_seconds(raw_exclusions),
            "overtime_held_seconds": interval_seconds(intersection(raw_exclusions, protection)),
            "review_held_seconds": interval_seconds(queued_review),
            "review_marked_seconds": interval_seconds(review),
            "excluded_seconds": interval_seconds(exclusions),
        },
    }


def compare_visual_review(baseline, plan):
    held = subtract_intervals(baseline["exclusion_candidates"], plan["exclusion_candidates"])
    extra = {
        "newly_held_intervals": held,
        "newly_held_seconds": interval_seconds(held),
        "baseline_excluded_seconds": baseline["summary"]["excluded_seconds"],
        "visual_excluded_seconds": plan["summary"]["excluded_seconds"],
    }
    if "capcut_comparison" in baseline and "capcut_comparison" in plan:
        before = baseline["capcut_comparison"]
        after = plan["capcut_comparison"]
        extra.update({
            "baseline_matching_percent": before["percent_of_candidates_matching_capcut"],
            "visual_matching_percent": after["percent_of_candidates_matching_capcut"],
            "retained_in_capcut_restored_seconds": interval_seconds(
                intersection(held, before["auto_only_intervals"]),
            ),
            "excluded_in_capcut_held_seconds": round(
                before["both_excluded_seconds"] - after["both_excluded_seconds"], 6,
            ),
        })
    return extra


def compare_rough_cut(plan, capcut):
    source = resolve_source(capcut, plan["video"])
    if source["duration_seconds"] is not None and abs(
        source["duration_seconds"] - plan["duration_seconds"]
    ) > 1:
        raise ValueError("캡컷 프로젝트의 원본 길이가 정리 계획과 다릅니다.")
    scope = plan["scope"]
    selected = intersection(scope, merge_intervals(source["selected_intervals"]))
    capcut_cut = subtract_intervals(scope, selected)
    excluded = plan["exclusion_candidates"]
    review = plan["review_required_before_exclusion"]
    both_cut = intersection(excluded, capcut_cut)
    auto_only = intersection(excluded, selected)
    capcut_only = subtract_intervals(capcut_cut, excluded)
    seconds = interval_seconds(both_cut)
    return {
        "draft": capcut["draft"],
        "edited_seconds_in_scope": interval_seconds(selected),
        "capcut_excluded_seconds_in_scope": interval_seconds(capcut_cut),
        "both_excluded_seconds": seconds,
        "percent_of_candidates_matching_capcut": percentage(seconds, interval_seconds(excluded)),
        "auto_only_seconds": interval_seconds(auto_only),
        "capcut_only_seconds": interval_seconds(capcut_only),
        "review_held_retained_in_capcut_seconds": interval_seconds(intersection(review, selected)),
        "review_held_excluded_by_capcut_seconds": interval_seconds(intersection(review, capcut_cut)),
        "auto_only_intervals": auto_only,
        "capcut_only_intervals": capcut_only,
    }
