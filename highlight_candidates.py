"""Build fight windows from HUD notifications and compare their source times to CapCut."""

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from capcut_parser import merge_intervals
from config import CUT_LEAD_SECONDS, CUT_TAIL_SECONDS, ELIMINATION_CROP, FIGHT_GAP_SECONDS
from dataset_builder import resolve_source
from elimination_detector import (
    EliminationDetector, NoticeTracker, build_elimination_detector, review_notices,
)
from video_reader import frames, video_duration


def group_fights(notices, start, end):
    fights = []
    for notice in notices:
        sequence_end = notice["visible_until"]
        if fights and notice["time"] <= fights[-1]["last_notice_end"] + FIGHT_GAP_SECONDS:
            fight = fights[-1]
            fight["last_notice_end"] = max(fight["last_notice_end"], sequence_end)
            fight["end_seconds"] = min(end, round(fight["last_notice_end"] + CUT_TAIL_SECONDS, 6))
            fight["notices"].append(notice)
        else:
            fights.append({
                "start_seconds": max(start, round(notice["time"] - CUT_LEAD_SECONDS, 6)),
                "end_seconds": min(end, round(sequence_end + CUT_TAIL_SECONDS, 6)),
                "first_notice_time": notice["time"],
                "last_notice_end": sequence_end,
                "notices": [notice],
            })
    for fight in fights:
        fight["notice_count"] = len(fight["notices"])
    return fights


def intersection(left, right):
    pieces = []
    i = j = 0
    while i < len(left) and j < len(right):
        start = max(left[i][0], right[j][0])
        end = min(left[i][1], right[j][1])
        if start < end:
            pieces.append([start, end])
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1
    return pieces


def interval_seconds(intervals):
    return round(sum(end - start for start, end in intervals), 6)


def percentage(overlap, total):
    return round(100 * overlap / total, 2) if total else None


def scan_match(video, match, fps):
    detector = EliminationDetector()
    tracker = NoticeTracker(fps)
    start, end = match["start_time"], match["end_time"]
    count = 0
    with frames(video, fps, start, end, raw_crop=ELIMINATION_CROP) as samples:
        for time, frame in samples:
            tracker.observe(time, detector.detect(frame))
            count += 1

    notices, replay_count = review_notices(video, tracker.finish(end), fps)
    return {
        "match_id": match["match_id"], "result": match["result"],
        "start_time": start, "end_time": end, "sample_count": count,
        "notice_count": len(notices), "excluded_replay_notices": replay_count, "candidates": group_fights(notices, start, end),
    }


def cut_intervals(candidates):
    return merge_intervals(
        (candidate["start_seconds"], candidate["end_seconds"]) for candidate in candidates
    )


def compare_edits(result, project, source_path=None):
    source = resolve_source(project, result["video"], source_path)
    source_duration = source["duration_seconds"]
    if source_duration and abs(source_duration - result["duration_seconds"]) > 1:
        raise ValueError("편집 프로젝트 원본의 길이가 분석 영상과 다릅니다.")

    selected = [[max(0, left), min(result["duration_seconds"], right)]
                for left, right in source["selected_intervals"]]
    selected = merge_intervals(selected)
    analyzed = [[match["start_time"], match["end_time"]] for match in result["matches"]]
    scoped_selection = intersection(selected, analyzed)
    all_candidates = []
    for match in result["matches"]:
        cuts = cut_intervals(match["candidates"])
        all_candidates.extend(cuts)
        selected_in_match = intersection(selected, [[match["start_time"], match["end_time"]]])
        match["capcut_overlap"] = overlap_stats(cuts, selected_in_match)
        for candidate in match["candidates"]:
            interval = [[candidate["start_seconds"], candidate["end_seconds"]]]
            pieces = intersection(interval, selected_in_match)
            seconds = interval_seconds(pieces)
            candidate["capcut_overlap"] = {
                "source_intervals": pieces,
                "seconds": seconds,
                "percent_of_candidate": percentage(seconds, interval_seconds(interval)),
            }

    stats = overlap_stats(merge_intervals(all_candidates), scoped_selection)
    result["capcut_overlap"] = {
        "draft": project["draft"], "source_path": source["path"],
        "source_clip_count": source["clip_count"],
        "all_edited_seconds": interval_seconds(selected),
        "edited_seconds_outside_scanned_matches": round(
            interval_seconds(selected) - interval_seconds(scoped_selection), 6
        ),
        **stats,
        "percent_of_all_edits_overlapping": percentage(
            stats["overlap_seconds"], interval_seconds(selected)
        ),
    }


def overlap_stats(candidates, edited):
    candidate_seconds = interval_seconds(candidates)
    edited_seconds = interval_seconds(edited)
    overlap = interval_seconds(intersection(candidates, edited))
    return {
        "candidate_seconds": candidate_seconds,
        "edited_seconds_in_scan": edited_seconds,
        "overlap_seconds": overlap,
        "percent_of_candidates_overlapping": percentage(overlap, candidate_seconds),
        "percent_of_edits_in_scan_covered": percentage(overlap, edited_seconds),
    }


def analyze_highlights(video, analysis, fps):
    if not math.isfinite(fps) or not 2 <= fps <= 12:
        raise ValueError("처치 알림 샘플링 FPS는 2~12로 지정하세요.")
    duration = video_duration(video)
    if Path(analysis["video"]).resolve() != video.resolve():
        raise ValueError("경기 분석 JSON이 다른 원본을 가리킵니다.")
    if abs(duration - analysis["duration_seconds"]) > 0.1:
        raise ValueError("경기 분석 JSON과 원본 영상의 길이가 다릅니다.")

    skipped = []
    matches = []
    for match in analysis["matches"]:
        start, end = match["start_time"], match["end_time"]
        if start is None or match.get("result") == "cancelled" or start == end:
            skipped.append(match["match_id"])
            continue
        if not 0 <= start < end <= duration:
            raise ValueError(f"경기 {match['match_id']}의 범위가 영상 길이를 벗어났습니다.")
        matches.append(match)
    matches.sort(key=lambda match: match["start_time"])
    if any(previous["end_time"] > current["start_time"]
           for previous, current in zip(matches, matches[1:])):
        raise ValueError("경기 분석 JSON에 겹치는 경기 구간이 있습니다.")
    if not matches:
        raise ValueError("처치 알림을 분석할 경기 구간이 없습니다.")

    build_elimination_detector()
    with ThreadPoolExecutor(max_workers=min(4, len(matches))) as executor:
        reports = list(executor.map(lambda match: scan_match(video, match, fps), matches))

    candidate_id = 0
    for report in reports:
        for candidate in report["candidates"]:
            candidate_id += 1
            candidate["candidate_id"] = candidate_id
            candidate["match_id"] = report["match_id"]

    return {
        "video": str(video.resolve()), "duration_seconds": duration, "sample_fps": fps,
        "scanned_match_seconds": interval_seconds(
            (report["start_time"], report["end_time"]) for report in reports
        ),
        "sample_count": sum(report["sample_count"] for report in reports),
        "notice_count": sum(report["notice_count"] for report in reports),
        "excluded_replay_notices": sum(report["excluded_replay_notices"] for report in reports),
        "candidate_count": candidate_id, "skipped_match_ids": skipped,
        "group_gap_seconds": FIGHT_GAP_SECONDS,
        "lead_seconds": CUT_LEAD_SECONDS, "tail_seconds": CUT_TAIL_SECONDS,
        "matches": reports,
    }
