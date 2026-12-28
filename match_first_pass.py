"""Build a full-source CapCut first pass and compare within the manual editing window."""

import argparse
import csv
import json
from pathlib import Path

from capcut_export import export_capcut
from capcut_parser import merge_intervals
from cut_gaps import subtract_intervals
from edit_benchmark import capcut_intervals, overlap_metrics
from highlight_candidates import intersection, interval_seconds
from review_server import load_projects, read_decisions

ELIGIBLE = {"win", "draw", "unknown"}
OUTCOMES = ELIGIBLE | {"loss", "cancelled"}


def verified_windows(analysis):
    duration = analysis["duration_seconds"]
    if analysis["analysis_start"] != 0 or abs(analysis["analysis_end"] - duration) > 0.1:
        raise ValueError("0초부터 원본 끝까지 완료된 경기 분석이 필요합니다.")
    matches = analysis["matches"]
    if not matches:
        raise ValueError("경기 구간이 없습니다.")
    previous = 0
    for match in matches:
        start, end = match["start_time"], match["end_time"]
        if start is None or not previous <= start < end <= duration or match["result"] not in OUTCOMES:
            raise ValueError("유효한 시작·종료와 결과가 있는 경기 목록이 필요합니다.")
        previous = end
    return [[0, duration]], matches


def plan_for_matches(analysis, audio=None, hud=None, highlights=None):
    whole, matches = verified_windows(analysis)
    eligible = merge_intervals((m["start_time"], m["end_time"]) for m in matches if m["result"] in ELIGIBLE)
    losses = merge_intervals((m["start_time"], m["end_time"]) for m in matches if m["result"] == "loss")
    cancelled = merge_intervals((m["start_time"], m["end_time"]) for m in matches if m["result"] == "cancelled")
    non_match = subtract_intervals(whole, merge_intervals(eligible + losses + cancelled))
    result_tails = intersection(non_match, merge_intervals(
        (m["end_time"], m["end_time"] + 3) for m in matches if m["result"] == "win"))
    extra_scope = intersection(non_match, merge_intervals(analysis.get("non_match_content", [])))
    extra = []
    if audio:
        extra = intersection(extra_scope, merge_intervals(
            (cue["start_seconds"] - 5, cue["end_seconds"] + 7)
            for cue in audio["review_cues"]))
    outside = subtract_intervals(non_match, merge_intervals(extra + result_tails))
    silence, waits, protected, markers = [], [], [], {}
    if audio:
        silence = intersection(eligible, merge_intervals(audio["silence_cut_intervals"]))
        for cue in audio["review_cues"]:
            markers.setdefault(cue["evidence"], []).append(
                [cue["start_seconds"] - 2, cue["end_seconds"] + 3])
    if hud:
        waits = merge_intervals((row["start_seconds"], row["end_seconds"])
                               for match in hud["matches"] for row in match["respawn_intervals"])
        protected = merge_intervals((row["start_seconds"], row["end_seconds"])
                                   for match in hud["matches"] for row in match["overtime"])
        protected = merge_intervals(protected + [span for span in waits if intersection([span], protected)])
    if highlights:
        for match in highlights["matches"]:
            for candidate in match["candidates"]:
                markers.setdefault(candidate.get("evidence", "fight_candidate"), []).append(
                    [candidate["start_seconds"], candidate["end_seconds"]])
    markers["match_result"] = [[max(m["start_time"], m["end_time"] - 10), m["end_time"]]
                               for m in matches if m["result"] in ELIGIBLE]
    markers = {name: intersection(eligible, merge_intervals(spans)) for name, spans in markers.items()}
    markers["match_result"] = merge_intervals(markers["match_result"] + result_tails)
    if extra:
        markers["off_game_reaction"] = extra
    review = merge_intervals(span for spans in markers.values() for span in spans)
    signals = dict(loss=losses, cancelled=cancelled, outside_match=outside,
                   silence=silence, death_wait=intersection(eligible, waits), review=markers,
                   off_game_kept=extra)
    soft = merge_intervals(signals["silence"] + signals["death_wait"])
    flagged = intersection(soft, review)
    clean = subtract_intervals(soft, merge_intervals(review + protected))
    removed = sorted(losses + cancelled + outside + clean)
    priority = [
        dict(start_seconds=start, end_seconds=end, priority="high",
             signs=[name for name, spans in markers.items() if intersection([[start, end]], spans)],
             chat_events=[])
        for start, end in review
    ]
    return dict(video=analysis["video"], duration_seconds=analysis["duration_seconds"],
                scope_kind="full_source_match_first_pass", scope=whole, matches=matches, signals=signals,
                exclusion_candidates=removed, review_required_before_exclusion=flagged,
                high_priority_review=priority, keep_for_first_pass=subtract_intervals(whole, removed),
                policies=dict(stop_after_twenty_minutes=False, unknown_result="keep_for_review",
                              explicit_loss="remove_match", outside_match="remove_except_reviewed_non_match_reaction"))


def compare_versions(plan, manual_draft, previous_draft, exported_draft=None):
    whole = plan["scope"]
    video = plan["video"]
    manual, manual_timeline = capcut_intervals(manual_draft, video, whole)
    previous, previous_timeline = capcut_intervals(previous_draft, video, whole)
    latest, latest_timeline = (capcut_intervals(exported_draft, video, whole) if exported_draft
                               else (plan["keep_for_first_pass"], None))
    manual_games = []
    match_rows = []
    for match in plan["matches"]:
        window = [[match["start_time"], match["end_time"]]]
        use = interval_seconds(intersection(window, manual))
        if use > 0:
            manual_games.extend(window)
        match_rows.append(dict(match_id=match["match_id"], result=match["result"],
                               start_seconds=window[0][0], end_seconds=window[0][1],
                               manual_used_seconds=use, new_used_seconds=interval_seconds(intersection(window, latest)),
                               previous_used_seconds=interval_seconds(intersection(window, previous))))
    actual_edited_matches = merge_intervals(manual_games)
    last_edited_clip_end = manual[-1][1] if manual else 0
    last_edited_game_end = actual_edited_matches[-1][1] if actual_edited_matches else last_edited_clip_end
    frontier = max(last_edited_clip_end, last_edited_game_end)
    tail = intersection(whole, [[frontier, whole[-1][1]]])
    losses = plan["signals"]["loss"]
    return dict(
        duration=dict(manual_timeline_seconds=manual_timeline, previous_timeline_seconds=previous_timeline,
                      new_timeline_seconds=latest_timeline),
        new_vs_manual_full=overlap_metrics(whole, latest, manual),
        previous_vs_manual_full=overlap_metrics(whole, previous, manual),
        new_vs_previous_full=overlap_metrics(whole, latest, previous),
        new_vs_manual_in_manually_edited_matches=overlap_metrics(actual_edited_matches, latest, manual),
        previous_vs_manual_in_manually_edited_matches=overlap_metrics(actual_edited_matches, previous, manual),
        last_manual_source_clip_end=last_edited_clip_end, last_manually_edited_match_end=last_edited_game_end,
        new_eligible_after_last_manually_edited_match_seconds=interval_seconds(intersection(tail, latest)),
        new_non_match_reaction_seconds=interval_seconds(intersection(plan["signals"]["off_game_kept"], latest)),
        new_outside_match_kept_seconds=interval_seconds(intersection(plan["signals"]["outside_match"], latest)),
        new_candidate_seconds=interval_seconds(intersection(latest, merge_intervals(
            [span for spans in plan["signals"]["review"].values() for span in spans]))),
        new_loss_kept_seconds=interval_seconds(intersection(losses, latest)),
        previous_loss_kept_seconds=interval_seconds(intersection(losses, previous)),
        matches=match_rows,
    )



def style_label_rows(matches, manual):
    """Build labels inside eligible games the manual edit demonstrably used."""
    for match in matches:
        if match["result"] not in ELIGIBLE:
            continue
        start, finish = match["start_time"], match["end_time"]
        selected = intersection([[start, finish]], manual)
        if not selected:
            continue
        while start < finish:
            end = min(start + 5, finish)
            seconds = interval_seconds(intersection([[start, end]], selected))
            yield (match["match_id"], match["result"], start, end, seconds,
                   round(seconds / (end - start), 6))
            start = end


def checked_features(path, analysis):
    if path is None:
        return None
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if Path(data["video"]).resolve() != Path(analysis["video"]).resolve() or abs(
        data["duration_seconds"] - analysis["duration_seconds"]
    ) > 0.1:
        raise ValueError(f"특징 추출 결과의 원본이 다릅니다. {path}")
    return data


def main():
    parser = argparse.ArgumentParser(description="전체 원본의 경기 기준 1차 컷과 편집 일치율")
    for name in ("matches", "manual", "previous", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("audio", "hud", "highlights"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    analysis = json.loads(args.matches.read_text(encoding="utf-8-sig"))
    plan = plan_for_matches(analysis, checked_features(args.audio, analysis),
                            checked_features(args.hud, analysis), checked_features(args.highlights, analysis))
    plan["capcut_comparison"] = {"draft": str(args.manual.resolve())}
    args.output.mkdir(parents=True, exist_ok=True)
    plan_path = args.output / "rough-cut.json"
    from main import write_json
    write_json(plan_path, plan, [args.matches, args.manual, args.previous, Path(analysis["video"])])
    export = exported_path = None
    if args.export:
        project = next(iter(load_projects(plan_path).values()))
        export = export_capcut(project, read_decisions(project))
        exported_path = Path(export["folder"]) / "draft_info.json"
        write_json(args.output / "capcut-export.json", export)
    stats = compare_versions(plan, args.manual, args.previous, exported_path)
    write_json(args.output / "comparison.json", stats)
    manual, _ = capcut_intervals(args.manual, plan["video"], plan["scope"])
    labels = args.output / "style-labels.csv"
    with labels.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["match_id", "result", "start_seconds", "end_seconds", "manual_used_seconds",
                         "manual_used_ratio"])
        writer.writerows(style_label_rows(plan["matches"], manual))
    print(json.dumps(stats if export is None else {"export": export, **stats}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
