"""Measure review changes and persist per-browser active review time."""
import re
from collections import Counter

from capcut_export import edit_intervals, micros
from capcut_parser import parse_draft
from dataset_builder import resolve_source
from cut_gaps import subtract_intervals
from highlight_candidates import interval_seconds
from style_model import read, write

MODES = ("cut", "caption")


def time_totals(sessions):
    return {mode: sum(row["seconds"] for row in sessions.values() if row["mode"] == mode)
            for mode in MODES}


def time_sessions(project):
    path = project.report_path.with_name("review-time.json")
    return read(path) if path.is_file() else {}


def save_time(project, session, mode, seconds):
    if (not isinstance(session, str) or not re.fullmatch(r"[a-f0-9]{32}", session)
            or mode not in MODES or type(seconds) is not int or not 0 <= seconds <= 86400):
        raise ValueError("검토 시간 기록 형식이 올바르지 않습니다.")
    sessions = time_sessions(project)
    previous = sessions.get(session)
    if previous and previous["mode"] != mode:
        raise ValueError("이 검토 시간 기록의 종류가 다릅니다.")
    if previous is None or seconds > previous["seconds"]:
        sessions[session] = {"mode": mode, "seconds": seconds}
        write(project.report_path.with_name("review-time.json"), sessions)
    return time_totals(sessions)


def caption_counts(project):
    report_path = project.report_path.with_name("caption-review.json")
    fixes_path = project.report_path.with_name("caption-fixes.json")
    if not report_path.is_file():
        return None
    report = read(report_path)
    saved = read(fixes_path) if fixes_path.is_file() else {}
    active = {cue["id"] for cue in report["cues"]}
    counts = Counter()
    for cue_id, row in saved.items():
        if cue_id not in active:
            continue
        if row.get("missed"):
            counts["missed"] += 1
        if row.get("excluded"):
            counts["excluded"] += 1
        elif row.get("corrected") and row["corrected"] != row["original"]:
            counts[row.get("method", "legacy")] += 1
    return {key: counts[key] for key in ("suggestion","manual","missed","excluded","legacy")}


def cut_delta(automatic, reviewed):
    return {"restored_seconds": interval_seconds(subtract_intervals(reviewed, automatic)) / 1e6,
            "trimmed_seconds": interval_seconds(subtract_intervals(automatic, reviewed)) / 1e6}


def capcut_cuts(project, automatic):
    from pathlib import Path
    from web_captions import local_draft

    draft = local_draft(project)
    if draft is None:
        return None
    exported = project.report_path.with_name("caption-export.json")
    if exported.is_file():
        snapshot = read(exported)
        candidate = Path(snapshot["folder"]) / "draft_info.json"
        if (Path(snapshot["source"]) == draft.parent and candidate.is_file()
                and candidate.stat().st_mtime_ns > draft.stat().st_mtime_ns):
            draft = candidate
    source = resolve_source(parse_draft(draft), str(project.video))
    kept = [[micros(a),micros(b)] for a,b in source["selected_intervals"]]
    return cut_delta(automatic, kept)


def overview(project, decisions):
    cuts = None
    capcut = None
    if not project.review_only:
        automatic = edit_intervals(project.items, {}, project.duration)
        reviewed = edit_intervals(project.items, decisions, project.duration)
        cuts = cut_delta(automatic, reviewed)
        try:
            capcut = capcut_cuts(project, automatic)
        except (ValueError, OSError, KeyError, TypeError):
            capcut = None
    return {"cuts":cuts, "capcut":capcut, "captions":caption_counts(project),
            "time":time_totals(time_sessions(project))}
